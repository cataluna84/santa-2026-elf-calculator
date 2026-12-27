#include "joint_basis_solver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace joint_basis_d3 {

namespace {

int resolve_omp_threads(int req) noexcept {
    if (req > 0) return req;
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

int resolve_d3_pool_cap(int req_cap, uint64_t ram_bytes) noexcept {
    if (req_cap > 0) return std::clamp(req_cap, 16, 96);
    const uint64_t gib = uint64_t{1} << 30;
    if (ram_bytes >= 96ULL * gib) return 84;
    if (ram_bytes >= 24ULL * gib) return 76;
    if (ram_bytes >= 10ULL * gib) return 68;
    if (ram_bytes >= 3ULL * gib) return 52;
    return 40;
}

// Smooth logarithmic residual distance from a target T to a single value x.
inline double pair_residual_dist(uint64_t T, uint64_t x, uint64_t limit) noexcept {
    if (x == 0ULL) return 64.0;
    if (T == x) return 0.0;
    const uint64_t diff = (T > x) ? (T - x) : (x - T);
    double best = std::log2(1.0 + static_cast<double>(diff));

    if (x >= 2ULL && T > x) {
        const uint64_t q = T / x;
        const uint64_t r = T - q * x;
        const uint64_t r_alt = (q < limit / x) ? (x - r) : r;
        const uint64_t r_min = std::min(r, r_alt);
        const double qr_d = 1.0 + std::log2(1.0 + static_cast<double>(q)) * 0.45
                                + std::log2(1.0 + static_cast<double>(r_min)) * 0.55;
        if (qr_d < best) best = qr_d;
    } else if (x > T && T > 0ULL && (x % T) == 0ULL) {
        const uint64_t d = x / T;
        const double div_d = 1.0 + std::log2(1.0 + static_cast<double>(d)) * 0.40;
        if (div_d < best) best = div_d;
    }
    return best;
}

double est_target_cost(uint64_t T, const std::vector<uint64_t>& pool, uint64_t limit) noexcept {
    double best = std::log2(1.0 + static_cast<double>(T));
    for (uint64_t x : pool) {
        if (x == T) return 0.0;
        const double d = pair_residual_dist(T, x, limit);
        if (d < best) best = d;
    }
    return best;
}

// Select a balanced pool subset of size <= cap for ExactD3Table when K_base is large.
std::vector<uint64_t> select_d3_pool(
    const std::vector<uint64_t>& full_pool,
    const std::vector<int64_t>& starting_values,
    const std::vector<uint64_t>& rem_targets,
    uint64_t value_limit,
    int cap) {
    if (static_cast<int>(full_pool.size()) <= cap) return full_pool;

    std::unordered_set<uint64_t> chosen;
    chosen.reserve(static_cast<std::size_t>(cap) * 2U + 16U);
    std::vector<uint64_t> out;
    out.reserve(static_cast<std::size_t>(cap));

    auto add_val = [&](uint64_t v) {
        if (static_cast<int>(out.size()) >= cap) return;
        if (v < 1ULL || v > value_limit) return;
        if (chosen.insert(v).second) out.push_back(v);
    };

    for (int64_t sv : starting_values) {
        const uint64_t u = static_cast<uint64_t>(sv);
        if (std::binary_search(full_pool.begin(), full_pool.end(), u)) add_val(u);
    }

    int small_kept = 0;
    for (uint64_t v : full_pool) {
        if (v <= 1024ULL && small_kept < 12) {
            if (chosen.count(v) == 0U) {
                add_val(v);
                ++small_kept;
            }
        }
    }

    const int rem_slots = std::max(0, cap - static_cast<int>(out.size()));
    const int rel_slots = rem_slots / 2;
    if (rel_slots > 0 && !rem_targets.empty()) {
        std::vector<std::pair<double, uint64_t>> scored;
        scored.reserve(full_pool.size());
        for (uint64_t v : full_pool) {
            if (chosen.count(v) != 0U) continue;
            double sc = 0.0;
            for (uint64_t t : rem_targets) {
                sc += pair_residual_dist(t, v, value_limit);
            }
            scored.push_back({sc, v});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (int i = 0; i < rel_slots && i < static_cast<int>(scored.size()); ++i) {
            add_val(scored[static_cast<std::size_t>(i)].second);
        }
    }

    std::array<std::vector<uint64_t>, 8> bands;
    for (uint64_t v : full_pool) {
        if (chosen.count(v) == 0U) {
            bands[static_cast<std::size_t>(bit_band_8(v))].push_back(v);
        }
    }
    std::size_t max_b = 0U;
    for (std::size_t b = 0; b < 8U; ++b) max_b = std::max(max_b, bands[b].size());
    for (std::size_t pos = 0; pos < max_b && static_cast<int>(out.size()) < cap; ++pos) {
        for (std::size_t b = 0; b < 8U && static_cast<int>(out.size()) < cap; ++b) {
            if (pos < bands[b].size()) {
                const std::size_t idx = (pos * 7U) % bands[b].size();
                add_val(bands[b][idx]);
            }
        }
    }
    for (uint64_t v : full_pool) {
        if (static_cast<int>(out.size()) >= cap) break;
        add_val(v);
    }

    std::sort(out.begin(), out.end());
    return out;
}

// Select puzzle-level cached D3 pool prioritizing starts + small anchors + high-fanout hubs
// (reach >= 2) so surgical 2..6 target rips preserve ~95%+ of ExactD3Table entries!
std::vector<uint64_t> select_cached_d3_pool(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    const DagAnatomy& anat,
    int cap) {
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    std::unordered_set<uint64_t> chosen;
    chosen.reserve(static_cast<std::size_t>(cap) * 2U + 16U);
    std::vector<uint64_t> out;
    out.reserve(static_cast<std::size_t>(cap));

    auto add_val = [&](uint64_t v) {
        if (static_cast<int>(out.size()) >= cap) return;
        if (v < 1ULL || v > L) return;
        if (chosen.insert(v).second) out.push_back(v);
    };

    // 1. All starting values (0% chance of being ripped!)
    for (int64_t sv : puzzle.starting_values) add_val(static_cast<uint64_t>(sv));

    // 2. Small anchors <= 2048 present in DAG (up to 16)
    int small_cnt = 0;
    for (const auto& nd : dag.nodes) {
        if (nd.val <= 2048ULL && small_cnt < 16 && chosen.count(nd.val) == 0U) {
            add_val(nd.val);
            ++small_cnt;
        }
    }

    // 3. Multi-target hubs (reach.count() >= 2), ranked by reach descending then out_deg descending
    struct NodeRank {
        int reach_cnt = 0;
        int out_deg = 0;
        uint64_t val = 0ULL;
    };
    std::vector<NodeRank> hubs;
    std::vector<uint64_t> others;
    hubs.reserve(dag.nodes.size());
    others.reserve(dag.nodes.size());
    for (std::size_t u = static_cast<std::size_t>(dag.n_starts); u < dag.nodes.size(); ++u) {
        const uint64_t v = dag.nodes[u].val;
        if (chosen.count(v) != 0U) continue;
        const int rc = anat.reach[u].count();
        if (rc >= 2) {
            hubs.push_back(NodeRank{rc, anat.out_deg[u], v});
        } else {
            others.push_back(v);
        }
    }
    std::sort(hubs.begin(), hubs.end(), [](const NodeRank& a, const NodeRank& b) {
        if (a.reach_cnt != b.reach_cnt) return a.reach_cnt > b.reach_cnt;
        if (a.out_deg != b.out_deg) return a.out_deg > b.out_deg;
        return a.val < b.val;
    });

    // Reserve at least 60% of remaining slots for high-reach hubs stratified across bit-bands
    std::array<std::vector<uint64_t>, 8> hub_bands;
    for (const auto& h : hubs) {
        hub_bands[static_cast<std::size_t>(bit_band_8(h.val))].push_back(h.val);
    }
    // First take top-2 highest-reach hubs from each band, then remaining hubs in rank order
    for (int round = 0; round < 3 && static_cast<int>(out.size()) < cap; ++round) {
        for (std::size_t b = 0; b < 8U && static_cast<int>(out.size()) < cap; ++b) {
            if (static_cast<std::size_t>(round) < hub_bands[b].size()) {
                add_val(hub_bands[b][static_cast<std::size_t>(round)]);
            }
        }
    }
    for (const auto& h : hubs) {
        if (static_cast<int>(out.size()) >= cap) break;
        add_val(h.val);
    }

    // 4. Fill any remaining slots evenly across bit-bands from remaining DAG nodes
    std::array<std::vector<uint64_t>, 8> other_bands;
    for (uint64_t v : others) {
        if (chosen.count(v) == 0U) {
            other_bands[static_cast<std::size_t>(bit_band_8(v))].push_back(v);
        }
    }
    std::size_t max_ob = 0U;
    for (std::size_t b = 0; b < 8U; ++b) max_ob = std::max(max_ob, other_bands[b].size());
    for (std::size_t pos = 0; pos < max_ob && static_cast<int>(out.size()) < cap; ++pos) {
        for (std::size_t b = 0; b < 8U && static_cast<int>(out.size()) < cap; ++b) {
            if (pos < other_bands[b].size()) {
                add_val(other_bands[b][pos]);
            }
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Verify and compact a straight-line StepOp sequence for a single target T against k_set.
bool verify_single_target_steps(
    const std::vector<StepOp>& raw_steps,
    const SmallHashSet64& k_set,
    uint64_t limit,
    uint64_t target,
    std::vector<StepOp>& out_compact) {
    out_compact.clear();
    if (k_set.contains(target)) return true;

    std::vector<uint64_t> added;
    added.reserve(raw_steps.size());
    auto is_avail = [&](uint64_t v) noexcept -> bool {
        if (k_set.contains(v)) return true;
        for (uint64_t x : added) {
            if (x == v) return true;
        }
        return false;
    };

    for (const auto& st : raw_steps) {
        if (!is_avail(st.a) || !is_avail(st.b)) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(st.op, st.a, st.b, limit, chk) || chk != st.out) return false;
        if (!is_avail(st.out)) {
            added.push_back(st.out);
            out_compact.push_back(st);
        }
    }
    return is_avail(target);
}

// Deterministic exact fallback closer (used ONLY when ColdBasis needs unconditional completion).
bool close_target_exact(
    uint64_t T,
    uint64_t limit,
    std::vector<uint64_t>& sorted_pool,
    std::vector<StepOp>& steps,
    int depth = 0) {
    if (T == 0ULL || T > limit) return false;
    if (std::binary_search(sorted_pool.begin(), sorted_pool.end(), T)) return true;

    auto add_step = [&](Op op, uint64_t a, uint64_t b, uint64_t out) -> bool {
        uint64_t chk = 0ULL;
        if (!eval_op(op, a, b, limit, chk) || chk != out) return false;
        if (!std::binary_search(sorted_pool.begin(), sorted_pool.end(), out)) {
            steps.push_back(StepOp{op, a, b, out});
            auto it = std::lower_bound(sorted_pool.begin(), sorted_pool.end(), out);
            sorted_pool.insert(it, out);
        }
        return true;
    };

    for (std::size_t i = 0; i < sorted_pool.size(); ++i) {
        const uint64_t a = sorted_pool[i];
        if (a < T) {
            const uint64_t need = T - a;
            if (std::binary_search(sorted_pool.begin(), sorted_pool.end(), need)) {
                return add_step(OP_ADD, a, need, T);
            }
            if ((T % a) == 0ULL) {
                const uint64_t q = T / a;
                if (std::binary_search(sorted_pool.begin(), sorted_pool.end(), q)) {
                    return add_step(OP_MUL, a, q, T);
                }
            }
        } else if (a > T) {
            const uint64_t need = a - T;
            if (std::binary_search(sorted_pool.begin(), sorted_pool.end(), need)) {
                return add_step(OP_SUB, a, need, T);
            }
            if ((a % T) == 0ULL) {
                const uint64_t d = a / T;
                if (std::binary_search(sorted_pool.begin(), sorted_pool.end(), d)) {
                    return add_step(OP_DIV, a, d, T);
                }
            }
        }
    }

    if (!std::binary_search(sorted_pool.begin(), sorted_pool.end(), 1ULL)) {
        if (sorted_pool.empty()) return false;
        const uint64_t x = sorted_pool[0];
        if (!add_step(OP_DIV, x, x, 1ULL)) return false;
        if (T == 1ULL) return true;
    }

    if (depth < 8 && T > 16ULL) {
        uint64_t best_m = 0ULL;
        uint64_t best_q = 0ULL;
        uint64_t best_r = 0ULL;
        bool best_neg = false;
        double best_sc = 1e9;

        for (uint64_t m : sorted_pool) {
            if (m < 2ULL || m >= T) continue;
            uint64_t q = T / m;
            uint64_t r = T - q * m;
            bool neg = false;
            if (r > m / 2ULL && q < limit / m) {
                ++q;
                r = q * m - T;
                neg = true;
            }
            if (q >= T || r >= T) continue;
            const double sc = std::log2(1.0 + static_cast<double>(q)) +
                              std::log2(1.0 + static_cast<double>(r));
            if (sc < best_sc) {
                best_sc = sc;
                best_m = m;
                best_q = q;
                best_r = r;
                best_neg = neg;
            }
        }

        if (best_m >= 2ULL && best_sc < std::log2(static_cast<double>(T)) * 0.92) {
            if (best_q > 1ULL) {
                if (!close_target_exact(best_q, limit, sorted_pool, steps, depth + 1)) return false;
            }
            uint64_t prod = best_m;
            if (best_q > 1ULL) {
                if (!eval_op(OP_MUL, best_m, best_q, limit, prod)) return false;
                if (!add_step(OP_MUL, best_m, best_q, prod)) return false;
            }
            if (best_r == 0ULL) return prod == T;
            if (!close_target_exact(best_r, limit, sorted_pool, steps, depth + 1)) return false;
            return add_step(best_neg ? OP_SUB : OP_ADD, prod, best_r, T);
        }
    }

    const int b = bit_len(T);
    uint64_t cur = 1ULL;
    for (int bit = b - 2; bit >= 0; --bit) {
        const uint64_t dbl = cur + cur;
        if (!add_step(OP_ADD, cur, cur, dbl)) return false;
        cur = dbl;
        if (((T >> bit) & 1ULL) != 0ULL) {
            const uint64_t nxt = cur + 1ULL;
            if (!add_step(OP_ADD, cur, 1ULL, nxt)) return false;
            cur = nxt;
        }
    }
    return cur == T;
}

// Fast 1-stage residual closer for Stage 2 of close_target_qr_d3 (~12..32 bit residuals).
bool close_small_residual_qr_d3(
    uint64_t R,
    uint64_t limit,
    const SmallHashSet64& k_set,
    const std::vector<uint64_t>& sorted_k,
    const ExactD3Table& d3,
    const std::vector<uint8_t>& pool_ripped,
    int max_ops,
    std::vector<StepOp>& out_steps) {
    out_steps.clear();
    if (R == 0ULL || R > limit || max_ops < 0) return false;
    if (k_set.contains(R)) return true;
    if (max_ops == 0) return false;

    auto lookup_cost = [&](uint64_t v) noexcept -> int {
        if (k_set.contains(v)) return 0;
        return d3.depth_of_allowed(v, pool_ripped);
    };
    auto append_val = [&](uint64_t v, std::vector<StepOp>& dst) -> bool {
        if (k_set.contains(v)) return true;
        std::vector<StepOp> tmp;
        if (!d3.reconstruct_allowed(v, pool_ripped, tmp)) return false;
        for (const auto& s : tmp) dst.push_back(s);
        return true;
    };

    int best_ops = max_ops + 1;
    std::vector<StepOp> best_steps;
    auto consider = [&](const std::vector<StepOp>& raw) {
        std::vector<StepOp> cmp;
        if (verify_single_target_steps(raw, k_set, limit, R, cmp) &&
            static_cast<int>(cmp.size()) < best_ops) {
            best_ops = static_cast<int>(cmp.size());
            best_steps = std::move(cmp);
        }
    };

    // 1. Direct D3 lookup (1..3 ops)
    {
        const int cd = d3.depth_of_allowed(R, pool_ripped);
        if (cd >= 0 && cd < best_ops) {
            std::vector<StepOp> raw;
            if (d3.reconstruct_allowed(R, pool_ripped, raw)) consider(raw);
            if (best_ops <= 2) {
                out_steps = std::move(best_steps);
                return true;
            }
        }
    }

    // 2. Direct 1-step RevD1(R) against K_avail U cached_d3 (1..4 ops)
    for (uint64_t k : sorted_k) {
        if (R <= limit - k) {
            const uint64_t v = R + k;
            const int cv = lookup_cost(v);
            if (cv >= 0 && cv + 1 < best_ops) {
                std::vector<StepOp> raw;
                if (append_val(v, raw)) {
                    raw.push_back(StepOp{OP_SUB, v, k, R});
                    consider(raw);
                }
            }
        }
        if (R > k) {
            const uint64_t v = R - k;
            const int cv = lookup_cost(v);
            if (cv >= 0 && cv + 1 < best_ops) {
                std::vector<StepOp> raw;
                if (append_val(v, raw)) {
                    raw.push_back(StepOp{OP_ADD, v, k, R});
                    consider(raw);
                }
            }
            if (k >= 2ULL && (R % k) == 0ULL) {
                const uint64_t vq = R / k;
                const int cv = lookup_cost(vq);
                if (cv >= 0 && cv + 1 < best_ops) {
                    std::vector<StepOp> raw;
                    if (append_val(vq, raw)) {
                        raw.push_back(StepOp{OP_MUL, vq, k, R});
                        consider(raw);
                    }
                }
            }
        } else if (k > R) {
            const uint64_t v = k - R;
            const int cv = lookup_cost(v);
            if (cv >= 0 && cv + 1 < best_ops) {
                std::vector<StepOp> raw;
                if (append_val(v, raw)) {
                    raw.push_back(StepOp{OP_SUB, k, v, R});
                    consider(raw);
                }
            }
        }
        if (k >= 2ULL && R <= limit / k) {
            const uint64_t lifted = R * k;
            const int cv = lookup_cost(lifted);
            if (cv >= 0 && cv + 1 < best_ops) {
                std::vector<StepOp> raw;
                if (append_val(lifted, raw)) {
                    raw.push_back(StepOp{OP_DIV, lifted, k, R});
                    consider(raw);
                }
            }
        }
        if (best_ops <= 2) {
            out_steps = std::move(best_steps);
            return true;
        }
    }

    if (best_ops <= 3) {
        out_steps = std::move(best_steps);
        return true;
    }

    // 3. Fast sqrt(R)-band 1-stage QR-MITM (R = q2 * u2 +/- r2)
    const int rb = bit_len(R);
    const int center_b = std::max(2, rb / 2);
    const int lo_b = std::max(2, center_b - 4);
    const int hi_b = std::min(std::max(3, rb - 1), center_b + 4);

    auto test_u = [&](uint64_t u, int cu) {
        if (u < 2ULL || u >= R || cu + 2 >= best_ops) return;
        const uint64_t max_q = limit / u;
        uint64_t q = R / u;
        uint64_t rem = R - q * u;
        bool neg = false;
        if (rem > (u >> 1) && q < max_q) {
            ++q;
            rem = q * u - R;
            neg = true;
        }
        if (q == 0ULL || q > max_q) return;
        const int cq = (q == 1ULL) ? 0 : lookup_cost(q);
        if (cq < 0) return;
        const int mul_op = (q > 1ULL) ? 1 : 0;
        const int add_op = (rem > 0ULL) ? 1 : 0;
        if (cu + cq + mul_op + add_op >= best_ops) return;
        const int cr = (rem == 0ULL) ? 0 : lookup_cost(rem);
        if (cr < 0 || cu + cq + cr + mul_op + add_op >= best_ops) return;

        std::vector<StepOp> raw;
        if (!append_val(u, raw)) return;
        uint64_t prod = u;
        if (q > 1ULL) {
            if (!append_val(q, raw)) return;
            if (!eval_op(OP_MUL, u, q, limit, prod)) return;
            raw.push_back(StepOp{OP_MUL, u, q, prod});
        }
        if (rem > 0ULL) {
            if (!append_val(rem, raw)) return;
            const Op rop = neg ? OP_SUB : OP_ADD;
            uint64_t chk = 0ULL;
            if (!eval_op(rop, prod, rem, limit, chk) || chk != R) return;
            raw.push_back(StepOp{rop, prod, rem, R});
        } else if (prod != R) {
            return;
        }
        consider(raw);
    };

    for (uint64_t u : sorted_k) {
        if (u >= 2ULL && u < R) test_u(u, 0);
    }
    const auto& D1 = d3.d1_entries();
    const auto& d1b = d3.d1_by_bitlen();
    for (int b = std::max(2, lo_b - 2); b <= std::min(63, hi_b + 2); ++b) {
        for (uint32_t di : d1b[static_cast<std::size_t>(b)]) {
            if (d3.d1_allowed(di, pool_ripped)) test_u(D1[di].val, 1);
        }
        if (best_ops <= 4) break;
    }

    if (best_ops > 5) {
        const auto& D2 = d3.d2_entries();
        const auto& d2b = d3.d2_by_bitlen();
        std::size_t scanned = 0U;
        constexpr std::size_t kMaxD2Small = 5000U;
        for (int delta = 0; delta <= (hi_b - lo_b + 1) && scanned < kMaxD2Small; ++delta) {
            const int bs[2] = {center_b - delta, center_b + delta};
            const int n_bs = (delta == 0) ? 1 : 2;
            for (int bi = 0; bi < n_bs && scanned < kMaxD2Small; ++bi) {
                const int b = bs[bi];
                if (b < lo_b || b > hi_b) continue;
                const auto& bkt = d2b[static_cast<std::size_t>(b)];
                if (bkt.empty()) continue;
                const std::size_t rem_bud = kMaxD2Small - scanned;
                const std::size_t stride = std::max<std::size_t>(1U, bkt.size() / std::max<std::size_t>(1U, rem_bud / 2U));
                for (std::size_t idx = 0; idx < bkt.size() && scanned < kMaxD2Small; idx += stride) {
                    const uint32_t d2i = bkt[idx];
                    if (d3.d2_allowed(d2i, pool_ripped)) {
                        test_u(D2[d2i].val, 2);
                        ++scanned;
                        if (best_ops <= 5) break;
                    }
                }
            }
            if (best_ops <= 5) break;
        }
    }

    if (best_ops <= max_ops) {
        out_steps = std::move(best_steps);
        return true;
    }
    return false;
}

uint64_t fingerprint_pool_and_rem(
    const std::vector<uint64_t>& pool,
    const std::vector<uint64_t>& rem) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (uint64_t v : pool) h ^= splitmix64(v);
    h = splitmix64(h ^ static_cast<uint64_t>(rem.size()));
    for (uint64_t t : rem) h ^= splitmix64(t ^ 0x517cc1b727220a95ULL);
    return h;
}

}  // namespace

// ============================================================================
// Upgrade 2: Fast sqrt(T)-Scale Exact QR-MITM + Overshoot-QR-MITM + 2-Stage Residual QR
// ============================================================================

QrCloseResult close_target_qr_d3(
    uint64_t T,
    uint64_t value_limit,
    std::vector<uint64_t>& sorted_k_avail,
    const ExactD3Table& cached_d3,
    const std::vector<uint8_t>& pool_ripped,
    int budget_ops,
    std::vector<StepOp>& out_steps,
    int max_d2_divisors) {
    QrCloseResult res{};
    if (T == 0ULL || T > value_limit || budget_ops < 0) return res;

    SmallHashSet64 k_set;
    k_set.build(sorted_k_avail);

    if (k_set.contains(T)) {
        res.ok = true;
        res.ops_added = 0;
        res.stages_used = 0;
        return res;
    }
    if (budget_ops == 0) return res;

    auto lookup_cost = [&](uint64_t v) noexcept -> int {
        if (k_set.contains(v)) return 0;
        return cached_d3.depth_of_allowed(v, pool_ripped);
    };
    auto append_val = [&](uint64_t v, std::vector<StepOp>& dst) -> bool {
        if (k_set.contains(v)) return true;
        std::vector<StepOp> tmp;
        if (!cached_d3.reconstruct_allowed(v, pool_ripped, tmp)) return false;
        for (const auto& s : tmp) dst.push_back(s);
        return true;
    };

    int best_ops = budget_ops + 1;
    std::vector<StepOp> best_steps;
    bool best_odiv = false;
    int best_stage = 0;

    auto consider = [&](const std::vector<StepOp>& raw, bool used_odiv, int stage) {
        std::vector<StepOp> cmp;
        if (verify_single_target_steps(raw, k_set, value_limit, T, cmp) &&
            static_cast<int>(cmp.size()) < best_ops) {
            best_ops = static_cast<int>(cmp.size());
            best_steps = std::move(cmp);
            best_odiv = used_odiv;
            best_stage = stage;
        }
    };

    // ---- Stage 0: Direct K_avail / D1..D3 / Overshoot-Div / 1-step RevD1 (0..4 ops) ----
    {
        const int cd = cached_d3.depth_of_allowed(T, pool_ripped);
        if (cd >= 0 && cd < best_ops) {
            std::vector<StepOp> raw;
            if (cached_d3.reconstruct_allowed(T, pool_ripped, raw)) consider(raw, false, 0);
        }
    }

    if (best_ops > 1) {
        for (uint64_t k : sorted_k_avail) {
            if (T <= value_limit - k) {
                const uint64_t v = T + k;
                const int cv = lookup_cost(v);
                if (cv >= 0 && cv + 1 < best_ops) {
                    std::vector<StepOp> raw;
                    if (append_val(v, raw)) {
                        raw.push_back(StepOp{OP_SUB, v, k, T});
                        consider(raw, false, 0);
                    }
                }
            }
            if (T > k) {
                const uint64_t v = T - k;
                const int cv = lookup_cost(v);
                if (cv >= 0 && cv + 1 < best_ops) {
                    std::vector<StepOp> raw;
                    if (append_val(v, raw)) {
                        raw.push_back(StepOp{OP_ADD, v, k, T});
                        consider(raw, false, 0);
                    }
                }
                if (k >= 2ULL && (T % k) == 0ULL) {
                    const uint64_t vq = T / k;
                    const int cv = lookup_cost(vq);
                    if (cv >= 0 && cv + 1 < best_ops) {
                        std::vector<StepOp> raw;
                        if (append_val(vq, raw)) {
                            raw.push_back(StepOp{OP_MUL, vq, k, T});
                            consider(raw, false, 0);
                        }
                    }
                }
            } else if (k > T) {
                const uint64_t v = k - T;
                const int cv = lookup_cost(v);
                if (cv >= 0 && cv + 1 < best_ops) {
                    std::vector<StepOp> raw;
                    if (append_val(v, raw)) {
                        raw.push_back(StepOp{OP_SUB, k, v, T});
                        consider(raw, false, 0);
                    }
                }
            }
            if (k >= 2ULL && T <= value_limit / k) {
                const uint64_t lifted = T * k;
                const int cv = lookup_cost(lifted);
                if (cv >= 0 && cv + 1 < best_ops) {
                    std::vector<StepOp> raw;
                    if (append_val(lifted, raw)) {
                        raw.push_back(StepOp{OP_DIV, lifted, k, T});
                        consider(raw, true, 0);
                    }
                }
            }
            if (best_ops <= 1) break;
        }
    }

    // Also check small D1 overshoot-div lifts T * d in D3 (cost <= 5)
    const uint64_t max_lift_d = value_limit / T;
    std::vector<std::pair<uint64_t, int>> lift_divs;
    if (max_lift_d >= 2ULL) {
        lift_divs.reserve(12U);
        for (uint64_t d : sorted_k_avail) {
            if (d < 2ULL) continue;
            if (d > max_lift_d || d > 64ULL) break;
            lift_divs.push_back({d, 0});
            if (lift_divs.size() >= 8U) break;
        }
        const auto& D1 = cached_d3.d1_entries();
        int d1_added = 0;
        for (std::size_t di = 0; di < D1.size() && d1_added < 64; ++di) {
            const uint64_t d = D1[di].val;
            if (d < 2ULL || d > max_lift_d) continue;
            if (!cached_d3.d1_allowed(static_cast<uint32_t>(di), pool_ripped)) continue;
            if (k_set.contains(d)) continue;
            const uint64_t lifted = T * d;
            const int cv = lookup_cost(lifted);
            if (cv >= 0 && cv + 2 < best_ops) {
                std::vector<StepOp> raw;
                if (append_val(d, raw) && append_val(lifted, raw)) {
                    raw.push_back(StepOp{OP_DIV, lifted, d, T});
                    consider(raw, true, 0);
                }
            }
            if (d <= 64ULL && lift_divs.size() < 12U) {
                bool dup = false;
                for (const auto& ld : lift_divs) {
                    if (ld.first == d) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) lift_divs.push_back({d, 1});
            }
            ++d1_added;
        }
    }

    auto commit_best = [&]() -> QrCloseResult {
        for (const auto& s : best_steps) {
            out_steps.push_back(s);
            if (!std::binary_search(sorted_k_avail.begin(), sorted_k_avail.end(), s.out)) {
                auto it = std::lower_bound(sorted_k_avail.begin(), sorted_k_avail.end(), s.out);
                sorted_k_avail.insert(it, s.out);
            }
        }
        res.ok = true;
        res.ops_added = best_ops;
        res.used_overshoot = best_odiv;
        res.stages_used = best_stage;
        return res;
    };

    if (best_ops <= 3) return commit_best();

    // ---- Stage 1: 1-Stage sqrt(T)-Band Exact QR-MITM + Overshoot-QR-MITM ----
    const int B = bit_len(T);
    const int center_b = std::max(2, B / 2);
    const int lo_b = std::max(2, center_b - 5);
    const int hi_b = std::min(std::max(3, B - 2), center_b + 5);

    struct DivItem {
        uint64_t u;
        uint8_t cu;
    };
    std::vector<DivItem> divs;
    const std::size_t d2_cap = static_cast<std::size_t>(std::max(0, max_d2_divisors));
    divs.reserve(sorted_k_avail.size() + 4096U + d2_cap);

    for (uint64_t u : sorted_k_avail) {
        if (u >= 2ULL && u < T) divs.push_back(DivItem{u, 0U});
    }
    const auto& D1 = cached_d3.d1_entries();
    const auto& d1b = cached_d3.d1_by_bitlen();
    for (int b = std::max(2, lo_b - 3); b <= std::min(63, hi_b + 3); ++b) {
        for (uint32_t di : d1b[static_cast<std::size_t>(b)]) {
            if (D1[di].val >= 2ULL && cached_d3.d1_allowed(di, pool_ripped)) {
                divs.push_back(DivItem{D1[di].val, 1U});
            }
        }
    }

    const auto& D2 = cached_d3.d2_entries();
    const auto& d2b = cached_d3.d2_by_bitlen();
    if (!D2.empty() && d2_cap > 0U) {
        std::vector<int> b_order;
        b_order.reserve(static_cast<std::size_t>(hi_b - lo_b + 1));
        for (int delta = 0; delta <= (hi_b - lo_b + 2); ++delta) {
            if (delta == 0) {
                if (center_b >= lo_b && center_b <= hi_b) b_order.push_back(center_b);
            } else {
                if (center_b - delta >= lo_b && center_b - delta <= hi_b) b_order.push_back(center_b - delta);
                if (center_b + delta >= lo_b && center_b + delta <= hi_b) b_order.push_back(center_b + delta);
            }
        }
        std::size_t band_total = 0U;
        for (int b : b_order) band_total += d2b[static_cast<std::size_t>(b)].size();
        if (band_total > 0U) {
            const std::size_t stride = std::max<std::size_t>(1U, band_total / d2_cap);
            std::size_t added = 0U;
            for (int b : b_order) {
                const auto& bkt = d2b[static_cast<std::size_t>(b)];
                for (std::size_t idx = 0; idx < bkt.size() && added < d2_cap; idx += stride) {
                    const uint32_t d2i = bkt[idx];
                    if (D2[d2i].val >= 2ULL && cached_d3.d2_allowed(d2i, pool_ripped)) {
                        divs.push_back(DivItem{D2[d2i].val, 2U});
                        ++added;
                    }
                }
                if (added >= d2_cap) break;
            }
        }
    }

    struct PartialQR {
        uint64_t u = 0ULL;
        uint64_t q = 0ULL;
        uint64_t r = 0ULL;
        uint64_t lift_d = 1ULL;
        bool neg = false;
        bool close_q = false;  // false => q in D3, close r; true => r in D3, close q
        int base_cost = 99;
        int res_bits = 64;
        double score = 1e9;
    };
    std::vector<PartialQR> partials;
    partials.reserve(64U);

    auto push_partial = [&](const PartialQR& p) {
        if (partials.size() < 64U) {
            partials.push_back(p);
            return;
        }
        std::size_t worst_i = 0U;
        for (std::size_t i = 1U; i < partials.size(); ++i) {
            if (partials[i].score > partials[worst_i].score) worst_i = i;
        }
        if (p.score < partials[worst_i].score) partials[worst_i] = p;
    };

    auto scan_qr_for_target = [&](uint64_t T_eff, uint64_t lift_d, int cd, std::size_t max_scan) {
        const int div_extra = (lift_d > 1ULL) ? (1 + cd) : 0;
        const std::size_t lim = std::min(divs.size(), max_scan);
        for (std::size_t di = 0; di < lim; ++di) {
            const uint64_t u = divs[di].u;
            const int cu = static_cast<int>(divs[di].cu);
            if (u >= T_eff || cu + div_extra + 2 >= best_ops) continue;
            const uint64_t max_q = value_limit / u;
            uint64_t q = T_eff / u;
            uint64_t rem = T_eff - q * u;
            bool neg = false;
            if (rem > (u >> 1) && q < max_q) {
                ++q;
                rem = q * u - T_eff;
                neg = true;
            }
            if (q == 0ULL || q > max_q) continue;

            auto eval_qr = [&](uint64_t q_try, uint64_t rem_try, bool neg_try) {
                if (q_try == 0ULL || q_try > max_q) return;
                const int cq = (q_try == 1ULL) ? 0 : lookup_cost(q_try);
                const int mul_op = (q_try > 1ULL) ? 1 : 0;
                const int add_op = (rem_try > 0ULL) ? 1 : 0;

                if (cq >= 0) {
                    const int cr = (rem_try == 0ULL) ? 0 : lookup_cost(rem_try);
                    if (cr >= 0 && cu + cq + cr + mul_op + add_op + div_extra < best_ops) {
                        std::vector<StepOp> raw;
                        bool ok = append_val(u, raw);
                        uint64_t prod = u;
                        if (ok && q_try > 1ULL) {
                            ok = append_val(q_try, raw) && eval_op(OP_MUL, u, q_try, value_limit, prod);
                            if (ok) raw.push_back(StepOp{OP_MUL, u, q_try, prod});
                        }
                        uint64_t cur = prod;
                        if (ok && rem_try > 0ULL) {
                            const Op rop = neg_try ? OP_SUB : OP_ADD;
                            ok = append_val(rem_try, raw) && eval_op(rop, prod, rem_try, value_limit, cur) && (cur == T_eff);
                            if (ok) raw.push_back(StepOp{rop, prod, rem_try, cur});
                        } else if (ok && cur != T_eff) {
                            ok = false;
                        }
                        if (ok && lift_d > 1ULL) {
                            uint64_t out = 0ULL;
                            ok = append_val(lift_d, raw) && eval_op(OP_DIV, cur, lift_d, value_limit, out) && (out == T);
                            if (ok) raw.push_back(StepOp{OP_DIV, cur, lift_d, out});
                        }
                        if (ok) consider(raw, lift_d > 1ULL, 1);
                    } else if (rem_try > 0ULL && cu + cq + mul_op + add_op + div_extra + 2 < best_ops) {
                        const int rb = bit_len(rem_try);
                        const int bcost = cu + cq + mul_op + add_op + div_extra;
                        const double sc = static_cast<double>(bcost) + 0.30 * static_cast<double>(rb);
                        push_partial(PartialQR{u, q_try, rem_try, lift_d, neg_try, false, bcost, rb, sc});
                    }
                } else if (rem_try > 0ULL && q_try > 1ULL && bit_len(q_try) <= std::max(24, B / 2 + 4)) {
                    const int cr = lookup_cost(rem_try);
                    if (cr >= 0 && cu + cr + mul_op + add_op + div_extra + 2 < best_ops) {
                        const int qb = bit_len(q_try);
                        const int bcost = cu + cr + mul_op + add_op + div_extra;
                        const double sc = static_cast<double>(bcost) + 0.30 * static_cast<double>(qb);
                        push_partial(PartialQR{u, q_try, rem_try, lift_d, neg_try, true, bcost, qb, sc});
                    }
                }
            };

            eval_qr(q, rem, neg);
            // For cheap divisors (cu <= 1), also test the opposite quotient bracket!
            if (cu <= 1 && rem > 0ULL && best_ops > 4) {
                if (neg && q > 1ULL) {
                    eval_qr(q - 1ULL, u - rem, false);
                } else if (!neg && q < max_q) {
                    eval_qr(q + 1ULL, u - rem, true);
                }
            }
            if (best_ops <= 4) return;
        }
    };

    // Direct 1-stage QR-MITM scan on T
    scan_qr_for_target(T, 1ULL, 0, divs.size());

    // Overshoot-QR-MITM scan on T * d <= L when headroom >= 2x!
    if (best_ops > 5 && !lift_divs.empty()) {
        const std::size_t per_lift_scan = std::max<std::size_t>(4000U, divs.size() / std::max<std::size_t>(2U, lift_divs.size()));
        for (const auto& ld : lift_divs) {
            if (best_ops <= 5) break;
            scan_qr_for_target(T * ld.first, ld.first, ld.second, per_lift_scan);
        }
    }

    if (best_ops <= 6) return commit_best();

    // ---- Stage 2: 2-Stage Exact Residual QR Closer on top partial (u, q, r) hits ----
    if (!partials.empty()) {
        std::sort(partials.begin(), partials.end(), [](const PartialQR& a, const PartialQR& b) {
            return a.score < b.score;
        });
        const std::size_t n_try = std::min<std::size_t>(partials.size(), 24U);
        for (std::size_t pi = 0; pi < n_try; ++pi) {
            const auto& p = partials[pi];
            const int rem_bud = best_ops - 1 - p.base_cost;
            if (rem_bud < 1) continue;

            const uint64_t residual = p.close_q ? p.q : p.r;
            std::vector<StepOp> res_steps;
            if (!close_small_residual_qr_d3(
                    residual, value_limit, k_set, sorted_k_avail,
                    cached_d3, pool_ripped, rem_bud, res_steps)) {
                continue;
            }

            const uint64_t T_eff = T * p.lift_d;
            std::vector<StepOp> raw;
            bool ok = append_val(p.u, raw);
            if (ok) {
                if (p.close_q) {
                    for (const auto& s : res_steps) raw.push_back(s);
                } else if (p.q > 1ULL) {
                    ok = append_val(p.q, raw);
                }
            }
            uint64_t prod = p.u;
            if (ok && p.q > 1ULL) {
                ok = eval_op(OP_MUL, p.u, p.q, value_limit, prod);
                if (ok) raw.push_back(StepOp{OP_MUL, p.u, p.q, prod});
            }
            uint64_t cur = prod;
            if (ok && p.r > 0ULL) {
                if (p.close_q) {
                    ok = append_val(p.r, raw);
                } else {
                    for (const auto& s : res_steps) raw.push_back(s);
                }
                if (ok) {
                    const Op rop = p.neg ? OP_SUB : OP_ADD;
                    ok = eval_op(rop, prod, p.r, value_limit, cur) && (cur == T_eff);
                    if (ok) raw.push_back(StepOp{rop, prod, p.r, cur});
                }
            }
            if (ok && p.lift_d > 1ULL) {
                uint64_t out = 0ULL;
                ok = append_val(p.lift_d, raw) && eval_op(OP_DIV, cur, p.lift_d, value_limit, out) && (out == T);
                if (ok) raw.push_back(StepOp{OP_DIV, cur, p.lift_d, out});
            }
            if (ok) consider(raw, p.lift_d > 1ULL, 2);
            if (best_ops <= 7) break;
        }
    }

    if (best_ops <= budget_ops) return commit_best();

    // ---- Stage 3: Unconditional exact fallback ONLY when caller allows large budget (ColdBasis) ----
    if (budget_ops >= 96) {
        std::vector<uint64_t> tmp_pool = sorted_k_avail;
        std::vector<StepOp> fb_steps;
        if (close_target_exact(T, value_limit, tmp_pool, fb_steps)) {
            consider(fb_steps, false, 3);
            if (best_ops <= budget_ops) return commit_best();
        }
    }

    return res;
}

// ============================================================================
// DAG Anatomy & Monotone Macro Rip-Out Slicing
// ============================================================================

DagAnatomy analyze_dag(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    DagAnatomy anat{};
    anat.unique_targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) anat.unique_targets.push_back(static_cast<uint64_t>(t));
    std::sort(anat.unique_targets.begin(), anat.unique_targets.end());
    anat.unique_targets.erase(
        std::unique(anat.unique_targets.begin(), anat.unique_targets.end()),
        anat.unique_targets.end());

    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int n_ops = std::max(0, N - S);
    const int M = static_cast<int>(anat.unique_targets.size());

    anat.total_ops = n_ops;
    anat.reach.assign(static_cast<std::size_t>(N), TargetBits{});
    anat.out_deg.assign(static_cast<std::size_t>(N), 0);
    anat.decile.assign(static_cast<std::size_t>(N), -1);
    anat.excl_ops.assign(static_cast<std::size_t>(M), 0);
    anat.ops_per_decile.fill(0);

    std::unordered_map<uint64_t, int> t_to_idx;
    t_to_idx.reserve(static_cast<std::size_t>(M) * 2U + 8U);
    for (int ti = 0; ti < M; ++ti) {
        t_to_idx[anat.unique_targets[static_cast<std::size_t>(ti)]] = ti;
    }

    for (int u = S; u < N; ++u) {
        const int dec = (n_ops > 0) ? std::min(9, ((u - S) * 10) / n_ops) : 0;
        anat.decile[static_cast<std::size_t>(u)] = dec;
        ++anat.ops_per_decile[static_cast<std::size_t>(dec)];
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (nd.pred_a >= 0) ++anat.out_deg[static_cast<std::size_t>(nd.pred_a)];
        if (nd.pred_b >= 0 && nd.pred_b != nd.pred_a) ++anat.out_deg[static_cast<std::size_t>(nd.pred_b)];
    }

    for (int u = N - 1; u >= 0; --u) {
        auto it = t_to_idx.find(dag.nodes[static_cast<std::size_t>(u)].val);
        if (it != t_to_idx.end() && it->second < 128) {
            anat.reach[static_cast<std::size_t>(u)].set(it->second);
        }
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (!nd.is_start) {
            if (nd.pred_a >= 0) {
                anat.reach[static_cast<std::size_t>(nd.pred_a)] |= anat.reach[static_cast<std::size_t>(u)];
            }
            if (nd.pred_b >= 0) {
                anat.reach[static_cast<std::size_t>(nd.pred_b)] |= anat.reach[static_cast<std::size_t>(u)];
            }
        }
    }

    for (int u = S; u < N; ++u) {
        const TargetBits& rb = anat.reach[static_cast<std::size_t>(u)];
        if (rb.count() == 1) {
            const int ti = (rb.lo != 0ULL) ? std::countr_zero(rb.lo) : (64 + std::countr_zero(rb.hi));
            if (ti >= 0 && ti < M) ++anat.excl_ops[static_cast<std::size_t>(ti)];
        }
    }
    return anat;
}

SsaDag rip_target_subset_dag(
    const SsaDag& dag,
    const DagAnatomy& anat,
    const TargetBits& rip_targets_mask,
    int& out_ripped_ops) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    SsaDag keep{};
    keep.n_starts = S;
    keep.nodes.reserve(static_cast<std::size_t>(N));
    std::vector<int> remap(static_cast<std::size_t>(N), -1);

    out_ripped_ops = 0;
    for (int u = 0; u < N; ++u) {
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (nd.is_start) {
            remap[static_cast<std::size_t>(u)] = static_cast<int>(keep.nodes.size());
            keep.nodes.push_back(nd);
            continue;
        }
        if (anat.reach[static_cast<std::size_t>(u)].is_subset_of(rip_targets_mask)) {
            ++out_ripped_ops;
            continue;
        }
        DagNode c = nd;
        c.pred_a = remap[static_cast<std::size_t>(nd.pred_a)];
        c.pred_b = remap[static_cast<std::size_t>(nd.pred_b)];
        remap[static_cast<std::size_t>(u)] = static_cast<int>(keep.nodes.size());
        keep.nodes.push_back(c);
    }
    return keep;
}

// Upgrade 3: Surgical 2..6 target rip neighborhoods (SingleHubCluster, WorstConePair, DecilePrefixRip)
bool select_macro_rip_targets(
    const SsaDag& dag,
    const DagAnatomy& anat,
    MacroNeighborhood neigh,
    uint64_t seed,
    TargetBits& out_mask,
    std::vector<uint64_t>& out_targets) {
    out_mask = TargetBits{};
    out_targets.clear();

    const int M = std::min(static_cast<int>(anat.unique_targets.size()), 128);
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    if (M == 0 || N <= S) return false;

    std::unordered_set<uint64_t> start_vals;
    for (int u = 0; u < S; ++u) start_vals.insert(dag.nodes[static_cast<std::size_t>(u)].val);

    std::vector<int> eligible;
    for (int ti = 0; ti < M; ++ti) {
        if (start_vals.count(anat.unique_targets[static_cast<std::size_t>(ti)]) == 0U) {
            eligible.push_back(ti);
        }
    }
    if (eligible.empty()) return false;

    std::mt19937_64 rng(seed);
    const int max_batch = std::min<int>(static_cast<int>(eligible.size()), 6);
    const int min_batch = std::min<int>(static_cast<int>(eligible.size()), 2);
    const int target_k = (max_batch <= min_batch)
                             ? max_batch
                             : (min_batch + static_cast<int>(rng() % static_cast<uint64_t>(max_batch - min_batch + 1)));

    std::vector<int> picked;

    if (neigh == MacroNeighborhood::DecilePrefixRip) {
        const int dec_lo = static_cast<int>(rng() % 3ULL);
        const int dec_hi = std::min(5, dec_lo + 2 + static_cast<int>(rng() % 2ULL));
        std::vector<std::pair<double, int>> t_scores;
        t_scores.reserve(eligible.size());
        for (int ti : eligible) {
            double sc = 0.0;
            for (int u = S; u < N; ++u) {
                const int dec = anat.decile[static_cast<std::size_t>(u)];
                if (dec < dec_lo || dec > dec_hi) continue;
                const TargetBits& rb = anat.reach[static_cast<std::size_t>(u)];
                if (rb.test(ti)) {
                    sc += 1.0 / static_cast<double>(std::max(1, rb.count()));
                }
            }
            sc += static_cast<double>(rng() & 511ULL) * 0.008;
            t_scores.push_back({sc, ti});
        }
        std::sort(t_scores.begin(), t_scores.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        const int k_use = std::min<int>(static_cast<int>(t_scores.size()), std::max(3, target_k));
        for (int i = 0; i < k_use; ++i) picked.push_back(t_scores[static_cast<std::size_t>(i)].second);
    } else if (neigh == MacroNeighborhood::SingleHubCluster) {
        // Surgical single-hub cluster rip: pick a real hub (out_deg >= 2) in Deciles 0..7
        // covering 2..6 targets (or subsample 2..6 highest-cost targets from a slightly larger hub).
        std::vector<int> tight_hubs;
        std::vector<int> wider_hubs;
        for (int u = S; u < N; ++u) {
            const int rc = anat.reach[static_cast<std::size_t>(u)].count();
            const int dec = anat.decile[static_cast<std::size_t>(u)];
            if (anat.out_deg[static_cast<std::size_t>(u)] >= 2 && dec <= 7) {
                if (rc >= 2 && rc <= 6) tight_hubs.push_back(u);
                else if (rc >= 7 && rc <= 16) wider_hubs.push_back(u);
            }
        }
        int chosen_h = -1;
        if (!tight_hubs.empty() && ((rng() % 10ULL) < 8ULL || wider_hubs.empty())) {
            chosen_h = tight_hubs[static_cast<std::size_t>(rng() % tight_hubs.size())];
        } else if (!wider_hubs.empty()) {
            chosen_h = wider_hubs[static_cast<std::size_t>(rng() % wider_hubs.size())];
        }
        if (chosen_h >= 0) {
            const TargetBits& h_reach = anat.reach[static_cast<std::size_t>(chosen_h)];
            for (int ti : eligible) {
                if (h_reach.test(ti)) picked.push_back(ti);
            }
            if (static_cast<int>(picked.size()) > 6) {
                // Prioritize highest exclusive-cost targets within this hub's cluster
                std::sort(picked.begin(), picked.end(), [&](int a, int b) {
                    const int ea = anat.excl_ops[static_cast<std::size_t>(a)];
                    const int eb = anat.excl_ops[static_cast<std::size_t>(b)];
                    if (ea != eb) return ea > eb;
                    return a < b;
                });
                const std::size_t keep_n = static_cast<std::size_t>(3 + static_cast<int>(rng() % 4ULL));
                if (picked.size() > keep_n + 2U) {
                    std::shuffle(picked.begin(), picked.begin() + static_cast<std::ptrdiff_t>(keep_n + 2U), rng);
                }
                picked.resize(std::min(picked.size(), keep_n));
            }
        }
        if (picked.empty()) {
            std::vector<int> shuf = eligible;
            std::shuffle(shuf.begin(), shuf.end(), rng);
            picked.assign(shuf.begin(), shuf.begin() + target_k);
        }
    } else {
        // WorstConePair: surgical 2..5 highest exclusive-cost targets biased to Deciles 0..6
        std::vector<std::pair<double, int>> ranked;
        ranked.reserve(eligible.size());
        for (int ti : eligible) {
            double early_bonus = 0.0;
            for (int u = S; u < N; ++u) {
                if (anat.decile[static_cast<std::size_t>(u)] <= 6 &&
                    anat.reach[static_cast<std::size_t>(u)].count() == 1 &&
                    anat.reach[static_cast<std::size_t>(u)].test(ti)) {
                    early_bonus += 0.35;
                }
            }
            double sc = static_cast<double>(anat.excl_ops[static_cast<std::size_t>(ti)]) +
                        early_bonus + static_cast<double>(rng() % 450ULL) * 0.01;
            ranked.push_back({sc, ti});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        const int k_use = std::min<int>(static_cast<int>(ranked.size()), std::clamp(target_k, 2, 5));
        // Sample from top (k_use + 4) so consecutive moves explore distinct worst-cone pairs/triples
        const int pool_n = std::min<int>(static_cast<int>(ranked.size()), k_use + 4);
        std::vector<int> top_ids;
        top_ids.reserve(static_cast<std::size_t>(pool_n));
        for (int i = 0; i < pool_n; ++i) top_ids.push_back(ranked[static_cast<std::size_t>(i)].second);
        std::shuffle(top_ids.begin(), top_ids.end(), rng);
        for (int i = 0; i < k_use; ++i) picked.push_back(top_ids[static_cast<std::size_t>(i)]);
    }

    for (int ti : picked) {
        out_mask.set(ti);
        out_targets.push_back(anat.unique_targets[static_cast<std::size_t>(ti)]);
    }
    return !out_targets.empty();
}

// ============================================================================
// Standalone / ColdBasis Joint Multi-Target Synthesis Engine
// ============================================================================

bool synthesize_targets_jointly(
    const santa2026::Puzzle& puzzle,
    const std::vector<uint64_t>& k_base,
    const std::vector<uint64_t>& targets_to_build,
    uint64_t ram_budget_bytes,
    int d3_pool_cap,
    int beam_width,
    int threads,
    double time_limit_sec,
    uint64_t seed,
    std::vector<StepOp>& out_steps,
    MoveStats& io_stats) {
    out_steps.clear();
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int n_threads = resolve_omp_threads(threads);
    const int bw = std::clamp(beam_width, 1, 16);

    std::vector<uint64_t> base_sorted;
    base_sorted.reserve(k_base.size());
    for (uint64_t v : k_base) {
        if (v >= 1ULL && v <= L) base_sorted.push_back(v);
    }
    std::sort(base_sorted.begin(), base_sorted.end());
    base_sorted.erase(std::unique(base_sorted.begin(), base_sorted.end()), base_sorted.end());

    std::vector<uint64_t> initial_rem;
    for (uint64_t t : targets_to_build) {
        if (t >= 1ULL && t <= L && !std::binary_search(base_sorted.begin(), base_sorted.end(), t)) {
            initial_rem.push_back(t);
        }
    }
    std::sort(initial_rem.begin(), initial_rem.end());
    initial_rem.erase(std::unique(initial_rem.begin(), initial_rem.end()), initial_rem.end());
    if (initial_rem.empty()) return true;

    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    struct BeamState {
        std::vector<uint64_t> pool;
        std::vector<StepOp> steps;
        std::vector<uint64_t> rem;
        double score = 0.0;
    };

    auto apply_steps_to_state = [&](const BeamState& st, const std::vector<StepOp>& add) -> BeamState {
        BeamState nxt = st;
        for (const auto& s : add) {
            if (!std::binary_search(nxt.pool.begin(), nxt.pool.end(), s.out)) {
                nxt.steps.push_back(s);
                auto it = std::lower_bound(nxt.pool.begin(), nxt.pool.end(), s.out);
                nxt.pool.insert(it, s.out);
            }
        }
        std::vector<uint64_t> still_rem;
        still_rem.reserve(nxt.rem.size());
        for (uint64_t t : nxt.rem) {
            if (!std::binary_search(nxt.pool.begin(), nxt.pool.end(), t)) still_rem.push_back(t);
        }
        nxt.rem = std::move(still_rem);
        double rem_est = 0.0;
        for (uint64_t t : nxt.rem) rem_est += est_target_cost(t, nxt.pool, L) * 0.28;
        nxt.score = static_cast<double>(nxt.steps.size()) + rem_est;
        return nxt;
    };

    std::vector<BeamState> beam;
    beam.push_back(BeamState{base_sorted, {}, initial_rem, 0.0});

    bool have_complete = false;
    std::vector<StepOp> best_complete_steps;
    int best_complete_ops = std::numeric_limits<int>::max();

    ExactD3Table d3;
    RevFrontier rev;
    std::mt19937_64 rng(seed);
    const std::vector<uint8_t> no_ripped;

    const int max_rounds = std::min(96, static_cast<int>(initial_rem.size()) * 7 + 16);

    for (int round = 0; round < max_rounds && !beam.empty(); ++round) {
        if (elapsed() >= time_limit_sec * 0.90) break;

        std::vector<BeamState> next_beam;
        std::unordered_set<uint64_t> seen_fp;
        seen_fp.reserve(static_cast<std::size_t>(bw) * 16U + 16U);

        auto push_candidate = [&](BeamState&& st) {
            if (st.rem.empty()) {
                const int ops = static_cast<int>(st.steps.size());
                if (!have_complete || ops < best_complete_ops) {
                    have_complete = true;
                    best_complete_ops = ops;
                    best_complete_steps = std::move(st.steps);
                }
                return;
            }
            if (have_complete && static_cast<int>(st.steps.size()) >= best_complete_ops) return;
            const uint64_t fp = fingerprint_pool_and_rem(st.pool, st.rem);
            if (seen_fp.insert(fp).second) {
                next_beam.push_back(std::move(st));
            }
        };

        for (std::size_t bi = 0; bi < beam.size(); ++bi) {
            if (elapsed() >= time_limit_sec * 0.90) break;
            const BeamState& st = beam[bi];

            const bool do_full_d3 = (round == 0) || (bi == 0U && (round % 3 == 0) && elapsed() < time_limit_sec * 0.65);
            const int eff_cap = do_full_d3 ? d3_pool_cap : std::min(d3_pool_cap, 44);
            std::vector<uint64_t> d3_pool = select_d3_pool(st.pool, puzzle.starting_values, st.rem, L, eff_cap);

            const uint64_t build_ram = do_full_d3 ? ram_budget_bytes
                                                  : std::min<uint64_t>(ram_budget_bytes, uint64_t{256} << 20);
            const std::size_t max_d2 = do_full_d3 ? 2500000U : 350000U;
            d3.build(d3_pool, L, build_ram, do_full_d3, n_threads, max_d2);
            ++io_stats.d3_builds;
            if (d3.stats().total_entries > io_stats.d3_max_entries) {
                io_stats.d3_max_entries = d3.stats().total_entries;
            }
            if (d3.stats().table_bytes > io_stats.d3_table_bytes) {
                io_stats.d3_table_bytes = d3.stats().table_bytes;
            }

            RevFrontierConfig rcfg{};
            rcfg.enable_overshoot_div = true;
            rcfg.enable_overshoot_multi_qr = true;
            rcfg.enable_rev2 = do_full_d3;
            rcfg.max_rev1_per_target = do_full_d3 ? 180U : 96U;
            rcfg.max_rev2_per_target = do_full_d3 ? 900U : 320U;
            rcfg.max_d2_qr_divisors = do_full_d3 ? 32000U : 6000U;
            rev.build(st.rem, d3, rcfg, no_ripped, &st.pool);

            std::vector<SynthHit> all_hits = rev.intersect_with_d3(d3, 48U, no_ripped, &st.pool);
            std::vector<SynthHit> qr_hits;
            std::vector<HubSuggestion> qr_hubs;
            rev.scan_multi_qr(d3, rcfg, n_threads, qr_hits, qr_hubs, no_ripped, &st.pool);
            for (auto& h : qr_hits) all_hits.push_back(std::move(h));

            std::sort(all_hits.begin(), all_hits.end(), [](const SynthHit& a, const SynthHit& b) {
                const double ra = a.ops_per_target();
                const double rb = b.ops_per_target();
                if (std::abs(ra - rb) > 1e-9) return ra < rb;
                const int ca = std::popcount(a.target_mask);
                const int cb = std::popcount(b.target_mask);
                if (ca != cb) return ca > cb;
                return a.net_ops < b.net_ops;
            });

            bool committed_exact = false;
            if (!all_hits.empty()) {
                const std::size_t branch_hits = std::min<std::size_t>(all_hits.size(), 2U);
                for (std::size_t hi = 0; hi < branch_hits; ++hi) {
                    const auto& h = all_hits[hi];
                    const bool is_multi = std::popcount(h.target_mask) >= 2;
                    if (h.ops_per_target() <= (is_multi ? 8.0 : 6.5) || round >= max_rounds / 2) {
                        if (h.kind == HIT_DIRECT_D3 || h.kind == HIT_REV1_D3 || h.kind == HIT_REV2_D3) {
                            ++io_stats.d3_direct_hits;
                        } else if (h.kind == HIT_OVERSHOOT_DIV) {
                            ++io_stats.overshoot_div_hits;
                        } else if (h.kind == HIT_MULTI_BRIDGE) {
                            ++io_stats.rev_multi_bridge_hits;
                        } else if (h.kind == HIT_MULTI_QR_SINGLE) {
                            ++io_stats.multi_qr_single_hits;
                        } else if (h.kind == HIT_MULTI_QR_PAIR) {
                            ++io_stats.multi_qr_pair_hits;
                            if (h.uses_overshoot_div) ++io_stats.overshoot_multi_qr_hits;
                        }
                        if (h.uses_overshoot_div && h.kind != HIT_OVERSHOOT_DIV) {
                            ++io_stats.overshoot_div_hits;
                        }
                        push_candidate(apply_steps_to_state(st, h.steps));
                        committed_exact = true;
                    }
                }
            }

            if (!committed_exact || bi == 0U) {
                std::vector<StepOp> hub_cands;
                std::unordered_set<uint64_t> hub_seen;
                hub_cands.reserve(2048U);
                hub_seen.reserve(4096U);

                auto add_hub_step = [&](const StepOp& s) {
                    if (s.out == 0ULL || s.out > L) return;
                    if (std::binary_search(st.pool.begin(), st.pool.end(), s.out)) return;
                    if (hub_seen.insert(s.out).second) hub_cands.push_back(s);
                };

                for (const auto& hs : qr_hubs) {
                    std::vector<StepOp> hs_steps;
                    if (d3.reconstruct(hs.val, hs_steps) && !hs_steps.empty()) {
                        add_hub_step(hs_steps[0]);
                    }
                }

                const auto& d1 = d3.d1_entries();
                const auto& kp = d3.pool();
                for (const auto& e : d1) {
                    RevSlot rsl{};
                    if (rev.find(e.val, rsl)) {
                        add_hub_step(StepOp{static_cast<Op>(e.op), kp[e.ka], kp[e.kb], e.val});
                    }
                }

                uint64_t max_p = st.pool.empty() ? 1ULL : st.pool.back();
                uint64_t max_t = st.rem.back();
                if (max_p < max_t / 4ULL) {
                    const std::size_t top_n = std::min<std::size_t>(st.pool.size(), 10U);
                    for (std::size_t a = st.pool.size() - top_n; a < st.pool.size(); ++a) {
                        for (std::size_t b = a; b < st.pool.size(); ++b) {
                            uint64_t out = 0ULL;
                            if (eval_op(OP_MUL, st.pool[a], st.pool[b], L, out)) {
                                add_hub_step(StepOp{OP_MUL, st.pool[a], st.pool[b], out});
                            }
                            if (eval_op(OP_ADD, st.pool[a], st.pool[b], L, out)) {
                                add_hub_step(StepOp{OP_ADD, st.pool[a], st.pool[b], out});
                            }
                        }
                    }
                }

                if (!d1.empty() && hub_cands.size() < 1536U) {
                    const std::size_t stride = std::max<std::size_t>(1U, d1.size() / 1200U);
                    for (std::size_t i = 0; i < d1.size() && hub_cands.size() < 1536U; i += stride) {
                        const auto& e = d1[i];
                        add_hub_step(StepOp{static_cast<Op>(e.op), kp[e.ka], kp[e.kb], e.val});
                    }
                }

                if (!hub_cands.empty()) {
                    const std::size_t m_rem = st.rem.size();
                    std::vector<double> base_cost(m_rem, 0.0);
                    for (std::size_t ti = 0; ti < m_rem; ++ti) {
                        base_cost[ti] = est_target_cost(st.rem[ti], st.pool, L);
                    }

                    const int n_cands = static_cast<int>(hub_cands.size());
                    std::vector<double> cand_gain(static_cast<std::size_t>(n_cands), -1e9);

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 32)
#endif
                    for (int ci = 0; ci < n_cands; ++ci) {
                        const uint64_t h = hub_cands[static_cast<std::size_t>(ci)].out;
                        double total_gain = 0.0;
                        int improved_targets = 0;

                        RevSlot rsl{};
                        if (rev.find(h, rsl)) {
                            const int n_hit = std::popcount(rsl.target_mask);
                            const double rev_w = (rsl.best.cost == 0U) ? 14.0
                                                 : (rsl.best.cost == 1U ? 6.5 : 3.0);
                            total_gain += rev_w * static_cast<double>(n_hit);
                            if (n_hit >= 2) total_gain += 4.5 * static_cast<double>(n_hit - 1);
                            improved_targets += n_hit;
                        }

                        for (std::size_t ti = 0; ti < m_rem; ++ti) {
                            const uint64_t T = st.rem[ti];
                            const double d_new = pair_residual_dist(T, h, L);
                            if (d_new < base_cost[ti]) {
                                total_gain += (base_cost[ti] - d_new);
                                ++improved_targets;
                            }
                            if (h >= 2ULL && h <= L / T) {
                                const uint64_t lifted = T * h;
                                if (d3.contains(lifted)) {
                                    total_gain += 4.0;
                                    ++improved_targets;
                                }
                            }
                        }

                        if (improved_targets >= 2) {
                            total_gain += 0.65 * static_cast<double>(improved_targets - 1);
                        }
                        cand_gain[static_cast<std::size_t>(ci)] = total_gain;
                    }

                    std::vector<int> order(static_cast<std::size_t>(n_cands));
                    std::iota(order.begin(), order.end(), 0);
                    const int take = std::min(n_cands, std::max(2, bw));
                    std::partial_sort(
                        order.begin(),
                        order.begin() + take,
                        order.end(),
                        [&](int a, int b) {
                            return cand_gain[static_cast<std::size_t>(a)] >
                                   cand_gain[static_cast<std::size_t>(b)];
                        });

                    for (int k = 0; k < take; ++k) {
                        std::vector<StepOp> one{hub_cands[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])]};
                        push_candidate(apply_steps_to_state(st, one));
                    }
                }
            }
        }

        if (next_beam.empty()) break;
        std::sort(next_beam.begin(), next_beam.end(), [](const BeamState& a, const BeamState& b) {
            if (a.rem.size() != b.rem.size() && (a.rem.empty() || b.rem.empty())) {
                return a.rem.size() < b.rem.size();
            }
            return a.score < b.score;
        });
        if (static_cast<int>(next_beam.size()) > bw) {
            next_beam.resize(static_cast<std::size_t>(bw));
        }
        beam = std::move(next_beam);
        (void)rng();
    }

    if (!have_complete) {
        if (beam.empty()) return false;
        BeamState best = beam[0];
        std::sort(best.rem.begin(), best.rem.end());
        for (uint64_t t : best.rem) {
            QrCloseResult qr = close_target_qr_d3(t, L, best.pool, d3, no_ripped, 128, best.steps, 20000);
            if (!qr.ok) return false;
            ++io_stats.qr_closer_calls;
            io_stats.qr_closer_total_ops += qr.ops_added;
            if (qr.used_overshoot) ++io_stats.qr_closer_overshoot_hits;
        }
        best_complete_steps = std::move(best.steps);
        have_complete = true;
    }

    out_steps = std::move(best_complete_steps);
    return have_complete;
}

bool splice_steps_onto_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& base_dag,
    const std::vector<StepOp>& steps,
    SsaDag& out_dag) {
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    SsaDag combined = base_dag;
    std::unordered_map<uint64_t, int> val_to_node;
    val_to_node.reserve(base_dag.nodes.size() * 2U + steps.size() * 2U + 16U);
    for (int u = 0; u < static_cast<int>(combined.nodes.size()); ++u) {
        const uint64_t v = combined.nodes[static_cast<std::size_t>(u)].val;
        if (val_to_node.find(v) == val_to_node.end()) val_to_node[v] = u;
    }

    for (const auto& st : steps) {
        if (val_to_node.find(st.out) != val_to_node.end()) continue;
        auto ita = val_to_node.find(st.a);
        auto itb = val_to_node.find(st.b);
        if (ita == val_to_node.end() || itb == val_to_node.end()) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(st.op, st.a, st.b, L, chk) || chk != st.out) return false;
        const int nid = static_cast<int>(combined.nodes.size());
        combined.nodes.push_back(DagNode{st.out, ita->second, itb->second, st.op, false});
        val_to_node[st.out] = nid;
    }

    for (int64_t t : puzzle.targets) {
        if (val_to_node.find(static_cast<uint64_t>(t)) == val_to_node.end()) return false;
    }

    out_dag = run_cse(puzzle, combined);
    return true;
}

// ============================================================================
// JointBasisSolver Implementation (JointBasis-QR-v2)
// ============================================================================

JointBasisSolver::JointBasisSolver(const SolverConfig& cfg) : cfg_(cfg) {
    resolved_threads_ = resolve_omp_threads(cfg_.threads);
    if (cfg_.explicit_ram_bytes > 0ULL) {
        ram_budget_bytes_ = cfg_.explicit_ram_bytes;
    } else {
        ram_budget_bytes_ = parse_ram_budget_bytes(cfg_.ram_gb_spec);
    }
    resolved_d3_pool_cap_ = resolve_d3_pool_cap(cfg_.d3_pool_cap, ram_budget_bytes_);
}

void JointBasisSolver::rebuild_puzzle_cache(
    const santa2026::Puzzle& puzzle,
    const SsaDag& best_dag,
    const DagAnatomy& anat,
    ExactD3Table& cached_d3,
    std::vector<CachedMultiQRSeed>& cached_qr_seeds,
    MoveStats& io_stats) {
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    std::vector<uint64_t> d3_pool = select_cached_d3_pool(puzzle, best_dag, anat, resolved_d3_pool_cap_);
    cached_d3.build(d3_pool, L, ram_budget_bytes_, true, resolved_threads_, 3000000U);

    ++io_stats.d3_builds;
    io_stats.cached_d3_entries = cached_d3.stats().total_entries;
    io_stats.cached_d3_build_sec += cached_d3.stats().build_time_sec;
    if (cached_d3.stats().total_entries > io_stats.d3_max_entries) {
        io_stats.d3_max_entries = cached_d3.stats().total_entries;
    }
    if (cached_d3.stats().table_bytes > io_stats.d3_table_bytes) {
        io_stats.d3_table_bytes = cached_d3.stats().table_bytes;
    }

    // Run puzzle-wide 100% sqrt(T)-band MultiQR + Overshoot-MultiQR pre-scan across ALL non-start targets!
    cached_qr_seeds.clear();
    std::unordered_set<uint64_t> start_vals;
    for (int64_t sv : puzzle.starting_values) start_vals.insert(static_cast<uint64_t>(sv));

    std::vector<uint64_t> all_targets;
    for (uint64_t t : anat.unique_targets) {
        if (start_vals.count(t) == 0U) all_targets.push_back(t);
    }
    if (all_targets.size() < 2U) return;

    // Mask out targets themselves from cached_d3 pool during pre-scan so we discover genuine
    // non-circular MultiQR collisions from internal hubs!
    std::unordered_set<uint64_t> target_set(all_targets.begin(), all_targets.end());
    std::vector<uint8_t> target_ripped(cached_d3.pool().size(), 0U);
    for (std::size_t i = 0; i < cached_d3.pool().size(); ++i) {
        if (target_set.count(cached_d3.pool()[i]) != 0U) target_ripped[i] = 1U;
    }

    std::vector<uint64_t> k_non_target;
    k_non_target.reserve(best_dag.nodes.size());
    for (const auto& nd : best_dag.nodes) {
        if (target_set.count(nd.val) == 0U) k_non_target.push_back(nd.val);
    }
    std::sort(k_non_target.begin(), k_non_target.end());
    k_non_target.erase(std::unique(k_non_target.begin(), k_non_target.end()), k_non_target.end());

    RevFrontier rev;
    RevFrontierConfig rcfg{};
    rcfg.enable_overshoot_div = true;
    rcfg.enable_overshoot_multi_qr = true;
    rcfg.enable_rev2 = false;
    rcfg.max_rev1_per_target = 64U;
    rcfg.max_d2_qr_divisors = 100000U;
    rev.build(all_targets, cached_d3, rcfg, target_ripped, &k_non_target);

    std::vector<SynthHit> qr_hits;
    std::vector<HubSuggestion> qr_hubs;
    rev.scan_multi_qr(cached_d3, rcfg, resolved_threads_, qr_hits, qr_hubs, target_ripped, &k_non_target);

    for (const auto& h : qr_hits) {
        if (h.kind == HIT_MULTI_QR_PAIR) {
            ++io_stats.multi_qr_pair_hits;
            if (h.uses_overshoot_div) ++io_stats.overshoot_multi_qr_hits;
            CachedMultiQRSeed sd{};
            for (std::size_t ti = 0; ti < all_targets.size() && ti < 64U; ++ti) {
                if ((h.target_mask & (uint64_t{1} << ti)) != 0ULL) {
                    sd.target_vals.push_back(all_targets[ti]);
                }
            }
            if (sd.target_vals.size() >= 2U) {
                sd.steps = h.steps;
                sd.net_ops = h.net_ops;
                sd.uses_overshoot = h.uses_overshoot_div;
                cached_qr_seeds.push_back(std::move(sd));
            }
        } else if (h.kind == HIT_MULTI_QR_SINGLE) {
            ++io_stats.multi_qr_single_hits;
        }
    }

    if (cfg_.verbose) {
        std::cerr << "[cache-d3] " << puzzle.id
                  << " pool=" << cached_d3.pool().size()
                  << " d2=" << cached_d3.stats().d2_count
                  << " total=" << cached_d3.stats().total_entries
                  << " build_dt=" << cached_d3.stats().build_time_sec << "s"
                  << " qr_pair_seeds=" << cached_qr_seeds.size()
                  << " odiv_qr=" << io_stats.overshoot_multi_qr_hits << "\n";
    }
}

bool JointBasisSolver::run_cached_macro_step(
    const santa2026::Puzzle& puzzle,
    MacroNeighborhood neigh,
    double step_time_sec,
    uint64_t step_seed,
    const ExactD3Table& cached_d3,
    const std::vector<CachedMultiQRSeed>& cached_qr_seeds,
    std::vector<santa2026::Instruction>& io_best_prog,
    santa2026::VerifyResult& io_best_vr,
    SsaDag& io_best_dag,
    MoveStats& io_stats) {
    NeighborhoodStats& nstats =
        (neigh == MacroNeighborhood::DecilePrefixRip)
            ? io_stats.decile_prefix
            : ((neigh == MacroNeighborhood::SingleHubCluster)
                   ? io_stats.multi_hub
                   : ((neigh == MacroNeighborhood::MultiQRPairRip) ? io_stats.multi_qr_pair : io_stats.worst_cone));

    ++io_stats.lns_attempts;
    ++nstats.attempts;

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const DagAnatomy anat = analyze_dag(puzzle, io_best_dag);
    std::mt19937_64 rng(step_seed);

    TargetBits rip_mask{};
    std::vector<uint64_t> rip_targets;
    const CachedMultiQRSeed* active_qr_seed = nullptr;

    if (neigh == MacroNeighborhood::MultiQRPairRip && !cached_qr_seeds.empty()) {
        // Collision-guided rip: directly rip the exact 2 targets of a proven MultiQR / Overshoot-MultiQR hit
        // (+ 0..2 high-cost partner targets to unlock hub sharing!)
        const std::size_t pick_cap = std::min<std::size_t>(cached_qr_seeds.size(), 24U);
        active_qr_seed = &cached_qr_seeds[static_cast<std::size_t>(rng() % pick_cap)];

        std::unordered_map<uint64_t, int> t_to_idx;
        for (int ti = 0; ti < static_cast<int>(anat.unique_targets.size()) && ti < 128; ++ti) {
            t_to_idx[anat.unique_targets[static_cast<std::size_t>(ti)]] = ti;
        }
        for (uint64_t tv : active_qr_seed->target_vals) {
            auto it = t_to_idx.find(tv);
            if (it != t_to_idx.end() && !rip_mask.test(it->second)) {
                rip_mask.set(it->second);
                rip_targets.push_back(tv);
            }
        }
        // Optionally add 0..2 extra targets with high exclusive cost
        const int extra_n = static_cast<int>(rng() % 3ULL);
        if (extra_n > 0) {
            std::vector<std::pair<int, int>> extras;
            for (int ti = 0; ti < static_cast<int>(anat.unique_targets.size()) && ti < 128; ++ti) {
                if (!rip_mask.test(ti) && anat.excl_ops[static_cast<std::size_t>(ti)] >= 4) {
                    extras.push_back({anat.excl_ops[static_cast<std::size_t>(ti)], ti});
                }
            }
            std::sort(extras.begin(), extras.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            const std::size_t e_pool = std::min<std::size_t>(extras.size(), 8U);
            if (e_pool > 0U) {
                std::shuffle(extras.begin(), extras.begin() + static_cast<std::ptrdiff_t>(e_pool), rng);
                for (int e = 0; e < extra_n && static_cast<std::size_t>(e) < e_pool; ++e) {
                    const int ti = extras[static_cast<std::size_t>(e)].second;
                    rip_mask.set(ti);
                    rip_targets.push_back(anat.unique_targets[static_cast<std::size_t>(ti)]);
                }
            }
        }
    }

    if (rip_targets.empty()) {
        const MacroNeighborhood eff_n =
            (neigh == MacroNeighborhood::MultiQRPairRip)
                ? ((rng() & 1ULL) ? MacroNeighborhood::SingleHubCluster : MacroNeighborhood::WorstConePair)
                : neigh;
        if (!select_macro_rip_targets(io_best_dag, anat, eff_n, step_seed, rip_mask, rip_targets)) {
            return false;
        }
    }

    int ripped_ops = 0;
    SsaDag keep_dag = rip_target_subset_dag(io_best_dag, anat, rip_mask, ripped_ops);
    if (ripped_ops < 2) return false;

    // Build sorted K_avail from surviving DAG nodes + O(1) pool_ripped provenance mask (ZERO D3 rebuild!)
    std::vector<uint64_t> k_avail;
    k_avail.reserve(keep_dag.nodes.size());
    for (const auto& nd : keep_dag.nodes) k_avail.push_back(nd.val);
    std::sort(k_avail.begin(), k_avail.end());
    k_avail.erase(std::unique(k_avail.begin(), k_avail.end()), k_avail.end());

    SmallHashSet64 k_avail_set;
    k_avail_set.build(k_avail);

    std::vector<uint8_t> pool_ripped(cached_d3.pool().size(), 0U);
    for (std::size_t i = 0; i < cached_d3.pool().size(); ++i) {
        if (!k_avail_set.contains(cached_d3.pool()[i])) {
            pool_ripped[i] = 1U;
        }
    }

    // Filter out any target that happens to remain in k_avail
    std::vector<uint64_t> need_targets;
    need_targets.reserve(rip_targets.size());
    for (uint64_t t : rip_targets) {
        if (!k_avail_set.contains(t)) need_targets.push_back(t);
    }
    if (need_targets.empty()) return false;

    // Maximum step budget to be competitive for packer (cand_dag.num_ops() <= io_best_vr.length + 2)
    const int base_dag_ops = keep_dag.num_ops();
    const int max_new_ops = std::max(4, (io_best_vr.length + 2) - base_dag_ops);

    // Local RevFrontier + 100% sqrt(T)-band MultiQR + Overshoot-MultiQR on the 2..6 ripped targets (ZERO D3 rebuild!)
    RevFrontier rev;
    RevFrontierConfig rcfg{};
    rcfg.enable_overshoot_div = true;
    rcfg.enable_overshoot_multi_qr = true;
    rcfg.enable_rev2 = true;
    rcfg.max_rev1_per_target = 128U;
    rcfg.max_rev2_per_target = 400U;
    rcfg.max_d2_qr_divisors = 24000U;
    rev.build(need_targets, cached_d3, rcfg, pool_ripped, &k_avail);

    std::vector<SynthHit> local_hits = rev.intersect_with_d3(cached_d3, 24U, pool_ripped, &k_avail);
    std::vector<SynthHit> qr_hits;
    std::vector<HubSuggestion> qr_hubs;
    rev.scan_multi_qr(cached_d3, rcfg, resolved_threads_, qr_hits, qr_hubs, pool_ripped, &k_avail);
    for (auto& h : qr_hits) {
        if (h.kind == HIT_MULTI_QR_PAIR) {
            ++io_stats.multi_qr_pair_hits;
            if (h.uses_overshoot_div) ++io_stats.overshoot_multi_qr_hits;
        } else if (h.kind == HIT_MULTI_QR_SINGLE) {
            ++io_stats.multi_qr_single_hits;
        }
        if (h.uses_overshoot_div) ++io_stats.overshoot_div_hits;
        local_hits.push_back(std::move(h));
    }
    for (const auto& h : local_hits) {
        if (h.kind == HIT_DIRECT_D3 || h.kind == HIT_REV1_D3 || h.kind == HIT_REV2_D3) {
            ++io_stats.d3_direct_hits;
        } else if (h.kind == HIT_OVERSHOOT_DIV) {
            ++io_stats.overshoot_div_hits;
        } else if (h.kind == HIT_MULTI_BRIDGE) {
            ++io_stats.rev_multi_bridge_hits;
        }
    }

    std::sort(local_hits.begin(), local_hits.end(), [](const SynthHit& a, const SynthHit& b) {
        const int ca = std::popcount(a.target_mask);
        const int cb = std::popcount(b.target_mask);
        const double ra = a.ops_per_target();
        const double rb = b.ops_per_target();
        if (std::abs(ra - rb) > 1e-9) return ra < rb;
        if (ca != cb) return ca > cb;
        return a.net_ops < b.net_ops;
    });

    // Evaluate up to 5 fast completion trajectories and pick the fewest net ops!
    bool have_best_traj = false;
    int best_traj_ops = max_new_ops + 1;
    bool best_traj_odiv = false;
    std::vector<StepOp> best_traj_steps;

    auto eval_trajectory = [&](const std::vector<StepOp>& seed_steps,
                               bool seed_odiv,
                               const std::vector<uint64_t>& order) {
        std::vector<uint64_t> cur_k = k_avail;
        std::vector<StepOp> cur_steps;
        cur_steps.reserve(static_cast<std::size_t>(max_new_ops + 4));
        bool used_odiv = seed_odiv;

        // Verify and apply seed_steps against cur_k
        for (const auto& s : seed_steps) {
            if (!std::binary_search(cur_k.begin(), cur_k.end(), s.a) ||
                !std::binary_search(cur_k.begin(), cur_k.end(), s.b)) {
                return;
            }
            uint64_t chk = 0ULL;
            if (!eval_op(s.op, s.a, s.b, L, chk) || chk != s.out) return;
            if (!std::binary_search(cur_k.begin(), cur_k.end(), s.out)) {
                cur_steps.push_back(s);
                auto it = std::lower_bound(cur_k.begin(), cur_k.end(), s.out);
                cur_k.insert(it, s.out);
            }
        }
        if (static_cast<int>(cur_steps.size()) >= best_traj_ops) return;

        // Close every remaining unsatisfied target via fast sqrt(T) QR-MITM + Overshoot-QR-MITM + 2-stage QR!
        for (std::size_t idx = 0; idx < order.size(); ++idx) {
            const uint64_t T = order[idx];
            if (std::binary_search(cur_k.begin(), cur_k.end(), T)) continue;
            const int rem_budget = (best_traj_ops - 1) - static_cast<int>(cur_steps.size());
            if (rem_budget <= 0) return;

            QrCloseResult qr = close_target_qr_d3(
                T, L, cur_k, cached_d3, pool_ripped, rem_budget, cur_steps, 45000);
            if (!qr.ok) return;
            ++io_stats.qr_closer_calls;
            io_stats.qr_closer_total_ops += qr.ops_added;
            if (qr.used_overshoot) {
                ++io_stats.qr_closer_overshoot_hits;
                used_odiv = true;
            }
            if (static_cast<int>(cur_steps.size()) >= best_traj_ops) return;
        }

        const int total_ops = static_cast<int>(cur_steps.size());
        if (total_ops < best_traj_ops) {
            have_best_traj = true;
            best_traj_ops = total_ops;
            best_traj_odiv = used_odiv;
            best_traj_steps = std::move(cur_steps);
        }
    };

    std::vector<uint64_t> asc_order = need_targets;
    std::sort(asc_order.begin(), asc_order.end());
    std::vector<uint64_t> desc_order = asc_order;
    std::reverse(desc_order.begin(), desc_order.end());

    // Trajectory 0: Pre-scanned MultiQR seed (when running MultiQRPairRip)
    if (active_qr_seed != nullptr) {
        eval_trajectory(active_qr_seed->steps, active_qr_seed->uses_overshoot, asc_order);
    }
    // Trajectories 1 & 2: Top 2 local exact hits (MultiQR pair / MultiBridge / Overshoot-Div / D3)
    const std::size_t n_hit_try = std::min<std::size_t>(local_hits.size(), 2U);
    for (std::size_t hi = 0; hi < n_hit_try; ++hi) {
        eval_trajectory(local_hits[hi].steps, local_hits[hi].uses_overshoot_div, asc_order);
    }
    // Trajectory 3: Direct close_target_qr_d3 ascending
    eval_trajectory({}, false, asc_order);
    // Trajectory 4: Direct close_target_qr_d3 descending (large-target hub first)
    if (asc_order.size() >= 2U) {
        eval_trajectory({}, false, desc_order);
    }
    // Trajectory 5: Best MultiQR-suggested intermediate hub first (if available and not already in k_avail)
    if (!qr_hubs.empty()) {
        std::vector<StepOp> hub_steps;
        if (cached_d3.reconstruct_allowed(qr_hubs[0].val, pool_ripped, hub_steps) && !hub_steps.empty()) {
            eval_trajectory(hub_steps, false, asc_order);
        }
    }

    if (!have_best_traj) return false;

    SsaDag cand_dag{};
    if (!splice_steps_onto_dag(puzzle, keep_dag, best_traj_steps, cand_dag)) return false;

    // Pass ANY candidate with new_ops <= best_ops + 2 straight to reg_packer!
    const int R = puzzle.registers;
    if (cand_dag.num_ops() > io_best_vr.length + 2) return false;

    ++io_stats.candidates_reaching_packer;

    std::vector<santa2026::Instruction> cprog;
    santa2026::VerifyResult cvr{};
    PackReport prep{};
    const double pack_ms = std::clamp(step_time_sec * 180.0, 180.0, 1200.0);
    if (!pack_dag_to_registers(
            puzzle, cand_dag, step_seed + 131071ULL, cfg_.max_remat_ops,
            cprog, cvr, prep, pack_ms, false)) {
        return false;
    }
    if (prep.remat_ops_added > 0) io_stats.packer_remat_used += prep.remat_ops_added;
    if (prep.c1_ops_saved > 0) io_stats.packer_c1_saved += prep.c1_ops_saved;

    if (!cvr.valid || cvr.peak_live_regs > R) return false;
    const bool op_win = (cvr.length < io_best_vr.length);
    const bool peak_win = (cvr.length == io_best_vr.length && cvr.peak_live_regs < io_best_vr.peak_live_regs);
    if (!op_win && !peak_win) return false;

    const int saved = io_best_vr.length - cvr.length;
    const int pk_drop = (cvr.peak_live_regs < io_best_vr.peak_live_regs) ? 1 : 0;

    io_best_prog = std::move(cprog);
    io_best_vr = std::move(cvr);
    if (!lift_program_to_dag(puzzle, io_best_prog, io_best_dag)) {
        io_best_dag = std::move(cand_dag);
    } else {
        io_best_dag = run_dce(puzzle, io_best_dag);
    }

    ++io_stats.lns_accepts;
    io_stats.lns_ops_saved += std::max(0, saved);
    io_stats.lns_peak_drops += pk_drop;
    if (best_traj_odiv && saved > 0) io_stats.overshoot_div_ops_saved += saved;
    ++nstats.accepts;
    nstats.ops_saved += std::max(0, saved);
    nstats.peak_drops += pk_drop;
    return true;
}

bool JointBasisSolver::run_single_macro_step(
    const santa2026::Puzzle& puzzle,
    MacroNeighborhood neigh,
    double step_time_sec,
    uint64_t step_seed,
    std::vector<santa2026::Instruction>& io_best_prog,
    santa2026::VerifyResult& io_best_vr,
    SsaDag& io_best_dag,
    MoveStats& io_stats) {
    ExactD3Table cached_d3;
    std::vector<CachedMultiQRSeed> qr_seeds;
    const DagAnatomy anat = analyze_dag(puzzle, io_best_dag);
    rebuild_puzzle_cache(puzzle, io_best_dag, anat, cached_d3, qr_seeds, io_stats);
    return run_cached_macro_step(
        puzzle, neigh, step_time_sec, step_seed, cached_d3, qr_seeds,
        io_best_prog, io_best_vr, io_best_dag, io_stats);
}

SolverResult JointBasisSolver::solve(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog) {
    SolverResult res{};
    res.ram_budget_bytes = ram_budget_bytes_;
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    if (cfg_.mode == SolveMode::ColdBasis || init_prog.empty()) {
        std::vector<uint64_t> k0;
        k0.reserve(puzzle.starting_values.size());
        for (int64_t sv : puzzle.starting_values) k0.push_back(static_cast<uint64_t>(sv));

        std::vector<uint64_t> t_all;
        t_all.reserve(puzzle.targets.size());
        for (int64_t t : puzzle.targets) t_all.push_back(static_cast<uint64_t>(t));

        std::vector<StepOp> synth_steps;
        const bool ok_s = synthesize_targets_jointly(
            puzzle, k0, t_all,
            ram_budget_bytes_, resolved_d3_pool_cap_, cfg_.beam_width, resolved_threads_,
            cfg_.time_budget_sec * 0.75, cfg_.seed, synth_steps, res.stats);
        if (!ok_s) {
            res.error = "ColdBasis synthesis failed";
            res.elapsed_sec = elapsed();
            return res;
        }

        SsaDag start_dag{};
        start_dag.n_starts = static_cast<int>(puzzle.starting_values.size());
        for (int64_t sv : puzzle.starting_values) {
            start_dag.nodes.push_back(DagNode{static_cast<uint64_t>(sv), -1, -1, OP_ADD, true});
        }
        SsaDag full_dag{};
        if (!splice_steps_onto_dag(puzzle, start_dag, synth_steps, full_dag)) {
            res.error = "ColdBasis DAG splice failed";
            res.elapsed_sec = elapsed();
            return res;
        }

        PackReport prep{};
        const double pack_ms = std::max(400.0, (cfg_.time_budget_sec - elapsed()) * 800.0);
        if (!pack_dag_to_registers(
                puzzle, full_dag, cfg_.seed + 31337ULL, cfg_.max_remat_ops,
                res.program, res.vr, prep, pack_ms, false)) {
            res.error = "ColdBasis 48-register packing failed (peak=" + std::to_string(prep.peak_before) + ")";
            res.elapsed_sec = elapsed();
            return res;
        }
        res.stats.packer_remat_used += prep.remat_ops_added;
        res.stats.packer_c1_saved += prep.c1_ops_saved;
        res.ok = res.vr.valid && res.vr.peak_live_regs <= puzzle.registers;
        res.init_ops = res.vr.length;
        res.init_peak = res.vr.peak_live_regs;
        res.best_ops = res.vr.length;
        res.best_peak = res.vr.peak_live_regs;
        res.elapsed_sec = elapsed();
        return res;
    }

    // ---- Mode 1: JointBasis-QR-v2 Cached Macro-LNS ----
    santa2026::VerifyResult best_vr = santa2026::verify_program(puzzle, init_prog, true);
    if (!best_vr.valid) {
        res.error = "Invalid init program: " + best_vr.error;
        res.elapsed_sec = elapsed();
        return res;
    }

    std::vector<santa2026::Instruction> best_prog = init_prog;
    res.init_ops = best_vr.length;
    res.init_peak = best_vr.peak_live_regs;

    // Step 0: Quick Phase C1 clone re-merge check on init program
    uint64_t lns_seed = cfg_.seed;
    const int c1_init_saved = run_phase_c1_clone_remerge(
        puzzle, best_prog, best_vr, lns_seed, std::min(0.30, cfg_.time_budget_sec * 0.05));
    if (c1_init_saved > 0) {
        res.stats.packer_c1_saved += c1_init_saved;
        res.stats.lns_ops_saved += c1_init_saved;
    }

    SsaDag best_dag{};
    if (!lift_program_to_dag(puzzle, best_prog, best_dag)) {
        res.error = "Failed to lift init program to SSA DAG";
        res.elapsed_sec = elapsed();
        return res;
    }
    best_dag = run_dce(puzzle, best_dag);

    // Upgrade 1: Build puzzle-level cached ExactD3Table + puzzle-wide MultiQR collision cache ONCE!
    ExactD3Table cached_d3;
    std::vector<CachedMultiQRSeed> cached_qr_seeds;
    {
        const DagAnatomy init_anat = analyze_dag(puzzle, best_dag);
        rebuild_puzzle_cache(puzzle, best_dag, init_anat, cached_d3, cached_qr_seeds, res.stats);
    }
    int ops_at_last_cache = best_vr.length;
    double time_at_last_cache = elapsed();

    // Surgical 2..6 target neighborhood schedule:
    //   MultiQRPairRip (35%), SingleHubCluster (30%), WorstConePair (30%), DecilePrefixRip (5%)
    constexpr std::array<MacroNeighborhood, 20> kSchedule = {
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::SingleHubCluster,
        MacroNeighborhood::WorstConePair,
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::SingleHubCluster,
        MacroNeighborhood::WorstConePair,
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::SingleHubCluster,
        MacroNeighborhood::WorstConePair,
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::SingleHubCluster,
        MacroNeighborhood::WorstConePair,
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::SingleHubCluster,
        MacroNeighborhood::WorstConePair,
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::SingleHubCluster,
        MacroNeighborhood::WorstConePair,
        MacroNeighborhood::MultiQRPairRip,
        MacroNeighborhood::DecilePrefixRip
    };

    int iter = 0;
    while (elapsed() < cfg_.time_budget_sec * 0.96) {
        const double rem_sec = cfg_.time_budget_sec - elapsed();
        if (rem_sec < 0.15) break;

        const MacroNeighborhood neigh = kSchedule[static_cast<std::size_t>(iter) % kSchedule.size()];
        const double slice_sec = std::min(rem_sec * 0.85, 4.0);
        const uint64_t step_seed = splitmix64(cfg_.seed + static_cast<uint64_t>(iter) * 0x9e3779b97f4a7c15ULL);

        const bool won = run_cached_macro_step(
            puzzle, neigh, slice_sec, step_seed, cached_d3, cached_qr_seeds,
            best_prog, best_vr, best_dag, res.stats);

        if (won) {
            if (cfg_.verbose) {
                std::cerr << "[qr-v2-lns] " << puzzle.id << " iter=" << iter
                          << " ops=" << best_vr.length << " (delta=" << (best_vr.length - res.init_ops) << ")"
                          << " pk=" << best_vr.peak_live_regs
                          << " packer=" << res.stats.candidates_reaching_packer
                          << " accepts=" << res.stats.lns_accepts
                          << " elapsed=" << elapsed() << "s\n";
            }
            // Refresh cached ExactD3Table ONLY when best_ops strictly improved meaningfully & ample time remains!
            const int ops_drop = ops_at_last_cache - best_vr.length;
            const double since_cache = elapsed() - time_at_last_cache;
            if ((ops_drop >= 3 || (ops_drop >= 1 && since_cache >= 120.0)) &&
                rem_sec > std::max(60.0, cached_d3.stats().build_time_sec * 4.0)) {
                const DagAnatomy cur_anat = analyze_dag(puzzle, best_dag);
                rebuild_puzzle_cache(puzzle, best_dag, cur_anat, cached_d3, cached_qr_seeds, res.stats);
                ops_at_last_cache = best_vr.length;
                time_at_last_cache = elapsed();
            }
        }
        ++iter;
    }

    res.vr = santa2026::verify_program(puzzle, best_prog, true);
    res.ok = res.vr.valid && res.vr.peak_live_regs <= puzzle.registers;
    if (res.ok) {
        res.program = std::move(best_prog);
        res.best_ops = res.vr.length;
        res.best_peak = res.vr.peak_live_regs;
    } else {
        res.program = init_prog;
        res.vr = santa2026::verify_program(puzzle, init_prog, true);
        res.ok = res.vr.valid;
        res.best_ops = res.vr.length;
        res.best_peak = res.vr.peak_live_regs;
    }
    res.elapsed_sec = elapsed();
    return res;
}

}  // namespace joint_basis_d3
