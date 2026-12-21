#pragma once

// Clean-room ValueDag, Joint Hcub/Exact-D1-D2 Small-Constant Synthesizer,
// Binary/NAF-Prefix-Harvesting Atom Chain Constructor, and reg_sched/verifier wrapper.

#include "common.hpp"
#include "nt.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_inv {

struct ValueDag {
    uint64_t limit = 0;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> vals;
    std::unordered_set<uint64_t> vset;

    void init(const PuzzleData& pz) {
        limit = pz.value_limit;
        starts = pz.starts;
        vals.clear();
        vset.clear();
        vset.reserve(512);
        vals.reserve(512);
        for (uint64_t s : starts) {
            if (vset.insert(s).second) vals.push_back(s);
        }
    }

    void init_from_values(const PuzzleData& pz, const std::vector<uint64_t>& seed_vals) {
        init(pz);
        for (uint64_t v : seed_vals) {
            if (v >= 1 && v <= limit && vset.insert(v).second) {
                vals.push_back(v);
            }
        }
    }

    bool has(uint64_t x) const noexcept {
        return vset.find(x) != vset.end();
    }

    bool insert_unchecked(uint64_t x) {
        if (x == 0 || x > limit) return false;
        if (vset.insert(x).second) {
            vals.push_back(x);
            return true;
        }
        return false;
    }

    // O(|V|) exact D1 check: can x be produced in 1 op (+, -, *, exact /) from current V?
    bool is_d1(uint64_t x) const noexcept {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        for (uint64_t u : vals) {
            // u + v = x
            if (x > u && has(x - u)) return true;
            // v - u = x => v = u + x
            uint64_t sum = 0;
            if (safe_add(u, x, limit, sum) && has(sum)) return true;
            // u - v = x => v = u - x
            if (u > x && has(u - x)) return true;
            // u * v = x
            if (u > 1 && (x % u) == 0 && has(x / u)) return true;
            // u / v = x => v = u / x
            if (u >= x && (u % x) == 0 && has(u / x)) return true;
            // v / u = x => v = u * x
            uint64_t prod = 0;
            if (u > 1 && safe_mul(x, u, limit, prod) && has(prod)) return true;
        }
        // Special: x == 1 via u / u for any u in V
        if (x == 1 && !vals.empty()) return true;
        return false;
    }

    // Emit x in 1 op if is_d1(x); returns true if x is now in V
    bool try_d1(uint64_t x) {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        if (!is_d1(x)) return false;
        insert_unchecked(x);
        return true;
    }

    // Ensure 1 is in V (1 op via s0 / s0 if needed)
    void ensure_one() {
        if (!has(1) && !vals.empty()) {
            insert_unchecked(1);
        }
    }

    // Ensure 2 is in V (prefer D1 from V, else 1+1)
    void ensure_two() {
        if (has(2)) return;
        if (try_d1(2)) return;
        ensure_one();
        try_d1(2);
    }

    // Collect inverse-D1 candidates m such that x can be formed in 1 op from m and V (or m op m)
    void collect_inv_d1(uint64_t x, std::vector<uint64_t>& out, std::size_t max_out = 280) const {
        out.clear();
        if (x == 0 || x > limit) return;
        // Self-ops: m + m = x, m * m = x
        if ((x & 1ULL) == 0 && x / 2 >= 1) out.push_back(x / 2);
        uint64_t sq = isqrt_u64(x);
        if (sq >= 2 && sq * sq == x) out.push_back(sq);

        for (uint64_t u : vals) {
            if (out.size() >= max_out) break;
            if (x > u) out.push_back(x - u);
            uint64_t s = 0;
            if (safe_add(u, x, limit, s)) out.push_back(s);
            if (u > x) out.push_back(u - x);
            if (u > 1 && (x % u) == 0) out.push_back(x / u);
            if (u > 1) {
                uint64_t p = 0;
                if (safe_mul(x, u, limit, p)) out.push_back(p);
            }
            if (u > x && (u % x) == 0) out.push_back(u / x);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

    // Try 2-op exact D2 synthesis for x, choosing intermediate m maximizing hits in bonus_pool
    bool try_d2(uint64_t x, const std::unordered_set<uint64_t>* bonus_pool = nullptr) {
        if (try_d1(x)) return true;
        std::vector<uint64_t> inv;
        collect_inv_d1(x, inv, 320);

        uint64_t best_m = 0;
        int best_sc = -1;
        for (uint64_t m : inv) {
            if (m == 0 || m > limit || has(m)) continue;
            if (!is_d1(m)) continue;
            int sc = 0;
            if (bonus_pool != nullptr && bonus_pool->count(m)) sc += 50;
            if (m <= 4096) sc += 5;
            if ((m & (m - 1)) == 0) sc += 2;
            if (sc > best_sc) {
                best_sc = sc;
                best_m = m;
                if (best_sc >= 55) break;
            }
        }
        if (best_m != 0) {
            insert_unchecked(best_m);
            insert_unchecked(x);
            return true;
        }
        return false;
    }

    // Fast estimated op cost to synthesize x from current V (0, 1, 2, or heuristic >= 3)
    int est_cost(uint64_t x) const noexcept {
        if (x == 0 || x > limit) return 100;
        if (has(x)) return 0;
        if (is_d1(x)) return 1;
        // Quick check for x = 2^k * u or small offset from V
        int best = bit_len(x) + 2;
        for (uint64_t u : vals) {
            if (u == 0) continue;
            if (u <= x) {
                uint64_t d = x - u;
                if (d <= 64) best = std::min(best, 2 + (is_d1(d) ? 0 : 1));
            } else {
                uint64_t d = u - x;
                if (d <= 64) best = std::min(best, 2 + (is_d1(d) ? 0 : 1));
            }
            if (u >= 2 && u <= x) {
                auto [q, r] = signed_divmod(x, u);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 65536 && ar <= 65536) {
                    int c = (q == 1 ? 0 : (has(q) ? 1 : (is_d1(q) ? 2 : 3 + bit_len(q) / 3))) +
                            (ar == 0 ? 0 : (has(ar) ? 1 : (is_d1(ar) ? 2 : 3 + bit_len(ar) / 3)));
                    if (c < best) best = c;
                }
            }
        }
        return std::max(2, best);
    }

    // Guaranteed binary/NAF fallback synthesizer for any 1 <= x <= limit
    void synth_binary_fallback(uint64_t x) {
        if (x == 0 || x > limit || has(x)) return;
        if (try_d1(x)) return;
        ensure_one();
        if (x == 1) return;
        ensure_two();
        if (try_d1(x)) return;

        // Build top-down binary/NAF chain
        int bl = bit_len(x);
        // Find highest prefix already in V
        uint64_t cur = 1;
        int start_bit = bl - 2;
        for (int s = 1; s < bl; ++s) {
            uint64_t pref = x >> s;
            if (pref >= 1 && has(pref)) {
                cur = pref;
                start_bit = s - 1;
                break;
            }
            if (pref + 1 <= limit && has(pref + 1)) {
                // Only use pref+1 if s == 1 so (pref+1)*2 - ... is simple
                if (s == 1) {
                    uint64_t dbl = (pref + 1) * 2ULL;
                    if (dbl <= limit) {
                        insert_unchecked(dbl);
                        if (dbl > x && (dbl - x) == 1) {
                            insert_unchecked(x);
                            return;
                        }
                    }
                }
            }
        }
        for (int b = start_bit; b >= 0; --b) {
            uint64_t nxt = cur * 2ULL;
            if (nxt <= limit && !has(nxt)) insert_unchecked(nxt);
            cur = nxt;
            if ((x >> b) & 1ULL) {
                uint64_t nxt1 = cur + 1ULL;
                if (nxt1 <= limit && !has(nxt1)) insert_unchecked(nxt1);
                cur = nxt1;
            }
        }
    }

    // Smart recursive synthesizer for any integer 1 <= x <= limit
    void synth_number(
        uint64_t x,
        const std::unordered_set<uint64_t>* want_pool = nullptr,
        int depth = 0) {
        if (x == 0 || x > limit || has(x)) return;
        if (try_d1(x)) return;
        if (try_d2(x, want_pool)) return;
        if (depth >= 8 || x <= 16) {
            synth_binary_fallback(x);
            return;
        }

        // Evaluate 1-level structured reductions:
        // (1) x = q * u +- r using existing u in V (preferring u >= 2)
        // (2) x = f * g (exact factorization for x <= 10^9)
        // (3) x = (x * b) / b via small b in V or <= 12
        // (4) x = (x >> s) * 2^s +- r with prefix in V or want_pool
        enum class Kind { None, MulAdd, Factor, Prefix };
        Kind best_kind = Kind::None;
        uint64_t best_a = 0, best_b = 0;
        int64_t best_r = 0;
        int best_score = bit_len(x) + 3;  // beat naive binary

        // (1) Affine from existing u in V
        for (uint64_t u : vals) {
            if (u < 2 || u > x * 2ULL) continue;
            auto [q, r] = signed_divmod(x, u);
            if (q == 0 || q == x) continue;
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q >= x || ar >= x) continue;
            u128 qu = static_cast<u128>(q) * u;
            if (qu > limit) continue;
            int sc = 0;
            if (q > 1) sc += (has(q) ? 1 : (is_d1(q) ? 2 : 2 + bit_len(q) / 2));
            if (ar > 0) sc += (has(ar) ? 1 : (is_d1(ar) ? 2 : 2 + bit_len(ar) / 2));
            if (want_pool != nullptr && q > 1 && want_pool->count(q)) sc -= 1;
            if (want_pool != nullptr && ar > 0 && want_pool->count(ar)) sc -= 1;
            if (sc < best_score) {
                best_score = sc;
                best_kind = Kind::MulAdd;
                best_a = u;
                best_b = q;
                best_r = r;
            }
        }

        // (2) Exact factorization split for moderate x
        if (x <= 1000000000ULL && x >= 12) {
            auto facs = factorize_u64(x);
            if (facs.size() > 1 || (facs.size() == 1 && facs[0].second > 1)) {
                // Find balanced divisor near sqrt(x) or already in V / want_pool
                uint64_t sq = isqrt_u64(x);
                std::vector<uint64_t> divs = {1};
                for (const auto& [p, e] : facs) {
                    std::size_t sz = divs.size();
                    uint64_t pw = 1;
                    for (int k = 1; k <= e; ++k) {
                        pw *= p;
                        for (std::size_t i = 0; i < sz && divs.size() < 256; ++i) {
                            divs.push_back(divs[i] * pw);
                        }
                    }
                }
                for (uint64_t f : divs) {
                    if (f < 2 || f > sq) continue;
                    uint64_t g = x / f;
                    if (g < 2 || g >= x) continue;
                    int sc = 1 + (has(f) ? 0 : (is_d1(f) ? 1 : 2 + bit_len(f) / 2)) +
                             (has(g) ? 0 : (is_d1(g) ? 1 : 2 + bit_len(g) / 2));
                    if (want_pool != nullptr && want_pool->count(f)) sc -= 1;
                    if (want_pool != nullptr && want_pool->count(g)) sc -= 1;
                    if (sc < best_score) {
                        best_score = sc;
                        best_kind = Kind::Factor;
                        best_a = f;
                        best_b = g;
                        best_r = 0;
                    }
                }
            }
        }

        // (3) Binary/NAF prefix anchor in want_pool
        if (want_pool != nullptr && x >= 64) {
            int bl = bit_len(x);
            for (int s = 1; s <= bl - 4; ++s) {
                uint64_t p0 = x >> s;
                uint64_t pow2 = 1ULL << s;
                for (int dp = 0; dp <= 1; ++dp) {
                    uint64_t p = p0 + static_cast<uint64_t>(dp);
                    if (p < 8 || !want_pool->count(p)) continue;
                    u128 prod = static_cast<u128>(p) * pow2;
                    if (prod > limit) continue;
                    int64_t r = static_cast<int64_t>(x) - static_cast<int64_t>(prod);
                    uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                    if (ar >= x / 2ULL) continue;
                    int sc = (has(p) ? 0 : 2 + bit_len(p) / 2) +
                             (has(pow2) ? 1 : std::min(s, 2 + bit_len(pow2) / 3)) +
                             (ar == 0 ? 0 : (has(ar) ? 1 : 2 + bit_len(ar) / 2)) - 2;
                    if (sc < best_score) {
                        best_score = sc;
                        best_kind = Kind::Prefix;
                        best_a = p;
                        best_b = pow2;
                        best_r = r;
                    }
                }
            }
        }

        if (best_kind == Kind::MulAdd) {
            if (best_b > 1) synth_number(best_b, want_pool, depth + 1);
            uint64_t prod = best_a * best_b;
            if (!has(prod) && prod <= limit) {
                if (best_b > 1) insert_unchecked(prod);
            }
            if (best_r != 0) {
                uint64_t ar = static_cast<uint64_t>(best_r < 0 ? -best_r : best_r);
                synth_number(ar, want_pool, depth + 1);
            }
            if (!try_d1(x)) synth_binary_fallback(x);
            return;
        }
        if (best_kind == Kind::Factor) {
            synth_number(best_a, want_pool, depth + 1);
            synth_number(best_b, want_pool, depth + 1);
            if (!try_d1(x)) synth_binary_fallback(x);
            return;
        }
        if (best_kind == Kind::Prefix) {
            synth_number(best_a, want_pool, depth + 1);
            if (best_b > 1) synth_number(best_b, want_pool, depth + 1);
            uint64_t prod = best_a * best_b;
            if (prod <= limit && !has(prod)) insert_unchecked(prod);
            if (best_r != 0) {
                uint64_t ar = static_cast<uint64_t>(best_r < 0 ? -best_r : best_r);
                synth_number(ar, want_pool, depth + 1);
            }
            if (!try_d1(x)) synth_binary_fallback(x);
            return;
        }

        synth_binary_fallback(x);
    }

    // Joint Hcub / Exact-D1-D2 multi-target small-constant synthesizer
    void synth_small_batch(
        const std::vector<uint64_t>& wanted_in,
        const std::unordered_set<uint64_t>& bonus_pool) {
        std::vector<uint64_t> rem;
        rem.reserve(wanted_in.size());
        for (uint64_t x : wanted_in) {
            if (x >= 1 && x <= limit && !has(x)) rem.push_back(x);
        }
        std::sort(rem.begin(), rem.end());
        rem.erase(std::unique(rem.begin(), rem.end()), rem.end());

        std::unordered_set<uint64_t> want_set = bonus_pool;
        for (uint64_t x : rem) want_set.insert(x);

        int guard = 0;
        while (!rem.empty() && guard < 2000) {
            ++guard;
            // 1) Drain all 0-op and 1-op targets until fixed point
            bool progressed = true;
            while (progressed) {
                progressed = false;
                std::vector<uint64_t> next_rem;
                for (uint64_t x : rem) {
                    if (try_d1(x)) {
                        progressed = true;
                    } else {
                        next_rem.push_back(x);
                    }
                }
                rem.swap(next_rem);
            }
            if (rem.empty()) break;

            // 2) Hcub multi-hit D2 search: find D1 intermediate m hitting >= 2 targets in rem
            std::unordered_map<uint64_t, int> hit_cnt;
            std::vector<uint64_t> inv;
            std::size_t scan_lim = std::min<std::size_t>(rem.size(), 48);
            for (std::size_t idx = 0; idx < scan_lim; ++idx) {
                collect_inv_d1(rem[idx], inv, 160);
                for (uint64_t m : inv) {
                    if (m >= 1 && m <= limit && !has(m)) {
                        hit_cnt[m]++;
                    }
                }
            }

            uint64_t best_m = 0;
            int best_score = 0;
            // Check candidates with >= 2 hits first (or 1 hit + in bonus_pool)
            std::vector<std::pair<int, uint64_t>> ranked;
            ranked.reserve(hit_cnt.size());
            for (const auto& [m, cnt] : hit_cnt) {
                int sc = cnt * 10 + (bonus_pool.count(m) ? 6 : 0);
                if (cnt >= 2 || bonus_pool.count(m)) {
                    ranked.push_back({sc, m});
                }
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            std::size_t check_lim = std::min<std::size_t>(ranked.size(), 120);
            for (std::size_t k = 0; k < check_lim; ++k) {
                uint64_t m = ranked[k].second;
                if (is_d1(m)) {
                    best_m = m;
                    best_score = ranked[k].first;
                    break;
                }
            }

            if (best_m != 0 && best_score >= 16) {
                insert_unchecked(best_m);
                continue;
            }

            // 3) Synthesize the smallest remaining target (using D2 or prefix/factor chain)
            uint64_t x = rem.front();
            rem.erase(rem.begin());
            synth_number(x, &want_set, 0);
        }
    }

    // Joint Binary/NAF-Prefix-Harvesting Atom Chain Constructor:
    // Builds atom while deliberately aligning intermediate nodes with m_want (multipliers/residuals)
    int synth_atom_with_prefixes(uint64_t atom, const std::unordered_set<uint64_t>& m_want) {
        if (atom == 0 || atom > limit || has(atom)) return 0;
        if (try_d1(atom)) return 0;

        // Collect candidate prefix anchors from binary/NAF shifts and small exact divisors
        struct Anchor {
            uint64_t p;
            uint64_t scale;
            int64_t rem;
            int want_hits;
        };
        std::vector<Anchor> anchors;
        int bl = bit_len(atom);
        for (int s = 1; s <= bl - 4; ++s) {
            uint64_t pow2 = 1ULL << s;
            uint64_t p0 = atom >> s;
            for (int dp = -1; dp <= 1; ++dp) {
                if (dp < 0 && p0 < 17) continue;
                uint64_t p = static_cast<uint64_t>(static_cast<int64_t>(p0) + dp);
                if (p < 16) continue;
                u128 prod = static_cast<u128>(p) * pow2;
                if (prod > limit) continue;
                int64_t r = static_cast<int64_t>(atom) - static_cast<int64_t>(prod);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (ar >= atom / 4ULL) continue;
                int wh = m_want.count(p) ? 3 : 0;
                // Count how many entries in m_want are small multiples of p!
                if (p >= 32) {
                    for (uint64_t w : m_want) {
                        if (w >= p && w <= p * 32ULL && (w % p) == 0) wh += 2;
                    }
                }
                if (ar > 0 && m_want.count(ar)) wh += 2;
                if (wh > 0) anchors.push_back(Anchor{p, pow2, r, wh});
            }
        }
        // Small-factor / divisor anchors (e.g., 510808 = 8 * 63851, 883836 = 4 * 220959)
        for (uint64_t d = 2; d <= 36; ++d) {
            auto [q, r] = signed_divmod(atom, d);
            if (q < 32) continue;
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (ar > 4096) continue;
            int wh = (m_want.count(q) ? 3 : 0) + (ar > 0 && m_want.count(ar) ? 2 : 0);
            if (r == 0) wh += 1;
            if (wh > 0) anchors.push_back(Anchor{q, d, r, wh});
        }
        // Also check multipliers p in m_want directly: atom = p * q +- r!
        for (uint64_t p : m_want) {
            if (p < 32 || p * 4ULL >= atom) continue;
            auto [q, r] = signed_divmod(atom, p);
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q >= 2 && q <= 65536 && ar <= 4096) {
                int wh = 3 + (m_want.count(q) ? 2 : 0) + (ar > 0 && m_want.count(ar) ? 2 : 0);
                anchors.push_back(Anchor{p, q, r, wh});
            }
        }

        std::sort(anchors.begin(), anchors.end(), [](const Anchor& a, const Anchor& b) {
            return a.want_hits > b.want_hits;
        });

        auto score_dag = [&](const ValueDag& cand, std::size_t orig_sz) -> std::pair<double, int> {
            int added = static_cast<int>(cand.vals.size() - orig_sz);
            int harvested = 0;
            for (uint64_t w : m_want) {
                if (!has(w) && cand.has(w)) harvested += 2;
                else if (!is_d1(w) && cand.is_d1(w)) harvested += 1;
            }
            return {static_cast<double>(added) - 0.55 * static_cast<double>(harvested), harvested};
        };

        std::size_t orig_sz = vals.size();
        ValueDag best_dag = *this;
        best_dag.synth_number(atom, &m_want, 0);
        auto [best_sc, best_harv] = score_dag(best_dag, orig_sz);

        int try_lim = std::min<int>(6, static_cast<int>(anchors.size()));
        for (int i = 0; i < try_lim; ++i) {
            const auto& an = anchors[static_cast<std::size_t>(i)];
            ValueDag cand = *this;
            cand.synth_number(an.p, &m_want, 0);
            if (an.scale > 1) cand.synth_number(an.scale, &m_want, 0);
            u128 prod = static_cast<u128>(an.p) * an.scale;
            if (prod <= limit) {
                cand.insert_unchecked(static_cast<uint64_t>(prod));
                if (an.rem != 0) {
                    uint64_t ar = static_cast<uint64_t>(an.rem < 0 ? -an.rem : an.rem);
                    cand.synth_number(ar, &m_want, 0);
                }
                if (cand.try_d1(atom)) {
                    auto [sc, harv] = score_dag(cand, orig_sz);
                    if (sc < best_sc) {
                        best_sc = sc;
                        best_harv = harv;
                        best_dag = std::move(cand);
                    }
                }
            }
        }

        *this = std::move(best_dag);
        return best_harv;
    }
};

// Guaranteed <= max_regs Belady-evicting + on-demand rematerializing scheduler fallback.
// Used ONLY when reg_sched::schedule_value_set cannot fit a valid ValueSet into <= 48 regs.
inline CompileOutcome schedule_reg_bounded_fallback(
    const PuzzleData& pz,
    const std::vector<uint64_t>& value_set,
    const std::string& strategy) {
    auto spec = pz.to_sched_spec();
    reg_sched::ScheduleOptions opts;
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = 128;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = true;
    opts.max_recomputations = 0;
    opts.time_budget_ms = 120.0;
    opts.verify = false;
    opts.check_competition_limits = false;

    auto sr = reg_sched::schedule_value_set(spec, value_set, opts);
    if (sr.program.empty()) return CompileOutcome{};

    // Replay the unconstrained program to extract exact SSA value steps
    struct Step {
        char op;
        uint64_t va;
        uint64_t vb;
        uint64_t vout;
    };
    const int R_max = pz.registers;
    const int R_sim = std::max(128, sr.peak_registers + 4);
    std::vector<uint64_t> sim_reg(static_cast<std::size_t>(R_sim), 0ULL);
    for (std::size_t i = 0; i < pz.starts.size() && i < sim_reg.size(); ++i) {
        sim_reg[i] = pz.starts[i];
    }

    std::vector<Step> steps;
    steps.reserve(sr.program.size());
    std::unordered_map<uint64_t, Step> recipe_of;
    for (const auto& ins : sr.program) {
        if (ins.i >= R_sim || ins.j >= R_sim || ins.d >= R_sim) return CompileOutcome{};
        uint64_t va = sim_reg[ins.i];
        uint64_t vb = sim_reg[ins.j];
        char op = reg_sched::op_to_char(ins.op);
        uint64_t vout = 0;
        if (!eval_op(op, va, vb, pz.value_limit, vout)) return CompileOutcome{};
        sim_reg[ins.d] = vout;
        Step st{op, va, vb, vout};
        steps.push_back(st);
        if (!recipe_of.count(vout)) recipe_of[vout] = st;
    }

    // Precompute future uses of each value across steps 0..M-1
    const int M = static_cast<int>(steps.size());
    std::unordered_map<uint64_t, std::vector<int>> use_pos;
    for (int k = 0; k < M; ++k) {
        use_pos[steps[static_cast<std::size_t>(k)].va].push_back(k);
        use_pos[steps[static_cast<std::size_t>(k)].vb].push_back(k);
    }

    auto next_use_after = [&](uint64_t v, int cur_k) -> int {
        auto it = use_pos.find(v);
        if (it == use_pos.end()) return M + 1000;
        const auto& vec = it->second;
        auto lb = std::lower_bound(vec.begin(), vec.end(), cur_k);
        if (lb == vec.end()) return M + 1000;
        return *lb;
    };

    // Simulate strictly R_max-register machine with Belady eviction + rematerialization
    std::vector<uint64_t> regs(static_cast<std::size_t>(R_max), 0ULL);
    std::vector<bool> defined(static_cast<std::size_t>(R_max), false);
    for (std::size_t i = 0; i < pz.starts.size() && i < static_cast<std::size_t>(R_max); ++i) {
        regs[i] = pz.starts[i];
        defined[i] = true;
    }

    std::vector<santa2026::Instruction> prog;
    prog.reserve(static_cast<std::size_t>(M) + 64);

    auto find_live = [&](uint64_t v) -> int {
        for (int r = 0; r < R_max; ++r) {
            if (defined[static_cast<std::size_t>(r)] && regs[static_cast<std::size_t>(r)] == v) {
                return r;
            }
        }
        return -1;
    };

    auto alloc_reg = [&](int cur_k, uint64_t pinned_mask) -> int {
        // 1) Undefined register first
        for (int r = 0; r < R_max; ++r) {
            if (!defined[static_cast<std::size_t>(r)] && !((pinned_mask >> r) & 1ULL)) return r;
        }
        // 2) Duplicate value already held in another register
        for (int r = 0; r < R_max; ++r) {
            if ((pinned_mask >> r) & 1ULL) continue;
            uint64_t vr = regs[static_cast<std::size_t>(r)];
            for (int r2 = 0; r2 < R_max; ++r2) {
                if (r2 != r && defined[static_cast<std::size_t>(r2)] &&
                    regs[static_cast<std::size_t>(r2)] == vr) {
                    return r;
                }
            }
        }
        // 3) Dead register (no future uses)
        for (int r = 0; r < R_max; ++r) {
            if ((pinned_mask >> r) & 1ULL) continue;
            if (next_use_after(regs[static_cast<std::size_t>(r)], cur_k) > M) return r;
        }
        // 4) Belady eviction: prefer cheapest-to-remat & farthest future use
        int best_r = -1;
        double best_evict_score = -1e18;
        for (int r = 0; r < R_max; ++r) {
            if ((pinned_mask >> r) & 1ULL) continue;
            uint64_t vr = regs[static_cast<std::size_t>(r)];
            int nu = next_use_after(vr, cur_k);
            // Strongly prefer evicting tiny values (cheap binary remat) or values far in the future
            int remat_cost = (vr == 1) ? 1 : (vr <= 16 ? 3 : (bit_len(vr) + 2));
            double sc = static_cast<double>(nu - cur_k) - 8.0 * static_cast<double>(remat_cost);
            if (sc > best_evict_score) {
                best_evict_score = sc;
                best_r = r;
            }
        }
        return best_r;
    };

    auto emit = [&](char op, int ra, int rb, int rd, uint64_t vout) -> bool {
        if (ra < 0 || rb < 0 || rd < 0 || ra >= R_max || rb >= R_max || rd >= R_max) return false;
        if (prog.size() >= 4096) return false;
        santa2026::Instruction ins;
        ins.op = op;
        ins.i = ra;
        ins.j = rb;
        ins.d = rd;
        prog.push_back(ins);
        regs[static_cast<std::size_t>(rd)] = vout;
        defined[static_cast<std::size_t>(rd)] = true;
        return true;
    };

    // Materialize value v into some register without evicting any register in pinned_mask
    std::function<int(uint64_t, int, uint64_t, int)> materialize;
    materialize = [&](uint64_t v, int cur_k, uint64_t pinned_mask, int depth) -> int {
        int r = find_live(v);
        if (r >= 0) return r;

        // 1) Value 1 via any defined register r0 / r0
        if (v == 1) {
            int r0 = -1;
            for (int i = 0; i < R_max; ++i) {
                if (defined[static_cast<std::size_t>(i)]) { r0 = i; break; }
            }
            if (r0 < 0) return -1;
            int rd = alloc_reg(cur_k, pinned_mask);
            if (rd < 0 || !emit('/', r0, r0, rd, 1ULL)) return -1;
            return rd;
        }

        // 2) Check 1-op producibility from currently live registers!
        for (int i = 0; i < R_max; ++i) {
            if (!defined[static_cast<std::size_t>(i)]) continue;
            uint64_t a = regs[static_cast<std::size_t>(i)];
            for (int j = 0; j < R_max; ++j) {
                if (!defined[static_cast<std::size_t>(j)]) continue;
                uint64_t b = regs[static_cast<std::size_t>(j)];
                uint64_t out = 0;
                for (char op : {'+', '-', '*', '/'}) {
                    if (eval_op(op, a, b, pz.value_limit, out) && out == v) {
                        int rd = alloc_reg(cur_k, pinned_mask);
                        if (rd < 0 || !emit(op, i, j, rd, v)) return -1;
                        return rd;
                    }
                }
            }
        }

        // 3) Bounded-depth recipe replay
        if (depth < 3) {
            auto it = recipe_of.find(v);
            if (it != recipe_of.end()) {
                const Step& st = it->second;
                int ra = materialize(st.va, cur_k, pinned_mask, depth + 1);
                if (ra >= 0) {
                    int rb = materialize(st.vb, cur_k, pinned_mask | (1ULL << ra), depth + 1);
                    if (rb >= 0) {
                        int rd = alloc_reg(cur_k, pinned_mask | (1ULL << ra) | (1ULL << rb));
                        if (rd >= 0 && emit(st.op, ra, rb, rd, v)) return rd;
                    }
                }
            }
        }

        // 4) Guaranteed non-recursive binary double-and-add fallback (needs <= 2 scratch regs!)
        int r1 = materialize(1ULL, cur_k, pinned_mask, 10);
        if (r1 < 0) return -1;
        uint64_t pin1 = pinned_mask | (1ULL << r1);
        int racc = alloc_reg(cur_k, pin1);
        if (racc < 0) return -1;
        int bl = bit_len(v);
        if (bl <= 1) return r1;
        // Initialize racc = 2 (= 1 + 1)
        if (!emit('+', r1, r1, racc, 2ULL)) return -1;
        uint64_t cur = 2ULL;
        if ((v >> (bl - 2)) & 1ULL) {
            if (!emit('+', racc, r1, racc, 3ULL)) return -1;
            cur = 3ULL;
        }
        for (int b = bl - 3; b >= 0; --b) {
            uint64_t nxt = cur * 2ULL;
            if (nxt > pz.value_limit) return -1;
            if (!emit('+', racc, racc, racc, nxt)) return -1;
            cur = nxt;
            if ((v >> b) & 1ULL) {
                uint64_t nxt1 = cur + 1ULL;
                if (nxt1 > pz.value_limit) return -1;
                if (!emit('+', racc, r1, racc, nxt1)) return -1;
                cur = nxt1;
            }
        }
        return (cur == v) ? racc : -1;
    };

    for (int k = 0; k < M; ++k) {
        const Step& st = steps[static_cast<std::size_t>(k)];
        // Skip if vout is already live (from earlier remat)
        if (find_live(st.vout) >= 0) continue;
        int ra = materialize(st.va, k, 0ULL, 0);
        if (ra < 0) return CompileOutcome{};
        int rb = materialize(st.vb, k, (1ULL << ra), 0);
        if (rb < 0) return CompileOutcome{};
        int rd = alloc_reg(k + 1, (1ULL << ra) | (1ULL << rb));
        if (rd < 0) return CompileOutcome{};
        if (!emit(st.op, ra, rb, rd, st.vout)) return CompileOutcome{};
    }

    return verify_and_wrap(pz, prog, strategy + "_remat");
}

// Schedule a candidate value_set via reg_sched.hpp, falling back to guaranteed <= 48-reg Belady remat!
inline CompileOutcome schedule_and_verify(
    const PuzzleData& pz,
    const std::vector<uint64_t>& value_set,
    const std::string& strategy,
    bool thorough = false) {
    auto spec = pz.to_sched_spec();
    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = pz.registers;
    opts.allow_cross_recipes = true;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 2;
    opts.time_budget_ms = thorough ? 450.0 : 80.0;
    opts.verify = true;

    auto sr = reg_sched::schedule_value_set(spec, value_set, opts);
    if (!sr.feasible || !sr.verified) {
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 8;
        opts.time_budget_ms = thorough ? 700.0 : 180.0;
        sr = reg_sched::schedule_value_set(spec, value_set, opts);
    }
    if (sr.feasible && sr.verified) {
        auto vprog = to_verifier_prog(sr.program);
        return verify_and_wrap(pz, vprog, strategy);
    }
    return schedule_reg_bounded_fallback(pz, value_set, strategy);
}

// Fast clean-room local DAG polish:
// 1) Try dropping redundant non-target nodes (if cross-recipes make them unnecessary)
// 2) Try 1-op D1 target cone shortcuts (if a target's exclusive cone has >= 2 ops and target is D1 from V_keep)
// 3) Final Thorough reg_sched compaction
inline CompileOutcome polish_outcome(const PuzzleData& pz, const CompileOutcome& init_co) {
    if (!init_co.valid) return init_co;
    CompileOutcome best = init_co;

    for (int round = 0; round < 2; ++round) {
        bool improved = false;
        ReplayedDag dag;
        if (!replay_program_dag(pz, best.program, dag)) break;

        // Check each target's exclusive cone: if >= 2 non-start ops are exclusive to T_idx,
        // test if T_idx can be reached in 1 op (D1) or 2 ops (D2) from V_keep!
        const int nT = static_cast<int>(pz.targets.size());
        for (int ti = 0; ti < nT; ++ti) {
            std::vector<bool> keep(static_cast<std::size_t>(nT), true);
            keep[static_cast<std::size_t>(ti)] = false;
            auto vkeep = keep_values_for_targets(dag, keep);
            int excl_ops = static_cast<int>(best.value_set.size()) - static_cast<int>(vkeep.size());
            if (excl_ops < 2) continue;

            ValueDag vd;
            vd.init_from_values(pz, vkeep);
            uint64_t tval = pz.targets[static_cast<std::size_t>(ti)];
            bool shorter = false;
            if (vd.try_d1(tval)) {
                shorter = true;
            } else if (excl_ops >= 3 && vd.try_d2(tval)) {
                shorter = true;
            }
            if (shorter) {
                auto cand = schedule_and_verify(pz, vd.vals, best.strategy, false);
                if (is_better(cand, best)) {
                    best = std::move(cand);
                    improved = true;
                    break;
                }
            }
        }
        if (!improved) break;
    }

    // Final thorough compaction
    auto final_cand = schedule_and_verify(pz, best.value_set, best.strategy, true);
    if (is_better(final_cand, best)) best = std::move(final_cand);
    return best;
}

}  // namespace struct_inv
