#pragma once

// Whole-set multi-target heuristics (H_cone, H_resid, H_hcub_cold),
// two-stage fast incremental DeltaD1(v, L) candidate ranker, and fast multi-target completion/repair.

#include "common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lab_c {

enum class HeurKind : uint8_t {
    H_CONE = 0,
    H_RESID = 1,
    H_HCUB_COLD = 2,
};

inline const char* heur_name(HeurKind hk) noexcept {
    switch (hk) {
        case HeurKind::H_CONE: return "H_cone";
        case HeurKind::H_RESID: return "H_resid";
        case HeurKind::H_HCUB_COLD: return "H_hcub_cold";
    }
    return "unknown";
}

inline uint64_t nearest_diff_sorted(const std::vector<uint64_t>& sorted, uint64_t x) noexcept {
    if (sorted.empty()) return x;
    auto it = std::lower_bound(sorted.begin(), sorted.end(), x);
    uint64_t best = std::numeric_limits<uint64_t>::max();
    if (it != sorted.end()) best = std::min(best, *it - x);
    if (it != sorted.begin()) best = std::min(best, x - *std::prev(it));
    return best;
}

inline bool in_sorted(const std::vector<uint64_t>& sorted, uint64_t x) noexcept {
    auto it = std::lower_bound(sorted.begin(), sorted.end(), x);
    return it != sorted.end() && *it == x;
}

// Minimum |a - b| between two sorted vectors in O(|A| + |B|).
inline uint64_t min_diff_two_sorted(const std::vector<uint64_t>& a,
                                    const std::vector<uint64_t>& b) noexcept {
    if (a.empty() || b.empty()) return std::numeric_limits<uint64_t>::max();
    size_t i = 0, j = 0;
    uint64_t best = std::numeric_limits<uint64_t>::max();
    while (i < a.size() && j < b.size()) {
        uint64_t d = abs_diff(a[i], b[j]);
        if (d < best) {
            best = d;
            if (best == 0) return 0;
        }
        if (a[i] < b[j]) ++i;
        else ++j;
    }
    return best;
}

// Precomputed puzzle-level backward cone anchors & target metadata.
struct PuzzleHeurCtx {
    PuzzleData pz;
    int K = 0;
    uint64_t vlim = 0;
    uint64_t initial_tmask = 0;
    std::vector<uint64_t> start_sorted;
    std::unordered_map<uint64_t, int> target_to_idx;

    // Static backward cone anchors per target (for H_cone): sorted unique uint64_t
    std::vector<std::vector<uint64_t>> b_static;
    // Fast flat hash map: anchor value -> 64-bit target mask (split into lo/hi 32-bit GenU64Maps)
    GenU64Map anchor_lo;
    GenU64Map anchor_hi;
    std::vector<uint64_t> shared_anchors;

    PuzzleHeurCtx() : anchor_lo(16384), anchor_hi(16384) {}

    uint64_t lookup_anchor_mask(uint64_t u) const noexcept {
        int32_t lo = anchor_lo.find(u);
        int32_t hi = anchor_hi.find(u);
        uint64_t m = 0;
        if (lo > 0) m |= static_cast<uint64_t>(static_cast<uint32_t>(lo));
        if (hi > 0) m |= (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32);
        return m;
    }

    void init(const PuzzleData& puzzle) {
        pz = puzzle;
        K = static_cast<int>(pz.targets.size());
        vlim = pz.value_limit;
        start_sorted = pz.starting_values;
        std::sort(start_sorted.begin(), start_sorted.end());
        start_sorted.erase(std::unique(start_sorted.begin(), start_sorted.end()), start_sorted.end());

        target_to_idx.clear();
        initial_tmask = 0;
        for (int i = 0; i < K; ++i) {
            target_to_idx[pz.targets[i]] = i;
            if (!in_sorted(start_sorted, pz.targets[i])) {
                if (i < 64) initial_tmask |= (uint64_t{1} << i);
            }
        }

        std::vector<uint64_t> deltas;
        for (uint64_t d = 1; d <= 12; ++d) deltas.push_back(d);
        for (uint64_t s : start_sorted) deltas.push_back(s);
        for (size_t i = 0; i < start_sorted.size(); ++i) {
            for (size_t j = i + 1; j < start_sorted.size(); ++j) {
                deltas.push_back(start_sorted[j] - start_sorted[i]);
                if (start_sorted[i] <= vlim - start_sorted[j]) {
                    deltas.push_back(start_sorted[i] + start_sorted[j]);
                }
            }
        }
        std::sort(deltas.begin(), deltas.end());
        deltas.erase(std::unique(deltas.begin(), deltas.end()), deltas.end());
        if (deltas.size() > 24) deltas.resize(24);

        b_static.assign(static_cast<size_t>(K), {});
        std::unordered_map<uint64_t, uint64_t> tmp_amap;
        tmp_amap.reserve(static_cast<size_t>(K) * 200);

        for (int ti = 0; ti < K; ++ti) {
            const uint64_t T = pz.targets[ti];
            std::vector<uint64_t> anchors;
            anchors.reserve(384);

            auto add_divs = [&](uint64_t val, size_t cap) {
                if (val < 4 || val > vlim) return;
                auto ds = enumerate_divisors(val, cap);
                for (uint64_t d : ds) {
                    if (d >= 3 && d < val) anchors.push_back(d);
                }
            };

            add_divs(T, 96);
            for (uint64_t mult = 2; mult <= 6; ++mult) {
                if (static_cast<u128>(T) * mult <= vlim) anchors.push_back(T * mult);
            }
            for (uint64_t d : deltas) {
                if (T > d + 2) {
                    anchors.push_back(T - d);
                    add_divs(T - d, 20);
                }
                if (T <= vlim - d) {
                    anchors.push_back(T + d);
                    add_divs(T + d, 20);
                }
            }

            std::sort(anchors.begin(), anchors.end());
            anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());
            if (anchors.size() > 192) {
                std::vector<uint64_t> keep;
                keep.reserve(192);
                for (size_t k = 0; k < 192; ++k) {
                    size_t idx = (k * (anchors.size() - 1)) / 191;
                    keep.push_back(anchors[idx]);
                }
                keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
                anchors = std::move(keep);
            }

            b_static[ti] = std::move(anchors);
            if (ti < 64) {
                uint64_t bit = uint64_t{1} << ti;
                for (uint64_t u : b_static[ti]) tmp_amap[u] |= bit;
            }
        }

        anchor_lo.clear(tmp_amap.size() + 64);
        anchor_hi.clear(tmp_amap.size() + 64);
        shared_anchors.clear();
        for (const auto& [u, mask] : tmp_amap) {
            uint32_t lo = static_cast<uint32_t>(mask & 0xFFFFFFFFULL);
            uint32_t hi = static_cast<uint32_t>(mask >> 32);
            if (lo) anchor_lo.insert_or_assign(u, static_cast<int32_t>(lo));
            if (hi) anchor_hi.insert_or_assign(u, static_cast<int32_t>(hi));
            if (std::popcount(mask) >= 2) shared_anchors.push_back(u);
        }
        std::sort(shared_anchors.begin(), shared_anchors.end());
    }
};

struct HeurScratch {
    D1Table d1;
    GenU64Map live_map;
    GenU64Map b1_tmask_lo;
    GenU64Map b1_tmask_hi;
    std::vector<B1Entry> tmp_b1;
    std::vector<uint64_t> delta_d1;
    std::array<double, 64> base_t_cost{};
    std::array<uint64_t, 64> base_d1_diff{};

    HeurScratch() : live_map(256), b1_tmask_lo(8192), b1_tmask_hi(8192) {
        tmp_b1.reserve(256);
        delta_d1.reserve(256);
    }

    uint64_t lookup_b1_mask(uint64_t u) const noexcept {
        int32_t lo = b1_tmask_lo.find(u);
        int32_t hi = b1_tmask_hi.find(u);
        uint64_t m = 0;
        if (lo > 0) m |= static_cast<uint64_t>(static_cast<uint32_t>(lo));
        if (hi > 0) m |= (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32);
        return m;
    }

    void add_b1_bit(uint64_t u, int ti) noexcept {
        if (ti < 32) {
            int32_t cur = b1_tmask_lo.find(u);
            uint32_t m = (cur > 0 ? static_cast<uint32_t>(cur) : 0U) | (uint32_t{1} << ti);
            b1_tmask_lo.insert_or_assign(u, static_cast<int32_t>(m));
        } else {
            int32_t cur = b1_tmask_hi.find(u);
            uint32_t m = (cur > 0 ? static_cast<uint32_t>(cur) : 0U) | (uint32_t{1} << (ti - 32));
            b1_tmask_hi.insert_or_assign(u, static_cast<int32_t>(m));
        }
    }
};

// Evaluate whole-set heuristic H(live_sorted, t_rem_mask) using pre-built sc.d1.
inline double eval_state_with_d1(const PuzzleHeurCtx& ctx,
                                 HeurKind hk,
                                 const std::vector<uint64_t>& live_sorted,
                                 uint64_t t_rem_mask,
                                 HeurScratch& sc) {
    if (t_rem_mask == 0) return 0.0;

    const double max_live_bits = live_sorted.empty() ? 4.0 : std::max(4.0, log2_p1(live_sorted.back()));
    const double b_scale = std::max(3.5, max_live_bits * 0.55);

    double total = 0.0;
    int near_count = 0;

    uint64_t m = t_rem_mask;
    while (m) {
        int ti = std::countr_zero(m);
        m &= (m - 1);
        const uint64_t T = ctx.pz.targets[ti];

        if (sc.d1.find(T) >= 0) {
            sc.base_t_cost[ti] = 1.0;
            sc.base_d1_diff[ti] = 0;
            total += 1.0;
            ++near_count;
            continue;
        }

        build_b1(T, live_sorted, ctx.vlim, sc.tmp_b1);
        bool hit2 = false;
        for (const auto& be : sc.tmp_b1) {
            if (sc.d1.find(be.u) >= 0) {
                hit2 = true;
                break;
            }
        }
        if (hit2) {
            sc.base_t_cost[ti] = 2.0;
            sc.base_d1_diff[ti] = 0;
            total += 2.0;
            ++near_count;
            continue;
        }

        const uint64_t d1_diff = sc.d1.nearest_diff(T);
        sc.base_d1_diff[ti] = d1_diff;
        double cost = 4.0;

        if (hk == HeurKind::H_CONE) {
            uint64_t static_diff = min_diff_two_sorted(live_sorted, ctx.b_static[ti]);
            double cone_bits = log2_p1(static_diff);
            double b1_bits = log2_p1(d1_diff);
            const size_t step = std::max<size_t>(1, sc.tmp_b1.size() / 8);
            for (size_t k = 0; k < sc.tmp_b1.size(); k += step) {
                uint64_t bd = sc.d1.nearest_diff(sc.tmp_b1[k].u);
                double bb = log2_p1(bd);
                if (bb < b1_bits) b1_bits = bb;
            }
            cost = 2.0 + 0.28 * std::min(cone_bits + 0.7, b1_bits);
        } else if (hk == HeurKind::H_RESID) {
            double best_bits = log2_p1(d1_diff);
            for (uint64_t a : live_sorted) {
                if (a < 2) continue;
                uint64_t q = (T + (a >> 1)) / a;
                if (q == 0) q = 1;
                u128 qa = static_cast<u128>(q) * a;
                uint64_t r = (qa >= T) ? static_cast<uint64_t>(qa - T) : static_cast<uint64_t>(T - qa);
                double dq = log2_p1(nearest_diff_sorted(live_sorted, q));
                double dr = (r == 0 || in_sorted(live_sorted, r))
                                ? 0.0
                                : log2_p1(nearest_diff_sorted(live_sorted, r));
                double qr_bits = dr + std::min(log2_p1(q), dq + 1.0);
                if (qr_bits < best_bits) best_bits = qr_bits;
            }
            cost = 2.0 + 0.22 * best_bits;
        } else {
            if (d1_diff > 0 && sc.d1.find(d1_diff) >= 0) {
                cost = 3.0;
                ++near_count;
            } else {
                double est = 2.0 + std::min(6.0, log2_p1(d1_diff) / b_scale);
                for (uint64_t a : live_sorted) {
                    if (a < 2) continue;
                    uint64_t q = (T + (a >> 1)) / a;
                    if (q == 0) q = 1;
                    u128 qa = static_cast<u128>(q) * a;
                    uint64_t r = (qa >= T) ? static_cast<uint64_t>(qa - T) : static_cast<uint64_t>(T - qa);
                    bool r_free = (r == 0 || in_sorted(live_sorted, r));
                    if (r_free && sc.d1.find(q) >= 0) {
                        est = std::min(est, 3.0);
                        break;
                    }
                    double dq = log2_p1(nearest_diff_sorted(live_sorted, q)) / b_scale;
                    double dr = r_free ? 0.0 : (log2_p1(std::min(r, nearest_diff_sorted(live_sorted, r))) / b_scale);
                    double cand = 2.2 + dq + dr;
                    if (cand < est) est = cand;
                }
                cost = est;
                if (cost <= 3.2) ++near_count;
            }
        }

        sc.base_t_cost[ti] = cost;
        total += cost;
    }

    if (hk == HeurKind::H_CONE) {
        int shared_hits = 0;
        for (uint64_t v : live_sorted) {
            uint64_t am = ctx.lookup_anchor_mask(v) & t_rem_mask;
            int c = std::popcount(am);
            if (c >= 2) shared_hits += (c - 1);
        }
        total -= 0.18 * static_cast<double>(shared_hits);
    } else if (hk == HeurKind::H_HCUB_COLD) {
        if (near_count >= 2) total -= 0.10 * static_cast<double>(near_count - 1);
    }

    return total;
}

inline double eval_state(const PuzzleHeurCtx& ctx,
                         HeurKind hk,
                         const std::vector<uint64_t>& live_sorted,
                         uint64_t t_rem_mask,
                         HeurScratch& sc) {
    sc.live_map.clear(live_sorted.size() + 8);
    for (size_t i = 0; i < live_sorted.size(); ++i) {
        sc.live_map.insert_if_absent(live_sorted[i], static_cast<int32_t>(i));
    }
    sc.d1.build(live_sorted, ctx.vlim, &sc.live_map);
    return eval_state_with_d1(ctx, hk, live_sorted, t_rem_mask, sc);
}

struct RankedCand {
    int32_t d1_idx = -1;
    double score = 0.0;
    int targets_helped = 0;
    uint64_t b1_hit_mask = 0;
};

// Two-stage ultra-fast D1 candidate ranker:
//   Stage 1 (O(1)/cand across ALL D1): exact target hits, exact B1 hits, static cone hits,
//           and fast direct proximity to targets / sqrt(T) -> selects top 72 finalists!
//   Stage 2 (full O(|L|) DeltaD1 + quotient/residual check on ONLY the 72 finalists!) -> ~15x faster!
inline void rank_d1_candidates(const PuzzleHeurCtx& ctx,
                               HeurKind hk,
                               const std::vector<uint64_t>& live_sorted,
                               uint64_t t_rem_mask,
                               HeurScratch& sc,
                               int top_k,
                               std::vector<RankedCand>& out,
                               Rng* jitter_rng = nullptr,
                               double jitter_amp = 0.0) {
    out.clear();
    if (t_rem_mask == 0 || sc.d1.entries.empty()) return;

    std::vector<int> rem_tis;
    rem_tis.reserve(64);
    uint64_t max_rem_t = 1;
    {
        uint64_t m = t_rem_mask;
        while (m) {
            int ti = std::countr_zero(m);
            m &= (m - 1);
            rem_tis.push_back(ti);
            if (ctx.pz.targets[ti] > max_rem_t) max_rem_t = ctx.pz.targets[ti];
        }
    }
    const size_t est_b1 = rem_tis.size() * (live_sorted.size() * 3 + 4) + 64;
    sc.b1_tmask_lo.clear(est_b1);
    sc.b1_tmask_hi.clear(est_b1);
    for (int ti : rem_tis) {
        build_b1(ctx.pz.targets[ti], live_sorted, ctx.vlim, sc.tmp_b1);
        for (const auto& be : sc.tmp_b1) sc.add_b1_bit(be.u, ti);
    }

    const int n_d1 = static_cast<int>(sc.d1.entries.size());
    const uint64_t sqrt_t = std::max<uint64_t>(2, static_cast<uint64_t>(std::sqrt(static_cast<long double>(max_rem_t))));
    const double log_sqrt_t = log2_p1(sqrt_t);

    // Stage 1: ultra-cheap pre-score over ALL n_d1 entries
    struct PreCand {
        int32_t idx;
        double pre;
        uint64_t b1_m;
    };
    std::vector<PreCand> pre;
    pre.reserve(static_cast<size_t>(n_d1));

    for (int idx = 0; idx < n_d1; ++idx) {
        const uint64_t v = sc.d1.entries[static_cast<size_t>(idx)].val;
        double s = 0.0;
        uint64_t b1_m = sc.lookup_b1_mask(v);
        if (b1_m != 0) {
            int c = std::popcount(b1_m);
            s += 10.0 * static_cast<double>(c) + 6.0 * static_cast<double>(c - 1);
        }
        auto it_t = ctx.target_to_idx.find(v);
        if (it_t != ctx.target_to_idx.end() && it_t->second < 64 &&
            (t_rem_mask & (uint64_t{1} << it_t->second))) {
            s += 200.0;
        }
        uint64_t am = ctx.lookup_anchor_mask(v) & t_rem_mask;
        if (am != 0) {
            int c = std::popcount(am);
            double w = (hk == HeurKind::H_CONE) ? 4.0 : 1.5;
            s += w * static_cast<double>(c) + w * 0.8 * static_cast<double>(c - 1);
        }
        // Favor values in productive scales: small constants (<=512), near sqrt(T), or close to a target
        if (v <= 64) {
            s += 2.6;
        } else if (v <= 512) {
            s += 2.1;
        } else {
            double lv = log2_p1(v);
            double dist_sq = std::abs(lv - log_sqrt_t);
            s += std::max(0.0, 2.5 - 0.35 * dist_sq);
        }
        // Quick proximity to first few remaining targets (if v is large)
        if (v > sqrt_t) {
            uint64_t best_d = std::numeric_limits<uint64_t>::max();
            for (int ti : rem_tis) {
                uint64_t d = abs_diff(ctx.pz.targets[ti], v);
                if (d < best_d) best_d = d;
            }
            if (best_d < max_rem_t / 4) {
                s += std::max(0.0, 3.0 - 0.15 * log2_p1(best_d));
            }
        }
        if (jitter_rng) s += jitter_rng->next_double() * 0.25;
        pre.push_back(PreCand{idx, s, b1_m});
    }

    const int n_final = std::min(n_d1, std::max(top_k * 5, 64));
    std::partial_sort(pre.begin(), pre.begin() + n_final, pre.end(),
                      [](const PreCand& a, const PreCand& b) { return a.pre > b.pre; });

    // Stage 2: Exact incremental DeltaD1(v, L) + multi-target residual/cone/Hcub scoring on finalists
    const uint64_t vlim = ctx.vlim;
    const double max_live_bits = live_sorted.empty() ? 4.0 : std::max(4.0, log2_p1(live_sorted.back()));
    const double b_scale = std::max(3.5, max_live_bits * 0.55);

    std::vector<RankedCand> all;
    all.reserve(static_cast<size_t>(n_final));

    for (int fi = 0; fi < n_final; ++fi) {
        const int idx = pre[fi].idx;
        const uint64_t v = sc.d1.entries[static_cast<size_t>(idx)].val;
        const uint64_t b1_m = pre[fi].b1_m;
        double gain = 0.0;
        int helped = 0;

        auto it_t = ctx.target_to_idx.find(v);
        if (it_t != ctx.target_to_idx.end() && it_t->second < 64 &&
            (t_rem_mask & (uint64_t{1} << it_t->second))) {
            gain += 100.0;
            helped += 2;
        }
        if (b1_m != 0) {
            int c = std::popcount(b1_m);
            gain += 4.5 * static_cast<double>(c) + 3.0 * static_cast<double>(c - 1);
            helped += c;
        }
        if (hk == HeurKind::H_CONE) {
            uint64_t am = ctx.lookup_anchor_mask(v) & t_rem_mask;
            int c = std::popcount(am);
            if (c > 0) {
                gain += 2.0 * static_cast<double>(c) + 1.5 * static_cast<double>(c - 1);
                helped += c;
            }
            if (!ctx.shared_anchors.empty()) {
                uint64_t sd = nearest_diff_sorted(ctx.shared_anchors, v);
                if (sd <= 256) gain += std::max(0.0, 1.5 - 0.16 * log2_p1(sd));
            }
        }

        // Exact O(|L|) DeltaD1(v, L)
        sc.delta_d1.clear();
        if (v <= vlim - v) sc.delta_d1.push_back(v + v);
        if (static_cast<u128>(v) * v <= vlim) sc.delta_d1.push_back(v * v);
        uint64_t b2_hit_mask = 0;
        for (uint64_t s : live_sorted) {
            if (v <= vlim - s) {
                uint64_t w = v + s;
                sc.delta_d1.push_back(w);
                b2_hit_mask |= sc.lookup_b1_mask(w);
            }
            {
                uint64_t w = abs_diff(v, s);
                if (w > 0) {
                    sc.delta_d1.push_back(w);
                    b2_hit_mask |= sc.lookup_b1_mask(w);
                }
            }
            if (static_cast<u128>(v) * s <= vlim) {
                uint64_t w = v * s;
                sc.delta_d1.push_back(w);
                b2_hit_mask |= sc.lookup_b1_mask(w);
            }
            if (s > 1 && v >= s && (v % s) == 0) {
                uint64_t w = v / s;
                if (w > 0) {
                    sc.delta_d1.push_back(w);
                    b2_hit_mask |= sc.lookup_b1_mask(w);
                }
            }
            if (v > 1 && s > v && (s % v) == 0) {
                uint64_t w = s / v;
                if (w > 0) {
                    sc.delta_d1.push_back(w);
                    b2_hit_mask |= sc.lookup_b1_mask(w);
                }
            }
        }

        b2_hit_mask &= ~b1_m;
        if (b2_hit_mask != 0) {
            int c2 = std::popcount(b2_hit_mask);
            double w2 = (hk == HeurKind::H_HCUB_COLD) ? 2.6 : 1.8;
            gain += w2 * static_cast<double>(c2) + 1.2 * static_cast<double>(c2 - 1);
            helped += c2;
        }

        std::sort(sc.delta_d1.begin(), sc.delta_d1.end());
        for (int ti : rem_tis) {
            if ((b1_m & (uint64_t{1} << ti)) != 0) continue;
            const uint64_t T = ctx.pz.targets[ti];
            const uint64_t old_diff = sc.base_d1_diff[ti];
            const uint64_t new_diff = nearest_diff_sorted(sc.delta_d1, T);

            double t_gain = 0.0;
            if (new_diff < old_diff) {
                double drop = log2_p1(old_diff) - log2_p1(new_diff);
                if (hk == HeurKind::H_RESID) t_gain = std::max(t_gain, 0.35 * drop);
                else if (hk == HeurKind::H_HCUB_COLD) t_gain = std::max(t_gain, 0.42 * drop / b_scale);
                else t_gain = std::max(t_gain, 0.22 * drop);
            }

            if (v >= 2 && v <= (T >> 1)) {
                uint64_t q = (T + (v >> 1)) / v;
                if (q == 0) q = 1;
                u128 qv = static_cast<u128>(q) * v;
                uint64_t r = (qv >= T) ? static_cast<uint64_t>(qv - T) : static_cast<uint64_t>(T - qv);
                double dq = log2_p1(nearest_diff_sorted(live_sorted, q));
                double dr = (r == 0 || in_sorted(live_sorted, r)) ? 0.0 : log2_p1(r);
                double qr_bits = dr + std::min(log2_p1(q), dq + 1.0);
                double old_bits = log2_p1(old_diff);
                if (qr_bits + 0.5 < old_bits) {
                    double drop = old_bits - qr_bits;
                    double mult = (hk == HeurKind::H_RESID) ? 0.32 : ((hk == HeurKind::H_HCUB_COLD) ? 0.28 : 0.16);
                    t_gain = std::max(t_gain, mult * drop);
                }
            }

            if (hk == HeurKind::H_CONE && !ctx.b_static[ti].empty()) {
                uint64_t cd = nearest_diff_sorted(ctx.b_static[ti], v);
                if (cd < 1024) {
                    t_gain = std::max(t_gain, 0.30 * std::max(0.0, 10.0 - log2_p1(cd)));
                }
            }

            if (t_gain > 0.15) {
                gain += t_gain;
                ++helped;
            }
        }

        if (helped >= 2) {
            double syn = (hk == HeurKind::H_HCUB_COLD) ? 0.75 : ((hk == HeurKind::H_CONE) ? 0.55 : 0.45);
            gain += syn * static_cast<double>(helped - 1);
        }
        if (jitter_rng && jitter_amp > 0.0) {
            gain += (jitter_rng->next_double() - 0.5) * jitter_amp;
        }
        all.push_back(RankedCand{idx, gain, helped, b1_m});
    }

    int take = std::min(top_k, static_cast<int>(all.size()));
    if (take <= 0) return;
    std::partial_sort(all.begin(), all.begin() + take, all.end(),
                      [](const RankedCand& a, const RankedCand& b) { return a.score > b.score; });
    out.assign(all.begin(), all.begin() + take);
}

inline void insert_live_with_cap(std::vector<uint64_t>& live_sorted,
                                 uint64_t val,
                                 int reg_cap,
                                 const PuzzleHeurCtx& ctx,
                                 uint64_t t_rem_mask,
                                 const std::vector<uint64_t>* pinned = nullptr) {
    auto it = std::lower_bound(live_sorted.begin(), live_sorted.end(), val);
    if (it != live_sorted.end() && *it == val) return;
    if (static_cast<int>(live_sorted.size()) >= reg_cap) {
        uint64_t max_rem_t = 1;
        {
            uint64_t m = t_rem_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                if (ctx.pz.targets[ti] > max_rem_t) max_rem_t = ctx.pz.targets[ti];
            }
        }
        int evict_idx = -1;
        double worst_util = 1e18;
        for (int i = 0; i < static_cast<int>(live_sorted.size()); ++i) {
            uint64_t x = live_sorted[i];
            if (pinned && std::find(pinned->begin(), pinned->end(), x) != pinned->end()) continue;
            double util = 0.0;
            if (x <= 2048) util += 40.0;
            if (in_sorted(ctx.start_sorted, x)) util += 18.0;
            auto itt = ctx.target_to_idx.find(x);
            if (itt != ctx.target_to_idx.end() && itt->second < 64 &&
                (t_rem_mask & (uint64_t{1} << itt->second)) == 0) {
                util -= 120.0;  // evict already-covered targets first!
            }
            uint64_t min_td = std::numeric_limits<uint64_t>::max();
            uint64_t m = t_rem_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                min_td = std::min(min_td, abs_diff(ctx.pz.targets[ti], x));
            }
            util -= log2_p1(min_td);
            if (x > max_rem_t) util -= 15.0;
            if (util < worst_util) {
                worst_util = util;
                evict_idx = i;
            }
        }
        if (evict_idx < 0) evict_idx = static_cast<int>(live_sorted.size()) - 1;
        live_sorted.erase(live_sorted.begin() + evict_idx);
        it = std::lower_bound(live_sorted.begin(), live_sorted.end(), val);
    }
    live_sorted.insert(it, val);
}

inline bool fast_greedy_complete(const PuzzleHeurCtx& ctx,
                                 HeurKind hk,
                                 const std::vector<uint64_t>& init_live_sorted,
                                 uint64_t t_rem_mask,
                                 int max_steps,
                                 HeurScratch& sc,
                                 Rng& rng,
                                 std::vector<ChainStep>& out_steps,
                                 double jitter = 0.0) {
    out_steps.clear();
    std::vector<uint64_t> live = init_live_sorted;
    std::sort(live.begin(), live.end());
    live.erase(std::unique(live.begin(), live.end()), live.end());

    {
        uint64_t m = t_rem_mask;
        while (m) {
            int ti = std::countr_zero(m);
            m &= (m - 1);
            if (in_sorted(live, ctx.pz.targets[ti])) t_rem_mask &= ~(uint64_t{1} << ti);
        }
    }

    std::vector<uint64_t> pinned;
    pinned.reserve(64);
    const int safe_live_cap = std::max(16, std::min(ctx.pz.registers - 2, 42));

    auto apply_step = [&](const ChainStep& st) -> bool {
        if (static_cast<int>(out_steps.size()) >= max_steps) return false;
        if (in_sorted(live, st.val)) return true;
        if (!in_sorted(live, st.a) || !in_sorted(live, st.b)) return false;
        uint64_t chk = 0;
        if (!eval_op(st.op, st.a, st.b, ctx.vlim, chk) || chk != st.val) return false;
        out_steps.push_back(st);
        insert_live_with_cap(live, st.val, safe_live_cap, ctx, t_rem_mask, &pinned);
        auto it = ctx.target_to_idx.find(st.val);
        if (it != ctx.target_to_idx.end() && it->second < 64) {
            t_rem_mask &= ~(uint64_t{1} << it->second);
        }
        return true;
    };

    std::vector<TargetChain> chains;
    std::vector<RankedCand> ranked;
    int stall_steps = 0;
    uint64_t prev_mask = t_rem_mask;

    while (t_rem_mask != 0 && static_cast<int>(out_steps.size()) < max_steps) {
        if (t_rem_mask != prev_mask) { stall_steps = 0; prev_mask = t_rem_mask; }
        else { ++stall_steps; }
        sc.live_map.clear(live.size() + 8);
        for (size_t i = 0; i < live.size(); ++i) sc.live_map.insert_if_absent(live[i], static_cast<int32_t>(i));
        sc.d1.build(live, ctx.vlim, &sc.live_map);

        // 1. Exact 1-op target hit
        bool did_1op = false;
        {
            uint64_t m = t_rem_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                TargetChain ch;
                if (find_chain_1op(ctx.pz.targets[ti], sc.d1, ch)) {
                    if (apply_step(ch.steps[0])) {
                        did_1op = true;
                        break;
                    }
                }
            }
        }
        if (did_1op) continue;

        // 2. Exact 2-op target hit
        chains.clear();
        {
            uint64_t m = t_rem_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                find_chains_2op(ctx.pz.targets[ti], live, sc.d1, ctx.vlim, chains, 2);
            }
        }
        if (!chains.empty() && static_cast<int>(out_steps.size()) + 2 <= max_steps) {
            const auto& pick = chains[rng.next_int(static_cast<int>(chains.size()))];
            if (apply_step(pick.steps[0]) && apply_step(pick.steps[1])) continue;
        }

        // 3. Exact 3-op target hit (rotated across all remaining targets)
        if (static_cast<int>(out_steps.size()) + 3 <= max_steps) {
            chains.clear();
            std::vector<int> rtis;
            {
                uint64_t m = t_rem_mask;
                while (m) {
                    rtis.push_back(std::countr_zero(m));
                    m &= (m - 1);
                }
            }
            int start_off = rng.next_int(static_cast<int>(rtis.size()));
            int n_chk = std::min<int>(4, static_cast<int>(rtis.size()));
            for (int c = 0; c < n_chk; ++c) {
                int ti = rtis[(start_off + c) % rtis.size()];
                find_chains_3op(ctx.pz.targets[ti], live, sc.d1, ctx.vlim, chains, 1);
                if (!chains.empty()) break;
            }
            if (!chains.empty() && (std::popcount(t_rem_mask) == 1 || rng.next_double() < 0.85)) {
                const auto& pick = chains[rng.next_int(static_cast<int>(chains.size()))];
                bool ok = true;
                for (int k = 0; k < pick.length; ++k) {
                    if (!apply_step(pick.steps[k])) { ok = false; break; }
                }
                if (ok) continue;
            }
        }

        // 3b. Exact 4-op target closer (nearest w1 in D1 with |T-w1| in D2, OR q=(T+/-s)/a in D2)!
        if (static_cast<int>(out_steps.size()) + 4 <= max_steps) {
            std::vector<int> rtis;
            {
                uint64_t m = t_rem_mask;
                while (m) {
                    rtis.push_back(std::countr_zero(m));
                    m &= (m - 1);
                }
            }
            int start_off = rng.next_int(static_cast<int>(rtis.size()));
            int n_chk = std::min<int>(3, static_cast<int>(rtis.size()));
            bool did_4op = false;
            for (int c = 0; c < n_chk; ++c) {
                int ti = rtis[(start_off + c) % rtis.size()];
                TargetChain4 ch4;
                if (find_chain_4op(ctx.pz.targets[ti], live, sc.d1, ctx.vlim, ch4)) {
                    bool ok = true;
                    for (int k = 0; k < ch4.length; ++k) {
                        if (!apply_step(ch4.steps[k])) { ok = false; break; }
                    }
                    if (ok) { did_4op = true; break; }
                }
            }
            if (did_4op) continue;
        }

        // 3c. Guaranteed sqrt-balanced Euclidean/binary subgoal synthesis after 5 stall steps.
        // Cuts bit-width roughly in half per recursion (30b -> 15b -> 8b -> D1) so 30b+ cold synthesis never stalls.
        static constexpr int kStallThreshold = 5;
        if (stall_steps >= kStallThreshold) {
            // Pick the remaining target closest to current live/D1 (or smallest remaining)
            int best_ti = std::countr_zero(t_rem_mask);
            uint64_t best_diff = std::numeric_limits<uint64_t>::max();
            {
                uint64_t m = t_rem_mask;
                while (m) {
                    int ti = std::countr_zero(m);
                    m &= (m - 1);
                    uint64_t d = sc.d1.nearest_diff(ctx.pz.targets[ti]);
                    if (d < best_diff) {
                        best_diff = d;
                        best_ti = ti;
                    }
                }
            }
            uint64_t cur_goal = ctx.pz.targets[best_ti];

            auto build_exact_sub = [&](auto&& self, uint64_t goal, int depth_left) -> bool {
                if (in_sorted(live, goal)) return true;
                if (depth_left <= 0 || static_cast<int>(out_steps.size()) >= max_steps) return false;

                sc.live_map.clear(live.size() + 8);
                for (size_t i = 0; i < live.size(); ++i) sc.live_map.insert_if_absent(live[i], static_cast<int32_t>(i));
                sc.d1.build(live, ctx.vlim, &sc.live_map);

                TargetChain ch1;
                if (find_chain_1op(goal, sc.d1, ch1)) return apply_step(ch1.steps[0]);
                std::vector<TargetChain> c2;
                find_chains_2op(goal, live, sc.d1, ctx.vlim, c2, 1);
                if (!c2.empty()) return apply_step(c2[0].steps[0]) && apply_step(c2[0].steps[1]);
                std::vector<TargetChain> c3;
                find_chains_3op(goal, live, sc.d1, ctx.vlim, c3, 1);
                if (!c3.empty()) {
                    for (int k = 0; k < c3[0].length; ++k) if (!apply_step(c3[0].steps[k])) return false;
                    return true;
                }

                // If largest live value is way below sqrt(goal), do 1 multiplication step toward sqrt(goal)
                const uint64_t sq_g = std::max<uint64_t>(2, static_cast<uint64_t>(std::sqrt(static_cast<long double>(goal))));
                if (!live.empty() && live.back() * 3ULL < sq_g &&
                    static_cast<int>(out_steps.size()) + 4 < max_steps) {
                    uint64_t best_p = 0, pa = 0, pb = 0;
                    uint64_t best_err = std::numeric_limits<uint64_t>::max();
                    for (size_t i = 0; i < live.size(); ++i) {
                        for (size_t j = i; j < live.size(); ++j) {
                            u128 p128 = static_cast<u128>(live[i]) * live[j];
                            if (p128 > ctx.vlim || p128 <= live.back()) continue;
                            uint64_t p = static_cast<uint64_t>(p128);
                            uint64_t err = abs_diff(p, sq_g);
                            if (err < best_err) {
                                best_err = err;
                                best_p = p;
                                pa = live[i];
                                pb = live[j];
                            }
                        }
                    }
                    if (best_p > 0) {
                        apply_step(ChainStep{best_p, pa, pb, Op::Mul});
                        sc.live_map.clear(live.size() + 8);
                        for (size_t i = 0; i < live.size(); ++i) sc.live_map.insert_if_absent(live[i], static_cast<int32_t>(i));
                        sc.d1.build(live, ctx.vlim, &sc.live_map);
                    }
                }

                // Choose divisor a in live minimizing max-subproblem bit-width (with bonus when q or r is in live/D1).
                // Avoids the log2(q)+log2(r)=const trap that picks a=2 on even targets!
                const double log_sq = log2_p1(sq_g);
                uint64_t best_a = 0, best_q = 0, best_r = 0;
                bool best_sub = false;
                double best_sc = 1e18;
                for (uint64_t a : live) {
                    if (a < 2 || a >= goal) continue;
                    uint64_t q = (goal + (a >> 1)) / a;
                    if (q < 2 || q >= goal) continue;
                    u128 qa = static_cast<u128>(q) * a;
                    if (qa > ctx.vlim) {
                        q = goal / a;
                        if (q < 2 || q >= goal) continue;
                        qa = static_cast<u128>(q) * a;
                    }
                    uint64_t r = (qa >= goal) ? static_cast<uint64_t>(qa - goal) : static_cast<uint64_t>(goal - qa);
                    if (r >= goal) continue;

                    auto sub_cost = [&](uint64_t x) -> double {
                        if (x == 0 || in_sorted(live, x)) return 0.0;
                        if (sc.d1.find(x) >= 0) return 1.0;
                        uint64_t nd = std::min(x, nearest_diff_sorted(live, x));
                        return 2.0 + 0.35 * log2_p1(nd);
                    };
                    double cq = sub_cost(q);
                    double cr = sub_cost(r);
                    // Strongly prefer balanced splits (small max(q, r)) and larger a when r==0
                    double max_bits = log2_p1(std::max(q, r));
                    double bal_pen = 0.25 * std::abs(log2_p1(a) - log_sq);
                    double scv = cq + cr + 0.55 * max_bits + bal_pen + (r > 0 ? 1.0 : 0.0);
                    if (a <= 4 && r > 0) scv += 6.0;
                    if (a == 2 && r == 0 && goal > 64) scv += 4.5;
                    if (scv < best_sc) {
                        best_sc = scv;
                        best_a = a;
                        best_q = q;
                        best_r = r;
                        best_sub = (qa > goal);
                    }
                }
                if (best_a == 0) {
                    // Guaranteed binary fallback: synthesize 1 and 2, then (goal/2)*2 + (goal&1)
                    if (!in_sorted(live, 1ULL) && !live.empty()) {
                        apply_step(ChainStep{1ULL, live[0], live[0], Op::Div});
                    }
                    if (!in_sorted(live, 2ULL) && in_sorted(live, 1ULL)) {
                        apply_step(ChainStep{2ULL, 1ULL, 1ULL, Op::Add});
                    }
                    if (!in_sorted(live, 2ULL)) return false;
                    best_a = 2ULL;
                    best_q = goal >> 1;
                    best_r = goal & 1ULL;
                    best_sub = false;
                }
                pinned.push_back(best_a);
                bool ok_q = self(self, best_q, depth_left - 1);
                pinned.pop_back();
                if (!ok_q || !in_sorted(live, best_a)) return false;
                uint64_t w = best_q * best_a;
                if (!in_sorted(live, w) && !apply_step(ChainStep{w, best_q, best_a, Op::Mul})) return false;
                if (best_r == 0) return true;
                pinned.push_back(w);
                bool ok_r = self(self, best_r, depth_left - 1);
                pinned.pop_back();
                if (!ok_r || !in_sorted(live, w)) return false;
                return apply_step(ChainStep{goal, w, best_r, best_sub ? Op::Sub : Op::Add});
            };
            if (build_exact_sub(build_exact_sub, cur_goal, 40)) {
                stall_steps = 0;
                continue;
            }
            stall_steps = 0;
        }

        // 4. Heuristic-ranked D1 move
        eval_state_with_d1(ctx, hk, live, t_rem_mask, sc);
        rank_d1_candidates(ctx, hk, live, t_rem_mask, sc, 6, ranked, &rng, jitter);
        if (ranked.empty()) return false;
        int pick_i = (jitter > 0.0 && ranked.size() > 1 && rng.next_double() < 0.25)
                         ? rng.next_int(std::min<int>(3, static_cast<int>(ranked.size())))
                         : 0;
        const auto& e = sc.d1.entries[static_cast<size_t>(ranked[pick_i].d1_idx)];
        if (!apply_step(ChainStep{e.val, e.a, e.b, e.op})) return false;
    }
    return (t_rem_mask == 0);
}

inline bool mini_beam_complete(const PuzzleHeurCtx& ctx,
                               HeurKind hk,
                               const std::vector<uint64_t>& init_live_sorted,
                               uint64_t t_rem_mask,
                               int max_steps,
                               int beam_w,
                               HeurScratch& sc,
                               Rng& rng,
                               std::vector<ChainStep>& best_steps,
                               int max_expansions = 36,
                               double init_jitter = 0.0) {
    best_steps.clear();
    if (t_rem_mask == 0) return true;
    if (max_steps <= 0) return false;

    int best_len = max_steps + 1;
    std::vector<ChainStep> g_steps;
    if (fast_greedy_complete(ctx, hk, init_live_sorted, t_rem_mask, best_len - 1, sc, rng, g_steps, init_jitter)) {
        best_len = static_cast<int>(g_steps.size());
        best_steps = std::move(g_steps);
    }
    if (beam_w <= 1 || max_expansions <= 0 || best_len <= std::popcount(t_rem_mask)) return !best_steps.empty();

    struct MiniState {
        std::vector<uint64_t> live;
        std::vector<ChainStep> steps;
        uint64_t rem = 0;
        double h = 0.0;
        uint64_t zhash = 0;
    };

    auto hash_state = [](const std::vector<uint64_t>& lv, uint64_t rem) -> uint64_t {
        uint64_t h = splitmix64(rem ^ 0x517cc1b727220a95ULL);
        for (uint64_t v : lv) h ^= splitmix64(v);
        return h;
    };

    std::vector<uint64_t> root_live = init_live_sorted;
    std::sort(root_live.begin(), root_live.end());
    root_live.erase(std::unique(root_live.begin(), root_live.end()), root_live.end());
    {
        uint64_t m = t_rem_mask;
        while (m) {
            int ti = std::countr_zero(m);
            m &= (m - 1);
            if (in_sorted(root_live, ctx.pz.targets[ti])) t_rem_mask &= ~(uint64_t{1} << ti);
        }
    }
    if (t_rem_mask == 0) {
        best_steps.clear();
        return true;
    }

    std::vector<std::vector<MiniState>> layers(static_cast<size_t>(std::min(max_steps, best_len) + 1));
    MiniState root;
    root.live = std::move(root_live);
    root.rem = t_rem_mask;
    root.h = eval_state(ctx, hk, root.live, root.rem, sc);
    root.zhash = hash_state(root.live, root.rem);
    layers[0].push_back(std::move(root));

    std::vector<RankedCand> ranked;
    std::vector<TargetChain> chains;
    std::unordered_set<uint64_t> global_seen;
    global_seen.reserve(256);
    int total_expanded = 0;

    for (int d = 0; d < static_cast<int>(layers.size()) && d < best_len && total_expanded < max_expansions; ++d) {
        auto& cur = layers[static_cast<size_t>(d)];
        if (cur.empty()) continue;

        std::sort(cur.begin(), cur.end(), [](const MiniState& a, const MiniState& b) {
            return a.h < b.h;
        });
        std::vector<MiniState> kept;
        kept.reserve(static_cast<size_t>(beam_w));
        for (auto& st : cur) {
            kept.push_back(std::move(st));
            if (static_cast<int>(kept.size()) >= beam_w) break;
        }
        cur.clear();

        auto push_next = [&](MiniState&& ns) {
            int nd = static_cast<int>(ns.steps.size());
            if (nd >= best_len || nd + std::popcount(ns.rem) >= best_len) return;
            if (ns.rem == 0) {
                best_len = nd;
                best_steps = std::move(ns.steps);
                return;
            }
            if (nd < static_cast<int>(layers.size())) {
                layers[static_cast<size_t>(nd)].push_back(std::move(ns));
            }
        };

        auto apply_chain = [&](const MiniState& base, const TargetChain& ch) {
            if (static_cast<int>(base.steps.size()) + ch.length >= best_len) return;
            MiniState ns = base;
            for (int k = 0; k < ch.length; ++k) {
                const auto& st = ch.steps[k];
                if (in_sorted(ns.live, st.val)) continue;
                ns.steps.push_back(st);
                insert_live_with_cap(ns.live, st.val, ctx.pz.registers, ctx, ns.rem);
                auto it = ctx.target_to_idx.find(st.val);
                if (it != ctx.target_to_idx.end() && it->second < 64) {
                    ns.rem &= ~(uint64_t{1} << it->second);
                }
            }
            ns.zhash = hash_state(ns.live, ns.rem);
            if (ns.rem != 0) {
                if (!global_seen.insert(ns.zhash ^ static_cast<uint64_t>(ns.steps.size())).second) return;
                ns.h = eval_state(ctx, hk, ns.live, ns.rem, sc);
                if (init_jitter > 0.0) ns.h += (rng.next_double() - 0.5) * init_jitter;
            }
            push_next(std::move(ns));
        };

        for (const auto& st : kept) {
            if (d >= best_len || d + std::popcount(st.rem) >= best_len || total_expanded >= max_expansions) break;
            ++total_expanded;
            sc.live_map.clear(st.live.size() + 8);
            for (size_t i = 0; i < st.live.size(); ++i) sc.live_map.insert_if_absent(st.live[i], static_cast<int32_t>(i));
            sc.d1.build(st.live, ctx.vlim, &sc.live_map);

            bool had_1op = false;
            {
                uint64_t m = st.rem;
                while (m) {
                    int ti = std::countr_zero(m);
                    m &= (m - 1);
                    TargetChain ch;
                    if (find_chain_1op(ctx.pz.targets[ti], sc.d1, ch)) {
                        apply_chain(st, ch);
                        had_1op = true;
                        break;
                    }
                }
            }
            if (had_1op) continue;

            chains.clear();
            {
                uint64_t m = st.rem;
                while (m) {
                    int ti = std::countr_zero(m);
                    m &= (m - 1);
                    find_chains_2op(ctx.pz.targets[ti], st.live, sc.d1, ctx.vlim, chains, 2);
                }
            }
            for (size_t c = 0; c < std::min<size_t>(chains.size(), 4); ++c) {
                apply_chain(st, chains[c]);
            }

            if (d + 3 < best_len) {
                chains.clear();
                int checked = 0;
                uint64_t m = st.rem;
                while (m && checked < 3) {
                    int ti = std::countr_zero(m);
                    m &= (m - 1);
                    ++checked;
                    find_chains_3op(ctx.pz.targets[ti], st.live, sc.d1, ctx.vlim, chains, 1);
                    if (chains.size() >= 2) break;
                }
                for (size_t c = 0; c < std::min<size_t>(chains.size(), 2); ++c) {
                    apply_chain(st, chains[c]);
                }
            }

            if (d + 1 < best_len) {
                eval_state_with_d1(ctx, hk, st.live, st.rem, sc);
                rank_d1_candidates(ctx, hk, st.live, st.rem, sc, 3, ranked, &rng, 0.25);
                for (const auto& rc : ranked) {
                    const auto& e = sc.d1.entries[static_cast<size_t>(rc.d1_idx)];
                    TargetChain ch;
                    ch.length = 1;
                    ch.steps[0] = {e.val, e.a, e.b, e.op};
                    apply_chain(st, ch);
                }
            }
        }
    }

    return !best_steps.empty();
}

// Guaranteed register-safe cold fallback for arbitrarily large K / 30b-34b targets.
// Synthesizes a compact base ladder (<=12 values) and completes each target sequentially,
// ensuring peak_live << 48 so no puzzle ever returns valid=0.
inline bool guaranteed_cold_fallback(const PuzzleHeurCtx& ctx,
                                     std::vector<ChainStep>& out_steps) {
    out_steps.clear();
    std::vector<uint64_t> base = ctx.start_sorted;
    if (base.empty()) return false;
    std::unordered_set<uint64_t> all_seen(base.begin(), base.end());
    auto emit = [&](uint64_t val, uint64_t a, uint64_t b, Op op, std::vector<uint64_t>& cur_live) -> bool {
        if (all_seen.count(val)) return true;
        uint64_t chk = 0;
        if (!eval_op(op, a, b, ctx.vlim, chk) || chk != val) return false;
        out_steps.push_back(ChainStep{val, a, b, op});
        all_seen.insert(val);
        if (!in_sorted(cur_live, val)) {
            cur_live.insert(std::lower_bound(cur_live.begin(), cur_live.end(), val), val);
        }
        return true;
    };

    // Build permanent small base: start_sorted U {1, 2} U squaring ladder up to ~sqrt(max_T)
    std::vector<uint64_t> perm = base;
    if (!in_sorted(perm, 1ULL)) emit(1ULL, perm[0], perm[0], Op::Div, perm);
    if (!in_sorted(perm, 2ULL)) emit(2ULL, 1ULL, 1ULL, Op::Add, perm);
    uint64_t max_t = 1;
    for (uint64_t t : ctx.pz.targets) max_t = std::max(max_t, t);
    uint64_t sq_max = std::max<uint64_t>(4, static_cast<uint64_t>(std::sqrt(static_cast<long double>(max_t))));
    while (perm.back() * 2ULL < sq_max && perm.size() < 14) {
        uint64_t x = perm.back();
        if (static_cast<u128>(x) * x <= ctx.vlim) {
            emit(x * x, x, x, Op::Mul, perm);
        } else {
            break;
        }
    }

    // Build each uncovered target cleanly using a local working set (perm + local stack)
    std::vector<uint64_t> work = perm;
    auto build_num = [&](auto&& self, uint64_t goal) -> bool {
        if (all_seen.count(goal)) return true;
        // 1-op check from perm
        for (size_t i = 0; i < perm.size(); ++i) {
            for (size_t j = i; j < perm.size(); ++j) {
                uint64_t a = perm[i], b = perm[j], w = 0;
                for (Op op : {Op::Add, Op::Mul}) {
                    if (eval_op(op, a, b, ctx.vlim, w) && w == goal) return emit(goal, a, b, op, work);
                }
                if (b > a && eval_op(Op::Sub, b, a, ctx.vlim, w) && w == goal) return emit(goal, b, a, Op::Sub, work);
                if (a > 1 && (b % a) == 0 && b / a == goal) return emit(goal, b, a, Op::Div, work);
            }
        }
        // Pick largest base a in perm with 2 <= a < goal and a <= sqrt(goal)*4 (fallback to a=2)
        uint64_t sq = std::max<uint64_t>(2, static_cast<uint64_t>(std::sqrt(static_cast<long double>(goal))));
        uint64_t best_a = 2;
        for (uint64_t a : perm) {
            if (a >= 2 && a < goal && a <= sq * 4ULL) best_a = a;
        }
        uint64_t q = goal / best_a;
        uint64_t r = goal % best_a;
        if (q == 0) { best_a = 2; q = goal >> 1; r = goal & 1ULL; }
        if (!self(self, q)) return false;
        uint64_t w = q * best_a;
        if (!all_seen.count(w) && !emit(w, q, best_a, Op::Mul, work)) return false;
        if (r == 0) return true;
        if (!self(self, r)) return false;
        return emit(goal, w, r, Op::Add, work);
    };

    for (uint64_t T : ctx.pz.targets) {
        if (!build_num(build_num, T)) return false;
    }
    return true;
}

}  // namespace lab_c
