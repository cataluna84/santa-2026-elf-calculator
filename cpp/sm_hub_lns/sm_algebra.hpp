#pragma once

// Clean-room C++20 Step A: Algebraic Multi-Target Trunk Discovery
// Discovers shared algebraic anchors (exact GCD, shifted GCD, differences/diff-GCD,
// quotients/near-multiples, small-divisor reductions & overshoot lifts) that
// simultaneously reduce >= 2 ripped targets in shared_46_64 and mult_36_64 puzzles.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sm_arith.hpp"
#include "sm_matcher.hpp"

namespace sm_hub {

enum class AnchorKind : uint8_t {
    Gcd = 0U,
    ShiftedGcd = 1U,
    Diff = 2U,
    Quotient = 3U,
    DivLift = 4U
};

inline const char* anchor_kind_name(AnchorKind k) noexcept {
    switch (k) {
        case AnchorKind::Gcd: return "gcd";
        case AnchorKind::ShiftedGcd: return "shifted_gcd";
        case AnchorKind::Diff: return "diff";
        case AnchorKind::Quotient: return "quotient";
        case AnchorKind::DivLift: return "div_lift";
    }
    return "unknown";
}

struct AlgebraicAnchor {
    uint64_t val = 0ULL;
    AnchorKind kind = AnchorKind::Gcd;
    int build_cost = 99;
    int targets_helped = 0;
    double utility = 0.0;
    std::vector<OpStep> steps;
};

// Discover and rank top buildable (1..3-op) algebraic shared anchors for `rem_targets`
// given the current ExactPoolIndex `idx`.
inline std::vector<AlgebraicAnchor> discover_algebraic_anchors(
    const ExactPoolIndex& idx,
    const std::vector<uint64_t>& rem_targets,
    std::size_t max_anchors = 5U,
    int max_anchor_cost = 3,
    uint64_t* candidates_tested_out = nullptr) {
    std::vector<AlgebraicAnchor> out;
    if (rem_targets.size() < 2U) return out;

    const uint64_t L = idx.limit;
    const std::size_t m = rem_targets.size();

    // Small shifts drawn from V (up to 8 smallest values <= 1024)
    std::vector<uint64_t> small_k;
    small_k.reserve(10U);
    for (uint64_t v : idx.V) {
        if (v <= 1024ULL) small_k.push_back(v);
        if (small_k.size() >= 8U) break;
    }

    struct RawCand {
        int freq = 0;
        AnchorKind kind = AnchorKind::Gcd;
    };
    std::unordered_map<uint64_t, RawCand> raw;
    raw.reserve(512U);

    auto bump = [&](uint64_t val, AnchorKind kind, int weight = 1) {
        if (val < 2ULL || val > L || idx.v_map.contains(val)) return;
        auto it = raw.find(val);
        if (it == raw.end()) {
            raw.emplace(val, RawCand{weight, kind});
        } else {
            it->second.freq += weight;
        }
    };

    // 1. Exact pairwise GCDs (+ small divisor reductions of large GCDs)
    static constexpr std::array<uint64_t, 6> kSmallDivs = {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL};
    for (std::size_t i = 0U; i < m; ++i) {
        for (std::size_t j = i + 1U; j < m; ++j) {
            const uint64_t g = u64_gcd(rem_targets[i], rem_targets[j]);
            if (g >= 2ULL) {
                bump(g, AnchorKind::Gcd, (g >= 16ULL) ? 3 : 1);
                if (g >= 32ULL) {
                    for (uint64_t d : kSmallDivs) {
                        if ((g % d) == 0ULL && (g / d) >= 4ULL) {
                            bump(g / d, AnchorKind::Gcd, 1);
                        }
                    }
                }
            }
        }
    }

    // 2. Shifted pairwise GCDs: gcd(T_i +- k, T_j +- k') for k, k' in {0} U small_k (cap pairs for speed)
    const std::size_t m_shift = std::min<std::size_t>(m, 10U);
    const std::size_t n_sk = std::min<std::size_t>(small_k.size(), 5U);
    for (std::size_t i = 0U; i < m_shift; ++i) {
        const uint64_t ti = rem_targets[i];
        std::array<uint64_t, 11> si_vals{};
        std::size_t nsi = 0U;
        si_vals[nsi++] = ti;
        for (std::size_t a = 0U; a < n_sk; ++a) {
            const uint64_t k = small_k[a];
            if (ti > k) si_vals[nsi++] = ti - k;
            if (ti <= L - k) si_vals[nsi++] = ti + k;
        }
        for (std::size_t j = i + 1U; j < m_shift; ++j) {
            const uint64_t tj = rem_targets[j];
            std::array<uint64_t, 11> sj_vals{};
            std::size_t nsj = 0U;
            sj_vals[nsj++] = tj;
            for (std::size_t b = 0U; b < n_sk; ++b) {
                const uint64_t k = small_k[b];
                if (tj > k) sj_vals[nsj++] = tj - k;
                if (tj <= L - k) sj_vals[nsj++] = tj + k;
            }
            for (std::size_t a = 0U; a < nsi; ++a) {
                for (std::size_t b = 0U; b < nsj; ++b) {
                    if (a == 0U && b == 0U) continue;  // covered in exact GCD
                    const uint64_t g = u64_gcd(si_vals[a], sj_vals[b]);
                    if (g >= 12ULL) {
                        bump(g, AnchorKind::ShiftedGcd, (g >= 64ULL) ? 3 : 2);
                    }
                }
            }
        }
    }

    // 3. Pairwise differences |T_i - T_j| & diff-GCDs
    std::vector<uint64_t> diffs;
    diffs.reserve(m * (m - 1U) / 2U);
    for (std::size_t i = 0U; i < m; ++i) {
        for (std::size_t j = i + 1U; j < m; ++j) {
            const uint64_t hi = std::max(rem_targets[i], rem_targets[j]);
            const uint64_t lo = std::min(rem_targets[i], rem_targets[j]);
            if (hi > lo) {
                const uint64_t d = hi - lo;
                diffs.push_back(d);
                bump(d, AnchorKind::Diff, 2);
            }
        }
    }
    std::sort(diffs.begin(), diffs.end());
    diffs.erase(std::unique(diffs.begin(), diffs.end()), diffs.end());
    const std::size_t nd = std::min<std::size_t>(diffs.size(), 24U);
    for (std::size_t i = 0U; i < nd; ++i) {
        for (std::size_t j = i + 1U; j < nd; ++j) {
            const uint64_t g = u64_gcd(diffs[i], diffs[j]);
            if (g >= 8ULL) {
                bump(g, AnchorKind::Diff, (g >= 64ULL) ? 3 : 2);
            }
        }
    }

    // 4. Pairwise quotients floor(T_j / T_i) and ceil(T_j / T_i), plus common quotients T_i / d
    for (std::size_t i = 0U; i < m; ++i) {
        for (std::size_t j = i + 1U; j < m; ++j) {
            const uint64_t hi = std::max(rem_targets[i], rem_targets[j]);
            const uint64_t lo = std::min(rem_targets[i], rem_targets[j]);
            if (lo > 0ULL && hi > lo) {
                const uint64_t q = hi / lo;
                if (q >= 2ULL) {
                    bump(q, AnchorKind::Quotient, 2);
                    if ((hi % lo) != 0ULL && q < L) bump(q + 1ULL, AnchorKind::Quotient, 1);
                }
            }
        }
    }

    // Common quotients across targets via small divisors d in V
    std::unordered_map<uint64_t, int> q_hits;
    q_hits.reserve(128U);
    for (uint64_t t : rem_targets) {
        for (uint64_t d : small_k) {
            if (d <= 1ULL) continue;
            if ((t % d) == 0ULL) {
                bump(t / d, AnchorKind::DivLift, 2);
            } else {
                const uint64_t q = t / d;
                if (q >= 8ULL) {
                    if (++q_hits[q] >= 2) bump(q, AnchorKind::Quotient, 3);
                    if (++q_hits[q + 1ULL] >= 2) bump(q + 1ULL, AnchorKind::Quotient, 2);
                }
            }
            if (static_cast<uint128_t>(t) * static_cast<uint128_t>(d) <= static_cast<uint128_t>(L)) {
                bump(t * d, AnchorKind::DivLift, 1);
            }
        }
    }

    // 5. Also check top D1(V) values that divide >= 2 targets (or divide T +- k) directly!
    // Fast sample: scan divisors in D1(V) via gcd(T_i, T_j) already done; also check small D1(V) <= 4096
    for (uint64_t d1v : idx.d1_sorted) {
        if (d1v > 4096ULL) break;
        if (d1v < 3ULL) continue;
        int div_cnt = 0;
        for (uint64_t t : rem_targets) {
            const uint64_t r = t % d1v;
            if (r == 0ULL || r == 1ULL || r == d1v - 1ULL) ++div_cnt;
        }
        if (div_cnt >= 3) {
            bump(d1v, AnchorKind::Gcd, div_cnt);
        }
    }

    // Rank raw candidates by prior weight & filter to top 80 to test buildability
    struct RankedRaw {
        uint64_t val = 0ULL;
        int freq = 0;
        AnchorKind kind = AnchorKind::Gcd;
    };
    std::vector<RankedRaw> ranked;
    ranked.reserve(raw.size());
    for (const auto& kv : raw) {
        int bonus = 0;
        // Prefer candidates already in D1(V) or D2(K)
        if (idx.d1_map.contains(kv.first)) bonus += 6;
        else if (idx.d2_map.contains(kv.first)) bonus += 3;
        ranked.push_back(RankedRaw{kv.first, kv.second.freq + bonus, kv.second.kind});
    }
    std::sort(ranked.begin(), ranked.end(), [](const RankedRaw& a, const RankedRaw& b) {
        if (a.freq != b.freq) return a.freq > b.freq;
        return a.val < b.val;
    });

    const std::size_t max_test = std::min<std::size_t>(ranked.size(), 64U);
    if (candidates_tested_out) *candidates_tested_out += static_cast<uint64_t>(max_test);

    // Evaluate buildability (<= max_anchor_cost) and exact multi-target unlock utility
    for (std::size_t ci = 0U; ci < max_test; ++ci) {
        const uint64_t a = ranked[ci].val;
        std::vector<OpStep> steps;
        int cost = 99;
        if (!idx.find_best_recipe(a, max_anchor_cost, steps, cost)) continue;
        if (cost <= 0 || cost > max_anchor_cost) continue;

        int helped = 0;
        double gain = 0.0;

        for (uint64_t T : rem_targets) {
            if (T == a) {
                ++helped;
                gain += 5.0;
                continue;
            }
            // Check 1-op unlock from {a} x V
            bool unlocked1 = false;
            if (T > a && idx.v_map.contains(T - a)) unlocked1 = true;
            else if (a > T && idx.v_map.contains(a - T)) unlocked1 = true;
            else if (T <= L - a && idx.v_map.contains(T + a)) unlocked1 = true;
            else if ((T % a) == 0ULL && idx.v_map.contains(T / a)) unlocked1 = true;
            else if ((a % T) == 0ULL && idx.v_map.contains(a / T)) unlocked1 = true;
            else if (static_cast<uint128_t>(T) * static_cast<uint128_t>(a) <= static_cast<uint128_t>(L) &&
                     idx.v_map.contains(T * a)) unlocked1 = true;

            if (unlocked1) {
                ++helped;
                gain += 4.5;
                continue;
            }

            // Check 2-op unlock from {a} x D1(V)
            bool unlocked2 = false;
            if (T > a && idx.d1_map.contains(T - a)) unlocked2 = true;
            else if (a > T && idx.d1_map.contains(a - T)) unlocked2 = true;
            else if (T <= L - a && idx.d1_map.contains(T + a)) unlocked2 = true;
            else if ((T % a) == 0ULL && idx.d1_map.contains(T / a)) unlocked2 = true;
            else if ((a % T) == 0ULL && idx.d1_map.contains(a / T)) unlocked2 = true;
            else if (static_cast<uint128_t>(T) * static_cast<uint128_t>(a) <= static_cast<uint128_t>(L) &&
                     idx.d1_map.contains(T * a)) unlocked2 = true;

            if (unlocked2) {
                ++helped;
                gain += 2.6;
                continue;
            }

            // Check exact divisibility or small-remainder QR reduction via a
            if (a >= 4ULL) {
                const uint64_t r = T % a;
                const uint64_t rmin = std::min(r, a - r);
                if (r == 0ULL) {
                    ++helped;
                    gain += (a >= 16ULL) ? 1.8 : 0.9;
                } else if (idx.v_map.contains(rmin)) {
                    ++helped;
                    gain += (a >= 16ULL) ? 1.6 : 0.8;
                } else if (idx.d1_map.contains(rmin) && a >= 64ULL) {
                    ++helped;
                    gain += 1.2;
                }
            }
        }

        const double net = gain - 1.75 * static_cast<double>(cost);
        if (helped >= 2 && net > 0.4) {
            AlgebraicAnchor anc{};
            anc.val = a;
            anc.kind = ranked[ci].kind;
            anc.build_cost = cost;
            anc.targets_helped = helped;
            anc.utility = net;
            anc.steps = std::move(steps);
            out.push_back(std::move(anc));
        }
    }

    std::sort(out.begin(), out.end(), [](const AlgebraicAnchor& x, const AlgebraicAnchor& y) {
        if (x.utility != y.utility) return x.utility > y.utility;
        if (x.targets_helped != y.targets_helped) return x.targets_helped > y.targets_helped;
        return x.build_cost < y.build_cost;
    });

    if (out.size() > max_anchors) out.resize(max_anchors);
    return out;
}

}  // namespace sm_hub
