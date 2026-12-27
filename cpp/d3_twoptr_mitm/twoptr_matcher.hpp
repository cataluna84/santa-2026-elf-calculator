#pragma once

// Clean-room C++20 Multi-Target Simultaneous Two-Pointer Exact MITM Matcher
// covering Costs 1..7: D1, D2, D3, D2 op D1, D3 op K, D2 ±/*// D2, D3 ±/*// D1,
// D3 ±/*// D2, QR-MITM (q*u ± r), T ± k in D2 ± D2, D3 ± D3, and T ± k in D3 ± D2.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "d3_table.hpp"

namespace d3_twoptr {

struct CandidateHit {
    bool valid = false;
    uint64_t target = 0ULL;
    int marginal_ops = 999;
    int targets_hit = 0;
    int nominal_cost = 999;
    double score = 0.0;  // higher is better for tie-break among equal ops/target
    std::string tag;
    std::vector<OpStep> steps;
};

struct MatchTimings {
    double c1_4_ms = 0.0;
    double c5_ms = 0.0;
    double c6_ms = 0.0;
    double c7_ms = 0.0;
};

namespace detail {

template <typename Callback>
inline void twoptr_sum_small_large(
    const std::vector<uint64_t>& S,
    const std::vector<uint64_t>& L,
    uint64_t T,
    int max_hits,
    Callback&& cb) {
    if (S.empty() || L.empty() || T < 2ULL || max_hits <= 0) return;
    auto it = std::upper_bound(L.begin(), L.end(), T);
    if (it == L.begin()) return;
    std::size_t j = static_cast<std::size_t>(it - L.begin()) - 1U;
    int hits = 0;
    const std::size_t nS = S.size();
    for (std::size_t i = 0U; i < nS; ++i) {
        const uint64_t s = S[i];
        if (s >= T) break;
        const uint64_t need = T - s;
        while (j >= 64U && L[j - 64U] > need) j -= 64U;
        while (j >= 8U && L[j - 8U] > need) j -= 8U;
        while (j > 0U && L[j] > need) --j;
        if (L[j] == need) {
            cb(i, j);
            if (++hits >= max_hits) return;
        }
        if (j == 0U && L[0] > need) break;
    }
}

// Finds (il, is) with L[il] - S[is] == T  <=>  L[il] == S[is] + T
template <typename Callback>
inline void twoptr_diff_large_minus_small(
    const std::vector<uint64_t>& L,
    const std::vector<uint64_t>& S,
    uint64_t T,
    uint64_t limit,
    int max_hits,
    Callback&& cb) {
    if (S.empty() || L.empty() || T >= limit || max_hits <= 0) return;
    const std::size_t nL = L.size();
    const std::size_t nS = S.size();
    auto it = std::lower_bound(L.begin(), L.end(), T + 1ULL);
    if (it == L.end()) return;
    std::size_t j = static_cast<std::size_t>(it - L.begin());
    int hits = 0;
    for (std::size_t i = 0U; i < nS; ++i) {
        const uint64_t s = S[i];
        if (s > limit - T) break;
        const uint64_t need = s + T;
        while (j + 64U < nL && L[j + 64U] < need) j += 64U;
        while (j + 8U < nL && L[j + 8U] < need) j += 8U;
        while (j < nL && L[j] < need) ++j;
        if (j >= nL) break;
        if (L[j] == need) {
            cb(j, i);
            if (++hits >= max_hits) return;
        }
    }
}

// Finds (is, il) with S[is] - L[il] == T  <=>  L[il] == S[is] - T
template <typename Callback>
inline void twoptr_diff_small_minus_large(
    const std::vector<uint64_t>& S,
    const std::vector<uint64_t>& L,
    uint64_t T,
    int max_hits,
    Callback&& cb) {
    if (S.empty() || L.empty() || max_hits <= 0) return;
    const std::size_t nL = L.size();
    const std::size_t nS = S.size();
    auto it = std::lower_bound(S.begin(), S.end(), T + 1ULL);
    if (it == S.end()) return;
    std::size_t j = 0U;
    int hits = 0;
    for (std::size_t i = static_cast<std::size_t>(it - S.begin()); i < nS; ++i) {
        const uint64_t need = S[i] - T;
        while (j + 64U < nL && L[j + 64U] < need) j += 64U;
        while (j + 8U < nL && L[j + 8U] < need) j += 8U;
        while (j < nL && L[j] < need) ++j;
        if (j >= nL) break;
        if (L[j] == need) {
            cb(i, j);
            if (++hits >= max_hits) return;
        }
    }
}

// Finds (i, j) with i <= j and A[i] + A[j] == T
template <typename Callback>
inline void twoptr_same_sum(
    const std::vector<uint64_t>& A,
    uint64_t T,
    int max_hits,
    Callback&& cb) {
    if (A.empty() || T < 2ULL || max_hits <= 0) return;
    auto it = std::upper_bound(A.begin(), A.end(), T);
    if (it == A.begin()) return;
    std::size_t i = 0U;
    std::size_t j = static_cast<std::size_t>(it - A.begin()) - 1U;
    int hits = 0;
    while (i <= j) {
        const uint64_t a = A[i];
        if (a >= T) break;
        const uint64_t need = T - a;
        const uint64_t b = A[j];
        if (b == need) {
            cb(i, j);
            if (++hits >= max_hits) return;
            ++i;
            if (j == 0U) break;
            --j;
        } else if (b < need) {
            ++i;
        } else {
            if (j == 0U) break;
            --j;
        }
    }
}

// Finds (j, i) with A[j] - A[i] == T
template <typename Callback>
inline void twoptr_same_diff(
    const std::vector<uint64_t>& A,
    uint64_t T,
    uint64_t limit,
    int max_hits,
    Callback&& cb) {
    if (A.empty() || T >= limit || max_hits <= 0) return;
    const std::size_t n = A.size();
    auto it = std::lower_bound(A.begin(), A.end(), T + 1ULL);
    if (it == A.end()) return;
    std::size_t i = 0U;
    std::size_t j = static_cast<std::size_t>(it - A.begin());
    int hits = 0;
    while (i < n && j < n) {
        const uint64_t a = A[i];
        if (a > limit - T) break;
        const uint64_t need = a + T;
        const uint64_t b = A[j];
        if (b == need) {
            cb(j, i);
            if (++hits >= max_hits) return;
            ++i;
            ++j;
        } else if (b < need) {
            ++j;
        } else {
            ++i;
        }
    }
}

// Deduplicate a raw step list against K, verify exact arithmetic, and score sharing/utility.
inline CandidateHit finalize_candidate(
    const D3Table& tbl,
    uint64_t target,
    int nominal_cost,
    const char* tag,
    const std::vector<OpStep>& raw_steps,
    const std::vector<uint64_t>& rem_targets,
    const std::array<int, 16>& bucket_counts) {
    CandidateHit hit{};
    hit.target = target;
    hit.nominal_cost = nominal_cost;
    hit.tag = tag;

    std::unordered_set<uint64_t> avail;
    avail.reserve(tbl.K.size() * 2U + raw_steps.size() * 2U + 16U);
    for (uint64_t v : tbl.K) avail.insert(v);

    std::vector<OpStep> dedup;
    dedup.reserve(raw_steps.size());

    for (const OpStep& st : raw_steps) {
        if (avail.count(st.out) != 0U) continue;
        if (avail.count(st.a) == 0U || avail.count(st.b) == 0U) {
            return CandidateHit{};
        }
        uint64_t check = 0ULL;
        if (!eval_op(st.op, st.a, st.b, tbl.limit, check) || check != st.out) {
            return CandidateHit{};
        }
        dedup.push_back(st);
        avail.insert(st.out);
    }

    if (avail.count(target) == 0U) {
        return CandidateHit{};
    }

    int thit = 0;
    for (uint64_t rt : rem_targets) {
        if (!tbl.has_k(rt) && avail.count(rt) != 0U) {
            ++thit;
        }
    }
    if (thit <= 0) thit = 1;

    // Sharing & diversity tie-break score (only breaks ties on marginal_ops / targets_hit)
    double score = 0.0;
    for (const OpStep& st : dedup) {
        const int bl = bit_len(st.out);
        const int bkt = std::min(15, std::max(0, (bl - 1) / 4));
        // Favor filling sparse bit buckets
        score += 1.0 / (1.0 + static_cast<double>(bucket_counts[static_cast<std::size_t>(bkt)]));
        // Bonus if intermediate is close to another remaining target
        for (uint64_t rt : rem_targets) {
            if (rt == target) continue;
            const uint64_t diff = (rt > st.out) ? (rt - st.out) : (st.out - rt);
            if (diff == 0ULL) {
                score += 10.0;
            } else {
                const int d_bits = bit_len(diff);
                const int t_bits = bit_len(rt);
                if (d_bits + 6 <= t_bits) {
                    score += 0.25 * static_cast<double>(t_bits - d_bits);
                }
            }
        }
    }
    // Slight preference for solving larger targets when tied
    score += 0.01 * static_cast<double>(bit_len(target));

    hit.valid = true;
    hit.marginal_ops = static_cast<int>(dedup.size());
    hit.targets_hit = thit;
    hit.score = score;
    hit.steps = std::move(dedup);
    return hit;
}

inline bool is_better_hit(const CandidateHit& a, const CandidateHit& b) noexcept {
    if (!a.valid) return false;
    if (!b.valid) return true;
    // Compare exact ops per target covered: a.marginal_ops / a.targets_hit < b.marginal_ops / b.targets_hit
    const int lhs = a.marginal_ops * b.targets_hit;
    const int rhs = b.marginal_ops * a.targets_hit;
    if (lhs != rhs) return lhs < rhs;
    if (a.targets_hit != b.targets_hit) return a.targets_hit > b.targets_hit;
    if (a.marginal_ops != b.marginal_ops) return a.marginal_ops < b.marginal_ops;
    return a.score > b.score;
}

// (helper section end)

}  // namespace detail

// Searches simultaneously across ALL remaining targets `rem_targets` for the cheapest exact
// expression tree (Costs 1..7) over `tbl`.
inline CandidateHit find_best_multitarget_hit(
    const D3Table& tbl,
    const std::vector<uint64_t>& rem_targets,
    int num_threads = 4,
    int max_cost = 7,
    MatchTimings* timings_out = nullptr) {
    using Clock = std::chrono::steady_clock;
    MatchTimings mt{};
    if (rem_targets.empty() || tbl.K.empty()) {
        if (timings_out) *timings_out = mt;
        return CandidateHit{};
    }

    std::array<int, 16> bucket_counts{};
    for (uint64_t v : tbl.K) {
        const int bkt = std::min(15, std::max(0, (bit_len(v) - 1) / 4));
        ++bucket_counts[static_cast<std::size_t>(bkt)];
    }

    CandidateHit best{};
    auto consider = [&](CandidateHit&& cand) {
        if (detail::is_better_hit(cand, best)) {
            best = std::move(cand);
        }
    };

    const std::size_t nR = rem_targets.size();
    const std::size_t nK = tbl.K.size();
    const std::size_t n1 = tbl.d1_vals.size();
    const std::size_t n2 = tbl.d2_vals.size();
    const std::size_t n3 = tbl.d3_vals.size();
    const uint64_t L = tbl.limit;

    // -------------------------------------------------------------------------
    // TIER 1..3: Direct lookup in D1 (1 op), D2 (2 ops), D3 (3 ops)
    // -------------------------------------------------------------------------
    const auto t0 = Clock::now();
    std::vector<OpStep> buf;
    buf.reserve(12);

    for (uint64_t T : rem_targets) {
        if (tbl.has_k(T)) {
            CandidateHit h{};
            h.valid = true;
            h.target = T;
            h.marginal_ops = 0;
            h.targets_hit = 1;
            h.nominal_cost = 0;
            h.tag = "k";
            consider(std::move(h));
            continue;
        }
        const int i1 = tbl.find_d1(T);
        if (i1 >= 0) {
            buf.clear();
            tbl.emit_d1(static_cast<std::size_t>(i1), buf);
            consider(detail::finalize_candidate(tbl, T, 1, "d1", buf, rem_targets, bucket_counts));
            continue;
        }
        if (max_cost >= 2) {
            const int i2 = tbl.find_d2(T);
            if (i2 >= 0) {
                buf.clear();
                tbl.emit_d2(static_cast<std::size_t>(i2), buf);
                consider(detail::finalize_candidate(tbl, T, 2, "d2", buf, rem_targets, bucket_counts));
                continue;
            }
        }
        if (max_cost >= 3 && n3 > 0U) {
            const int i3 = tbl.find_d3(T);
            if (i3 >= 0) {
                buf.clear();
                tbl.emit_d3(static_cast<std::size_t>(i3), buf);
                consider(detail::finalize_candidate(tbl, T, 3, "d3", buf, rem_targets, bucket_counts));
            }
        }
    }

    if (best.valid && best.marginal_ops <= 3) {
        mt.c1_4_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (timings_out) *timings_out = mt;
        return best;
    }

    // -------------------------------------------------------------------------
    // TIER 4: Cost 4 (D3 op K, D2 op D1)
    // -------------------------------------------------------------------------
    if (max_cost >= 4) {
        for (uint64_t T : rem_targets) {
            // 4A. D3 op K == T (binary search in D3)
            if (n3 > 0U) {
                for (std::size_t ki = 0U; ki < nK; ++ki) {
                    const uint64_t k = tbl.K[ki];
                    // d3 + k == T => d3 = T - k
                    if (T > k) {
                        const int idx = tbl.find_d3(T - k);
                        if (idx >= 0) {
                            buf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(idx), buf);
                            buf.push_back(OpStep{OP_ADD, T - k, k, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d3k", buf, rem_targets, bucket_counts));
                        }
                    }
                    // d3 - k == T => d3 = T + k
                    if (T <= L - k) {
                        const int idx = tbl.find_d3(T + k);
                        if (idx >= 0) {
                            buf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(idx), buf);
                            buf.push_back(OpStep{OP_SUB, T + k, k, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d3k", buf, rem_targets, bucket_counts));
                        }
                    }
                    // k - d3 == T => d3 = k - T
                    if (k > T) {
                        const int idx = tbl.find_d3(k - T);
                        if (idx >= 0) {
                            buf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(idx), buf);
                            buf.push_back(OpStep{OP_SUB, k, k - T, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d3k", buf, rem_targets, bucket_counts));
                        }
                    }
                    // d3 * k == T
                    if (k > 1ULL && (T % k) == 0ULL) {
                        const uint64_t q = T / k;
                        const int idx = tbl.find_d3(q);
                        if (idx >= 0) {
                            buf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(idx), buf);
                            buf.push_back(OpStep{OP_MUL, q, k, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d3k", buf, rem_targets, bucket_counts));
                        }
                    }
                    // d3 / k == T => d3 = T * k
                    if (k > 1ULL && T <= L / k) {
                        const uint64_t p = T * k;
                        const int idx = tbl.find_d3(p);
                        if (idx >= 0) {
                            buf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(idx), buf);
                            buf.push_back(OpStep{OP_DIV, p, k, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d3k", buf, rem_targets, bucket_counts));
                        }
                    }
                    // k / d3 == T => d3 = k / T
                    if (k >= T && (k % T) == 0ULL) {
                        const uint64_t q = k / T;
                        const int idx = tbl.find_d3(q);
                        if (idx >= 0) {
                            buf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(idx), buf);
                            buf.push_back(OpStep{OP_DIV, k, q, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d3k", buf, rem_targets, bucket_counts));
                        }
                    }
                }
            }

            // 4B. D2 op D1 == T (two-pointer ± and exact */)
            if (n2 > 0U && n1 > 0U) {
                detail::twoptr_sum_small_large(tbl.d1_vals, tbl.d2_vals, T, 3, [&](std::size_t i1, std::size_t i2) {
                    buf.clear();
                    tbl.emit_d1(i1, buf);
                    tbl.emit_d2(i2, buf);
                    buf.push_back(OpStep{OP_ADD, tbl.d1_vals[i1], tbl.d2_vals[i2], T});
                    consider(detail::finalize_candidate(tbl, T, 4, "c4_d2d1", buf, rem_targets, bucket_counts));
                });
                detail::twoptr_diff_large_minus_small(tbl.d2_vals, tbl.d1_vals, T, L, 3, [&](std::size_t i2, std::size_t i1) {
                    buf.clear();
                    tbl.emit_d2(i2, buf);
                    tbl.emit_d1(i1, buf);
                    buf.push_back(OpStep{OP_SUB, tbl.d2_vals[i2], tbl.d1_vals[i1], T});
                    consider(detail::finalize_candidate(tbl, T, 4, "c4_d2d1", buf, rem_targets, bucket_counts));
                });
                detail::twoptr_diff_small_minus_large(tbl.d1_vals, tbl.d2_vals, T, 3, [&](std::size_t i1, std::size_t i2) {
                    buf.clear();
                    tbl.emit_d1(i1, buf);
                    tbl.emit_d2(i2, buf);
                    buf.push_back(OpStep{OP_SUB, tbl.d1_vals[i1], tbl.d2_vals[i2], T});
                    consider(detail::finalize_candidate(tbl, T, 4, "c4_d2d1", buf, rem_targets, bucket_counts));
                });
                for (std::size_t i1 = 0U; i1 < n1; ++i1) {
                    const uint64_t a = tbl.d1_vals[i1];
                    if (a > 1ULL && (T % a) == 0ULL) {
                        const uint64_t q = T / a;
                        const int i2 = tbl.find_d2(q);
                        if (i2 >= 0) {
                            buf.clear();
                            tbl.emit_d1(i1, buf);
                            tbl.emit_d2(static_cast<std::size_t>(i2), buf);
                            buf.push_back(OpStep{OP_MUL, a, q, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d2d1", buf, rem_targets, bucket_counts));
                        }
                    }
                    if (a > 1ULL && T <= L / a) {
                        const uint64_t p = T * a;
                        const int i2 = tbl.find_d2(p);
                        if (i2 >= 0) {
                            buf.clear();
                            tbl.emit_d1(i1, buf);
                            tbl.emit_d2(static_cast<std::size_t>(i2), buf);
                            buf.push_back(OpStep{OP_DIV, p, a, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d2d1", buf, rem_targets, bucket_counts));
                        }
                    }
                    if (a >= T && (a % T) == 0ULL) {
                        const uint64_t q = a / T;
                        const int i2 = tbl.find_d2(q);
                        if (i2 >= 0) {
                            buf.clear();
                            tbl.emit_d1(i1, buf);
                            tbl.emit_d2(static_cast<std::size_t>(i2), buf);
                            buf.push_back(OpStep{OP_DIV, a, q, T});
                            consider(detail::finalize_candidate(tbl, T, 4, "c4_d2d1", buf, rem_targets, bucket_counts));
                        }
                    }
                }
            }
        }
    }
    const auto t1 = Clock::now();
    mt.c1_4_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (best.valid && best.marginal_ops <= 4) {
        if (timings_out) *timings_out = mt;
        return best;
    }

    int T_omp = std::max(1, num_threads);
#ifdef _OPENMP
    T_omp = std::min(T_omp, std::max(1, omp_get_max_threads()));
#else
    T_omp = 1;
#endif

    // -------------------------------------------------------------------------
    // TIER 5: Cost 5
    //   5A. Two-Pointer D2 + D2, D2 - D2, exact D2 * D2, D2 / D2
    //   5B. Two-Pointer D3 ± D1, exact D3 * D1, D3 / D1, D1 / D3
    //   5C. QR-MITM Cost 5: T = q*u ± r with (u in K, q in D3, r in K) or (u in D1, q in D2, r in K)
    // -------------------------------------------------------------------------
    if (max_cost >= 5) {
        std::vector<CandidateHit> per_t_best(nR);

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_omp) schedule(dynamic, 1)
#endif
        for (std::size_t ti = 0U; ti < nR; ++ti) {
            const uint64_t T = rem_targets[ti];
            CandidateHit local_best{};
            std::vector<OpStep> lbuf;
            lbuf.reserve(16);

            auto lconsider = [&](CandidateHit&& cand) {
                if (detail::is_better_hit(cand, local_best)) {
                    local_best = std::move(cand);
                }
            };

            // 5A. D2 + D2 and D2 - D2
            if (n2 > 0U) {
                detail::twoptr_same_sum(tbl.d2_vals, T, 4, [&](std::size_t ia, std::size_t ib) {
                    lbuf.clear();
                    tbl.emit_d2(ia, lbuf);
                    if (ib != ia) tbl.emit_d2(ib, lbuf);
                    lbuf.push_back(OpStep{OP_ADD, tbl.d2_vals[ia], tbl.d2_vals[ib], T});
                    lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d2d2", lbuf, rem_targets, bucket_counts));
                });
                detail::twoptr_same_diff(tbl.d2_vals, T, L, 4, [&](std::size_t ij, std::size_t ii) {
                    lbuf.clear();
                    tbl.emit_d2(ij, lbuf);
                    tbl.emit_d2(ii, lbuf);
                    lbuf.push_back(OpStep{OP_SUB, tbl.d2_vals[ij], tbl.d2_vals[ii], T});
                    lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d2d2", lbuf, rem_targets, bucket_counts));
                });
                // D2 * D2 == T
                for (std::size_t ia = 0U; ia < n2; ++ia) {
                    const uint64_t a = tbl.d2_vals[ia];
                    if (a <= 1ULL) continue;
                    if (a > T / a) break;
                    if ((T % a) == 0ULL) {
                        const uint64_t b = T / a;
                        const int ib = tbl.find_d2(b);
                        if (ib >= 0) {
                            lbuf.clear();
                            tbl.emit_d2(ia, lbuf);
                            if (static_cast<std::size_t>(ib) != ia) tbl.emit_d2(static_cast<std::size_t>(ib), lbuf);
                            lbuf.push_back(OpStep{OP_MUL, a, b, T});
                            lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d2d2", lbuf, rem_targets, bucket_counts));
                            break;
                        }
                    }
                }
                // D2 / D2 == T
                const uint64_t max_b = L / T;
                for (std::size_t ib = 0U; ib < n2; ++ib) {
                    const uint64_t b = tbl.d2_vals[ib];
                    if (b > max_b) break;
                    if (b <= 1ULL) continue;
                    const uint64_t a = b * T;
                    const int ia = tbl.find_d2(a);
                    if (ia >= 0) {
                        lbuf.clear();
                        tbl.emit_d2(static_cast<std::size_t>(ia), lbuf);
                        tbl.emit_d2(ib, lbuf);
                        lbuf.push_back(OpStep{OP_DIV, a, b, T});
                        lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d2d2", lbuf, rem_targets, bucket_counts));
                        break;
                    }
                }
            }

            // 5B. D3 ± D1, D3 * D1, D3 / D1, D1 / D3
            if (n3 > 0U && n1 > 0U) {
                detail::twoptr_sum_small_large(tbl.d1_vals, tbl.d3_vals, T, 3, [&](std::size_t i1, std::size_t i3) {
                    lbuf.clear();
                    tbl.emit_d1(i1, lbuf);
                    tbl.emit_d3(i3, lbuf);
                    lbuf.push_back(OpStep{OP_ADD, tbl.d1_vals[i1], tbl.d3_vals[i3], T});
                    lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d3d1", lbuf, rem_targets, bucket_counts));
                });
                detail::twoptr_diff_large_minus_small(tbl.d3_vals, tbl.d1_vals, T, L, 3, [&](std::size_t i3, std::size_t i1) {
                    lbuf.clear();
                    tbl.emit_d3(i3, lbuf);
                    tbl.emit_d1(i1, lbuf);
                    lbuf.push_back(OpStep{OP_SUB, tbl.d3_vals[i3], tbl.d1_vals[i1], T});
                    lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d3d1", lbuf, rem_targets, bucket_counts));
                });
                detail::twoptr_diff_small_minus_large(tbl.d1_vals, tbl.d3_vals, T, 3, [&](std::size_t i1, std::size_t i3) {
                    lbuf.clear();
                    tbl.emit_d1(i1, lbuf);
                    tbl.emit_d3(i3, lbuf);
                    lbuf.push_back(OpStep{OP_SUB, tbl.d1_vals[i1], tbl.d3_vals[i3], T});
                    lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d3d1", lbuf, rem_targets, bucket_counts));
                });
                for (std::size_t i1 = 0U; i1 < n1; ++i1) {
                    const uint64_t a = tbl.d1_vals[i1];
                    if (a > 1ULL && (T % a) == 0ULL) {
                        const uint64_t q = T / a;
                        const int i3 = tbl.find_d3(q);
                        if (i3 >= 0) {
                            lbuf.clear();
                            tbl.emit_d1(i1, lbuf);
                            tbl.emit_d3(static_cast<std::size_t>(i3), lbuf);
                            lbuf.push_back(OpStep{OP_MUL, a, q, T});
                            lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d3d1", lbuf, rem_targets, bucket_counts));
                        }
                    }
                    if (a > 1ULL && T <= L / a) {
                        const uint64_t p = T * a;
                        const int i3 = tbl.find_d3(p);
                        if (i3 >= 0) {
                            lbuf.clear();
                            tbl.emit_d1(i1, lbuf);
                            tbl.emit_d3(static_cast<std::size_t>(i3), lbuf);
                            lbuf.push_back(OpStep{OP_DIV, p, a, T});
                            lconsider(detail::finalize_candidate(tbl, T, 5, "c5_d3d1", lbuf, rem_targets, bucket_counts));
                        }
                    }
                }
            }

            // 5C. QR-MITM Cost <= 5:
            //   (i) u in K, q in D3, r in K => q*u ± r == T (5 ops)
            //   (ii) u in D1, q in D2, r in K => q*u ± r == T (5 ops)
            if (n3 > 0U) {
                for (std::size_t ui = 0U; ui < nK; ++ui) {
                    const uint64_t u = tbl.K[ui];
                    if (u <= 1ULL) continue;
                    const uint64_t q0 = T / u;
                    for (uint64_t dq = 0ULL; dq <= 1ULL; ++dq) {
                        const uint64_t q = q0 + dq;
                        if (q <= 1ULL || q > L / u) continue;
                        const uint64_t prod = q * u;
                        if (prod == T) continue;
                        const uint64_t r = (prod < T) ? (T - prod) : (prod - T);
                        if (!tbl.has_k(r)) continue;
                        const int iq = tbl.find_d3(q);
                        if (iq >= 0) {
                            lbuf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(iq), lbuf);
                            lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                            lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                            lconsider(detail::finalize_candidate(tbl, T, 5, "c5_qr", lbuf, rem_targets, bucket_counts));
                        }
                    }
                }
            }
            if (n2 > 0U && n1 > 0U) {
                for (std::size_t ui = 0U; ui < n1; ++ui) {
                    const uint64_t u = tbl.d1_vals[ui];
                    if (u <= 1ULL) continue;
                    const uint64_t q0 = T / u;
                    for (uint64_t dq = 0ULL; dq <= 1ULL; ++dq) {
                        const uint64_t q = q0 + dq;
                        if (q <= 1ULL || q > L / u) continue;
                        const uint64_t prod = q * u;
                        if (prod == T) continue;
                        const uint64_t r = (prod < T) ? (T - prod) : (prod - T);
                        if (!tbl.has_k(r)) continue;
                        const int iq = tbl.find_d2(q);
                        if (iq >= 0) {
                            lbuf.clear();
                            tbl.emit_d1(ui, lbuf);
                            tbl.emit_d2(static_cast<std::size_t>(iq), lbuf);
                            lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                            lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                            lconsider(detail::finalize_candidate(tbl, T, 5, "c5_qr", lbuf, rem_targets, bucket_counts));
                        }
                    }
                }
            }

            per_t_best[ti] = std::move(local_best);
        }

        for (auto& h : per_t_best) consider(std::move(h));
    }
    const auto t2 = Clock::now();
    mt.c5_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    if (best.valid && best.marginal_ops <= 5) {
        if (timings_out) *timings_out = mt;
        return best;
    }

    // -------------------------------------------------------------------------
    // TIER 6: Cost 6
    //   6A. Two-Pointer D3 + D2, D3 - D2, D2 - D3
    //   6B. Exact D3 * D2, D3 / D2, D2 / D3
    //   6C. QR-MITM Cost 6:
    //       (u in K, q in D3, r in D1) | (u in D1, q in D3, r in K) | (u in D1, q in D2, r in D1)
    //       plus shifted (T ± r) / k in D3 for k in K, r in K U D1
    //   6D. T ± k in D2 ± D2 (only if 6A..6C found no <=6 hit)
    // -------------------------------------------------------------------------
    if (max_cost >= 6) {
        std::vector<CandidateHit> per_t_best(nR);

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_omp) schedule(dynamic, 1)
#endif
        for (std::size_t ti = 0U; ti < nR; ++ti) {
            const uint64_t T = rem_targets[ti];
            CandidateHit local_best{};
            std::vector<OpStep> lbuf;
            lbuf.reserve(16);

            auto lconsider = [&](CandidateHit&& cand) {
                if (detail::is_better_hit(cand, local_best)) {
                    local_best = std::move(cand);
                }
            };

            // 6A. Two-Pointer D3 ± D2
            if (n3 > 0U && n2 > 0U) {
                detail::twoptr_sum_small_large(tbl.d2_vals, tbl.d3_vals, T, 3, [&](std::size_t i2, std::size_t i3) {
                    lbuf.clear();
                    tbl.emit_d2(i2, lbuf);
                    tbl.emit_d3(i3, lbuf);
                    lbuf.push_back(OpStep{OP_ADD, tbl.d2_vals[i2], tbl.d3_vals[i3], T});
                    lconsider(detail::finalize_candidate(tbl, T, 6, "c6_d3d2", lbuf, rem_targets, bucket_counts));
                });
                detail::twoptr_diff_large_minus_small(tbl.d3_vals, tbl.d2_vals, T, L, 3, [&](std::size_t i3, std::size_t i2) {
                    lbuf.clear();
                    tbl.emit_d3(i3, lbuf);
                    tbl.emit_d2(i2, lbuf);
                    lbuf.push_back(OpStep{OP_SUB, tbl.d3_vals[i3], tbl.d2_vals[i2], T});
                    lconsider(detail::finalize_candidate(tbl, T, 6, "c6_d3d2", lbuf, rem_targets, bucket_counts));
                });
                detail::twoptr_diff_small_minus_large(tbl.d2_vals, tbl.d3_vals, T, 3, [&](std::size_t i2, std::size_t i3) {
                    lbuf.clear();
                    tbl.emit_d2(i2, lbuf);
                    tbl.emit_d3(i3, lbuf);
                    lbuf.push_back(OpStep{OP_SUB, tbl.d2_vals[i2], tbl.d3_vals[i3], T});
                    lconsider(detail::finalize_candidate(tbl, T, 6, "c6_d3d2", lbuf, rem_targets, bucket_counts));
                });

                // 6B. Exact D3 * D2 == T, D3 / D2 == T, D2 / D3 == T
                for (std::size_t i2 = 0U; i2 < n2; ++i2) {
                    const uint64_t a = tbl.d2_vals[i2];
                    if (a <= 1ULL) continue;
                    if (a > T) break;
                    if ((T % a) == 0ULL) {
                        const uint64_t q = T / a;
                        const int i3 = tbl.find_d3(q);
                        if (i3 >= 0) {
                            lbuf.clear();
                            tbl.emit_d2(i2, lbuf);
                            tbl.emit_d3(static_cast<std::size_t>(i3), lbuf);
                            lbuf.push_back(OpStep{OP_MUL, a, q, T});
                            lconsider(detail::finalize_candidate(tbl, T, 6, "c6_d3muld2", lbuf, rem_targets, bucket_counts));
                            break;
                        }
                    }
                }
                const uint64_t max_b = L / T;
                for (std::size_t i2 = 0U; i2 < n2; ++i2) {
                    const uint64_t b = tbl.d2_vals[i2];
                    if (b > max_b) break;
                    if (b <= 1ULL) continue;
                    const uint64_t p = b * T;
                    const int i3 = tbl.find_d3(p);
                    if (i3 >= 0) {
                        lbuf.clear();
                        tbl.emit_d3(static_cast<std::size_t>(i3), lbuf);
                        tbl.emit_d2(i2, lbuf);
                        lbuf.push_back(OpStep{OP_DIV, p, b, T});
                        lconsider(detail::finalize_candidate(tbl, T, 6, "c6_d3divd2", lbuf, rem_targets, bucket_counts));
                        break;
                    }
                }
                auto it2 = std::lower_bound(tbl.d2_vals.begin(), tbl.d2_vals.end(), T);
                for (; it2 != tbl.d2_vals.end(); ++it2) {
                    const uint64_t a = *it2;
                    if ((a % T) == 0ULL) {
                        const uint64_t q = a / T;
                        const int i3 = tbl.find_d3(q);
                        if (i3 >= 0) {
                            lbuf.clear();
                            tbl.emit_d2(static_cast<std::size_t>(it2 - tbl.d2_vals.begin()), lbuf);
                            tbl.emit_d3(static_cast<std::size_t>(i3), lbuf);
                            lbuf.push_back(OpStep{OP_DIV, a, q, T});
                            lconsider(detail::finalize_candidate(tbl, T, 6, "c6_d3divd2", lbuf, rem_targets, bucket_counts));
                            break;
                        }
                    }
                }
            }

            // 6C. QR-MITM Cost 6
            // (i) u in K, q in D3, r in D1 (check both direct q0/q0+1 and shifted r in D1 where (T ± r) % u == 0)
            if (n3 > 0U && n1 > 0U) {
                for (std::size_t ui = 0U; ui < nK; ++ui) {
                    const uint64_t u = tbl.K[ui];
                    if (u <= 1ULL) continue;
                    const uint64_t t_mod = T % u;
                    const uint64_t need_sub_mod = (t_mod == 0ULL) ? 0ULL : (u - t_mod);
                    for (std::size_t ri = 0U; ri < n1; ++ri) {
                        const uint64_t r = tbl.d1_vals[ri];
                        const uint64_t r_mod = r % u;
                        if (r < T && r_mod == t_mod) {
                            const uint64_t prod = T - r;
                            const uint64_t q = prod / u;
                            if (q > 1ULL) {
                                const int iq = tbl.find_d3(q);
                                if (iq >= 0) {
                                    lbuf.clear();
                                    tbl.emit_d3(static_cast<std::size_t>(iq), lbuf);
                                    tbl.emit_d1(ri, lbuf);
                                    lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                                    lbuf.push_back(OpStep{OP_ADD, prod, r, T});
                                    lconsider(detail::finalize_candidate(tbl, T, 6, "c6_qr", lbuf, rem_targets, bucket_counts));
                                }
                            }
                        }
                        if (T <= L - r && r_mod == need_sub_mod) {
                            const uint64_t prod = T + r;
                            const uint64_t q = prod / u;
                            if (q > 1ULL) {
                                const int iq = tbl.find_d3(q);
                                if (iq >= 0) {
                                    lbuf.clear();
                                    tbl.emit_d3(static_cast<std::size_t>(iq), lbuf);
                                    tbl.emit_d1(ri, lbuf);
                                    lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                                    lbuf.push_back(OpStep{OP_SUB, prod, r, T});
                                    lconsider(detail::finalize_candidate(tbl, T, 6, "c6_qr", lbuf, rem_targets, bucket_counts));
                                }
                            }
                        }
                    }
                }
            }
            // (ii) u in D1, q in D2/D3, r in K U D1 (using q = T/u, T/u + 1)
            if (n1 > 0U) {
                for (std::size_t ui = 0U; ui < n1; ++ui) {
                    const uint64_t u = tbl.d1_vals[ui];
                    if (u <= 1ULL) continue;
                    const uint64_t q0 = T / u;
                    for (uint64_t dq = 0ULL; dq <= 1ULL; ++dq) {
                        const uint64_t q = q0 + dq;
                        if (q <= 1ULL || q > L / u) continue;
                        const uint64_t prod = q * u;
                        if (prod == T) continue;
                        const uint64_t r = (prod < T) ? (T - prod) : (prod - T);
                        const bool r_in_k = tbl.has_k(r);
                        const int r_i1 = r_in_k ? -1 : tbl.find_d1(r);
                        if (!r_in_k && r_i1 < 0) continue;

                        if (r_in_k && n3 > 0U) {
                            const int iq3 = tbl.find_d3(q);
                            if (iq3 >= 0) {
                                lbuf.clear();
                                tbl.emit_d1(ui, lbuf);
                                tbl.emit_d3(static_cast<std::size_t>(iq3), lbuf);
                                lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                                lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                                lconsider(detail::finalize_candidate(tbl, T, 6, "c6_qr", lbuf, rem_targets, bucket_counts));
                            }
                        } else if (r_i1 >= 0 && n2 > 0U) {
                            const int iq2 = tbl.find_d2(q);
                            if (iq2 >= 0) {
                                lbuf.clear();
                                tbl.emit_d1(ui, lbuf);
                                tbl.emit_d2(static_cast<std::size_t>(iq2), lbuf);
                                tbl.emit_d1(static_cast<std::size_t>(r_i1), lbuf);
                                lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                                lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                                lconsider(detail::finalize_candidate(tbl, T, 6, "c6_qr", lbuf, rem_targets, bucket_counts));
                            }
                        }
                    }
                }
            }

            per_t_best[ti] = std::move(local_best);
        }

        for (auto& h : per_t_best) consider(std::move(h));

        // 6D. If 6A..6C found NO <=6 hit, try T ± k in D2 ± D2 (Cost 6!) for up to 24 high-bit K values
        if ((!best.valid || best.marginal_ops > 6) && n2 > 0U && nK > 0U) {
            const std::size_t k_start = (nK > 24U) ? (nK - 24U) : 0U;
            std::vector<CandidateHit> per_t_best2(nR);

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_omp) schedule(dynamic, 1)
#endif
            for (std::size_t ti = 0U; ti < nR; ++ti) {
                const uint64_t T = rem_targets[ti];
                CandidateHit local_best{};
                std::vector<OpStep> lbuf;
                lbuf.reserve(16);

                auto lconsider = [&](CandidateHit&& cand) {
                    if (detail::is_better_hit(cand, local_best)) {
                        local_best = std::move(cand);
                    }
                };

                for (std::size_t ki = nK; ki-- > k_start && (!local_best.valid || local_best.marginal_ops > 6);) {
                    const uint64_t k = tbl.K[ki];
                    // Shift 1: S = T - k => T = S + k
                    if (T > k) {
                        const uint64_t S = T - k;
                        detail::twoptr_same_sum(tbl.d2_vals, S, 1, [&](std::size_t ia, std::size_t ib) {
                            lbuf.clear();
                            tbl.emit_d2(ia, lbuf);
                            if (ib != ia) tbl.emit_d2(ib, lbuf);
                            lbuf.push_back(OpStep{OP_ADD, tbl.d2_vals[ia], tbl.d2_vals[ib], S});
                            lbuf.push_back(OpStep{OP_ADD, S, k, T});
                            lconsider(detail::finalize_candidate(tbl, T, 6, "c6_tk_d2d2", lbuf, rem_targets, bucket_counts));
                        });
                        if (!local_best.valid) {
                            detail::twoptr_same_diff(tbl.d2_vals, S, L, 1, [&](std::size_t ij, std::size_t ii) {
                                lbuf.clear();
                                tbl.emit_d2(ij, lbuf);
                                tbl.emit_d2(ii, lbuf);
                                lbuf.push_back(OpStep{OP_SUB, tbl.d2_vals[ij], tbl.d2_vals[ii], S});
                                lbuf.push_back(OpStep{OP_ADD, S, k, T});
                                lconsider(detail::finalize_candidate(tbl, T, 6, "c6_tk_d2d2", lbuf, rem_targets, bucket_counts));
                            });
                        }
                    }
                    // Shift 2: S = T + k => T = S - k
                    if (!local_best.valid && T <= L - k) {
                        const uint64_t S = T + k;
                        detail::twoptr_same_sum(tbl.d2_vals, S, 1, [&](std::size_t ia, std::size_t ib) {
                            lbuf.clear();
                            tbl.emit_d2(ia, lbuf);
                            if (ib != ia) tbl.emit_d2(ib, lbuf);
                            lbuf.push_back(OpStep{OP_ADD, tbl.d2_vals[ia], tbl.d2_vals[ib], S});
                            lbuf.push_back(OpStep{OP_SUB, S, k, T});
                            lconsider(detail::finalize_candidate(tbl, T, 6, "c6_tk_d2d2", lbuf, rem_targets, bucket_counts));
                        });
                        if (!local_best.valid) {
                            detail::twoptr_same_diff(tbl.d2_vals, S, L, 1, [&](std::size_t ij, std::size_t ii) {
                                lbuf.clear();
                                tbl.emit_d2(ij, lbuf);
                                tbl.emit_d2(ii, lbuf);
                                lbuf.push_back(OpStep{OP_SUB, tbl.d2_vals[ij], tbl.d2_vals[ii], S});
                                lbuf.push_back(OpStep{OP_SUB, S, k, T});
                                lconsider(detail::finalize_candidate(tbl, T, 6, "c6_tk_d2d2", lbuf, rem_targets, bucket_counts));
                            });
                        }
                    }
                }
                per_t_best2[ti] = std::move(local_best);
            }
            for (auto& h : per_t_best2) consider(std::move(h));
        }
    }
    const auto t3 = Clock::now();
    mt.c6_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    if (best.valid && best.marginal_ops <= 6) {
        if (timings_out) *timings_out = mt;
        return best;
    }

    // -------------------------------------------------------------------------
    // TIER 7: Cost 7
    //   7A. Two-Pointer D3 + D3 and D3 - D3 (parallelized across all Rem targets!)
    //   7B. QR-MITM Cost 7: (u in K, q in D3, r in D2) | (u in D1, q in D3, r in D1) | (u in D1, q in D2, r in D2)
    //   7C. T ± k in D3 ± D2 for top-12 high-bit K values (only if 7A..7B missed!)
    // -------------------------------------------------------------------------
    if (max_cost >= 7 && n3 > 0U) {
        std::vector<CandidateHit> per_t_best(nR);

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_omp) schedule(dynamic, 1)
#endif
        for (std::size_t ti = 0U; ti < nR; ++ti) {
            const uint64_t T = rem_targets[ti];
            CandidateHit local_best{};
            std::vector<OpStep> lbuf;
            lbuf.reserve(20);

            auto lconsider = [&](CandidateHit&& cand) {
                if (detail::is_better_hit(cand, local_best)) {
                    local_best = std::move(cand);
                }
            };

            // 7A. Two-Pointer D3 + D3 == T and D3 - D3 == T
            detail::twoptr_same_sum(tbl.d3_vals, T, 2, [&](std::size_t ia, std::size_t ib) {
                lbuf.clear();
                tbl.emit_d3(ia, lbuf);
                if (ib != ia) tbl.emit_d3(ib, lbuf);
                lbuf.push_back(OpStep{OP_ADD, tbl.d3_vals[ia], tbl.d3_vals[ib], T});
                lconsider(detail::finalize_candidate(tbl, T, 7, "c7_d3d3", lbuf, rem_targets, bucket_counts));
            });
            detail::twoptr_same_diff(tbl.d3_vals, T, L, 2, [&](std::size_t ij, std::size_t ii) {
                lbuf.clear();
                tbl.emit_d3(ij, lbuf);
                tbl.emit_d3(ii, lbuf);
                lbuf.push_back(OpStep{OP_SUB, tbl.d3_vals[ij], tbl.d3_vals[ii], T});
                lconsider(detail::finalize_candidate(tbl, T, 7, "c7_d3d3", lbuf, rem_targets, bucket_counts));
            });

            // 7B. QR-MITM Cost 7 (only check cheap L3-resident D2 remainder test first!)
            if (n2 > 0U) {
                // u in K, q in D3, r in D2
                for (std::size_t ui = 0U; ui < nK; ++ui) {
                    const uint64_t u = tbl.K[ui];
                    if (u <= 1ULL) continue;
                    const uint64_t q0 = T / u;
                    for (uint64_t dq = 0ULL; dq <= 1ULL; ++dq) {
                        const uint64_t q = q0 + dq;
                        if (q <= 1ULL || q > L / u) continue;
                        const uint64_t prod = q * u;
                        if (prod == T) continue;
                        const uint64_t r = (prod < T) ? (T - prod) : (prod - T);
                        const int ir2 = tbl.find_d2(r);
                        if (ir2 < 0) continue;
                        const int iq3 = tbl.find_d3(q);
                        if (iq3 >= 0) {
                            lbuf.clear();
                            tbl.emit_d3(static_cast<std::size_t>(iq3), lbuf);
                            tbl.emit_d2(static_cast<std::size_t>(ir2), lbuf);
                            lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                            lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                            lconsider(detail::finalize_candidate(tbl, T, 7, "c7_qr", lbuf, rem_targets, bucket_counts));
                        }
                    }
                }
                // u in D1, q in D3/D2, r in D1/D2
                for (std::size_t ui = 0U; ui < n1; ++ui) {
                    const uint64_t u = tbl.d1_vals[ui];
                    if (u <= 1ULL) continue;
                    const uint64_t q0 = T / u;
                    for (uint64_t dq = 0ULL; dq <= 1ULL; ++dq) {
                        const uint64_t q = q0 + dq;
                        if (q <= 1ULL || q > L / u) continue;
                        const uint64_t prod = q * u;
                        if (prod == T) continue;
                        const uint64_t r = (prod < T) ? (T - prod) : (prod - T);
                        const int ir1 = tbl.find_d1(r);
                        if (ir1 >= 0) {
                            const int iq3 = tbl.find_d3(q);
                            if (iq3 >= 0) {
                                lbuf.clear();
                                tbl.emit_d1(ui, lbuf);
                                tbl.emit_d3(static_cast<std::size_t>(iq3), lbuf);
                                tbl.emit_d1(static_cast<std::size_t>(ir1), lbuf);
                                lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                                lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                                lconsider(detail::finalize_candidate(tbl, T, 7, "c7_qr", lbuf, rem_targets, bucket_counts));
                            }
                            continue;
                        }
                        const int ir2 = tbl.find_d2(r);
                        if (ir2 >= 0) {
                            const int iq2 = tbl.find_d2(q);
                            if (iq2 >= 0) {
                                lbuf.clear();
                                tbl.emit_d1(ui, lbuf);
                                tbl.emit_d2(static_cast<std::size_t>(iq2), lbuf);
                                tbl.emit_d2(static_cast<std::size_t>(ir2), lbuf);
                                lbuf.push_back(OpStep{OP_MUL, q, u, prod});
                                lbuf.push_back(OpStep{prod < T ? OP_ADD : OP_SUB, prod, r, T});
                                lconsider(detail::finalize_candidate(tbl, T, 7, "c7_qr", lbuf, rem_targets, bucket_counts));
                            }
                        }
                    }
                }
            }

            per_t_best[ti] = std::move(local_best);
        }

        for (auto& h : per_t_best) consider(std::move(h));

        // 7C. If still no <=7 hit, try T ± k in D3 ± D2 for top-12 high-bit K values
        if (!best.valid && n2 > 0U && nK > 0U) {
            const std::size_t k_start = (nK > 12U) ? (nK - 12U) : 0U;
            std::vector<CandidateHit> per_t_best2(nR);

#ifdef _OPENMP
#pragma omp parallel for num_threads(T_omp) schedule(dynamic, 1)
#endif
            for (std::size_t ti = 0U; ti < nR; ++ti) {
                const uint64_t T = rem_targets[ti];
                CandidateHit local_best{};
                std::vector<OpStep> lbuf;
                lbuf.reserve(20);

                auto lconsider = [&](CandidateHit&& cand) {
                    if (detail::is_better_hit(cand, local_best)) {
                        local_best = std::move(cand);
                    }
                };

                for (std::size_t ki = nK; ki-- > k_start && !local_best.valid;) {
                    const uint64_t k = tbl.K[ki];
                    if (T > k) {
                        const uint64_t S = T - k;
                        detail::twoptr_sum_small_large(tbl.d2_vals, tbl.d3_vals, S, 1, [&](std::size_t i2, std::size_t i3) {
                            lbuf.clear();
                            tbl.emit_d2(i2, lbuf);
                            tbl.emit_d3(i3, lbuf);
                            lbuf.push_back(OpStep{OP_ADD, tbl.d2_vals[i2], tbl.d3_vals[i3], S});
                            lbuf.push_back(OpStep{OP_ADD, S, k, T});
                            lconsider(detail::finalize_candidate(tbl, T, 7, "c7_tk_d3d2", lbuf, rem_targets, bucket_counts));
                        });
                        if (!local_best.valid) {
                            detail::twoptr_diff_large_minus_small(tbl.d3_vals, tbl.d2_vals, S, L, 1, [&](std::size_t i3, std::size_t i2) {
                                lbuf.clear();
                                tbl.emit_d3(i3, lbuf);
                                tbl.emit_d2(i2, lbuf);
                                lbuf.push_back(OpStep{OP_SUB, tbl.d3_vals[i3], tbl.d2_vals[i2], S});
                                lbuf.push_back(OpStep{OP_ADD, S, k, T});
                                lconsider(detail::finalize_candidate(tbl, T, 7, "c7_tk_d3d2", lbuf, rem_targets, bucket_counts));
                            });
                        }
                    }
                    if (!local_best.valid && T <= L - k) {
                        const uint64_t S = T + k;
                        detail::twoptr_sum_small_large(tbl.d2_vals, tbl.d3_vals, S, 1, [&](std::size_t i2, std::size_t i3) {
                            lbuf.clear();
                            tbl.emit_d2(i2, lbuf);
                            tbl.emit_d3(i3, lbuf);
                            lbuf.push_back(OpStep{OP_ADD, tbl.d2_vals[i2], tbl.d3_vals[i3], S});
                            lbuf.push_back(OpStep{OP_SUB, S, k, T});
                            lconsider(detail::finalize_candidate(tbl, T, 7, "c7_tk_d3d2", lbuf, rem_targets, bucket_counts));
                        });
                        if (!local_best.valid) {
                            detail::twoptr_diff_large_minus_small(tbl.d3_vals, tbl.d2_vals, S, L, 1, [&](std::size_t i3, std::size_t i2) {
                                lbuf.clear();
                                tbl.emit_d3(i3, lbuf);
                                tbl.emit_d2(i2, lbuf);
                                lbuf.push_back(OpStep{OP_SUB, tbl.d3_vals[i3], tbl.d2_vals[i2], S});
                                lbuf.push_back(OpStep{OP_SUB, S, k, T});
                                lconsider(detail::finalize_candidate(tbl, T, 7, "c7_tk_d3d2", lbuf, rem_targets, bucket_counts));
                            });
                        }
                    }
                }
                per_t_best2[ti] = std::move(local_best);
            }
            for (auto& h : per_t_best2) consider(std::move(h));
        }
    }
    const auto t4 = Clock::now();
    mt.c7_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

    if (timings_out) *timings_out = mt;
    return best;
}

}  // namespace d3_twoptr
