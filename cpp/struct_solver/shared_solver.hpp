#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"

namespace struct_solver {

// ============================================================================
// Exact MDL-Scored Multi-Scale ACD Hub Harvester (C++20 Port of TASK-5)
// ============================================================================
struct MdlHit {
    int target_idx = -1;
    u64 q = 0;
    i64 r = 0;
    double saving = 0.0;
};

struct MdlHub {
    double mdl = 0.0;
    u64 d = 0;
    std::vector<MdlHit> hits;
};

inline MdlHub mdl_score_divisor(const std::vector<u64>& T, u64 d, u64 limit) {
    MdlHub res;
    res.d = d;
    res.mdl = -1e18;
    if (d < 16) return res;
    const int n = static_cast<int>(T.size());
    double log2_d = std::log2(static_cast<double>(d));

    std::vector<MdlHit> cands;
    cands.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        u64 t = T[i];
        if (t * 2 < d) continue;
        u64 q = 0;
        i64 r = 0;
        signed_divmod_safe(t, d, limit, q, r);
        if (q == 0) continue;
        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
        if (ar * 4 >= d) continue;
        double raw = std::log2(static_cast<double>(t) + 1.0);
        double q_bits = std::log2(static_cast<double>(q) + 1.0);
        double r_bits = (ar == 0) ? 0.0 : (std::log2(static_cast<double>(ar) + 1.0) + 1.5);
        double sav = raw - (q_bits + r_bits + 2.0);
        if (sav > 1.5) {
            cands.push_back({i, q, r, sav});
        }
    }
    if (cands.size() < 2) return res;

    // Prefix-optimal MDL subset selection (matches exact information-theoretic MDL!)
    std::sort(cands.begin(), cands.end(), [](const MdlHit& a, const MdlHit& b) {
        return a.saving > b.saving;
    });
    double best_mdl = -1e18;
    int best_k = 0;
    double cum = 0.0;
    for (int k = 1; k <= static_cast<int>(cands.size()); ++k) {
        cum += cands[static_cast<size_t>(k - 1)].saving;
        if (k >= 2) {
            double mdl = cum - log2_d - log2_choose(n, k);
            if (mdl > best_mdl) {
                best_mdl = mdl;
                best_k = k;
            }
        }
    }
    if (best_k < 2) return res;
    res.mdl = best_mdl;
    res.hits.assign(cands.begin(), cands.begin() + best_k);
    std::sort(res.hits.begin(), res.hits.end(), [](const MdlHit& a, const MdlHit& b) {
        return a.target_idx < b.target_idx;
    });
    return res;
}

// Fast small-dimension LLL (dim <= 6) on exact i128 rows using long double Gram-Schmidt.
inline void lll_reduce_small(std::vector<std::vector<i128>>& B, double delta = 0.75) {
    const int m = static_cast<int>(B.size());
    if (m <= 1) return;
    const int d = static_cast<int>(B[0].size());

    std::vector<std::vector<long double>> bs(m, std::vector<long double>(d, 0.0L));
    std::vector<std::vector<long double>> mu(m, std::vector<long double>(m, 0.0L));
    std::vector<long double> Bnorm(m, 0.0L);

    auto recompute_gs = [&]() {
        for (int i = 0; i < m; ++i) {
            for (int c = 0; c < d; ++c) bs[i][c] = static_cast<long double>(B[i][c]);
            for (int j = 0; j < i; ++j) {
                if (Bnorm[j] <= 1e-30L) {
                    mu[i][j] = 0.0L;
                    continue;
                }
                long double dot = 0.0L;
                for (int c = 0; c < d; ++c) dot += static_cast<long double>(B[i][c]) * bs[j][c];
                mu[i][j] = dot / Bnorm[j];
                for (int c = 0; c < d; ++c) bs[i][c] -= mu[i][j] * bs[j][c];
            }
            long double nrm = 0.0L;
            for (int c = 0; c < d; ++c) nrm += bs[i][c] * bs[i][c];
            Bnorm[i] = nrm;
        }
    };

    recompute_gs();
    int k = 1;
    int guard = 0;
    while (k < m && guard < 400) {
        ++guard;
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabsl(mu[k][j]) > 0.5L) {
                i128 q = static_cast<i128>(std::llround(mu[k][j]));
                if (q != 0) {
                    for (int c = 0; c < d; ++c) B[k][c] -= q * B[j][c];
                    recompute_gs();
                }
            }
        }
        if (Bnorm[k] >= (static_cast<long double>(delta) - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]) {
            ++k;
        } else {
            std::swap(B[k], B[k - 1]);
            recompute_gs();
            k = std::max(1, k - 1);
        }
    }
}

inline std::vector<MdlHub> discover_mdl_hubs(const std::vector<u64>& T,
                                             u64 limit,
                                             double min_mdl = 10.0,
                                             int max_lll_windows = 36) {
    const int n = static_cast<int>(T.size());
    if (n < 2) return {};

    std::unordered_set<u64> cands;
    cands.reserve(2048);

    auto add_cand = [&](u64 d) {
        if (d >= 32 && d <= limit) cands.insert(d);
    };

    // 1. Direct targets & pairwise GCDs
    for (int i = 0; i < n; ++i) {
        add_cand(T[i]);
        for (int j = i + 1; j < n; ++j) {
            u64 g = std::gcd(T[i], T[j]);
            if (g >= 32) add_cand(g);
        }
    }

    // 2. Integer square roots and cube roots of T_i / k
    static constexpr u64 kSqrtK[] = {1, 2, 3, 4, 5, 6, 8, 9, 12};
    for (u64 t : T) {
        for (u64 k : kSqrtK) {
            u64 s = isqrt_u64(t / k);
            if (s >= 32) {
                add_cand(s);
                if (s > 32) add_cand(s - 1);
                add_cand(s + 1);
            }
        }
        for (u64 k : {1ULL, 2ULL, 3ULL, 4ULL}) {
            u64 c = icbrt_u64(t / k);
            if (c >= 32) add_cand(c);
        }
    }

    // 3. All-pairs continued-fraction convergents of T_j / T_i (no stride skip for n <= 48!)
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return T[a] < T[b]; });

    const int cf_stride_cap = (n <= 48) ? 1 : std::max(1, n / 24);
    for (int ii = 0; ii < n; ++ii) {
        u64 ti = T[ord[ii]];
        if (ti < 64) continue;
        for (int jj = ii + 1; jj < n; jj += cf_stride_cap) {
            u64 tj = T[ord[jj]];
            if (tj == ti) continue;
            // Exact difference as candidate if close
            if (tj - ti >= 32 && (tj - ti) * 8 < tj) add_cand(tj - ti);
            // Continued fraction of tj / ti up to q <= 512, p <= 16384
            u64 a = tj, b = ti;
            u64 p0 = 0, p1 = 1, q0 = 1, q1 = 0;
            auto try_cf_pq = [&](u64 pc, u64 qc) {
                if (qc < 1 || pc < 1 || qc > 512 || pc > 65536ULL) return;
                u128 num = static_cast<u128>(ti) * qc + static_cast<u128>(tj) * pc;
                u128 den = static_cast<u128>(qc) * qc + static_cast<u128>(pc) * pc;
                u64 m_ls = static_cast<u64>((num + den / 2) / den);
                if (m_ls >= 32) {
                    i128 ri = static_cast<i128>(ti) - static_cast<i128>(qc) * m_ls;
                    i128 rj = static_cast<i128>(tj) - static_cast<i128>(pc) * m_ls;
                    u128 ari = static_cast<u128>(ri >= 0 ? ri : -ri);
                    u128 arj = static_cast<u128>(rj >= 0 ? rj : -rj);
                    if ((ari + 1) * (arj + 1) * 16 < static_cast<u128>(m_ls)) {
                        add_cand(m_ls);
                        u64 d1 = (ti + qc / 2) / qc;
                        if (d1 != m_ls) add_cand(d1);
                    }
                }
            };
            for (int step = 0; step < 18 && b > 0; ++step) {
                u64 cf = a / b;
                u64 rem = a % b;
                u128 np = static_cast<u128>(cf) * p1 + p0;
                u128 nq = static_cast<u128>(cf) * q1 + q0;
                if (nq > 512 || np > 65536ULL) {
                    // Also check best semiconvergent within q <= 128, p <= 4096!
                    if (q1 > 0 && p1 > 0 && q0 <= 128 && p0 <= 4096) {
                        u64 k = std::min((128ULL - q0) / q1, (4096ULL - p0) / p1);
                        if (k >= 1) try_cf_pq(p0 + k * p1, q0 + k * q1);
                    }
                    break;
                }
                p0 = p1; p1 = static_cast<u64>(np);
                q0 = q1; q1 = static_cast<u64>(nq);
                try_cf_pq(p1, q1);
                a = b;
                b = rem;
            }
        }
    }

    // 4. Multi-scale 4D LLL SDA-ACD across sorted sliding windows
    if (n >= 4) {
        int win_tested = 0;
        for (int start = 0; start + 4 <= n && win_tested < max_lll_windows; ++start) {
            u64 t0 = T[ord[start]];
            u64 t1 = T[ord[start + 1]];
            u64 t2 = T[ord[start + 2]];
            u64 t3 = T[ord[start + 3]];
            if (t0 < 64) continue;
            int bl0 = bit_len(t0);
            // Scale R ~ 2^(bl0/3) and 2^(bl0/2)
            for (int s_div : {3, 2}) {
                int r_bits = std::max(4, bl0 / s_div);
                i128 R = static_cast<i128>(1) << std::min(r_bits, 40);
                // SDA lattice:
                // [ R,  t1,  t2,  t3 ]
                // [ 0, -t0,   0,   0 ]
                // [ 0,   0, -t0,   0 ]
                // [ 0,   0,   0, -t0 ]
                std::vector<std::vector<i128>> B = {
                    {R, static_cast<i128>(t1), static_cast<i128>(t2), static_cast<i128>(t3)},
                    {0, -static_cast<i128>(t0), 0, 0},
                    {0, 0, -static_cast<i128>(t0), 0},
                    {0, 0, 0, -static_cast<i128>(t0)}
                };
                lll_reduce_small(B);
                for (int r = 0; r < 4; ++r) {
                    i128 q0_raw = B[r][0] / R;
                    if (q0_raw < 0) q0_raw = -q0_raw;
                    if (q0_raw >= 1 && q0_raw <= 1000000000LL) {
                        u64 q0_u = static_cast<u64>(q0_raw);
                        u64 d_est = (t0 + q0_u / 2) / q0_u;
                        add_cand(d_est);
                    }
                }
            }
            ++win_tested;
        }
    }

    // Score preliminary candidates
    std::vector<MdlHub> prelim;
    prelim.reserve(64);
    for (u64 d : cands) {
        auto h = mdl_score_divisor(T, d, limit);
        if (h.mdl >= min_mdl) prelim.push_back(std::move(h));
    }
    std::sort(prelim.begin(), prelim.end(), [](const MdlHub& a, const MdlHub& b) {
        return a.mdl > b.mdl;
    });

    // 5. Refine & split top 48 hubs: least-squares centering, exact-hit alignment,
    //    common-quotient scaling, pairwise GCD, small divisors, isqrt, and factor splits!
    std::unordered_set<u64> extra;
    auto add_extra = [&](u64 d) {
        if (d >= 32 && d <= limit && !cands.count(d)) extra.insert(d);
    };
    size_t top_n = std::min<size_t>(prelim.size(), 48);
    for (size_t i = 0; i < top_n; ++i) {
        const auto& hi_hub = prelim[i];
        u64 di = hi_hub.d;

        // 5a. Least-squares centering & exact-hit alignment + common quotient GCD scaling
        if (!hi_hub.hits.empty()) {
            u64 gq = 0;
            long double num_ls = 0.0L, den_ls = 0.0L;
            int exact_tried = 0;
            for (const auto& hit : hi_hub.hits) {
                gq = (gq == 0) ? hit.q : std::gcd(gq, hit.q);
                u64 t = T[static_cast<size_t>(hit.target_idx)];
                if (hit.q <= 1000000ULL) {
                    long double qd = static_cast<long double>(hit.q);
                    num_ls += qd * static_cast<long double>(t);
                    den_ls += qd * qd;
                }
                if (exact_tried < 3 && hit.q >= 1) {
                    u64 d_ex = (t + hit.q / 2) / hit.q;
                    add_extra(d_ex);
                    if (hit.q > 1 && t % hit.q == 0) add_extra(t / hit.q);
                    ++exact_tried;
                }
            }
            if (den_ls > 0.5L) {
                long double d_ls_f = num_ls / den_ls;
                if (d_ls_f >= 32.0L && d_ls_f <= static_cast<long double>(limit)) {
                    u64 d_ls = static_cast<u64>(std::llround(d_ls_f));
                    add_extra(d_ls);
                    if (d_ls > 32) add_extra(d_ls - 1);
                    add_extra(d_ls + 1);
                }
            }
            if (gq > 1) {
                u128 scaled = static_cast<u128>(di) * gq;
                if (scaled <= limit) add_extra(static_cast<u64>(scaled));
            }
        }

        // 5b. Pairwise GCDs and approximate quotients across hubs
        for (size_t j = i + 1; j < top_n; ++j) {
            u64 dj = prelim[j].d;
            u64 g = std::gcd(di, dj);
            if (g >= 32) add_extra(g);
            u64 hi = std::max(di, dj), lo = std::min(di, dj);
            if (lo >= 32 && hi / lo >= 32) {
                u64 q = (hi + lo / 2) / lo;
                add_extra(q);
            }
        }
        for (u64 k = 2; k <= 32; ++k) {
            if (di % k == 0 && di / k >= 32) add_extra(di / k);
            // Also rounded division di / k (catches H1 = 28*H0 + 9!)
            u64 dk = (di + k / 2) / k;
            if (dk >= 32 && (di >= dk * k ? di - dk * k : dk * k - di) <= 64) add_extra(dk);
        }
        u64 s = isqrt_u64(di);
        if (s >= 32 && (di >= s * s ? di - s * s : s * s - di) <= 4 * s) {
            add_extra(s);
        }
        if (di <= (1ULL << 42)) {
            auto pf = factorize(di);
            for (auto& [p, e] : pf) {
                (void)e;
                if (p >= 32) add_extra(p);
                if (di / p >= 32) add_extra(di / p);
            }
        }
    }

    for (u64 d : extra) {
        auto h = mdl_score_divisor(T, d, limit);
        if (h.mdl >= min_mdl) prelim.push_back(std::move(h));
    }

    std::sort(prelim.begin(), prelim.end(), [](const MdlHub& a, const MdlHub& b) {
        return a.mdl > b.mdl;
    });
    std::vector<MdlHub> out;
    std::unordered_set<u64> seen;
    for (auto& h : prelim) {
        if (seen.insert(h.d).second) out.push_back(std::move(h));
    }
    return out;
}

// ============================================================================
// Degree-2 Shared Atom Recovery + Prefix-Stepping Chain Synthesis
// ============================================================================
struct SharedAtomPlan {
    std::vector<u64> atoms;      // 1..3 recovered base atoms {a, b, (c)}
    std::vector<u64> monomials;  // {a, b, c, a^2, ab, ac, b^2, bc, c^2} <= limit
    int deg2_covered = 0;
};

inline SharedAtomPlan recover_shared_atoms(const std::vector<u64>& T,
                                           const std::vector<MdlHub>& hubs,
                                           u64 limit) {
    SharedAtomPlan plan;
    std::unordered_set<u64> atom_cands;

    // 1) isqrt(T_i) where |T_i - s^2| is small
    for (u64 t : T) {
        u64 s = isqrt_u64(t);
        if (s >= 64 && s <= (1ULL << 26)) {
            u64 err = (t >= s * s) ? (t - s * s) : (s * s - t);
            if (err <= std::max<u64>(10000ULL, 8 * s)) atom_cands.insert(s);
            if ((s + 1) <= (1ULL << 26)) {
                u64 e2 = (s + 1) * (s + 1) >= t ? (s + 1) * (s + 1) - t : t - (s + 1) * (s + 1);
                if (e2 <= std::max<u64>(10000ULL, 8 * s)) atom_cands.insert(s + 1);
            }
        }
    }
    // 2) Medium-sized hubs directly (bit_len <= 26)
    for (size_t i = 0; i < std::min<size_t>(hubs.size(), 50); ++i) {
        u64 d = hubs[i].d;
        if (d >= 64 && d <= (1ULL << 26)) atom_cands.insert(d);
        u64 s = isqrt_u64(d);
        if (s >= 64 && s <= (1ULL << 26)) {
            u64 err = (d >= s * s) ? (d - s * s) : (s * s - d);
            if (err <= std::max<u64>(10000ULL, 6 * s)) atom_cands.insert(s);
        }
    }
    // 3) Quotients M / a for top hubs M and candidate atoms a (discovers partner atoms b, c!)
    std::vector<u64> initial_atoms(atom_cands.begin(), atom_cands.end());
    for (size_t i = 0; i < std::min<size_t>(hubs.size(), 30); ++i) {
        u64 M = hubs[i].d;
        for (u64 a : initial_atoms) {
            if (a < 64 || M < a * 32) continue;
            u64 q = (M + a / 2) / a;
            if (q >= 64 && q <= (1ULL << 26)) {
                u64 err = (M >= q * a) ? (M - q * a) : (q * a - M);
                if (err <= std::max<u64>(2000ULL, 2 * a)) atom_cands.insert(q);
            }
        }
    }
    // Also check T_i / a for direct cross-monomial targets T_i = a * b +- r
    for (u64 t : T) {
        for (u64 a : initial_atoms) {
            if (a < 64 || t < a * 32) continue;
            u64 q = (t + a / 2) / a;
            if (q >= 64 && q <= (1ULL << 26)) {
                u64 err = (t >= q * a) ? (t - q * a) : (q * a - t);
                if (err <= 4096) atom_cands.insert(q);
            }
        }
    }

    if (atom_cands.empty()) return plan;

    // Score each candidate atom by how many targets it explains directly or via a^2 / a*b
    std::vector<u64> alist(atom_cands.begin(), atom_cands.end());
    // Cap candidate list to top 60 by quick direct/square score
    auto single_atom_hits = [&](u64 a) -> std::vector<int> {
        std::vector<int> hits;
        u128 a2 = static_cast<u128>(a) * a;
        for (int i = 0; i < static_cast<int>(T.size()); ++i) {
            u64 t = T[i];
            if (t >= a / 2) {
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, a, limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && ar <= std::max<u64>(4096ULL, t / 10000ULL) && bit_len(q) + bit_len(ar) + 6 < bit_len(t)) {
                    hits.push_back(i);
                    continue;
                }
            }
            if (a2 <= limit && t >= static_cast<u64>(a2) / 2) {
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, static_cast<u64>(a2), limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && ar <= std::max<u64>(4096ULL, t / 10000ULL) && bit_len(q) + bit_len(ar) + 6 < bit_len(t)) {
                    hits.push_back(i);
                }
            }
        }
        return hits;
    };

    std::vector<std::pair<int, u64>> scored_a;
    scored_a.reserve(alist.size());
    for (u64 a : alist) {
        auto h = single_atom_hits(a);
        if (!h.empty()) scored_a.emplace_back(static_cast<int>(h.size()), a);
    }
    std::sort(scored_a.rbegin(), scored_a.rend());
    if (scored_a.size() > 36) scored_a.resize(36);

    // Greedy pick up to 3 atoms maximizing total degree-2 monomial target coverage!
    auto eval_atom_set = [&](const std::vector<u64>& cur_atoms) -> int {
        std::vector<u64> monos;
        for (size_t i = 0; i < cur_atoms.size(); ++i) {
            monos.push_back(cur_atoms[i]);
            for (size_t j = i; j < cur_atoms.size(); ++j) {
                u128 m = static_cast<u128>(cur_atoms[i]) * cur_atoms[j];
                if (m <= limit) monos.push_back(static_cast<u64>(m));
            }
        }
        int cov = 0;
        for (u64 t : T) {
            bool ok = false;
            for (u64 m : monos) {
                if (t * 2 < m) continue;
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, m, limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && q <= (1ULL << 22) && ar <= std::max<u64>(65536ULL, t / 100000ULL)) {
                    if (bit_len(q) + bit_len(ar) + 6 < bit_len(t)) {
                        ok = true;
                        break;
                    }
                }
            }
            if (ok) ++cov;
        }
        return cov;
    };

    std::vector<u64> chosen;
    int cur_cov = 0;
    for (int step = 0; step < 3; ++step) {
        u64 best_a = 0;
        int best_cov = cur_cov;
        for (const auto& [sc, a] : scored_a) {
            (void)sc;
            bool dup = false;
            for (u64 c : chosen) if (c == a || (c > a ? c - a : a - c) <= 2) { dup = true; break; }
            if (dup) continue;
            auto trial = chosen;
            trial.push_back(a);
            int c2 = eval_atom_set(trial);
            if (c2 > best_cov) {
                best_cov = c2;
                best_a = a;
            }
        }
        if (best_a == 0 || best_cov < cur_cov + 2) break;
        chosen.push_back(best_a);
        cur_cov = best_cov;
    }

    plan.atoms = chosen;
    plan.deg2_covered = cur_cov;
    for (size_t i = 0; i < chosen.size(); ++i) {
        plan.monomials.push_back(chosen[i]);
        for (size_t j = i; j < chosen.size(); ++j) {
            u128 m = static_cast<u128>(chosen[i]) * chosen[j];
            if (m <= limit) plan.monomials.push_back(static_cast<u64>(m));
        }
    }
    std::sort(plan.monomials.begin(), plan.monomials.end());
    plan.monomials.erase(std::unique(plan.monomials.begin(), plan.monomials.end()), plan.monomials.end());
    return plan;
}

// ============================================================================
// Prefix-Stepping Atom Synthesis (Harvests ONLY Used Prefixes x>>s and (x>>s)+-1!)
// ============================================================================
inline void build_atom_with_prefix_harvest(ValuePool& pool,
                                           const SmallCostTable& tbl,
                                           u64 atom,
                                           const std::unordered_set<u64>& needed_multipliers,
                                           bool force_full_binary = false) {
    if (pool.has(atom)) return;
    int bl = bit_len(atom);

    // Collect every binary prefix (atom >> s) whose value or +-1 neighbor is in needed_multipliers!
    std::vector<int> used_shifts;
    for (int s = 1; s < bl - 1; ++s) {
        u64 p = atom >> s;
        if (p < 4) continue;
        if (needed_multipliers.count(p) ||
            needed_multipliers.count(p + 1) ||
            (p > 1 && needed_multipliers.count(p - 1))) {
            used_shifts.push_back(s);
        }
    }

    if (force_full_binary || used_shifts.size() >= static_cast<size_t>(std::max(4, bl / 3))) {
        // Full MSB-first binary chain exposes ALL prefixes atom >> s naturally!
        pool.ensure_binary_chain(atom);
        // Also emit p +- 1 for needed +-1 prefixes
        for (int s : used_shifts) {
            u64 p = atom >> s;
            if (needed_multipliers.count(p + 1) && pool.has(p) && pool.ensure_one()) {
                pool.emit_add(p, 1);
            }
            if (p > 1 && needed_multipliers.count(p - 1) && pool.has(p) && pool.ensure_one()) {
                pool.emit_sub(p, 1);
            }
        }
        return;
    }

    if (used_shifts.empty()) {
        // No prefixes needed: build atom as cheaply as possible (shifted-factor / small chain)!
        pool.ensure_value(atom, tbl);
        return;
    }

    // Sparse Prefix-Stepping! Sort shifts DESCENDING (smallest prefix first: p_1 < p_2 < ... < atom)
    std::sort(used_shifts.rbegin(), used_shifts.rend());
    used_shifts.push_back(0); // final step is atom itself

    // Build first prefix p_1 cheaply
    int prev_s = used_shifts[0];
    u64 prev_p = atom >> prev_s;
    pool.ensure_value(prev_p, tbl);

    // Step from prev_p to next_p = prev_p * 2^d + rem (or signed prev_p * 2^d + rem)
    for (size_t k = 1; k < used_shifts.size(); ++k) {
        int cur_s = used_shifts[k];
        u64 cur_p = atom >> cur_s;
        int d = prev_s - cur_s;
        if (d <= 0) continue;

        u64 pow2d = 1ULL << d;
        u64 rem = cur_p - (prev_p << d);

        // Compare: (A) doubling d times + bit adds vs (B) multiplying by 2^d and adding rem
        int pop_rem = std::popcount(rem);
        int bin_step_ops = d + pop_rem;
        int mul_step_ops = (d >= 3 ? (pool.has(pow2d) ? 1 : 2) : d) + (rem == 0 ? 0 : (pool.has(rem) ? 1 : tbl.est_cost(rem) + 1));

        if (d >= 3 && mul_step_ops < bin_step_ops && pow2d <= pool.limit) {
            pool.ensure_value(pow2d, tbl);
            u64 shifted = prev_p * pow2d;
            if (shifted <= pool.limit && pool.emit_mul(prev_p, pow2d)) {
                if (rem > 0) {
                    pool.ensure_value(rem, tbl);
                    pool.emit_add(shifted, rem);
                }
            }
        }
        if (!pool.has(cur_p)) {
            // Direct binary step from prev_p to cur_p
            pool.ensure_one();
            u64 cur = prev_p;
            for (int b = d - 1; b >= 0; --b) {
                pool.emit_add(cur, cur);
                cur <<= 1;
                if ((rem >> b) & 1ULL) {
                    pool.emit_add(cur, 1);
                    cur += 1;
                }
            }
        }
        prev_s = cur_s;
        prev_p = cur_p;
    }

    // Emit any needed +-1 prefix neighbors
    for (int s : used_shifts) {
        if (s == 0) continue;
        u64 p = atom >> s;
        if (needed_multipliers.count(p + 1) && pool.has(p) && pool.ensure_one()) pool.emit_add(p, 1);
        if (p > 1 && needed_multipliers.count(p - 1) && pool.has(p) && pool.ensure_one()) pool.emit_sub(p, 1);
    }
}

// ============================================================================
// Production Shared Family Solver (Degree-2 Atoms + Prefix Harvest + Hub Chains)
// ============================================================================
struct HubRep {
    u64 hub = 0;        // 0 = uncovered
    u64 q = 0;
    i64 r = 0;
    double est_cost = 1e18;
    bool via_target = false;
};

inline void solve_shared_structured(ValuePool& pool,
                                    const SmallCostTable& tbl,
                                    const std::vector<u64>& targets,
                                    const std::vector<MdlHub>& hubs,
                                    const SharedAtomPlan& atom_plan,
                                    bool force_full_binary_atoms,
                                    int max_extra_hubs = 8) {
    // 1. Collect candidate hubs: all degree-2 monomials + top MDL hubs
    std::vector<u64> cand_hubs = atom_plan.monomials;
    for (size_t i = 0; i < std::min<size_t>(hubs.size(), 24); ++i) {
        cand_hubs.push_back(hubs[i].d);
    }
    std::sort(cand_hubs.begin(), cand_hubs.end());
    cand_hubs.erase(std::unique(cand_hubs.begin(), cand_hubs.end()), cand_hubs.end());

    // Pre-scan which atom prefixes appear as quotients of ANY target over ANY candidate hub!
    std::unordered_set<u64> needed_mults;
    for (u64 t : targets) {
        if (pool.has(t)) continue;
        for (u64 h : cand_hubs) {
            if (t * 2 < h) continue;
            u64 q = 0; i64 r = 0;
            signed_divmod_safe(t, h, pool.limit, q, r);
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            if (q >= 1 && bit_len(q) + bit_len(ar) + 6 < bit_len(t)) {
                needed_mults.insert(q);
                // Also check if q is 2^k * p or small_m * p for a prefix p of any atom
                for (u64 k : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL}) {
                    if (q % k == 0) needed_mults.insert(q / k);
                }
            }
        }
    }

    // 2. Build base atoms with prefix harvesting!
    // Check which atoms actually help >= 2 targets (either directly or via monomials)
    std::vector<u64> active_hubs;
    if (!atom_plan.atoms.empty() && atom_plan.deg2_covered >= 3) {
        for (u64 a : atom_plan.atoms) {
            build_atom_with_prefix_harvest(pool, tbl, a, needed_mults, force_full_binary_atoms);
        }
        // Build ONLY degree-2 monomials actually used by >= 1 target!
        for (size_t i = 0; i < atom_plan.atoms.size(); ++i) {
            active_hubs.push_back(atom_plan.atoms[i]);
            for (size_t j = i; j < atom_plan.atoms.size(); ++j) {
                u128 m128 = static_cast<u128>(atom_plan.atoms[i]) * atom_plan.atoms[j];
                if (m128 > pool.limit) continue;
                u64 m = static_cast<u64>(m128);
                // Check if m helps any target
                bool used = false;
                for (u64 t : targets) {
                    if (t * 2 < m) continue;
                    u64 q = 0; i64 r = 0;
                    signed_divmod_safe(t, m, pool.limit, q, r);
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (q >= 1 && bit_len(q) + bit_len(ar) + 8 < bit_len(t)) {
                        used = true;
                        break;
                    }
                }
                if (used) {
                    pool.emit_mul(atom_plan.atoms[i], atom_plan.atoms[j]);
                    active_hubs.push_back(m);
                }
            }
        }
    }

    // 3. Greedily select up to max_extra_hubs additional high-MDL hubs that strictly reduce estimated total ops!
    auto est_val_cost = [&](u64 x) -> double {
        if (x == 0) return 0.0;
        if (pool.has(x)) return 0.0;
        if (pool.can_make_in_1(x)) return 1.0;
        if (x <= SmallCostTable::MAX_SMALL && tbl.dist[x] < 255) return static_cast<double>(tbl.dist[x]);
        // Shifted-smooth estimate ~ 0.17 * bit_len + 1.5
        return std::min<double>(bit_len(x) + std::popcount(x) / 2.0, 0.18 * bit_len(x) + 2.5);
    };

    auto best_rep_for_target = [&](u64 t, const std::vector<u64>& hlist) -> HubRep {
        HubRep best;
        best.est_cost = est_val_cost(t);
        if (pool.has(t)) { best.est_cost = 0.0; return best; }
        for (u64 h : hlist) {
            if (t * 2 < h) continue;
            u64 q = 0; i64 r = 0;
            signed_divmod_safe(t, h, pool.limit, q, r);
            if (q == 0) continue;
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            double c = (q == 1 ? 0.0 : (est_val_cost(q) + 1.0)) +
                       (ar == 0 ? 0.0 : (est_val_cost(ar) + 1.0));
            if (c < best.est_cost) {
                best.hub = h;
                best.q = q;
                best.r = r;
                best.est_cost = c;
            }
        }
        return best;
    };

    std::vector<double> cur_costs(targets.size(), 0.0);
    for (size_t i = 0; i < targets.size(); ++i) {
        cur_costs[i] = best_rep_for_target(targets[i], active_hubs).est_cost;
    }

    std::unordered_set<u64> active_set(active_hubs.begin(), active_hubs.end());
    for (int step = 0; step < max_extra_hubs; ++step) {
        u64 best_h = 0;
        double best_gain = 1.5; // require net saving >= 1.5 ops
        for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 35); ++hi) {
            u64 h = hubs[hi].d;
            if (active_set.count(h)) continue;
            // Cost to build h (also check if h = q * existing_hub +- r!)
            double h_cost = best_rep_for_target(h, active_hubs).est_cost;
            double gain = -h_cost;
            for (size_t ti = 0; ti < targets.size(); ++ti) {
                u64 t = targets[ti];
                if (t * 2 < h) continue;
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, h, pool.limit, q, r);
                if (q == 0) continue;
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                double c = (q == 1 ? 0.0 : (est_val_cost(q) + 1.0)) +
                           (ar == 0 ? 0.0 : (est_val_cost(ar) + 1.0));
                if (c < cur_costs[ti]) gain += (cur_costs[ti] - c);
            }
            if (gain > best_gain) {
                best_gain = gain;
                best_h = h;
            }
        }
        if (best_h == 0) break;

        // Build best_h (using existing hubs if cheaper, else prefix-harvest / ensure_value)
        auto hrep = best_rep_for_target(best_h, active_hubs);
        if (hrep.hub > 0 && hrep.est_cost + 0.5 < est_val_cost(best_h)) {
            if (hrep.q > 1) {
                pool.ensure_value(hrep.q, tbl);
                pool.emit_mul(hrep.q, hrep.hub);
            }
            u64 base = hrep.q * hrep.hub;
            if (hrep.r != 0) {
                u64 ar = static_cast<u64>(hrep.r > 0 ? hrep.r : -hrep.r);
                pool.ensure_value(ar, tbl);
                if (hrep.r > 0) pool.emit_add(base, ar);
                else pool.emit_sub(base, ar);
            }
        } else {
            build_atom_with_prefix_harvest(pool, tbl, best_h, needed_mults, false);
        }
        if (pool.has(best_h)) {
            active_hubs.push_back(best_h);
            active_set.insert(best_h);
            for (size_t ti = 0; ti < targets.size(); ++ti) {
                cur_costs[ti] = best_rep_for_target(targets[ti], active_hubs).est_cost;
            }
        }
    }

    // 4. Emit covered targets in ascending order, allowing BOTH active_hubs AND ALREADY-EMITTED TARGETS
    //    as affine chain parents (T_j = m * T_i +- r, or T_j = T_i +- d)!
    std::vector<u64> sorted_t = targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    sorted_t.erase(std::unique(sorted_t.begin(), sorted_t.end()), sorted_t.end());

    // First collect all (q, |r|) needed by clearly hub-covered targets so we build them JOINTLY!
    struct PlannedTarget {
        u64 T = 0;
        HubRep rep;
        bool covered = false;
    };
    std::vector<PlannedTarget> planned;
    planned.reserve(sorted_t.size());
    std::vector<u64> joint_aux;
    std::vector<u64> chain_pool = active_hubs;

    // Also include all large pool values (like prefixes > 16) as potential hubs? Keep chain_pool tight!
    for (u64 t : sorted_t) {
        if (pool.has(t)) {
            chain_pool.push_back(t);
            continue;
        }
        auto rep = best_rep_for_target(t, chain_pool);
        // Accept hub/target representation if it genuinely saves over smooth/direct synthesis
        double direct_smooth_est = std::min<double>(est_val_cost(t), 0.16 * bit_len(t) + 2.8);
        if (rep.hub > 0 && rep.est_cost <= direct_smooth_est + 0.5) {
            planned.push_back({t, rep, true});
            if (rep.q > 1 && !pool.has(rep.q)) joint_aux.push_back(rep.q);
            u64 ar = static_cast<u64>(rep.r >= 0 ? rep.r : -rep.r);
            if (ar > 0 && !pool.has(ar)) joint_aux.push_back(ar);
            chain_pool.push_back(t);
        } else {
            planned.push_back({t, rep, false});
        }
    }

    // Build all small/medium multipliers & offsets jointly (using Steiner smooth for larger aux!)
    std::vector<u64> small_aux, big_aux;
    for (u64 x : joint_aux) {
        if (x <= 4096) small_aux.push_back(x);
        else big_aux.push_back(x);
    }
    pool.ensure_joint_set(small_aux, tbl);
    if (!big_aux.empty()) {
        solve_targets_steiner_smooth(pool, tbl, big_aux, 43, 67, 4096, false, 10);
    }

    // Emit all hub-covered targets (re-checking against live pool for 1-op shortcuts!)
    std::vector<u64> residual_targets;
    for (const auto& pt : planned) {
        u64 t = pt.T;
        if (pool.has(t)) continue;
        if (pool.add_checked(t)) continue;
        if (pt.covered && pool.has(pt.rep.hub)) {
            u64 h = pt.rep.hub;
            u64 q = pt.rep.q;
            i64 r = pt.rep.r;
            u64 base = h;
            if (q > 1) {
                pool.ensure_value(q, tbl);
                if (pool.emit_mul(q, h)) base = q * h;
            }
            if (r == 0) {
                if (pool.has(t)) continue;
            } else {
                u64 ar = static_cast<u64>(r > 0 ? r : -r);
                pool.ensure_value(ar, tbl);
                if (r > 0) pool.emit_add(base, ar);
                else pool.emit_sub(base, ar);
                if (pool.has(t)) continue;
            }
        }
        residual_targets.push_back(t);
    }

    // 5. Solve any residual targets on top of the ALREADY-POPULATED shared pool using compact Steiner Smooth!
    if (!residual_targets.empty()) {
        solve_targets_steiner_smooth(pool, tbl, residual_targets, 43, 67, 24576, true, 10);
    }
}

}  // namespace struct_solver
