#pragma once

// Stage 1: Multi-Basin Global Rational, Affine & Monomial Hypergraph Extraction (C++20).
// Extracts:
//   (1) Full weighted inter-target rational relation graph (q * T_j - p * T_i = r, |q|<=64, CF)
//   (2) Shared prime-power / smooth monomial factor lattice (GCDs, shifted GCDs, JVASC pairs)
//   (3) Affine base-hubs, 4D LLL SDA/ACD hubs, sub-atoms, degree-2 & degree-3 monomials,
//       shifted hubs, hub-to-hub derivation chains, and 2-hub affine combinations.

#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd2 {

struct SmallCostModel {
    uint64_t limit = 0;
    std::unordered_set<uint64_t> d0;
    std::unordered_set<uint64_t> d1;
    std::unordered_set<uint64_t> d2;

    void init(const PuzzleData& pz) {
        limit = pz.value_limit;
        d0.clear();
        d1.clear();
        d2.clear();
        std::vector<uint64_t> v0;
        for (uint64_t s : pz.starts) {
            if (d0.insert(s).second) v0.push_back(s);
        }
        // D1 from starts
        std::vector<uint64_t> v1;
        if (!v0.empty() && !d0.count(1)) {
            d1.insert(1);
            v1.push_back(1);
        }
        for (std::size_t i = 0; i < v0.size(); ++i) {
            for (std::size_t j = 0; j < v0.size(); ++j) {
                uint64_t a = v0[i], b = v0[j], out = 0;
                for (char op : {'+', '-', '*', '/'}) {
                    if (eval_op(op, a, b, limit, out) && out <= 65536ULL && !d0.count(out)) {
                        if (d1.insert(out).second) v1.push_back(out);
                    }
                }
            }
        }
        // D2 from starts U D1 (capped for speed)
        std::vector<uint64_t> v01 = v0;
        for (uint64_t x : v1) v01.push_back(x);
        if (v01.size() > 96) v01.resize(96);
        for (uint64_t a : v1) {
            for (uint64_t b : v01) {
                uint64_t out = 0;
                for (char op : {'+', '-', '*', '/'}) {
                    if (eval_op(op, a, b, limit, out) && out <= 65536ULL &&
                        !d0.count(out) && !d1.count(out)) {
                        d2.insert(out);
                    }
                    if (op == '-' || op == '/') {
                        if (eval_op(op, b, a, limit, out) && out <= 65536ULL &&
                            !d0.count(out) && !d1.count(out)) {
                            d2.insert(out);
                        }
                    }
                }
            }
        }
    }

    // Marginal op cost of adding small constant c (1 <= c <= 65536) into shared constant pool
    double const_cost(uint64_t c) const noexcept {
        if (c == 0) return 0.0;
        if (d0.count(c)) return 0.0;
        if (d1.count(c)) return 1.0;
        if (d2.count(c)) return 1.65;
        int bl = bit_len(c);
        if ((c & (c - 1)) == 0) return std::min(1.0 + 0.25 * bl, 2.8);
        if (c <= 32) return 1.9;
        if (c <= 256) return 2.4;
        if (c <= 2048) return 3.0;
        if (c <= 16384) return 3.6;
        return 4.2;
    }

    // Calibrated standalone op count to build arbitrary v from starts alone using {+,-,*,/}
    // (Empirically ~2.0 + 0.34*bit_len via near-square / shifted-factor / smooth chains!)
    double est_standalone_ops(uint64_t v) const {
        if (v == 0) return 0.0;
        if (d0.count(v)) return 0.0;
        if (d1.count(v)) return 1.0;
        if (d2.count(v)) return 2.0;
        int bl = bit_len(v);
        double mul_est = 2.0 + 0.34 * static_cast<double>(bl);
        // Check if v is 256-smooth (often even cheaper!)
        auto [facs, cof] = smooth_trial(v, 256);
        if (cof == 1 && !facs.empty()) {
            double sm = 0.0;
            for (const auto& [p, e] : facs) {
                sm += const_cost(p) + 0.75 * static_cast<double>(e);
            }
            mul_est = std::min(mul_est, sm + 0.5);
        }
        return std::max(2.5, mul_est);
    }
};

// -------------------- Clean-Room 4D LLL for Simultaneous Diophantine Approximation --------------------

inline void lll_reduce_4d(std::array<std::array<double, 4>, 4>& B) {
    constexpr int N = 4;
    constexpr double delta = 0.90;
    auto dot = [](const std::array<double, 4>& a, const std::array<double, 4>& b) {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    };
    std::array<std::array<double, 4>, 4> Bstar{};
    std::array<std::array<double, 4>, 4> mu{};
    std::array<double, 4> norm2{};

    auto gram_schmidt = [&]() {
        for (int i = 0; i < N; ++i) {
            Bstar[i] = B[i];
            for (int j = 0; j < i; ++j) {
                mu[i][j] = (norm2[j] > 1e-18) ? (dot(B[i], Bstar[j]) / norm2[j]) : 0.0;
                for (int c = 0; c < N; ++c) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
            }
            norm2[i] = dot(Bstar[i], Bstar[i]);
        }
    };

    gram_schmidt();
    int k = 1;
    int guard = 0;
    while (k < N && guard < 250) {
        ++guard;
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabs(mu[k][j]) > 0.5) {
                double q = std::round(mu[k][j]);
                for (int c = 0; c < N; ++c) B[k][c] -= q * B[j][c];
                gram_schmidt();
            }
        }
        if (norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            ++k;
        } else {
            std::swap(B[k], B[k - 1]);
            gram_schmidt();
            k = std::max(1, k - 1);
        }
    }
}

struct HubCandidate {
    uint64_t val = 0;
    uint8_t role = 2;  // 2=rat, 3=atom, 4=monomial, 5=smooth, 6=shift
    double score = 0.0;
    int target_hits = 0;
};

// MDL-like quality score of candidate hub d against sorted targets T
inline std::pair<double, int> score_hub_against_targets(
    const std::vector<uint64_t>& T,
    uint64_t d) {
    if (d < 16) return {0.0, 0};
    double bl_d = static_cast<double>(bit_len(d));
    double gain = 0.0;
    int hits = 0;
    for (uint64_t t : T) {
        if (t * 2ULL < d) continue;
        auto [q, r] = signed_divmod(t, d);
        if (q == 0 || q > 200000ULL) continue;
        uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
        if (ar * 32ULL >= d && ar > 4096ULL) continue;
        double saved = bl_d - static_cast<double>(bit_len(ar)) - (q == 1 ? 0.0 : 2.5) - (ar == 0 ? 0.0 : 1.5);
        if (saved > 3.5) {
            gain += saved;
            ++hits;
        }
    }
    if (hits < 2) return {0.0, hits};
    // Subtract amortized construction cost of d
    double mdl = gain - 1.15 * bl_d;
    return {mdl, hits};
}

// Snap a candidate hub d by small median residual shift so it aligns with generator center
inline uint64_t refine_hub_shift(const std::vector<uint64_t>& T, uint64_t d) {
    if (d < 64) return d;
    std::vector<double> shifts;
    shifts.reserve(T.size());
    for (uint64_t t : T) {
        if (t * 2ULL < d) continue;
        auto [q, r] = signed_divmod(t, d);
        if (q == 0 || q > 100000ULL) continue;
        uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
        if (ar * 32ULL < d || ar <= 4096ULL) {
            shifts.push_back(static_cast<double>(r) / static_cast<double>(q));
        }
    }
    if (shifts.size() < 2) return d;
    std::sort(shifts.begin(), shifts.end());
    int64_t sh0 = static_cast<int64_t>(std::llround(shifts[shifts.size() / 2]));
    uint64_t best_d = d;
    double best_sc = score_hub_against_targets(T, d).first;
    for (int64_t sh = sh0 - 2; sh <= sh0 + 2; ++sh) {
        if (sh == 0) continue;
        if (sh < 0 && d <= static_cast<uint64_t>(-sh) + 16ULL) continue;
        uint64_t d2 = static_cast<uint64_t>(static_cast<int64_t>(d) + sh);
        double sc2 = score_hub_against_targets(T, d2).first;
        if (sc2 > best_sc + 0.5) {
            best_sc = sc2;
            best_d = d2;
        }
    }
    return best_d;
}

// -------------------- Main Stage 1 Hypergraph Extractor --------------------

inline PuzzleHypergraph extract_puzzle_hypergraph(const PuzzleData& pz, uint64_t seed = 202624ULL) {
    PuzzleHypergraph hg;
    hg.id = pz.id;
    hg.value_limit = pz.value_limit;
    hg.registers = pz.registers;
    hg.starts = pz.starts;
    hg.targets = pz.targets;

    SmallCostModel scm;
    scm.init(pz);

    const std::vector<uint64_t>& T = pz.targets;
    const int nT = static_cast<int>(T.size());
    std::unordered_set<uint64_t> start_set(pz.starts.begin(), pz.starts.end());
    std::unordered_set<uint64_t> target_set(T.begin(), T.end());

    // Candidate hub registry: val -> (best_role, vote_weight)
    std::unordered_map<uint64_t, std::pair<uint8_t, double>> cand_hubs;
    auto reg_hub = [&](uint64_t v, uint8_t role, double w) {
        if (v < 16 || v > pz.value_limit) return;
        if (start_set.count(v) || target_set.count(v)) return;
        auto it = cand_hubs.find(v);
        if (it == cand_hubs.end()) {
            cand_hubs.emplace(v, std::make_pair(role, w));
        } else {
            it->second.second += w;
        }
    };

    // ==================== 1A. Full Inter-Target Rational Relation Graph ====================
    // For all target pairs (T_i, T_j):
    //   (i) Exact small-denominator scan: 1 <= q <= 64, 1 <= p <= 64 (and q <= 24, p <= 256)
    //   (ii) Continued fraction convergents p_k / q_k of T_j / T_i up to p_k, q_k <= 2048
    std::unordered_set<uint64_t> rat_ancestors;
    for (int i = 0; i < nT; ++i) {
        uint64_t ti = T[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < nT; ++j) {
            uint64_t tj = T[static_cast<std::size_t>(j)];  // tj > ti since T sorted
            bool pair_hit = false;

            // (i) Small-denominator scan: q * tj ~= p * ti (p >= q since tj > ti)
            for (uint64_t q = 1; q <= 64; ++q) {
                u128 qtj = static_cast<u128>(q) * tj;
                if (qtj > static_cast<u128>(pz.value_limit) * 64ULL) break;
                u128 p128 = (qtj + ti / 2ULL) / ti;
                if (p128 == 0 || p128 > (q <= 16 ? 512ULL : 64ULL)) continue;
                uint64_t p = static_cast<uint64_t>(p128);
                if (gcd_u64(p, q) != 1) continue;
                u128 pti = static_cast<u128>(p) * ti;
                u128 diff = (qtj >= pti) ? (qtj - pti) : (pti - qtj);
                uint64_t tol = std::max<uint64_t>(65536ULL, ti / 512ULL);
                if (diff <= tol) {
                    pair_hit = true;
                    // Common rational ancestor H ~= ti / q ~= tj / p
                    uint64_t H = (ti + q / 2ULL) / q;
                    if (H >= 64) {
                        double bonus = (diff == 0) ? 18.0 : (diff <= 4096 ? 10.0 : 5.0);
                        reg_hub(H, 2, bonus);
                        rat_ancestors.insert(H);
                        if (H > 1) reg_hub(H - 1, 2, bonus * 0.25);
                        reg_hub(H + 1, 2, bonus * 0.25);
                    }
                }
            }

            // (ii) Continued fraction convergents of tj / ti
            uint64_t a = tj, b = ti;
            uint64_t p_prev = 0, p_cur = 1;
            uint64_t q_prev = 1, q_cur = 0;
            for (int step = 0; step < 20 && b > 0; ++step) {
                uint64_t quot = a / b;
                uint64_t rem = a % b;
                u128 p_nxt = static_cast<u128>(quot) * p_cur + p_prev;
                u128 q_nxt = static_cast<u128>(quot) * q_cur + q_prev;
                if (p_nxt > 2048 || q_nxt > 2048) break;
                p_prev = p_cur; p_cur = static_cast<uint64_t>(p_nxt);
                q_prev = q_cur; q_cur = static_cast<uint64_t>(q_nxt);
                a = b; b = rem;
                if (q_cur >= 1 && p_cur >= 1) {
                    u128 qtj = static_cast<u128>(q_cur) * tj;
                    u128 pti = static_cast<u128>(p_cur) * ti;
                    u128 diff = (qtj >= pti) ? (qtj - pti) : (pti - qtj);
                    if (diff * 256ULL <= ti && ti >= q_cur * 64ULL) {
                        uint64_t H = (ti + q_cur / 2ULL) / q_cur;
                        if (H >= 64) {
                            reg_hub(H, 2, diff <= 4096 ? 8.0 : 3.5);
                            rat_ancestors.insert(H);
                            pair_hit = true;
                        }
                    }
                }
            }
            if (pair_hit) hg.rat_pairs_found++;
        }
    }

    // ==================== 1B. Shared Prime-Power & Smooth Monomial Factor Lattice ====================
    // Pairwise GCDs, shifted GCDs, and smooth / shifted-smooth factorizations
    std::unordered_map<uint64_t, int> gcd_votes;
    for (int i = 0; i < nT; ++i) {
        for (int j = i + 1; j < nT; ++j) {
            uint64_t g = gcd_u64(T[static_cast<std::size_t>(i)], T[static_cast<std::size_t>(j)]);
            if (g >= 16) gcd_votes[g] += 3;
            // Small shifted GCDs: catch T_i = a_i * H + c with tiny c
            for (int c1 = -4; c1 <= 4; ++c1) {
                if (c1 == 0) continue;
                if (c1 < 0 && T[static_cast<std::size_t>(i)] <= static_cast<uint64_t>(-c1)) continue;
                uint64_t u = static_cast<uint64_t>(static_cast<int64_t>(T[static_cast<std::size_t>(i)]) + c1);
                uint64_t g2 = gcd_u64(u, T[static_cast<std::size_t>(j)]);
                if (g2 >= 128) gcd_votes[g2] += 1;
            }
        }
    }
    for (const auto& [g, cnt] : gcd_votes) {
        if (g >= 16 && (cnt >= 2 || g >= 256)) {
            reg_hub(g, 5, 2.0 * cnt);
            // Also register prime-power factors and quotients by tiny primes
            auto [facs, cof] = smooth_trial(g, 4096);
            uint64_t sm_part = 1;
            for (const auto& [p, e] : facs) {
                uint64_t pe = 1;
                for (int k = 0; k < e; ++k) {
                    pe *= p;
                    if (pe >= 16) reg_hub(pe, 5, 1.5 * cnt);
                }
                if (sm_part <= pz.value_limit / pe) sm_part *= pe;
            }
            if (sm_part >= 16 && sm_part != g) reg_hub(sm_part, 5, 1.5 * cnt);
            if (cof >= 64 && cof != g) reg_hub(cof, 5, 2.0 * cnt);
        }
    }

    // Smooth & shifted-smooth factorizations of targets + JVASC pairwise factor products
    struct TargetSmooth {
        uint64_t core = 0;
        int64_t shift = 0;
        std::vector<uint64_t> factors;  // prime powers / factors
    };
    std::vector<TargetSmooth> smooth_reps;
    std::unordered_map<uint64_t, int> factor_freq;
    std::unordered_map<uint64_t, int> pair_prod_freq;

    for (uint64_t t : T) {
        // Test exact c=0 and shifted |c|<=64 for best smooth core
        uint64_t best_core = t;
        int64_t best_shift = 0;
        uint64_t best_cof = t;
        std::vector<std::pair<uint64_t, int>> best_facs;
        for (int c = 0; c <= 64; ++c) {
            int signs[2] = {1, -1};
            int ns = (c == 0) ? 1 : 2;
            for (int si = 0; si < ns; ++si) {
                int64_t sc = signs[si] * c;
                if (sc < 0 && t <= static_cast<uint64_t>(-sc) + 1ULL) continue;
                if (sc > 0 && t + static_cast<uint64_t>(sc) > pz.value_limit) continue;
                uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(t) + sc);
                auto [facs, cof] = smooth_trial(x, 4096);
                if (cof == 1 || (cof < best_cof && cof <= 65536ULL)) {
                    best_core = x;
                    best_shift = sc;
                    best_cof = cof;
                    best_facs = std::move(facs);
                    if (cof == 1 && c == 0) break;
                }
            }
            if (best_cof == 1 && c <= 8) break;
        }
        if (best_cof <= 65536ULL) {
            TargetSmooth ts;
            ts.core = best_core;
            ts.shift = best_shift;
            if (best_shift != 0) reg_hub(best_core, 5, 6.0);
            // Collect prime powers and cofactor
            for (const auto& [p, e] : best_facs) {
                uint64_t pe = 1;
                for (int k = 0; k < e; ++k) {
                    pe *= p;
                    if (pe >= 16 && pe <= pz.value_limit) factor_freq[pe]++;
                }
                ts.factors.push_back(pe);
                if (p >= 16) factor_freq[p]++;
            }
            if (best_cof > 1) {
                auto cf = factorize_u64(best_cof);
                for (const auto& [p, e] : cf) {
                    uint64_t pe = 1;
                    for (int k = 0; k < e; ++k) pe *= p;
                    ts.factors.push_back(pe);
                    if (pe >= 16) factor_freq[pe]++;
                }
            }
            // Pairwise products of prime-power factors -> recurring smooth hubs!
            for (std::size_t a = 0; a < ts.factors.size(); ++a) {
                for (std::size_t b = a + 1; b < ts.factors.size(); ++b) {
                    uint64_t pr = 0;
                    if (safe_mul(ts.factors[a], ts.factors[b], pz.value_limit, pr) && pr >= 16) {
                        pair_prod_freq[pr]++;
                    }
                }
            }
            smooth_reps.push_back(std::move(ts));
        }
    }
    for (const auto& [v, cnt] : factor_freq) {
        if (cnt >= 2) {
            reg_hub(v, 5, 3.0 * cnt);
            hg.smooth_hubs_found++;
        }
    }
    for (const auto& [v, cnt] : pair_prod_freq) {
        if (cnt >= 2) {
            reg_hub(v, 5, 4.5 * cnt);
            hg.smooth_hubs_found++;
        }
    }
    // Multi-level JVASC factor contraction: iteratively contract highest-frequency factor pairs
    // across smooth_reps to surface shared 3-factor / 4-factor smooth hubs for multiplicative puzzles!
    for (int jv_step = 0; jv_step < 14; ++jv_step) {
        std::map<std::pair<uint64_t, uint64_t>, int> pcnt;
        for (const auto& ts : smooth_reps) {
            for (std::size_t a = 0; a < ts.factors.size(); ++a) {
                for (std::size_t b = a + 1; b < ts.factors.size(); ++b) {
                    uint64_t fa = std::min(ts.factors[a], ts.factors[b]);
                    uint64_t fb = std::max(ts.factors[a], ts.factors[b]);
                    uint64_t pr = 0;
                    if (safe_mul(fa, fb, pz.value_limit, pr)) pcnt[{fa, fb}]++;
                }
            }
        }
        std::pair<uint64_t, uint64_t> best_pair{0, 0};
        int best_c = 1;
        for (const auto& [pr, cnt] : pcnt) {
            if (cnt > best_c) {
                best_c = cnt;
                best_pair = pr;
            }
        }
        if (best_c < 2) break;
        uint64_t prod = best_pair.first * best_pair.second;
        reg_hub(prod, 5, 5.5 * best_c);
        hg.smooth_hubs_found++;
        for (auto& ts : smooth_reps) {
            auto it1 = std::find(ts.factors.begin(), ts.factors.end(), best_pair.first);
            if (it1 == ts.factors.end()) continue;
            auto it2 = std::find(ts.factors.begin(), ts.factors.end(), best_pair.second);
            if (it2 == ts.factors.end() || it2 == it1) {
                if (best_pair.first == best_pair.second) {
                    it2 = std::find(it1 + 1, ts.factors.end(), best_pair.second);
                    if (it2 == ts.factors.end()) continue;
                } else {
                    continue;
                }
            }
            std::size_t idx1 = static_cast<std::size_t>(it1 - ts.factors.begin());
            std::size_t idx2 = static_cast<std::size_t>(it2 - ts.factors.begin());
            if (idx1 > idx2) std::swap(idx1, idx2);
            ts.factors.erase(ts.factors.begin() + static_cast<std::ptrdiff_t>(idx2));
            ts.factors.erase(ts.factors.begin() + static_cast<std::ptrdiff_t>(idx1));
            ts.factors.push_back(prod);
        }
    }

    // ==================== 1C. Affine Base-Hubs, Roots, 4D LLL & Multi-Layer Sub-Atoms ====================
    // (1) Pairwise difference GCDs: gcd(|T_i - T_j|, |T_k - T_l|) -> affine hub H where T_i = a_i H + b
    std::vector<uint64_t> diffs;
    for (int i = 0; i < nT; ++i) {
        for (int j = i + 1; j < nT; ++j) {
            uint64_t df = T[static_cast<std::size_t>(j)] - T[static_cast<std::size_t>(i)];
            if (df >= 64) diffs.push_back(df);
        }
    }
    std::mt19937_64 rng(seed);
    std::unordered_map<uint64_t, int> dgcd_votes;
    if (diffs.size() >= 2) {
        int n_samples = std::min<int>(800, static_cast<int>(diffs.size() * 2));
        for (int s = 0; s < n_samples; ++s) {
            uint64_t a = diffs[rng() % diffs.size()];
            uint64_t b = diffs[rng() % diffs.size()];
            if (a == b) continue;
            uint64_t g = gcd_u64(a, b);
            if (g >= 128 && g <= (1ULL << 36)) dgcd_votes[g]++;
        }
    }
    for (const auto& [g, cnt] : dgcd_votes) {
        if (cnt >= 2) reg_hub(g, 3, 3.0 * cnt);
    }

    // (2) Square-root & cube-root atom seeds: round(sqrt(T_i / k)), round(cbrt(T_i / k))
    static constexpr uint64_t root_ks[] = {
        1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 27, 30, 32,
        36, 45, 48, 50, 60, 64, 72, 75, 80, 90, 96, 100, 108, 120, 125, 144, 150, 200, 300
    };
    std::unordered_set<uint64_t> atom_seeds;
    for (uint64_t t : T) {
        for (uint64_t k : root_ks) {
            if (t >= 256ULL * k) {
                uint64_t s = isqrt_u64((t + k / 2ULL) / k);
                if (s >= 64 && s <= (1ULL << 28)) {
                    u128 kss = static_cast<u128>(k) * s * s;
                    u128 diff = (t >= kss) ? (t - kss) : (kss - t);
                    if (diff <= std::max<uint64_t>(8192ULL, s)) {
                        atom_seeds.insert(s);
                        reg_hub(s, 3, 12.0);
                    }
                }
            }
            if (k <= 36 && t >= 4096ULL * k) {
                uint64_t c = icbrt_u64((t + k / 2ULL) / k);
                if (c >= 32 && c <= (1ULL << 20)) {
                    u128 kccc = static_cast<u128>(k) * c * c * c;
                    u128 diff = (t >= kccc) ? (t - kccc) : (kccc - t);
                    if (diff <= std::max<uint64_t>(65536ULL, (c * c) / 4ULL)) {
                        atom_seeds.insert(c);
                        reg_hub(c, 3, 10.0);
                    }
                }
            }
        }
    }

    // (3) Clean-room 4D LLL SDA/ACD over random target quadruples
    if (nT >= 4) {
        static constexpr double scales[] = {65536.0, 1048576.0, 16777216.0};
        for (int trial = 0; trial < 28; ++trial) {
            std::array<int, 4> idx{};
            for (int m = 0; m < 4; ++m) idx[m] = static_cast<int>(rng() % static_cast<uint64_t>(nT));
            std::sort(idx.begin(), idx.end());
            if (idx[0] == idx[1] || idx[1] == idx[2] || idx[2] == idx[3]) continue;
            uint64_t x0 = T[static_cast<std::size_t>(idx[0])];
            if (x0 < 4096) continue;
            double sc = scales[trial % 3];
            std::array<std::array<double, 4>, 4> B{};
            B[0] = {sc, static_cast<double>(T[idx[1]]), static_cast<double>(T[idx[2]]), static_cast<double>(T[idx[3]])};
            B[1] = {0.0, -static_cast<double>(x0), 0.0, 0.0};
            B[2] = {0.0, 0.0, -static_cast<double>(x0), 0.0};
            B[3] = {0.0, 0.0, 0.0, -static_cast<double>(x0)};
            lll_reduce_4d(B);
            for (int r = 0; r < 4; ++r) {
                double q0_d = std::fabs(B[r][0]) / sc;
                int64_t q0 = static_cast<int64_t>(std::llround(q0_d));
                if (q0 >= 1 && q0 <= 65536) {
                    uint64_t H = (x0 + static_cast<uint64_t>(q0) / 2ULL) / static_cast<uint64_t>(q0);
                    if (H >= 128 && H <= pz.value_limit) {
                        auto [mdl, hits] = score_hub_against_targets(T, H);
                        if (mdl >= 12.0 && hits >= 2) {
                            uint64_t Hr = refine_hub_shift(T, H);
                            reg_hub(Hr, 3, mdl * 0.5);
                            if (Hr <= (1ULL << 26)) atom_seeds.insert(Hr);
                        }
                    }
                }
            }
        }
    }

    // (3b) Legendre Continued-Fraction Shared-Hub Recovery (q <= 2^21):
    //      For T_i = p*H + r_i, T_j = q*H + r_j with hidden 14-40b hub H, p/q is a CF convergent of T_i/T_j!
    {
        std::unordered_map<uint64_t, int> cf_hub_votes;
        std::unordered_map<uint64_t, int> cf_atom_votes;
        constexpr uint64_t kMaxCFQ = (1ULL << 21);
        for (int i = 0; i < nT; ++i) {
            for (int j = i + 1; j < nT; ++j) {
                uint64_t a = T[static_cast<std::size_t>(i)];
                uint64_t b = T[static_cast<std::size_t>(j)];
                if (a < b) std::swap(a, b);
                if (b < 256) continue;
                uint64_t p0 = 0, p1 = 1, q0 = 1, q1 = 0;
                uint64_t x = a, y = b;
                while (y > 0) {
                    uint64_t k = x / y;
                    u128 p2 = static_cast<u128>(k) * p1 + p0;
                    u128 q2 = static_cast<u128>(k) * q1 + q0;
                    if (q2 > kMaxCFQ || p2 > (1ULL << 26)) break;
                    p0 = p1; p1 = static_cast<uint64_t>(p2);
                    q0 = q1; q1 = static_cast<uint64_t>(q2);
                    if (q1 >= 2 && p1 >= 2) {
                        uint64_t H1 = (a + p1 / 2ULL) / p1;
                        uint64_t H2 = (b + q1 / 2ULL) / q1;
                        if (H1 >= 1024 && abs_diff_u64(H1, H2) <= std::max<uint64_t>(2ULL, H1 >> 16)) {
                            uint64_t H = (H1 + H2) / 2ULL;
                            u128 ph = static_cast<u128>(p1) * H;
                            u128 qh = static_cast<u128>(q1) * H;
                            u128 r1 = (a >= ph) ? (a - ph) : (ph - a);
                            u128 r2 = (b >= qh) ? (b - qh) : (qh - b);
                            uint64_t tol = std::max<uint64_t>(65536ULL, H / 64ULL);
                            if (r1 <= tol && r2 <= tol) {
                                cf_hub_votes[H]++;
                                if (p1 >= 64 && p1 <= (1ULL << 22)) cf_atom_votes[p1]++;
                                if (q1 >= 64 && q1 <= (1ULL << 22)) cf_atom_votes[q1]++;
                            }
                        }
                    }
                    uint64_t nx = y, ny = x % y;
                    x = nx; y = ny;
                }
            }
        }
        std::vector<std::pair<int, uint64_t>> cf_h;
        for (const auto& [h, cnt] : cf_hub_votes) {
            if (cnt >= 2 && h <= pz.value_limit) cf_h.push_back({cnt, h});
        }
        std::sort(cf_h.begin(), cf_h.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int keep_h = std::min<int>(36, static_cast<int>(cf_h.size()));
        for (int k = 0; k < keep_h; ++k) {
            uint64_t Hr = refine_hub_shift(T, cf_h[static_cast<std::size_t>(k)].second);
            reg_hub(Hr, 3, 6.0 * static_cast<double>(cf_h[static_cast<std::size_t>(k)].first));
            if (Hr <= (1ULL << 26)) atom_seeds.insert(Hr);
        }
        std::vector<std::pair<int, uint64_t>> cf_a;
        for (const auto& [a, cnt] : cf_atom_votes) {
            if (cnt >= 3) cf_a.push_back({cnt, a});
        }
        std::sort(cf_a.begin(), cf_a.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int keep_a = std::min<int>(20, static_cast<int>(cf_a.size()));
        for (int k = 0; k < keep_a; ++k) {
            uint64_t av = cf_a[static_cast<std::size_t>(k)].second;
            reg_hub(av, 3, 2.5 * static_cast<double>(cf_a[static_cast<std::size_t>(k)].first));
            atom_seeds.insert(av);
        }
    }

    // (4) Initial scoring + hub splitting + 3-round iterative quotient & sub-atom harvesting
    //     Crucially catches BOTH partner atoms (T / a = b) AND sub-atoms (gcd(q_i, q_j) like 1201/1225/1232)!
    std::unordered_set<uint64_t> active_scan = atom_seeds;
    for (const auto& [v, rw] : cand_hubs) {
        if (rw.second >= 4.0) active_scan.insert(v);
    }

    for (int round = 0; round < 3; ++round) {
        std::vector<uint64_t> scan_vec(active_scan.begin(), active_scan.end());
        // Keep highest-MDL / highest-vote subset to stay fast
        if (scan_vec.size() > 140) {
            std::vector<std::pair<double, uint64_t>> ranked;
            ranked.reserve(scan_vec.size());
            for (uint64_t v : scan_vec) {
                auto [mdl, hits] = score_hub_against_targets(T, v);
                double w = cand_hubs.count(v) ? cand_hubs[v].second : 0.0;
                ranked.push_back({mdl + w * 0.35, v});
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            scan_vec.clear();
            for (int i = 0; i < 140; ++i) scan_vec.push_back(ranked[static_cast<std::size_t>(i)].second);
        }

        std::unordered_map<uint64_t, int> partner_votes;
        std::vector<uint64_t> harvested_quots;
        for (uint64_t h : scan_vec) {
            if (h < 64) continue;
            // Split by small divisors and square root
            for (uint64_t k : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL, 9ULL, 10ULL, 12ULL, 16ULL, 18ULL, 24ULL, 32ULL}) {
                if (h % k == 0 && h / k >= 64) partner_votes[h / k] += 1;
            }
            uint64_t sq = isqrt_u64(h);
            if (sq >= 64 && abs_diff_u64(h, sq * sq) <= std::max<uint64_t>(4096ULL, sq)) {
                partner_votes[sq] += 4;
            }
            // Divide every target by h -> partner quotients!
            for (uint64_t t : T) {
                if (t < h * 16ULL) continue;
                auto [q, r] = signed_divmod(t, h);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 64 && q <= (1ULL << 30) && (ar * 64ULL < h || ar <= 8192ULL)) {
                    partner_votes[q] += 3;
                    harvested_quots.push_back(q);
                    for (uint64_t k : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL, 10ULL, 12ULL, 16ULL, 25ULL, 32ULL}) {
                        if (q % k == 0 && q / k >= 64) partner_votes[q / k] += 1;
                    }
                    // Also check if q is near a square or product of another scan hub
                    uint64_t qsq = isqrt_u64(q);
                    if (qsq >= 64 && abs_diff_u64(q, qsq * qsq) <= std::max<uint64_t>(1024ULL, qsq / 2ULL)) {
                        partner_votes[qsq] += 3;
                    }
                }
            }
        }
        // Pairwise GCDs of top harvested quotients -> sub-atoms (e.g. 1201, 1225, 1940, 23295)!
        std::sort(harvested_quots.begin(), harvested_quots.end());
        harvested_quots.erase(std::unique(harvested_quots.begin(), harvested_quots.end()), harvested_quots.end());
        std::size_t qlim = std::min<std::size_t>(harvested_quots.size(), 90);
        for (std::size_t i = 0; i < qlim; ++i) {
            for (std::size_t j = i + 1; j < qlim; ++j) {
                uint64_t g = gcd_u64(harvested_quots[i], harvested_quots[j]);
                if (g >= 64 && g <= (1ULL << 24)) partner_votes[g] += 2;
            }
        }
        // Promote top voted partners
        std::vector<std::pair<int, uint64_t>> pv;
        for (const auto& [v, cnt] : partner_votes) {
            if (cnt >= 2 && v >= 64 && v <= pz.value_limit) pv.push_back({cnt, v});
        }
        std::sort(pv.begin(), pv.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int promoted = 0;
        for (const auto& [cnt, v] : pv) {
            if (promoted >= 48) break;
            uint64_t vr = refine_hub_shift(T, v);
            reg_hub(vr, 3, static_cast<double>(cnt) * 2.5);
            if (active_scan.insert(vr).second) ++promoted;
            if (vr <= (1ULL << 25)) atom_seeds.insert(vr);
        }
    }

    // ==================== 1D. Degree-2 AND Degree-3 Monomials + Shifted Hubs ====================
    // Rank top medium-scale atoms (64 <= a <= 2^25) to build monomials
    std::vector<std::pair<double, uint64_t>> ranked_atoms;
    for (const auto& [v, rw] : cand_hubs) {
        if (v < 64 || v > (1ULL << 25)) continue;
        auto [mdl, hits] = score_hub_against_targets(T, v);
        // Also check direct square / factor utility
        double sc = mdl + rw.second * 0.6;
        u128 v2 = static_cast<u128>(v) * v;
        if (v2 <= pz.value_limit) {
            auto [m2, h2] = score_hub_against_targets(T, static_cast<uint64_t>(v2));
            sc += m2 * 0.8 + h2 * 4.0;
        }
        if (sc > 5.0 || atom_seeds.count(v)) {
            ranked_atoms.push_back({sc, v});
        }
    }
    std::sort(ranked_atoms.begin(), ranked_atoms.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    std::vector<uint64_t> top_atoms;
    for (const auto& [sc, v] : ranked_atoms) {
        if (top_atoms.size() >= 18) break;
        top_atoms.push_back(v);
        hg.atom_hubs_found++;
    }

    // Degree-2 monomials a_i * a_j
    std::vector<uint64_t> good_deg2;
    for (std::size_t i = 0; i < top_atoms.size(); ++i) {
        for (std::size_t j = i; j < top_atoms.size(); ++j) {
            uint64_t m = 0;
            if (!safe_mul(top_atoms[i], top_atoms[j], pz.value_limit, m)) continue;
            int tight_hits = 0;
            double best_saved = 0.0;
            for (uint64_t t : T) {
                if (t * 2ULL < m) continue;
                auto [q, r] = signed_divmod(t, m);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 200000ULL && (ar * 64ULL < m || ar <= 16384ULL)) {
                    ++tight_hits;
                    best_saved += std::max(0.0, static_cast<double>(bit_len(m)) - bit_len(ar) - 4.0);
                }
            }
            if (tight_hits >= 1) {
                reg_hub(m, 4, 10.0 + best_saved * 0.5);
                good_deg2.push_back(m);
                hg.deg2_monomials++;
            }
        }
    }

    // Degree-3 monomials M * a_k (CRUCIAL for 50..59b targets in shared puzzles like scored_0714!)
    for (uint64_t m2 : good_deg2) {
        for (uint64_t a : top_atoms) {
            uint64_t m3 = 0;
            if (!safe_mul(m2, a, pz.value_limit, m3)) continue;
            for (uint64_t t : T) {
                if (t * 2ULL < m3) continue;
                auto [q, r] = signed_divmod(t, m3);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 512ULL && (ar * 128ULL < m3 || ar <= 65536ULL)) {
                    reg_hub(m3, 4, 22.0);
                    hg.deg3_monomials++;
                    break;
                }
            }
        }
    }

    // Shifted monomial / multi-target shifted hubs (M + delta shared by >= 2 targets)
    std::vector<uint64_t> shift_bases = good_deg2;
    for (uint64_t a : top_atoms) shift_bases.push_back(a);
    for (uint64_t mb : shift_bases) {
        std::unordered_map<int64_t, int> delta_votes;
        for (uint64_t t : T) {
            if (t * 2ULL < mb) continue;
            auto [q, r] = signed_divmod(t, mb);
            if (q >= 1 && q <= 1024ULL) {
                int64_t sh = r / static_cast<int64_t>(q);
                if (sh != 0 && std::llabs(sh) <= 4096) {
                    int64_t rem2 = r - sh * static_cast<int64_t>(q);
                    if (std::llabs(rem2) <= 256) delta_votes[sh]++;
                }
            }
        }
        for (const auto& [sh, cnt] : delta_votes) {
            if (cnt >= 2) {
                if (sh < 0 && mb <= static_cast<uint64_t>(-sh) + 16ULL) continue;
                uint64_t sh_val = static_cast<uint64_t>(static_cast<int64_t>(mb) + sh);
                if (sh_val <= pz.value_limit) reg_hub(sh_val, 6, 8.0 * cnt);
            }
        }
    }

    // ==================== 1E. Select Compact, Diverse Hub Set V_hub (<= 200 hubs) ====================
    // Score every candidate hub by combined (MDL + direct target coverage + structural role diversity)
    std::vector<HubCandidate> scored_hubs;
    scored_hubs.reserve(cand_hubs.size());
    for (const auto& [v, rw] : cand_hubs) {
        auto [mdl, hits] = score_hub_against_targets(T, v);
        // Also check how many targets v divides with tiny remainder or exact product
        int div_hits = 0;
        for (uint64_t t : T) {
            if (t >= v && (t % v) == 0) ++div_hits;
        }
        double total_sc = std::max(0.0, mdl) + rw.second * 0.75 + div_hits * 5.0;
        if (total_sc > 3.0) {
            scored_hubs.push_back(HubCandidate{v, rw.first, total_sc, hits + div_hits});
        }
    }
    std::sort(scored_hubs.begin(), scored_hubs.end(), [](const HubCandidate& a, const HubCandidate& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.val < b.val;
    });

    // Enforce per-role diversity quotas so rational, atom, monomial, smooth, shifted hubs ALL survive
    std::vector<HubCandidate> selected_hubs;
    std::unordered_set<uint64_t> chosen_val;
    std::array<int, 8> role_cnt{};
    constexpr std::array<int, 8> role_cap = {0, 0, 55, 55, 45, 55, 25, 0};
    constexpr std::size_t kMaxHubs = 200;

    for (const auto& hc : scored_hubs) {
        if (selected_hubs.size() >= kMaxHubs) break;
        if (role_cnt[hc.role] >= role_cap[hc.role]) continue;
        if (chosen_val.insert(hc.val).second) {
            selected_hubs.push_back(hc);
            role_cnt[hc.role]++;
        }
    }
    // Fill remaining slots if under kMaxHubs
    for (const auto& hc : scored_hubs) {
        if (selected_hubs.size() >= kMaxHubs) break;
        if (chosen_val.insert(hc.val).second) selected_hubs.push_back(hc);
    }

    // Build final node list: starts (role=0), targets (role=1), hubs (role=2..6)
    std::unordered_map<uint64_t, int> val_to_node;
    auto add_node = [&](uint64_t v, uint8_t role, double prio) -> int {
        auto it = val_to_node.find(v);
        if (it != val_to_node.end()) return it->second;
        int id = static_cast<int>(hg.nodes.size());
        hg.nodes.push_back(HyperNode{id, v, role, prio});
        val_to_node[v] = id;
        return id;
    };
    for (uint64_t s : pz.starts) add_node(s, 0, 0.0);
    for (uint64_t t : T) add_node(t, 1, 100.0);
    for (const auto& hc : selected_hubs) add_node(hc.val, hc.role, hc.score);

    const int nV = static_cast<int>(hg.nodes.size());

    // ==================== 1F. Build Unified Directed Derivation Hyperedges ====================
    std::unordered_set<uint64_t> used_consts;
    auto collect_const = [&](uint64_t c, std::vector<uint64_t>& ks) {
        if (c <= 1 || c > 65536ULL) return;
        if (start_set.count(c)) return;
        // Deduplicate within ks
        for (uint64_t x : ks) if (x == c) return;
        ks.push_back(c);
    };

    // Helper: estimate effective edge score for pruning per-node candidate edges
    auto est_edge_total = [&](const HyperEdge& e) -> double {
        double tot = e.direct_ops;
        for (uint64_t c : e.small_consts) tot += 0.55 * scm.const_cost(c);
        return tot;
    };

    // Pre-index nodes sorted by value for fast scanning
    std::vector<int> all_ids(static_cast<std::size_t>(nV));
    std::iota(all_ids.begin(), all_ids.end(), 0);
    std::sort(all_ids.begin(), all_ids.end(), [&](int a, int b) {
        return hg.nodes[static_cast<std::size_t>(a)].val < hg.nodes[static_cast<std::size_t>(b)].val;
    });

    // Top-36 high-priority nodes (targets + top hubs) for 2-hub affine combinations
    std::vector<int> top_affine_parents;
    for (int id = 0; id < nV; ++id) {
        if (hg.nodes[static_cast<std::size_t>(id)].val >= 128 &&
            (hg.nodes[static_cast<std::size_t>(id)].role == 1 ||
             hg.nodes[static_cast<std::size_t>(id)].priority >= 15.0)) {
            top_affine_parents.push_back(id);
        }
    }
    std::sort(top_affine_parents.begin(), top_affine_parents.end(), [&](int a, int b) {
        return hg.nodes[static_cast<std::size_t>(a)].priority >
               hg.nodes[static_cast<std::size_t>(b)].priority;
    });
    if (top_affine_parents.size() > 36) top_affine_parents.resize(36);

    static constexpr uint64_t exact_divs[] = {
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 22, 24,
        25, 27, 28, 30, 32, 35, 36, 40, 42, 45, 48, 50, 54, 56, 60, 64
    };

    int next_edge_id = 0;
    for (int dst = 0; dst < nV; ++dst) {
        const auto& nd = hg.nodes[static_cast<std::size_t>(dst)];
        if (nd.role == 0) continue;  // starts need no incoming edge
        const uint64_t v = nd.val;
        const bool is_target = (nd.role == 1);

        std::vector<HyperEdge> local_edges;
        local_edges.reserve(64);

        // (0) Guaranteed standalone fallback edge (P = {})
        {
            HyperEdge fb;
            fb.dst = dst;
            fb.kind = EdgeKind::Fallback;
            fb.direct_ops = scm.est_standalone_ops(v);
            local_edges.push_back(std::move(fb));
        }

        // (1) Exact 1-op or shifted product edges: v = u1 * u2 + r (r == 0 or |r| <= 65536)
        //     Check all pairs where u1 <= u2 and u1 in all_ids
        for (int idx_a = 0; idx_a < nV; ++idx_a) {
            int p0 = all_ids[static_cast<std::size_t>(idx_a)];
            if (p0 == dst) continue;
            uint64_t u1 = hg.nodes[static_cast<std::size_t>(p0)].val;
            if (u1 < 2) continue;
            if (static_cast<u128>(u1) * u1 > static_cast<u128>(v) + 65536ULL) break;

            // Exact quotient v / u1
            if ((v % u1) == 0) {
                uint64_t q = v / u1;
                auto it = val_to_node.find(q);
                if (it != val_to_node.end() && it->second != dst) {
                    HyperEdge e;
                    e.dst = dst;
                    e.kind = (nd.role == 5) ? EdgeKind::SmoothProd : EdgeKind::Product;
                    e.p0 = p0;
                    e.p1 = it->second;
                    e.rem = 0;
                    e.direct_ops = 1.0;
                    local_edges.push_back(std::move(e));
                }
            }
            // Near product v = u1 * u2 + r (signed_divmod)
            if (u1 >= 16) {
                auto [q, r] = signed_divmod(v, u1);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= u1 && ar > 0 && ar <= 65536ULL) {
                    auto it = val_to_node.find(q);
                    if (it != val_to_node.end() && it->second != dst) {
                        uint64_t prod = 0;
                        if (safe_mul(u1, q, pz.value_limit, prod)) {
                            HyperEdge e;
                            e.dst = dst;
                            e.kind = EdgeKind::Product;
                            e.p0 = p0;
                            e.p1 = it->second;
                            e.rem = r;
                            e.direct_ops = 2.0;  // u1*u2, then +-ar
                            collect_const(ar, e.small_consts);
                            local_edges.push_back(std::move(e));
                        }
                    }
                }
            }
        }

        // (2) Single-parent Affine edges: v = q * u + r
        for (int p0 = 0; p0 < nV; ++p0) {
            if (p0 == dst) continue;
            const auto& np0 = hg.nodes[static_cast<std::size_t>(p0)];
            uint64_t u = np0.val;
            if (u < 16) continue;
            // Enforce strict upward ordering on hub-to-hub affine edges for near-acyclic MILP
            if (!is_target && np0.role >= 2 && u >= v) continue;
            if (u > v * 2ULL) continue;
            auto [q, r] = signed_divmod(v, u);
            if (q == 0 || q > 65536ULL) continue;
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (ar > 65536ULL) continue;
            if (q == 1 && ar > std::min<uint64_t>(65536ULL, v / 2ULL)) continue;
            if (q > 1 && ar * 4ULL >= u && ar > 4096ULL) continue;
            uint64_t qu = 0;
            if (!safe_mul(q, u, pz.value_limit, qu)) continue;
            HyperEdge e;
            e.dst = dst;
            e.kind = EdgeKind::Affine;
            e.p0 = p0;
            e.coeff_a = q;
            e.rem = r;
            e.direct_ops = (q > 1 ? 1.0 : 0.0) + (ar > 0 ? 1.0 : 0.0);
            if (e.direct_ops < 1.0) continue;
            if (q > 1) collect_const(q, e.small_consts);
            if (ar > 0) collect_const(ar, e.small_consts);
            local_edges.push_back(std::move(e));
        }

        // (3) Single-parent Exact-Division / Rational edges:
        //     v = (p * u + r) / b   OR   v = (p * u) / b + r
        for (int p0 = 0; p0 < nV; ++p0) {
            if (p0 == dst) continue;
            uint64_t u = hg.nodes[static_cast<std::size_t>(p0)].val;
            if (u < 64) continue;
            if (u > v * 64ULL || v > u * 128ULL) continue;
            for (uint64_t b : exact_divs) {
                u128 vb = static_cast<u128>(v) * b;
                if (vb > pz.value_limit) continue;
                uint64_t vb64 = static_cast<uint64_t>(vb);
                auto [p, r] = signed_divmod(vb64, u);
                if (p == 0 || p > 256ULL) continue;
                if (gcd_u64(p, b) != 1) continue;
                uint64_t pu = 0;
                if (!safe_mul(p, u, pz.value_limit, pu)) continue;
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                // Option A: (p * u + r) / b == v
                if (ar <= 65536ULL) {
                    uint64_t num = 0;
                    bool ok_num = (r == 0) ? true :
                                  (r > 0 ? safe_add(pu, ar, pz.value_limit, num)
                                         : safe_sub(pu, ar, pz.value_limit, num));
                    if (ok_num) {
                        HyperEdge e;
                        e.dst = dst;
                        e.kind = EdgeKind::ExactDivPre;
                        e.p0 = p0;
                        e.coeff_a = p;
                        e.coeff_b = b;
                        e.rem = r;
                        e.direct_ops = (p > 1 ? 1.0 : 0.0) + (ar > 0 ? 1.0 : 0.0) + 1.0;
                        if (p > 1) collect_const(p, e.small_consts);
                        collect_const(b, e.small_consts);
                        if (ar > 0) collect_const(ar, e.small_consts);
                        local_edges.push_back(std::move(e));
                    }
                }
                // Option B: (p * u) / b + r2 == v  when b | pu
                if ((pu % b) == 0) {
                    uint64_t qv = pu / b;
                    int64_t r2 = static_cast<int64_t>(v) - static_cast<int64_t>(qv);
                    uint64_t ar2 = static_cast<uint64_t>(r2 < 0 ? -r2 : r2);
                    if (ar2 <= 65536ULL) {
                        HyperEdge e;
                        e.dst = dst;
                        e.kind = EdgeKind::ExactDivPost;
                        e.p0 = p0;
                        e.coeff_a = p;
                        e.coeff_b = b;
                        e.rem = r2;
                        e.direct_ops = (p > 1 ? 1.0 : 0.0) + 1.0 + (ar2 > 0 ? 1.0 : 0.0);
                        if (p > 1) collect_const(p, e.small_consts);
                        collect_const(b, e.small_consts);
                        if (ar2 > 0) collect_const(ar2, e.small_consts);
                        local_edges.push_back(std::move(e));
                    }
                }
            }
        }

        // (4) 2-Hub Linear / Affine Combinations: v = a * u1 +- b * u2 +- r
        //     Direct sum/diff (a=1, b=1) for all nodes + small (a, b) <= 8 for targets!
        const int nP = static_cast<int>(top_affine_parents.size());
        for (int ia = 0; ia < nP; ++ia) {
            int p0 = top_affine_parents[static_cast<std::size_t>(ia)];
            if (p0 == dst) continue;
            uint64_t u1 = hg.nodes[static_cast<std::size_t>(p0)].val;
            for (int ib = ia + 1; ib < nP; ++ib) {
                int p1 = top_affine_parents[static_cast<std::size_t>(ib)];
                if (p1 == dst) continue;
                uint64_t u2 = hg.nodes[static_cast<std::size_t>(p1)].val;

                // Always test a=1, b=1: u1 + u2, |u1 - u2|
                uint64_t s = 0;
                if (safe_add(u1, u2, pz.value_limit, s)) {
                    uint64_t ar = abs_diff_u64(v, s);
                    if (ar <= 8192ULL) {
                        HyperEdge e;
                        e.dst = dst;
                        e.kind = EdgeKind::LinComb;
                        e.p0 = p0;
                        e.p1 = p1;
                        e.coeff_a = 1;
                        e.coeff_b = 1;
                        e.sign_b = 1;
                        e.rem = static_cast<int64_t>(v) - static_cast<int64_t>(s);
                        e.direct_ops = 1.0 + (ar > 0 ? 1.0 : 0.0);
                        if (ar > 0) collect_const(ar, e.small_consts);
                        local_edges.push_back(std::move(e));
                        hg.two_hub_edges++;
                    }
                }
                if (u1 != u2) {
                    int hi_id = (u1 > u2) ? p0 : p1;
                    int lo_id = (u1 > u2) ? p1 : p0;
                    uint64_t df = abs_diff_u64(u1, u2);
                    uint64_t ar = abs_diff_u64(v, df);
                    if (ar <= 8192ULL) {
                        HyperEdge e;
                        e.dst = dst;
                        e.kind = EdgeKind::LinComb;
                        e.p0 = hi_id;
                        e.p1 = lo_id;
                        e.coeff_a = 1;
                        e.coeff_b = 1;
                        e.sign_b = -1;
                        e.rem = static_cast<int64_t>(v) - static_cast<int64_t>(df);
                        e.direct_ops = 1.0 + (ar > 0 ? 1.0 : 0.0);
                        if (ar > 0) collect_const(ar, e.small_consts);
                        local_edges.push_back(std::move(e));
                        hg.two_hub_edges++;
                    }
                }

                // For targets: test small 2-hub affine combinations v = a * u1 +- b * u2 + r (1<=a<=8)
                if (is_target && u2 >= 256 && u1 >= 256) {
                    int max_a = 8;
                    for (int a = 1; a <= max_a; ++a) {
                        uint64_t au1 = 0;
                        if (!safe_mul(static_cast<uint64_t>(a), u1, pz.value_limit, au1)) break;
                        // Case +: v ~= au1 + b * u2
                        if (v > au1) {
                            uint64_t rem_t = v - au1;
                            auto [b, r] = signed_divmod(rem_t, u2);
                            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                            if (b >= 1 && b <= 16 && (a > 1 || b > 1) && ar <= 2048ULL) {
                                uint64_t bu2 = 0, comb = 0;
                                if (safe_mul(b, u2, pz.value_limit, bu2) &&
                                    safe_add(au1, bu2, pz.value_limit, comb)) {
                                    HyperEdge e;
                                    e.dst = dst;
                                    e.kind = EdgeKind::LinComb;
                                    e.p0 = p0;
                                    e.p1 = p1;
                                    e.coeff_a = static_cast<uint64_t>(a);
                                    e.coeff_b = b;
                                    e.sign_b = 1;
                                    e.rem = static_cast<int64_t>(v) - static_cast<int64_t>(comb);
                                    e.direct_ops = (a > 1 ? 1.0 : 0.0) + (b > 1 ? 1.0 : 0.0) +
                                                   1.0 + (ar > 0 ? 1.0 : 0.0);
                                    if (a > 1) collect_const(static_cast<uint64_t>(a), e.small_consts);
                                    if (b > 1) collect_const(b, e.small_consts);
                                    if (ar > 0) collect_const(ar, e.small_consts);
                                    local_edges.push_back(std::move(e));
                                    hg.two_hub_edges++;
                                }
                            }
                        } else if (au1 > v) {
                            // Case -: v ~= au1 - b * u2
                            uint64_t rem_t = au1 - v;
                            auto [b, r] = signed_divmod(rem_t, u2);
                            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                            if (b >= 1 && b <= 16 && (a > 1 || b > 1) && ar <= 2048ULL) {
                                uint64_t bu2 = 0, comb = 0;
                                if (safe_mul(b, u2, pz.value_limit, bu2) &&
                                    safe_sub(au1, bu2, pz.value_limit, comb)) {
                                    HyperEdge e;
                                    e.dst = dst;
                                    e.kind = EdgeKind::LinComb;
                                    e.p0 = p0;
                                    e.p1 = p1;
                                    e.coeff_a = static_cast<uint64_t>(a);
                                    e.coeff_b = b;
                                    e.sign_b = -1;
                                    e.rem = static_cast<int64_t>(v) - static_cast<int64_t>(comb);
                                    e.direct_ops = (a > 1 ? 1.0 : 0.0) + (b > 1 ? 1.0 : 0.0) +
                                                   1.0 + (ar > 0 ? 1.0 : 0.0);
                                    if (a > 1) collect_const(static_cast<uint64_t>(a), e.small_consts);
                                    if (b > 1) collect_const(b, e.small_consts);
                                    if (ar > 0) collect_const(ar, e.small_consts);
                                    local_edges.push_back(std::move(e));
                                    hg.two_hub_edges++;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Prune local_edges keeping:
        //   - Always the Fallback edge
        //   - Up to max_keep best edges with diversity across parent p0 and EdgeKind
        const std::size_t max_keep = is_target ? 24 : 12;
        HyperEdge fb_edge = local_edges[0];
        std::vector<HyperEdge> non_fb(local_edges.begin() + 1, local_edges.end());
        std::sort(non_fb.begin(), non_fb.end(), [&](const HyperEdge& a, const HyperEdge& b) {
            return est_edge_total(a) < est_edge_total(b);
        });

        std::vector<HyperEdge> kept;
        kept.reserve(max_keep + 1);
        fb_edge.id = next_edge_id++;
        kept.push_back(std::move(fb_edge));

        std::unordered_map<uint64_t, int> parent_key_cnt;
        for (auto& e : non_fb) {
            if (kept.size() >= max_keep + 1) break;
            // Skip clearly dominated edges worse than fallback + 2
            if (est_edge_total(e) > kept[0].direct_ops + 2.0) continue;
            uint64_t pkey = (static_cast<uint64_t>(e.p0 + 1) << 20) ^
                            (static_cast<uint64_t>(e.p1 + 1) << 4) ^
                            static_cast<uint64_t>(e.kind);
            if (parent_key_cnt[pkey] >= 2) continue;
            parent_key_cnt[pkey]++;
            e.id = next_edge_id++;
            for (uint64_t c : e.small_consts) used_consts.insert(c);
            kept.push_back(std::move(e));
        }

        for (auto& e : kept) hg.edges.push_back(std::move(e));
    }

    // Export sorted constant cost pool
    std::vector<uint64_t> cvec(used_consts.begin(), used_consts.end());
    std::sort(cvec.begin(), cvec.end());
    hg.const_costs.reserve(cvec.size());
    for (uint64_t c : cvec) {
        hg.const_costs.push_back({c, scm.const_cost(c)});
    }

    return hg;
}

// Serialize vector of PuzzleHypergraph to compact JSON for Stage 2 HiGHS MILP
inline void write_hypergraphs_json(
    const std::string& path,
    const std::vector<PuzzleHypergraph>& hgs) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot write hypergraphs JSON: " + path);
    ofs << "{\n  \"puzzles\": [\n";
    for (std::size_t pi = 0; pi < hgs.size(); ++pi) {
        const auto& hg = hgs[pi];
        ofs << "    {\n";
        ofs << "      \"id\": \"" << json_escape(hg.id) << "\",\n";
        ofs << "      \"value_limit\": " << hg.value_limit << ",\n";
        ofs << "      \"registers\": " << hg.registers << ",\n";
        ofs << "      \"stats\": {"
            << "\"rat_pairs\": " << hg.rat_pairs_found
            << ", \"smooth_hubs\": " << hg.smooth_hubs_found
            << ", \"atom_hubs\": " << hg.atom_hubs_found
            << ", \"deg2_monomials\": " << hg.deg2_monomials
            << ", \"deg3_monomials\": " << hg.deg3_monomials
            << ", \"two_hub_edges\": " << hg.two_hub_edges
            << ", \"n_nodes\": " << hg.nodes.size()
            << ", \"n_edges\": " << hg.edges.size()
            << ", \"n_consts\": " << hg.const_costs.size()
            << "},\n";

        ofs << "      \"nodes\": [";
        for (std::size_t i = 0; i < hg.nodes.size(); ++i) {
            if (i > 0) ofs << ",";
            const auto& n = hg.nodes[i];
            ofs << "[" << n.id << "," << n.val << "," << static_cast<int>(n.role) << "]";
        }
        ofs << "],\n";

        ofs << "      \"consts\": [";
        for (std::size_t i = 0; i < hg.const_costs.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << "[" << hg.const_costs[i].first << ","
                << std::fixed << std::setprecision(3) << hg.const_costs[i].second << "]";
        }
        ofs << "],\n";

        // Compact edge tuple: [id, dst, kind, p0, p1, coeff_a, coeff_b, sign_b, rem, direct_ops, [consts...]]
        ofs << "      \"edges\": [";
        for (std::size_t i = 0; i < hg.edges.size(); ++i) {
            if (i > 0) ofs << ",";
            const auto& e = hg.edges[i];
            ofs << "[" << e.id << "," << e.dst << "," << static_cast<int>(e.kind) << ","
                << e.p0 << "," << e.p1 << "," << e.coeff_a << "," << e.coeff_b << ","
                << static_cast<int>(e.sign_b) << "," << e.rem << ","
                << std::fixed << std::setprecision(3) << e.direct_ops << ",[";
            for (std::size_t k = 0; k < e.small_consts.size(); ++k) {
                if (k > 0) ofs << ",";
                ofs << e.small_consts[k];
            }
            ofs << "]]";
        }
        ofs << "]\n";
        ofs << "    }" << (pi + 1 < hgs.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
}

}  // namespace sd2
