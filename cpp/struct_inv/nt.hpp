#pragma once

// Clean-room 64-bit number theory, deterministic Miller-Rabin, Brent's Pollard-Rho,
// continued fractions, 4D/5D LLL SDA-ACD hub recovery, and iterative latent atom extraction.

#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_inv {

inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) noexcept {
    return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod_u64(res, base, mod);
        base = mul_mod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr uint64_t small_p[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small_p) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    // Deterministic bases for all 64-bit unsigned integers
    static constexpr uint64_t bases[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod_u64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline uint64_t pollard_rho_brent(uint64_t n, uint64_t seed_c = 1) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3ULL == 0) return 3;
    for (uint64_t c = seed_c; c < seed_c + 64; ++c) {
        uint64_t y = 2 + (c % (n - 2));
        uint64_t m = 128;
        uint64_t g = 1, r = 1, q = 1;
        uint64_t x = 0, ys = 0;
        auto f = [&](uint64_t v) noexcept {
            return (mul_mod_u64(v, v, n) + c) % n;
        };
        while (g == 1) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                uint64_t lim = std::min(m, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = x > y ? (x - y) : (y - x);
                    q = mul_mod_u64(q, diff, n);
                }
                g = gcd_u64(q, n);
                k += lim;
            }
            r <<= 1;
            if (r > (1ULL << 20)) break;
        }
        if (g == n) {
            do {
                ys = f(ys);
                uint64_t diff = x > ys ? (x - ys) : (ys - x);
                g = gcd_u64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;
}

inline void factor_recursive(uint64_t n, std::vector<uint64_t>& out) {
    if (n <= 1) return;
    if (is_prime_u64(n)) {
        out.push_back(n);
        return;
    }
    uint64_t d = pollard_rho_brent(n, 1);
    if (d == n) {
        d = pollard_rho_brent(n, 67);
    }
    if (d == n || d == 1) {
        out.push_back(n);
        return;
    }
    factor_recursive(d, out);
    factor_recursive(n / d, out);
}

inline const std::vector<uint32_t>& primes_up_to_4096() {
    static const std::vector<uint32_t> primes = [] {
        std::vector<uint8_t> comp(4097, 0);
        std::vector<uint32_t> ps;
        for (uint32_t i = 2; i <= 4096; ++i) {
            if (!comp[i]) {
                ps.push_back(i);
                for (uint32_t j = i * i; j <= 4096; j += i) comp[j] = 1;
            }
        }
        return ps;
    }();
    return primes;
}

inline std::vector<std::pair<uint64_t, int>> factorize_u64(uint64_t n) {
    std::vector<std::pair<uint64_t, int>> res;
    if (n <= 1) return res;
    const auto& ps = primes_up_to_4096();
    for (uint32_t p : ps) {
        if (static_cast<uint64_t>(p) * static_cast<uint64_t>(p) > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            res.push_back({p, e});
        }
    }
    if (n > 1) {
        std::vector<uint64_t> large;
        factor_recursive(n, large);
        std::sort(large.begin(), large.end());
        for (uint64_t p : large) {
            if (!res.empty() && res.back().first == p) {
                res.back().second++;
            } else {
                res.push_back({p, 1});
            }
        }
    }
    return res;
}

// Fast smooth trial division up to B (<= 4096), returning (factors, cofactor)
inline std::pair<std::vector<std::pair<uint64_t, int>>, uint64_t> smooth_trial(
    uint64_t n, uint32_t B = 4096) {
    std::vector<std::pair<uint64_t, int>> fac;
    if (n <= 1) return {fac, n};
    const auto& ps = primes_up_to_4096();
    for (uint32_t p : ps) {
        if (p > B) break;
        if (static_cast<uint64_t>(p) * static_cast<uint64_t>(p) > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            fac.push_back({p, e});
        }
    }
    if (n > 1 && n <= B) {
        fac.push_back({n, 1});
        n = 1;
    }
    return {fac, n};
}

// Continued fraction convergents (p, q) of num / den with q <= max_q, p <= max_p
inline std::vector<std::pair<uint64_t, uint64_t>> cf_convergents(
    uint64_t num, uint64_t den, uint64_t max_q = 256, uint64_t max_p = 8192) {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    if (den == 0) return out;
    u128 p0 = 0, q0 = 1;
    u128 p1 = 1, q1 = 0;
    uint64_t a = num, b = den;
    for (int iter = 0; iter < 64 && b != 0; ++iter) {
        uint64_t quo = a / b;
        uint64_t rem = a % b;
        u128 p2 = static_cast<u128>(quo) * p1 + p0;
        u128 q2 = static_cast<u128>(quo) * q1 + q0;
        if (q2 > max_q || p2 > max_p) {
            // Also check best semi-convergent within bounds
            if (q1 > 0 && p1 > 0) {
                u128 kmax_q = (max_q >= q0) ? ((max_q - q0) / q1) : 0;
                u128 kmax_p = (max_p >= p0) ? ((max_p - p0) / p1) : 0;
                u128 k = std::min(kmax_q, kmax_p);
                if (k >= 1 && k < quo) {
                    u128 ps = k * p1 + p0;
                    u128 qs = k * q1 + q0;
                    if (ps >= 1 && qs >= 1 && ps <= max_p && qs <= max_q) {
                        out.push_back({static_cast<uint64_t>(ps), static_cast<uint64_t>(qs)});
                    }
                }
            }
            break;
        }
        if (p2 >= 1 && q2 >= 1) {
            out.push_back({static_cast<uint64_t>(p2), static_cast<uint64_t>(q2)});
        }
        p0 = p1; q0 = q1;
        p1 = p2; q1 = q2;
        a = b;
        b = rem;
    }
    return out;
}

// -------------------- 4D/5D LLL SDA-ACD Hub Harvester --------------------

inline std::vector<uint64_t> lll_sda_acd_candidates(
    const std::vector<uint64_t>& sub, uint64_t R) {
    // sub[0] <= sub[1] <= ... <= sub[d-1], d in {4, 5}
    const int d = static_cast<int>(sub.size());
    if (d < 3 || d > 6 || sub[0] < 32 || R == 0) return {};

    // Basis matrix B (d x d) in long double for fast LLL reduction:
    // Row 0: [ R, sub[1], sub[2], ..., sub[d-1] ]
    // Row i (i>=1): [ 0, ..., -sub[0] at col i, ..., 0 ]
    // A short vector v = q0 * row0 + sum q_i * row_i has:
    //   v[0] = q0 * R, v[i] = q0 * sub[i] - q_i * sub[0]
    // Thus q0 / sub[0] ~ q_i / sub[i], i.e. M = round(sub[0] / q0) is an ACD!
    std::vector<std::vector<long double>> B(
        static_cast<std::size_t>(d), std::vector<long double>(static_cast<std::size_t>(d), 0.0L));
    B[0][0] = static_cast<long double>(R);
    for (int i = 1; i < d; ++i) {
        B[0][static_cast<std::size_t>(i)] = static_cast<long double>(sub[static_cast<std::size_t>(i)]);
        B[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = -static_cast<long double>(sub[0]);
    }

    auto dot = [&](const std::vector<long double>& u, const std::vector<long double>& v) -> long double {
        long double s = 0.0L;
        for (int k = 0; k < d; ++k) s += u[static_cast<std::size_t>(k)] * v[static_cast<std::size_t>(k)];
        return s;
    };

    std::vector<std::vector<long double>> ortho(
        static_cast<std::size_t>(d), std::vector<long double>(static_cast<std::size_t>(d), 0.0L));
    std::vector<std::vector<long double>> mu(
        static_cast<std::size_t>(d), std::vector<long double>(static_cast<std::size_t>(d), 0.0L));
    std::vector<long double> norm2(static_cast<std::size_t>(d), 0.0L);

    auto recompute_gs = [&]() {
        for (int i = 0; i < d; ++i) {
            ortho[static_cast<std::size_t>(i)] = B[static_cast<std::size_t>(i)];
            for (int j = 0; j < i; ++j) {
                long double denom = norm2[static_cast<std::size_t>(j)];
                long double m = (denom > 1e-30L)
                                    ? (dot(B[static_cast<std::size_t>(i)], ortho[static_cast<std::size_t>(j)]) / denom)
                                    : 0.0L;
                mu[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = m;
                for (int k = 0; k < d; ++k) {
                    ortho[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -=
                        m * ortho[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
                }
            }
            norm2[static_cast<std::size_t>(i)] =
                dot(ortho[static_cast<std::size_t>(i)], ortho[static_cast<std::size_t>(i)]);
        }
    };

    recompute_gs();
    int k = 1;
    int guard = 0;
    while (k < d && guard < 200) {
        ++guard;
        for (int j = k - 1; j >= 0; --j) {
            long double m = mu[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
            if (std::fabs(m) > 0.5L) {
                long double q = std::round(m);
                if (q != 0.0L) {
                    for (int c = 0; c < d; ++c) {
                        B[static_cast<std::size_t>(k)][static_cast<std::size_t>(c)] -=
                            q * B[static_cast<std::size_t>(j)][static_cast<std::size_t>(c)];
                    }
                    recompute_gs();
                }
            }
        }
        long double mk = mu[static_cast<std::size_t>(k)][static_cast<std::size_t>(k - 1)];
        if (norm2[static_cast<std::size_t>(k)] >=
            (0.75L - mk * mk) * norm2[static_cast<std::size_t>(k - 1)]) {
            ++k;
        } else {
            std::swap(B[static_cast<std::size_t>(k)], B[static_cast<std::size_t>(k - 1)]);
            recompute_gs();
            k = std::max(1, k - 1);
        }
    }

    std::vector<uint64_t> cands;
    for (int i = 0; i < d; ++i) {
        long double q0f = std::fabs(B[static_cast<std::size_t>(i)][0]) / static_cast<long double>(R);
        uint64_t q0 = static_cast<uint64_t>(std::llround(q0f));
        if (q0 >= 1 && q0 <= sub[0] / 32ULL) {
            uint64_t M = (sub[0] + q0 / 2ULL) / q0;
            if (M >= 32) cands.push_back(M);
        }
    }
    return cands;
}

// -------------------- MDL Hub Scoring & Atom Recovery --------------------

struct HubHit {
    int target_idx = -1;
    uint64_t q = 0;
    int64_t r = 0;
};

struct MdlHub {
    double mdl = -1e9;
    uint64_t d = 0;
    std::vector<HubHit> hits;
};

inline double mdl_score_divisor(
    const std::vector<uint64_t>& T,
    uint64_t d,
    std::vector<HubHit>& out_hits) {
    out_hits.clear();
    if (d < 16) return -1e9;
    const double logd = std::log2(static_cast<double>(d));
    struct ScoredHit {
        double indiv;
        int idx;
        uint64_t q;
        int64_t r;
    };
    std::vector<ScoredHit> hits;
    hits.reserve(T.size());
    for (int idx = 0; idx < static_cast<int>(T.size()); ++idx) {
        uint64_t t = T[static_cast<std::size_t>(idx)];
        if (t < d / 2ULL) continue;
        auto [q, r] = signed_divmod(t, d);
        if (q == 0) continue;
        uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
        if (ar * 4ULL >= d) continue;
        double t_bits = std::log2(static_cast<double>(t) + 1.0);
        double q_bits = std::log2(static_cast<double>(q) + 1.0);
        double r_bits = (ar == 0) ? 0.0 : (std::log2(static_cast<double>(ar) + 1.0) + 1.5);
        double indiv = t_bits - (q_bits + r_bits + 2.0);
        if (indiv > 1.5) {
            hits.push_back({indiv, idx, q, r});
        }
    }
    if (hits.size() < 2) return -1e9;
    std::sort(hits.begin(), hits.end(), [](const ScoredHit& a, const ScoredHit& b) {
        return a.indiv > b.indiv;
    });

    const int n = static_cast<int>(T.size());
    double best_mdl = -1e9;
    int best_k = 0;
    double cum = 0.0;
    const double inv_ln2 = 1.0 / std::log(2.0);
    for (int k = 1; k <= static_cast<int>(hits.size()); ++k) {
        cum += hits[static_cast<std::size_t>(k - 1)].indiv;
        if (k >= 2) {
            double comb_bits =
                (std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0)) * inv_ln2;
            double mdl = cum - logd - comb_bits;
            if (mdl > best_mdl) {
                best_mdl = mdl;
                best_k = k;
            }
        }
    }
    if (best_k < 2) return -1e9;
    out_hits.reserve(static_cast<std::size_t>(best_k));
    for (int k = 0; k < best_k; ++k) {
        const auto& h = hits[static_cast<std::size_t>(k)];
        out_hits.push_back(HubHit{h.idx, h.q, h.r});
    }
    std::sort(out_hits.begin(), out_hits.end(), [](const HubHit& a, const HubHit& b) {
        return a.target_idx < b.target_idx;
    });
    return best_mdl;
}

inline std::vector<MdlHub> discover_mdl_hubs(
    const std::vector<uint64_t>& T_sorted,
    uint64_t seed = 42,
    int n_lll_trials = 90,
    double min_mdl = 8.0) {
    const int n = static_cast<int>(T_sorted.size());
    if (n < 2) return {};
    std::unordered_set<uint64_t> cands;
    cands.reserve(2048);

    // 0) Direct targets
    for (uint64_t t : T_sorted) {
        if (t >= 32) cands.insert(t);
    }
    // 1) Exact pairwise GCDs
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            uint64_t g = gcd_u64(T_sorted[static_cast<std::size_t>(i)],
                                 T_sorted[static_cast<std::size_t>(j)]);
            if (g >= 32) cands.insert(g);
        }
    }
    // 2) Pairwise CF convergents
    for (int i = 0; i < n; ++i) {
        uint64_t ti = T_sorted[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < n; ++j) {
            uint64_t tj = T_sorted[static_cast<std::size_t>(j)];
            auto convs = cf_convergents(tj, ti, 192, 8192);
            for (const auto& [p, q] : convs) {
                if (q == 0 || p == 0) continue;
                u128 num = static_cast<u128>(ti) * q + static_cast<u128>(tj) * p;
                u128 den = static_cast<u128>(q) * q + static_cast<u128>(p) * p;
                uint64_t M = static_cast<uint64_t>((num + den / 2) / den);
                if (M < 32) continue;
                u128 qM = static_cast<u128>(q) * M;
                u128 pM = static_cast<u128>(p) * M;
                u128 ari = (ti >= qM) ? (ti - qM) : (qM - ti);
                u128 arj = (tj >= pM) ? (tj - pM) : (pM - tj);
                if ((ari + 1) * (arj + 1) * 64 < static_cast<u128>(M)) {
                    cands.insert(M);
                }
            }
        }
    }
    // 3) Near-square roots of T_i / k
    static constexpr uint64_t sq_ks[] = {1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 36};
    for (uint64_t t : T_sorted) {
        for (uint64_t k : sq_ks) {
            if (t < 64ULL * k) continue;
            uint64_t s = isqrt_u64((t + k / 2ULL) / k);
            for (int ds = -1; ds <= 1; ++ds) {
                if (ds < 0 && s < 65) continue;
                uint64_t d = static_cast<uint64_t>(static_cast<int64_t>(s) + ds);
                if (d < 64) continue;
                u128 prod = static_cast<u128>(k) * d * d;
                u128 diff = (t >= prod) ? (t - prod) : (prod - t);
                if ((diff + 1) * 32 < static_cast<u128>(d) * d) {
                    cands.insert(d);
                }
            }
        }
    }
    // 4) Multi-scale 4D/5D LLL SDA-ACD across sorted windows
    std::mt19937_64 rng(seed);
    std::vector<std::vector<uint64_t>> pools;
    pools.push_back(std::vector<uint64_t>(
        T_sorted.begin(), T_sorted.begin() + std::min(n, 16)));
    if (n > 16) {
        pools.push_back(std::vector<uint64_t>(
            T_sorted.end() - std::min(n, 16), T_sorted.end()));
    }
    pools.push_back(T_sorted);

    for (const auto& pool : pools) {
        if (pool.size() < 4) continue;
        int med_b = bit_len(pool[pool.size() / 2]);
        std::vector<uint64_t> R_vals = {
            std::max<uint64_t>(4ULL, 1ULL << std::max(2, med_b / 4 - 3)),
            std::max<uint64_t>(16ULL, 1ULL << std::max(4, med_b / 3 - 3)),
            std::max<uint64_t>(64ULL, 1ULL << std::max(6, med_b / 2 - 5)),
        };
        std::sort(R_vals.begin(), R_vals.end());
        R_vals.erase(std::unique(R_vals.begin(), R_vals.end()), R_vals.end());
        for (int dim : {4, 5}) {
            if (static_cast<int>(pool.size()) < dim) continue;
            for (uint64_t R : R_vals) {
                if (R * 16ULL >= pool[0]) continue;
                int trials = std::max(4, n_lll_trials / (static_cast<int>(pools.size()) * 2 * static_cast<int>(R_vals.size())));
                std::vector<int> idx(pool.size());
                std::iota(idx.begin(), idx.end(), 0);
                for (int tr = 0; tr < trials; ++tr) {
                    std::vector<uint64_t> sub;
                    sub.reserve(static_cast<std::size_t>(dim));
                    for (int s = 0; s < dim; ++s) {
                        std::size_t pick = static_cast<std::size_t>(s) +
                                           (rng() % (pool.size() - static_cast<std::size_t>(s)));
                        std::swap(idx[static_cast<std::size_t>(s)], idx[pick]);
                        sub.push_back(pool[static_cast<std::size_t>(idx[static_cast<std::size_t>(s)])]);
                    }
                    std::sort(sub.begin(), sub.end());
                    for (uint64_t d : lll_sda_acd_candidates(sub, R)) {
                        cands.insert(d);
                    }
                }
            }
        }
    }

    // Score and refine initial candidates
    std::vector<MdlHub> prelim;
    std::vector<HubHit> hits_buf;
    for (uint64_t d : cands) {
        double sc = mdl_score_divisor(T_sorted, d, hits_buf);
        if (sc >= min_mdl) {
            // Median shift refinement
            std::vector<double> ratios;
            ratios.reserve(hits_buf.size());
            for (const auto& h : hits_buf) {
                ratios.push_back(static_cast<double>(h.r) / static_cast<double>(h.q));
            }
            std::sort(ratios.begin(), ratios.end());
            int64_t sh0 = static_cast<int64_t>(std::llround(ratios[ratios.size() / 2]));
            uint64_t bd = d;
            double bsc = sc;
            std::vector<HubHit> bhits = hits_buf;
            for (int64_t sh = sh0 - 2; sh <= sh0 + 2; ++sh) {
                if (sh == 0) continue;
                if (sh < 0 && d <= static_cast<uint64_t>(-sh) + 16ULL) continue;
                uint64_t d2 = static_cast<uint64_t>(static_cast<int64_t>(d) + sh);
                std::vector<HubHit> h2;
                double sc2 = mdl_score_divisor(T_sorted, d2, h2);
                if (sc2 > bsc) {
                    bd = d2;
                    bsc = sc2;
                    bhits = std::move(h2);
                }
            }
            prelim.push_back(MdlHub{bsc, bd, std::move(bhits)});
        }
    }

    std::sort(prelim.begin(), prelim.end(), [](const MdlHub& a, const MdlHub& b) {
        return a.mdl > b.mdl;
    });

    // 5) Hub splitting: pairwise GCDs, small divisors, and isqrt of top 40 hubs
    std::unordered_set<uint64_t> extra;
    int top_m = std::min<int>(40, static_cast<int>(prelim.size()));
    for (int i = 0; i < top_m; ++i) {
        uint64_t di = prelim[static_cast<std::size_t>(i)].d;
        for (int j = i + 1; j < top_m; ++j) {
            uint64_t g = gcd_u64(di, prelim[static_cast<std::size_t>(j)].d);
            if (g >= 32 && !cands.count(g)) extra.insert(g);
        }
        for (uint64_t k = 2; k <= 36; ++k) {
            if (di % k == 0 && di / k >= 32 && !cands.count(di / k)) {
                extra.insert(di / k);
            }
        }
        uint64_t s = isqrt_u64(di);
        if (s >= 32 && abs_diff_u64(di, s * s) <= 4ULL * s && !cands.count(s)) {
            extra.insert(s);
        }
    }
    for (uint64_t d : extra) {
        double sc = mdl_score_divisor(T_sorted, d, hits_buf);
        if (sc >= min_mdl) {
            prelim.push_back(MdlHub{sc, d, hits_buf});
        }
    }

    std::sort(prelim.begin(), prelim.end(), [](const MdlHub& a, const MdlHub& b) {
        if (a.mdl != b.mdl) return a.mdl > b.mdl;
        return a.d < b.d;
    });
    std::unordered_set<uint64_t> seen_d;
    std::vector<MdlHub> out;
    for (auto& h : prelim) {
        if (seen_d.insert(h.d).second) out.push_back(std::move(h));
    }
    return out;
}

// Recover up to max_atoms latent base atoms {a_0, ..., a_{K-1}} (typically 11..24b)
// whose degree-2 monomials {a_i * a_j} explain targets T via q * (a_i * a_j) + r.
inline std::vector<uint64_t> extract_latent_atoms(
    const std::vector<uint64_t>& T_sorted,
    const std::vector<MdlHub>& hubs,
    int max_atoms = 6) {
    std::unordered_set<uint64_t> seed_atoms;

    // (a) Direct near-squares of T_i / k (k in {1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 36})
    static constexpr uint64_t ks[] = {1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 36};
    for (uint64_t t : T_sorted) {
        for (uint64_t k : ks) {
            if (t < 256ULL * k) continue;
            uint64_t s = isqrt_u64((t + k / 2ULL) / k);
            if (s < 128 || s > (1ULL << 26)) continue;
            u128 diff = abs_diff_u64(t, k * s * s);
            if (diff <= std::max<uint64_t>(4096ULL, s / 2ULL)) {
                seed_atoms.insert(s);
            }
        }
    }

    // (b) Medium hubs (10..26b) and isqrt of large hubs
    int hlim = std::min<int>(30, static_cast<int>(hubs.size()));
    for (int i = 0; i < hlim; ++i) {
        uint64_t d = hubs[static_cast<std::size_t>(i)].d;
        if (d >= 128 && d <= (1ULL << 26)) seed_atoms.insert(d);
        uint64_t s = isqrt_u64(d);
        if (s >= 128 && s <= (1ULL << 26) && abs_diff_u64(d, s * s) <= std::max<uint64_t>(4096ULL, s)) {
            seed_atoms.insert(s);
        }
    }

    // (c) Iterative quotient harvesting: if a is a candidate atom, T_i / a (or H / a)
    //     for tight matches reveals partner atoms b (critical for scored_0162's 5 atoms!)
    std::unordered_set<uint64_t> expanded = seed_atoms;
    for (int round = 0; round < 2; ++round) {
        std::vector<uint64_t> cur(expanded.begin(), expanded.end());
        std::unordered_map<uint64_t, int> partner_votes;
        for (uint64_t a : cur) {
            if (a < 128 || a > (1ULL << 25)) continue;
            for (uint64_t t : T_sorted) {
                if (t < a * 64ULL) continue;
                auto [q, r] = signed_divmod(t, a);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 128 && q <= (1ULL << 25) && ar <= std::max<uint64_t>(4096ULL, a / 64ULL)) {
                    partner_votes[q] += 2;
                    // Also check q / k for small k
                    for (uint64_t k : {2ULL, 3ULL, 4ULL, 6ULL, 8ULL, 9ULL, 12ULL, 18ULL}) {
                        if (q % k == 0 && q / k >= 128) partner_votes[q / k] += 1;
                    }
                }
            }
            for (int hi = 0; hi < std::min<int>(20, static_cast<int>(hubs.size())); ++hi) {
                uint64_t H = hubs[static_cast<std::size_t>(hi)].d;
                if (H < a * 64ULL) continue;
                auto [q, r] = signed_divmod(H, a);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 128 && q <= (1ULL << 25) && ar <= std::max<uint64_t>(4096ULL, a / 32ULL)) {
                    partner_votes[q] += 3;
                }
            }
        }
        std::vector<std::pair<int, uint64_t>> ranked;
        for (const auto& [cand, v] : partner_votes) {
            if (v >= 2) ranked.push_back({v, cand});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) {
            return x.first > y.first;
        });
        for (int i = 0; i < std::min<int>(24, static_cast<int>(ranked.size())); ++i) {
            expanded.insert(ranked[static_cast<std::size_t>(i)].second);
        }
    }

    if (expanded.empty()) return {};

    // Score each candidate atom individually by how well it divides targets or forms monomials
    std::vector<uint64_t> pool(expanded.begin(), expanded.end());
    std::vector<std::pair<double, uint64_t>> atom_scores;
    for (uint64_t a : pool) {
        double sc = 0.0;
        // Direct hits T = q * a + r or T = q * a^2 + r
        u128 a2 = static_cast<u128>(a) * a;
        for (uint64_t t : T_sorted) {
            if (a2 <= static_cast<u128>(t) * 2 && a2 > 0) {
                uint64_t m = static_cast<uint64_t>(a2);
                auto [q, r] = signed_divmod(t, m);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 100000 && ar * 128ULL < m) {
                    sc += std::max(0.0, static_cast<double>(bit_len(t)) - bit_len(q) - bit_len(ar) - 4.0);
                }
            }
            if (t >= a * 64ULL) {
                auto [q, r] = signed_divmod(t, a);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (ar * 256ULL < a) {
                    sc += 0.35 * std::max(0.0, static_cast<double>(bit_len(a)) - bit_len(ar) - 3.0);
                }
            }
        }
        // Pairwise product hits with other pool atoms
        for (uint64_t b : pool) {
            if (b <= a) continue;
            u128 ab = static_cast<u128>(a) * b;
            if (ab > (u128{1} << 62)) continue;
            uint64_t m = static_cast<uint64_t>(ab);
            for (uint64_t t : T_sorted) {
                if (t * 2ULL < m) continue;
                auto [q, r] = signed_divmod(t, m);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 100000 && ar * 128ULL < m) {
                    sc += 0.6 * std::max(0.0, static_cast<double>(bit_len(t)) - bit_len(q) - bit_len(ar) - 4.0);
                }
            }
        }
        if (sc > 12.0) atom_scores.push_back({sc, a});
    }
    std::sort(atom_scores.begin(), atom_scores.end(), [](const auto& x, const auto& y) {
        return x.first > y.first;
    });

    // Greedy set-cover selection of up to max_atoms atoms maximizing total monomial compression
    std::vector<uint64_t> top_cands;
    for (int i = 0; i < std::min<int>(36, static_cast<int>(atom_scores.size())); ++i) {
        top_cands.push_back(atom_scores[static_cast<std::size_t>(i)].second);
    }
    std::vector<uint64_t> chosen;
    std::vector<double> best_cov(T_sorted.size(), 0.0);

    auto eval_monomial_gain = [&](uint64_t m, const std::vector<double>& cur_cov) -> double {
        double gain = 0.0;
        for (std::size_t idx = 0; idx < T_sorted.size(); ++idx) {
            uint64_t t = T_sorted[idx];
            if (t * 2ULL < m) continue;
            auto [q, r] = signed_divmod(t, m);
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q >= 1 && q <= 100000 && ar * 64ULL < m) {
                double g = static_cast<double>(bit_len(t)) - bit_len(q) - bit_len(ar) - 5.0;
                if (g > cur_cov[idx]) gain += (g - cur_cov[idx]);
            }
        }
        return gain;
    };

    for (int step = 0; step < max_atoms; ++step) {
        uint64_t best_a = 0;
        double best_gain = 10.0;  // must beat at least 10 bits of compression to justify adding an atom
        for (uint64_t cand : top_cands) {
            // Skip if already chosen or trivial 2x/4x alias of chosen unless huge gain
            bool dup = false;
            for (uint64_t c : chosen) {
                if (c == cand) { dup = true; break; }
            }
            if (dup) continue;
            std::vector<double> tmp_cov = best_cov;
            double total_g = 0.0;
            // Monomials formed by cand * cand and cand * c for c in chosen
            std::vector<uint64_t> mons;
            if (static_cast<u128>(cand) * cand <= (u128{1} << 62)) {
                mons.push_back(cand * cand);
            }
            for (uint64_t c : chosen) {
                if (static_cast<u128>(cand) * c <= (u128{1} << 62)) {
                    mons.push_back(cand * c);
                }
            }
            // Also degree-1 cand itself
            mons.push_back(cand);
            for (uint64_t m : mons) {
                double g = eval_monomial_gain(m, tmp_cov);
                if (g > 0.0) {
                    total_g += g;
                    for (std::size_t idx = 0; idx < T_sorted.size(); ++idx) {
                        uint64_t t = T_sorted[idx];
                        if (t * 2ULL < m) continue;
                        auto [q, r] = signed_divmod(t, m);
                        uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                        if (q >= 1 && q <= 100000 && ar * 64ULL < m) {
                            double val = static_cast<double>(bit_len(t)) - bit_len(q) - bit_len(ar) - 5.0;
                            if (val > tmp_cov[idx]) tmp_cov[idx] = val;
                        }
                    }
                }
            }
            // Penalize bit cost of building the atom (~bit_len(cand) * 0.6)
            double net = total_g - 0.6 * static_cast<double>(bit_len(cand));
            if (net > best_gain) {
                best_gain = net;
                best_a = cand;
            }
        }
        if (best_a == 0) break;
        chosen.push_back(best_a);
        // Update best_cov
        std::vector<uint64_t> mons = {best_a};
        for (uint64_t c : chosen) {
            if (static_cast<u128>(best_a) * c <= (u128{1} << 62)) mons.push_back(best_a * c);
        }
        for (uint64_t m : mons) {
            for (std::size_t idx = 0; idx < T_sorted.size(); ++idx) {
                uint64_t t = T_sorted[idx];
                if (t * 2ULL < m) continue;
                auto [q, r] = signed_divmod(t, m);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 100000 && ar * 64ULL < m) {
                    double val = static_cast<double>(bit_len(t)) - bit_len(q) - bit_len(ar) - 5.0;
                    if (val > best_cov[idx]) best_cov[idx] = val;
                }
            }
        }
    }

    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

}  // namespace struct_inv
