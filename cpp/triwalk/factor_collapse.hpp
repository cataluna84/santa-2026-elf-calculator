#pragma once

// Clean-room Full-DAG Shifted Pollard-Rho Cone Collapse Engine (Triwalk v3 - Move 5 & Move 7).
// Combines deterministic 64-bit Miller-Rabin + bounded Brent Pollard-Rho factorization
// with an L3-resident full-DAG S1(P) index (|P| up to 360, |S1(P)| up to 140k) +
// compact D2 cache + O(|P|) full implicit D2 cofactor check + zero-copy overlay.
//
// Strictly guards all intermediate arithmetic with 1 <= val <= value_limit via u128.

#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>
#include <vector>

namespace triwalk {

namespace factor {

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) noexcept {
    return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1ULL;
    base %= mod;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2ULL) return false;
    static constexpr std::array<uint64_t, 12> kSmall = {
        2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL};
    for (uint64_t p : kSmall) {
        if (n == p) return true;
        if ((n % p) == 0ULL) return false;
    }
    if (n < 1681ULL) return true;  // 41 * 41

    uint64_t d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1;
        ++s;
    }
    // Deterministic bases for all n < 2^64
    static constexpr std::array<uint64_t, 7> kBases = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : kBases) {
        if ((a % n) == 0ULL) continue;
        uint64_t x = pow_mod(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1ULL) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

// Fast bounded Brent Pollard-Rho with batched GCD (m = 64).
// `r_cap` bounds worst-case cycle work so hard 60-bit semiprimes never stall inner loops.
inline uint64_t pollard_rho_brent(uint64_t n, uint64_t r_cap = (1ULL << 14), uint64_t max_c = 2) noexcept {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    if ((n % 3ULL) == 0ULL) return 3ULL;

    auto step_f = [n](uint64_t x, uint64_t c) noexcept -> uint64_t {
        uint64_t y = mul_mod(x, x, n);
        y += c;
        if (y >= n) y -= n;
        return y;
    };

    for (uint64_t c = 1ULL; c <= max_c; ++c) {
        uint64_t y = 2ULL + (c & 7ULL);
        if (y >= n) y %= n;
        uint64_t r = 1ULL;
        uint64_t q = 1ULL;
        uint64_t g = 1ULL;
        uint64_t x = y;
        uint64_t ys = y;
        constexpr uint64_t kBatch = 64ULL;

        while (g == 1ULL) {
            x = y;
            for (uint64_t i = 0ULL; i < r; ++i) y = step_f(y, c);
            uint64_t k = 0ULL;
            while (k < r && g == 1ULL) {
                ys = y;
                const uint64_t lim = std::min(kBatch, r - k);
                for (uint64_t i = 0ULL; i < lim; ++i) {
                    y = step_f(y, c);
                    const uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod(q, diff, n);
                }
                g = gcd_u64(q, n);
                k += kBatch;
            }
            r <<= 1;
            if (r > r_cap) break;
        }
        if (g == n) {
            int guard = 0;
            do {
                ys = step_f(ys, c);
                const uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd_u64(diff, n);
                if (++guard > 256) break;
            } while (g == 1ULL);
        }
        if (g > 1ULL && g < n) return g;
    }
    return n;
}

inline void factor_rec(uint64_t n, std::vector<uint64_t>& primes, uint64_t r_cap, int depth) {
    if (n <= 1ULL) return;
    if (depth >= 24 || is_prime_u64(n)) {
        primes.push_back(n);
        return;
    }
    const uint64_t d = pollard_rho_brent(n, r_cap, (r_cap >= (1ULL << 15)) ? 3ULL : 2ULL);
    if (d == n || d <= 1ULL) {
        primes.push_back(n);  // Unsplit cofactor kept as atomic factor
        return;
    }
    factor_rec(d, primes, r_cap, depth + 1);
    factor_rec(n / d, primes, r_cap, depth + 1);
}

// Fast factorization into `primes` (reuses vector buffer; sorted ascending).
// Returns true iff at least 2 factors were found (i.e. n is composite and split).
inline bool factorize_u64(uint64_t n, std::vector<uint64_t>& primes, uint64_t r_cap = (1ULL << 15)) {
    primes.clear();
    if (n < 4ULL) {
        if (n >= 2ULL) primes.push_back(n);
        return false;
    }
    static constexpr std::array<uint64_t, 31> kSmallPrimes = {
        2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL,
        31ULL, 37ULL, 41ULL, 43ULL, 47ULL, 53ULL, 59ULL, 61ULL, 67ULL, 71ULL,
        73ULL, 79ULL, 83ULL, 89ULL, 97ULL, 101ULL, 103ULL, 107ULL, 109ULL, 113ULL, 127ULL};
    for (uint64_t p : kSmallPrimes) {
        if (p * p > n) break;
        while ((n % p) == 0ULL) {
            primes.push_back(p);
            n /= p;
        }
    }
    if (n > 1ULL) {
        factor_rec(n, primes, r_cap, 0);
    }
    std::sort(primes.begin(), primes.end());
    return primes.size() >= 2;
}

// Enumerate proper divisors `2 <= d < M` from sorted prime factors into `all_divs` (capped at `max_divs`).
// Also fills `bal_divs` with divisors `2 <= d <= isqrt(M)` sorted descending (most balanced first!).
inline void enumerate_divisors(
    uint64_t M,
    const std::vector<uint64_t>& primes,
    std::vector<uint64_t>& all_divs,
    std::vector<uint64_t>& bal_divs,
    std::size_t max_divs = 320) {
    all_divs.clear();
    bal_divs.clear();
    if (primes.size() < 2) return;

    std::array<std::pair<uint64_t, int>, 64> pe{};
    std::size_t n_pe = 0;
    for (uint64_t p : primes) {
        if (n_pe > 0 && pe[n_pe - 1].first == p) {
            ++pe[n_pe - 1].second;
        } else if (n_pe < pe.size()) {
            pe[n_pe++] = {p, 1};
        }
    }

    all_divs.push_back(1ULL);
    for (std::size_t idx = 0; idx < n_pe; ++idx) {
        const uint64_t p = pe[idx].first;
        const int e = pe[idx].second;
        const std::size_t cur_sz = all_divs.size();
        uint64_t pk = 1ULL;
        for (int k = 1; k <= e; ++k) {
            pk *= p;
            for (std::size_t i = 0; i < cur_sz; ++i) {
                if (all_divs.size() >= max_divs + 2) break;
                all_divs.push_back(all_divs[i] * pk);
            }
            if (all_divs.size() >= max_divs + 2) break;
        }
    }

    // Filter out 1 and M; collect balanced divisors <= sqrt(M)
    std::size_t w = 0;
    for (std::size_t i = 0; i < all_divs.size(); ++i) {
        const uint64_t d = all_divs[i];
        if (d < 2ULL || d >= M) continue;
        all_divs[w++] = d;
        if (static_cast<u128>(d) * static_cast<u128>(d) <= static_cast<u128>(M)) {
            bal_divs.push_back(d);
        }
    }
    all_divs.resize(w);
    std::sort(all_divs.begin(), all_divs.end());
    std::sort(bal_divs.begin(), bal_divs.end(), std::greater<uint64_t>());
}

}  // namespace factor

// ============================================================================
// Full-DAG S1(P) + Compact D2 + Full Implicit D2 + Shifted Pollard-Rho Index
// ============================================================================

struct CollapseCandidate {
    std::vector<uint64_t> added;  // distinct values NOT in P deriving target N
    int pressure_score = 0;       // lower = more register-friendly (uses persistent core shifts)
    int cost() const noexcept { return static_cast<int>(added.size()); }
};

struct ShiftedFactorOptions {
    int max_shifts = 64;             // number of p in P tested for N +- p
    int max_div_lifts = 6;           // small d in P tested for d * N +- p
    int max_div_shifts = 8;          // small p in P tested for each d * N +- p
    int max_s1_shifts = 4;           // small s1 in S1 tested for N +- s1
    bool enable_three_factor = true; // check A * B * C in P U S1(P) U D2(P)
    bool enable_two_level = true;    // check B +- p2 = X * Y when A in P U S1(P)
    bool strict_tabu = false;
    uint64_t rho_r_cap = (1ULL << 15);
    int max_returned = 6;
};

struct FullDagFactorIndex {
    uint64_t value_limit = 0;
    bool has_starts = false;

    std::vector<uint64_t> P_sorted;
    std::vector<uint64_t> P_idx_vals;
    std::vector<uint64_t> P_small;
    std::vector<uint64_t> P_core;  // persistent/early/high-fanout values in P
    StampedU64Set P_set;
    StampedU64Set P_core_set;

    StampedU64Set S1_set;
    std::vector<uint64_t> S1_small;  // up to 16 smallest S1 values not in P

    bool has_d2 = false;
    StampedU64Map D2_map;  // val -> parent_u (in S1)

    // Zero-copy temporary overlay (for Move 7 R&R-2 sequential & joint-hub trials!)
    bool has_overlay = false;
    std::vector<uint64_t> ov_P;
    StampedU64Set ov_P_set;
    StampedU64Set ov_S1_set;

    // Reusable scratch buffers for Pollard-Rho & divisor enumeration
    std::vector<uint64_t> tmp_primes;
    std::vector<uint64_t> tmp_all_divs;
    std::vector<uint64_t> tmp_bal_divs;
    std::vector<uint64_t> tmp_primes2;
    std::vector<uint64_t> tmp_all_divs2;
    std::vector<uint64_t> tmp_bal_divs2;

    static constexpr std::size_t kMaxIndexedP = 360;
    static constexpr std::size_t kMaxS1Entries = 140000;
    static constexpr std::size_t kMaxD2Entries = 28000;

    void clear_overlay() noexcept {
        if (!has_overlay) return;
        has_overlay = false;
        ov_P.clear();
        ov_P_set.clear();
        ov_S1_set.clear();
    }

    bool in_P(uint64_t v) const noexcept {
        return P_set.contains(v) || (has_overlay && ov_P_set.contains(v));
    }

    bool in_S1(uint64_t v) const noexcept {
        if (in_P(v)) return false;
        return S1_set.contains(v) || (has_overlay && ov_S1_set.contains(v));
    }

    bool in_D2_cache(uint64_t v, uint64_t& out_parent_u) const noexcept {
        if (!has_d2 || in_P(v) || in_S1(v)) return false;
        return D2_map.find(v, out_parent_u);
    }

    // Build full-DAG P U S1(P) index (+ optional compact D2 cache on top core values).
    // `core_hint`: optional list of persistent/high-fanout values in P to prioritize for low register pressure.
    void build(
        const PuzzleContext& ctx,
        const std::vector<uint64_t>& pool,
        const std::vector<uint64_t>* core_hint = nullptr,
        bool build_d2 = true) {
        clear_overlay();
        value_limit = ctx.value_limit;
        has_starts = ctx.has_starts;
        const uint64_t L = value_limit;

        P_sorted = pool;
        std::sort(P_sorted.begin(), P_sorted.end());
        P_sorted.erase(std::unique(P_sorted.begin(), P_sorted.end()), P_sorted.end());

        P_set.init(P_sorted.size() + 32);
        for (uint64_t v : P_sorted) P_set.insert(v);

        P_small.clear();
        P_small.reserve(64);
        for (uint64_t v : P_sorted) {
            P_small.push_back(v);
            if (P_small.size() >= 64) break;
        }

        P_core.clear();
        P_core_set.init(96);
        auto add_core = [&](uint64_t v) {
            if (P_core.size() < 64 && P_set.contains(v) && P_core_set.insert(v)) {
                P_core.push_back(v);
            }
        };
        for (uint64_t sv : ctx.unique_starts) add_core(sv);
        if (core_hint != nullptr) {
            for (uint64_t cv : *core_hint) add_core(cv);
        }
        for (std::size_t i = 0; i < std::min<std::size_t>(24, P_sorted.size()); ++i) {
            add_core(P_sorted[i]);
        }

        if (P_sorted.size() <= kMaxIndexedP) {
            P_idx_vals = P_sorted;
        } else {
            P_idx_vals.clear();
            P_idx_vals.reserve(kMaxIndexedP);
            StampedU64Set picked;
            picked.init(kMaxIndexedP + 32);
            auto pick_v = [&](uint64_t v) {
                if (P_idx_vals.size() < kMaxIndexedP && picked.insert(v)) P_idx_vals.push_back(v);
            };
            for (uint64_t v : P_core) pick_v(v);
            for (std::size_t i = 0; i < std::min<std::size_t>(160, P_sorted.size()); ++i) pick_v(P_sorted[i]);
            std::size_t rem = kMaxIndexedP - P_idx_vals.size();
            if (rem > 0) {
                std::size_t step = std::max<std::size_t>(1, P_sorted.size() / rem);
                for (std::size_t i = 0; i < P_sorted.size() && P_idx_vals.size() < kMaxIndexedP; i += step) {
                    pick_v(P_sorted[i]);
                }
            }
            std::sort(P_idx_vals.begin(), P_idx_vals.end());
        }

        const std::size_t M = P_idx_vals.size();
        const std::size_t est_s1 = std::min<std::size_t>(kMaxS1Entries, std::max<std::size_t>(4096, M * M * 2));
        S1_set.init(est_s1);
        S1_small.clear();

        // Collect a compact seed of S1 values for optional D2 cache
        std::vector<uint64_t> s1_for_d2;
        if (build_d2) s1_for_d2.reserve(600);

        auto emit_s1 = [&](uint64_t z) {
            if (z == 0ULL || z > L) return;
            if (S1_set.count >= kMaxS1Entries) return;
            if (P_set.contains(z)) return;
            if (S1_set.insert(z)) {
                if (z <= 4096ULL && S1_small.size() < 48) {
                    S1_small.push_back(z);
                }
                if (build_d2 && s1_for_d2.size() < 520) {
                    s1_for_d2.push_back(z);
                }
            }
        };

        if (has_starts && !P_set.contains(1ULL)) emit_s1(1ULL);

        for (std::size_t i = 0; i < M && S1_set.count < kMaxS1Entries; ++i) {
            const uint64_t x = P_idx_vals[i];
            if (x <= L - x) emit_s1(x + x);
            if (static_cast<u128>(x) * static_cast<u128>(x) <= static_cast<u128>(L)) emit_s1(x * x);
            const int tz_x = std::countr_zero(x);

            bool add_ok = true;
            bool mul_ok = true;
            for (std::size_t j = i + 1; j < M; ++j) {
                const uint64_t y = P_idx_vals[j];
                if (add_ok) {
                    if (x <= L - y) emit_s1(x + y);
                    else add_ok = false;
                }
                emit_s1(y - x);
                if (mul_ok) {
                    const u128 prod = static_cast<u128>(x) * static_cast<u128>(y);
                    if (prod <= static_cast<u128>(L)) emit_s1(static_cast<uint64_t>(prod));
                    else mul_ok = false;
                }
                if (x > 1ULL && x <= (y >> 1) && tz_x <= std::countr_zero(y) && (y % x) == 0ULL) {
                    emit_s1(y / x);
                }
            }
        }

        std::sort(S1_small.begin(), S1_small.end());
        if (S1_small.size() > 16) S1_small.resize(16);

        // Compact D2 cache over core P x early/small S1 (~0.3 ms)
        has_d2 = false;
        if (build_d2 && !s1_for_d2.empty() && !P_core.empty()) {
            has_d2 = true;
            D2_map.init(kMaxD2Entries + 64);
            std::vector<uint64_t> core_ops = P_core;
            if (core_ops.size() > 28) core_ops.resize(28);
            std::sort(core_ops.begin(), core_ops.end());

            auto emit_d2 = [&](uint64_t z, uint64_t u) {
                if (D2_map.count >= kMaxD2Entries) return;
                if (z == 0ULL || z > L) return;
                if (P_set.contains(z) || S1_set.contains(z)) return;
                D2_map.insert_if_absent(z, u);
            };

            for (uint64_t u : s1_for_d2) {
                if (D2_map.count >= kMaxD2Entries) break;
                if (u <= L - u) emit_d2(u + u, u);
                if (static_cast<u128>(u) * static_cast<u128>(u) <= static_cast<u128>(L)) emit_d2(u * u, u);
                const int tz_u = std::countr_zero(u);
                for (uint64_t w : core_ops) {
                    if (D2_map.count >= kMaxD2Entries) break;
                    if (u <= L - w) emit_d2(u + w, u);
                    if (u > w) emit_d2(u - w, u);
                    else if (w > u) emit_d2(w - u, u);
                    const u128 p = static_cast<u128>(u) * static_cast<u128>(w);
                    if (p <= static_cast<u128>(L)) emit_d2(static_cast<uint64_t>(p), u);
                    if (w >= 2ULL && w <= (u >> 1) && std::countr_zero(w) <= tz_u && (u % w) == 0ULL) {
                        emit_d2(u / w, u);
                    }
                }
            }
        }
    }

    // Zero-copy temporary overlay addition (for Move 7 R&R-2 sequential & joint-hub probes!)
    void add_overlay_values(const std::vector<uint64_t>& new_vals) {
        const uint64_t L = value_limit;
        if (!has_overlay) {
            has_overlay = true;
            ov_P.clear();
            ov_P_set.init(64);
            ov_S1_set.init(8192);
        }
        std::vector<uint64_t> fresh;
        fresh.reserve(new_vals.size());
        for (uint64_t v : new_vals) {
            if (v == 0ULL || v > L) continue;
            if (!P_set.contains(v) && ov_P_set.insert(v)) {
                ov_P.push_back(v);
                fresh.push_back(v);
            }
        }
        if (fresh.empty()) return;

        auto emit_ov = [&](uint64_t z) {
            if (z == 0ULL || z > L) return;
            if (P_set.contains(z) || ov_P_set.contains(z) || S1_set.contains(z)) return;
            ov_S1_set.insert(z);
        };

        auto pair_with = [&](uint64_t v, uint64_t y) {
            if (v == y) return;
            const uint64_t lo = (v < y) ? v : y;
            const uint64_t hi = (v < y) ? y : v;
            if (lo <= L - hi) emit_ov(lo + hi);
            emit_ov(hi - lo);
            const u128 p = static_cast<u128>(lo) * static_cast<u128>(hi);
            if (p <= static_cast<u128>(L)) emit_ov(static_cast<uint64_t>(p));
            if (lo > 1ULL && lo <= (hi >> 1) &&
                std::countr_zero(lo) <= std::countr_zero(hi) && (hi % lo) == 0ULL) {
                emit_ov(hi / lo);
            }
        };

        for (uint64_t v : fresh) {
            if (v <= L - v) emit_ov(v + v);
            if (static_cast<u128>(v) * static_cast<u128>(v) <= static_cast<u128>(L)) emit_ov(v * v);
            for (uint64_t y : P_idx_vals) pair_with(v, y);
            for (uint64_t y : ov_P) pair_with(v, y);
        }
    }

    // O(|P|) FULL implicit Depth-2 check (~1-2 us): checks if G = u op w for ANY u in S1(P), w in P!
    // Covers ALL ~20M-35M implicit D2(P) values without storing them!
    bool check_cost2_full(
        uint64_t G,
        const StampedU64Map* tabu,
        bool strict_tabu,
        uint64_t& out_u) const noexcept {
        if (G == 0ULL || G > value_limit) return false;
        const uint64_t L = value_limit;

        auto ok_u = [&](uint64_t u) noexcept -> bool {
            if (u == 0ULL || u > L || u == G) return false;
            if (!in_S1(u)) return false;
            if (strict_tabu && tabu != nullptr && tabu->contains(u)) return false;
            out_u = u;
            return true;
        };

        // Self-ops: G = u + u or G = u * u
        if ((G & 1ULL) == 0ULL && ok_u(G >> 1)) return true;
        if (G >= 4ULL) {
            const uint64_t sq = isqrt_u64(G);
            if (sq * sq == G && ok_u(sq)) return true;
        }

        const uint64_t max_add = (L >= G) ? (L - G) : 0ULL;
        const uint64_t max_mul = (G > 0ULL) ? (L / G) : 0ULL;
        const int tz_G = std::countr_zero(G);

        auto scan_pool = [&](const std::vector<uint64_t>& vec, bool is_sorted) noexcept -> bool {
            if (is_sorted) {
                // 1. G - w (w < G)
                for (uint64_t w : vec) {
                    if (w >= G) break;
                    if (ok_u(G - w)) return true;
                }
                // 2. G + w (w <= L - G)
                if (max_add > 0ULL) {
                    for (uint64_t w : vec) {
                        if (w > max_add) break;
                        if (ok_u(G + w)) return true;
                    }
                }
                // 3. w - G (w > G)
                if (!vec.empty() && vec.back() > G) {
                    auto it = std::upper_bound(vec.begin(), vec.end(), G);
                    for (; it != vec.end(); ++it) {
                        if (ok_u(*it - G)) return true;
                    }
                }
                // 4. G / w (2 <= w <= G/2)
                const uint64_t half_G = G >> 1;
                for (uint64_t w : vec) {
                    if (w > half_G) break;
                    if (w >= 2ULL && std::countr_zero(w) <= tz_G && (G % w) == 0ULL) {
                        if (ok_u(G / w)) return true;
                    }
                }
                // 5. G * w (2 <= w <= L / G)
                if (max_mul >= 2ULL) {
                    for (uint64_t w : vec) {
                        if (w > max_mul) break;
                        if (w >= 2ULL && ok_u(G * w)) return true;
                    }
                }
                // 6. w / G (w >= 2*G)
                if (G >= 2ULL && G <= (L >> 1) && !vec.empty() && vec.back() >= (G << 1)) {
                    auto it = std::lower_bound(vec.begin(), vec.end(), G << 1);
                    for (; it != vec.end(); ++it) {
                        const uint64_t w = *it;
                        if (tz_G <= std::countr_zero(w) && (w % G) == 0ULL) {
                            if (ok_u(w / G)) return true;
                        }
                    }
                }
            } else {
                for (uint64_t w : vec) {
                    if (w < G && ok_u(G - w)) return true;
                    if (w <= max_add && ok_u(G + w)) return true;
                    if (w > G && ok_u(w - G)) return true;
                    if (w >= 2ULL && w <= (G >> 1) && std::countr_zero(w) <= tz_G && (G % w) == 0ULL) {
                        if (ok_u(G / w)) return true;
                    }
                    if (w >= 2ULL && w <= max_mul && ok_u(G * w)) return true;
                    if (G >= 2ULL && w >= (G << 1) && tz_G <= std::countr_zero(w) && (w % G) == 0ULL) {
                        if (ok_u(w / G)) return true;
                    }
                }
            }
            return false;
        };

        if (scan_pool(P_sorted, true)) return true;
        if (has_overlay && !ov_P.empty() && scan_pool(ov_P, false)) return true;
        return false;
    }

    // Core Move 5 Engine: Shifted Pollard-Rho Cone Collapse for target or internal node `N`.
    // Searches:
    //   - M = N (direct), M = N +- p, M = p - N (p in P, up to max_shifts)
    //   - M = d * N, M = d * N +- p (small d in P with d*N <= L)
    //   - M = N +- s1 (small s1 in S1(P))
    // For each composite M, checks:
    //   - 2-factor A * B in P U S1(P) U D2_cache U full_D2(P) (costs 2..6)
    //   - 3-factor A * B * C in P U S1(P) U D2_cache U full_D2(P) (costs 3..6)
    //   - 2-level shifted residual: A in P U S1(P), B +- p2 = X * Y in P U S1(P) (costs 5..7)
    // Returns up to `opts.max_returned` distinct candidates sorted by (cost, pressure_score).
    std::vector<CollapseCandidate> solve_shifted_factor(
        uint64_t N,
        int max_cost,
        const ShiftedFactorOptions& opts,
        FastRng& rng,
        const StampedU64Map* tabu = nullptr) {
        std::vector<CollapseCandidate> out;
        if (N == 0ULL || N > value_limit || max_cost <= 0 || in_P(N)) return out;

        const uint64_t L = value_limit;
        auto is_tabu = [&](uint64_t v) noexcept -> bool {
            return opts.strict_tabu && tabu != nullptr && v != N && tabu->contains(v);
        };

        std::unordered_set<uint64_t> seen_hashes;
        seen_hashes.reserve(32);
        int best_cost = max_cost + 1;
        // Keep a small allowance above best_cost (at most +1) only until we collect diverse alternatives
        // so register-pressure fallback candidates aren't pruned prematurely.
        auto current_cap = [&]() noexcept -> int {
            if (best_cost > max_cost) return max_cost;
            if (static_cast<int>(out.size()) < opts.max_returned) {
                return std::min(max_cost, best_cost + 1);
            }
            return best_cost;
        };

        auto emit_cand = [&](std::initializer_list<uint64_t> raw_vals, int pressure) {
            std::vector<uint64_t> added;
            added.reserve(raw_vals.size());
            bool has_N = false;
            for (uint64_t v : raw_vals) {
                if (v == 0ULL || v > L) return;
                if (in_P(v)) continue;
                if (is_tabu(v)) return;
                bool dup = false;
                for (uint64_t e : added) {
                    if (e == v) { dup = true; break; }
                }
                if (!dup) {
                    added.push_back(v);
                    if (v == N) has_N = true;
                }
            }
            if (!has_N) return;
            const int c = static_cast<int>(added.size());
            if (c <= 0 || c > current_cap()) return;

            const uint64_t zh = compute_zobrist(added);
            if (!seen_hashes.insert(zh).second) return;
            if (c < best_cost) best_cost = c;
            out.push_back(CollapseCandidate{std::move(added), pressure});
        };

        // Fast 1-op check (just in case!)
        if (in_S1(N)) {
            emit_cand({N}, 0);
            return out;
        }

        // Fast O(1) classifier for P (0), S1 (1), D2_cache (2), else 99.
        struct ValClass {
            int cost = 99;
            uint64_t d2_u = 0;  // parent_u in S1 if cost == 2
        };
        auto classify_fast = [&](uint64_t v) noexcept -> ValClass {
            if (v == 0ULL || v > L) return {99, 0ULL};
            if (in_P(v)) return {0, 0ULL};
            if (in_S1(v)) {
                if (is_tabu(v)) return {99, 0ULL};
                return {1, 0ULL};
            }
            uint64_t u = 0ULL;
            if (in_D2_cache(v, u) && !is_tabu(u) && !is_tabu(v)) {
                return {2, u};
            }
            return {99, 0ULL};
        };

        // Core routine: given a composite integer M (derived to N via `tail_vals` of length `tail_n`,
        // where `tail_vals` ends with N and includes M if M != N, plus optional shift/lift intermediate),
        // factor M and inspect 2-factor, 3-factor, full-D2 cofactor, and 2-level shifted residual!
        // `tail_extra` = number of non-P values in tail_vals (including M and N).
        auto analyze_M = [&](uint64_t M,
                             const uint64_t* tail_vals,
                             int tail_n,
                             int base_tail_ops,
                             int pressure,
                             bool allow_two_level_here,
                             uint64_t forbid_factor) {
            if (M < 4ULL || M > L) return;
            const int cap_now = current_cap();
            // Minimum possible cost to build M from factors + tail:
            // If M itself is in P or S1, handle first!
            if (in_P(M) || in_S1(M)) {
                if (base_tail_ops <= cap_now) {
                    std::vector<uint64_t> tv;
                    tv.reserve(static_cast<std::size_t>(tail_n) + 1);
                    if (!in_P(M)) tv.push_back(M);
                    for (int ti = 0; ti < tail_n; ++ti) tv.push_back(tail_vals[ti]);
                    // Emit directly
                    std::vector<uint64_t> added;
                    added.reserve(tv.size());
                    bool has_N = false;
                    bool ok = true;
                    for (uint64_t v : tv) {
                        if (v == 0ULL || v > L) { ok = false; break; }
                        if (in_P(v)) continue;
                        if (is_tabu(v)) { ok = false; break; }
                        bool dup = false;
                        for (uint64_t e : added) if (e == v) { dup = true; break; }
                        if (!dup) {
                            added.push_back(v);
                            if (v == N) has_N = true;
                        }
                    }
                    if (ok && has_N && static_cast<int>(added.size()) <= current_cap()) {
                        const uint64_t zh = compute_zobrist(added);
                        if (seen_hashes.insert(zh).second) {
                            if (static_cast<int>(added.size()) < best_cost) {
                                best_cost = static_cast<int>(added.size());
                            }
                            out.push_back(CollapseCandidate{std::move(added), pressure});
                        }
                    }
                }
                return;
            }

            if (base_tail_ops > cap_now) return;

            auto emit_with_tail = [&](std::initializer_list<uint64_t> prefix, int extra_pressure) {
                std::vector<uint64_t> added;
                added.reserve(prefix.size() + static_cast<std::size_t>(tail_n) + 2);
                bool has_N = false;
                auto push_v = [&](uint64_t v) -> bool {
                    if (v == 0ULL || v > L) return false;
                    if (in_P(v)) return true;
                    if (is_tabu(v)) return false;
                    for (uint64_t e : added) if (e == v) return true;
                    added.push_back(v);
                    if (v == N) has_N = true;
                    return true;
                };
                for (uint64_t v : prefix) if (!push_v(v)) return;
                if (!push_v(M)) return;
                for (int ti = 0; ti < tail_n; ++ti) if (!push_v(tail_vals[ti])) return;
                if (!has_N) return;
                const int c = static_cast<int>(added.size());
                if (c <= 0 || c > current_cap()) return;
                const uint64_t zh = compute_zobrist(added);
                if (!seen_hashes.insert(zh).second) return;
                if (c < best_cost) best_cost = c;
                out.push_back(CollapseCandidate{std::move(added), pressure + extra_pressure});
            };

            if (!factor::factorize_u64(M, tmp_primes, opts.rho_r_cap)) return;
            factor::enumerate_divisors(M, tmp_primes, tmp_all_divs, tmp_bal_divs, 256);
            if (tmp_bal_divs.empty()) return;

            int full_d2_checks = 0;

            // Track up to 3 best (smallest cofactor) 2-level residual seeds: M = known_f * cof!
            struct TwoLvlSeed {
                uint64_t known_f = 0;
                uint64_t cof = 0;
                int known_c = 99;
            };
            std::array<TwoLvlSeed, 3> best_2lvl{};
            int n_2lvl = 0;
            auto record_2lvl = [&](uint64_t kf, int kc, uint64_t cf) {
                if (cf < 256ULL || kc > 1) return;
                for (int k = 0; k < n_2lvl; ++k) if (best_2lvl[static_cast<std::size_t>(k)].cof == cf) return;
                if (n_2lvl < 3) {
                    best_2lvl[static_cast<std::size_t>(n_2lvl++)] = {kf, cf, kc};
                } else {
                    int worst = 0;
                    for (int k = 1; k < 3; ++k) {
                        if (best_2lvl[static_cast<std::size_t>(k)].cof >
                            best_2lvl[static_cast<std::size_t>(worst)].cof) worst = k;
                    }
                    if (cf < best_2lvl[static_cast<std::size_t>(worst)].cof) {
                        best_2lvl[static_cast<std::size_t>(worst)] = {kf, cf, kc};
                    }
                }
            };

            // --- Pass 1: Balanced 2-Factor Splits M = A * B ---
            for (uint64_t A : tmp_bal_divs) {
                const uint64_t B = M / A;
                if (forbid_factor > 0ULL && (A == forbid_factor || B == forbid_factor)) continue;

                const ValClass ca = classify_fast(A);
                const ValClass cb = classify_fast(B);
                const int cap = current_cap();

                if (ca.cost <= 2 && cb.cost <= 2) {
                    if (base_tail_ops + ca.cost + cb.cost <= cap) {
                        if (ca.cost <= 1 && cb.cost <= 1) {
                            emit_with_tail({A, B}, 0);
                        } else if (ca.cost == 2 && cb.cost <= 1) {
                            emit_with_tail({ca.d2_u, A, B}, 0);
                        } else if (ca.cost <= 1 && cb.cost == 2) {
                            emit_with_tail({A, cb.d2_u, B}, 0);
                        } else {
                            emit_with_tail({ca.d2_u, A, cb.d2_u, B}, 0);
                        }
                    }
                    continue;
                }

                // Full implicit D2 check on ONE cofactor when the other is in P U S1(P)!
                if (ca.cost <= 1 && cb.cost > 2 && base_tail_ops + ca.cost + 2 <= cap && full_d2_checks < 10) {
                    ++full_d2_checks;
                    uint64_t uB = 0ULL;
                    if (check_cost2_full(B, tabu, opts.strict_tabu, uB)) {
                        emit_with_tail({A, uB, B}, 0);
                        continue;
                    }
                }
                if (cb.cost <= 1 && ca.cost > 2 && base_tail_ops + cb.cost + 2 <= cap && full_d2_checks < 10) {
                    ++full_d2_checks;
                    uint64_t uA = 0ULL;
                    if (check_cost2_full(A, tabu, opts.strict_tabu, uA)) {
                        emit_with_tail({uA, A, B}, 0);
                        continue;
                    }
                }

                if (allow_two_level_here && opts.enable_two_level) {
                    if (ca.cost <= 1 && cb.cost > 2) record_2lvl(A, ca.cost, B);
                    else if (cb.cost <= 1 && ca.cost > 2) record_2lvl(B, cb.cost, A);
                }
            }

            // --- Pass 1B: 2-Level Shifted Residual on the SMALLEST cofactors B (cost 5..8!) ---
            // Checks B +- p2 = X * Y where X in P U S1(P) AND Y in P U S1(P) U full_D2(P)!
            if (allow_two_level_here && opts.enable_two_level && n_2lvl > 0 && best_cost > 5) {
                // Manual sort of <= 3 elements (avoids GCC 15 -Warray-bounds on std::sort of size-3 array)
                if (n_2lvl >= 2 && best_2lvl[1].cof < best_2lvl[0].cof) std::swap(best_2lvl[0], best_2lvl[1]);
                if (n_2lvl >= 3 && best_2lvl[2].cof < best_2lvl[1].cof) std::swap(best_2lvl[1], best_2lvl[2]);
                if (n_2lvl >= 2 && best_2lvl[1].cof < best_2lvl[0].cof) std::swap(best_2lvl[0], best_2lvl[1]);
                const int seed_lim = std::min(n_2lvl, 2);
                for (int si_seed = 0; si_seed < seed_lim && best_cost > 5; ++si_seed) {
                    const uint64_t known_f = best_2lvl[static_cast<std::size_t>(si_seed)].known_f;
                    const uint64_t cof = best_2lvl[static_cast<std::size_t>(si_seed)].cof;
                    const int known_c = best_2lvl[static_cast<std::size_t>(si_seed)].known_c;
                    if (base_tail_ops + known_c + 2 > current_cap()) continue;

                    // Mix 5 small p2 + 4 value-nearest p2 around cof (shrinks |cof - p2|!)
                    std::array<uint64_t, 9> p2_list{};
                    int n_p2 = 0;
                    auto push_p2 = [&](uint64_t v) {
                        if (v == 0ULL || v == cof || n_p2 >= 9) return;
                        for (int k = 0; k < n_p2; ++k) if (p2_list[static_cast<std::size_t>(k)] == v) return;
                        p2_list[static_cast<std::size_t>(n_p2++)] = v;
                    };
                    for (std::size_t k = 0; k < std::min<std::size_t>(5, P_small.size()); ++k) push_p2(P_small[k]);
                    if (!P_sorted.empty()) {
                        auto it = std::lower_bound(P_sorted.begin(), P_sorted.end(), cof);
                        int pos = static_cast<int>(it - P_sorted.begin());
                        int nP = static_cast<int>(P_sorted.size());
                        for (int d = -2; d <= 2; ++d) {
                            int idx = pos + d;
                            if (idx >= 0 && idx < nP) push_p2(P_sorted[static_cast<std::size_t>(idx)]);
                        }
                    }

                    bool hit_2lvl = false;
                    for (int si2 = 0; si2 < n_p2 && !hit_2lvl; ++si2) {
                        const uint64_t p2 = p2_list[static_cast<std::size_t>(si2)];
                        uint64_t m2s[2];
                        int nm2 = 0;
                        if (cof > p2 + 3ULL) m2s[nm2++] = cof - p2;
                        if (cof <= L - p2) m2s[nm2++] = cof + p2;
                        for (int k2 = 0; k2 < nm2 && !hit_2lvl; ++k2) {
                            const uint64_t M2 = m2s[k2];
                            if (M2 < 4ULL || is_tabu(M2)) continue;
                            if (!factor::factorize_u64(M2, tmp_primes2, (1ULL << 11))) continue;
                            factor::enumerate_divisors(M2, tmp_primes2, tmp_all_divs2, tmp_bal_divs2, 96);
                            int y_d2_checks = 0;
                            for (uint64_t X : tmp_bal_divs2) {
                                const uint64_t Y = M2 / X;
                                const ValClass cx = classify_fast(X);
                                const ValClass cy = classify_fast(Y);
                                const int cap = current_cap();
                                if (cx.cost <= 1 && cy.cost <= 1) {
                                    if (base_tail_ops + known_c + cx.cost + cy.cost + 2 <= cap) {
                                        emit_with_tail({known_f, X, Y, M2, cof}, 1);
                                        hit_2lvl = true;
                                        break;
                                    }
                                } else if (cx.cost <= 1 && cy.cost == 2 &&
                                           base_tail_ops + known_c + cx.cost + 4 <= cap) {
                                    emit_with_tail({known_f, X, cy.d2_u, Y, M2, cof}, 1);
                                    hit_2lvl = true;
                                    break;
                                } else if (cy.cost <= 1 && cx.cost == 2 &&
                                           base_tail_ops + known_c + cy.cost + 4 <= cap) {
                                    emit_with_tail({known_f, cx.d2_u, X, Y, M2, cof}, 1);
                                    hit_2lvl = true;
                                    break;
                                } else if (cx.cost <= 1 && cy.cost > 2 && y_d2_checks < 4 &&
                                           base_tail_ops + known_c + cx.cost + 4 <= cap) {
                                    ++y_d2_checks;
                                    uint64_t uY = 0ULL;
                                    if (check_cost2_full(Y, tabu, opts.strict_tabu, uY)) {
                                        emit_with_tail({known_f, X, uY, Y, M2, cof}, 1);
                                        hit_2lvl = true;
                                        break;
                                    }
                                } else if (cy.cost <= 1 && cx.cost > 2 && y_d2_checks < 4 &&
                                           base_tail_ops + known_c + cy.cost + 4 <= cap) {
                                    ++y_d2_checks;
                                    uint64_t uX = 0ULL;
                                    if (check_cost2_full(X, tabu, opts.strict_tabu, uX)) {
                                        emit_with_tail({known_f, uX, X, Y, M2, cof}, 1);
                                        hit_2lvl = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // --- Pass 2: 3-Factor Splits M = d1 * d2 * d3 in P U S1(P) U D2(P) ---
            if (opts.enable_three_factor && base_tail_ops + 1 <= current_cap() && tmp_primes.size() >= 3) {
                struct HitDiv {
                    uint64_t d = 0;
                    int cost = 0;
                };
                std::array<HitDiv, 64> hits{};
                std::size_t n_hits = 0;
                // Collect LARGEST hits first (high-value S1 hits!) + smallest hits so large divisors aren't starved!
                for (std::size_t idx = tmp_all_divs.size(); idx > 0 && n_hits < 36; --idx) {
                    const uint64_t d = tmp_all_divs[idx - 1];
                    if (forbid_factor > 0ULL && d == forbid_factor) continue;
                    if (in_P(d)) hits[n_hits++] = {d, 0};
                    else if (in_S1(d) && !is_tabu(d)) hits[n_hits++] = {d, 1};
                }
                for (std::size_t idx = 0; idx < tmp_all_divs.size() && n_hits < hits.size(); ++idx) {
                    const uint64_t d = tmp_all_divs[idx];
                    if (forbid_factor > 0ULL && d == forbid_factor) continue;
                    bool dup = false;
                    for (std::size_t k = 0; k < n_hits; ++k) if (hits[k].d == d) { dup = true; break; }
                    if (dup) continue;
                    if (in_P(d)) hits[n_hits++] = {d, 0};
                    else if (in_S1(d) && !is_tabu(d)) hits[n_hits++] = {d, 1};
                }
                std::sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(n_hits),
                          [](const HitDiv& a, const HitDiv& b) { return a.d < b.d; });
                if (n_hits >= 2) {
                    int d3_full_checks = 0;
                    for (std::size_t i = 0; i < n_hits; ++i) {
                        const uint64_t d1 = hits[i].d;
                        const int c1 = hits[i].cost;
                        const uint64_t rem1 = M / d1;
                        for (std::size_t j = i; j < n_hits; ++j) {
                            const uint64_t d2 = hits[j].d;
                            if (d2 > rem1) break;
                            if ((rem1 % d2) != 0ULL) continue;
                            const uint64_t d3 = rem1 / d2;
                            if (d3 < d2) continue;
                            if (forbid_factor > 0ULL && d3 == forbid_factor) continue;

                            const int c12 = c1 + hits[j].cost;
                            const int cap = current_cap();
                            if (base_tail_ops + c12 + 1 > cap) continue;

                            const uint64_t p12 = d1 * d2;  // <= M <= L
                            if (is_tabu(p12)) continue;
                            const int p12_extra = in_P(p12) ? 0 : 1;

                            const ValClass c3 = classify_fast(d3);
                            if (c3.cost <= 2 && base_tail_ops + c12 + c3.cost + p12_extra <= cap) {
                                if (c3.cost <= 1) {
                                    emit_with_tail({d1, d2, p12, d3}, 0);
                                } else {
                                    emit_with_tail({d1, d2, p12, c3.d2_u, d3}, 0);
                                }
                            } else if (c3.cost > 2 && c12 <= 1 &&
                                       base_tail_ops + c12 + 2 + p12_extra <= cap &&
                                       d3_full_checks < 6) {
                                ++d3_full_checks;
                                uint64_t u3 = 0ULL;
                                if (check_cost2_full(d3, tabu, opts.strict_tabu, u3)) {
                                    emit_with_tail({d1, d2, p12, u3, d3}, 0);
                                }
                            }
                        }
                    }
                }
            }
        };

        // 1. Direct factoring M = N (shift_ops = 0; tail is just {N}, base_tail_ops = 1)
        {
            const uint64_t tail[1] = {N};
            analyze_M(N, tail, 1, 1, 0, true, 0ULL);
        }

        // 2. Build prioritized list of shifts p in P (persistent core -> small -> value-nearest -> diverse!)
        std::vector<std::pair<uint64_t, int>> shifts;  // (p, pressure_score)
        shifts.reserve(static_cast<std::size_t>(opts.max_shifts) + 8);
        StampedU64Set used_p;
        used_p.init(static_cast<std::size_t>(opts.max_shifts) * 2 + 32);

        auto add_shift = [&](uint64_t p, int press) {
            if (static_cast<int>(shifts.size()) >= opts.max_shifts) return;
            if (p == 0ULL || p == N) return;
            if (used_p.insert(p)) shifts.emplace_back(p, press);
        };

        // Priority A: Persistent core & small values in P (lowest register pressure!)
        for (std::size_t i = 0; i < std::min<std::size_t>(24, P_core.size()); ++i) {
            add_shift(P_core[i], 0);
        }
        for (std::size_t i = 0; i < std::min<std::size_t>(20, P_small.size()); ++i) {
            add_shift(P_small[i], P_core_set.contains(P_small[i]) ? 0 : 1);
        }

        // Priority B: Value-nearest p in P around N (dramatically shrinks |N - p|!)
        if (!P_sorted.empty()) {
            auto it = std::lower_bound(P_sorted.begin(), P_sorted.end(), N);
            const int pos = static_cast<int>(it - P_sorted.begin());
            const int nP = static_cast<int>(P_sorted.size());
            for (int d = -8; d <= 8; ++d) {
                const int idx = pos + d;
                if (idx >= 0 && idx < nP) {
                    const uint64_t pv = P_sorted[static_cast<std::size_t>(idx)];
                    add_shift(pv, P_core_set.contains(pv) ? 0 : 1);
                }
            }
        }

        // Priority C: Overlay P values (in Move 7 R&R-2, recently added T_1 intermediates!)
        if (has_overlay) {
            for (uint64_t pv : ov_P) add_shift(pv, 0);
        }

        // Priority D: Remaining core + random diverse samples across all of P!
        for (std::size_t i = 24; i < P_core.size(); ++i) add_shift(P_core[i], 0);
        if (!P_sorted.empty() && static_cast<int>(shifts.size()) < opts.max_shifts) {
            const int nP = static_cast<int>(P_sorted.size());
            if (nP <= opts.max_shifts) {
                for (uint64_t pv : P_sorted) {
                    add_shift(pv, P_core_set.contains(pv) ? 0 : 1);
                }
            } else {
                const int need = opts.max_shifts - static_cast<int>(shifts.size());
                for (int k = 0; k < need * 3 && static_cast<int>(shifts.size()) < opts.max_shifts; ++k) {
                    const uint64_t pv = P_sorted[static_cast<std::size_t>(rng.next_int(nP))];
                    add_shift(pv, P_core_set.contains(pv) ? 0 : 1);
                }
            }
        }

        // Test additive shifts M = N - p, N + p, p - N (tail = {N}, base_tail_ops = 2: M and N)
        const uint64_t tail_N[1] = {N};
        for (std::size_t si = 0; si < shifts.size(); ++si) {
            if (best_cost <= 2 && static_cast<int>(out.size()) >= 2) break;
            const uint64_t p = shifts[si].first;
            const int press = shifts[si].second;
            const bool allow_2lvl = (si < 16);
            if (N > p + 3ULL) {
                analyze_M(N - p, tail_N, 1, 2, press, allow_2lvl, 0ULL);
            }
            if (N <= L - p) {
                analyze_M(N + p, tail_N, 1, 2, press, allow_2lvl, 0ULL);
            }
            if (p > N + 3ULL) {
                analyze_M(p - N, tail_N, 1, 2, press, false, 0ULL);
            }
        }

        // 3. Small exact-division lifts M = d * N and M = d * N +- p (strictly guarded d * N <= L!)
        if (opts.max_div_lifts > 0 && best_cost > 2) {
            int lifts_done = 0;
            for (std::size_t di = 0; di < P_small.size() && lifts_done < opts.max_div_lifts; ++di) {
                const uint64_t d = P_small[di];
                if (d < 2ULL) continue;
                const u128 dN128 = static_cast<u128>(d) * static_cast<u128>(N);
                if (dN128 > static_cast<u128>(L)) break;  // P_small is sorted ascending!
                const uint64_t dN = static_cast<uint64_t>(dN128);
                if (is_tabu(dN)) continue;
                ++lifts_done;
                const int d_press = P_core_set.contains(d) ? 0 : 1;

                // 3a. Exact M = d * N (base_tail_ops = 2: M=dN and N=M/d; forbid trivial factor N!)
                analyze_M(dN, tail_N, 1, 2, d_press, true, N);

                // 3b. Shifted M = d * N +- p (tail = {dN, N}, base_tail_ops = 3: M, dN, N)
                if (current_cap() >= 4 && opts.max_div_shifts > 0) {
                    const uint64_t tail_dN[2] = {dN, N};
                    const std::size_t np = std::min<std::size_t>(
                        static_cast<std::size_t>(opts.max_div_shifts), P_small.size());
                    for (std::size_t pi = 0; pi < np; ++pi) {
                        const uint64_t p = P_small[pi];
                        if (p == 0ULL) continue;
                        if (dN > p + 3ULL) {
                            analyze_M(dN - p, tail_dN, 2, 3, d_press, false, 0ULL);
                        }
                        if (dN <= L - p) {
                            analyze_M(dN + p, tail_dN, 2, 3, d_press, false, 0ULL);
                        }
                    }
                }
            }
        }

        // 4. Tiny S1 shifts M = N +- s1 (e.g. s1 = 1 when 1 not in P; tail = {s1, N}, base_tail_ops = 3)
        if (opts.max_s1_shifts > 0 && current_cap() >= 4 && !S1_small.empty()) {
            const std::size_t ns = std::min<std::size_t>(
                static_cast<std::size_t>(opts.max_s1_shifts), S1_small.size());
            for (std::size_t si = 0; si < ns; ++si) {
                const uint64_t s1 = S1_small[si];
                if (is_tabu(s1)) continue;
                const uint64_t tail_s1[2] = {s1, N};
                if (N > s1 + 3ULL) {
                    analyze_M(N - s1, tail_s1, 2, 3, 1, false, 0ULL);
                }
                if (N <= L - s1) {
                    analyze_M(N + s1, tail_s1, 2, 3, 1, false, 0ULL);
                }
            }
        }

        std::sort(out.begin(), out.end(), [](const CollapseCandidate& a, const CollapseCandidate& b) {
            if (a.cost() != b.cost()) return a.cost() < b.cost();
            return a.pressure_score < b.pressure_score;
        });
        if (static_cast<int>(out.size()) > opts.max_returned) {
            out.resize(static_cast<std::size_t>(opts.max_returned));
        }
        return out;
    }
};

}  // namespace triwalk
