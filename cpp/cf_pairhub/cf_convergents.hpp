#pragma once

// Exact 64-bit / __uint128_t Continued-Fraction Pairwise & 3D LLL Triple
// Shared-Hub Candidate Generators for CF-PairHub.
//
// Mathematical basis (Dirichlet Approximation Theorem):
//   For (T_u, T_v) with T_u >= T_v, continued-fraction convergents and
//   semi-convergents q_u / q_v ~ T_u / T_v yield a shared hub
//   H = floor(T_u / q_u) (and H_min = min(floor(T_u/q_u), floor(T_v/q_v)),
//   which strictly guarantees q_u * H <= value_limit and q_v * H <= value_limit
//   even when max(T) / value_limit > 0.999!) with small residues r_u, r_v.

#include "arith.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cf_pairhub {

struct PairHubCandidate {
    uint64_t q_u = 1;
    uint64_t q_v = 1;
    uint64_t H = 1;
    uint64_t r_u = 0;
    uint64_t r_v = 0;
    bool add_u = true;  // true: T_u = q_u * H + r_u; false: T_u = q_u * H - r_u
    bool add_v = true;  // true: T_v = q_v * H + r_v; false: T_v = q_v * H - r_v
    uint8_t emit_ops = 4;
    uint16_t total_bits = 0;
};

struct TripleHubCandidate {
    std::array<uint64_t, 3> q{1, 1, 1};
    uint64_t H = 1;
    std::array<uint64_t, 3> r{0, 0, 0};
    std::array<bool, 3> is_add{true, true, true};
    uint8_t emit_ops = 6;
    uint16_t total_bits = 0;
};

inline uint8_t count_target_emit_ops(uint64_t q, uint64_t r) noexcept {
    if (q == 1 && r == 0) return 0;
    if (q == 1 || r == 0) return 1;
    return 2;
}

inline bool make_pair_candidate(
    uint64_t T_u,
    uint64_t T_v,
    uint64_t q_u,
    uint64_t q_v,
    uint64_t H,
    uint64_t value_limit,
    uint64_t max_r,
    PairHubCandidate& out) noexcept {
    if (q_u == 0 || q_v == 0 || H == 0 || H > value_limit) return false;
    if (q_u > value_limit || q_v > value_limit) return false;

    uint64_t pu = 0, pv = 0;
    if (!mul_fits(q_u, H, value_limit, pu)) return false;
    if (!mul_fits(q_v, H, value_limit, pv)) return false;

    bool add_u = (T_u >= pu);
    uint64_t r_u = add_u ? (T_u - pu) : (pu - T_u);
    bool add_v = (T_v >= pv);
    uint64_t r_v = add_v ? (T_v - pv) : (pv - T_v);

    if (r_u > max_r || r_v > max_r) return false;
    if (r_u > value_limit || r_v > value_limit) return false;

    out.q_u = q_u;
    out.q_v = q_v;
    out.H = H;
    out.r_u = r_u;
    out.r_v = r_v;
    out.add_u = add_u;
    out.add_v = add_v;
    out.emit_ops = static_cast<uint8_t>(count_target_emit_ops(q_u, r_u) +
                                        count_target_emit_ops(q_v, r_v));
    out.total_bits = static_cast<uint16_t>(
        bit_len(H) + (q_u > 1 ? bit_len(q_u) : 0) + (q_v > 1 ? bit_len(q_v) : 0) +
        (r_u > 0 ? bit_len(r_u) : 0) + (r_v > 0 ? bit_len(r_v) : 0));
    return true;
}

// Generate all useful continued-fraction convergents and semi-convergents for (T_u, T_v).
// Optional sorted `v_small` (values <= max_q from live pool V) enables exact 0-cost
// semi-convergent targeting where q_u or q_v lands directly inside V.
inline std::vector<PairHubCandidate> generate_cf_pair_candidates(
    uint64_t T_u_orig,
    uint64_t T_v_orig,
    uint64_t value_limit,
    int max_q_bits = 26,
    int max_out = 160,
    const std::vector<uint64_t>* v_small = nullptr) {
    std::vector<PairHubCandidate> raw;
    if (T_u_orig == 0 || T_v_orig == 0 || T_u_orig == T_v_orig) return raw;

    const bool swapped = (T_u_orig < T_v_orig);
    const uint64_t T_a = swapped ? T_v_orig : T_u_orig;
    const uint64_t T_b = swapped ? T_u_orig : T_v_orig;

    const int eff_q_bits = std::clamp(max_q_bits, 8, 30);
    const uint64_t max_q = uint64_t{1} << eff_q_bits;
    const uint64_t max_r = (eff_q_bits + 4 < 62)
                               ? (uint64_t{1} << (eff_q_bits + 4))
                               : value_limit;

    raw.reserve(512);

    auto emit_pair_q = [&](uint64_t qa, uint64_t qb) {
        if (qa == 0 || qb == 0 || qa > max_q || qb > max_q) return;
        const uint64_t Ha = T_a / qa;
        const uint64_t Hb = T_b / qb;
        const uint64_t Hmin = std::min(Ha, Hb);

        uint64_t hubs[7];
        int nh = 0;
        auto push_h = [&](uint64_t h) {
            if (h == 0) return;
            for (int i = 0; i < nh; ++i) {
                if (hubs[i] == h) return;
            }
            if (nh < 7) hubs[nh++] = h;
        };

        push_h(Hmin);
        push_h(Ha);
        push_h(Hb);
        if (Ha < value_limit) push_h(Ha + 1);
        if (Hb < value_limit) push_h(Hb + 1);
        if (Ha != Hb) push_h(Hmin + (std::max(Ha, Hb) - Hmin) / 2);
        if (Hmin > 1) push_h(Hmin - 1);

        for (int i = 0; i < nh; ++i) {
            PairHubCandidate c;
            if (make_pair_candidate(T_a, T_b, qa, qb, hubs[i], value_limit, max_r, c)) {
                raw.push_back(c);
            }
        }
    };

    // 1. Direct shared-difference / integer-quotient shortcuts (q_b == 1, H = T_b)
    {
        PairHubCandidate c;
        // Exact difference: T_a = T_b + (T_a - T_b)
        if (make_pair_candidate(T_a, T_b, 1, 1, T_b, value_limit, value_limit, c)) {
            raw.push_back(c);
        }
        uint64_t q0 = T_a / T_b;
        if (q0 >= 1 && q0 <= max_q) {
            if (make_pair_candidate(T_a, T_b, q0, 1, T_b, value_limit, max_r, c)) {
                raw.push_back(c);
            }
            if (q0 + 1 <= max_q &&
                make_pair_candidate(T_a, T_b, q0 + 1, 1, T_b, value_limit, max_r, c)) {
                raw.push_back(c);
            }
        }
    }

    // 2. Exact Euclidean continued fraction expansion of T_a / T_b
    uint64_t num = T_a;
    uint64_t den = T_b;
    uint64_t p_m2 = 0, p_m1 = 1;
    uint64_t q_m2 = 1, q_m1 = 0;

    for (int step = 0; step < 96 && den > 0; ++step) {
        const uint64_t a_k = num / den;
        const uint64_t rem = num % den;
        num = den;
        den = rem;

        // Semi-convergents: m * p_{k-1} + p_{k-2} / m * q_{k-1} + q_{k-2} for m in [1, a_k - 1]
        if (step >= 1 && a_k > 1 && p_m1 > 0 && q_m1 > 0) {
            uint64_t m_max_p = (p_m2 < max_q) ? ((max_q - p_m2) / p_m1) : 0;
            uint64_t m_max_q = (q_m2 < max_q) ? ((max_q - q_m2) / q_m1) : 0;
            uint64_t m_lim = std::min({a_k - 1, m_max_p, m_max_q});

            if (m_lim >= 1) {
                if (m_lim <= 48) {
                    for (uint64_t m = 1; m <= m_lim; ++m) {
                        emit_pair_q(m * p_m1 + p_m2, m * q_m1 + q_m2);
                    }
                } else {
                    // Dense near ends + geometric progression in the middle
                    for (uint64_t m = 1; m <= 16 && m <= m_lim; ++m) {
                        emit_pair_q(m * p_m1 + p_m2, m * q_m1 + q_m2);
                    }
                    for (uint64_t m = (m_lim > 16 ? m_lim - 15 : 17); m <= m_lim; ++m) {
                        emit_pair_q(m * p_m1 + p_m2, m * q_m1 + q_m2);
                    }
                    uint64_t m = 20;
                    while (m + 16 < m_lim) {
                        emit_pair_q(m * p_m1 + p_m2, m * q_m1 + q_m2);
                        uint64_t next_m = m + std::max<uint64_t>(1, m / 3);
                        if (next_m <= m) break;
                        m = next_m;
                    }
                    // Exact V-hit semi-convergents: check if any v in v_small lands directly on qa or qb
                    if (v_small != nullptr && !v_small->empty()) {
                        for (uint64_t v : *v_small) {
                            if (v > p_m2 && (v - p_m2) % p_m1 == 0) {
                                uint64_t mv = (v - p_m2) / p_m1;
                                if (mv >= 1 && mv <= m_lim) {
                                    emit_pair_q(mv * p_m1 + p_m2, mv * q_m1 + q_m2);
                                }
                            }
                            if (v > q_m2 && (v - q_m2) % q_m1 == 0) {
                                uint64_t mv = (v - q_m2) / q_m1;
                                if (mv >= 1 && mv <= m_lim) {
                                    emit_pair_q(mv * p_m1 + p_m2, mv * q_m1 + q_m2);
                                }
                            }
                        }
                    }
                }
            }
        }

        u128 p_cur128 = static_cast<u128>(a_k) * p_m1 + p_m2;
        u128 q_cur128 = static_cast<u128>(a_k) * q_m1 + q_m2;
        if (p_cur128 > max_q || q_cur128 > max_q) break;

        uint64_t p_cur = static_cast<uint64_t>(p_cur128);
        uint64_t q_cur = static_cast<uint64_t>(q_cur128);

        emit_pair_q(p_cur, q_cur);

        // Also test small multiples 2x, 3x of convergents if still <= max_q (can land in V or D1)
        if (p_cur * 2 <= max_q && q_cur * 2 <= max_q) {
            emit_pair_q(p_cur * 2, q_cur * 2);
        }
        if (p_cur * 3 <= max_q && q_cur * 3 <= max_q) {
            emit_pair_q(p_cur * 3, q_cur * 3);
        }

        p_m2 = p_m1;
        p_m1 = p_cur;
        q_m2 = q_m1;
        q_m1 = q_cur;
    }

    // Deduplicate by (q_u, q_v, H)
    std::sort(raw.begin(), raw.end(), [](const PairHubCandidate& x, const PairHubCandidate& y) {
        if (x.q_u != y.q_u) return x.q_u < y.q_u;
        if (x.q_v != y.q_v) return x.q_v < y.q_v;
        return x.H < y.H;
    });
    raw.erase(std::unique(raw.begin(), raw.end(), [](const PairHubCandidate& x, const PairHubCandidate& y) {
        return x.q_u == y.q_u && x.q_v == y.q_v && x.H == y.H;
    }), raw.end());

    // Sort by quality: bit-sum + emit_ops*2 penalty (favors tight Dirichlet approximations)
    std::sort(raw.begin(), raw.end(), [](const PairHubCandidate& x, const PairHubCandidate& y) {
        int sx = static_cast<int>(x.total_bits) + static_cast<int>(x.emit_ops) * 2;
        int sy = static_cast<int>(y.total_bits) + static_cast<int>(y.emit_ops) * 2;
        if (sx != sy) return sx < sy;
        return x.H < y.H;
    });

    if (static_cast<int>(raw.size()) > max_out) {
        raw.resize(static_cast<std::size_t>(max_out));
    }

    // Unswap back to caller's (u, v) order
    if (swapped) {
        for (auto& c : raw) {
            std::swap(c.q_u, c.q_v);
            std::swap(c.r_u, c.r_v);
            std::swap(c.add_u, c.add_v);
        }
    }
    return raw;
}

// ============================================================================
// Exact-Unimodular 3D LLL Simultaneous Diophantine Hub Generator (k = 3)
// ============================================================================
// Finds small positive integer triples (q0, q1, q2) and shared hub H such that
// T_m = q_m * H +/- r_m for m = 0, 1, 2 with q_m * H <= value_limit.

inline std::vector<TripleHubCandidate> generate_lll3_triple_candidates(
    const std::array<uint64_t, 3>& T_orig,
    uint64_t value_limit,
    int max_q_bits = 26,
    int max_out = 48) {
    std::vector<TripleHubCandidate> raw;
    if (T_orig[0] == 0 || T_orig[1] == 0 || T_orig[2] == 0) return raw;

    // Sort descending while remembering permutation
    std::array<int, 3> perm{0, 1, 2};
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return T_orig[a] > T_orig[b]; });
    const uint64_t T0 = T_orig[perm[0]];
    const uint64_t T1 = T_orig[perm[1]];
    const uint64_t T2 = T_orig[perm[2]];
    if (T0 == 0 || T1 == 0 || T2 == 0) return raw;

    const int eff_q_bits = std::clamp(max_q_bits, 8, 28);
    const uint64_t max_q = uint64_t{1} << eff_q_bits;
    const uint64_t max_r = (eff_q_bits + 4 < 62)
                               ? (uint64_t{1} << (eff_q_bits + 4))
                               : value_limit;

    auto try_triple_q = [&](int64_t sq0, int64_t sq1, int64_t sq2) {
        if (sq0 < 0) {
            sq0 = -sq0;
            sq1 = -sq1;
            sq2 = -sq2;
        }
        if (sq0 <= 0 || sq1 <= 0 || sq2 <= 0) return;
        uint64_t q0 = static_cast<uint64_t>(sq0);
        uint64_t q1 = static_cast<uint64_t>(sq1);
        uint64_t q2 = static_cast<uint64_t>(sq2);
        if (q0 > max_q || q1 > max_q || q2 > max_q) return;

        uint64_t h0 = T0 / q0;
        uint64_t h1 = T1 / q1;
        uint64_t h2 = T2 / q2;
        uint64_t hmin = std::min({h0, h1, h2});
        uint64_t hubs[5] = {hmin, h0, h1, h2, (hmin < value_limit ? hmin + 1 : hmin)};

        for (int hi = 0; hi < 5; ++hi) {
            uint64_t H = hubs[hi];
            if (H == 0 || H > value_limit) continue;
            bool dup = false;
            for (int prev = 0; prev < hi; ++prev) {
                if (hubs[prev] == H) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            uint64_t p0 = 0, p1 = 0, p2 = 0;
            if (!mul_fits(q0, H, value_limit, p0)) continue;
            if (!mul_fits(q1, H, value_limit, p1)) continue;
            if (!mul_fits(q2, H, value_limit, p2)) continue;

            bool a0 = (T0 >= p0), a1 = (T1 >= p1), a2 = (T2 >= p2);
            uint64_t r0 = a0 ? (T0 - p0) : (p0 - T0);
            uint64_t r1 = a1 ? (T1 - p1) : (p1 - T1);
            uint64_t r2 = a2 ? (T2 - p2) : (p2 - T2);
            if (r0 > max_r || r1 > max_r || r2 > max_r) continue;

            TripleHubCandidate c;
            c.H = H;
            c.q[perm[0]] = q0;
            c.q[perm[1]] = q1;
            c.q[perm[2]] = q2;
            c.r[perm[0]] = r0;
            c.r[perm[1]] = r1;
            c.r[perm[2]] = r2;
            c.is_add[perm[0]] = a0;
            c.is_add[perm[1]] = a1;
            c.is_add[perm[2]] = a2;
            c.emit_ops = static_cast<uint8_t>(
                count_target_emit_ops(q0, r0) +
                count_target_emit_ops(q1, r1) +
                count_target_emit_ops(q2, r2));
            c.total_bits = static_cast<uint16_t>(
                bit_len(H) +
                (q0 > 1 ? bit_len(q0) : 0) + (q1 > 1 ? bit_len(q1) : 0) + (q2 > 1 ? bit_len(q2) : 0) +
                (r0 > 0 ? bit_len(r0) : 0) + (r1 > 0 ? bit_len(r1) : 0) + (r2 > 0 ? bit_len(r2) : 0));
            raw.push_back(c);
        }
    };

    // Scale sweep for simultaneous Diophantine approximation
    const std::array<long double, 6> scales = {
        static_cast<long double>(uint64_t{1} << 12),
        static_cast<long double>(uint64_t{1} << 18),
        static_cast<long double>(uint64_t{1} << 24),
        static_cast<long double>(uint64_t{1} << 30),
        static_cast<long double>(uint64_t{1} << 36),
        static_cast<long double>(uint64_t{1} << 42)
    };

    const long double invT0 = 1.0L / static_cast<long double>(T0);

    for (long double M : scales) {
        // Exact unimodular coordinates U[i] = (q0, q1, q2)
        int64_t U[3][3] = {
            {1, 0, 0},
            {0, 1, 0},
            {0, 0, 1}
        };
        long double B[3][3];
        auto refresh_row = [&](int r) {
            i128 e1 = static_cast<i128>(U[r][0]) * static_cast<i128>(T1) -
                      static_cast<i128>(U[r][1]) * static_cast<i128>(T0);
            i128 e2 = static_cast<i128>(U[r][0]) * static_cast<i128>(T2) -
                      static_cast<i128>(U[r][2]) * static_cast<i128>(T0);
            B[r][0] = static_cast<long double>(U[r][0]);
            B[r][1] = M * (static_cast<long double>(e1) * invT0);
            B[r][2] = M * (static_cast<long double>(e2) * invT0);
        };
        for (int r = 0; r < 3; ++r) refresh_row(r);

        // 3x3 LLL with Lovasz delta = 0.99
        long double Bstar[3][3] = {};
        long double mu[3][3] = {};
        long double norm2[3] = {};

        auto compute_gs = [&]() {
            for (int i = 0; i < 3; ++i) {
                for (int c = 0; c < 3; ++c) Bstar[i][c] = B[i][c];
                for (int j = 0; j < i; ++j) {
                    long double dot = B[i][0] * Bstar[j][0] + B[i][1] * Bstar[j][1] + B[i][2] * Bstar[j][2];
                    mu[i][j] = (norm2[j] > 1e-30L) ? (dot / norm2[j]) : 0.0L;
                    for (int c = 0; c < 3; ++c) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
                }
                norm2[i] = Bstar[i][0] * Bstar[i][0] + Bstar[i][1] * Bstar[i][1] + Bstar[i][2] * Bstar[i][2];
            }
        };

        compute_gs();
        int k = 1;
        for (int iter = 0; iter < 80 && k < 3; ++iter) {
            for (int j = k - 1; j >= 0; --j) {
                if (std::fabs(mu[k][j]) > 0.5L) {
                    long double r_ld = std::llround(mu[k][j]);
                    if (std::fabs(r_ld) > 1e15L) continue;
                    int64_t q = static_cast<int64_t>(r_ld);
                    if (q != 0) {
                        bool overflow = false;
                        for (int c = 0; c < 3; ++c) {
                            i128 nv = static_cast<i128>(U[k][c]) - static_cast<i128>(q) * U[j][c];
                            if (nv > 1000000000000LL || nv < -1000000000000LL) {
                                overflow = true;
                                break;
                            }
                        }
                        if (!overflow) {
                            for (int c = 0; c < 3; ++c) U[k][c] -= q * U[j][c];
                            refresh_row(k);
                            compute_gs();
                        }
                    }
                }
            }
            if (norm2[k] >= (0.99L - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
                ++k;
            } else {
                for (int c = 0; c < 3; ++c) {
                    std::swap(U[k][c], U[k - 1][c]);
                    std::swap(B[k][c], B[k - 1][c]);
                }
                compute_gs();
                k = std::max(k - 1, 1);
            }
        }

        for (int r = 0; r < 3; ++r) {
            try_triple_q(U[r][0], U[r][1], U[r][2]);
        }
        // Small combinations of the two shortest reduced basis vectors
        for (int s1 = -1; s1 <= 1; ++s1) {
            for (int s2 = -1; s2 <= 1; ++s2) {
                if (s1 == 0 && s2 == 0) continue;
                try_triple_q(
                    s1 * U[0][0] + s2 * U[1][0],
                    s1 * U[0][1] + s2 * U[1][1],
                    s1 * U[0][2] + s2 * U[1][2]);
            }
        }
    }

    // Deduplicate by (q, H)
    std::sort(raw.begin(), raw.end(), [](const TripleHubCandidate& x, const TripleHubCandidate& y) {
        if (x.q != y.q) return x.q < y.q;
        return x.H < y.H;
    });
    raw.erase(std::unique(raw.begin(), raw.end(), [](const TripleHubCandidate& x, const TripleHubCandidate& y) {
        return x.q == y.q && x.H == y.H;
    }), raw.end());

    std::sort(raw.begin(), raw.end(), [](const TripleHubCandidate& x, const TripleHubCandidate& y) {
        int sx = static_cast<int>(x.total_bits) + static_cast<int>(x.emit_ops) * 2;
        int sy = static_cast<int>(y.total_bits) + static_cast<int>(y.emit_ops) * 2;
        if (sx != sy) return sx < sy;
        return x.H < y.H;
    });

    if (static_cast<int>(raw.size()) > max_out) {
        raw.resize(static_cast<std::size_t>(max_out));
    }
    return raw;
}

}  // namespace cf_pairhub
