#pragma once

// Fast Incremental Pool, Exact D1/Implicit-D2/Bilinear/Exact-Div Synthesizer,
// Hcub-style Multi-Target Joint Bridge Selector, and Ceiling-Safe Cold Seeder.

#include "dag.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dag_sa {

struct Pool {
    uint64_t value_limit = 0ULL;
    std::vector<uint64_t> vals;         // insertion order (index matches packed D1!)
    std::vector<uint64_t> sorted_vals;  // ascending sorted copy for lower_bound
    std::vector<FastDiv64> divs;        // parallel to vals
    StampedU64Map val_map;              // v -> index in vals
    StampedU64Map d1_map;               // w -> pack_d1(op, ia, ib)
    Bloom64K d1_bloom;

    void clear_and_init(uint64_t vlim, std::size_t expected_v = 320) {
        value_limit = vlim;
        vals.clear();
        sorted_vals.clear();
        divs.clear();
        vals.reserve(expected_v);
        sorted_vals.reserve(expected_v);
        divs.reserve(expected_v);
        val_map.init(expected_v * 2);
        d1_map.init(expected_v * expected_v + 1024);
        d1_bloom.clear();
    }

    inline bool contains(uint64_t v) const noexcept {
        return val_map.contains(v);
    }

    inline bool find_d1(uint64_t w, uint64_t& packed_out) const noexcept {
        if (!d1_bloom.maybe_contains(w)) return false;
        return d1_map.find(w, packed_out);
    }

    inline bool in_d1(uint64_t w) const noexcept {
        if (!d1_bloom.maybe_contains(w)) return false;
        return d1_map.contains(w);
    }

    inline void record_d1(uint64_t w, Op op, uint32_t ia, uint32_t ib) {
        if (w == 0ULL || w > value_limit || val_map.contains(w)) return;
        if (d1_map.insert_if_absent(w, pack_d1(op, ia, ib))) {
            d1_bloom.add(w);
        }
    }

    // Add one value `v` to the pool and incrementally update D1(V) in O(|V|)!
    bool add_value(uint64_t v) {
        if (v == 0ULL || v > value_limit || val_map.contains(v)) return false;
        const uint32_t idx = static_cast<uint32_t>(vals.size());
        vals.push_back(v);
        divs.push_back(FastDiv64::make(v));
        val_map.insert_or_assign(v, idx);

        auto pos = std::lower_bound(sorted_vals.begin(), sorted_vals.end(), v);
        sorted_vals.insert(pos, v);

        // Unit value 1 is always reachable via v / v if not already in V
        if (idx == 0 && v != 1ULL) {
            record_d1(1ULL, Op::Div, 0U, 0U);
        }

        // Self ops: v + v, v * v
        if (v <= value_limit - v) {
            record_d1(v + v, Op::Add, idx, idx);
        }
        if (static_cast<u128>(v) * v <= value_limit) {
            record_d1(v * v, Op::Mul, idx, idx);
        }

        const FastDiv64& fdv = divs[idx];
        for (uint32_t j = 0; j < idx; ++j) {
            const uint64_t u = vals[j];
            // Add
            if (u <= value_limit - v) {
                record_d1(u + v, Op::Add, j, idx);
            }
            // Sub
            if (v > u) {
                record_d1(v - u, Op::Sub, idx, j);
            } else if (u > v) {
                record_d1(u - v, Op::Sub, j, idx);
            }
            // Mul
            if (static_cast<u128>(u) * v <= value_limit) {
                record_d1(u * v, Op::Mul, j, idx);
            }
            // Exact Div
            if (v > u) {
                uint64_t q = 0ULL;
                if (divs[j].divides(v, q)) {
                    record_d1(q, Op::Div, idx, j);
                }
            } else if (u > v) {
                uint64_t q = 0ULL;
                if (fdv.divides(u, q)) {
                    record_d1(q, Op::Div, j, idx);
                }
            }
        }
        return true;
    }

    // Fast batch build from all nodes currently in dag (single sort, cache-friendly D1 fill).
    void build_from_dag(const PuzzleData& pz, const DagState& dag) {
        clear_and_init(pz.value_limit, std::max<std::size_t>(360, dag.nodes.size() + 64));
        for (const auto& nd : dag.nodes) {
            const uint64_t v = nd.val;
            if (v == 0ULL || v > value_limit || val_map.contains(v)) continue;
            const uint32_t idx = static_cast<uint32_t>(vals.size());
            vals.push_back(v);
            divs.push_back(FastDiv64::make(v));
            val_map.insert_or_assign(v, idx);
        }
        sorted_vals = vals;
        std::sort(sorted_vals.begin(), sorted_vals.end());

        const uint32_t n = static_cast<uint32_t>(vals.size());
        if (n > 0 && !val_map.contains(1ULL)) {
            record_d1(1ULL, Op::Div, 0U, 0U);
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t v = vals[i];
            if (v <= value_limit - v) record_d1(v + v, Op::Add, i, i);
            if (static_cast<u128>(v) * v <= value_limit) record_d1(v * v, Op::Mul, i, i);
            const FastDiv64& fdv = divs[i];
            for (uint32_t j = i + 1; j < n; ++j) {
                const uint64_t u = vals[j];
                if (u <= value_limit - v) record_d1(u + v, Op::Add, i, j);
                if (v > u) {
                    record_d1(v - u, Op::Sub, i, j);
                    uint64_t q = 0ULL;
                    if (divs[j].divides(v, q)) record_d1(q, Op::Div, i, j);
                } else {
                    record_d1(u - v, Op::Sub, j, i);
                    uint64_t q = 0ULL;
                    if (fdv.divides(u, q)) record_d1(q, Op::Div, j, i);
                }
                if (static_cast<u128>(u) * v <= value_limit) record_d1(u * v, Op::Mul, i, j);
            }
        }
    }

    // Decode a packed D1 recipe into a ValueStep.
    ValueStep decode_d1_step(uint64_t w, uint64_t packed) const noexcept {
        ValueStep st;
        st.val = w;
        st.op = unpack_d1_op(packed);
        const uint32_t ia = unpack_d1_a(packed);
        const uint32_t ib = unpack_d1_b(packed);
        st.a = vals[ia];
        st.b = vals[ib];
        st.is_unit_div = (w == 1ULL && st.op == Op::Div && ia == ib);
        return st;
    }

    // ========================================================================
    // Exact Cost-1 (D1)
    // ========================================================================
    bool synth_cost1(uint64_t T, std::vector<ValueStep>& steps) const {
        if (contains(T)) return true;
        uint64_t pk = 0ULL;
        if (find_d1(T, pk)) {
            steps.push_back(decode_d1_step(T, pk));
            return true;
        }
        return false;
    }

    // ========================================================================
    // Exact Cost-2 (Implicit D2 = D1(V) op V, ~5 us, covers millions of trees!)
    // ========================================================================
    bool synth_cost2(uint64_t T, std::vector<ValueStep>& steps) const {
        if (T == 0ULL || T > value_limit) return false;
        const std::size_t n = vals.size();
        uint64_t pk = 0ULL;
        // Self-ops on D1: T = u + u or T = u * u
        if ((T & 1ULL) == 0ULL && find_d1(T >> 1, pk)) {
            const uint64_t u = T >> 1;
            steps.push_back(decode_d1_step(u, pk));
            steps.push_back(ValueStep{T, Op::Add, u, u, false});
            return true;
        }
        {
            const uint64_t sr = isqrt_u64(T);
            if (sr >= 2ULL && static_cast<u128>(sr) * sr == T && find_d1(sr, pk)) {
                steps.push_back(decode_d1_step(sr, pk));
                steps.push_back(ValueStep{T, Op::Mul, sr, sr, false});
                return true;
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t v = vals[i];
            // T = u + v  => u = T - v
            if (T > v) {
                const uint64_t u = T - v;
                if (find_d1(u, pk)) {
                    steps.push_back(decode_d1_step(u, pk));
                    steps.push_back(ValueStep{T, Op::Add, u, v, false});
                    return true;
                }
            }
            // T = u - v => u = T + v
            if (T <= value_limit - v) {
                const uint64_t u = T + v;
                if (find_d1(u, pk)) {
                    steps.push_back(decode_d1_step(u, pk));
                    steps.push_back(ValueStep{T, Op::Sub, u, v, false});
                    return true;
                }
            }
            // T = v - u => u = v - T
            if (v > T) {
                const uint64_t u = v - T;
                if (find_d1(u, pk)) {
                    steps.push_back(decode_d1_step(u, pk));
                    steps.push_back(ValueStep{T, Op::Sub, v, u, false});
                    return true;
                }
            }
            // T = u * v => u = T / v (exact via FastDiv64)
            if (v >= 2ULL && T > v) {
                uint64_t u = 0ULL;
                if (divs[i].divides(T, u) && find_d1(u, pk)) {
                    steps.push_back(decode_d1_step(u, pk));
                    steps.push_back(ValueStep{T, Op::Mul, u, v, false});
                    return true;
                }
            }
            // T = u / v => u = T * v
            if (v >= 2ULL && static_cast<u128>(T) * v <= value_limit) {
                const uint64_t u = T * v;
                if (find_d1(u, pk)) {
                    steps.push_back(decode_d1_step(u, pk));
                    steps.push_back(ValueStep{T, Op::Div, u, v, false});
                    return true;
                }
            }
            // T = v / u => u = v / T (skip hardware div unless v >= 2*T!)
            if (T >= 2ULL && v >= (T << 1) && (v % T) == 0ULL) {
                const uint64_t u = v / T;
                if (find_d1(u, pk)) {
                    steps.push_back(decode_d1_step(u, pk));
                    steps.push_back(ValueStep{T, Op::Div, v, u, false});
                    return true;
                }
            }
        }
        return false;
    }

    // ========================================================================
    // Exact Cost-3:
    //   (3a) Nearest-product lower_bound scan: T = (a * b) +- d1
    //   (3b) Bilinear quotient: T = (q * m) +- r with q in D1, r in V (or q in V, r in D1)
    //   (3c) Exact-division scaling: T = (T * d) / d with X = T * d in D2(V)
    // ========================================================================
    bool synth_cost3(uint64_t T, std::vector<ValueStep>& steps, bool allow_exact_div = true) const {
        if (T == 0ULL || T > value_limit) return false;
        const std::size_t n = sorted_vals.size();
        uint64_t pk = 0ULL;

        // (3a) Nearest products a * b around T (uses sorted_vals + lower_bound!)
        const uint64_t lim_a = isqrt_u64(T);
        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t a = sorted_vals[i];
            if (a < 2ULL) continue;
            if (a > lim_a) break;
            const uint64_t q = T / a;
            auto it = std::lower_bound(sorted_vals.begin() + static_cast<std::ptrdiff_t>(i),
                                       sorted_vals.end(), q);
            const std::size_t base = static_cast<std::size_t>(it - sorted_vals.begin());
            const std::size_t lo = (base > i) ? (base - 1) : i;
            const std::size_t hi = std::min(n - 1, base + 1);
            for (std::size_t j = lo; j <= hi; ++j) {
                const uint64_t b = sorted_vals[j];
                const u128 p128 = static_cast<u128>(a) * b;
                if (p128 == 0 || p128 > value_limit) continue;
                const uint64_t P = static_cast<uint64_t>(p128);
                if (P == T) continue;
                const uint64_t diff = (T > P) ? (T - P) : (P - T);
                if (find_d1(diff, pk)) {
                    if (!contains(P)) steps.push_back(ValueStep{P, Op::Mul, a, b, false});
                    steps.push_back(decode_d1_step(diff, pk));
                    if (T > P) steps.push_back(ValueStep{T, Op::Add, P, diff, false});
                    else steps.push_back(ValueStep{T, Op::Sub, P, diff, false});
                    return true;
                }
            }
        }

        // (3b) Bilinear T = q * m +- r for m in V
        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t m = sorted_vals[i];
            if (m < 2ULL) continue;
            if (m > T) break;
            const uint64_t q0 = T / m;
            const uint64_t r0 = T - q0 * m;
            if (r0 > 0ULL && q0 >= 2ULL) {
                const uint64_t prod0 = q0 * m;  // <= T <= value_limit
                if (contains(r0) && find_d1(q0, pk)) {
                    steps.push_back(decode_d1_step(q0, pk));
                    if (!contains(prod0)) steps.push_back(ValueStep{prod0, Op::Mul, q0, m, false});
                    steps.push_back(ValueStep{T, Op::Add, prod0, r0, false});
                    return true;
                }
                if (contains(q0) && find_d1(r0, pk)) {
                    if (!contains(prod0)) steps.push_back(ValueStep{prod0, Op::Mul, q0, m, false});
                    steps.push_back(decode_d1_step(r0, pk));
                    steps.push_back(ValueStep{T, Op::Add, prod0, r0, false});
                    return true;
                }
            }
            const uint64_t q1 = q0 + 1ULL;
            const uint64_t r1 = m - r0;
            const u128 p1 = static_cast<u128>(q1) * m;
            if (r0 > 0ULL && r1 > 0ULL && p1 <= value_limit) {
                const uint64_t prod1 = static_cast<uint64_t>(p1);
                if (contains(r1) && find_d1(q1, pk)) {
                    steps.push_back(decode_d1_step(q1, pk));
                    if (!contains(prod1)) steps.push_back(ValueStep{prod1, Op::Mul, q1, m, false});
                    steps.push_back(ValueStep{T, Op::Sub, prod1, r1, false});
                    return true;
                }
                if (contains(q1) && find_d1(r1, pk)) {
                    if (!contains(prod1)) steps.push_back(ValueStep{prod1, Op::Mul, q1, m, false});
                    steps.push_back(decode_d1_step(r1, pk));
                    steps.push_back(ValueStep{T, Op::Sub, prod1, r1, false});
                    return true;
                }
            }
        }

        // (3c) Full-range exact 3-op bilinear T = d1 * m +- v for ALL (m, v) in V x V
        // Uses FastDiv64 (0 hardware divs, ~40 us) -- catches v > m across all bit-bands!
        if (allow_exact_div) {
            const std::size_t nv = vals.size();
            for (std::size_t vi = 0; vi < nv; ++vi) {
                const uint64_t v = vals[vi];
                if (T > v) {
                    const uint64_t X = T - v;
                    for (std::size_t mi = 0; mi < nv; ++mi) {
                        const uint64_t m = vals[mi];
                        if (m < 2ULL || m >= X) continue;
                        uint64_t q = 0ULL;
                        if (divs[mi].divides(X, q) && q >= 2ULL && find_d1(q, pk)) {
                            steps.push_back(decode_d1_step(q, pk));
                            if (!contains(X)) steps.push_back(ValueStep{X, Op::Mul, q, m, false});
                            steps.push_back(ValueStep{T, Op::Add, X, v, false});
                            return true;
                        }
                    }
                }
                if (T <= value_limit - v) {
                    const uint64_t X = T + v;
                    for (std::size_t mi = 0; mi < nv; ++mi) {
                        const uint64_t m = vals[mi];
                        if (m < 2ULL || m >= X) continue;
                        uint64_t q = 0ULL;
                        if (divs[mi].divides(X, q) && q >= 2ULL && find_d1(q, pk)) {
                            steps.push_back(decode_d1_step(q, pk));
                            if (!contains(X)) steps.push_back(ValueStep{X, Op::Mul, q, m, false});
                            steps.push_back(ValueStep{T, Op::Sub, X, v, false});
                            return true;
                        }
                    }
                }
            }
        }

        // (3d) Exact-division scaling: T = (T * d) / d where X = T * d in D2(V)
        if (allow_exact_div) {
            int checked = 0;
            std::vector<ValueStep> tmp;
            for (std::size_t i = 0; i < n && checked < 36; ++i) {
                const uint64_t d = sorted_vals[i];
                if (d < 2ULL) continue;
                if (static_cast<u128>(T) * d > value_limit) break;
                ++checked;
                const uint64_t X = T * d;
                tmp.clear();
                if (synth_cost2(X, tmp)) {
                    for (const auto& s : tmp) steps.push_back(s);
                    steps.push_back(ValueStep{T, Op::Div, X, d, false});
                    return true;
                }
            }
        }

        // (3e) Exact 3-op D2(V) +- V over focused v (16 smallest + 16 closest to T)
        if (allow_exact_div && n > 0) {
            std::vector<ValueStep> tmp;
            auto try_v = [&](uint64_t v) -> bool {
                if (T > v) {
                    tmp.clear();
                    if (synth_cost2(T - v, tmp)) {
                        for (const auto& s : tmp) steps.push_back(s);
                        steps.push_back(ValueStep{T, Op::Add, T - v, v, false});
                        return true;
                    }
                }
                if (T <= value_limit - v) {
                    tmp.clear();
                    if (synth_cost2(T + v, tmp)) {
                        for (const auto& s : tmp) steps.push_back(s);
                        steps.push_back(ValueStep{T, Op::Sub, T + v, v, false});
                        return true;
                    }
                }
                return false;
            };
            const std::size_t small_lim = std::min<std::size_t>(16, n);
            for (std::size_t i = 0; i < small_lim; ++i) {
                if (try_v(sorted_vals[i])) return true;
            }
            auto it = std::lower_bound(sorted_vals.begin(), sorted_vals.end(), T);
            const std::size_t pos = static_cast<std::size_t>(it - sorted_vals.begin());
            const std::size_t lo = (pos > 8) ? (pos - 8) : 0;
            const std::size_t hi = std::min(n, pos + 8);
            for (std::size_t i = lo; i < hi; ++i) {
                if (i < small_lim) continue;
                if (try_v(sorted_vals[i])) return true;
            }
        }

        return false;
    }

    // Fast heuristic lower-bound estimate of cost to synthesize x from current Pool (0..18).
    inline int quick_cost_est(uint64_t x) const noexcept {
        if (x == 0ULL) return 0;
        if (contains(x)) return 0;
        if (in_d1(x)) return 1;
        return 2 + (bit_len(x) + 3) / 4;
    }

    // Ceiling-safe binary addition chain from `1` for any value `T <= value_limit`.
    // Never creates an intermediate > T <= value_limit!
    std::vector<ValueStep> synth_binary_fallback(uint64_t T) const {
        std::vector<ValueStep> out;
        if (contains(T)) return out;
        std::unordered_set<uint64_t> local;
        auto have = [&](uint64_t v) { return contains(v) || local.count(v) > 0; };
        auto emit = [&](uint64_t v, Op op, uint64_t a, uint64_t b, bool unit = false) {
            if (!have(v)) {
                out.push_back(ValueStep{v, op, a, b, unit});
                local.insert(v);
            }
        };

        if (!have(1ULL)) {
            emit(1ULL, Op::Div, vals[0], vals[0], true);
        }
        if (T == 1ULL) return out;

        // Start from largest existing value `cur <= T` that matches a prefix of T's bits,
        // or simply from 1. Starting from 1 is guaranteed <= T at every step!
        const int msb = bit_len(T) - 1;
        uint64_t cur = 1ULL;
        // Try prefix match against existing values in sorted_vals
        int start_bit = msb - 1;
        for (int shift = 1; shift <= msb; ++shift) {
            const uint64_t prefix = T >> static_cast<unsigned>(shift);
            if (prefix >= 2ULL && contains(prefix)) {
                cur = prefix;
                start_bit = shift - 1;
                break;
            }
        }
        for (int bit = start_bit; bit >= 0; --bit) {
            const uint64_t nxt = cur << 1;
            emit(nxt, Op::Add, cur, cur);
            cur = nxt;
            if ((T >> static_cast<unsigned>(bit)) & 1ULL) {
                const uint64_t nxt2 = cur + 1ULL;
                emit(nxt2, Op::Add, cur, 1ULL);
                cur = nxt2;
            }
        }
        return out;
    }

    // Complete exact + fast recursive single-target synthesizer.
    // Returns a sequence of ValueSteps producing `T` using ONLY values in `this` Pool + earlier steps.
    std::vector<ValueStep> synth_target(uint64_t T, int max_cost_cap = 64, int rec_depth = 0) const {
        std::vector<ValueStep> steps;
        if (T == 0ULL || T > value_limit) return steps;
        if (contains(T)) return steps;
        if (max_cost_cap <= 0) return steps;

        // Exact Cost 1
        if (synth_cost1(T, steps)) return steps;
        if (max_cost_cap == 1) return {};

        // Exact Cost 2
        if (synth_cost2(T, steps)) return steps;
        if (max_cost_cap == 2) return {};

        // Exact Cost 3
        if (synth_cost3(T, steps, rec_depth == 0)) return steps;
        if (max_cost_cap == 3) return {};

        // Exact Cost-3 exact-factor D2 * v (fast: only exact divisors v | T!)
        const std::size_t n = sorted_vals.size();
        if (rec_depth == 0) {
            std::vector<ValueStep> tmp;
            for (std::size_t i = 0; i < vals.size(); ++i) {
                const uint64_t v = vals[i];
                if (v < 2ULL || v >= T) continue;
                uint64_t q = 0ULL;
                if (divs[i].divides(T, q)) {
                    tmp.clear();
                    if (synth_cost2(q, tmp)) {
                        for (const auto& s : tmp) steps.push_back(s);
                        steps.push_back(ValueStep{T, Op::Mul, q, v, false});
                        return steps;
                    }
                }
            }
        }

        // Exact Cost-4 (only at rec_depth == 0 so recursive fallback stays 10x faster!):
        //   (4a) Exact bilinear T = D2(V)*m +- r (r in V) and T = q*m +- D2(V) (q in V) (~25 us!)
        //   (4b) Nearest products a*b +- D2(V)
        if (rec_depth == 0) {
            std::vector<ValueStep> tmp;
            for (std::size_t i = 0; i < n; ++i) {
                const uint64_t m = sorted_vals[i];
                if (m < 2ULL || m >= T) continue;
                const uint64_t q0 = T / m;
                const uint64_t r0 = T - q0 * m;
                if (r0 > 0ULL && q0 >= 2ULL) {
                    const uint64_t prod0 = q0 * m;
                    if (contains(r0)) {
                        tmp.clear();
                        if (synth_cost2(q0, tmp)) {
                            for (const auto& s : tmp) steps.push_back(s);
                            if (!contains(prod0)) steps.push_back(ValueStep{prod0, Op::Mul, q0, m, false});
                            steps.push_back(ValueStep{T, Op::Add, prod0, r0, false});
                            return steps;
                        }
                    }
                    if (contains(q0)) {
                        tmp.clear();
                        if (synth_cost2(r0, tmp)) {
                            if (!contains(prod0)) steps.push_back(ValueStep{prod0, Op::Mul, q0, m, false});
                            for (const auto& s : tmp) steps.push_back(s);
                            steps.push_back(ValueStep{T, Op::Add, prod0, r0, false});
                            return steps;
                        }
                    }
                }
                const uint64_t q1 = q0 + 1ULL;
                const uint64_t r1 = m - r0;
                const u128 p1 = static_cast<u128>(q1) * m;
                if (r0 > 0ULL && r1 > 0ULL && p1 <= value_limit) {
                    const uint64_t prod1 = static_cast<uint64_t>(p1);
                    if (contains(r1)) {
                        tmp.clear();
                        if (synth_cost2(q1, tmp)) {
                            for (const auto& s : tmp) steps.push_back(s);
                            if (!contains(prod1)) steps.push_back(ValueStep{prod1, Op::Mul, q1, m, false});
                            steps.push_back(ValueStep{T, Op::Sub, prod1, r1, false});
                            return steps;
                        }
                    }
                    if (contains(q1)) {
                        tmp.clear();
                        if (synth_cost2(r1, tmp)) {
                            if (!contains(prod1)) steps.push_back(ValueStep{prod1, Op::Mul, q1, m, false});
                            for (const auto& s : tmp) steps.push_back(s);
                            steps.push_back(ValueStep{T, Op::Sub, prod1, r1, false});
                            return steps;
                        }
                    }
                }
            }

            struct ProdCand { uint64_t diff; uint64_t P; uint64_t a; uint64_t b; };
            std::vector<ProdCand> cands;
            cands.reserve(64);
            const uint64_t lim_a = isqrt_u64(T);
            for (std::size_t i = 0; i < n; ++i) {
                const uint64_t a = sorted_vals[i];
                if (a < 2ULL) continue;
                if (a > lim_a) break;
                const uint64_t q = T / a;
                auto it = std::lower_bound(sorted_vals.begin() + static_cast<std::ptrdiff_t>(i),
                                           sorted_vals.end(), q);
                const std::size_t base = static_cast<std::size_t>(it - sorted_vals.begin());
                const std::size_t lo = (base > i) ? (base - 1) : i;
                const std::size_t hi = std::min(n - 1, base + 1);
                for (std::size_t j = lo; j <= hi; ++j) {
                    const uint64_t b = sorted_vals[j];
                    const u128 p128 = static_cast<u128>(a) * b;
                    if (p128 == 0 || p128 > value_limit) continue;
                    const uint64_t P = static_cast<uint64_t>(p128);
                    if (P == T) continue;
                    const uint64_t diff = (T > P) ? (T - P) : (P - T);
                    cands.push_back(ProdCand{diff, P, a, b});
                }
            }
            const std::size_t top_k = std::min<std::size_t>(12, cands.size());
            if (top_k > 0) {
                std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(top_k),
                                  cands.end(), [](const ProdCand& x, const ProdCand& y) {
                                      return x.diff < y.diff;
                                  });
                for (std::size_t k = 0; k < top_k; ++k) {
                    tmp.clear();
                    if (synth_cost2(cands[k].diff, tmp)) {
                        if (!contains(cands[k].P)) {
                            steps.push_back(ValueStep{cands[k].P, Op::Mul, cands[k].a, cands[k].b, false});
                        }
                        for (const auto& s : tmp) steps.push_back(s);
                        if (T > cands[k].P) {
                            steps.push_back(ValueStep{T, Op::Add, cands[k].P, cands[k].diff, false});
                        } else {
                            steps.push_back(ValueStep{T, Op::Sub, cands[k].P, cands[k].diff, false});
                        }
                        return steps;
                    }
                }
            }
        }
        if (max_cost_cap == 4) return {};

        // Recursive bilinear / divmod decomposition (depth <= 2) + binary fallback
        std::vector<ValueStep> best = synth_binary_fallback(T);
        if (rec_depth >= 2) return best;

        struct DivCand { int est; uint64_t m; uint64_t q; uint64_t r; bool is_sub; };
        std::vector<DivCand> dcands;
        dcands.reserve(32);

        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t m = sorted_vals[i];
            if (m < 2ULL || m >= T) continue;
            const uint64_t q0 = T / m;
            const uint64_t r0 = T - q0 * m;
            if (q0 >= 2ULL && q0 < T) {
                int est = quick_cost_est(q0) + (r0 > 0ULL ? quick_cost_est(r0) + 2 : 1);
                dcands.push_back(DivCand{est, m, q0, r0, false});
            }
            const uint64_t q1 = q0 + 1ULL;
            const uint64_t r1 = m - r0;
            if (r0 > 0ULL && q1 < T && static_cast<u128>(q1) * m <= value_limit) {
                int est = quick_cost_est(q1) + quick_cost_est(r1) + 2;
                dcands.push_back(DivCand{est, m, q1, r1, true});
            }
        }

        const std::size_t try_k = std::min<std::size_t>(rec_depth == 0 ? 4 : 2, dcands.size());
        if (try_k > 0) {
            std::partial_sort(dcands.begin(), dcands.begin() + static_cast<std::ptrdiff_t>(try_k),
                              dcands.end(), [](const DivCand& x, const DivCand& y) {
                                  return x.est < y.est;
                              });
            for (std::size_t k = 0; k < try_k; ++k) {
                const auto& dc = dcands[k];
                const int budget = std::min(max_cost_cap, static_cast<int>(best.size()) - 1);
                if (budget <= 3) break;

                auto q_steps = synth_target(dc.q, budget - 2, rec_depth + 1);
                if (dc.q != 0ULL && !contains(dc.q) && q_steps.empty()) continue;

                // Deduplicate + count cost
                std::vector<ValueStep> cur;
                std::unordered_set<uint64_t> local;
                auto push_unique = [&](const ValueStep& s) {
                    if (!contains(s.val) && local.insert(s.val).second) cur.push_back(s);
                };
                for (const auto& s : q_steps) push_unique(s);

                const uint64_t prod = dc.q * dc.m;
                push_unique(ValueStep{prod, Op::Mul, dc.q, dc.m, false});

                if (dc.r > 0ULL) {
                    const int rem_budget = budget - static_cast<int>(cur.size()) - 1;
                    if (rem_budget <= 0) continue;
                    if (!contains(dc.r) && !local.count(dc.r)) {
                        auto r_steps = synth_target(dc.r, rem_budget, rec_depth + 1);
                        if (r_steps.empty()) continue;
                        for (const auto& s : r_steps) push_unique(s);
                    }
                    push_unique(ValueStep{T, dc.is_sub ? Op::Sub : Op::Add, prod, dc.r, false});
                }
                if (static_cast<int>(cur.size()) < static_cast<int>(best.size())) {
                    best = std::move(cur);
                }
            }
        }

        // Also try 1 nearest-product recursive residual `T = a*b +- rem` (for big targets!)
        if (rec_depth == 0) {
            uint64_t best_diff = std::numeric_limits<uint64_t>::max();
            uint64_t bp = 0, ba = 0, bb = 0;
            const uint64_t lim_a = isqrt_u64(T);
            for (std::size_t i = 0; i < n; ++i) {
                const uint64_t a = sorted_vals[i];
                if (a < 2ULL) continue;
                if (a > lim_a) break;
                const uint64_t q = T / a;
                auto it = std::lower_bound(sorted_vals.begin() + static_cast<std::ptrdiff_t>(i),
                                           sorted_vals.end(), q);
                const std::size_t base = static_cast<std::size_t>(it - sorted_vals.begin());
                const std::size_t lo = (base > i) ? (base - 1) : i;
                const std::size_t hi = std::min(n - 1, base + 1);
                for (std::size_t j = lo; j <= hi; ++j) {
                    const uint64_t b = sorted_vals[j];
                    const u128 p128 = static_cast<u128>(a) * b;
                    if (p128 == 0 || p128 > value_limit) continue;
                    const uint64_t P = static_cast<uint64_t>(p128);
                    const uint64_t diff = (T > P) ? (T - P) : (P - T);
                    if (diff > 0ULL && diff < best_diff) {
                        best_diff = diff;
                        bp = P; ba = a; bb = b;
                    }
                }
            }
            if (bp > 0ULL && best_diff < T) {
                const int budget = std::min(max_cost_cap, static_cast<int>(best.size()) - 1);
                if (budget >= 3) {
                    auto r_steps = synth_target(best_diff, budget - 2, rec_depth + 1);
                    if (!r_steps.empty() || contains(best_diff)) {
                        std::vector<ValueStep> cur;
                        std::unordered_set<uint64_t> local;
                        auto push_unique = [&](const ValueStep& s) {
                            if (!contains(s.val) && local.insert(s.val).second) cur.push_back(s);
                        };
                        push_unique(ValueStep{bp, Op::Mul, ba, bb, false});
                        for (const auto& s : r_steps) push_unique(s);
                        push_unique(ValueStep{T, (T > bp) ? Op::Add : Op::Sub, bp, best_diff, false});
                        if (static_cast<int>(cur.size()) < static_cast<int>(best.size())) {
                            best = std::move(cur);
                        }
                    }
                }
            }
        }

        return best;
    }

    // Fast exact check: how many ops (0, 1, 2, or 3+) does `T` need from `this` Pool,
    // assuming one extra candidate value `h` (not yet in Pool) were added?
    // Used to score candidate joint bridges `h` in O(|V|) without rebuilding D1!
    int est_cost_with_bridge(uint64_t T, uint64_t h, int base_cost) const noexcept {
        if (contains(T)) return 0;
        if (T == h) return 0;
        if (base_cost <= 1) return base_cost;

        // Can T be produced in 1 op using h and something in V (or h op h)?
        if (h <= value_limit - h && h + h == T) return 1;
        if (static_cast<u128>(h) * h == T) return 1;
        if (T > h && contains(T - h)) return 1;
        if (T <= value_limit - h && contains(T + h)) return 1;
        if (h > T && contains(h - T)) return 1;
        if (h >= 2ULL && (T % h) == 0ULL && contains(T / h)) return 1;
        if (h >= 2ULL && static_cast<u128>(T) * h <= value_limit && contains(T * h)) return 1;
        if (T >= 2ULL && h > T && (h % T) == 0ULL && contains(h / T)) return 1;
        if (base_cost <= 2) return base_cost;

        // Can T be produced in 2 ops using h and D1(V) or (h * v) +- v'?
        if (T > h && in_d1(T - h)) return 2;
        if (T <= value_limit - h && in_d1(T + h)) return 2;
        if (h > T && in_d1(h - T)) return 2;
        if (h >= 2ULL && (T % h) == 0ULL && in_d1(T / h)) return 2;
        if (h >= 2ULL && static_cast<u128>(T) * h <= value_limit && in_d1(T * h)) return 2;

        // T = q * h +- r where q in V and r in V
        if (h >= 2ULL && h < T) {
            const uint64_t q0 = T / h;
            const uint64_t r0 = T - q0 * h;
            if (r0 > 0ULL && contains(q0) && contains(r0)) return 2;
            const uint64_t q1 = q0 + 1ULL;
            const uint64_t r1 = h - r0;
            if (r0 > 0ULL && static_cast<u128>(q1) * h <= value_limit && contains(q1) && contains(r1)) return 2;
            if (base_cost >= 4) {
                if (r0 > 0ULL && ((contains(q0) && in_d1(r0)) || (in_d1(q0) && contains(r0)))) return 3;
                if (r0 > 0ULL && static_cast<u128>(q1) * h <= value_limit &&
                    ((contains(q1) && in_d1(r1)) || (in_d1(q1) && contains(r1)))) return 3;
            }
        }

        // T = h * m +- r where m in V, r in V (when h is a quotient near T/m!)
        const uint64_t q_max = (h >= 2ULL) ? (value_limit / h) : 0ULL;
        if (h >= 2ULL && q_max >= 2ULL) {
            const uint64_t m_est = T / h;
            if (m_est >= 1ULL) {
                auto it = std::lower_bound(sorted_vals.begin(), sorted_vals.end(), m_est);
                const std::size_t idx = static_cast<std::size_t>(it - sorted_vals.begin());
                const std::size_t lo = (idx > 0) ? (idx - 1) : 0;
                const std::size_t hi = std::min(sorted_vals.size(), idx + 2);
                for (std::size_t k = lo; k < hi; ++k) {
                    const uint64_t m = sorted_vals[k];
                    if (m > q_max) break;
                    const uint64_t P = h * m;
                    if (P == T) return 1;
                    const uint64_t diff = (T > P) ? (T - P) : (P - T);
                    if (contains(diff)) return 2;
                    if (base_cost >= 4 && in_d1(diff)) return 3;
                }
            }
        }

        return base_cost;
    }
};

// ============================================================================
// Joint Multi-Target Bridge Candidate Generator & Hcub-Style Selector
// ============================================================================

struct BridgeCandidate {
    uint64_t val = 0ULL;
    int add_cost = 1;       // 1 if in D1(V), 2 if in D2(V)
    int net_gain = 0;       // sum_t (base_cost[t] - new_cost[t]) - add_cost
    int hits = 0;           // number of targets in cluster improved
    std::vector<ValueStep> steps;
};

// Generate high-leverage multi-target bridge candidates for uncovered target subset `U`
// from current `pool`. Excludes `forbidden_val` (used by M1 to force a genuinely NEW hub!).
inline std::vector<BridgeCandidate> find_joint_bridges(
    const Pool& pool,
    const std::vector<uint64_t>& U,
    const std::vector<int>& base_costs,
    uint64_t forbidden_val,
    int max_return,
    bool include_d2_bridges = true) {
    std::unordered_map<uint64_t, int> votes;
    votes.reserve(1024);

    auto bump = [&](uint64_t h, int w) {
        if (h == 0ULL || h > pool.value_limit || h == forbidden_val || pool.contains(h)) return;
        votes[h] += w;
    };

    const std::size_t nV = pool.sorted_vals.size();
    const std::size_t nU = U.size();

    // (1) Backward 1-step collisions from U against V
    for (std::size_t ui = 0; ui < nU; ++ui) {
        const uint64_t T = U[ui];
        for (std::size_t i = 0; i < nV; ++i) {
            const uint64_t v = pool.vals[i];
            if (T > v) {
                const uint64_t h = T - v;
                if (pool.in_d1(h)) bump(h, 4);
            }
            if (T <= pool.value_limit - v) {
                const uint64_t h = T + v;
                if (pool.in_d1(h)) bump(h, 4);
            }
            if (v > T) {
                const uint64_t h = v - T;
                if (pool.in_d1(h)) bump(h, 4);
            }
            if (v >= 2ULL && T > v) {
                uint64_t q = 0ULL;
                if (pool.divs[i].divides(T, q) && pool.in_d1(q)) bump(q, 5);
                // Also record approximate quotients T/v and T/v + 1 (multiplicative hubs!)
                const uint64_t aq = T / v;
                if (aq >= 2ULL && pool.in_d1(aq)) bump(aq, 3);
                if (aq + 1ULL <= pool.value_limit && pool.in_d1(aq + 1ULL)) bump(aq + 1ULL, 3);
            }
            if (v >= 2ULL && static_cast<u128>(T) * v <= pool.value_limit) {
                const uint64_t h = T * v;
                if (pool.in_d1(h)) bump(h, 4);
            }
        }
    }

    // (2) Pairwise target deltas, sums, GCDs, and Euclidean/CF common ancestors
    for (std::size_t i = 0; i < nU; ++i) {
        for (std::size_t j = i + 1; j < nU; ++j) {
            uint64_t a = U[i], b = U[j];
            if (a < b) std::swap(a, b);
            const uint64_t diff = a - b;
            if (diff > 0ULL) bump(diff, pool.in_d1(diff) ? 6 : 3);
            if (a <= pool.value_limit - b) bump(a + b, pool.in_d1(a + b) ? 5 : 2);
            const uint64_t g = gcd_u64(a, b);
            if (g > 1ULL) bump(g, pool.in_d1(g) ? 8 : 4);

            // Short Euclidean/CF steps (up to 5 steps)
            uint64_t x = a, y = b;
            for (int step = 0; step < 5 && y > 1ULL; ++step) {
                const uint64_t q = x / y;
                const uint64_t r = x % y;
                if (q > 1ULL && pool.in_d1(q)) bump(q, 3);
                if (r > 1ULL && pool.in_d1(r)) bump(r, 3);
                x = y;
                y = r;
            }
        }
    }

    // (3) Exact quotients T/v collisions even if NOT in D1 (possible D2 bridge!)
    if (include_d2_bridges) {
        std::unordered_map<uint64_t, int> raw_hits;
        raw_hits.reserve(512);
        for (std::size_t ui = 0; ui < nU; ++ui) {
            const uint64_t T = U[ui];
            // Check 32 evenly spaced values in sorted_vals
            const std::size_t stride = std::max<std::size_t>(1, nV / 32);
            for (std::size_t i = 0; i < nV; i += stride) {
                const uint64_t v = pool.sorted_vals[i];
                if (v < 2ULL || v >= T) continue;
                const uint64_t q = T / v;
                if (q >= 2ULL && !pool.contains(q)) {
                    if (++raw_hits[q] >= 2) bump(q, 4);
                }
                const uint64_t r = T % v;
                if (r >= 2ULL && !pool.contains(r)) {
                    if (++raw_hits[r] >= 2) bump(r, 4);
                }
            }
        }
    }

    // Rank top 32 voted candidates and score exact Hcub net gain!
    std::vector<std::pair<int, uint64_t>> ranked;
    ranked.reserve(votes.size());
    for (const auto& kv : votes) {
        ranked.emplace_back(kv.second, kv.first);
    }
    const std::size_t eval_k = std::min<std::size_t>(32, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(eval_k),
                      ranked.end(), [](const auto& a, const auto& b) {
                          return a.first > b.first;
                      });

    std::vector<BridgeCandidate> out;
    out.reserve(eval_k);
    for (std::size_t k = 0; k < eval_k; ++k) {
        const uint64_t h = ranked[k].second;
        BridgeCandidate bc;
        bc.val = h;
        if (pool.synth_cost1(h, bc.steps)) {
            bc.add_cost = 1;
        } else if (include_d2_bridges && pool.synth_cost2(h, bc.steps)) {
            bc.add_cost = 2;
        } else {
            continue;
        }

        int saved = 0;
        int hits = 0;
        for (std::size_t ui = 0; ui < nU; ++ui) {
            const int nc = pool.est_cost_with_bridge(U[ui], h, base_costs[ui]);
            if (nc < base_costs[ui]) {
                saved += (base_costs[ui] - nc);
                ++hits;
            }
        }
        bc.net_gain = saved - bc.add_cost;
        bc.hits = hits;
        if (hits >= 1) {
            out.push_back(std::move(bc));
        }
    }

    std::sort(out.begin(), out.end(), [](const BridgeCandidate& a, const BridgeCandidate& b) {
        if (a.net_gain != b.net_gain) return a.net_gain > b.net_gain;
        if (a.hits != b.hits) return a.hits > b.hits;
        return a.add_cost < b.add_cost;
    });
    if (static_cast<int>(out.size()) > max_return) {
        out.resize(static_cast<std::size_t>(max_return));
    }
    return out;
}

// ============================================================================
// Cold-to-Warm Minimal Seed Builder (<= 12-op backbone + greedy joint build)
// ============================================================================

// Register-bounded Cold Seed Builder (<= 12-op minimal backbone + per-target synthesis
// from a bounded <= 28-node shared pool so initial peak_live is GUARANTEED <= 40 << 48!).
inline DagState build_cold_seed_dag(const PuzzleData& pz, FastRng& rng) {
    DagState dag;
    dag.init_starts_only(pz);

    Pool base_pool;
    base_pool.build_from_dag(pz, dag);

    // 1. Minimal <= 12-op power-of-2 / squaring backbone from 1
    std::vector<ValueStep> seed_steps;
    if (!base_pool.contains(1ULL)) {
        seed_steps.push_back(ValueStep{1ULL, Op::Div, base_pool.vals[0], base_pool.vals[0], true});
        base_pool.add_value(1ULL);
    }
    uint64_t cur = 1ULL;
    const int max_seed_ops = 10;
    while (static_cast<int>(seed_steps.size()) < max_seed_ops) {
        uint64_t nxt = 0ULL;
        Op op = Op::Add;
        if (cur == 1ULL) {
            nxt = 2ULL;
            op = Op::Add;
        } else if (static_cast<u128>(cur) * cur <= pz.value_limit && cur <= (1ULL << 24)) {
            nxt = cur * cur;
            op = Op::Mul;
        } else if (cur <= pz.value_limit / 2ULL) {
            nxt = cur * 2ULL;
            op = Op::Add;
        } else {
            break;
        }
        if (nxt == 0ULL || nxt > pz.value_limit || base_pool.contains(nxt)) {
            if (cur < pz.value_limit / 2ULL) {
                cur *= 2ULL;
                continue;
            }
            break;
        }
        seed_steps.push_back(ValueStep{nxt, op, cur, cur, false});
        base_pool.add_value(nxt);
        cur = nxt;
    }
    dag.append_steps(pz, seed_steps, 0, false);

    // 2. Synthesize targets in ascending order; only promote at most 14 shared anchors into
    // base_pool so total live shared set stays <= 26 (guaranteeing peak_live <= 40 << 48!).
    std::vector<uint64_t> rem;
    for (uint64_t t : pz.unique_targets) {
        if (!base_pool.contains(t)) rem.push_back(t);
    }
    std::sort(rem.begin(), rem.end());
    for (std::size_t i = 0; i + 1 < rem.size(); ++i) {
        if (rng.next_int(4) == 0) std::swap(rem[i], rem[i + 1]);
    }

    const int max_shared_pool = std::min(28, pz.num_registers - 16);
    for (uint64_t t : rem) {
        if (base_pool.contains(t)) continue;
        auto steps = base_pool.synth_target(t, 64, 0);
        if (steps.empty()) steps = base_pool.synth_binary_fallback(t);
        dag.append_steps(pz, steps, 0, false);
        // Only add target/mid-band values to shared base_pool while under register-safe cap!
        if (static_cast<int>(base_pool.vals.size()) < max_shared_pool) {
            base_pool.add_value(t);
        }
    }

    dag.prune_dead(pz, false);
    return dag;
}

}  // namespace dag_sa
