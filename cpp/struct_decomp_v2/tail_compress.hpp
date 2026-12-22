#pragma once

// Stage 3: Joint Small-Constant Chain Compiler + Bounded-Depth (d <= 4) Exact Algebraic/E-Graph
// Tail Compression (single-target + shared multi-target residual pairs) + <= 48-reg Scheduling.

#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd2 {

struct SelectedEdge {
    uint64_t dst_val = 0;
    EdgeKind kind = EdgeKind::Fallback;
    uint64_t p0_val = 0;
    uint64_t p1_val = 0;
    uint64_t coeff_a = 1;
    uint64_t coeff_b = 1;
    int8_t sign_b = 1;
    int64_t rem = 0;
};

struct SelectedBasin {
    std::string tag;
    double milp_obj = 0.0;
    std::vector<uint64_t> consts;
    std::vector<SelectedEdge> edges;
};

// -------------------- ValueDag with Joint Small-Constant Synthesis --------------------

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
            if (v >= 1 && v <= limit && vset.insert(v).second) vals.push_back(v);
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

    bool is_d1(uint64_t x) const noexcept {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        if (x == 1 && !vals.empty()) return true;
        for (uint64_t u : vals) {
            if (x > u && has(x - u)) return true;
            uint64_t s = 0;
            if (safe_add(u, x, limit, s) && has(s)) return true;
            if (u > x && has(u - x)) return true;
            if (u > 1 && (x % u) == 0 && has(x / u)) return true;
            if (u >= x && (u % x) == 0 && has(u / x)) return true;
            uint64_t p = 0;
            if (u > 1 && safe_mul(x, u, limit, p) && has(p)) return true;
        }
        return false;
    }

    bool try_d1(uint64_t x) {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        if (!is_d1(x)) return false;
        insert_unchecked(x);
        return true;
    }

    void ensure_one() {
        if (!has(1) && !vals.empty()) insert_unchecked(1);
    }

    void ensure_two() {
        if (has(2)) return;
        if (try_d1(2)) return;
        ensure_one();
        try_d1(2);
    }

    void collect_inv_d1(uint64_t x, std::vector<uint64_t>& out, std::size_t max_out = 360) const {
        out.clear();
        if (x == 0 || x > limit) return;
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

    bool try_d2(uint64_t x, const std::unordered_set<uint64_t>* bonus_pool = nullptr) {
        if (try_d1(x)) return true;
        std::vector<uint64_t> inv;
        collect_inv_d1(x, inv, 360);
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

    void synth_binary_fallback(uint64_t x) {
        if (x == 0 || x > limit || has(x)) return;
        if (try_d1(x)) return;
        ensure_one();
        if (x == 1) return;
        ensure_two();
        if (x == 2) return;

        // NAF-like signed binary chain (reduces adds by ~33%)
        // Compute shortest binary chain using existing values as prefix if possible
        int bl = bit_len(x);
        // Find longest bit-prefix of x already in vals or reachable in 1 op
        int start_b = bl - 2;
        uint64_t cur = 1;
        for (int shift = 1; shift < bl - 1; ++shift) {
            uint64_t pref = x >> shift;
            if (pref >= 2 && has(pref)) {
                cur = pref;
                start_b = shift - 1;
                break;
            }
        }
        for (int b = start_b; b >= 0; --b) {
            uint64_t dbl = 0;
            if (!safe_mul(cur, 2ULL, limit, dbl)) return;
            insert_unchecked(dbl);
            cur = dbl;
            if ((x >> b) & 1ULL) {
                uint64_t nxt = 0;
                if (!safe_add(cur, 1ULL, limit, nxt)) return;
                insert_unchecked(nxt);
                cur = nxt;
            }
        }
    }

    // Recursive smart number synthesizer: D1 -> D2 -> best affine from V -> smooth factors -> binary
    void synth_number(uint64_t x, const std::unordered_set<uint64_t>* bonus_pool = nullptr, int depth = 0) {
        if (x == 0 || x > limit || has(x)) return;
        if (try_d1(x)) return;
        if (try_d2(x, bonus_pool)) return;
        if (depth >= 5) {
            synth_binary_fallback(x);
            return;
        }

        // Check if x = q * u + r for some u in vals with small q and small |r|
        uint64_t best_u = 0, best_q = 0;
        int64_t best_r = 0;
        double best_sc = static_cast<double>(bit_len(x)) + 1.0;

        for (uint64_t u : vals) {
            if (u < 2 || u > x * 2ULL) continue;
            auto [q, r] = signed_divmod(x, u);
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q == 0 || q >= x) continue;
            if (ar >= x) continue;
            u128 qu = static_cast<u128>(q) * u;
            if (qu > limit) continue;
            double sc = (q == 1 ? 0.0 : (has(q) ? 1.0 : (is_d1(q) ? 2.0 : 2.5 + 0.5 * bit_len(q)))) +
                        (ar == 0 ? 0.0 : (has(ar) ? 1.0 : (is_d1(ar) ? 2.0 : 2.5 + 0.5 * bit_len(ar))));
            if (sc < best_sc) {
                best_sc = sc;
                best_u = u;
                best_q = q;
                best_r = r;
            }
        }

        // Check smooth factorization if x >= 32 (exact OR shifted x + d for |d| <= 16)
        uint64_t best_fa = 0, best_fb = 0;
        int64_t best_fshift = 0;  // x = best_fa * best_fb + best_fshift
        if (x >= 32) {
            static constexpr int64_t shifts[] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12, 16, -16};
            for (int64_t sh : shifts) {
                if (sh < 0 && x <= static_cast<uint64_t>(-sh) + 16ULL) continue;
                uint64_t xm = static_cast<uint64_t>(static_cast<int64_t>(x) - sh);
                if (xm < 32 || xm > limit) continue;
                auto [facs, cof] = smooth_trial(xm, 256);
                if (cof == 1 && !facs.empty()) {
                    uint64_t fa = 1, fb = 1;
                    for (auto it = facs.rbegin(); it != facs.rend(); ++it) {
                        for (int k = 0; k < it->second; ++k) {
                            if (fa <= fb) fa *= it->first;
                            else fb *= it->first;
                        }
                    }
                    if (fa > 1 && fb > 1 && fa < x && fb < x) {
                        uint64_t ash = static_cast<uint64_t>(sh < 0 ? -sh : sh);
                        double fsc = 1.0 +
                            (ash == 0 ? 0.0 : (has(ash) ? 1.0 : (is_d1(ash) ? 2.0 : 2.5))) +
                            (has(fa) ? 0.0 : (is_d1(fa) ? 1.0 : 1.3 + 0.36 * bit_len(fa))) +
                            (has(fb) ? 0.0 : (is_d1(fb) ? 1.0 : 1.3 + 0.36 * bit_len(fb)));
                        if (fsc < best_sc) {
                            best_sc = fsc;
                            best_fa = fa;
                            best_fb = fb;
                            best_fshift = sh;
                            best_u = 0;
                        }
                    }
                }
            }
        }

        // Near-square decomposition for larger x (>= 256): x = s * q + r with s = isqrt(x), q in {s, s+1}, |r| <= s/2
        uint64_t best_sq_s = 0, best_sq_q = 0;
        int64_t best_sq_r = 0;
        if (x >= 256 && depth < 5) {
            uint64_t s = isqrt_u64(x);
            if (s >= 16 && s < x) {
                auto [q, r] = signed_divmod(x, s);
                uint64_t prod = 0;
                if (q >= 2 && q < x && safe_mul(s, q, limit, prod)) {
                    uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                    double sq_sc = 1.0 + (q == s ? 0.0 : (q == s + 1 || q + 1 == s ? 1.0 : 2.0)) +
                        (has(s) ? 0.0 : (1.5 + 0.36 * bit_len(s))) +
                        (ar == 0 ? 0.0 : (has(ar) ? 1.0 : (is_d1(ar) ? 2.0 : 2.0 + 0.36 * bit_len(ar))));
                    if (sq_sc < best_sc) {
                        best_sc = sq_sc;
                        best_sq_s = s;
                        best_sq_q = q;
                        best_sq_r = r;
                        best_fa = 0; best_fb = 0; best_u = 0;
                    }
                }
            }
        }

        if (best_fa > 1 && best_fb > 1) {
            synth_number(best_fa, bonus_pool, depth + 1);
            synth_number(best_fb, bonus_pool, depth + 1);
            uint64_t prod = 0;
            if (safe_mul(best_fa, best_fb, limit, prod)) insert_unchecked(prod);
            if (best_fshift != 0) {
                uint64_t ash = static_cast<uint64_t>(best_fshift < 0 ? -best_fshift : best_fshift);
                synth_number(ash, bonus_pool, depth + 1);
            }
            if (!try_d1(x)) synth_binary_fallback(x);
            return;
        }
        if (best_sq_s >= 16) {
            synth_number(best_sq_s, bonus_pool, depth + 1);
            if (best_sq_q != best_sq_s) {
                if (best_sq_q == best_sq_s + 1 || best_sq_q + 1 == best_sq_s) ensure_one();
                synth_number(best_sq_q, bonus_pool, depth + 1);
            }
            uint64_t prod = 0;
            if (safe_mul(best_sq_s, best_sq_q, limit, prod)) insert_unchecked(prod);
            if (best_sq_r != 0) {
                uint64_t ar = static_cast<uint64_t>(best_sq_r < 0 ? -best_sq_r : best_sq_r);
                synth_number(ar, bonus_pool, depth + 1);
            }
            if (!try_d1(x)) synth_binary_fallback(x);
            return;
        }
        if (best_u != 0) {
            if (best_q > 1) {
                synth_number(best_q, bonus_pool, depth + 1);
                uint64_t prod = 0;
                if (safe_mul(best_q, best_u, limit, prod)) insert_unchecked(prod);
            }
            if (best_r != 0) {
                uint64_t ar = static_cast<uint64_t>(best_r < 0 ? -best_r : best_r);
                synth_number(ar, bonus_pool, depth + 1);
            }
            if (!try_d1(x)) synth_binary_fallback(x);
            return;
        }

        synth_binary_fallback(x);
    }

    // Joint Hcub-style small-constant batch synthesizer: maximizes shared intermediates across want_list
    void synth_const_batch(const std::vector<uint64_t>& want_list) {
        std::vector<uint64_t> rem;
        std::unordered_set<uint64_t> want_set;
        for (uint64_t c : want_list) {
            if (c >= 1 && c <= limit && !has(c) && want_set.insert(c).second) {
                rem.push_back(c);
            }
        }
        std::sort(rem.begin(), rem.end());

        // Repeatedly harvest D1 hits, then pick shared D2 intermediates hitting >= 2 remaining constants
        for (int guard = 0; guard < 128 && !rem.empty(); ++guard) {
            bool progress = false;
            std::vector<uint64_t> still;
            for (uint64_t c : rem) {
                if (has(c) || try_d1(c)) {
                    progress = true;
                } else {
                    still.push_back(c);
                }
            }
            rem.swap(still);
            if (rem.empty()) break;
            if (progress) continue;

            // Vote for D1 intermediate m that makes >= 2 remaining constants D1
            std::unordered_map<uint64_t, int> m_votes;
            std::vector<uint64_t> inv;
            for (uint64_t c : rem) {
                collect_inv_d1(c, inv, 160);
                for (uint64_t m : inv) {
                    if (m >= 1 && m <= 65536ULL && !has(m) && is_d1(m)) {
                        m_votes[m]++;
                    }
                }
            }
            uint64_t best_m = 0;
            int best_v = 1;
            for (const auto& [m, cnt] : m_votes) {
                if (cnt > best_v || (cnt == best_v && m < best_m)) {
                    best_v = cnt;
                    best_m = m;
                }
            }
            if (best_m != 0) {
                insert_unchecked(best_m);
                continue;
            }

            // Otherwise synthesize smallest remaining constant with want_set bonus
            uint64_t nxt = rem.front();
            synth_number(nxt, &want_set, 0);
            rem.erase(rem.begin());
        }
    }
};

// -------------------- Guaranteed <= 48-Register Scheduling + Fallback --------------------

inline CompileOutcome schedule_reg_bounded_fallback(
    const PuzzleData& pz,
    const std::vector<uint64_t>& value_set,
    const std::string& tag) {
    // Reconstruct topological step sequence over value_set using D1 checks, then Belady reg-alloc
    struct Step {
        char op;
        uint64_t va;
        uint64_t vb;
        uint64_t vout;
    };
    std::unordered_set<uint64_t> avail(pz.starts.begin(), pz.starts.end());
    std::vector<uint64_t> avail_vec(pz.starts.begin(), pz.starts.end());
    std::vector<Step> steps;
    std::unordered_map<uint64_t, Step> recipe_of;

    for (uint64_t v : value_set) {
        if (v == 0 || v > pz.value_limit || avail.count(v)) continue;
        bool found = false;
        if (v == 1 && !avail_vec.empty()) {
            Step st{'/', avail_vec[0], avail_vec[0], 1ULL};
            steps.push_back(st);
            recipe_of[v] = st;
            avail.insert(v);
            avail_vec.push_back(v);
            found = true;
        }
        for (std::size_t i = 0; !found && i < avail_vec.size(); ++i) {
            uint64_t a = avail_vec[i];
            uint64_t b = 0;
            if (v > a && avail.count(v - a)) {
                b = v - a;
                Step st{'+', a, b, v};
                steps.push_back(st); recipe_of[v] = st; found = true;
            } else if (safe_add(a, v, pz.value_limit, b) && avail.count(b)) {
                Step st{'-', b, a, v};
                steps.push_back(st); recipe_of[v] = st; found = true;
            } else if (a > v && avail.count(a - v)) {
                Step st{'-', a, a - v, v};
                steps.push_back(st); recipe_of[v] = st; found = true;
            } else if (a > 1 && (v % a) == 0 && avail.count(v / a)) {
                Step st{'*', a, v / a, v};
                steps.push_back(st); recipe_of[v] = st; found = true;
            } else if (a >= v && (a % v) == 0 && avail.count(a / v)) {
                Step st{'/', a, a / v, v};
                steps.push_back(st); recipe_of[v] = st; found = true;
            } else if (a > 1 && safe_mul(v, a, pz.value_limit, b) && avail.count(b)) {
                Step st{'/', b, a, v};
                steps.push_back(st); recipe_of[v] = st; found = true;
            }
            if (found) {
                avail.insert(v);
                avail_vec.push_back(v);
            }
        }
    }

    const int R_max = pz.registers;
    const int M = static_cast<int>(steps.size());
    std::vector<uint64_t> regs(static_cast<std::size_t>(R_max), 0);
    std::vector<bool> defined(static_cast<std::size_t>(R_max), false);
    for (std::size_t i = 0; i < pz.starts.size() && i < static_cast<std::size_t>(R_max); ++i) {
        regs[i] = pz.starts[i];
        defined[i] = true;
    }

    auto find_live = [&](uint64_t v) -> int {
        for (int i = 0; i < R_max; ++i) {
            if (defined[static_cast<std::size_t>(i)] && regs[static_cast<std::size_t>(i)] == v) return i;
        }
        return -1;
    };

    auto next_use = [&](uint64_t v, int from_k) -> int {
        for (int k = from_k; k < M; ++k) {
            if (steps[static_cast<std::size_t>(k)].va == v ||
                steps[static_cast<std::size_t>(k)].vb == v) return k;
        }
        return M + 1000;
    };

    auto alloc_reg = [&](int cur_k, uint64_t pinned_mask) -> int {
        for (int i = 0; i < R_max; ++i) {
            if (!defined[static_cast<std::size_t>(i)] && ((pinned_mask >> i) & 1ULL) == 0) return i;
        }
        int best_r = -1;
        int best_nu = -1;
        for (int i = 0; i < R_max; ++i) {
            if ((pinned_mask >> i) & 1ULL) continue;
            int nu = next_use(regs[static_cast<std::size_t>(i)], cur_k);
            if (nu > best_nu) {
                best_nu = nu;
                best_r = i;
            }
        }
        return best_r;
    };

    std::vector<santa2026::Instruction> prog;
    auto emit = [&](char op, int ra, int rb, int rd, uint64_t vout) -> bool {
        if (ra < 0 || rb < 0 || rd < 0 || ra >= R_max || rb >= R_max || rd >= R_max) return false;
        if (prog.size() >= 4096) return false;
        prog.push_back(santa2026::Instruction{op, ra, rb, rd});
        regs[static_cast<std::size_t>(rd)] = vout;
        defined[static_cast<std::size_t>(rd)] = true;
        return true;
    };

    std::function<int(uint64_t, int, uint64_t, int)> materialize;
    materialize = [&](uint64_t v, int cur_k, uint64_t pinned_mask, int depth) -> int {
        int r = find_live(v);
        if (r >= 0) return r;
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
        // Binary fallback
        int r1 = materialize(1ULL, cur_k, pinned_mask, 10);
        if (r1 < 0) return -1;
        int racc = alloc_reg(cur_k, pinned_mask | (1ULL << r1));
        if (racc < 0) return -1;
        int bl = bit_len(v);
        if (bl <= 1) return r1;
        if (!emit('+', r1, r1, racc, 2ULL)) return -1;
        uint64_t cur = 2ULL;
        if ((v >> (bl - 2)) & 1ULL) {
            if (!emit('+', racc, r1, racc, 3ULL)) return -1;
            cur = 3ULL;
        }
        for (int b = bl - 3; b >= 0; --b) {
            uint64_t nxt = cur * 2ULL;
            if (nxt > pz.value_limit || !emit('+', racc, racc, racc, nxt)) return -1;
            cur = nxt;
            if ((v >> b) & 1ULL) {
                uint64_t nxt1 = cur + 1ULL;
                if (nxt1 > pz.value_limit || !emit('+', racc, r1, racc, nxt1)) return -1;
                cur = nxt1;
            }
        }
        return (cur == v) ? racc : -1;
    };

    for (int k = 0; k < M; ++k) {
        const Step& st = steps[static_cast<std::size_t>(k)];
        if (find_live(st.vout) >= 0) continue;
        int ra = materialize(st.va, k, 0ULL, 0);
        if (ra < 0) return CompileOutcome{};
        int rb = materialize(st.vb, k, (1ULL << ra), 0);
        if (rb < 0) return CompileOutcome{};
        int rd = alloc_reg(k + 1, (1ULL << ra) | (1ULL << rb));
        if (rd < 0 || !emit(st.op, ra, rb, rd, st.vout)) return CompileOutcome{};
    }
    // Ensure all targets are materialized even if any step was missed
    for (uint64_t t : pz.targets) {
        if (find_live(t) < 0) {
            if (materialize(t, M, 0ULL, 0) < 0) return CompileOutcome{};
        }
    }
    return verify_and_wrap(pz, prog, tag + "_remat");
}

inline CompileOutcome schedule_and_verify(
    const PuzzleData& pz,
    const std::vector<uint64_t>& value_set,
    const std::string& tag,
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
        return verify_and_wrap(pz, vprog, tag);
    }
    return schedule_reg_bounded_fallback(pz, value_set, tag);
}

// -------------------- Realize a MILP SelectedBasin into a Valid Program --------------------

inline CompileOutcome compile_selected_basin(
    const PuzzleData& pz,
    const SelectedBasin& basin) {
    ValueDag vd;
    vd.init(pz);

    std::unordered_set<uint64_t> want_pool(basin.consts.begin(), basin.consts.end());
    for (const auto& e : basin.edges) want_pool.insert(e.dst_val);

    // 1) Synthesize the shared small-constant pool jointly first
    vd.synth_const_batch(basin.consts);

    // 2) Walk selected hyperedges in topological order
    for (const auto& e : basin.edges) {
        uint64_t dst = e.dst_val;
        if (vd.has(dst) || vd.try_d1(dst)) continue;

        if (e.kind == EdgeKind::Fallback) {
            vd.synth_number(dst, &want_pool, 0);
            continue;
        }

        if (e.kind == EdgeKind::Product || e.kind == EdgeKind::SmoothProd) {
            if (!vd.has(e.p0_val)) vd.synth_number(e.p0_val, &want_pool, 0);
            if (!vd.has(e.p1_val)) vd.synth_number(e.p1_val, &want_pool, 0);
            uint64_t prod = 0;
            if (safe_mul(e.p0_val, e.p1_val, pz.value_limit, prod)) {
                vd.insert_unchecked(prod);
                if (e.rem != 0) {
                    uint64_t ar = static_cast<uint64_t>(e.rem < 0 ? -e.rem : e.rem);
                    if (!vd.has(ar)) vd.synth_number(ar, &want_pool, 0);
                }
            }
            if (!vd.try_d1(dst)) vd.synth_number(dst, &want_pool, 0);
            continue;
        }

        if (e.kind == EdgeKind::Affine) {
            if (!vd.has(e.p0_val)) vd.synth_number(e.p0_val, &want_pool, 0);
            if (e.coeff_a > 1) {
                if (!vd.has(e.coeff_a)) vd.synth_number(e.coeff_a, &want_pool, 0);
                uint64_t prod = 0;
                if (safe_mul(e.coeff_a, e.p0_val, pz.value_limit, prod)) vd.insert_unchecked(prod);
            }
            if (e.rem != 0) {
                uint64_t ar = static_cast<uint64_t>(e.rem < 0 ? -e.rem : e.rem);
                if (!vd.has(ar)) vd.synth_number(ar, &want_pool, 0);
            }
            if (!vd.try_d1(dst)) vd.synth_number(dst, &want_pool, 0);
            continue;
        }

        if (e.kind == EdgeKind::ExactDivPre) {
            if (!vd.has(e.p0_val)) vd.synth_number(e.p0_val, &want_pool, 0);
            uint64_t cur = e.p0_val;
            if (e.coeff_a > 1) {
                if (!vd.has(e.coeff_a)) vd.synth_number(e.coeff_a, &want_pool, 0);
                uint64_t prod = 0;
                if (safe_mul(e.coeff_a, e.p0_val, pz.value_limit, prod)) {
                    vd.insert_unchecked(prod);
                    cur = prod;
                }
            }
            if (!vd.has(e.coeff_b)) vd.synth_number(e.coeff_b, &want_pool, 0);
            if (e.rem != 0) {
                uint64_t ar = static_cast<uint64_t>(e.rem < 0 ? -e.rem : e.rem);
                if (!vd.has(ar)) vd.synth_number(ar, &want_pool, 0);
                uint64_t num = 0;
                bool ok = (e.rem > 0) ? safe_add(cur, ar, pz.value_limit, num)
                                      : safe_sub(cur, ar, pz.value_limit, num);
                if (ok) vd.insert_unchecked(num);
            }
            if (!vd.try_d1(dst)) vd.synth_number(dst, &want_pool, 0);
            continue;
        }

        if (e.kind == EdgeKind::ExactDivPost) {
            if (!vd.has(e.p0_val)) vd.synth_number(e.p0_val, &want_pool, 0);
            uint64_t cur = e.p0_val;
            if (e.coeff_a > 1) {
                if (!vd.has(e.coeff_a)) vd.synth_number(e.coeff_a, &want_pool, 0);
                uint64_t prod = 0;
                if (safe_mul(e.coeff_a, e.p0_val, pz.value_limit, prod)) {
                    vd.insert_unchecked(prod);
                    cur = prod;
                }
            }
            if (!vd.has(e.coeff_b)) vd.synth_number(e.coeff_b, &want_pool, 0);
            uint64_t qv = 0;
            if (safe_div_exact(cur, e.coeff_b, pz.value_limit, qv)) vd.insert_unchecked(qv);
            if (e.rem != 0) {
                uint64_t ar = static_cast<uint64_t>(e.rem < 0 ? -e.rem : e.rem);
                if (!vd.has(ar)) vd.synth_number(ar, &want_pool, 0);
            }
            if (!vd.try_d1(dst)) vd.synth_number(dst, &want_pool, 0);
            continue;
        }

        if (e.kind == EdgeKind::LinComb) {
            if (!vd.has(e.p0_val)) vd.synth_number(e.p0_val, &want_pool, 0);
            if (!vd.has(e.p1_val)) vd.synth_number(e.p1_val, &want_pool, 0);
            uint64_t term0 = e.p0_val;
            if (e.coeff_a > 1) {
                if (!vd.has(e.coeff_a)) vd.synth_number(e.coeff_a, &want_pool, 0);
                uint64_t pr = 0;
                if (safe_mul(e.coeff_a, e.p0_val, pz.value_limit, pr)) {
                    vd.insert_unchecked(pr);
                    term0 = pr;
                }
            }
            uint64_t term1 = e.p1_val;
            if (e.coeff_b > 1) {
                if (!vd.has(e.coeff_b)) vd.synth_number(e.coeff_b, &want_pool, 0);
                uint64_t pr = 0;
                if (safe_mul(e.coeff_b, e.p1_val, pz.value_limit, pr)) {
                    vd.insert_unchecked(pr);
                    term1 = pr;
                }
            }
            uint64_t comb = 0;
            bool ok = (e.sign_b > 0) ? safe_add(term0, term1, pz.value_limit, comb)
                                     : safe_sub(term0, term1, pz.value_limit, comb);
            if (ok) {
                vd.insert_unchecked(comb);
                if (e.rem != 0) {
                    uint64_t ar = static_cast<uint64_t>(e.rem < 0 ? -e.rem : e.rem);
                    if (!vd.has(ar)) vd.synth_number(ar, &want_pool, 0);
                }
            }
            if (!vd.try_d1(dst)) vd.synth_number(dst, &want_pool, 0);
            continue;
        }
    }

    // Ensure every target is present
    for (uint64_t t : pz.targets) {
        if (!vd.has(t)) vd.synth_number(t, &want_pool, 0);
    }

    return schedule_and_verify(pz, vd.vals, basin.tag, false);
}

// -------------------- Stage 3: Bounded-Depth (d <= 4) Exact Tail Compression --------------------

struct D1Table {
    std::unordered_set<uint64_t> base_set;
    std::unordered_set<uint64_t> d1_set;
    std::vector<uint64_t> d1_list;
    std::vector<uint64_t> small_d1;  // d1 values <= 64 for exact-div rewrites

    void build(const std::vector<uint64_t>& vbase, uint64_t lim, std::size_t max_entries = 26000) {
        base_set.clear();
        d1_set.clear();
        d1_list.clear();
        small_d1.clear();
        base_set.reserve(vbase.size() * 2 + 8);
        for (uint64_t v : vbase) base_set.insert(v);
        d1_set.reserve(std::min<std::size_t>(max_entries, vbase.size() * vbase.size() * 3 + 64));
        d1_list.reserve(std::min<std::size_t>(max_entries, vbase.size() * vbase.size() * 2 + 64));

        auto push = [&](uint64_t x) {
            if (x == 0 || x > lim || base_set.count(x)) return;
            if (d1_list.size() >= max_entries) return;
            if (d1_set.insert(x).second) {
                d1_list.push_back(x);
                if (x >= 2 && x <= 64) small_d1.push_back(x);
            }
        };

        if (!vbase.empty()) push(1ULL);
        const std::size_t n = vbase.size();
        for (std::size_t i = 0; i < n && d1_list.size() < max_entries; ++i) {
            uint64_t a = vbase[i];
            uint64_t out = 0;
            if (safe_add(a, a, lim, out)) push(out);
            if (safe_mul(a, a, lim, out)) push(out);
            for (std::size_t j = i + 1; j < n && d1_list.size() < max_entries; ++j) {
                uint64_t b = vbase[j];
                if (safe_add(a, b, lim, out)) push(out);
                uint64_t hi = (a >= b) ? a : b;
                uint64_t lo = (a >= b) ? b : a;
                if (hi > lo) push(hi - lo);
                if (safe_mul(a, b, lim, out)) push(out);
                if (lo > 1 && (hi % lo) == 0) push(hi / lo);
            }
        }
    }

    bool has_base_or_d1(uint64_t x) const noexcept {
        return base_set.count(x) || d1_set.count(x);
    }
};

// Collect prioritized inv_D1(x, vbase): values m such that x = m op u or u op m (u in vbase)
inline void collect_inv_d1_vec(
    uint64_t x,
    const std::vector<uint64_t>& vbase,
    uint64_t lim,
    std::vector<uint64_t>& out,
    std::size_t max_out = 420) {
    out.clear();
    if (x == 0 || x > lim) return;
    if ((x & 1ULL) == 0 && x / 2 >= 1) out.push_back(x / 2);
    uint64_t sq = isqrt_u64(x);
    if (sq >= 2 && sq * sq == x) out.push_back(sq);

    // Prioritize exact quotients and multiples first (highest algebraic leverage!)
    for (uint64_t u : vbase) {
        if (out.size() >= max_out) break;
        if (u > 1 && (x % u) == 0) out.push_back(x / u);
        uint64_t p = 0;
        if (u > 1 && u <= 128 && safe_mul(x, u, lim, p)) out.push_back(p);
        if (u > x && (u % x) == 0) out.push_back(u / x);
    }
    for (uint64_t u : vbase) {
        if (out.size() >= max_out) break;
        if (x > u) out.push_back(x - u);
        uint64_t s = 0;
        if (safe_add(u, x, lim, s)) out.push_back(s);
        if (u > x) out.push_back(u - x);
        uint64_t p = 0;
        if (u > 128 && safe_mul(x, u, lim, p)) out.push_back(p);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

// Check if m can be written as x op y with x, y in D1(V_base) (2 new ops to form x, y + 1 for m = 3 ops)
inline bool find_balanced_d2_pair(
    uint64_t m,
    const D1Table& tbl,
    uint64_t lim,
    uint64_t& out_x,
    uint64_t& out_y) {
    for (uint64_t x : tbl.d1_list) {
        if (m > x) {
            uint64_t y = m - x;
            if (tbl.d1_set.count(y)) { out_x = x; out_y = y; return true; }
        }
        uint64_t s = 0;
        if (safe_add(x, m, lim, s) && tbl.d1_set.count(s)) {
            out_x = x; out_y = s; return true;
        }
        if (x > 1 && (m % x) == 0) {
            uint64_t y = m / x;
            if (tbl.d1_set.count(y)) { out_x = x; out_y = y; return true; }
        }
        uint64_t p = 0;
        if (x > 1 && x <= 256 && safe_mul(x, m, lim, p) && tbl.d1_set.count(p)) {
            out_x = x; out_y = p; return true;
        }
    }
    return false;
}

// Check if m is D2 from V_base via (x op u = m) where x in D1(V_base) and u in V_base (2 ops: x, m)
inline bool find_d1_plus_base(
    uint64_t m,
    const std::vector<uint64_t>& vbase,
    const D1Table& tbl,
    uint64_t lim,
    uint64_t& out_x) {
    if ((m & 1ULL) == 0 && tbl.d1_set.count(m / 2)) { out_x = m / 2; return true; }
    uint64_t sq = isqrt_u64(m);
    if (sq >= 2 && sq * sq == m && tbl.d1_set.count(sq)) { out_x = sq; return true; }
    for (uint64_t u : vbase) {
        if (m > u && tbl.d1_set.count(m - u)) { out_x = m - u; return true; }
        uint64_t s = 0;
        if (safe_add(u, m, lim, s) && tbl.d1_set.count(s)) { out_x = s; return true; }
        if (u > m && tbl.d1_set.count(u - m)) { out_x = u - m; return true; }
        if (u > 1 && (m % u) == 0 && tbl.d1_set.count(m / u)) { out_x = m / u; return true; }
        uint64_t p = 0;
        if (u > 1 && safe_mul(m, u, lim, p) && tbl.d1_set.count(p)) { out_x = p; return true; }
        if (u > m && (u % m) == 0 && tbl.d1_set.count(u / m)) { out_x = u / m; return true; }
    }
    return false;
}

// Exact bounded-depth (d <= max_depth, max_depth <= 4) single-target rewrite search against V_base.
// Returns true and fills `added_vals` (size <= max_depth) if target t can be synthesized in <= max_depth ops.
inline bool exact_rewrite_single_d4(
    uint64_t t,
    const std::vector<uint64_t>& vbase,
    const D1Table& tbl,
    uint64_t lim,
    int max_depth,
    std::vector<uint64_t>& added_vals) {
    added_vals.clear();
    if (max_depth <= 0) return false;
    if (tbl.base_set.count(t)) return true;

    // d = 1
    if (tbl.d1_set.count(t)) {
        added_vals = {t};
        return true;
    }
    if (max_depth < 2) return false;

    // d = 2: m in inv_D1(t, vbase) intersect D1(vbase)
    std::vector<uint64_t> inv_t;
    collect_inv_d1_vec(t, vbase, lim, inv_t, 420);
    for (uint64_t m : inv_t) {
        if (tbl.d1_set.count(m)) {
            added_vals = {m, t};
            return true;
        }
    }
    if (max_depth < 3) return false;

    // d = 3A: Balanced depth-2 tree x op y = t (x, y in D1(vbase))
    {
        uint64_t x = 0, y = 0;
        if (find_balanced_d2_pair(t, tbl, lim, x, y)) {
            added_vals = {x, y, t};
            return true;
        }
    }

    // d = 3B: Chained (x op2 u) op3 v = t (x in D1(vbase), m = x op2 u in inv_t)
    for (uint64_t m : inv_t) {
        uint64_t x = 0;
        if (find_d1_plus_base(m, vbase, tbl, lim, x)) {
            added_vals = {x, m, t};
            return true;
        }
    }
    if (max_depth < 4) return false;

    // d = 4A: Rational/Exact-div rewrite (x op u) / b = t where b in small_d1 (2..64)
    for (uint64_t b : tbl.small_d1) {
        uint64_t tb = 0;
        if (!safe_mul(t, b, lim, tb)) continue;
        uint64_t x = 0;
        if (find_d1_plus_base(tb, vbase, tbl, lim, x)) {
            added_vals = {b, x, tb, t};
            return true;
        }
    }

    // d = 4B: Balanced + 1 step: m in top prioritized inv_t where m = x op y (x, y in D1)
    std::size_t lim4 = std::min<std::size_t>(inv_t.size(), 56);
    for (std::size_t k = 0; k < lim4; ++k) {
        uint64_t m = inv_t[k];
        uint64_t x = 0, y = 0;
        if (find_balanced_d2_pair(m, tbl, lim, x, y)) {
            added_vals = {x, y, m, t};
            return true;
        }
    }

    return false;
}

// Stage 3 Master Tail Compressor: applies exact d<=4 single-target AND shared multi-target residual pair
// rewrites to every excl >= 3 tail target until fixed point, then Thorough reg_sched compaction!
inline CompileOutcome compress_tails_d4(
    const PuzzleData& pz,
    const CompileOutcome& init_co,
    int& single_hits,
    int& pair_hits) {
    single_hits = 0;
    pair_hits = 0;
    if (!init_co.valid) return init_co;
    CompileOutcome best = init_co;

    const int nT = static_cast<int>(pz.targets.size());
    for (int round = 0; round < 6; ++round) {
        bool improved = false;
        ReplayedDag dag;
        if (!replay_program_dag(pz, best.program, dag)) break;

        std::vector<int> excl;
        int ge3_cnt = 0, ge3_ops = 0;
        compute_excl_stats(dag, excl, ge3_cnt, ge3_ops);

        // Sort targets with excl >= 3 descending by excl
        std::vector<int> tail_targets;
        for (int ti = 0; ti < nT; ++ti) {
            if (excl[static_cast<std::size_t>(ti)] >= 3) tail_targets.push_back(ti);
        }
        std::sort(tail_targets.begin(), tail_targets.end(), [&](int a, int b) {
            return excl[static_cast<std::size_t>(a)] > excl[static_cast<std::size_t>(b)];
        });

        // Pass A: Single-target exact d <= 4 rewrite
        for (int ti : tail_targets) {
            int ex = excl[static_cast<std::size_t>(ti)];
            std::vector<bool> keep(static_cast<std::size_t>(nT), true);
            keep[static_cast<std::size_t>(ti)] = false;
            auto vbase = keep_values_for_targets(dag, keep);
            int actual_excl = static_cast<int>(best.value_set.size()) - static_cast<int>(vbase.size());
            int budget = std::min(4, std::max(ex, actual_excl) - 1);
            if (budget < 1) continue;

            D1Table tbl;
            tbl.build(vbase, pz.value_limit, 24000);
            std::vector<uint64_t> added;
            uint64_t tval = pz.targets[static_cast<std::size_t>(ti)];
            if (exact_rewrite_single_d4(tval, vbase, tbl, pz.value_limit, budget, added)) {
                std::vector<uint64_t> vnew = vbase;
                for (uint64_t x : added) vnew.push_back(x);
                auto cand = schedule_and_verify(pz, vnew, best.tag, false);
                if (is_better(cand, best)) {
                    best = std::move(cand);
                    single_hits++;
                    improved = true;
                    break;
                }
            }
        }
        if (improved) continue;

        // Pass B: Shared multi-target residual pair compression (for top <= 10 excl>=3 targets)
        std::size_t plim = std::min<std::size_t>(tail_targets.size(), 10);
        for (std::size_t ia = 0; ia < plim && !improved; ++ia) {
            int t1 = tail_targets[ia];
            for (std::size_t ib = ia + 1; ib < plim && !improved; ++ib) {
                int t2 = tail_targets[ib];
                std::vector<bool> keep(static_cast<std::size_t>(nT), true);
                keep[static_cast<std::size_t>(t1)] = false;
                keep[static_cast<std::size_t>(t2)] = false;
                auto vpair = keep_values_for_targets(dag, keep);
                int pair_excl = static_cast<int>(best.value_set.size()) - static_cast<int>(vpair.size());
                if (pair_excl < 5) continue;

                D1Table tbl;
                tbl.build(vpair, pz.value_limit, 20000);
                uint64_t v1 = pz.targets[static_cast<std::size_t>(t1)];
                uint64_t v2 = pz.targets[static_cast<std::size_t>(t2)];

                std::vector<uint64_t> inv1, inv2;
                collect_inv_d1_vec(v1, vpair, pz.value_limit, inv1, 320);
                collect_inv_d1_vec(v2, vpair, pz.value_limit, inv2, 320);

                // Intersect inv1 & inv2 (both sorted unique)
                std::vector<uint64_t> common;
                std::set_intersection(inv1.begin(), inv1.end(), inv2.begin(), inv2.end(),
                                      std::back_inserter(common));

                std::vector<uint64_t> pair_add;
                // (B1) Common intermediate m in D1 (3 ops total for both targets!)
                for (uint64_t m : common) {
                    if (tbl.d1_set.count(m)) {
                        pair_add = {m, v1, v2};
                        break;
                    }
                }
                // (B2) Common intermediate m in D2 (4 ops total for both targets!)
                if (pair_add.empty() && pair_excl >= 5) {
                    for (uint64_t m : common) {
                        uint64_t x = 0;
                        if (find_d1_plus_base(m, vpair, tbl, pz.value_limit, x)) {
                            pair_add = {x, m, v1, v2};
                            break;
                        }
                    }
                }
                // (B3) Direct target-to-target cascade: v1 in <= 3 ops, then v2 is D1 from vpair U added
                if (pair_add.empty() && pair_excl >= 5) {
                    for (int sw = 0; sw < 2 && pair_add.empty(); ++sw) {
                        uint64_t first_t = (sw == 0) ? v1 : v2;
                        uint64_t second_t = (sw == 0) ? v2 : v1;
                        std::vector<uint64_t> a1;
                        if (exact_rewrite_single_d4(first_t, vpair, tbl, pz.value_limit,
                                                    std::min(3, pair_excl - 2), a1)) {
                            ValueDag vd_tmp;
                            vd_tmp.init_from_values(pz, vpair);
                            for (uint64_t x : a1) vd_tmp.insert_unchecked(x);
                            if (vd_tmp.is_d1(second_t)) {
                                pair_add = a1;
                                pair_add.push_back(second_t);
                            } else if (static_cast<int>(a1.size()) + 2 < pair_excl && vd_tmp.try_d2(second_t)) {
                                pair_add.clear();
                                std::unordered_set<uint64_t> bset(vpair.begin(), vpair.end());
                                for (uint64_t x : vd_tmp.vals) {
                                    if (!bset.count(x)) pair_add.push_back(x);
                                }
                            }
                        }
                    }
                }

                if (!pair_add.empty() && static_cast<int>(pair_add.size()) < pair_excl) {
                    std::vector<uint64_t> vnew = vpair;
                    for (uint64_t x : pair_add) vnew.push_back(x);
                    auto cand = schedule_and_verify(pz, vnew, best.tag, false);
                    if (is_better(cand, best)) {
                        best = std::move(cand);
                        pair_hits++;
                        improved = true;
                        break;
                    }
                }
            }
        }

        if (!improved) break;
    }

    // Final Thorough reg_sched compaction
    auto thorough = schedule_and_verify(pz, best.value_set, best.tag, true);
    if (is_better(thorough, best)) best = std::move(thorough);
    return best;
}

}  // namespace sd2
