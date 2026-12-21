#pragma once

// Module 3: `mixed` Partitioned Structural Lock-In (`S_out` + `C_dom`) AND
// Cross-Family Warm-Hub-Inject (missing MDL hubs, degree-2 monomials, exact-div ratios).

#include "common.hpp"
#include "dag_builder.hpp"
#include "module_mult.hpp"
#include "module_shared.hpp"
#include "nt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_inv {

struct MixedPartition {
    bool is_mixed = false;
    std::vector<uint64_t> s_out;
    std::vector<uint64_t> c_dom;
};

// Cleanly partition targets into dominant decade C_dom (T_hi <= 10 * T_lo) and structured S_out
inline MixedPartition partition_mixed_targets(const std::vector<uint64_t>& T_sorted) {
    MixedPartition mp;
    const int n = static_cast<int>(T_sorted.size());
    if (n < 10) return mp;

    int best_l = 0, best_r = 0, best_cnt = 0;
    int r = 0;
    for (int l = 0; l < n; ++l) {
        while (r < n && static_cast<u128>(T_sorted[static_cast<std::size_t>(r)]) <=
                            static_cast<u128>(T_sorted[static_cast<std::size_t>(l)]) * 10ULL) {
            ++r;
        }
        int cnt = r - l;
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_l = l;
            best_r = r;
        }
    }

    int out_cnt = n - best_cnt;
    // Mixed signature: dominant decade holds 35%..80% of targets, at least 6 in C_dom and 4 in S_out,
    // and C_dom is near the top of the target range (high bits)
    if (out_cnt >= 4 && best_cnt >= 6 && best_cnt * 100 <= n * 80 &&
        bit_len(T_sorted[static_cast<std::size_t>(best_l)]) >= 38) {
        mp.is_mixed = true;
        for (int i = 0; i < n; ++i) {
            if (i >= best_l && i < best_r) mp.c_dom.push_back(T_sorted[static_cast<std::size_t>(i)]);
            else mp.s_out.push_back(T_sorted[static_cast<std::size_t>(i)]);
        }
    }
    return mp;
}

// Balanced signed base-B representation of t: t = sum_{k=0}^{L-1} d[k] * B^k with |d[k]| <= B/2
// (highest digit d[L-1] > 0)
inline std::vector<int64_t> signed_base_digits(uint64_t t, uint64_t B) {
    std::vector<int64_t> digs;
    uint64_t x = t;
    while (x > 0) {
        uint64_t rem = x % B;
        x /= B;
        if (rem * 2ULL > B) {
            digs.push_back(-static_cast<int64_t>(B - rem));
            ++x;
        } else {
            digs.push_back(static_cast<int64_t>(rem));
        }
    }
    return digs;
}

// Synthesize independent C_dom targets on top of an already-built S_out ValueDag
// using a compact shared digit bank (<= 24 values) + radix-B Horner with low peak registers (<= 48).
inline CompileOutcome synthesize_cdom_on_base(
    const PuzzleData& pz,
    const ValueDag& base_vd,
    const std::vector<uint64_t>& c_dom,
    uint64_t B,
    const std::string& label) {
    ValueDag vd = base_vd;
    std::unordered_set<uint64_t> want_pool;
    want_pool.insert(B);

    // Collect digit frequencies across all C_dom targets
    std::vector<std::vector<int64_t>> all_digs(c_dom.size());
    std::unordered_map<uint64_t, int> dig_freq;
    for (std::size_t i = 0; i < c_dom.size(); ++i) {
        all_digs[i] = signed_base_digits(c_dom[i], B);
        for (int64_t d : all_digs[i]) {
            uint64_t ad = static_cast<uint64_t>(d < 0 ? -d : d);
            if (ad > 0) {
                dig_freq[ad]++;
                want_pool.insert(ad);
            }
        }
    }

    // Build radix B + a compact shared bank of ONLY the top repeating digits (<= 16 values)
    // plus small powers/anchors so every remaining digit is at D1/D2 without register blowup!
    std::vector<std::pair<int, uint64_t>> ranked_digs;
    for (const auto& [ad, cnt] : dig_freq) {
        if (cnt >= 2 && !vd.has(ad)) ranked_digs.push_back({cnt, ad});
    }
    std::sort(ranked_digs.begin(), ranked_digs.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    std::vector<uint64_t> shared_bank = {B};
    // Add compact small anchors (1, 2, 4, 8, 16, 32, 64) if B >= 512 so D1/D2 digit reach is high
    for (uint64_t p2 = 1; p2 < B && p2 <= 64; p2 *= 2) {
        if (!vd.has(p2)) shared_bank.push_back(p2);
    }
    for (std::size_t k = 0; k < std::min<std::size_t>(14, ranked_digs.size()); ++k) {
        shared_bank.push_back(ranked_digs[k].second);
    }
    vd.synth_small_batch(shared_bank, want_pool);

    // Synthesize each C_dom target via Horner: acc = acc * B + d_k
    // Also share identical top-2-digit prefixes across C_dom targets automatically via vd.has(acc)!
    for (std::size_t i = 0; i < c_dom.size(); ++i) {
        uint64_t target = c_dom[i];
        if (vd.has(target) || vd.try_d1(target)) continue;
        const auto& digs = all_digs[i];
        if (digs.empty()) continue;

        uint64_t acc = static_cast<uint64_t>(digs.back());
        vd.synth_number(acc, &want_pool, 0);
        for (int k = static_cast<int>(digs.size()) - 2; k >= 0; --k) {
            uint64_t prod = 0;
            if (!safe_mul(acc, B, pz.value_limit, prod)) {
                vd.synth_number(target, &want_pool, 0);
                acc = target;
                break;
            }
            vd.insert_unchecked(prod);
            int64_t dk = digs[static_cast<std::size_t>(k)];
            if (dk == 0) {
                acc = prod;
            } else {
                uint64_t ad = static_cast<uint64_t>(dk < 0 ? -dk : dk);
                vd.synth_number(ad, &want_pool, 0);
                uint64_t nxt = 0;
                bool ok = (dk > 0) ? safe_add(prod, ad, pz.value_limit, nxt)
                                   : safe_sub(prod, ad, pz.value_limit, nxt);
                if (ok) {
                    vd.insert_unchecked(nxt);
                    acc = nxt;
                } else {
                    vd.synth_number(target, &want_pool, 0);
                    acc = target;
                    break;
                }
            }
        }
        if (!vd.has(target)) vd.synth_number(target, &want_pool, 0);
    }

    return schedule_and_verify(pz, vd.vals, label, false);
}

struct MixedTelemetry {
    bool partitioned = false;
    int s_out_count = 0;
    int c_dom_count = 0;
    int s_out_ops = 0;
    uint64_t best_radix = 0;
    std::string s_out_strategy;
    std::string winning_strategy;
};

// Top-level Module 3 Cold Compiler for `mixed` puzzles
inline CompileOutcome compile_mixed_cold(
    const PuzzleData& pz,
    uint64_t seed,
    MixedTelemetry& mtel) {
    auto mp = partition_mixed_targets(pz.targets);
    mtel.partitioned = mp.is_mixed;
    mtel.s_out_count = static_cast<int>(mp.s_out.size());
    mtel.c_dom_count = static_cast<int>(mp.c_dom.size());
    if (!mp.is_mixed) {
        return CompileOutcome{};
    }

    // Step 1: Compile S_out cleanly with Module 1 & Module 2 and pick the shortest valid S_out DAG
    PuzzleData s_pz = pz;
    s_pz.targets = mp.s_out;
    s_pz.raw_targets = mp.s_out;

    SharedTelemetry stel;
    MultTelemetry mult_tel;
    CompileOutcome s_m1 = compile_shared_cold(s_pz, seed, stel);
    CompileOutcome s_m2 = compile_mult_cold(s_pz, seed + 101ULL, mult_tel);
    CompileOutcome s_best = is_better(s_m1, s_m2) ? s_m1 : s_m2;
    if (!s_best.valid) return CompileOutcome{};

    mtel.s_out_ops = s_best.ops;
    mtel.s_out_strategy = s_best.strategy;

    ValueDag base_vd;
    base_vd.init_from_values(pz, s_best.value_set);

    // Step 2: Try compact shared-bank radix-B synthesis for C_dom across candidate radices
    static constexpr uint64_t radices[] = {32, 64, 128, 256, 512, 1024};
    CompileOutcome best;
    for (uint64_t B : radices) {
        std::string lbl = "M3_mixed_B" + std::to_string(B);
        auto co = synthesize_cdom_on_base(pz, base_vd, mp.c_dom, B, lbl);
        if (is_better(co, best)) {
            best = std::move(co);
            mtel.best_radix = B;
            mtel.winning_strategy = lbl;
        }
    }
    if (best.valid) {
        best = polish_outcome(pz, best);
    }
    return best;
}

// ============================================================================
// Arm 3: Warm-Hub-Inject (Cross-Family: shared, multiplicative, mixed)
// Injects missing high-MDL hubs, degree-2 monomials, or exact-div chains into
// the existing 138,983 DAG and rewires covered targets before Triwalk v9 polish.
// ============================================================================

struct WarmInjectTelemetry {
    int init_ops = 0;
    int init_peak = 0;
    int out_ops = 0;
    int out_peak = 0;
    int strict_saved = 0;
    int missing_hubs_found = 0;
    int injected_hubs = 0;
    int targets_rewired = 0;
    bool basin_escape_used = false;
    std::vector<uint64_t> injected_hub_vals;
    std::string mode_detail;
};

inline CompileOutcome warm_hub_inject(
    const PuzzleData& pz,
    const std::vector<santa2026::Instruction>& init_prog,
    int max_inject_slack,
    uint64_t seed,
    WarmInjectTelemetry& wtel) {
    CompileOutcome init_co = verify_and_wrap(pz, init_prog, "init");
    if (!init_co.valid) return init_co;
    wtel.init_ops = init_co.ops;
    wtel.init_peak = init_co.peak_regs;
    wtel.out_ops = init_co.ops;
    wtel.out_peak = init_co.peak_regs;

    ReplayedDag cur_dag;
    if (!replay_program_dag(pz, init_prog, cur_dag)) return init_co;

    // Partition mixed puzzles so we harvest hubs from BOTH S_out and full T
    auto mp = partition_mixed_targets(pz.targets);
    const std::vector<uint64_t>& hub_target_set = mp.is_mixed ? mp.s_out : pz.targets;

    auto hubs = discover_mdl_hubs(hub_target_set, seed, 96, 8.0);
    if (mp.is_mixed) {
        auto full_hubs = discover_mdl_hubs(pz.targets, seed + 17ULL, 64, 10.0);
        std::unordered_set<uint64_t> seen_h;
        for (const auto& h : hubs) seen_h.insert(h.d);
        for (auto& fh : full_hubs) {
            if (seen_h.insert(fh.d).second) {
                // Remap hit indices are over pz.targets, handle below via value check
                hubs.push_back(std::move(fh));
            }
        }
    }
    auto atoms = extract_latent_atoms(hub_target_set, hubs, 6);

    // Map target value -> index in pz.targets
    std::unordered_map<uint64_t, int> t_to_idx;
    for (int i = 0; i < static_cast<int>(pz.targets.size()); ++i) {
        t_to_idx[pz.targets[static_cast<std::size_t>(i)]] = i;
    }

    // Identify genuinely missing hubs (not in V_init and not within +-2 of any node in V_init)
    std::unordered_set<uint64_t> v_init(init_co.value_set.begin(), init_co.value_set.end());
    auto is_absent_from_init = [&](uint64_t h) -> bool {
        if (v_init.count(h)) return false;
        for (uint64_t d = 1; d <= 2; ++d) {
            if (h > d && v_init.count(h - d)) return false;
            if (v_init.count(h + d)) return false;
        }
        return true;
    };

    struct CandHub {
        uint64_t d = 0;
        double mdl = 0.0;
        std::vector<int> cov_idx;  // indices into pz.targets
    };
    std::vector<CandHub> missing_hubs;
    for (const auto& h : hubs) {
        if (h.d < 64) continue;
        if (!is_absent_from_init(h.d)) continue;
        CandHub ch;
        ch.d = h.d;
        ch.mdl = h.mdl;
        // Scan all pz.targets directly so hubs from both S_out and full T get exact coverage
        for (int ti = 0; ti < static_cast<int>(pz.targets.size()); ++ti) {
            uint64_t tv = pz.targets[static_cast<std::size_t>(ti)];
            if (tv * 2ULL < h.d) continue;
            auto [q, r] = signed_divmod(tv, h.d);
            uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
            if (q >= 1 && q <= 100000ULL && ar * 32ULL < h.d) {
                ch.cov_idx.push_back(ti);
            }
        }
        if (ch.cov_idx.size() >= 2) missing_hubs.push_back(std::move(ch));
    }
    // Also add missing degree-2 atom monomials covering >= 2 targets
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        for (std::size_t j = i; j < atoms.size(); ++j) {
            uint64_t m = 0;
            if (!safe_mul(atoms[i], atoms[j], pz.value_limit, m)) continue;
            if (!is_absent_from_init(m)) continue;
            std::vector<int> cov;
            for (int ti = 0; ti < static_cast<int>(pz.targets.size()); ++ti) {
                uint64_t tv = pz.targets[static_cast<std::size_t>(ti)];
                if (tv * 2ULL < m) continue;
                auto [q, r] = signed_divmod(tv, m);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 1 && q <= 100000ULL && ar * 64ULL < m) cov.push_back(ti);
            }
            if (cov.size() >= 2) {
                missing_hubs.push_back(CandHub{m, 25.0 + 4.0 * static_cast<double>(cov.size()), std::move(cov)});
            }
        }
    }
    std::sort(missing_hubs.begin(), missing_hubs.end(), [](const CandHub& a, const CandHub& b) {
        return a.mdl > b.mdl;
    });
    wtel.missing_hubs_found = static_cast<int>(missing_hubs.size());

    CompileOutcome best_strict = init_co;
    CompileOutcome best_escape;
    std::vector<uint64_t> best_escape_hubs;
    int best_escape_rewired = 0;
    double best_escape_score = -1e9;

    const int nT = static_cast<int>(pz.targets.size());

    // Helper: attempt injecting a set of hubs `inj_hubs` and rewiring `cov_indices` on top of `base_co`
    auto try_inject_set = [&](
                              const CompileOutcome& base_co,
                              const ReplayedDag& base_dag,
                              const std::vector<uint64_t>& inj_hubs,
                              const std::vector<int>& cov_indices,
                              const std::string& tag,
                              double mdl_bonus,
                              int slack_lim = -1) -> CompileOutcome {
        const int eff_slack = (slack_lim >= 0) ? slack_lim : max_inject_slack;
        std::vector<bool> keep(static_cast<std::size_t>(nT), true);
        for (int ti : cov_indices) {
            if (ti >= 0 && ti < nT) keep[static_cast<std::size_t>(ti)] = false;
        }
        auto vkeep = keep_values_for_targets(base_dag, keep);

        ValueDag vd;
        vd.init_from_values(pz, vkeep);

        // Pre-collect needed multipliers/residuals for covered targets
        std::unordered_set<uint64_t> want_pool;
        for (uint64_t h : inj_hubs) {
            want_pool.insert(h);
            for (int ti : cov_indices) {
                uint64_t tv = pz.targets[static_cast<std::size_t>(ti)];
                if (tv * 2ULL < h) continue;
                auto [q, r] = signed_divmod(tv, h);
                uint64_t ar = static_cast<uint64_t>(r < 0 ? -r : r);
                if (q >= 2 && q <= 65536ULL) want_pool.insert(q);
                if (ar >= 2 && ar <= 65536ULL) want_pool.insert(ar);
            }
        }

        // Build injected hubs on top of vkeep (check if any is smooth or D1/D2 from vkeep first!)
        std::vector<uint64_t> parents = inj_hubs;
        for (uint64_t v : vd.vals) {
            if (v >= 64) parents.push_back(v);
        }
        for (uint64_t h : inj_hubs) {
            if (!vd.has(h)) {
                auto hed = best_derivation_from_pool(h, vd, parents, true, pz.value_limit);
                if (hed.score < 5.0) {
                    emit_derivation_edge(h, hed, vd, want_pool);
                } else {
                    vd.synth_atom_with_prefixes(h, want_pool);
                }
            }
        }

        // Rewire covered targets onto injected hubs + vkeep (sorting ascending so earlier targets feed later ones!)
        std::vector<uint64_t> cov_vals;
        for (int ti : cov_indices) cov_vals.push_back(pz.targets[static_cast<std::size_t>(ti)]);
        std::sort(cov_vals.begin(), cov_vals.end());
        cov_vals.erase(std::unique(cov_vals.begin(), cov_vals.end()), cov_vals.end());

        std::vector<uint64_t> rew_parents = inj_hubs;
        for (uint64_t v : vd.vals) {
            if (v >= 64) rew_parents.push_back(v);
        }
        for (uint64_t tv : cov_vals) {
            if (vd.has(tv) || vd.try_d1(tv)) {
                rew_parents.push_back(tv);
                continue;
            }
            auto ed = best_derivation_from_pool(tv, vd, rew_parents, true, pz.value_limit);
            emit_derivation_edge(tv, ed, vd, want_pool);
            if (vd.has(tv)) rew_parents.push_back(tv);
        }

        // Ensure every target is present
        for (uint64_t tv : pz.targets) {
            if (!vd.has(tv)) vd.synth_number(tv, &want_pool, 0);
        }

        auto cand = schedule_and_verify(pz, vd.vals, tag, false);
        if (!cand.valid) return cand;

        // Verify at least one injected hub actually survived pruning in cand.value_set!
        std::unordered_set<uint64_t> cset(cand.value_set.begin(), cand.value_set.end());
        int survived = 0;
        for (uint64_t h : inj_hubs) {
            if (cset.count(h) && is_absent_from_init(h)) ++survived;
        }

        if (is_better(cand, best_strict)) {
            best_strict = cand;
            wtel.strict_saved = init_co.ops - best_strict.ops;
            wtel.injected_hubs = survived;
            wtel.targets_rewired = static_cast<int>(cov_vals.size());
            wtel.injected_hub_vals = inj_hubs;
            wtel.mode_detail = "strict_" + tag;
        } else if (survived >= 1 && cand.ops <= base_co.ops + eff_slack &&
                   cand.peak_regs <= pz.registers) {
            // Tier B Basin-Escape Injection candidate: prefers minimal op delta and high MDL/coverage
            double esc_sc = mdl_bonus + 3.0 * static_cast<double>(cov_vals.size()) -
                            4.5 * static_cast<double>(cand.ops - base_co.ops);
            if (esc_sc > best_escape_score) {
                best_escape_score = esc_sc;
                best_escape = cand;
                best_escape_hubs = inj_hubs;
                best_escape_rewired = static_cast<int>(cov_vals.size());
            }
        }
        return cand;
    };

    // Pass 1: Single missing high-MDL hubs (top 14)
    int lim1 = std::min<int>(14, static_cast<int>(missing_hubs.size()));
    for (int i = 0; i < lim1; ++i) {
        const auto& mh = missing_hubs[static_cast<std::size_t>(i)];
        try_inject_set(init_co, cur_dag, {mh.d}, mh.cov_idx, "warm_hub_single", mh.mdl);
    }

    // Pass 2: Pairwise complementary missing hubs (top 6 pairs) — unlocks multi-hub S_out lock-in!
    int lim2 = std::min<int>(6, static_cast<int>(missing_hubs.size()));
    for (int i = 0; i < lim2; ++i) {
        for (int j = i + 1; j < lim2; ++j) {
            std::vector<int> uni = missing_hubs[static_cast<std::size_t>(i)].cov_idx;
            for (int ti : missing_hubs[static_cast<std::size_t>(j)].cov_idx) uni.push_back(ti);
            std::sort(uni.begin(), uni.end());
            uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
            if (uni.size() <= missing_hubs[static_cast<std::size_t>(i)].cov_idx.size()) continue;
            try_inject_set(
                init_co, cur_dag,
                {missing_hubs[static_cast<std::size_t>(i)].d, missing_hubs[static_cast<std::size_t>(j)].d},
                uni,
                "warm_hub_pair",
                missing_hubs[static_cast<std::size_t>(i)].mdl +
                    0.5 * missing_hubs[static_cast<std::size_t>(j)].mdl);
        }
    }

    // Pass 2b: Partition-Scoped S_out Joint Hub Rebuild for mixed puzzles (keep C_dom intact!)
    if (mp.is_mixed && !missing_hubs.empty()) {
        std::vector<int> sout_indices;
        for (uint64_t sv : mp.s_out) {
            auto it = t_to_idx.find(sv);
            if (it != t_to_idx.end()) sout_indices.push_back(it->second);
        }
        std::vector<uint64_t> top_hubs;
        double sum_mdl = 0.0;
        for (int i = 0; i < std::min<int>(3, static_cast<int>(missing_hubs.size())); ++i) {
            top_hubs.push_back(missing_hubs[static_cast<std::size_t>(i)].d);
            sum_mdl += missing_hubs[static_cast<std::size_t>(i)].mdl;
        }
        try_inject_set(init_co, cur_dag, top_hubs, sout_indices, "warm_sout_joint", sum_mdl, max_inject_slack + 6);
    }

    // Pass 3: Exact-Division Target-to-Target Rewiring (single targets whose exclusive cone >= 3 ops)
    {
        ReplayedDag dcur;
        if (replay_program_dag(pz, best_strict.program, dcur)) {
            for (int ti = 0; ti < nT; ++ti) {
                std::vector<bool> keep(static_cast<std::size_t>(nT), true);
                keep[static_cast<std::size_t>(ti)] = false;
                auto vkeep = keep_values_for_targets(dcur, keep);
                int excl = static_cast<int>(best_strict.value_set.size()) - static_cast<int>(vkeep.size());
                if (excl < 3) continue;
                ValueDag vd;
                vd.init_from_values(pz, vkeep);
                std::vector<uint64_t> par;
                for (uint64_t v : vkeep) {
                    if (v >= 256) par.push_back(v);
                }
                uint64_t tv = pz.targets[static_cast<std::size_t>(ti)];
                auto ed = best_derivation_from_pool(tv, vd, par, true, pz.value_limit);
                if (ed.type == DerivationEdge::Type::ExactDiv && ed.score < static_cast<double>(excl)) {
                    std::unordered_set<uint64_t> wp;
                    emit_derivation_edge(tv, ed, vd, wp);
                    auto cand = schedule_and_verify(pz, vd.vals, "warm_exact_div", false);
                    if (is_better(cand, best_strict)) {
                        best_strict = std::move(cand);
                        wtel.strict_saved = init_co.ops - best_strict.ops;
                        wtel.mode_detail = "strict_exact_div";
                        replay_program_dag(pz, best_strict.program, dcur);
                    }
                }
            }
        }
    }

    // Choose final Arm 3 seed output:
    // If we got a strict win, polish and return it!
    // Otherwise, if a valid Tier B Basin-Escape hub injection exists (<= init_ops + slack), return it
    // so Triwalk v9 gets to optimize the genuinely hub-injected basin!
    if (best_strict.ops < init_co.ops) {
        best_strict = polish_outcome(pz, best_strict);
        wtel.out_ops = best_strict.ops;
        wtel.out_peak = best_strict.peak_regs;
        wtel.strict_saved = init_co.ops - best_strict.ops;
        return best_strict;
    }

    if (best_escape.valid && max_inject_slack > 0) {
        best_escape = polish_outcome(pz, best_escape);
        wtel.out_ops = best_escape.ops;
        wtel.out_peak = best_escape.peak_regs;
        wtel.strict_saved = init_co.ops - best_escape.ops;
        wtel.injected_hubs = static_cast<int>(best_escape_hubs.size());
        wtel.targets_rewired = best_escape_rewired;
        wtel.injected_hub_vals = best_escape_hubs;
        wtel.basin_escape_used = true;
        wtel.mode_detail = "basin_escape_" + best_escape.strategy;
        return best_escape;
    }

    wtel.mode_detail = "unchanged_init";
    return init_co;
}

}  // namespace struct_inv
