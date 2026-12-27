#include "regbeam_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include "reg_sched.hpp"

namespace regbeam_cold {

namespace {

reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
    spec.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) spec.targets.push_back(static_cast<uint64_t>(v));
    spec.value_limit = static_cast<uint64_t>(p.value_limit);
    spec.num_registers = p.registers;
    return spec;
}

reg_sched::Op to_sched_op(Op op) {
    switch (op) {
        case OP_ADD: return reg_sched::Op::Add;
        case OP_SUB: return reg_sched::Op::Sub;
        case OP_MUL: return reg_sched::Op::Mul;
        case OP_DIV: return reg_sched::Op::Div;
    }
    return reg_sched::Op::Add;
}

std::vector<santa2026::Instruction> from_sched_prog(const std::vector<reg_sched::Instruction>& p) {
    std::vector<santa2026::Instruction> out;
    out.reserve(p.size());
    for (const auto& ins : p) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

reg_sched::FixedDag dag_to_fixed_dag(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    const int N = static_cast<int>(dag.nodes.size());
    reg_sched::FixedDag fd;
    fd.num_nodes = N;
    fd.values.resize(static_cast<size_t>(N));
    fd.is_start.assign(static_cast<size_t>(N), false);
    fd.is_target.assign(static_cast<size_t>(N), false);
    fd.pred_a.assign(static_cast<size_t>(N), -1);
    fd.pred_b.assign(static_cast<size_t>(N), -1);
    fd.op.assign(static_cast<size_t>(N), reg_sched::Op::Add);
    fd.any_defined_unit.assign(static_cast<size_t>(N), false);

    fd.start_node_ids.resize(static_cast<size_t>(dag.n_starts));
    for (int i = 0; i < N; ++i) {
        const auto& nd = dag.nodes[i];
        fd.values[i] = nd.val;
        fd.is_start[i] = nd.is_start;
        fd.is_target[i] = (tset.find(nd.val) != tset.end());
        if (nd.is_start) {
            fd.start_node_ids[i] = i;
        } else {
            fd.pred_a[i] = nd.pred_a;
            fd.pred_b[i] = nd.pred_b;
            fd.op[i] = to_sched_op(nd.op);
            if (nd.op == OP_DIV && nd.pred_a == nd.pred_b && nd.val == 1ULL) {
                fd.any_defined_unit[i] = true;
            }
        }
    }
    return fd;
}

// ---------------- Diverse Target-Informed Seed Generators ----------------

void try_build_small_in_machine(LiveRegMachine& m, uint64_t want, const std::unordered_set<uint64_t>& tset) {
    if (m.has_live_val(want) || want == 0ULL || want > m.value_limit) return;
    auto K = m.export_live_K();
    for (uint64_t a : K) {
        for (uint64_t b : K) {
            uint64_t out = 0ULL;
            if (eval_op(OP_ADD, a, b, m.value_limit, out) && out == want) {
                m.emit_seed_op(OP_ADD, a, b, tset.count(want) > 0);
                return;
            }
            if (eval_op(OP_SUB, a, b, m.value_limit, out) && out == want) {
                m.emit_seed_op(OP_SUB, a, b, tset.count(want) > 0);
                return;
            }
            if (eval_op(OP_MUL, a, b, m.value_limit, out) && out == want) {
                m.emit_seed_op(OP_MUL, a, b, tset.count(want) > 0);
                return;
            }
            if (eval_op(OP_DIV, a, b, m.value_limit, out) && out == want) {
                m.emit_seed_op(OP_DIV, a, b, tset.count(want) > 0);
                return;
            }
        }
    }
}

void fill_multiscale_bands(
    LiveRegMachine& m,
    const std::vector<int>& want_bits,
    int max_seed_ops,
    const std::unordered_set<uint64_t>& tset) {
    const uint64_t L = m.value_limit;
    for (int wb : want_bits) {
        if (static_cast<int>(m.prog.size()) >= max_seed_ops) break;
        auto K = m.export_live_K();
        bool covered = false;
        for (uint64_t v : K) {
            if (std::abs(bit_len(v) - wb) <= 1) { covered = true; break; }
        }
        if (covered) continue;

        uint64_t best_a = 0, best_b = 0;
        double best_err = 1e9;
        for (uint64_t a : K) {
            for (uint64_t b : K) {
                if (b < a) continue;
                uint64_t p = 0ULL;
                if (!mul_le_limit(a, b, L, p)) continue;
                if (m.has_live_val(p)) continue;
                double err = std::abs(std::log2(static_cast<double>(p)) - static_cast<double>(wb));
                if (err < best_err) {
                    best_err = err;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if (best_a > 0ULL) {
            uint64_t p = best_a * best_b;
            m.emit_seed_op(OP_MUL, best_a, best_b, tset.count(p) > 0);
        }
    }
}

LiveRegMachine build_seed_variant(
    const santa2026::Puzzle& puzzle,
    int variant,
    const std::vector<uint64_t>& sorted_targets,
    const std::unordered_set<uint64_t>& tset) {
    LiveRegMachine m;
    m.init(puzzle);
    const uint64_t L = m.value_limit;
    const int max_b = m.max_target_bits;

    // Always ensure 1 is present
    if (!m.has_live_val(1ULL)) {
        auto K = m.export_live_K();
        if (!K.empty()) m.emit_seed_op(OP_DIV, K[0], K[0], tset.count(1ULL) > 0);
    }

    if (variant == 0) {
        // Seed 0: Balanced multi-scale geometric backbone (18..22 ops)
        const uint64_t smalls[] = {2, 3, 4, 5, 7, 8, 9, 11, 13, 16, 32};
        for (uint64_t w : smalls) {
            if (static_cast<int>(m.prog.size()) >= 9) break;
            try_build_small_in_machine(m, w, tset);
        }
        uint64_t cur = m.has_live_val(16ULL) ? 16ULL : (m.has_live_val(8ULL) ? 8ULL : 2ULL);
        while (static_cast<int>(m.prog.size()) < 15) {
            uint64_t sq = 0ULL;
            if (!mul_le_limit(cur, cur, L, sq)) break;
            if (!m.emit_seed_op(OP_MUL, cur, cur, tset.count(sq) > 0)) break;
            cur = sq;
        }
        std::vector<int> want;
        for (int b = 7; b <= max_b - 2; b += std::max(4, max_b / 10)) want.push_back(b);
        fill_multiscale_bands(m, want, 22, tset);
    } else if (variant == 1) {
        // Seed 1: Compact core (11..14 ops) — leaves 30+ free slots for target-driven hubs!
        const uint64_t smalls[] = {2, 3, 4, 8, 16};
        for (uint64_t w : smalls) try_build_small_in_machine(m, w, tset);
        auto K0 = m.export_live_K();
        // Square largest start value to quickly reach 20b/40b scale
        uint64_t big = K0.back();
        if (big >= 8ULL) {
            uint64_t p = 0ULL;
            if (mul_le_limit(big, big, L, p)) m.emit_seed_op(OP_MUL, big, big, tset.count(p) > 0);
        }
        std::vector<int> want;
        for (int b = 10; b <= max_b - 4; b += std::max(7, max_b / 6)) want.push_back(b);
        fill_multiscale_bands(m, want, 14, tset);
    } else if (variant == 2) {
        // Seed 2: Target-informed sqrt(T) & 2B/3 anchor seed
        const uint64_t smalls[] = {2, 3, 5, 7, 11, 13, 17};
        for (uint64_t w : smalls) {
            if (static_cast<int>(m.prog.size()) >= 7) break;
            try_build_small_in_machine(m, w, tset);
        }
        // Build products of starting values to span B/4, B/2, 2B/3, and near median target
        uint64_t med_t = sorted_targets.empty() ? (L / 2) : sorted_targets[sorted_targets.size() / 2];
        int b_med = bit_len(med_t);
        std::vector<int> want = {
            std::max(8, b_med / 4),
            std::max(12, b_med / 3),
            std::max(15, b_med / 2 - 2),
            std::max(17, b_med / 2 + 1),
            std::max(20, (b_med * 2) / 3 - 1),
            std::max(22, (b_med * 2) / 3 + 3),
            std::max(24, b_med - 4),
            std::max(26, b_med - 1)
        };
        fill_multiscale_bands(m, want, 20, tset);
    } else if (variant == 3) {
        // Seed 3: High-bit anchor + start cross-products seed
        const uint64_t smalls[] = {2, 3, 4, 6, 9, 12, 18};
        for (uint64_t w : smalls) {
            if (static_cast<int>(m.prog.size()) >= 6) break;
            try_build_small_in_machine(m, w, tset);
        }
        auto Ks = m.export_live_K();
        // Add top start*start cross products
        for (size_t i = 0; i < puzzle.starting_values.size() && static_cast<int>(m.prog.size()) < 12; ++i) {
            for (size_t j = i; j < puzzle.starting_values.size() && static_cast<int>(m.prog.size()) < 12; ++j) {
                uint64_t a = static_cast<uint64_t>(puzzle.starting_values[i]);
                uint64_t b = static_cast<uint64_t>(puzzle.starting_values[j]);
                uint64_t p = 0ULL;
                if (mul_le_limit(a, b, L, p) && !m.has_live_val(p)) {
                    m.emit_seed_op(OP_MUL, a, b, tset.count(p) > 0);
                }
            }
        }
        std::vector<int> want;
        for (int b = 12; b <= max_b - 1; b += std::max(5, max_b / 8)) want.push_back(b);
        fill_multiscale_bands(m, want, 20, tset);
    } else if (variant == 4) {
        // Seed 4: Odd/prime-ladder alternative (diverse modular residue classes!)
        const uint64_t smalls[] = {2, 3, 5, 7, 15, 21, 25, 35, 49};
        for (uint64_t w : smalls) {
            if (static_cast<int>(m.prog.size()) >= 8) break;
            try_build_small_in_machine(m, w, tset);
        }
        uint64_t cur = m.has_live_val(35ULL) ? 35ULL : (m.has_live_val(15ULL) ? 15ULL : (m.has_live_val(5ULL) ? 5ULL : 3ULL));
        while (static_cast<int>(m.prog.size()) < 14) {
            uint64_t sq = 0ULL;
            if (!mul_le_limit(cur, cur, L, sq)) break;
            if (!m.emit_seed_op(OP_MUL, cur, cur, tset.count(sq) > 0)) break;
            cur = sq;
        }
        std::vector<int> want;
        for (int b = 9; b <= max_b - 2; b += std::max(5, max_b / 9)) want.push_back(b);
        fill_multiscale_bands(m, want, 20, tset);
    } else {
        // Seed 5: Pairwise target-difference scale seed
        const uint64_t smalls[] = {2, 3, 5, 7, 8, 10, 14};
        for (uint64_t w : smalls) {
            if (static_cast<int>(m.prog.size()) >= 7) break;
            try_build_small_in_machine(m, w, tset);
        }
        std::vector<int> want;
        for (size_t i = 1; i < sorted_targets.size(); ++i) {
            uint64_t d = sorted_targets[i] - sorted_targets[i - 1];
            if (d >= 64ULL) want.push_back(bit_len(d));
        }
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        for (int b = 8; b <= max_b - 2; b += std::max(6, max_b / 8)) want.push_back(b);
        fill_multiscale_bands(m, want, 19, tset);
    }
    return m;
}

// ---------------- Guaranteed Fallback & Quotient-Split Closer ----------------

CandidateChain build_guaranteed_fallback_chain(
    uint64_t target,
    const std::vector<uint64_t>& sorted_K,
    uint64_t value_limit) {
    CandidateChain ch;
    ch.target = target;
    ch.source = MOD_COLD_FALLBACK;
    std::unordered_set<uint64_t> avail(sorted_K.begin(), sorted_K.end());
    auto emit = [&](Op op, uint64_t a, uint64_t b) -> uint64_t {
        uint64_t out = 0ULL;
        if (!eval_op(op, a, b, value_limit, out)) {
            throw std::runtime_error("fallback chain invalid op");
        }
        if (avail.insert(out).second) {
            ch.steps.push_back(StepOp{op, a, b, out});
        }
        return out;
    };

    if (avail.count(target)) {
        ch.net_ops = 0;
        return ch;
    }
    if (!avail.count(1ULL)) {
        uint64_t s0 = sorted_K.front();
        emit(OP_DIV, s0, s0);
    }

    auto ensure_val = [&](auto& self, uint64_t z) -> uint64_t {
        if (avail.count(z)) return z;
        for (uint64_t k : sorted_K) {
            if (z > k && avail.count(z - k)) return emit(OP_ADD, z - k, k);
            if (k > z && avail.count(k - z)) return emit(OP_SUB, k, k - z);
            if (k >= 2ULL && (z % k) == 0ULL && avail.count(z / k)) return emit(OP_MUL, z / k, k);
        }
        if (z <= 128ULL) {
            if ((z & 1ULL) == 0ULL) {
                uint64_t h = self(self, z >> 1);
                return emit(OP_ADD, h, h);
            }
            uint64_t prev = self(self, z - 1ULL);
            return emit(OP_ADD, prev, 1ULL);
        }
        uint64_t rt = isqrt64(z);
        uint64_t best_m = 0ULL;
        uint64_t best_dist = std::numeric_limits<uint64_t>::max();
        for (uint64_t k : sorted_K) {
            if (k < 2ULL || k > (z >> 1)) continue;
            uint64_t dist = (k > rt) ? (k - rt) : (rt - k);
            if (dist < best_dist) { best_dist = dist; best_m = k; }
        }
        if (best_m >= 2ULL) {
            uint64_t q = z / best_m;
            uint64_t r = z % best_m;
            uint64_t qv = self(self, q);
            uint64_t prod = emit(OP_MUL, qv, best_m);
            if (r == 0ULL) return prod;
            uint64_t rv = self(self, r);
            return emit(OP_ADD, prod, rv);
        }
        if ((z & 1ULL) == 0ULL) {
            uint64_t h = self(self, z >> 1);
            return emit(OP_ADD, h, h);
        }
        uint64_t prev = self(self, z - 1ULL);
        return emit(OP_ADD, prev, 1ULL);
    };

    ensure_val(ensure_val, target);
    ch.net_ops = static_cast<int>(ch.steps.size());
    return ch;
}

// Smart 1-step Quotient-Split GPU Closer:
// Splits T = m * q + r (or m * (q+1) - (m-r)) for top m in cur_K near isqrt(T),
// solving q and r via D3/peel (<= 5 ops each) so EVEN the hardest 60b target costs <= 10-12 ops!
bool build_qsplit_gpu_chain(
    uint64_t target,
    const std::vector<uint64_t>& sorted_K,
    uint64_t L,
    GpuRegBeamEngine& engine,
    CandidateChain& out_best) {
    uint64_t rt = isqrt64(target);
    std::vector<std::pair<double, uint64_t>> m_cands;
    const double log_rt = std::log2(static_cast<double>(std::max<uint64_t>(2ULL, rt)));
    for (uint64_t k : sorted_K) {
        if (k < 16ULL || k > (target >> 2)) continue;
        double d = std::abs(std::log2(static_cast<double>(k)) - log_rt);
        m_cands.push_back({d, k});
    }
    std::sort(m_cands.begin(), m_cands.end());
    if (m_cands.size() > 8) m_cands.resize(8);

    auto solve_sub = [&](uint64_t val, int max_sub_ops, std::vector<StepOp>& st_out) -> bool {
        st_out.clear();
        if (std::binary_search(sorted_K.begin(), sorted_K.end(), val)) return true;
        if (engine.resolve_d1(val, st_out)) return true;
        if (max_sub_ops >= 2 && engine.resolve_d2(val, st_out)) return true;
        if (max_sub_ops >= 3 && engine.is_d3_active() && engine.resolve_d3(val, st_out)) return true;
        if (max_sub_ops >= 4) {
            std::vector<CandidateChain> sub_c;
            BeamConfig bcfg;
            bcfg.beam_width = 16384;
            bcfg.expand_width = 8192;
            bcfg.d1_div_subset = 4096;
            bcfg.max_chains_out = 2;
            bcfg.stop_on_strict_win = true;
            engine.run_backward_beam(val, max_sub_ops, bcfg, sub_c);
            if (!sub_c.empty()) {
                st_out = std::move(sub_c[0].steps);
                return true;
            }
        }
        return false;
    };

    bool found = false;
    int best_ops = 999;

    for (const auto& pr : m_cands) {
        uint64_t m = pr.second;
        uint64_t q0 = target / m;
        uint64_t r0 = target % m;

        for (int sign = 0; sign < 2; ++sign) {
            uint64_t q = (sign == 0) ? q0 : (q0 + 1ULL);
            uint64_t r = (sign == 0) ? r0 : (m - r0);
            if (q == 0ULL) continue;
            uint64_t prod = 0ULL;
            if (!mul_le_limit(q, m, L, prod)) continue;

            std::vector<StepOp> sq, sr;
            if (!solve_sub(q, 5, sq)) continue;
            if (r > 0ULL && !solve_sub(r, 5, sr)) continue;

            CandidateChain ch;
            ch.target = target;
            ch.source = MOD_COLD_QSPLIT;
            ch.steps = std::move(sq);
            ch.steps.insert(ch.steps.end(), sr.begin(), sr.end());
            ch.steps.push_back(StepOp{OP_MUL, q, m, prod});
            if (r > 0ULL) {
                if (sign == 0) ch.steps.push_back(StepOp{OP_ADD, prod, r, target});
                else ch.steps.push_back(StepOp{OP_SUB, prod, r, target});
            }
            int net = 0;
            if (verify_chain_against_K(ch, sorted_K, L, net) && net < best_ops) {
                ch.net_ops = net;
                best_ops = net;
                out_best = std::move(ch);
                found = true;
                if (best_ops <= 9) return true;
            }
        }
    }
    return found;
}

// ---------------- Wave 29 v2: Dense 10b..25b Hub-Cluster DAG Seeds & RegSched-Gated Helpers ----------------

bool append_chain_no_dce(
    const santa2026::Puzzle& puzzle,
    const SsaDag& base_dag,
    const CandidateChain& ch,
    SsaDag& out_dag) {
    out_dag = base_dag;
    std::unordered_map<uint64_t, int> val_to_id;
    val_to_id.reserve(base_dag.nodes.size() * 2 + 64);
    for (size_t i = 0; i < base_dag.nodes.size(); ++i) {
        // Keep earliest node id for shared trunk hubs (or existing)
        val_to_id.emplace(base_dag.nodes[i].val, static_cast<int>(i));
    }
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    for (const StepOp& st : ch.steps) {
        if (val_to_id.find(st.out) != val_to_id.end()) continue;
        auto ita = val_to_id.find(st.a);
        auto itb = val_to_id.find(st.b);
        if (ita == val_to_id.end() || itb == val_to_id.end()) return false;
        uint64_t check = 0ULL;
        if (!eval_op(st.op, st.a, st.b, L, check) || check != st.out) return false;
        int nid = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(SsaNode{st.op, ita->second, itb->second, st.out, false});
        val_to_id.emplace(st.out, nid);
    }
    if (val_to_id.find(ch.target) == val_to_id.end()) return false;
    if (ch.target2 != 0ULL && val_to_id.find(ch.target2) == val_to_id.end()) return false;
    return true;
}

bool check_partial_dag_peak(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    int max_allowed_peak,
    uint64_t seed,
    bool thorough,
    int& out_peak) {
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, dag);

    reg_sched::ScheduleOptions opts;
    opts.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    opts.target_registers = max_allowed_peak;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = false;
    opts.prune_dead_nodes = false;  // keep unconsumed seed hubs alive in partial DAG peak check!
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.time_budget_ms = thorough ? 75.0 : 12.0;
    opts.seed = seed;
    opts.verify = false;            // partial DAG does not cover all targets yet
    opts.check_competition_limits = false;

    reg_sched::ScheduleResult sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
    if (!sr.error.empty() || sr.peak_registers <= 0) return false;
    out_peak = sr.peak_registers;
    return sr.peak_registers <= max_allowed_peak;
}

SsaDag build_dag_seed_variant(
    const santa2026::Puzzle& puzzle,
    int variant,
    const std::vector<uint64_t>& sorted_targets) {
    SsaDag dag;
    const int S = static_cast<int>(puzzle.starting_values.size());
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    dag.n_starts = S;
    std::unordered_map<uint64_t, int> val_to_id;
    val_to_id.reserve(128);
    for (int i = 0; i < S; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, v, true});
        val_to_id.emplace(v, i);
    }

    auto emit_op = [&](Op op, uint64_t a, uint64_t b) -> uint64_t {
        auto ita = val_to_id.find(a);
        auto itb = val_to_id.find(b);
        if (ita == val_to_id.end() || itb == val_to_id.end()) return 0ULL;
        uint64_t out = 0ULL;
        if (!eval_op(op, a, b, L, out)) return 0ULL;
        if (val_to_id.count(out)) return out;
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back(SsaNode{op, ita->second, itb->second, out, false});
        val_to_id.emplace(out, nid);
        return out;
    };

    auto n_ops = [&]() { return static_cast<int>(dag.nodes.size()) - dag.n_starts; };

    auto try_make = [&](uint64_t want) {
        if (val_to_id.count(want) || want == 0ULL || want > L) return;
        const size_t N = dag.nodes.size();
        for (size_t i = 0; i < N; ++i) {
            uint64_t a = dag.nodes[i].val;
            for (size_t j = 0; j < N; ++j) {
                uint64_t b = dag.nodes[j].val;
                uint64_t out = 0ULL;
                if (eval_op(OP_ADD, a, b, L, out) && out == want) { emit_op(OP_ADD, a, b); return; }
                if (eval_op(OP_SUB, a, b, L, out) && out == want) { emit_op(OP_SUB, a, b); return; }
                if (eval_op(OP_MUL, a, b, L, out) && out == want) { emit_op(OP_MUL, a, b); return; }
                if (eval_op(OP_DIV, a, b, L, out) && out == want) { emit_op(OP_DIV, a, b); return; }
            }
        }
    };

    auto fill_band_cluster = [&](const std::vector<int>& target_bits, int max_ops) {
        for (int wb : target_bits) {
            if (n_ops() >= max_ops) break;
            uint64_t best_a = 0, best_b = 0;
            double best_err = 1e9;
            const size_t N = dag.nodes.size();
            for (size_t i = 0; i < N; ++i) {
                uint64_t a = dag.nodes[i].val;
                for (size_t j = i; j < N; ++j) {
                    uint64_t b = dag.nodes[j].val;
                    uint64_t p = 0ULL;
                    if (!mul_le_limit(a, b, L, p)) continue;
                    if (val_to_id.count(p)) continue;
                    double err = std::abs(std::log2(static_cast<double>(p)) - static_cast<double>(wb));
                    if (err < best_err) {
                        best_err = err;
                        best_a = a;
                        best_b = b;
                    }
                }
            }
            if (best_a > 0ULL && best_err < 3.5) {
                emit_op(OP_MUL, best_a, best_b);
            }
        }
    };

    // Always build 1 first
    if (!val_to_id.count(1ULL) && !dag.nodes.empty()) {
        uint64_t s0 = dag.nodes[0].val;
        emit_op(OP_DIV, s0, s0);
    }

    const int max_b = sorted_targets.empty() ? 60 : bit_len(sorted_targets.back());
    const uint64_t med_t = sorted_targets.empty() ? (L / 2) : sorted_targets[sorted_targets.size() / 2];
    const int b_med = bit_len(med_t);

    if (variant == 0) {
        // Dense B/3 + B/2 multiplicative hub trunk (matches Head's 10b..25b hub geometry!)
        const uint64_t smalls[] = {2, 3, 4, 5, 7, 8, 9, 11, 13, 16};
        for (uint64_t w : smalls) {
            if (n_ops() >= 8) break;
            try_make(w);
        }
        // Start cross-products & sums to enrich 10b..24b cluster
        for (int i = 0; i < S && n_ops() < 14; ++i) {
            uint64_t a = static_cast<uint64_t>(puzzle.starting_values[i]);
            emit_op(OP_MUL, a, a);
            if (i + 1 < S && n_ops() < 14) {
                uint64_t b = static_cast<uint64_t>(puzzle.starting_values[i + 1]);
                emit_op(OP_MUL, a, b);
                emit_op(OP_ADD, a, b);
            }
        }
        std::vector<int> bands = {
            std::max(10, b_med / 4),
            std::max(12, b_med / 3 - 2),
            std::max(14, b_med / 3),
            std::max(15, b_med / 3 + 2),
            std::max(18, b_med / 2 - 3),
            std::max(20, b_med / 2),
            std::max(22, b_med / 2 + 2),
            std::max(26, (b_med * 2) / 3),
            std::max(28, (b_med * 2) / 3 + 3),
        };
        fill_band_cluster(bands, 24);
    } else if (variant == 1) {
        // Compact start-product core (~14 ops) leaving maximum budget for target-driven hubs
        const uint64_t smalls[] = {2, 3, 4, 5, 8, 16};
        for (uint64_t w : smalls) {
            if (n_ops() >= 6) break;
            try_make(w);
        }
        for (int i = 0; i < S && n_ops() < 10; ++i) {
            uint64_t a = static_cast<uint64_t>(puzzle.starting_values[i]);
            for (int j = i; j < S && n_ops() < 10; ++j) {
                uint64_t b = static_cast<uint64_t>(puzzle.starting_values[j]);
                emit_op(OP_MUL, a, b);
            }
        }
        std::vector<int> bands = {
            std::max(12, b_med / 3),
            std::max(18, b_med / 2 - 1),
            std::max(20, b_med / 2 + 2),
            std::max(26, (b_med * 2) / 3),
        };
        fill_band_cluster(bands, 15);
    } else if (variant == 2) {
        // Target-informed cbrt(T) + sqrt(T) + shifted-start anchors (~24 ops)
        const uint64_t smalls[] = {2, 3, 5, 7, 11, 13, 17, 19};
        for (uint64_t w : smalls) {
            if (n_ops() >= 7) break;
            try_make(w);
        }
        // Perturb starting values by +-small to create orthogonal modular residues!
        if (S > 0) {
            uint64_t s0 = static_cast<uint64_t>(puzzle.starting_values[0]);
            if (val_to_id.count(2ULL)) emit_op(OP_ADD, s0, 2ULL);
            if (val_to_id.count(3ULL)) emit_op(OP_SUB, s0, 3ULL);
            if (val_to_id.count(5ULL)) emit_op(OP_MUL, s0, 5ULL);
            if (val_to_id.count(7ULL)) emit_op(OP_MUL, s0, 7ULL);
        }
        std::vector<int> bands = {
            std::max(11, b_med / 4),
            std::max(14, b_med / 3 - 1),
            std::max(16, b_med / 3 + 2),
            std::max(19, b_med / 2 - 2),
            std::max(21, b_med / 2),
            std::max(23, b_med / 2 + 3),
            std::max(28, (b_med * 2) / 3),
            std::max(32, max_b - 6),
        };
        fill_band_cluster(bands, 24);
    } else {
        // Odd/prime + pairwise target-difference scale trunk (~21 ops)
        const uint64_t smalls[] = {2, 3, 5, 7, 15, 21, 35};
        for (uint64_t w : smalls) {
            if (n_ops() >= 7) break;
            try_make(w);
        }
        uint64_t cur = val_to_id.count(35ULL) ? 35ULL : (val_to_id.count(15ULL) ? 15ULL : 3ULL);
        for (int s = 0; s < 3 && n_ops() < 12; ++s) {
            uint64_t sq = emit_op(OP_MUL, cur, cur);
            if (sq == 0ULL) break;
            cur = sq;
        }
        std::vector<int> bands;
        for (size_t i = 1; i < sorted_targets.size(); ++i) {
            uint64_t d = sorted_targets[i] - sorted_targets[i - 1];
            if (d >= 256ULL) bands.push_back(bit_len(d));
        }
        std::sort(bands.begin(), bands.end());
        bands.erase(std::unique(bands.begin(), bands.end()), bands.end());
        bands.push_back(std::max(14, b_med / 3));
        bands.push_back(std::max(20, b_med / 2));
        bands.push_back(std::max(26, (b_med * 2) / 3));
        fill_band_cluster(bands, 21);
    }

    return dag;
}

// Upgraded Quotient-Split GPU Closer for Full-K:
// Checks m in sorted_K AND top 16 D1(K) values near isqrt(T) (1 extra op for m from D1!)
// and solves q, r using D1/D2/D3 + backward beam + Full-D2 streaming when !is_d3_active()!
bool build_qsplit_gpu_chain_fullk(
    uint64_t target,
    const std::vector<uint64_t>& sorted_K,
    uint64_t L,
    GpuRegBeamEngine& engine,
    CandidateChain& out_best) {
    uint64_t rt = isqrt64(target);
    const double log_rt = std::log2(static_cast<double>(std::max<uint64_t>(2ULL, rt)));

    struct MCand {
        double dist;
        uint64_t m;
        bool from_d1;
        uint32_t d1_idx;
    };
    std::vector<MCand> m_cands;
    for (uint64_t k : sorted_K) {
        if (k < 16ULL || k > (target >> 2)) continue;
        double d = std::abs(std::log2(static_cast<double>(k)) - log_rt);
        m_cands.push_back(MCand{d, k, false, 0U});
    }
    std::sort(m_cands.begin(), m_cands.end(), [](const MCand& a, const MCand& b) { return a.dist < b.dist; });
    if (m_cands.size() > 8) m_cands.resize(8);

    // Also probe top 12 D1(K) anchors near isqrt(T) (dramatically widens 30b divisor coverage on 60b!)
    const auto& hD1 = engine.host_D1();
    if (!hD1.empty()) {
        auto it = std::lower_bound(hD1.begin(), hD1.end(), rt);
        int pos = static_cast<int>(it - hD1.begin());
        int lo = std::max(0, pos - 6);
        int hi = std::min(static_cast<int>(hD1.size()) - 1, pos + 6);
        for (int idx = lo; idx <= hi; ++idx) {
            uint64_t m = hD1[idx];
            if (m < 64ULL || m > (target >> 2)) continue;
            double d = std::abs(std::log2(static_cast<double>(m)) - log_rt) + 0.35;
            m_cands.push_back(MCand{d, m, true, static_cast<uint32_t>(idx)});
        }
    }
    std::sort(m_cands.begin(), m_cands.end(), [](const MCand& a, const MCand& b) { return a.dist < b.dist; });
    if (m_cands.size() > 12) m_cands.resize(12);

    auto solve_sub = [&](uint64_t val, int max_sub_ops, std::vector<StepOp>& st_out) -> bool {
        st_out.clear();
        if (std::binary_search(sorted_K.begin(), sorted_K.end(), val)) return true;
        if (engine.resolve_d1(val, st_out)) return true;
        if (max_sub_ops >= 2 && engine.resolve_d2(val, st_out)) return true;
        if (max_sub_ops >= 3 && engine.is_d3_active() && engine.resolve_d3(val, st_out)) return true;
        if (max_sub_ops >= 3) {
            std::vector<CandidateChain> sub_c;
            BeamConfig bcfg;
            bcfg.beam_width = 16384;
            bcfg.expand_width = 8192;
            bcfg.d1_div_subset = 4096;
            bcfg.max_chains_out = 2;
            bcfg.stop_on_strict_win = true;
            engine.run_backward_beam(val, max_sub_ops, bcfg, sub_c);
            if (!sub_c.empty()) {
                st_out = std::move(sub_c[0].steps);
                return true;
            }
        }
        return false;
    };

    bool found = false;
    int best_ops = 999;

    for (const auto& mc : m_cands) {
        uint64_t m = mc.m;
        uint64_t q0 = target / m;
        uint64_t r0 = target % m;

        for (int sign = 0; sign < 2; ++sign) {
            uint64_t q = (sign == 0) ? q0 : (q0 + 1ULL);
            uint64_t r = (sign == 0) ? r0 : (m - r0);
            if (q == 0ULL) continue;
            uint64_t prod = 0ULL;
            if (!mul_le_limit(q, m, L, prod)) continue;

            int sub_cap = std::min(5, std::max(3, best_ops - 3));
            std::vector<StepOp> sq, sr;
            if (!solve_sub(q, sub_cap, sq)) continue;
            if (r > 0ULL && !solve_sub(r, sub_cap, sr)) continue;

            CandidateChain ch;
            ch.target = target;
            ch.source = MOD_COLD_QSPLIT;
            if (mc.from_d1) engine.append_d1_steps_public(mc.d1_idx, ch.steps);
            ch.steps.insert(ch.steps.end(), sq.begin(), sq.end());
            ch.steps.insert(ch.steps.end(), sr.begin(), sr.end());
            ch.steps.push_back(StepOp{OP_MUL, q, m, prod});
            if (r > 0ULL) {
                if (sign == 0) ch.steps.push_back(StepOp{OP_ADD, prod, r, target});
                else ch.steps.push_back(StepOp{OP_SUB, prod, r, target});
            }
            int net = 0;
            if (verify_chain_against_K(ch, sorted_K, L, net) && net < best_ops) {
                ch.net_ops = net;
                best_ops = net;
                out_best = std::move(ch);
                found = true;
                if (best_ops <= 8) return true;
            }
        }
    }
    return found;
}

struct DagBeamState {
    SsaDag dag;
    std::vector<uint64_t> K;
    std::vector<uint64_t> T_rem;
    int peak_live = 0;
    int ops = 0;
    double est_rem = 0.0;
    int joint_steps = 0;
    int batch_d2d3_steps = 0;
    int qsplit_steps = 0;
};

uint64_t hash_k_set(const std::vector<uint64_t>& K) {
    uint64_t h = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(K.size());
    for (uint64_t v : K) h ^= splitmix64(v);
    return h;
}

// Select peak-safe subset of K (core trunk + high fanout + recent nodes, <= max_k values)
std::vector<uint64_t> extract_peak_safe_K(const SsaDag& dag, int max_k) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<int> fanout(static_cast<size_t>(N), 0);
    for (int u = dag.n_starts; u < N; ++u) {
        if (dag.nodes[u].pred_a >= 0) ++fanout[dag.nodes[u].pred_a];
        if (dag.nodes[u].pred_b >= 0) ++fanout[dag.nodes[u].pred_b];
    }
    struct RankedVal { double sc; uint64_t val; };
    std::vector<RankedVal> rv;
    rv.reserve(static_cast<size_t>(N));
    std::unordered_set<uint64_t> seen;
    for (int u = 0; u < N; ++u) {
        uint64_t v = dag.nodes[u].val;
        if (!seen.insert(v).second) continue;
        double sc = 0.0;
        if (dag.nodes[u].is_start || v == 1ULL) sc += 1e6;
        if (v <= 32ULL) sc += 5000.0;
        sc += static_cast<double>(fanout[u]) * 400.0;
        // Prefer recent nodes + early core trunk
        if (u >= N - 20) sc += 2500.0 + static_cast<double>(u - (N - 20)) * 60.0;
        else if (u < dag.n_starts + 24) sc += 1500.0;
        rv.push_back(RankedVal{sc, v});
    }
    std::sort(rv.begin(), rv.end(), [](const RankedVal& a, const RankedVal& b) { return a.sc > b.sc; });
    std::vector<uint64_t> out;
    int take = std::min<int>(max_k, static_cast<int>(rv.size()));
    out.reserve(static_cast<size_t>(take));
    for (int i = 0; i < take; ++i) out.push_back(rv[i].val);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// ---------------- Multi-Target Beam State & Scoring Helpers ----------------

struct BeamState {
    LiveRegMachine machine;
    std::vector<uint64_t> T_rem;   // sorted ascending
    double est_rem = 0.0;
    int joint_steps = 0;
    int batch_d2d3_steps = 0;
    int qsplit_steps = 0;
};

uint64_t hash_t_rem(const std::vector<uint64_t>& T_rem) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(T_rem.size());
    for (uint64_t t : T_rem) h ^= splitmix64(t);
    return h;
}

// Fast CPU remaining-ops heuristic for wavefront beam pruning
double estimate_remaining_ops(
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& T_rem) {
    if (T_rem.empty()) return 0.0;
    auto in_K = [&](uint64_t v) {
        return std::binary_search(sorted_K.begin(), sorted_K.end(), v);
    };

    double total = 0.0;
    for (uint64_t T : T_rem) {
        if (in_K(T)) continue;
        int bt = bit_len(T);
        double best = static_cast<double>(bt) / 8.8 + 1.4;

        // Proximity to nearest k in sorted_K (binary search -> O(log |K|))
        auto it = std::lower_bound(sorted_K.begin(), sorted_K.end(), T);
        if (it != sorted_K.end()) {
            uint64_t d = *it - T;
            if (in_K(d)) best = std::min(best, 1.0);
            else best = std::min(best, static_cast<double>(bit_len(d)) / 8.8 + 2.1);
        }
        if (it != sorted_K.begin()) {
            uint64_t d = T - *std::prev(it);
            if (in_K(d)) best = std::min(best, 1.0);
            else best = std::min(best, static_cast<double>(bit_len(d)) / 8.8 + 2.1);
        }

        // Exact divisibility or near-divisibility by larger K
        for (size_t i = sorted_K.size(); i-- > 0; ) {
            uint64_t k = sorted_K[i];
            if (k < 64ULL) break;
            if (k > T) continue;
            uint64_t rem = T % k;
            if (rem == 0ULL) {
                uint64_t q = T / k;
                if (in_K(q)) { best = std::min(best, 1.0); break; }
                best = std::min(best, static_cast<double>(bit_len(q)) / 8.8 + 2.0);
            } else {
                uint64_t rmin = std::min(rem, k - rem);
                if (in_K(rmin)) {
                    uint64_t q = T / k;
                    best = std::min(best, static_cast<double>(bit_len(q)) / 8.8 + 2.7);
                }
            }
        }
        total += best;
    }
    return total;
}

// Multi-target marginal value score:
// score = (net_ops / n_cov) - alpha * shared_affinity(new_intermediates U emitted_targets, T_rem_after) / n_cov
double score_candidate_marginal(
    const CandidateChain& ch,
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& sorted_D1,
    const std::vector<uint64_t>& T_rem_after,
    double alpha) {
    const int n_cov = (ch.target2 != 0ULL) ? 2 : 1;
    if (T_rem_after.empty() || alpha <= 0.0) {
        return static_cast<double>(ch.net_ops) / static_cast<double>(n_cov);
    }

    auto in_K = [&](uint64_t v) { return std::binary_search(sorted_K.begin(), sorted_K.end(), v); };
    auto in_D1 = [&](uint64_t v) { return std::binary_search(sorted_D1.begin(), sorted_D1.end(), v); };

    std::array<int, 16> band_occ{};
    for (uint64_t k : sorted_K) ++band_occ[std::clamp((bit_len(k) - 1) / 4, 0, 15)];

    // Collect unique newly created values
    std::vector<uint64_t> new_vals;
    new_vals.reserve(ch.steps.size());
    for (const auto& st : ch.steps) {
        if (!in_K(st.out)) new_vals.push_back(st.out);
    }
    std::sort(new_vals.begin(), new_vals.end());
    new_vals.erase(std::unique(new_vals.begin(), new_vals.end()), new_vals.end());

    double shared_bonus = 0.0;
    for (uint64_t v : new_vals) {
        int bv = bit_len(v);
        int b = std::clamp((bv - 1) / 4, 0, 15);
        if (band_occ[b] < 2) {
            shared_bonus += 0.20;
            ++band_occ[b];
        }

        for (uint64_t T : T_rem_after) {
            if (v == T) {
                shared_bonus += 4.5;  // Accidental free target hit!
                continue;
            }
            uint64_t diff = (T > v) ? (T - v) : (v - T);
            if (in_K(diff)) {
                shared_bonus += 2.0;  // Immediate 1-op hit on T!
            } else if (in_D1(diff)) {
                shared_bonus += 0.9;  // Immediate 2-op hit on T!
            } else {
                int pdrop = bit_len(T) - bit_len(diff);
                if (pdrop >= 4) {
                    shared_bonus += std::min(1.2, static_cast<double>(pdrop - 2) * 0.12);
                }
            }
            if (v >= 8ULL && v <= T) {
                uint64_t rem = T % v;
                if (rem == 0ULL) {
                    uint64_t q = T / v;
                    if (in_K(q)) shared_bonus += 2.0;
                    else if (in_D1(q)) shared_bonus += 0.9;
                    else shared_bonus += 0.35;
                } else if (bv >= 10 && bv <= 36) {
                    uint64_t rmin = std::min(rem, v - rem);
                    if (in_K(rmin)) shared_bonus += 0.55;
                }
            }
        }
    }

    // Bonus for 2-target joint steps that naturally amortize trunk/anchor cost
    if (n_cov == 2) shared_bonus += 0.65;

    // Cap shared bonus so it rewards genuine multi-target synergy without choosing bloated chains
    double max_credit = std::min(3.5 * static_cast<double>(n_cov), 0.55 * static_cast<double>(ch.net_ops));
    double credit = std::min(max_credit, alpha * shared_bonus);
    return (static_cast<double>(ch.net_ops) - credit) / static_cast<double>(n_cov);
}

// ---------------- 2-Target Joint Step Proposals ----------------

void propose_joint_pair_steps(
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& T_rem,
    uint64_t L,
    const std::unordered_map<uint64_t, CandidateChain>& best_single_by_T,
    GpuRegBeamEngine& engine,
    std::vector<CandidateChain>& out_joint) {
    const size_t NT = T_rem.size();
    if (NT < 2) return;

    // Mode A: Target-to-target difference T_j = T_i +- delta (delta in K U D1 U D2 U D3)
    struct PairDiffQuery { uint64_t diff; uint16_t i; uint16_t j; };
    std::vector<PairDiffQuery> dq;
    dq.reserve((NT * (NT - 1)) / 2);
    std::vector<uint64_t> qvals;
    qvals.reserve((NT * (NT - 1)) / 2);
    for (size_t i = 0; i < NT; ++i) {
        for (size_t j = i + 1; j < NT; ++j) {
            uint64_t d = T_rem[j] - T_rem[i];  // T_rem is sorted ascending
            if (d >= 1ULL && d <= L) {
                dq.push_back(PairDiffQuery{d, static_cast<uint16_t>(i), static_cast<uint16_t>(j)});
                qvals.push_back(d);
            }
        }
    }
    if (!qvals.empty()) {
        std::vector<uint8_t> hits;
        engine.probe_bloom_batch(qvals, hits);
        int added_tdiff = 0;
        for (size_t qi = 0; qi < dq.size() && added_tdiff < 12; ++qi) {
            uint64_t d = dq[qi].diff;
            bool maybe = std::binary_search(sorted_K.begin(), sorted_K.end(), d) || hits[qi] != 0U;
            if (!maybe) {
                std::vector<StepOp> tmp;
                if (!engine.resolve_d1(d, tmp)) continue;
            }
            std::vector<StepOp> d_steps;
            bool resolved = engine.is_d3_active() ? engine.resolve_d3(d, d_steps) : engine.resolve_d2(d, d_steps);
            if (!resolved) continue;

            uint64_t Ti = T_rem[dq[qi].i];
            uint64_t Tj = T_rem[dq[qi].j];
            // Check if either Ti or Tj has a good single-target chain
            for (int dir = 0; dir < 2; ++dir) {
                uint64_t Tbase = (dir == 0) ? Ti : Tj;
                uint64_t Tother = (dir == 0) ? Tj : Ti;
                auto it = best_single_by_T.find(Tbase);
                if (it == best_single_by_T.end()) continue;

                CandidateChain joint;
                joint.target = Tbase;
                joint.target2 = Tother;
                joint.source = MOD_JOINT_PAIR_TDIFF;
                joint.steps = it->second.steps;
                joint.steps.insert(joint.steps.end(), d_steps.begin(), d_steps.end());
                if (dir == 0) joint.steps.push_back(StepOp{OP_ADD, Ti, d, Tj});
                else joint.steps.push_back(StepOp{OP_SUB, Tj, d, Ti});

                int net = 0;
                if (verify_chain_against_K(joint, sorted_K, L, net)) {
                    joint.net_ops = net;
                    out_joint.push_back(std::move(joint));
                    ++added_tdiff;
                    break;
                }
            }
        }
    }

    // Mode B: Shared D1/D2 anchor product p near adjacent target pairs (T_i, T_j):
    //   T_i = p +- r_1, T_j = p +- r_2 with both r_1, r_2 in K U D1 U D2 U D3!
    const auto& hD1 = engine.host_D1();
    const auto& hD2 = engine.host_D2_mat();

    struct AnchorCand {
        uint64_t p;
        uint32_t idx;
        bool is_d2;
        uint64_t Ti;
        uint64_t Tj;
        uint64_t r1;
        uint64_t r2;
    };
    std::vector<AnchorCand> acands;
    std::vector<uint64_t> aqueries;

    auto collect_near_d1 = [&](uint64_t key, uint64_t Ti, uint64_t Tj) {
        if (hD1.empty()) return;
        auto it = std::lower_bound(hD1.begin(), hD1.end(), key);
        int pos = static_cast<int>(it - hD1.begin());
        int lo = std::max(0, pos - 3);
        int hi = std::min(static_cast<int>(hD1.size()) - 1, pos + 3);
        for (int idx = lo; idx <= hi; ++idx) {
            uint64_t p = hD1[idx];
            if (p == Ti || p == Tj) continue;
            uint64_t r1 = (Ti > p) ? (Ti - p) : (p - Ti);
            uint64_t r2 = (Tj > p) ? (Tj - p) : (p - Tj);
            acands.push_back(AnchorCand{p, static_cast<uint32_t>(idx), false, Ti, Tj, r1, r2});
            aqueries.push_back(r1);
            aqueries.push_back(r2);
        }
    };

    auto collect_near_d2 = [&](uint64_t key, uint64_t Ti, uint64_t Tj) {
        if (hD2.empty()) return;
        auto it = std::lower_bound(hD2.begin(), hD2.end(), key,
            [](const D2ParentRec& a, uint64_t val) { return a.val < val; });
        int pos = static_cast<int>(it - hD2.begin());
        int lo = std::max(0, pos - 3);
        int hi = std::min(static_cast<int>(hD2.size()) - 1, pos + 3);
        for (int idx = lo; idx <= hi; ++idx) {
            uint64_t p = hD2[idx].val;
            if (p == Ti || p == Tj) continue;
            uint64_t r1 = (Ti > p) ? (Ti - p) : (p - Ti);
            uint64_t r2 = (Tj > p) ? (Tj - p) : (p - Tj);
            acands.push_back(AnchorCand{p, static_cast<uint32_t>(idx), true, Ti, Tj, r1, r2});
            aqueries.push_back(r1);
            aqueries.push_back(r2);
        }
    };

    for (size_t i = 0; i < NT; ++i) {
        for (size_t j = i + 1; j < std::min(NT, i + 3); ++j) {
            uint64_t Ti = T_rem[i];
            uint64_t Tj = T_rem[j];
            uint64_t mid = Ti + ((Tj - Ti) >> 1);
            collect_near_d1(Ti, Ti, Tj);
            collect_near_d1(mid, Ti, Tj);
            collect_near_d2(Ti, Ti, Tj);
            collect_near_d2(mid, Ti, Tj);
        }
    }

    if (!aqueries.empty()) {
        std::vector<uint8_t> hits;
        engine.probe_bloom_batch(aqueries, hits);
        int added_anc = 0;
        for (size_t ci = 0; ci < acands.size() && added_anc < 12; ++ci) {
            const auto& ac = acands[ci];
            bool ok1 = hits[2 * ci] != 0U || std::binary_search(sorted_K.begin(), sorted_K.end(), ac.r1);
            bool ok2 = hits[2 * ci + 1] != 0U || std::binary_search(sorted_K.begin(), sorted_K.end(), ac.r2);
            if (!ok1 || !ok2) continue;

            std::vector<StepOp> st1, st2;
            bool res1 = engine.is_d3_active() ? engine.resolve_d3(ac.r1, st1) : engine.resolve_d2(ac.r1, st1);
            if (!res1) continue;
            bool res2 = engine.is_d3_active() ? engine.resolve_d3(ac.r2, st2) : engine.resolve_d2(ac.r2, st2);
            if (!res2) continue;

            CandidateChain joint;
            joint.target = ac.Ti;
            joint.target2 = ac.Tj;
            joint.source = MOD_JOINT_PAIR_ANCHOR;
            if (ac.is_d2) engine.append_d2_mat_steps_public(ac.idx, joint.steps);
            else engine.append_d1_steps_public(ac.idx, joint.steps);
            joint.steps.insert(joint.steps.end(), st1.begin(), st1.end());
            joint.steps.insert(joint.steps.end(), st2.begin(), st2.end());
            if (ac.Ti > ac.p) joint.steps.push_back(StepOp{OP_ADD, ac.p, ac.r1, ac.Ti});
            else joint.steps.push_back(StepOp{OP_SUB, ac.p, ac.r1, ac.Ti});
            if (ac.Tj > ac.p) joint.steps.push_back(StepOp{OP_ADD, ac.p, ac.r2, ac.Tj});
            else joint.steps.push_back(StepOp{OP_SUB, ac.p, ac.r2, ac.Tj});

            int net = 0;
            if (verify_chain_against_K(joint, sorted_K, L, net) && net <= 11) {
                joint.net_ops = net;
                out_joint.push_back(std::move(joint));
                ++added_anc;
            }
        }
    }
}

// ---------------- Warm Helpers (adapted cleanly for Arm 2a) ----------------

struct ConeAnalysis {
    std::vector<uint64_t> unique_targets;
    std::vector<int> target_node;
    std::vector<std::vector<int>> cones;
    std::vector<int> reach_count;
    std::vector<std::vector<int>> excl_nodes;
    std::vector<int> excl_cost;
};

ConeAnalysis analyze_cones(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    ConeAnalysis ca;
    std::vector<uint64_t> ut;
    ut.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) ut.push_back(static_cast<uint64_t>(t));
    std::sort(ut.begin(), ut.end());
    ut.erase(std::unique(ut.begin(), ut.end()), ut.end());
    ca.unique_targets = std::move(ut);

    const int NT = static_cast<int>(ca.unique_targets.size());
    const int N = static_cast<int>(dag.nodes.size());
    ca.target_node.assign(static_cast<size_t>(NT), -1);
    for (int ti = 0; ti < NT; ++ti) {
        uint64_t tv = ca.unique_targets[ti];
        for (int u = 0; u < N; ++u) {
            if (dag.nodes[u].val == tv) { ca.target_node[ti] = u; break; }
        }
    }

    ca.cones.resize(static_cast<size_t>(NT));
    ca.reach_count.assign(static_cast<size_t>(N), 0);
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0U);
    std::vector<int> st;
    st.reserve(static_cast<size_t>(N));

    for (int ti = 0; ti < NT; ++ti) {
        int root = ca.target_node[ti];
        if (root < 0) continue;
        std::fill(vis.begin(), vis.end(), 0U);
        st.clear();
        st.push_back(root);
        vis[root] = 1U;
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (!dag.nodes[u].is_start) {
                ca.cones[ti].push_back(u);
                int a = dag.nodes[u].pred_a;
                int b = dag.nodes[u].pred_b;
                if (a >= 0 && !vis[a]) { vis[a] = 1U; st.push_back(a); }
                if (b >= 0 && !vis[b]) { vis[b] = 1U; st.push_back(b); }
            }
        }
        for (int u : ca.cones[ti]) ++ca.reach_count[u];
    }

    ca.excl_nodes.resize(static_cast<size_t>(NT));
    ca.excl_cost.assign(static_cast<size_t>(NT), 0);
    for (int ti = 0; ti < NT; ++ti) {
        for (int u : ca.cones[ti]) {
            if (ca.reach_count[u] == 1) ca.excl_nodes[ti].push_back(u);
        }
        ca.excl_cost[ti] = static_cast<int>(ca.excl_nodes[ti].size());
    }
    return ca;
}

struct DagLiveness {
    std::vector<int> birth;
    std::vector<int> death;
    std::vector<int> live_at;
    std::unordered_map<uint64_t, std::pair<int, int>> val_span;
    int peak = 0;
};

DagLiveness compute_dag_liveness(const SsaDag& dag) {
    DagLiveness dl;
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int n_ops = std::max(0, N - S);
    dl.birth.assign(static_cast<size_t>(N), -1);
    dl.death.assign(static_cast<size_t>(N), -1);
    dl.live_at.assign(static_cast<size_t>(n_ops), 0);

    for (int u = S; u < N; ++u) {
        int step = u - S;
        dl.birth[u] = step;
        dl.death[u] = step;
        int a = dag.nodes[u].pred_a;
        int b = dag.nodes[u].pred_b;
        if (a >= 0) dl.death[a] = std::max(dl.death[a], step);
        if (b >= 0) dl.death[b] = std::max(dl.death[b], step);
    }
    for (int t = 0; t < n_ops; ++t) {
        int cnt = 0;
        for (int u = 0; u < N; ++u) {
            if (dl.birth[u] <= t && dl.death[u] >= t) ++cnt;
        }
        dl.live_at[t] = cnt;
        if (cnt > dl.peak) dl.peak = cnt;
    }
    dl.val_span.reserve(static_cast<size_t>(N) * 2 + 16);
    for (int u = 0; u < N; ++u) {
        auto it = dl.val_span.find(dag.nodes[u].val);
        if (it == dl.val_span.end()) {
            dl.val_span.emplace(dag.nodes[u].val, std::make_pair(dl.birth[u], dl.death[u]));
        } else {
            it->second.first = std::min(it->second.first, dl.birth[u]);
            it->second.second = std::max(it->second.second, dl.death[u]);
        }
    }
    return dl;
}

int chain_liveness_penalty(const CandidateChain& ch, const DagLiveness& dl, int anchor_step, int R) {
    int pen = 0;
    std::unordered_set<uint64_t> seen;
    const int n_ops = static_cast<int>(dl.live_at.size());
    for (const auto& st : ch.steps) {
        uint64_t ops[2] = {st.a, st.b};
        for (uint64_t v : ops) {
            if (!seen.insert(v).second) continue;
            auto it = dl.val_span.find(v);
            if (it == dl.val_span.end()) continue;
            int b = it->second.first;
            int d = it->second.second;
            if (b < 0 || (anchor_step >= b && anchor_step <= d)) continue;
            int lo = std::clamp(std::min(anchor_step, d), 0, std::max(0, n_ops - 1));
            int hi = std::clamp(std::max(anchor_step, b), 0, std::max(0, n_ops - 1));
            int hot = 0;
            for (int t = lo; t <= hi; ++t) {
                if (dl.live_at[t] >= R - 1) ++hot;
            }
            pen += hot * 10 + (hi - lo);
        }
    }
    return pen;
}

void extract_kept(
    const SsaDag& dag,
    const std::vector<uint8_t>& remove_mask,
    SsaDag& kept_dag,
    std::vector<uint64_t>& out_K) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<int> remap(static_cast<size_t>(N), -1);
    kept_dag.n_starts = dag.n_starts;
    kept_dag.nodes.clear();
    kept_dag.nodes.reserve(static_cast<size_t>(N));
    out_K.clear();
    out_K.reserve(static_cast<size_t>(N));

    for (int u = 0; u < N; ++u) {
        if (!dag.nodes[u].is_start && remove_mask[u]) continue;
        SsaNode nd = dag.nodes[u];
        if (!nd.is_start) {
            nd.pred_a = remap[nd.pred_a];
            nd.pred_b = remap[nd.pred_b];
            if (nd.pred_a < 0 || nd.pred_b < 0) continue;
        }
        int new_id = static_cast<int>(kept_dag.nodes.size());
        remap[u] = new_id;
        kept_dag.nodes.push_back(nd);
        out_K.push_back(nd.val);
    }
    std::sort(out_K.begin(), out_K.end());
    out_K.erase(std::unique(out_K.begin(), out_K.end()), out_K.end());
}

bool append_chains_to_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& kept_dag,
    const std::vector<const CandidateChain*>& chains,
    SsaDag& out_dag,
    int anchor_node_id = -1) {
    out_dag = kept_dag;
    std::unordered_map<uint64_t, int> val_to_id;
    val_to_id.reserve(kept_dag.nodes.size() * 2 + 64);
    for (size_t i = 0; i < kept_dag.nodes.size(); ++i) {
        int id = static_cast<int>(i);
        uint64_t v = kept_dag.nodes[i].val;
        auto it = val_to_id.find(v);
        if (it == val_to_id.end()) {
            val_to_id.emplace(v, id);
        } else if (anchor_node_id < 0) {
            it->second = id;
        } else {
            int cur_d = std::abs(it->second - anchor_node_id);
            int new_d = std::abs(id - anchor_node_id);
            if (new_d < cur_d || (new_d == cur_d && id <= anchor_node_id)) {
                it->second = id;
            }
        }
    }
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    for (const CandidateChain* ch : chains) {
        if (!ch) continue;
        for (const StepOp& st : ch->steps) {
            if (val_to_id.find(st.out) != val_to_id.end()) continue;
            auto ita = val_to_id.find(st.a);
            auto itb = val_to_id.find(st.b);
            if (ita == val_to_id.end() || itb == val_to_id.end()) return false;
            uint64_t check = 0ULL;
            if (!eval_op(st.op, st.a, st.b, L, check) || check != st.out) return false;
            int nid = static_cast<int>(out_dag.nodes.size());
            out_dag.nodes.push_back(SsaNode{st.op, ita->second, itb->second, st.out, false});
            val_to_id.emplace(st.out, nid);
        }
        if (val_to_id.find(ch->target) == val_to_id.end()) return false;
    }

    out_dag = run_dce(puzzle, out_dag);
    return true;
}

}  // namespace

// ---------------- Public SSA / Scheduling API ----------------

bool lift_program_to_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    SsaDag& out_dag) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    out_dag.n_starts = S;
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(S) + prog.size());

    std::vector<int> reg_node(static_cast<size_t>(R), -1);
    for (int i = 0; i < S; ++i) {
        out_dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, static_cast<uint64_t>(puzzle.starting_values[i]), true});
        reg_node[i] = i;
    }

    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) return false;
        int na = reg_node[ins.i];
        int nb = reg_node[ins.j];
        if (na < 0 || nb < 0) return false;
        Op op = char_to_op(ins.op);
        uint64_t out = 0ULL;
        if (!eval_op(op, out_dag.nodes[na].val, out_dag.nodes[nb].val, L, out)) return false;
        int nid = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(SsaNode{op, na, nb, out, false});
        reg_node[ins.d] = nid;
    }
    return true;
}

SsaDag run_dce(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    std::vector<uint8_t> keep(static_cast<size_t>(N), 0U);
    for (int i = 0; i < dag.n_starts && i < N; ++i) keep[i] = 1U;

    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    std::unordered_set<uint64_t> rooted;
    std::vector<int> st;
    for (int u = 0; u < N; ++u) {
        uint64_t v = dag.nodes[u].val;
        if (tset.count(v) && rooted.insert(v).second) {
            if (!keep[u]) { keep[u] = 1U; st.push_back(u); }
        }
    }
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        if (dag.nodes[u].is_start) continue;
        int a = dag.nodes[u].pred_a;
        int b = dag.nodes[u].pred_b;
        if (a >= 0 && !keep[a]) { keep[a] = 1U; st.push_back(a); }
        if (b >= 0 && !keep[b]) { keep[b] = 1U; st.push_back(b); }
    }

    SsaDag clean;
    clean.n_starts = dag.n_starts;
    std::vector<int> remap(static_cast<size_t>(N), -1);
    for (int u = 0; u < N; ++u) {
        if (!keep[u]) continue;
        SsaNode nd = dag.nodes[u];
        if (!nd.is_start) {
            nd.pred_a = remap[nd.pred_a];
            nd.pred_b = remap[nd.pred_b];
        }
        remap[u] = static_cast<int>(clean.nodes.size());
        clean.nodes.push_back(nd);
    }
    return clean;
}

bool schedule_and_verify_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    uint64_t seed,
    bool thorough_fallback,
    int max_recomp_fallback,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr) {
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, dag);

    auto try_fixed = [&](reg_sched::Mode mode, double budget_ms, bool early_stop, int max_recomp) -> bool {
        reg_sched::ScheduleOptions opts;
        opts.mode = mode;
        opts.target_registers = puzzle.registers;
        opts.early_stop_at_target = early_stop;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = max_recomp;
        opts.time_budget_ms = budget_ms;
        opts.seed = seed;
        opts.verify = true;
        opts.check_competition_limits = true;

        reg_sched::ScheduleResult sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > puzzle.registers) return false;
        out_prog = std::move(prog);
        out_vr = std::move(vr);
        return true;
    };

    auto try_valset = [&](double budget_ms, int max_recomp) -> bool {
        std::vector<uint64_t> vset;
        vset.reserve(dag.nodes.size());
        for (const auto& nd : dag.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = puzzle.registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = max_recomp;
        opts.time_budget_ms = budget_ms;
        opts.seed = seed + 77ULL;
        opts.verify = true;
        opts.check_competition_limits = true;

        reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(spec, vset, opts);
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > puzzle.registers) return false;
        out_prog = std::move(prog);
        out_vr = std::move(vr);
        return true;
    };

    if (try_fixed(reg_sched::Mode::Fast, 25.0, false, 0)) return true;
    if (thorough_fallback) {
        if (try_fixed(reg_sched::Mode::Thorough, 250.0, true, 0)) return true;
        if (try_valset(250.0, 0)) return true;
    }
    if (max_recomp_fallback > 0) {
        if (try_fixed(reg_sched::Mode::Thorough, 350.0, true, max_recomp_fallback)) return true;
        if (try_valset(350.0, max_recomp_fallback)) return true;
    }
    return false;
}

// ---------------- Arm 2a: Post-Cold GPU Warm D2/Pair-Ripout ----------------

void run_gpu_warm_polish(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuRegBeamEngine& engine,
    double time_budget_sec,
    int max_rounds,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    int& out_rounds,
    int& out_strict_found,
    int& out_strict_rejected,
    std::map<std::string, ModuleAttribution>& out_attr) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    out_rounds = 0;
    out_strict_found = 0;
    out_strict_rejected = 0;
    out_attr.clear();

    out_vr = santa2026::verify_program(puzzle, init_prog, true);
    out_prog = init_prog;
    if (!out_vr.valid) return;

    SsaDag cur_dag;
    if (!lift_program_to_dag(puzzle, init_prog, cur_dag)) return;
    cur_dag = run_dce(puzzle, cur_dag);

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;
    uint64_t sched_seed = seed;

    for (int round = 0; round < max_rounds && elapsed() < time_budget_sec * 0.95; ++round) {
        bool round_improved = false;
        ++out_rounds;

        // Cross-recipe peak decompression on high-peak cold basins (round 0)
        if (round == 0 && out_vr.peak_live_regs >= R - 2) {
            reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
            std::vector<uint64_t> vset;
            vset.reserve(cur_dag.nodes.size());
            for (const auto& nd : cur_dag.nodes) vset.push_back(nd.val);
            std::sort(vset.begin(), vset.end());
            vset.erase(std::unique(vset.begin(), vset.end()), vset.end());
            reg_sched::ScheduleOptions copts;
            copts.mode = reg_sched::Mode::Thorough;
            copts.target_registers = R;
            copts.early_stop_at_target = false;
            copts.allow_cross_recipes = true;
            copts.prune_dead_nodes = true;
            copts.minimize_peak_strictly = true;
            copts.max_recomputations = 0;
            copts.time_budget_ms = 350.0;
            copts.seed = ++sched_seed;
            copts.verify = true;
            auto sr = reg_sched::schedule_value_set(spec, vset, copts);
            if (sr.feasible && sr.verified) {
                auto cprog = from_sched_prog(sr.program);
                auto cvr = santa2026::verify_program(puzzle, cprog, true);
                if (cvr.valid && cvr.peak_live_regs <= R &&
                    (cvr.length < out_vr.length ||
                     (cvr.length == out_vr.length && cvr.peak_live_regs < out_vr.peak_live_regs))) {
                    if (cvr.length < out_vr.length) {
                        out_attr["reg_sched_cross_recipe"].wins += 1;
                        out_attr["reg_sched_cross_recipe"].ops_saved += (out_vr.length - cvr.length);
                        round_improved = true;
                    }
                    out_vr = cvr;
                    out_prog = std::move(cprog);
                    lift_program_to_dag(puzzle, out_prog, cur_dag);
                    cur_dag = run_dce(puzzle, cur_dag);
                }
            }
        }

        // Phase A: Single-target GPU D2 + Backward Peel Beam + Full-D2 Streaming rip-out
        ConeAnalysis ca = analyze_cones(puzzle, cur_dag);
        DagLiveness cur_live = compute_dag_liveness(cur_dag);
        const int NT = static_cast<int>(ca.unique_targets.size());
        std::vector<int> order(static_cast<size_t>(NT));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (ca.excl_cost[a] != ca.excl_cost[b]) return ca.excl_cost[a] > ca.excl_cost[b];
            return ca.unique_targets[a] > ca.unique_targets[b];
        });

        for (int ti_ord = 0; ti_ord < NT && elapsed() < time_budget_sec * 0.78; ++ti_ord) {
            if (ti_ord > 0 && round_improved) {
                ca = analyze_cones(puzzle, cur_dag);
                cur_live = compute_dag_liveness(cur_dag);
            }
            int ti = order[ti_ord];
            if (ti >= static_cast<int>(ca.excl_cost.size())) continue;
            int ex = ca.excl_cost[ti];
            if (ex <= 1) continue;
            uint64_t T = ca.unique_targets[ti];
            int anchor_step = std::max(0, ca.target_node[ti] - cur_dag.n_starts);

            std::vector<uint8_t> rmask(cur_dag.nodes.size(), 0U);
            for (int u : ca.excl_nodes[ti]) rmask[u] = 1U;
            SsaDag kept_dag;
            std::vector<uint64_t> K_kept;
            extract_kept(cur_dag, rmask, kept_dag, K_kept);
            if (K_kept.empty()) continue;

            engine.build_index(K_kept, L, false);

            std::vector<CandidateChain> cands;
            BeamConfig bcfg;
            bcfg.beam_width = (ex >= 6) ? 65536 : 32768;
            bcfg.expand_width = (ex >= 6) ? 32768 : 16384;
            bcfg.d1_div_subset = 8192;
            bcfg.max_chains_out = 20;
            bcfg.strict_cap_ops = ex - 1;
            bcfg.enable_d1_peel = true;
            bcfg.enable_exact_div = true;
            bcfg.stop_on_strict_win = false;
            engine.run_backward_beam(T, ex - 1, bcfg, cands);

            if (ex - 1 >= 5) {
                int best_found = ex;
                for (const auto& c : cands) best_found = std::min(best_found, c.net_ops);
                if (best_found >= ex - 1) {
                    StreamConfig scfg;
                    scfg.max_shift_targets = (ex >= 7) ? 10 : 6;
                    scfg.range_radius = 64;
                    scfg.max_chains_out = 16;
                    scfg.strict_cap_ops = ex - 1;
                    scfg.enable_7op_mulk = (ex >= 8);
                    engine.run_full_d2_stream(T, ex - 1, scfg, cands);
                }
            }

            if (cands.empty()) continue;
            struct RC { int idx; int net; int lpen; };
            std::vector<RC> rvec;
            rvec.reserve(cands.size());
            for (size_t i = 0; i < cands.size(); ++i) {
                rvec.push_back(RC{static_cast<int>(i), cands[i].net_ops,
                                  chain_liveness_penalty(cands[i], cur_live, anchor_step, R)});
            }
            std::sort(rvec.begin(), rvec.end(), [](const RC& a, const RC& b) {
                if (a.net != b.net) return a.net < b.net;
                return a.lpen < b.lpen;
            });

            int tried = 0;
            for (const auto& rc : rvec) {
                if (tried >= 16) break;
                const auto& ch = cands[rc.idx];
                if (ch.net_ops >= ex) break;
                ++tried;

                SsaDag cand_dag;
                if (!append_chains_to_dag(puzzle, kept_dag, {&ch}, cand_dag, ca.target_node[ti])) continue;
                int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                if (cand_ops >= out_vr.length) continue;

                ++out_strict_found;
                int spare_recomp = std::min(4, std::max(0, out_vr.length - cand_ops - 1));
                std::vector<santa2026::Instruction> prog;
                santa2026::VerifyResult vr;
                if (!schedule_and_verify_dag(puzzle, cand_dag, ++sched_seed, true, spare_recomp, prog, vr)) {
                    ++out_strict_rejected;
                    continue;
                }
                if (vr.length < out_vr.length) {
                    int saved = out_vr.length - vr.length;
                    out_vr = vr;
                    out_prog = std::move(prog);
                    lift_program_to_dag(puzzle, out_prog, cur_dag);
                    cur_dag = run_dce(puzzle, cur_dag);
                    auto& attr = out_attr[source_module_name(ch.source)];
                    attr.wins += 1;
                    attr.ops_saved += saved;
                    round_improved = true;
                    break;
                }
            }
        }

        if (round_improved) continue;

        // Phase B: 2-target pair rip-out
        if (elapsed() >= time_budget_sec * 0.90) break;
        ca = analyze_cones(puzzle, cur_dag);
        const int NT2 = static_cast<int>(ca.unique_targets.size());
        std::vector<std::vector<int>> owners(cur_dag.nodes.size());
        for (int ti = 0; ti < NT2; ++ti) {
            for (int u : ca.cones[ti]) {
                if (ca.reach_count[u] == 2) owners[u].push_back(ti);
            }
        }
        std::map<std::pair<int, int>, std::vector<int>> pnodes;
        for (size_t u = 0; u < owners.size(); ++u) {
            if (owners[u].size() == 2) {
                int a = std::min(owners[u][0], owners[u][1]);
                int b = std::max(owners[u][0], owners[u][1]);
                pnodes[{a, b}].push_back(static_cast<int>(u));
            }
        }
        struct PC { int ti; int tj; int sh; int jx; std::vector<int> r2; };
        std::vector<PC> pairs;
        for (auto& kv : pnodes) {
            int a = kv.first.first, b = kv.first.second;
            int sh = static_cast<int>(kv.second.size());
            int jx = ca.excl_cost[a] + ca.excl_cost[b] + sh;
            if (jx >= 4) pairs.push_back(PC{a, b, sh, jx, std::move(kv.second)});
        }
        std::sort(pairs.begin(), pairs.end(), [](const PC& x, const PC& y) {
            if (x.sh != y.sh) return x.sh > y.sh;
            return x.jx > y.jx;
        });

        bool pair_improved = false;
        int attempts = 0;
        for (const auto& pc : pairs) {
            if (attempts >= 16 || elapsed() >= time_budget_sec * 0.93) break;
            ++attempts;
            std::vector<uint8_t> rmask(cur_dag.nodes.size(), 0U);
            for (int u : ca.excl_nodes[pc.ti]) rmask[u] = 1U;
            for (int u : ca.excl_nodes[pc.tj]) rmask[u] = 1U;
            for (int u : pc.r2) rmask[u] = 1U;

            SsaDag kept_dag;
            std::vector<uint64_t> K_pair;
            extract_kept(cur_dag, rmask, kept_dag, K_pair);
            if (K_pair.empty()) continue;

            uint64_t Ta = ca.unique_targets[pc.ti];
            uint64_t Tb = ca.unique_targets[pc.tj];
            for (int ord = 0; ord < 2 && !pair_improved && elapsed() < time_budget_sec * 0.93; ++ord) {
                uint64_t T1 = (ord == 0) ? Ta : Tb;
                uint64_t T2 = (ord == 0) ? Tb : Ta;
                engine.build_index(K_pair, L, false);

                int budget1 = std::min(8, pc.jx - 1);
                if (budget1 < 1) continue;
                BeamConfig bcfg;
                bcfg.beam_width = 32768;
                bcfg.expand_width = 16384;
                bcfg.max_chains_out = 4;
                std::vector<CandidateChain> c1;
                engine.run_backward_beam(T1, budget1, bcfg, c1);
                if (c1.empty()) continue;
                std::sort(c1.begin(), c1.end(), [](const CandidateChain& a, const CandidateChain& b) {
                    return a.net_ops < b.net_ops;
                });

                for (size_t ci = 0; ci < std::min<size_t>(c1.size(), 3) && !pair_improved; ++ci) {
                    int rem_b = pc.jx - c1[ci].net_ops - 1;
                    if (rem_b < 0) continue;
                    std::vector<uint64_t> K_mid = K_pair;
                    for (const auto& st : c1[ci].steps) K_mid.push_back(st.out);
                    engine.build_index(K_mid, L, false);

                    std::vector<CandidateChain> c2;
                    engine.run_backward_beam(T2, std::min(8, rem_b), bcfg, c2);
                    if (c2.empty()) continue;
                    std::sort(c2.begin(), c2.end(), [](const CandidateChain& a, const CandidateChain& b) {
                        return a.net_ops < b.net_ops;
                    });
                    for (size_t cj = 0; cj < std::min<size_t>(c2.size(), 3); ++cj) {
                        if (c1[ci].net_ops + c2[cj].net_ops >= pc.jx) break;
                        SsaDag cand_dag;
                        if (!append_chains_to_dag(puzzle, kept_dag, {&c1[ci], &c2[cj]}, cand_dag)) continue;
                        int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                        if (cand_ops >= out_vr.length) continue;

                        std::vector<santa2026::Instruction> prog;
                        santa2026::VerifyResult vr;
                        int spare = std::min(4, std::max(0, out_vr.length - cand_ops - 1));
                        if (schedule_and_verify_dag(puzzle, cand_dag, ++sched_seed, true, spare, prog, vr) &&
                            vr.length < out_vr.length) {
                            int saved = out_vr.length - vr.length;
                            out_vr = vr;
                            out_prog = std::move(prog);
                            lift_program_to_dag(puzzle, out_prog, cur_dag);
                            cur_dag = run_dce(puzzle, cur_dag);
                            out_attr[source_module_name(MOD_PAIR_RIPOUT)].wins += 1;
                            out_attr[source_module_name(MOD_PAIR_RIPOUT)].ops_saved += saved;
                            pair_improved = true;
                            break;
                        }
                    }
                }
            }
            if (pair_improved) break;
        }
        if (!pair_improved) break;
    }
}

// ---------------- Main Entry Point: Register-Live Multi-Target GPU Cold Beam ----------------

ColdSolveReport solve_cold_regbeam(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    bool run_gpu_warm) {
    auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    ColdSolveReport rep;
    rep.puzzle_id = puzzle.id;
    engine.reset_stats();

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;

    std::vector<uint64_t> all_targets_vec;
    all_targets_vec.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) all_targets_vec.push_back(static_cast<uint64_t>(t));
    std::sort(all_targets_vec.begin(), all_targets_vec.end());
    all_targets_vec.erase(std::unique(all_targets_vec.begin(), all_targets_vec.end()), all_targets_vec.end());
    std::unordered_set<uint64_t> all_targets_set(all_targets_vec.begin(), all_targets_vec.end());

    const int K_total = static_cast<int>(all_targets_vec.size());
    const int max_bits = all_targets_vec.empty() ? 1 : bit_len(all_targets_vec.back());

    bool have_best = false;
    santa2026::VerifyResult best_vr{};
    std::vector<santa2026::Instruction> best_prog;
    int best_pre_dce = 0;
    EvictionTelemetry best_evict{};
    int best_joint_used = 0;
    int best_batch_used = 0;
    int best_qsplit_used = 0;

    uint64_t sched_seed = cfg.seed;

    // =========================================================================
    // Wave 29 v2: Hybrid Cold Portfolio
    //   Pass 0 & Pass 1: RegSched-Gated Full-K Multi-Target GPU Cold Beam
    //     - Full DAG value set K (|K| grows 20 -> 240+, unlocking Full-D2 Streaming
    //       10M-25M D2 values & |D1|=45K backward peel!)
    //     - Live reg_sched peak gating (<= 47 until final 4 targets, <= 48 at end)
    //       at EVERY branch expansion + peak-safe sub-bank rescue
    //   Pass 2: LiveRegMachine (|R| <= 45) orthogonal diversity & 100%-feasible backstop
    // =========================================================================
    struct FullKPassSpec {
        int beam_states;
        int branch_per_state;
        double alpha_shared;
        int soft_peak_base;
        int seed_offset;
        double start_frac_gate;
        double deadline_frac;
    };

    const std::vector<FullKPassSpec> fullk_passes = {
        {std::min(6, std::max(4, cfg.beam_states - 2)), cfg.branch_per_state, cfg.alpha_shared, 34, 0, 1.00, 0.54},
        {std::min(6, std::max(4, cfg.beam_states - 2)), cfg.branch_per_state, std::min(0.85, cfg.alpha_shared + 0.25), 32, 2, 0.58, 0.84},
        {std::min(8, cfg.beam_states), cfg.branch_per_state, std::max(0.20, cfg.alpha_shared - 0.20), 38, 1, 0.72, 0.91},
        {std::min(8, cfg.beam_states), cfg.branch_per_state, std::min(0.90, cfg.alpha_shared + 0.35), 36, 3, 0.86, 0.96},
    };

    for (size_t pi = 0; pi < fullk_passes.size(); ++pi) {
        const auto& ps = fullk_passes[pi];
        if (have_best && elapsed() >= cfg.cold_time_sec * ps.start_frac_gate) break;
        const double pass_deadline = cfg.cold_time_sec * ps.deadline_frac;

        std::vector<std::vector<DagBeamState>> beam(static_cast<size_t>(K_total + 1));

        // Populate 4 diverse hub-dense DAG seeds
        const int n_seeds = std::min(4, std::max(2, ps.beam_states));
        for (int sv = 0; sv < n_seeds; ++sv) {
            int variant = (sv + ps.seed_offset) % 4;
            DagBeamState init_st;
            init_st.dag = build_dag_seed_variant(puzzle, variant, all_targets_vec);
            init_st.K.reserve(init_st.dag.nodes.size());
            for (const auto& nd : init_st.dag.nodes) init_st.K.push_back(nd.val);
            std::sort(init_st.K.begin(), init_st.K.end());
            init_st.K.erase(std::unique(init_st.K.begin(), init_st.K.end()), init_st.K.end());
            for (uint64_t t : all_targets_vec) {
                if (!std::binary_search(init_st.K.begin(), init_st.K.end(), t)) {
                    init_st.T_rem.push_back(t);
                }
            }
            init_st.ops = static_cast<int>(init_st.dag.nodes.size()) - init_st.dag.n_starts;
            int pk0 = 0;
            if (!check_partial_dag_peak(puzzle, init_st.dag, R - 2, ++sched_seed, false, pk0)) {
                pk0 = std::min(R - 4, init_st.ops + init_st.dag.n_starts);
            }
            init_st.peak_live = pk0;
            init_st.est_rem = estimate_remaining_ops(init_st.K, init_st.T_rem);
            int covered = K_total - static_cast<int>(init_st.T_rem.size());
            beam[covered].push_back(std::move(init_st));
        }

        // Advance wavefront layer by layer from k = 0 .. K_total - 1
        for (int k = 0; k < K_total; ++k) {
            auto& layer = beam[k];
            if (layer.empty()) continue;

            int W_eff = ps.beam_states;
            double time_left = pass_deadline - elapsed();
            int layers_left = std::max(1, K_total - k);
            double sec_per_layer = time_left / static_cast<double>(layers_left);
            if (have_best && sec_per_layer < 0.35) W_eff = std::min(W_eff, 1);
            else if (sec_per_layer < 0.70) W_eff = std::min(W_eff, 2);
            else if (sec_per_layer < 1.30) W_eff = std::min(W_eff, 4);

            const double soft_pk = static_cast<double>(ps.soft_peak_base) +
                static_cast<double>(R - 2 - ps.soft_peak_base) *
                (static_cast<double>(k) / static_cast<double>(std::max(1, K_total)));

            std::sort(layer.begin(), layer.end(), [&](const DagBeamState& a, const DagBeamState& b) {
                double pa = 0.35 * std::max(0.0, static_cast<double>(a.peak_live) - soft_pk);
                double pb = 0.35 * std::max(0.0, static_cast<double>(b.peak_live) - soft_pk);
                double fa = static_cast<double>(a.ops) + a.est_rem + pa;
                double fb = static_cast<double>(b.ops) + b.est_rem + pb;
                if (std::abs(fa - fb) > 1e-6) return fa < fb;
                return a.ops < b.ops;
            });

            std::vector<DagBeamState> pruned;
            pruned.reserve(static_cast<size_t>(W_eff));
            std::unordered_set<uint64_t> seen_states;
            for (auto& st : layer) {
                if (static_cast<int>(pruned.size()) >= W_eff) break;
                uint64_t fp = hash_t_rem(st.T_rem) ^ splitmix64(hash_k_set(st.K));
                if (!seen_states.insert(fp).second) continue;
                pruned.push_back(std::move(st));
            }
            layer.clear();

            const int peak_gate = (k < K_total - 4) ? std::min(R, R - 1) : R;

            for (size_t si = 0; si < pruned.size(); ++si) {
                const DagBeamState& st = pruned[si];
                const auto& T_rem = st.T_rem;
                if (T_rem.empty()) continue;

                const auto& cur_K = st.K;
                DagLiveness cur_live = compute_dag_liveness(st.dag);
                const int last_step = std::max(0, st.ops - 1);

                engine.build_index(cur_K, L, true);
                const auto& hD1 = engine.host_D1();

                std::vector<CandidateChain> all_cands;
                std::unordered_map<uint64_t, CandidateChain> best_single_by_T;
                auto record_single = [&](CandidateChain ch) {
                    auto it = best_single_by_T.find(ch.target);
                    if (it == best_single_by_T.end() || ch.net_ops < it->second.net_ops) {
                        best_single_by_T[ch.target] = ch;
                    }
                    all_cands.push_back(std::move(ch));
                };

                // 1) Instant 0..3-op exact screen across ALL remaining targets
                std::vector<uint8_t> bloom_hits;
                engine.probe_bloom_batch(T_rem, bloom_hits);
                int cheap_targets = 0;
                for (size_t ti = 0; ti < T_rem.size(); ++ti) {
                    uint64_t T = T_rem[ti];
                    if (std::binary_search(cur_K.begin(), cur_K.end(), T)) {
                        record_single(CandidateChain{T, 0ULL, {}, 0, MOD_BEAM_K_D1, false});
                        ++cheap_targets;
                        continue;
                    }
                    std::vector<StepOp> steps;
                    if (engine.resolve_d1(T, steps)) {
                        record_single(CandidateChain{T, 0ULL, std::move(steps), 1, MOD_BEAM_K_D1, false});
                        ++cheap_targets;
                        continue;
                    }
                    if (bloom_hits[ti]) {
                        if (engine.resolve_d2(T, steps)) {
                            CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D2, false};
                            int net = 0;
                            if (verify_chain_against_K(ch, cur_K, L, net)) {
                                ch.net_ops = net;
                                record_single(std::move(ch));
                                ++cheap_targets;
                            }
                            continue;
                        }
                        if (engine.is_d3_active() && engine.resolve_d3(T, steps)) {
                            CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D3, false};
                            int net = 0;
                            if (verify_chain_against_K(ch, cur_K, L, net)) {
                                ch.net_ops = net;
                                record_single(std::move(ch));
                                ++cheap_targets;
                            }
                        }
                    }
                }

                // 2) If |K| <= 56 (D3 active): Batched Multi-Target D2 +- D3 & D2*K +- D3
                if (engine.is_d3_active() && cheap_targets < 3) {
                    std::vector<std::vector<CandidateChain>> batch_out;
                    int b_max_ops = (max_bits >= 55) ? 7 : 6;
                    engine.run_batch_d2_d3_stream(T_rem, b_max_ops, cfg.stream_range_radius, 3, batch_out);
                    for (auto& bucket : batch_out) {
                        for (auto& ch : bucket) record_single(std::move(ch));
                    }
                }

                // 3) GPU Backward Peel Beam across top M_probe diverse targets
                int best_single_cost = 999;
                for (const auto& kv : best_single_by_T) {
                    best_single_cost = std::min(best_single_cost, kv.second.net_ops);
                }

                struct TProbeRank { size_t idx; double prio; };
                std::vector<TProbeRank> trank;
                trank.reserve(T_rem.size());
                for (size_t ti = 0; ti < T_rem.size(); ++ti) {
                    uint64_t T = T_rem[ti];
                    auto it = best_single_by_T.find(T);
                    if (it != best_single_by_T.end() && it->second.net_ops <= 2) continue;
                    int bt = bit_len(T);
                    auto lit = std::lower_bound(cur_K.begin(), cur_K.end(), T);
                    int min_diff_b = bt;
                    if (lit != cur_K.end()) min_diff_b = std::min(min_diff_b, bit_len(*lit - T));
                    if (lit != cur_K.begin()) min_diff_b = std::min(min_diff_b, bit_len(T - *std::prev(lit)));
                    double prio = static_cast<double>(min_diff_b) * 0.65 + static_cast<double>(bt) * 0.35;
                    if (((ti + static_cast<size_t>(k) + pi) % 5U) == 0U) prio -= 3.0;
                    trank.push_back(TProbeRank{ti, prio});
                }
                std::sort(trank.begin(), trank.end(), [](const TProbeRank& a, const TProbeRank& b) {
                    return a.prio < b.prio;
                });

                if (best_single_cost > 3 || static_cast<int>(best_single_by_T.size()) < ps.branch_per_state) {
                    int m_probe = cfg.probe_targets;
                    if (sec_per_layer < 0.70) m_probe = std::min(m_probe, 3);
                    else if (sec_per_layer < 1.30) m_probe = std::min(m_probe, 5);
                    if (best_single_cost <= 4) m_probe = std::min(m_probe, 4);
                    m_probe = std::min<int>(m_probe, static_cast<int>(trank.size()));

                    const int cap_default = (max_bits >= 55) ? 8 : ((max_bits >= 45) ? 7 : 6);
                    for (int pi_t = 0; pi_t < m_probe; ++pi_t) {
                        uint64_t T = T_rem[trank[pi_t].idx];
                        int cur_best_T = cap_default + 1;
                        auto it = best_single_by_T.find(T);
                        if (it != best_single_by_T.end()) cur_best_T = it->second.net_ops;
                        int cap = std::min(cap_default, cur_best_T - 1);
                        if (cap < 2) continue;

                        BeamConfig bcfg;
                        bcfg.beam_width = (cap >= 7) ? cfg.beam_width : std::min(cfg.beam_width, 16384);
                        bcfg.expand_width = (cap >= 7) ? cfg.expand_width : std::min(cfg.expand_width, 8192);
                        bcfg.d1_div_subset = 4096;
                        bcfg.max_chains_out = 5;
                        bcfg.enable_d1_peel = true;
                        bcfg.enable_exact_div = true;
                        bcfg.stop_on_strict_win = (best_single_cost <= 4);

                        std::vector<CandidateChain> bcands;
                        engine.run_backward_beam(T, cap, bcfg, bcands);
                        for (auto& ch : bcands) {
                            best_single_cost = std::min(best_single_cost, ch.net_ops);
                            record_single(std::move(ch));
                        }
                    }
                }

                // 4) Full-D2(K) Streaming MITM when |K| > 56 (!d3_active_)!
                //    Covers (15M)^2 = 2.25e14 D2+-D2 pairs & D2*K+-D2 across top targets!
                if (!engine.is_d3_active() && (best_single_cost >= 5 || static_cast<int>(best_single_by_T.size()) < 2) &&
                    sec_per_layer >= 0.45) {
                    int m_stream = (sec_per_layer >= 1.10) ? 2 : 1;
                    m_stream = std::min<int>(m_stream, static_cast<int>(trank.size()));
                    const int s_cap = (max_bits >= 55) ? 7 : 6;
                    for (int si_t = 0; si_t < m_stream; ++si_t) {
                        uint64_t T = T_rem[trank[si_t].idx];
                        auto it = best_single_by_T.find(T);
                        int cur_best_T = (it != best_single_by_T.end()) ? it->second.net_ops : (s_cap + 1);
                        int cap = std::min(s_cap, cur_best_T - 1);
                        if (cap < 4) continue;

                        StreamConfig scfg;
                        scfg.max_shift_targets = (sec_per_layer >= 1.10) ? 4 : 2;
                        scfg.range_radius = 48;
                        scfg.max_chains_out = 5;
                        scfg.enable_d2_addsub = true;
                        scfg.enable_d2_shift = true;
                        scfg.enable_d2_mulk = (cap >= 6);
                        scfg.enable_7op_mulk = (cap >= 7 && max_bits >= 55 && sec_per_layer >= 1.10);

                        std::vector<CandidateChain> scands;
                        engine.run_full_d2_stream(T, cap, scfg, scands);
                        for (auto& ch : scands) {
                            best_single_cost = std::min(best_single_cost, ch.net_ops);
                            record_single(std::move(ch));
                        }
                        if (best_single_cost <= 4 && static_cast<int>(best_single_by_T.size()) >= ps.branch_per_state) {
                            break;
                        }
                    }
                }

                // 5) 2-Target Joint Step Proposals
                if (T_rem.size() >= 2 && k + 2 <= K_total) {
                    propose_joint_pair_steps(cur_K, T_rem, L, best_single_by_T, engine, all_cands);
                }

                // 6) Deep 9-op peel / Full-K Quotient-Split (with D1 anchors!) ONLY if no candidate found
                if (all_cands.empty()) {
                    uint64_t T_fb = T_rem.front();
                    std::vector<CandidateChain> deep_c;
                    BeamConfig dcfg;
                    dcfg.beam_width = std::min(65536, cfg.beam_width * 2);
                    dcfg.expand_width = std::min(32768, cfg.expand_width * 2);
                    dcfg.max_chains_out = 3;
                    dcfg.stop_on_strict_win = true;
                    engine.run_backward_beam(T_fb, 9, dcfg, deep_c);
                    if (!deep_c.empty()) {
                        for (auto& ch : deep_c) all_cands.push_back(std::move(ch));
                    } else {
                        CandidateChain qch;
                        if (build_qsplit_gpu_chain_fullk(T_fb, cur_K, L, engine, qch)) {
                            all_cands.push_back(std::move(qch));
                        } else {
                            all_cands.push_back(build_guaranteed_fallback_chain(T_fb, cur_K, L));
                        }
                    }
                }

                // 7) Score candidates by multi-target marginal value + liveness penalty,
                //    then LIVE reg_sched peak-gate every child expansion!
                struct ScoredCand {
                    size_t idx;
                    double score;
                    int net_ops;
                };
                std::vector<ScoredCand> scored;
                scored.reserve(all_cands.size());
                for (size_t ci = 0; ci < all_cands.size(); ++ci) {
                    const auto& ch = all_cands[ci];
                    std::vector<uint64_t> T_after;
                    T_after.reserve(T_rem.size());
                    for (uint64_t t : T_rem) {
                        if (t != ch.target && t != ch.target2) T_after.push_back(t);
                    }
                    double sc = score_candidate_marginal(ch, cur_K, hD1, T_after, ps.alpha_shared);
                    double lpen = 0.006 * static_cast<double>(chain_liveness_penalty(ch, cur_live, last_step, R));
                    scored.push_back(ScoredCand{ci, sc + lpen, ch.net_ops});
                }
                std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
                    if (std::abs(a.score - b.score) > 1e-6) return a.score < b.score;
                    return a.net_ops < b.net_ops;
                });

                int expanded = 0;
                int thorough_tries = 0;
                std::unordered_set<uint64_t> branch_keys;
                int max_branches = ps.branch_per_state;
                if (W_eff <= 2) max_branches = std::min(max_branches, 2);

                auto try_push_cand = [&](const CandidateChain& ch, int gate_limit) -> bool {
                    SsaDag cand_dag;
                    if (!append_chain_no_dce(puzzle, st.dag, ch, cand_dag)) return false;

                    int new_pk = 0;
                    bool ok = check_partial_dag_peak(puzzle, cand_dag, gate_limit, ++sched_seed, false, new_pk);
                    if (!ok && thorough_tries < 2) {
                        ++thorough_tries;
                        ok = check_partial_dag_peak(puzzle, cand_dag, gate_limit, ++sched_seed, true, new_pk);
                    }
                    if (!ok) return false;

                    DagBeamState next_st;
                    next_st.dag = std::move(cand_dag);
                    next_st.K.reserve(next_st.dag.nodes.size());
                    for (const auto& nd : next_st.dag.nodes) next_st.K.push_back(nd.val);
                    std::sort(next_st.K.begin(), next_st.K.end());
                    next_st.K.erase(std::unique(next_st.K.begin(), next_st.K.end()), next_st.K.end());

                    std::unordered_set<uint64_t> newly_cov;
                    newly_cov.insert(ch.target);
                    if (ch.target2 != 0ULL) newly_cov.insert(ch.target2);
                    for (const auto& s : ch.steps) {
                        if (all_targets_set.count(s.out)) newly_cov.insert(s.out);
                    }
                    next_st.T_rem.reserve(T_rem.size());
                    for (uint64_t t : T_rem) {
                        if (!newly_cov.count(t)) next_st.T_rem.push_back(t);
                    }
                    next_st.peak_live = new_pk;
                    next_st.ops = static_cast<int>(next_st.dag.nodes.size()) - next_st.dag.n_starts;
                    next_st.joint_steps = st.joint_steps + (ch.target2 != 0ULL ? 1 : 0);
                    next_st.batch_d2d3_steps = st.batch_d2d3_steps +
                        ((ch.source == MOD_BATCH_D2_D3_ADDSUB || ch.source == MOD_BATCH_D2_D3_MULK ||
                          ch.source == MOD_BATCH_D2_D3_EXACT_DIV) ? 1 : 0);
                    next_st.qsplit_steps = st.qsplit_steps +
                        ((ch.source == MOD_COLD_QSPLIT || ch.source == MOD_COLD_FALLBACK) ? 1 : 0);
                    next_st.est_rem = estimate_remaining_ops(next_st.K, next_st.T_rem);

                    int next_cov = K_total - static_cast<int>(next_st.T_rem.size());
                    if (next_cov > k && next_cov <= K_total) {
                        beam[next_cov].push_back(std::move(next_st));
                        return true;
                    }
                    return false;
                };

                for (size_t sci = 0; sci < scored.size() && expanded < max_branches && sci < 18; ++sci) {
                    const auto& ch = all_cands[scored[sci].idx];
                    uint64_t bkey = splitmix64(ch.target) ^ splitmix64(ch.target2 + 17ULL);
                    if (branch_keys.count(bkey)) {
                        uint64_t hub_h = 0ULL;
                        for (const auto& s : ch.steps) {
                            if (s.out != ch.target && s.out != ch.target2) hub_h ^= splitmix64(s.out);
                        }
                        uint64_t bkey2 = bkey ^ splitmix64(hub_h + 1ULL);
                        if (hub_h == 0ULL || !branch_keys.insert(bkey2).second) continue;
                    } else {
                        branch_keys.insert(bkey);
                    }
                    if (try_push_cand(ch, peak_gate)) {
                        ++expanded;
                    }
                }

                // Peak-Safe Sub-Bank Rescue + Soft-Cap Continuation (<= R+4=52) so 60b beams NEVER die early!
                if (expanded == 0) {
                    thorough_tries = 0;  // fresh thorough budget for rescue!
                    auto K_safe = extract_peak_safe_K(st.dag, 44);
                    engine.build_index(K_safe, L, true);
                    uint64_t T_fb = T_rem.front();
                    std::vector<CandidateChain> safe_c;
                    BeamConfig scfg;
                    scfg.beam_width = 16384;
                    scfg.expand_width = 8192;
                    scfg.max_chains_out = 4;
                    scfg.stop_on_strict_win = true;
                    engine.run_backward_beam(T_fb, 8, scfg, safe_c);
                    for (const auto& ch : safe_c) {
                        if (try_push_cand(ch, R)) { ++expanded; break; }
                    }
                    if (expanded == 0) {
                        CandidateChain qch;
                        if (build_qsplit_gpu_chain_fullk(T_fb, K_safe, L, engine, qch)) {
                            if (try_push_cand(qch, R)) ++expanded;
                        }
                    }
                    // Soft-cap continuation (up to R+4=52): partial DAG Fast peak overestimates
                    // post-DCE Thorough + cross-recipe + recomputation peak at beam[K_total]!
                    if (expanded == 0) {
                        thorough_tries = 0;
                        for (size_t sci = 0; sci < scored.size() && expanded < 1 && sci < 10; ++sci) {
                            if (try_push_cand(all_cands[scored[sci].idx], R + 4)) {
                                ++expanded;
                            }
                        }
                    }
                    if (expanded == 0) {
                        auto fch = build_guaranteed_fallback_chain(T_fb, K_safe, L);
                        if (try_push_cand(fch, R + 6)) ++expanded;
                    }
                }
            }
        }

        // Evaluate EVERY completed rollout in beam[K_total] via full reg_sched + cross-recipe + recomp + hard verifier!
        ++rep.cold_passes_completed;
        std::sort(beam[K_total].begin(), beam[K_total].end(), [](const DagBeamState& a, const DagBeamState& b) {
            if (a.ops != b.ops) return a.ops < b.ops;
            return a.peak_live < b.peak_live;
        });
        for (size_t fi = 0; fi < std::min<size_t>(beam[K_total].size(), 8); ++fi) {
            const auto& fin = beam[K_total][fi];
            ++rep.cold_rollouts_evaluated;
            int pre_dce = fin.ops;
            SsaDag clean_dag = run_dce(puzzle, fin.dag);
            std::vector<santa2026::Instruction> s_prog;
            santa2026::VerifyResult s_vr;
            if (!schedule_and_verify_dag(puzzle, clean_dag, ++sched_seed, true, 14, s_prog, s_vr)) {
                continue;
            }
            if (!have_best || s_vr.length < best_vr.length ||
                (s_vr.length == best_vr.length && s_vr.peak_live_regs < best_vr.peak_live_regs)) {
                have_best = true;
                best_vr = s_vr;
                best_prog = std::move(s_prog);
                best_pre_dce = pre_dce;
                best_evict = EvictionTelemetry{};
                best_evict.max_live_bank = static_cast<int>(fin.K.size());
                best_joint_used = fin.joint_steps;
                best_batch_used = fin.batch_d2d3_steps;
                best_qsplit_used = fin.qsplit_steps;
            }
        }
    }

    // Pass 4: Orthogonal LiveRegMachine (|R| <= 45) pass (100%-feasible backstop if !have_best)
    struct PassSpec {
        int reg_cap;
        int beam_states;
        int branch_per_state;
        double alpha_shared;
        double coupled_w;
        int seed_offset;
        double start_frac_gate;
        double deadline_frac;
    };

    const int r_base = std::clamp(cfg.reg_cap, 36, std::min(46, R - 2));
    const std::vector<PassSpec> passes = {
        {r_base, std::min(6, cfg.beam_states), cfg.branch_per_state, cfg.alpha_shared, 1.0, 0, 0.90, 0.98},
    };

    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const auto& ps = passes[pi];
        if (have_best && elapsed() >= cfg.cold_time_sec * ps.start_frac_gate) break;
        const double pass_deadline = cfg.cold_time_sec * ps.deadline_frac;

        EvictionPolicy ev_pol;
        ev_pol.reg_cap = ps.reg_cap;
        ev_pol.backbone_per_low_band = 2;
        ev_pol.backbone_per_hi_band = 1;
        ev_pol.target_affinity_w = 1.0;
        ev_pol.coupled_target_w = ps.coupled_w;

        // Wavefront beam layers 0..K_total (indexed by number of targets covered)
        std::vector<std::vector<BeamState>> beam(static_cast<size_t>(K_total + 1));

        // Populate initial diverse seeds
        const int n_seeds = std::min(6, std::max(3, ps.beam_states));
        for (int sv = 0; sv < n_seeds; ++sv) {
            int variant = (sv + ps.seed_offset) % 6;
            BeamState init_st;
            init_st.machine = build_seed_variant(puzzle, variant, all_targets_vec, all_targets_set);
            auto K0 = init_st.machine.export_live_K();
            for (uint64_t t : all_targets_vec) {
                if (!std::binary_search(K0.begin(), K0.end(), t)) {
                    init_st.T_rem.push_back(t);
                }
            }
            init_st.est_rem = estimate_remaining_ops(K0, init_st.T_rem);
            int covered = K_total - static_cast<int>(init_st.T_rem.size());
            beam[covered].push_back(std::move(init_st));
        }

        // Advance wavefront layer by layer from k = 0 .. K_total - 1
        for (int k = 0; k < K_total; ++k) {
            auto& layer = beam[k];
            if (layer.empty()) continue;

            // Dynamically scale beam width if running tight on pass deadline
            int W_eff = ps.beam_states;
            double time_left = pass_deadline - elapsed();
            int layers_left = std::max(1, K_total - k);
            double sec_per_layer = time_left / static_cast<double>(layers_left);
            if (have_best && sec_per_layer < 0.35) W_eff = std::min(W_eff, 2);
            else if (sec_per_layer < 0.80) W_eff = std::min(W_eff, 4);
            else if (sec_per_layer < 1.50) W_eff = std::min(W_eff, 6);

            // Rank & deduplicate layer to top W_eff distinct states
            std::sort(layer.begin(), layer.end(), [](const BeamState& a, const BeamState& b) {
                double fa = static_cast<double>(a.machine.prog.size()) + a.est_rem;
                double fb = static_cast<double>(b.machine.prog.size()) + b.est_rem;
                if (std::abs(fa - fb) > 1e-6) return fa < fb;
                return a.machine.prog.size() < b.machine.prog.size();
            });

            std::vector<BeamState> pruned;
            pruned.reserve(static_cast<size_t>(W_eff));
            std::unordered_set<uint64_t> seen_states;
            for (auto& st : layer) {
                if (static_cast<int>(pruned.size()) >= W_eff) break;
                uint64_t fp = hash_t_rem(st.T_rem) ^ splitmix64(st.machine.bank_fingerprint());
                if (!seen_states.insert(fp).second) continue;
                pruned.push_back(std::move(st));
            }
            layer.clear();

            for (size_t si = 0; si < pruned.size(); ++si) {
                const BeamState& st = pruned[si];
                const auto& T_rem = st.T_rem;
                if (T_rem.empty()) continue;

                std::vector<uint64_t> cur_K = st.machine.export_live_K();
                engine.build_index(cur_K, L, true);
                const auto& hD1 = engine.host_D1();

                std::vector<CandidateChain> all_cands;
                std::unordered_map<uint64_t, CandidateChain> best_single_by_T;
                auto record_single = [&](CandidateChain ch) {
                    auto it = best_single_by_T.find(ch.target);
                    if (it == best_single_by_T.end() || ch.net_ops < it->second.net_ops) {
                        best_single_by_T[ch.target] = ch;
                    }
                    all_cands.push_back(std::move(ch));
                };

                // 1) Instant 0..3-op exact screen across ALL remaining targets
                std::vector<uint8_t> bloom_hits;
                engine.probe_bloom_batch(T_rem, bloom_hits);
                int cheap_targets = 0;
                for (size_t ti = 0; ti < T_rem.size(); ++ti) {
                    uint64_t T = T_rem[ti];
                    if (std::binary_search(cur_K.begin(), cur_K.end(), T)) {
                        record_single(CandidateChain{T, 0ULL, {}, 0, MOD_BEAM_K_D1, false});
                        ++cheap_targets;
                        continue;
                    }
                    std::vector<StepOp> steps;
                    if (engine.resolve_d1(T, steps)) {
                        record_single(CandidateChain{T, 0ULL, std::move(steps), 1, MOD_BEAM_K_D1, false});
                        ++cheap_targets;
                        continue;
                    }
                    if (engine.resolve_d2(T, steps)) {
                        CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D2, false};
                        int net = 0;
                        if (verify_chain_against_K(ch, cur_K, L, net)) {
                            ch.net_ops = net;
                            record_single(std::move(ch));
                            ++cheap_targets;
                        }
                        continue;
                    }
                    if (bloom_hits[ti] && engine.is_d3_active()) {
                        if (engine.resolve_d3(T, steps)) {
                            CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D3, false};
                            int net = 0;
                            if (verify_chain_against_K(ch, cur_K, L, net)) {
                                ch.net_ops = net;
                                record_single(std::move(ch));
                                ++cheap_targets;
                            }
                        }
                    }
                }

                // 2) Batched Multi-Target GPU D2 +- D3 (<=6 ops) & D2*K +- D3 & (D2+-D3)/K (<=7 ops)
                if (engine.is_d3_active() && cheap_targets < 3) {
                    std::vector<std::vector<CandidateChain>> batch_out;
                    int b_max_ops = (max_bits >= 55) ? 7 : 6;
                    engine.run_batch_d2_d3_stream(T_rem, b_max_ops, cfg.stream_range_radius, 3, batch_out);
                    for (auto& bucket : batch_out) {
                        for (auto& ch : bucket) {
                            record_single(std::move(ch));
                        }
                    }
                }

                // 3) GPU Multi-Step Backward Peel Beam across top M_probe diverse candidate targets
                int best_single_cost = 999;
                for (const auto& kv : best_single_by_T) {
                    best_single_cost = std::min(best_single_cost, kv.second.net_ops);
                }

                if (best_single_cost > 3 || static_cast<int>(best_single_by_T.size()) < ps.branch_per_state) {
                    // Rank targets in T_rem for backward peel probing: combine small bit-width +
                    // affinity to cur_K + rotating diversity so all targets get explored.
                    struct TProbeRank { size_t idx; double prio; };
                    std::vector<TProbeRank> trank;
                    trank.reserve(T_rem.size());
                    for (size_t ti = 0; ti < T_rem.size(); ++ti) {
                        uint64_t T = T_rem[ti];
                        auto it = best_single_by_T.find(T);
                        if (it != best_single_by_T.end() && it->second.net_ops <= 3) continue;
                        int bt = bit_len(T);
                        // Proximity to nearest value in cur_K
                        auto lit = std::lower_bound(cur_K.begin(), cur_K.end(), T);
                        int min_diff_b = bt;
                        if (lit != cur_K.end()) min_diff_b = std::min(min_diff_b, bit_len(*lit - T));
                        if (lit != cur_K.begin()) min_diff_b = std::min(min_diff_b, bit_len(T - *std::prev(lit)));
                        double prio = static_cast<double>(min_diff_b) * 0.7 + static_cast<double>(bt) * 0.3;
                        // Slight deterministic rotation across layers & passes
                        if (((ti + static_cast<size_t>(k) + pi) % 5U) == 0U) prio -= 3.0;
                        trank.push_back(TProbeRank{ti, prio});
                    }
                    std::sort(trank.begin(), trank.end(), [](const TProbeRank& a, const TProbeRank& b) {
                        return a.prio < b.prio;
                    });

                    int m_probe = cfg.probe_targets;
                    if (sec_per_layer < 0.80) m_probe = std::min(m_probe, 3);
                    else if (sec_per_layer < 1.50) m_probe = std::min(m_probe, 5);
                    if (best_single_cost <= 5) m_probe = std::min(m_probe, 4);
                    m_probe = std::min<int>(m_probe, static_cast<int>(trank.size()));

                    const int cap_default = (max_bits >= 55) ? 8 : 7;
                    for (int pi_t = 0; pi_t < m_probe; ++pi_t) {
                        uint64_t T = T_rem[trank[pi_t].idx];
                        int cur_best_T = cap_default + 1;
                        auto it = best_single_by_T.find(T);
                        if (it != best_single_by_T.end()) cur_best_T = it->second.net_ops;
                        int cap = std::min(cap_default, cur_best_T - 1);
                        if (cap < 2) continue;

                        BeamConfig bcfg;
                        bcfg.beam_width = (cap >= 7) ? cfg.beam_width : std::min(cfg.beam_width, 16384);
                        bcfg.expand_width = (cap >= 7) ? cfg.expand_width : std::min(cfg.expand_width, 8192);
                        bcfg.d1_div_subset = 4096;
                        bcfg.max_chains_out = 5;
                        bcfg.enable_d1_peel = true;
                        bcfg.enable_exact_div = true;
                        bcfg.stop_on_strict_win = (best_single_cost <= 5);

                        std::vector<CandidateChain> bcands;
                        engine.run_backward_beam(T, cap, bcfg, bcands);
                        for (auto& ch : bcands) {
                            best_single_cost = std::min(best_single_cost, ch.net_ops);
                            record_single(std::move(ch));
                        }
                    }
                }

                // 4) 2-Target Joint Step Proposals (shared anchor product + target-to-target diff)
                if (T_rem.size() >= 2 && k + 2 <= K_total) {
                    propose_joint_pair_steps(cur_K, T_rem, L, best_single_by_T, engine, all_cands);
                }

                // 5) Deep 9-op peel / Quotient-Split GPU Closer fallback ONLY if no candidate found yet
                if (all_cands.empty()) {
                    uint64_t T_fb = T_rem.front();  // smallest remaining target
                    std::vector<CandidateChain> deep_c;
                    BeamConfig dcfg;
                    dcfg.beam_width = std::min(65536, cfg.beam_width * 2);
                    dcfg.expand_width = std::min(32768, cfg.expand_width * 2);
                    dcfg.max_chains_out = 3;
                    dcfg.stop_on_strict_win = true;
                    engine.run_backward_beam(T_fb, 9, dcfg, deep_c);
                    if (!deep_c.empty()) {
                        for (auto& ch : deep_c) all_cands.push_back(std::move(ch));
                    } else {
                        CandidateChain qch;
                        if (build_qsplit_gpu_chain(T_fb, cur_K, L, engine, qch)) {
                            all_cands.push_back(std::move(qch));
                        } else {
                            all_cands.push_back(build_guaranteed_fallback_chain(T_fb, cur_K, L));
                        }
                    }
                }

                // 6) Score all candidates by multi-target marginal value and expand top-B distinct branches
                struct ScoredCand {
                    size_t idx;
                    double score;
                    int net_ops;
                };
                std::vector<ScoredCand> scored;
                scored.reserve(all_cands.size());
                for (size_t ci = 0; ci < all_cands.size(); ++ci) {
                    const auto& ch = all_cands[ci];
                    std::vector<uint64_t> T_after;
                    T_after.reserve(T_rem.size());
                    for (uint64_t t : T_rem) {
                        if (t != ch.target && t != ch.target2) T_after.push_back(t);
                    }
                    double sc = score_candidate_marginal(ch, cur_K, hD1, T_after, ps.alpha_shared);
                    scored.push_back(ScoredCand{ci, sc, ch.net_ops});
                }
                std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
                    if (std::abs(a.score - b.score) > 1e-6) return a.score < b.score;
                    return a.net_ops < b.net_ops;
                });

                int expanded = 0;
                std::unordered_set<uint64_t> branch_keys;
                int max_branches = ps.branch_per_state;
                if (W_eff <= 2) max_branches = 1;

                for (const auto& sc : scored) {
                    if (expanded >= max_branches) break;
                    const auto& ch = all_cands[sc.idx];

                    // Enforce branch diversity (distinct target pair or distinct intermediate hub)
                    uint64_t bkey = splitmix64(ch.target) ^ splitmix64(ch.target2 + 17ULL);
                    if (branch_keys.count(bkey)) {
                        // Allow 2nd branch for the same target ONLY if it introduces a different main hub
                        uint64_t hub_h = 0ULL;
                        for (const auto& s : ch.steps) {
                            if (s.out != ch.target && s.out != ch.target2) hub_h ^= splitmix64(s.out);
                        }
                        uint64_t bkey2 = bkey ^ splitmix64(hub_h + 1ULL);
                        if (hub_h == 0ULL || !branch_keys.insert(bkey2).second) continue;
                    } else {
                        branch_keys.insert(bkey);
                    }

                    BeamState next_st = st;
                    // Remove covered targets (including any accidental target hits in ch.steps!)
                    std::unordered_set<uint64_t> newly_cov;
                    newly_cov.insert(ch.target);
                    if (ch.target2 != 0ULL) newly_cov.insert(ch.target2);
                    for (const auto& s : ch.steps) {
                        if (all_targets_set.count(s.out)) newly_cov.insert(s.out);
                    }
                    next_st.T_rem.clear();
                    for (uint64_t t : T_rem) {
                        if (!newly_cov.count(t)) next_st.T_rem.push_back(t);
                    }

                    int emitted = next_st.machine.emit_chain(ch, next_st.T_rem, all_targets_set, ev_pol);
                    if (emitted < 0) continue;

                    if (ch.target2 != 0ULL) ++next_st.joint_steps;
                    if (ch.source == MOD_BATCH_D2_D3_ADDSUB || ch.source == MOD_BATCH_D2_D3_MULK ||
                        ch.source == MOD_BATCH_D2_D3_EXACT_DIV) {
                        ++next_st.batch_d2d3_steps;
                    }
                    if (ch.source == MOD_COLD_QSPLIT || ch.source == MOD_COLD_FALLBACK) {
                        ++next_st.qsplit_steps;
                    }

                    auto next_K = next_st.machine.export_live_K();
                    next_st.est_rem = estimate_remaining_ops(next_K, next_st.T_rem);
                    int next_cov = K_total - static_cast<int>(next_st.T_rem.size());
                    if (next_cov > k && next_cov <= K_total) {
                        beam[next_cov].push_back(std::move(next_st));
                        ++expanded;
                    }
                }
            }
        }

        // Evaluate EVERY completed rollout in beam[K_total]
        ++rep.cold_passes_completed;
        for (const auto& fin : beam[K_total]) {
            ++rep.cold_rollouts_evaluated;
            int pre_dce = static_cast<int>(fin.machine.prog.size());
            auto dce_prog = dce_physical_program(puzzle, fin.machine.prog);
            auto vr = santa2026::verify_program(puzzle, dce_prog, true);
            if (!vr.valid || vr.peak_live_regs > R) {
                // Hard safety check: verify raw program if DCE somehow tripped (should never happen)
                vr = santa2026::verify_program(puzzle, fin.machine.prog, true);
                if (!vr.valid || vr.peak_live_regs > R) continue;
                dce_prog = fin.machine.prog;
            }

            // Optional fast reg_sched peak-trimming (keeps dce_prog on failure => 0 reg_sched failures!)
            SsaDag fin_dag;
            if (lift_program_to_dag(puzzle, dce_prog, fin_dag)) {
                fin_dag = run_dce(puzzle, fin_dag);
                std::vector<santa2026::Instruction> s_prog;
                santa2026::VerifyResult s_vr;
                if (schedule_and_verify_dag(puzzle, fin_dag, ++sched_seed, false, 0, s_prog, s_vr)) {
                    if (s_vr.length < vr.length ||
                        (s_vr.length == vr.length && s_vr.peak_live_regs < vr.peak_live_regs)) {
                        dce_prog = std::move(s_prog);
                        vr = s_vr;
                    }
                }
            }

            if (!have_best || vr.length < best_vr.length ||
                (vr.length == best_vr.length && vr.peak_live_regs < best_vr.peak_live_regs)) {
                have_best = true;
                best_vr = vr;
                best_prog = std::move(dce_prog);
                best_pre_dce = pre_dce;
                best_evict = fin.machine.telemetry;
                best_joint_used = fin.joint_steps;
                best_batch_used = fin.batch_d2d3_steps;
                best_qsplit_used = fin.qsplit_steps;
            }
        }
    }

    rep.arm1_elapsed_sec = elapsed();
    if (!have_best) {
        rep.error = "No valid cold beam rollout produced";
        return rep;
    }

    rep.valid = true;
    rep.arm1_ops = best_vr.length;
    rep.arm1_peak = best_vr.peak_live_regs;
    rep.arm1_pre_dce_ops = best_pre_dce;
    rep.arm1_program = best_prog;
    rep.eviction = best_evict;
    rep.joint_pair_steps_used = best_joint_used;
    rep.batch_d2d3_steps_used = best_batch_used;
    rep.qsplit_fallbacks_used = best_qsplit_used;
    rep.reg_sched_failures = 0;

    // Default Arm 2a = Arm 1 before optional GPU Warm polish
    rep.arm2a_ops = rep.arm1_ops;
    rep.arm2a_peak = rep.arm1_peak;
    rep.arm2a_program = rep.arm1_program;

    if (run_gpu_warm && cfg.warm_time_sec > 2.0 && cfg.warm_max_rounds > 0) {
        auto tw0 = std::chrono::steady_clock::now();
        std::vector<santa2026::Instruction> wprog;
        santa2026::VerifyResult wvr;
        run_gpu_warm_polish(
            puzzle, rep.arm1_program, engine,
            cfg.warm_time_sec, cfg.warm_max_rounds, cfg.seed + 7777ULL,
            wprog, wvr,
            rep.warm_rounds_completed, rep.warm_strict_found, rep.warm_strict_rejected,
            rep.warm_attribution);
        rep.arm2a_elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        if (wvr.valid && wvr.peak_live_regs <= R &&
            (wvr.length < rep.arm2a_ops ||
             (wvr.length == rep.arm2a_ops && wvr.peak_live_regs < rep.arm2a_peak))) {
            rep.arm2a_ops = wvr.length;
            rep.arm2a_peak = wvr.peak_live_regs;
            rep.arm2a_program = std::move(wprog);
        }
    }

    rep.engine_stats = engine.stats();
    return rep;
}

}  // namespace regbeam_cold
