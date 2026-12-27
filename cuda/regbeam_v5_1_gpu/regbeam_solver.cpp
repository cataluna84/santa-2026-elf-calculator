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

namespace regbeam_v5_1 {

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
    int& out_peak,
    std::vector<int>* out_topo_order = nullptr) {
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
    if (out_topo_order != nullptr &&
        static_cast<int>(sr.topo_order.size()) == static_cast<int>(dag.nodes.size()) - dag.n_starts) {
        *out_topo_order = sr.topo_order;
    }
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

    // If starting_values already forms a pinned Phase-2 trunk (S >= 10), keep seed ultra-lean (<= 4 ops)!
    if (S >= 10) {
        const uint64_t smalls[] = {2, 3, 4, 5, 7, 8};
        for (uint64_t w : smalls) {
            if (n_ops() >= 4) break;
            try_make(w);
        }
        return dag;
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

uint64_t hash_k_set(const std::vector<uint64_t>& K) {
    uint64_t h = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(K.size());
    for (uint64_t v : K) h ^= splitmix64(v);
    return h;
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

bool reorder_dag_by_topo_impl(const SsaDag& in_dag, const std::vector<int>& topo_order, SsaDag& out_dag) {
    const int N = static_cast<int>(in_dag.nodes.size());
    const int S = in_dag.n_starts;
    if (static_cast<int>(topo_order.size()) != N - S) return false;
    std::vector<int> remap(static_cast<size_t>(N), -1);
    out_dag.n_starts = S;
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(N));
    for (int i = 0; i < S; ++i) {
        remap[i] = i;
        out_dag.nodes.push_back(in_dag.nodes[i]);
    }
    for (int old_id : topo_order) {
        if (old_id < S || old_id >= N || remap[old_id] >= 0) return false;
        SsaNode nd = in_dag.nodes[old_id];
        int pa = remap[nd.pred_a];
        int pb = remap[nd.pred_b];
        if (pa < 0 || pb < 0) return false;
        nd.pred_a = pa;
        nd.pred_b = pb;
        remap[old_id] = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(nd);
    }
    return static_cast<int>(out_dag.nodes.size()) == N;
}

double chain_liveness_penalty_v51(
    const CandidateChain& ch,
    const DagLiveness& dl,
    int anchor_step,
    int R) {
    double pen = 0.0;
    std::unordered_set<uint64_t> seen;
    const int n_ops = static_cast<int>(dl.live_at.size());
    if (n_ops <= 0) return 0.0;
    const int warm_thresh = std::max(1, std::min(R - 4, dl.peak - 1));
    const int hot_thresh = std::max(1, R - 2);

    for (const auto& st : ch.steps) {
        uint64_t ops[2] = {st.a, st.b};
        for (uint64_t v : ops) {
            if (!seen.insert(v).second) continue;
            auto it = dl.val_span.find(v);
            if (it == dl.val_span.end()) continue;
            int b = it->second.first;
            int d = it->second.second;
            if (anchor_step >= b && anchor_step <= d) continue;
            int lo = std::clamp(std::min(anchor_step, d + 1), 0, n_ops - 1);
            int hi = std::clamp(std::max(anchor_step, b), 0, n_ops - 1);
            if (lo > hi) continue;
            int hot = 0;
            int warm = 0;
            for (int t = lo; t <= hi; ++t) {
                if (dl.live_at[t] >= hot_thresh) ++hot;
                else if (dl.live_at[t] >= warm_thresh) ++warm;
            }
            if (hot > 0) pen += 6.0 + 0.5 * static_cast<double>(hot);
            if (warm > 0) pen += 2.0 + 0.15 * static_cast<double>(warm);
            pen += static_cast<double>(hi - lo + 1) / 25.0;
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

// ---------------- v5.1 Upgrades A, B, C: Quota Pruning, Progressive Liveness, True Tail-Live K ----------------

double progressive_liveness_weight(int peak_live) {
    if (peak_live <= 42) return 0.005;
    if (peak_live <= 44) return 0.05;
    if (peak_live <= 46) return 0.18;
    return 0.40;
}

std::vector<DagBeamState> prune_beam_layer_with_quota(
    std::vector<DagBeamState>& layer,
    int W_eff,
    int R,
    double soft_pk,
    int normal_peak_gate,
    int* out_feasible_preserved) {
    if (W_eff <= 0 || layer.empty()) return {};

    auto score_of = [&](const DagBeamState& st) -> double {
        double p_soft = 0.25 * std::max(0.0, static_cast<double>(st.peak_live) - soft_pk);
        double p_over = 0.65 * std::max(0.0, static_cast<double>(st.peak_live - R));
        return static_cast<double>(st.ops) + st.est_rem + p_soft + p_over;
    };

    std::sort(layer.begin(), layer.end(), [&](const DagBeamState& a, const DagBeamState& b) {
        double fa = score_of(a);
        double fb = score_of(b);
        if (std::abs(fa - fb) > 1e-6) return fa < fb;
        if (a.peak_live != b.peak_live) return a.peak_live < b.peak_live;
        return a.ops < b.ops;
    });

    std::vector<size_t> tier0;  // peak_live <= R (48)
    std::vector<size_t> tier1;  // R < peak_live <= R + 4 (49..52)
    std::vector<size_t> tier2;  // peak_live > R + 4 (> 52)
    std::unordered_set<uint64_t> seen_states;
    seen_states.reserve(layer.size() * 2 + 16);

    int top_w_non_feas = 0;
    int uniq_seen = 0;
    for (size_t i = 0; i < layer.size(); ++i) {
        const auto& st = layer[i];
        uint64_t fp = hash_t_rem(st.T_rem) ^ splitmix64(hash_k_set(st.K));
        if (!seen_states.insert(fp).second) continue;
        if (uniq_seen < W_eff && st.peak_live > R) ++top_w_non_feas;
        ++uniq_seen;
        if (st.peak_live <= R) tier0.push_back(i);
        else if (st.peak_live <= R + 4) tier1.push_back(i);
        else tier2.push_back(i);
    }

    std::vector<size_t> chosen;
    chosen.reserve(static_cast<size_t>(W_eff));

    if (normal_peak_gate <= R) {
        // Strict feasibility priority: a peak > R state can NEVER evict a peak <= R state!
        // Remaining slots strictly prefer peak <= R + 4 (52) over > R + 4.
        for (size_t idx : tier0) {
            if (static_cast<int>(chosen.size()) >= W_eff) break;
            chosen.push_back(idx);
        }
        for (size_t idx : tier1) {
            if (static_cast<int>(chosen.size()) >= W_eff) break;
            chosen.push_back(idx);
        }
        for (size_t idx : tier2) {
            if (static_cast<int>(chosen.size()) >= W_eff) break;
            chosen.push_back(idx);
        }
    } else {
        // Soft-cap pass: always reserve >= ceil(W_eff / 2) strictly for peak <= R,
        // and prefer peak <= R + 4 (52) over > R + 4 in remaining slots.
        const int min_feas = (W_eff + 1) / 2;
        size_t t0_pos = 0;
        while (static_cast<int>(chosen.size()) < min_feas && t0_pos < tier0.size()) {
            chosen.push_back(tier0[t0_pos++]);
        }
        size_t t1_pos = 0;
        while (static_cast<int>(chosen.size()) < W_eff &&
               (t0_pos < tier0.size() || t1_pos < tier1.size())) {
            if (t0_pos < tier0.size() && t1_pos < tier1.size()) {
                if (score_of(layer[tier0[t0_pos]]) <= score_of(layer[tier1[t1_pos]])) {
                    chosen.push_back(tier0[t0_pos++]);
                } else {
                    chosen.push_back(tier1[t1_pos++]);
                }
            } else if (t0_pos < tier0.size()) {
                chosen.push_back(tier0[t0_pos++]);
            } else {
                chosen.push_back(tier1[t1_pos++]);
            }
        }
        for (size_t idx : tier2) {
            if (static_cast<int>(chosen.size()) >= W_eff) break;
            chosen.push_back(idx);
        }
    }

    if (out_feasible_preserved != nullptr && top_w_non_feas > 0) {
        int chosen_feas = 0;
        for (size_t idx : chosen) {
            if (layer[idx].peak_live <= R) ++chosen_feas;
        }
        int naive_feas = std::min(W_eff, uniq_seen) - top_w_non_feas;
        if (chosen_feas > naive_feas) {
            *out_feasible_preserved += (chosen_feas - naive_feas);
        }
    }

    std::vector<DagBeamState> pruned;
    pruned.reserve(chosen.size());
    for (size_t idx : chosen) pruned.push_back(std::move(layer[idx]));
    return pruned;
}

std::vector<uint64_t> extract_tail_live_K(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    const std::vector<int>& topo_order,
    int max_k) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int R = puzzle.registers;
    if (N == 0 || max_k <= 0) return {};

    // 1) Reorder DAG by low-peak topo_order (or compute a fast schedule if none provided)
    SsaDag ord_dag;
    bool have_ord = false;
    if (static_cast<int>(topo_order.size()) == N - S && N > S) {
        have_ord = reorder_dag_by_topo_impl(dag, topo_order, ord_dag);
    }
    if (!have_ord && N > S + 4) {
        int pk_tmp = 0;
        std::vector<int> fast_topo;
        check_partial_dag_peak(puzzle, dag, R, 510001ULL ^ static_cast<uint64_t>(N), false, pk_tmp, &fast_topo);
        if (static_cast<int>(fast_topo.size()) == N - S) {
            have_ord = reorder_dag_by_topo_impl(dag, fast_topo, ord_dag);
        }
    }
    const SsaDag& use_dag = have_ord ? ord_dag : dag;

    // 2) Exact liveness + suffix_max_live -> exact peak crossed if node u is extended to tail
    DagLiveness dl = compute_dag_liveness(use_dag);
    const int n_ops = static_cast<int>(dl.live_at.size());
    std::vector<int> suffix_max_live(static_cast<size_t>(std::max(1, n_ops)), 0);
    if (n_ops > 0) {
        suffix_max_live[static_cast<size_t>(n_ops - 1)] = dl.live_at[static_cast<size_t>(n_ops - 1)];
        for (int t = n_ops - 2; t >= 0; --t) {
            suffix_max_live[static_cast<size_t>(t)] =
                std::max(dl.live_at[static_cast<size_t>(t)], suffix_max_live[static_cast<size_t>(t + 1)]);
        }
    }

    // 3) Compute depth from starts so we identify cheap <=2-op start-derived core nodes
    std::vector<int> depth(static_cast<size_t>(N), 99);
    for (int u = 0; u < N; ++u) {
        if (use_dag.nodes[u].is_start || u < S) {
            depth[static_cast<size_t>(u)] = 0;
        } else {
            int da = (use_dag.nodes[u].pred_a >= 0) ? depth[static_cast<size_t>(use_dag.nodes[u].pred_a)] : 99;
            int db = (use_dag.nodes[u].pred_b >= 0) ? depth[static_cast<size_t>(use_dag.nodes[u].pred_b)] : 99;
            depth[static_cast<size_t>(u)] = std::min(99, 1 + std::max(da, db));
        }
    }

    auto crossed_peak_of = [&](int u) -> int {
        if (n_ops <= 0) return 0;
        int d = dl.death[static_cast<size_t>(u)];
        if (d + 1 >= n_ops) return 0;
        return suffix_max_live[static_cast<size_t>(std::max(0, d + 1))];
    };

    std::vector<uint64_t> out;
    out.reserve(static_cast<size_t>(max_k));
    std::unordered_set<uint64_t> chosen_vals;
    chosen_vals.reserve(static_cast<size_t>(max_k) * 2 + 16);

    auto try_add = [&](uint64_t v) -> bool {
        if (static_cast<int>(out.size()) >= max_k) return false;
        if (!chosen_vals.insert(v).second) return false;
        out.push_back(v);
        return true;
    };

    // Step A: Always include all start registers (1..5 values)
    for (int u = 0; u < S && u < N; ++u) {
        try_add(use_dag.nodes[u].val);
    }

    struct NodeCand {
        int u;
        uint64_t val;
        int crossed;
        int birth;
        int death;
        int depth;
        int bucket;
    };

    std::vector<NodeCand> core_cands;
    std::vector<NodeCand> safe_cands;
    std::vector<NodeCand> rest_cands;

    for (int u = S; u < N; ++u) {
        uint64_t v = use_dag.nodes[u].val;
        if (chosen_vals.count(v)) continue;
        int cp = crossed_peak_of(u);
        int bl = bit_len(v);
        int bkt = (bl <= 12) ? 0 : ((bl <= 24) ? 1 : ((bl <= 36) ? 2 : ((bl <= 48) ? 3 : 4)));
        NodeCand nc{u, v, cp, dl.birth[static_cast<size_t>(u)], dl.death[static_cast<size_t>(u)],
                    depth[static_cast<size_t>(u)], bkt};
        if (nc.depth <= 2) core_cands.push_back(nc);
        if (cp < R) safe_cands.push_back(nc);
        else rest_cands.push_back(nc);
    }

    // Step B: Cheap <=2-op start-derived core nodes (1, small constants, s*s, s+s)
    // Prefer ones already safe (crossed < R); if dl.peak >= R allow at most 2 remat-cheap core nodes that cross R.
    std::sort(core_cands.begin(), core_cands.end(), [&](const NodeCand& a, const NodeCand& b) {
        int sa = (a.crossed < R) ? 0 : 1;
        int sb = (b.crossed < R) ? 0 : 1;
        if (sa != sb) return sa < sb;
        int ka = (a.val == 1ULL) ? 0 : ((a.val <= 64ULL) ? 1 : 2);
        int kb = (b.val == 1ULL) ? 0 : ((b.val <= 64ULL) ? 1 : 2);
        if (ka != kb) return ka < kb;
        if (a.crossed != b.crossed) return a.crossed < b.crossed;
        return a.death > b.death;
    });
    int core_added = 0;
    int core_unsafe_added = 0;
    const int max_core_unsafe = (dl.peak >= R) ? 2 : 4;
    for (const auto& nc : core_cands) {
        if (core_added >= 6 || static_cast<int>(out.size()) >= max_k) break;
        if (nc.crossed >= R) {
            if (core_unsafe_added >= max_core_unsafe) continue;
            if (try_add(nc.val)) {
                ++core_added;
                ++core_unsafe_added;
            }
        } else {
            if (try_add(nc.val)) ++core_added;
        }
    }

    // Step C: True Tail-Live nodes (crossed_peak < R) with 5-band bit-scale diversity
    auto tail_better = [&](const NodeCand& a, const NodeCand& b) {
        int ha = (a.crossed <= R - 4) ? 0 : 1;
        int hb = (b.crossed <= R - 4) ? 0 : 1;
        if (ha != hb) return ha < hb;
        if ((a.crossed / 2) != (b.crossed / 2)) return a.crossed < b.crossed;
        if (a.death != b.death) return a.death > b.death;
        return a.birth > b.birth;
    };

    std::vector<NodeCand> buckets[5];
    for (const auto& nc : safe_cands) {
        if (!chosen_vals.count(nc.val)) buckets[nc.bucket].push_back(nc);
    }
    for (int bi = 0; bi < 5; ++bi) {
        std::sort(buckets[bi].begin(), buckets[bi].end(), tail_better);
    }
    for (int round = 0; round < 3 && static_cast<int>(out.size()) < max_k; ++round) {
        for (int bi = 0; bi < 5 && static_cast<int>(out.size()) < max_k; ++bi) {
            if (static_cast<size_t>(round) < buckets[bi].size()) {
                try_add(buckets[bi][static_cast<size_t>(round)].val);
            }
        }
    }
    std::sort(safe_cands.begin(), safe_cands.end(), tail_better);
    for (const auto& nc : safe_cands) {
        if (static_cast<int>(out.size()) >= max_k) break;
        try_add(nc.val);
    }

    // Step D: Fallback only if DAG had fewer than max_k safe nodes
    if (static_cast<int>(out.size()) < max_k && !rest_cands.empty()) {
        std::sort(rest_cands.begin(), rest_cands.end(), [](const NodeCand& a, const NodeCand& b) {
            if (a.crossed != b.crossed) return a.crossed < b.crossed;
            if (a.death != b.death) return a.death > b.death;
            return a.depth < b.depth;
        });
        for (const auto& nc : rest_cands) {
            if (static_cast<int>(out.size()) >= max_k) break;
            try_add(nc.val);
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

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
    std::map<std::string, ModuleAttribution>& out_attr,
    bool enable_qr_mitm,
    int* out_qr_wins,
    uint64_t* out_qr_by_cost,
    uint64_t* out_qr_by_tier) {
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

        auto record_qr_win = [&](const CandidateChain& ch) {
            if (!ch.is_qr) return;
            if (out_qr_wins != nullptr) *out_qr_wins += 1;
            if (out_qr_by_cost != nullptr) {
                int cb = std::clamp(ch.net_ops, 0, 9);
                out_qr_by_cost[cb] += 1;
            }
            if (out_qr_by_tier != nullptr) {
                int tb = static_cast<int>(ch.qr_u_tier) * 9 + static_cast<int>(ch.qr_q_tier) * 3 + static_cast<int>(ch.qr_r_tier);
                if (tb >= 0 && tb < 27) out_qr_by_tier[tb] += 1;
            }
        };

        bool need_refresh = false;
        for (int ti_ord = 0; ti_ord < NT && elapsed() < time_budget_sec * 0.80; ++ti_ord) {
            if (need_refresh) {
                ca = analyze_cones(puzzle, cur_dag);
                cur_live = compute_dag_liveness(cur_dag);
                need_refresh = false;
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
            bcfg.enable_large_div_d1_interm = true;
            bcfg.stop_on_strict_win = false;
            engine.run_backward_beam(T, ex - 1, bcfg, cands);

            if (ex - 1 >= 3) {
                int best_found = ex;
                for (const auto& c : cands) best_found = std::min(best_found, c.net_ops);
                StreamConfig scfg;
                scfg.max_shift_targets = (ex >= 7) ? 32 : 20;
                scfg.max_large_div_k = 16;
                scfg.max_large_div_d1 = 6;
                scfg.enable_large_div_d10 = true;
                scfg.range_radius = 64;
                scfg.max_chains_out = 16;
                scfg.strict_cap_ops = ex - 1;
                scfg.enable_d2_addsub = (ex - 1 >= 5 && best_found >= ex - 1);
                scfg.enable_d2_shift = (ex - 1 >= 6 && best_found >= ex - 1);
                scfg.enable_d2_mulk = (ex - 1 >= 5 && best_found >= ex - 1);
                scfg.enable_7op_mulk = (ex >= 8 && best_found >= ex - 1);
                // v5: Always run QR-Product-MITM (T = u * q +- r) when ex - 1 >= 3!
                scfg.enable_qr_d1 = enable_qr_mitm;
                scfg.enable_qr_d2 = enable_qr_mitm && (ex - 1 >= 4);
                scfg.enable_qr_d1_shifts = enable_qr_mitm && (ex - 1 >= 4);
                if (scfg.enable_d2_addsub || scfg.enable_d2_mulk || scfg.enable_qr_d1 || scfg.enable_qr_d2) {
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
                if (tried >= 18) break;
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
                bool sched_ok = schedule_and_verify_dag(puzzle, cand_dag, ++sched_seed, true, spare_recomp, prog, vr);
                if (!sched_ok && spare_recomp >= 1) {
                    RematReport rr;
                    sched_ok = remat_compact_dag_to_48(puzzle, cand_dag, ++sched_seed, spare_recomp, prog, vr, rr);
                }
                if (!sched_ok) {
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
                    record_qr_win(ch);
                    round_improved = true;
                    need_refresh = true;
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
            if (attempts >= 24 || elapsed() >= time_budget_sec * 0.94) break;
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
            for (int ord = 0; ord < 2 && !pair_improved && elapsed() < time_budget_sec * 0.94; ++ord) {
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
                if (enable_qr_mitm && budget1 >= 3) {
                    QRConfig qrcfg;
                    qrcfg.max_chains_out = 6;
                    qrcfg.strict_cap_ops = budget1;
                    qrcfg.max_shift_targets = 16;
                    qrcfg.enable_qr_d1 = true;
                    qrcfg.enable_qr_d2 = (budget1 >= 4);
                    qrcfg.enable_d1_shifts = (budget1 >= 4);
                    engine.run_qr_stream_single(T1, budget1, qrcfg, c1);
                }
                if (c1.empty()) continue;
                std::sort(c1.begin(), c1.end(), [](const CandidateChain& a, const CandidateChain& b) {
                    return a.net_ops < b.net_ops;
                });

                for (size_t ci = 0; ci < std::min<size_t>(c1.size(), 4) && !pair_improved; ++ci) {
                    int rem_b = pc.jx - c1[ci].net_ops - 1;
                    if (rem_b < 0) continue;
                    std::vector<uint64_t> K_mid = K_pair;
                    for (const auto& st : c1[ci].steps) K_mid.push_back(st.out);
                    engine.build_index(K_mid, L, false);

                    int budget2 = std::min(8, rem_b);
                    std::vector<CandidateChain> c2;
                    engine.run_backward_beam(T2, budget2, bcfg, c2);
                    if (enable_qr_mitm && budget2 >= 3) {
                        QRConfig qrcfg;
                        qrcfg.max_chains_out = 6;
                        qrcfg.strict_cap_ops = budget2;
                        qrcfg.max_shift_targets = 16;
                        qrcfg.enable_qr_d1 = true;
                        qrcfg.enable_qr_d2 = (budget2 >= 4);
                        qrcfg.enable_d1_shifts = (budget2 >= 4);
                        engine.run_qr_stream_single(T2, budget2, qrcfg, c2);
                    }
                    if (c2.empty()) continue;
                    std::sort(c2.begin(), c2.end(), [](const CandidateChain& a, const CandidateChain& b) {
                        return a.net_ops < b.net_ops;
                    });
                    for (size_t cj = 0; cj < std::min<size_t>(c2.size(), 4); ++cj) {
                        if (c1[ci].net_ops + c2[cj].net_ops >= pc.jx) break;
                        SsaDag cand_dag;
                        if (!append_chains_to_dag(puzzle, kept_dag, {&c1[ci], &c2[cj]}, cand_dag)) continue;
                        int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                        if (cand_ops >= out_vr.length) continue;

                        std::vector<santa2026::Instruction> prog;
                        santa2026::VerifyResult vr;
                        int spare = std::min(4, std::max(0, out_vr.length - cand_ops - 1));
                        bool sched_ok = schedule_and_verify_dag(puzzle, cand_dag, ++sched_seed, true, spare, prog, vr);
                        if (!sched_ok && spare >= 1) {
                            RematReport rr;
                            sched_ok = remat_compact_dag_to_48(puzzle, cand_dag, ++sched_seed, spare, prog, vr, rr);
                        }
                        if (sched_ok && vr.length < out_vr.length) {
                            int saved = out_vr.length - vr.length;
                            out_vr = vr;
                            out_prog = std::move(prog);
                            lift_program_to_dag(puzzle, out_prog, cur_dag);
                            cur_dag = run_dce(puzzle, cur_dag);
                            const char* key = (c1[ci].is_qr || c2[cj].is_qr)
                                            ? "pair_ripout_qr"
                                            : source_module_name(MOD_PAIR_RIPOUT);
                            out_attr[key].wins += 1;
                            out_attr[key].ops_saved += saved;
                            if (c1[ci].is_qr) record_qr_win(c1[ci]);
                            if (c2[cj].is_qr) record_qr_win(c2[cj]);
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

// ---------------- v4 Upgrade 2A: Selective Cheap-Core Rematerialization ----------------

namespace {

bool reorder_dag_by_topo(const SsaDag& in_dag, const std::vector<int>& topo_order, SsaDag& out_dag) {
    const int N = static_cast<int>(in_dag.nodes.size());
    const int S = in_dag.n_starts;
    if (static_cast<int>(topo_order.size()) != N - S) return false;
    std::vector<int> remap(static_cast<size_t>(N), -1);
    out_dag.n_starts = S;
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(N));
    for (int i = 0; i < S; ++i) {
        remap[i] = i;
        out_dag.nodes.push_back(in_dag.nodes[i]);
    }
    for (int old_id : topo_order) {
        if (old_id < S || old_id >= N || remap[old_id] >= 0) return false;
        SsaNode nd = in_dag.nodes[old_id];
        int pa = remap[nd.pred_a];
        int pb = remap[nd.pred_b];
        if (pa < 0 || pb < 0) return false;
        nd.pred_a = pa;
        nd.pred_b = pb;
        remap[old_id] = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(nd);
    }
    return static_cast<int>(out_dag.nodes.size()) == N;
}

struct CheapRematAction {
    int u = -1;            // spanning node being cloned
    int t_late = -1;       // 0-based op step right before which clone(s) are inserted
    int kind = 0;          // 0=unit(1 op), 1=depth1/cross(1 op), 2=depth2(2 ops)
    int cost_ops = 1;
    int span_cov = 0;
    // Clone 1 (only used if kind == 2)
    Op op1 = OP_ADD;
    int a1 = -1;
    int b1 = -1;
    uint64_t val1 = 0;
    // Clone 2 (produces val(u); if kind == 2, one of a2/b2 is -2 meaning "use clone 1")
    Op op2 = OP_ADD;
    int a2 = -1;
    int b2 = -1;
    uint64_t val2 = 0;
};

bool apply_cheap_remat_action(
    const santa2026::Puzzle& puzzle,
    const SsaDag& in_dag,
    const CheapRematAction& act,
    SsaDag& out_dag) {
    const int N = static_cast<int>(in_dag.nodes.size());
    const int S = in_dag.n_starts;
    const int insert_node_pos = S + act.t_late;
    if (insert_node_pos < S || insert_node_pos >= N) return false;

    std::vector<int> remap(static_cast<size_t>(N), -1);
    out_dag.n_starts = S;
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(N) + 2);

    // Emit nodes strictly before insert_node_pos
    for (int id = 0; id < insert_node_pos; ++id) {
        SsaNode nd = in_dag.nodes[id];
        if (!nd.is_start) {
            nd.pred_a = remap[nd.pred_a];
            nd.pred_b = remap[nd.pred_b];
            if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        }
        remap[id] = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(nd);
    }

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    int clone1_id = -1;
    if (act.kind == 2) {
        if (act.a1 < 0 || act.b1 < 0 || remap[act.a1] < 0 || remap[act.b1] < 0) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(act.op1, out_dag.nodes[remap[act.a1]].val, out_dag.nodes[remap[act.b1]].val, L, chk) ||
            chk != act.val1) {
            return false;
        }
        clone1_id = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(SsaNode{act.op1, remap[act.a1], remap[act.b1], act.val1, false});
    }

    int ra2 = (act.a2 == -2) ? clone1_id : (act.a2 >= 0 ? remap[act.a2] : -1);
    int rb2 = (act.b2 == -2) ? clone1_id : (act.b2 >= 0 ? remap[act.b2] : -1);
    if (ra2 < 0 || rb2 < 0) return false;
    uint64_t chk2 = 0ULL;
    if (!eval_op(act.op2, out_dag.nodes[ra2].val, out_dag.nodes[rb2].val, L, chk2) ||
        chk2 != act.val2) {
        return false;
    }
    int clone_u_id = static_cast<int>(out_dag.nodes.size());
    out_dag.nodes.push_back(SsaNode{act.op2, ra2, rb2, act.val2, false});

    // Emit nodes at >= insert_node_pos, rewiring every read of act.u to clone_u_id!
    for (int id = insert_node_pos; id < N; ++id) {
        SsaNode nd = in_dag.nodes[id];
        if (!nd.is_start) {
            nd.pred_a = (nd.pred_a == act.u) ? clone_u_id : remap[nd.pred_a];
            nd.pred_b = (nd.pred_b == act.u) ? clone_u_id : remap[nd.pred_b];
            if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        }
        remap[id] = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(nd);
    }

    out_dag = run_dce(puzzle, out_dag);
    return true;
}

}  // namespace

bool remat_compact_dag_to_48(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag_in,
    uint64_t seed,
    int max_remat_ops,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    RematReport& out_remat) {
    out_remat = RematReport{};
    SsaDag clean = run_dce(puzzle, dag_in);
    const int base_ops = static_cast<int>(clean.nodes.size()) - clean.n_starts;
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    auto accept_sched = [&](const reg_sched::ScheduleResult& sr, int fallback_r) -> bool {
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > R) return false;
        out_prog = std::move(prog);
        out_vr = std::move(vr);
        out_remat.ok = true;
        out_remat.peak_after = out_vr.peak_live_regs;
        out_remat.remat_ops_added = std::max(0, out_vr.length - base_ops);
        out_remat.fallback_remats += fallback_r;
        return true;
    };

    // Stage 0: Fast fixed-DAG check (measures exact initial peak + low-peak topo_order)
    reg_sched::FixedDag fd0 = dag_to_fixed_dag(puzzle, clean);
    reg_sched::ScheduleOptions opts0;
    opts0.mode = reg_sched::Mode::Fast;
    opts0.target_registers = R;
    opts0.early_stop_at_target = true;
    opts0.allow_cross_recipes = false;
    opts0.prune_dead_nodes = true;
    opts0.minimize_peak_strictly = true;
    opts0.max_recomputations = 0;
    opts0.time_budget_ms = 40.0;
    opts0.seed = seed;
    opts0.verify = true;
    opts0.check_competition_limits = true;

    reg_sched::ScheduleResult sr0 = reg_sched::schedule_fixed_dag(spec, fd0, opts0);
    out_remat.peak_before = sr0.peak_registers;
    if (accept_sched(sr0, 0)) return true;

    // Stage 1: Thorough FixedDag + ValueSet cross-recipe (0 extra ops!)
    {
        reg_sched::ScheduleOptions ot = opts0;
        ot.mode = reg_sched::Mode::Thorough;
        ot.time_budget_ms = 240.0;
        ot.seed = seed + 11ULL;
        auto srt = reg_sched::schedule_fixed_dag(spec, fd0, ot);
        if (srt.peak_registers > 0 && (out_remat.peak_before <= 0 || srt.peak_registers < out_remat.peak_before)) {
            out_remat.peak_before = srt.peak_registers;
            sr0 = srt;
        }
        if (accept_sched(srt, 0)) return true;

        std::vector<uint64_t> vset;
        vset.reserve(clean.nodes.size());
        for (const auto& nd : clean.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        ot.allow_cross_recipes = true;
        ot.time_budget_ms = 260.0;
        ot.seed = seed + 23ULL;
        auto srv = reg_sched::schedule_value_set(spec, vset, ot);
        if (accept_sched(srv, 0)) return true;
    }

    if (max_remat_ops <= 0) return false;

    // Stage 2: Built-in reg_sched ValueSet & FixedDag recomputation repair (handles peak 49..55 very fast!)
    {
        std::vector<uint64_t> vset;
        vset.reserve(clean.nodes.size());
        for (const auto& nd : clean.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        reg_sched::ScheduleOptions orep = opts0;
        orep.mode = reg_sched::Mode::Thorough;
        orep.allow_cross_recipes = true;
        orep.max_recomputations = max_remat_ops;
        orep.time_budget_ms = 550.0;
        orep.seed = seed + 41ULL;
        auto srv = reg_sched::schedule_value_set(spec, vset, orep);
        if (accept_sched(srv, srv.num_recomputations)) return true;

        orep.allow_cross_recipes = false;
        orep.time_budget_ms = 450.0;
        orep.seed = seed + 59ULL;
        auto srf = reg_sched::schedule_fixed_dag(spec, fd0, orep);
        if (accept_sched(srf, srf.num_recomputations)) return true;
    }

    // Stage 3: Iterative Explicit Cheap-Core Multi-Cut Rematerializer (peak 53..66 -> <= 48)
    auto t_stage3 = std::chrono::steady_clock::now();
    SsaDag work = clean;
    int cur_peak = (sr0.peak_registers > 0) ? sr0.peak_registers : 99;
    std::vector<int> cur_order = sr0.topo_order;
    uint64_t local_seed = seed + 101ULL;

    for (int iter = 0; iter < max_remat_ops && cur_peak > R; ++iter) {
        double ms_elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_stage3).count();
        if (ms_elapsed > 2600.0) break;

        int added_so_far = (static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops;
        if (added_so_far >= max_remat_ops) break;

        // Reorder work into its latest low-peak topological order
        if (static_cast<int>(cur_order.size()) == static_cast<int>(work.nodes.size()) - work.n_starts) {
            SsaDag reord;
            if (reorder_dag_by_topo(work, cur_order, reord)) {
                work = std::move(reord);
            }
        }

        const int N = static_cast<int>(work.nodes.size());
        const int S = work.n_starts;
        const int n_ops = N - S;
        if (n_ops <= 2) break;

        DagLiveness dl = compute_dag_liveness(work);
        std::vector<int> peak_steps;
        for (int t = 0; t < n_ops; ++t) {
            if (dl.live_at[t] >= dl.peak - 1) peak_steps.push_back(t);
        }
        if (peak_steps.empty()) break;
        const int t_first = peak_steps.front();
        const int t_last = peak_steps.back();
        const int t_mid = (t_first + t_last) / 2;

        // Consumer step list for every node u
        std::vector<std::vector<int>> cons_steps(static_cast<size_t>(N));
        for (int id = S; id < N; ++id) {
            int step = id - S;
            int a = work.nodes[id].pred_a;
            int b = work.nodes[id].pred_b;
            if (a >= 0) cons_steps[a].push_back(step);
            if (b >= 0 && b != a) cons_steps[b].push_back(step);
        }

        std::vector<CheapRematAction> cands;
        for (int u = 0; u < N; ++u) {
            if (dl.birth[u] >= t_last || dl.death[u] <= t_first) continue;
            int cov = 0;
            for (int ps : peak_steps) {
                if (dl.birth[u] < ps && ps < dl.death[u]) ++cov;
            }
            if (cov == 0) continue;

            // Find earliest consumer strictly after t_mid (and ensure there's an earlier consumer or u is start)
            int t_late = -1;
            int early_c = 0;
            for (int cs : cons_steps[u]) {
                if (cs <= t_mid) ++early_c;
                else if (t_late < 0 || cs < t_late) t_late = cs;
            }
            if (t_late < 0 || (early_c == 0 && !work.nodes[u].is_start)) continue;

            // Collect nodes already live right before t_late (excluding u itself!)
            std::vector<int> live_nodes;
            live_nodes.reserve(static_cast<size_t>(cur_peak + 4));
            std::unordered_map<uint64_t, int> live_val_to_node;
            live_val_to_node.reserve(static_cast<size_t>(cur_peak * 2 + 16));
            for (int w = 0; w < S + t_late; ++w) {
                if (w == u) continue;
                if (dl.birth[w] < t_late && dl.death[w] >= t_late) {
                    live_nodes.push_back(w);
                    auto it = live_val_to_node.find(work.nodes[w].val);
                    if (it == live_val_to_node.end() || dl.death[w] > dl.death[it->second]) {
                        live_val_to_node[work.nodes[w].val] = w;
                    }
                }
            }
            if (live_nodes.empty()) continue;

            uint64_t val_u = work.nodes[u].val;
            bool got_for_u = false;

            // Recipe A: Zero-dependency unit remat (val == 1 -> w / w)
            if (val_u == 1ULL) {
                int w = live_nodes.front();
                cands.push_back(CheapRematAction{u, t_late, 0, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, w, w, 1ULL});
                got_for_u = true;
            }

            // Recipe B: Original parents of u both live at t_late (1-op direct clone!)
            if (!got_for_u && !work.nodes[u].is_start) {
                int pa = work.nodes[u].pred_a;
                int pb = work.nodes[u].pred_b;
                auto ita = live_val_to_node.find(work.nodes[pa].val);
                auto itb = live_val_to_node.find(work.nodes[pb].val);
                if (ita != live_val_to_node.end() && itb != live_val_to_node.end()) {
                    cands.push_back(CheapRematAction{
                        u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL,
                        work.nodes[u].op, ita->second, itb->second, val_u});
                    got_for_u = true;
                }
            }

            // Recipe C: 1-op live-at-cut cross-recipe from pairs (x, y) ALREADY live at t_late!
            if (!got_for_u) {
                const size_t ML = live_nodes.size();
                for (size_t i = 0; i < ML && !got_for_u; ++i) {
                    int wx = live_nodes[i];
                    uint64_t vx = work.nodes[wx].val;
                    for (size_t j = i; j < ML; ++j) {
                        int wy = live_nodes[j];
                        uint64_t vy = work.nodes[wy].val;
                        uint64_t out = 0ULL;
                        if (eval_op(OP_ADD, vx, vy, L, out) && out == val_u) {
                            cands.push_back(CheapRematAction{u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL, OP_ADD, wx, wy, val_u});
                            got_for_u = true; break;
                        }
                        if (eval_op(OP_MUL, vx, vy, L, out) && out == val_u) {
                            cands.push_back(CheapRematAction{u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL, OP_MUL, wx, wy, val_u});
                            got_for_u = true; break;
                        }
                        if (vx > vy && eval_op(OP_SUB, vx, vy, L, out) && out == val_u) {
                            cands.push_back(CheapRematAction{u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL, OP_SUB, wx, wy, val_u});
                            got_for_u = true; break;
                        }
                        if (vy > vx && eval_op(OP_SUB, vy, vx, L, out) && out == val_u) {
                            cands.push_back(CheapRematAction{u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL, OP_SUB, wy, wx, val_u});
                            got_for_u = true; break;
                        }
                        if (eval_op(OP_DIV, vx, vy, L, out) && out == val_u) {
                            cands.push_back(CheapRematAction{u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, wx, wy, val_u});
                            got_for_u = true; break;
                        }
                        if (eval_op(OP_DIV, vy, vx, L, out) && out == val_u) {
                            cands.push_back(CheapRematAction{u, t_late, 1, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, wy, wx, val_u});
                            got_for_u = true; break;
                        }
                    }
                }
            }

            // Recipe D: 2-op cheap-core subtree (one parent live at t_late, other parent's both parents live!)
            if (!got_for_u && !work.nodes[u].is_start && (added_so_far + 2) <= max_remat_ops) {
                int pa = work.nodes[u].pred_a;
                int pb = work.nodes[u].pred_b;
                auto ita = live_val_to_node.find(work.nodes[pa].val);
                auto itb = live_val_to_node.find(work.nodes[pb].val);
                if (ita != live_val_to_node.end() && !work.nodes[pb].is_start) {
                    auto itba = live_val_to_node.find(work.nodes[work.nodes[pb].pred_a].val);
                    auto itbb = live_val_to_node.find(work.nodes[work.nodes[pb].pred_b].val);
                    if (itba != live_val_to_node.end() && itbb != live_val_to_node.end()) {
                        cands.push_back(CheapRematAction{
                            u, t_late, 2, 2, cov,
                            work.nodes[pb].op, itba->second, itbb->second, work.nodes[pb].val,
                            work.nodes[u].op, ita->second, -2, val_u});
                        got_for_u = true;
                    }
                } else if (itb != live_val_to_node.end() && !work.nodes[pa].is_start) {
                    auto itaa = live_val_to_node.find(work.nodes[work.nodes[pa].pred_a].val);
                    auto itab = live_val_to_node.find(work.nodes[work.nodes[pa].pred_b].val);
                    if (itaa != live_val_to_node.end() && itab != live_val_to_node.end()) {
                        cands.push_back(CheapRematAction{
                            u, t_late, 2, 2, cov,
                            work.nodes[pa].op, itaa->second, itab->second, work.nodes[pa].val,
                            work.nodes[u].op, -2, itb->second, val_u});
                        got_for_u = true;
                    }
                }
            }
        }

        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const CheapRematAction& x, const CheapRematAction& y) {
            if (x.cost_ops != y.cost_ops) return x.cost_ops < y.cost_ops;
            return x.span_cov > y.span_cov;
        });

        int best_pk = cur_peak;
        int best_ops_n = 1e9;
        SsaDag best_dag;
        std::vector<int> best_ord;
        int best_kind = -1;
        bool improved = false;

        const size_t max_eval = std::min<size_t>(cands.size(), 8);
        for (size_t ci = 0; ci < max_eval; ++ci) {
            SsaDag cand_dag;
            if (!apply_cheap_remat_action(puzzle, work, cands[ci], cand_dag)) continue;
            reg_sched::FixedDag cfd = dag_to_fixed_dag(puzzle, cand_dag);
            reg_sched::ScheduleOptions copts = opts0;
            copts.time_budget_ms = 35.0;
            copts.seed = ++local_seed;
            auto csr = reg_sched::schedule_fixed_dag(spec, cfd, copts);
            if (accept_sched(csr, 0)) {
                if (cands[ci].kind == 0) ++out_remat.unit_remats;
                else if (cands[ci].kind == 1) ++out_remat.depth1_remats;
                else ++out_remat.depth2_remats;
                return true;
            }
            if (csr.peak_registers > 0 &&
                (csr.peak_registers < best_pk ||
                 (csr.peak_registers == best_pk && static_cast<int>(cand_dag.nodes.size()) < best_ops_n && !improved))) {
                if (csr.peak_registers < cur_peak) {
                    best_pk = csr.peak_registers;
                    best_ops_n = static_cast<int>(cand_dag.nodes.size());
                    best_dag = std::move(cand_dag);
                    best_ord = std::move(csr.topo_order);
                    best_kind = cands[ci].kind;
                    improved = true;
                }
            }
        }

        if (!improved) break;
        work = std::move(best_dag);
        cur_peak = best_pk;
        cur_order = std::move(best_ord);
        if (best_kind == 0) ++out_remat.unit_remats;
        else if (best_kind == 1) ++out_remat.depth1_remats;
        else if (best_kind == 2) ++out_remat.depth2_remats;

        // If we brought peak close to R (<= R + 4), finish with Thorough + remaining built-in recomp!
        if (cur_peak <= R + 4) {
            int rem_r = std::max(0, max_remat_ops - ((static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops));
            reg_sched::FixedDag wfd = dag_to_fixed_dag(puzzle, work);
            reg_sched::ScheduleOptions wopts = opts0;
            wopts.mode = reg_sched::Mode::Thorough;
            wopts.max_recomputations = rem_r;
            wopts.time_budget_ms = 320.0;
            wopts.seed = ++local_seed;
            auto wsr = reg_sched::schedule_fixed_dag(spec, wfd, wopts);
            if (accept_sched(wsr, wsr.num_recomputations)) return true;
        }
    }

    // Final ValueSet repair attempt on compacted work DAG
    {
        int rem_r = std::max(0, max_remat_ops - ((static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops));
        std::vector<uint64_t> vset;
        vset.reserve(work.nodes.size());
        for (const auto& nd : work.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        reg_sched::ScheduleOptions fopts = opts0;
        fopts.mode = reg_sched::Mode::Thorough;
        fopts.allow_cross_recipes = true;
        fopts.max_recomputations = rem_r;
        fopts.time_budget_ms = 420.0;
        fopts.seed = ++local_seed;
        auto fsr = reg_sched::schedule_value_set(spec, vset, fopts);
        if (accept_sched(fsr, fsr.num_recomputations)) return true;
    }

    return false;
}

// ---------------- Shared Full-K Cold Wavefront Helper (used by Main + 2-Phase Epochs) ----------------

namespace {

struct FullKPassResult {
    bool valid = false;
    std::vector<santa2026::Instruction> prog;
    santa2026::VerifyResult vr{};
    int pre_dce_ops = 0;
    int max_k = 0;
    int joint_steps = 0;
    int batch_d2d3_steps = 0;
    int qsplit_steps = 0;
    int qr_steps = 0;
    uint64_t qr_by_cost[10]{};
    uint64_t qr_by_tier[27]{};
    int rollouts_evaluated = 0;
    int remat_attempts = 0;
    int remat_successes = 0;
    int tail_live_invocations = 0;
    int tail_live_pushes_le48 = 0;
    int tail_live_pushes_le50 = 0;
    int quota_feasible_preserved = 0;
    RematReport best_remat{};
};

FullKPassResult run_single_fullk_pass(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    int beam_states,
    int branch_per_state,
    double alpha_shared,
    int soft_peak_base,
    int normal_peak_gate,
    int rescue_peak_gate,
    int seed_offset,
    double pass_budget_sec,
    uint64_t& sched_seed) {
    FullKPassResult res;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;

    std::vector<uint64_t> all_targets_vec;
    all_targets_vec.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) all_targets_vec.push_back(static_cast<uint64_t>(t));
    std::sort(all_targets_vec.begin(), all_targets_vec.end());
    all_targets_vec.erase(std::unique(all_targets_vec.begin(), all_targets_vec.end()), all_targets_vec.end());
    std::unordered_set<uint64_t> all_targets_set(all_targets_vec.begin(), all_targets_vec.end());

    const int K_total = static_cast<int>(all_targets_vec.size());
    if (K_total == 0) return res;
    const int max_bits = bit_len(all_targets_vec.back());

    std::vector<std::vector<DagBeamState>> beam(static_cast<size_t>(K_total + 1));

    const int n_seeds = std::min(4, std::max(2, beam_states));
    for (int sv = 0; sv < n_seeds; ++sv) {
        int variant = (sv + seed_offset) % 4;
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
        std::vector<int> topo0;
        if (!check_partial_dag_peak(puzzle, init_st.dag, normal_peak_gate, ++sched_seed, false, pk0, &topo0)) {
            pk0 = std::min(R - 4, init_st.ops + init_st.dag.n_starts);
        }
        init_st.peak_live = pk0;
        init_st.topo_order = std::move(topo0);
        init_st.est_rem = estimate_remaining_ops(init_st.K, init_st.T_rem);
        int covered = K_total - static_cast<int>(init_st.T_rem.size());
        beam[covered].push_back(std::move(init_st));
    }

    for (int k = 0; k < K_total; ++k) {
        auto& layer = beam[k];
        if (layer.empty()) continue;

        int W_eff = beam_states;
        double time_left = pass_budget_sec - elapsed();
        int layers_left = std::max(1, K_total - k);
        double sec_per_layer = time_left / static_cast<double>(layers_left);
        if (sec_per_layer < 0.35) W_eff = std::min(W_eff, 1);
        else if (sec_per_layer < 0.70) W_eff = std::min(W_eff, 2);
        else if (sec_per_layer < 1.30) W_eff = std::min(W_eff, 4);

        const double soft_pk = static_cast<double>(soft_peak_base) +
            static_cast<double>(std::max(R - 2, normal_peak_gate - 4) - soft_peak_base) *
            (static_cast<double>(k) / static_cast<double>(std::max(1, K_total)));

        // v5.1 Upgrade A: Beam Feasibility Quota pruning (peak > R can never evict peak <= R!)
        std::vector<DagBeamState> pruned = prune_beam_layer_with_quota(
            layer, W_eff, R, soft_pk, normal_peak_gate, &res.quota_feasible_preserved);
        layer.clear();

        const int peak_gate = (normal_peak_gate <= R && k < K_total - 4)
                            ? std::min(R, R - 1)
                            : normal_peak_gate;

        for (size_t si = 0; si < pruned.size(); ++si) {
            const DagBeamState& st = pruned[si];
            const auto& T_rem = st.T_rem;
            if (T_rem.empty()) continue;

            const auto& cur_K = st.K;
            SsaDag ord_dag;
            bool have_ord = (!st.topo_order.empty() && reorder_dag_by_topo_impl(st.dag, st.topo_order, ord_dag));
            DagLiveness cur_live = compute_dag_liveness(have_ord ? ord_dag : st.dag);
            const int last_step = std::max(0, st.ops - 1);
            const double w_live = progressive_liveness_weight(st.peak_live);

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
                    record_single(CandidateChain{T, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
                    ++cheap_targets;
                    continue;
                }
                std::vector<StepOp> steps;
                if (engine.resolve_d1(T, steps)) {
                    record_single(CandidateChain{T, 0ULL, std::move(steps), 1, MOD_BEAM_K_D1, false, false});
                    ++cheap_targets;
                    continue;
                }
                if (bloom_hits[ti]) {
                    if (engine.resolve_d2(T, steps)) {
                        CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D2, false, false};
                        int net = 0;
                        if (verify_chain_against_K(ch, cur_K, L, net)) {
                            ch.net_ops = net;
                            ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
                            record_single(std::move(ch));
                            ++cheap_targets;
                        }
                        continue;
                    }
                    if (engine.is_d3_active() && engine.resolve_d3(T, steps)) {
                        CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D3, false, false};
                        int net = 0;
                        if (verify_chain_against_K(ch, cur_K, L, net)) {
                            ch.net_ops = net;
                            ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
                            record_single(std::move(ch));
                            ++cheap_targets;
                        }
                    }
                }
            }

            // 2) Batched Multi-Target D2 +- D3 & D2*K +- D3 & (D2 +- D3)/K (already sweeps ALL k > 10!)
            if (engine.is_d3_active() && cheap_targets < 3) {
                std::vector<std::vector<CandidateChain>> batch_out;
                int b_max_ops = (max_bits >= 55) ? 7 : 6;
                engine.run_batch_d2_d3_stream(T_rem, b_max_ops, cfg.stream_range_radius, 3, batch_out);
                for (auto& bucket : batch_out) {
                    for (auto& ch : bucket) record_single(std::move(ch));
                }
            }

            // 3) Rank remaining targets & run v5 Multi-Target QR-Product-MITM (T = u * q +- r)!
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
                if (((ti + static_cast<size_t>(k) + static_cast<size_t>(seed_offset)) % 5U) == 0U) prio -= 3.0;
                trank.push_back(TProbeRank{ti, prio});
            }
            std::sort(trank.begin(), trank.end(), [](const TProbeRank& a, const TProbeRank& b) {
                return a.prio < b.prio;
            });

            // 2b) v5 Multi-Target QR-Product-MITM (k_stream_qr_d1 + k_stream_qr_d2) across remaining targets!
            if (cfg.enable_qr_mitm && !trank.empty() &&
                (best_single_cost > 3 || static_cast<int>(best_single_by_T.size()) < branch_per_state) &&
                sec_per_layer >= 0.25) {
                std::vector<uint64_t> qr_targets;
                qr_targets.reserve(std::min<size_t>(trank.size(), 32));
                for (size_t qi = 0; qi < trank.size() && qr_targets.size() < 32; ++qi) {
                    qr_targets.push_back(T_rem[trank[qi].idx]);
                }
                int qr_cap = (max_bits >= 55) ? 7 : ((max_bits >= 45) ? 6 : 5);
                QRConfig qrcfg;
                qrcfg.max_chains_out = 4;
                qrcfg.strict_cap_ops = qr_cap;
                qrcfg.max_d2_work = (sec_per_layer >= 1.00) ? 48000000ULL : 24000000ULL;
                qrcfg.enable_qr_d1 = true;
                qrcfg.enable_qr_d2 = true;
                qrcfg.enable_d1_shifts = false;
                std::vector<std::vector<CandidateChain>> qr_out;
                engine.run_batch_qr_stream(qr_targets, qr_cap, qrcfg, qr_out);
                for (auto& bucket : qr_out) {
                    for (auto& ch : bucket) {
                        best_single_cost = std::min(best_single_cost, ch.net_ops);
                        record_single(std::move(ch));
                    }
                }
            }

            if (best_single_cost > 3 || static_cast<int>(best_single_by_T.size()) < branch_per_state) {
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
                    bcfg.enable_large_div_d1_interm = cfg.enable_large_div_d10;
                    bcfg.stop_on_strict_win = (best_single_cost <= 4);

                    std::vector<CandidateChain> bcands;
                    engine.run_backward_beam(T, cap, bcfg, bcands);
                    for (auto& ch : bcands) {
                        best_single_cost = std::min(best_single_cost, ch.net_ops);
                        record_single(std::move(ch));
                    }
                }
            }

            // 4) Full-D2(K) Streaming MITM with v4 Dedicated LargeDiv d > 10 Slots!
            if (!engine.is_d3_active() && (best_single_cost >= 5 || static_cast<int>(best_single_by_T.size()) < 2) &&
                sec_per_layer >= 0.40) {
                int m_stream = (sec_per_layer >= 1.00) ? 2 : 1;
                m_stream = std::min<int>(m_stream, static_cast<int>(trank.size()));
                const int s_cap = (max_bits >= 55) ? 7 : 6;
                for (int si_t = 0; si_t < m_stream; ++si_t) {
                    uint64_t T = T_rem[trank[si_t].idx];
                    auto it = best_single_by_T.find(T);
                    int cur_best_T = (it != best_single_by_T.end()) ? it->second.net_ops : (s_cap + 1);
                    int cap = std::min(s_cap, cur_best_T - 1);
                    if (cap < 5) continue;

                    StreamConfig scfg;
                    scfg.max_shift_targets = (sec_per_layer >= 0.90) ? 28 : 16;
                    scfg.max_large_div_k = cfg.enable_large_div_d10 ? 14 : 0;
                    scfg.max_large_div_d1 = cfg.enable_large_div_d10 ? 6 : 0;
                    scfg.enable_large_div_d10 = cfg.enable_large_div_d10;
                    scfg.range_radius = 48;
                    scfg.max_chains_out = 6;
                    scfg.enable_d2_addsub = true;
                    scfg.enable_d2_shift = true;
                    scfg.enable_d2_mulk = (cap >= 6);
                    scfg.enable_7op_mulk = (cap >= 7 && max_bits >= 55 && sec_per_layer >= 0.90);
                    // Shifted T' = T +- k QR-D1 is ultra-fast (<2ms); QR-D2 already ran in 2b batch above!
                    scfg.enable_qr_d1 = cfg.enable_qr_mitm;
                    scfg.enable_qr_d2 = false;
                    scfg.enable_qr_d1_shifts = cfg.enable_qr_mitm;

                    std::vector<CandidateChain> scands;
                    engine.run_full_d2_stream(T, cap, scfg, scands);
                    for (auto& ch : scands) {
                        best_single_cost = std::min(best_single_cost, ch.net_ops);
                        record_single(std::move(ch));
                    }
                    if (best_single_cost <= 4 && static_cast<int>(best_single_by_T.size()) >= branch_per_state) {
                        break;
                    }
                }
            }

            // 5) 2-Target Joint Step Proposals
            if (T_rem.size() >= 2 && k + 2 <= K_total) {
                propose_joint_pair_steps(cur_K, T_rem, L, best_single_by_T, engine, all_cands);
            }

            // 6) Deep 9-op peel / Full-K Quotient-Split ONLY if no candidate found
            if (all_cands.empty()) {
                uint64_t T_fb = T_rem.front();
                std::vector<CandidateChain> deep_c;
                BeamConfig dcfg;
                dcfg.beam_width = std::min(65536, cfg.beam_width * 2);
                dcfg.expand_width = std::min(32768, cfg.expand_width * 2);
                dcfg.max_chains_out = 3;
                dcfg.enable_large_div_d1_interm = cfg.enable_large_div_d10;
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

            // 7) Score & expand top-B distinct branches with v5.1 Progressive Liveness Penalty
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
                double sc = score_candidate_marginal(ch, cur_K, hD1, T_after, alpha_shared);
                double lpen = w_live * chain_liveness_penalty_v51(ch, cur_live, last_step, R);
                scored.push_back(ScoredCand{ci, sc + lpen, ch.net_ops});
            }
            std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
                if (std::abs(a.score - b.score) > 1e-6) return a.score < b.score;
                return a.net_ops < b.net_ops;
            });

            int expanded = 0;
            int thorough_tries = 0;
            std::unordered_set<uint64_t> branch_keys;
            int max_branches = branch_per_state;
            if (W_eff <= 2) max_branches = std::min(max_branches, 2);

            auto try_push_cand = [&](const CandidateChain& ch, int gate_limit) -> bool {
                SsaDag cand_dag;
                if (!append_chain_no_dce(puzzle, st.dag, ch, cand_dag)) return false;

                int new_pk = 0;
                std::vector<int> new_topo;
                bool ok = check_partial_dag_peak(puzzle, cand_dag, gate_limit, ++sched_seed, false, new_pk, &new_topo);
                if (!ok && thorough_tries < 2) {
                    ++thorough_tries;
                    ok = check_partial_dag_peak(puzzle, cand_dag, gate_limit, ++sched_seed, true, new_pk, &new_topo);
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
                next_st.topo_order = std::move(new_topo);
                next_st.peak_live = new_pk;
                next_st.ops = static_cast<int>(next_st.dag.nodes.size()) - next_st.dag.n_starts;
                next_st.joint_steps = st.joint_steps + (ch.target2 != 0ULL ? 1 : 0);
                next_st.batch_d2d3_steps = st.batch_d2d3_steps +
                    ((ch.source == MOD_BATCH_D2_D3_ADDSUB || ch.source == MOD_BATCH_D2_D3_MULK ||
                      ch.source == MOD_BATCH_D2_D3_EXACT_DIV) ? 1 : 0);
                next_st.qsplit_steps = st.qsplit_steps +
                    ((ch.source == MOD_COLD_QSPLIT || ch.source == MOD_COLD_FALLBACK) ? 1 : 0);
                next_st.qr_steps = st.qr_steps + (ch.is_qr ? 1 : 0);
                for (int ci = 0; ci < 10; ++ci) next_st.qr_by_cost[ci] = st.qr_by_cost[ci];
                for (int ti2 = 0; ti2 < 27; ++ti2) next_st.qr_by_tier[ti2] = st.qr_by_tier[ti2];
                if (ch.is_qr) {
                    int cb = std::clamp(ch.net_ops, 0, 9);
                    next_st.qr_by_cost[cb] += 1;
                    int tb = static_cast<int>(ch.qr_u_tier) * 9 + static_cast<int>(ch.qr_q_tier) * 3 + static_cast<int>(ch.qr_r_tier);
                    if (tb >= 0 && tb < 27) next_st.qr_by_tier[tb] += 1;
                }
                next_st.est_rem = estimate_remaining_ops(next_st.K, next_st.T_rem);

                int next_cov = K_total - static_cast<int>(next_st.T_rem.size());
                if (next_cov > k && next_cov <= K_total) {
                    beam[next_cov].push_back(std::move(next_st));
                    return true;
                }
                return false;
            };

            auto accept_branch_key = [&](const CandidateChain& ch) -> bool {
                uint64_t bkey = splitmix64(ch.target) ^ splitmix64(ch.target2 + 17ULL);
                if (branch_keys.count(bkey)) {
                    uint64_t hub_h = 0ULL;
                    for (const auto& s : ch.steps) {
                        if (s.out != ch.target && s.out != ch.target2) hub_h ^= splitmix64(s.out);
                    }
                    uint64_t bkey2 = bkey ^ splitmix64(hub_h + 1ULL);
                    if (hub_h == 0ULL || !branch_keys.insert(bkey2).second) return false;
                    return true;
                }
                branch_keys.insert(bkey);
                return true;
            };

            for (size_t sci = 0; sci < scored.size() && expanded < max_branches && sci < 18; ++sci) {
                const auto& ch = all_cands[scored[sci].idx];
                if (!accept_branch_key(ch)) continue;
                if (try_push_cand(ch, peak_gate)) {
                    ++expanded;
                }
            }

            // v5.1 Upgrade C: Sliding-Window Monolithic Full-K via true tail-live K_safe (<=38)
            // + FULL GPU windowed search (0..3 screen + D2/D3 batch + QR batch + backward beam + Full-D2 stream)!
            const bool want_tail_live =
                (expanded == 0) ||
                (normal_peak_gate <= R && st.peak_live >= std::max(1, R - 2) && expanded < max_branches);

            if (want_tail_live) {
                ++res.tail_live_invocations;
                auto K_safe = extract_tail_live_K(puzzle, st.dag, st.topo_order, 38);
                engine.build_index(K_safe, L, true);
                const auto& safe_D1 = engine.host_D1();

                std::vector<CandidateChain> safe_cands;
                std::unordered_map<uint64_t, CandidateChain> best_safe_by_T;
                int safe_best_cost = 999;
                auto record_safe = [&](CandidateChain ch) {
                    safe_best_cost = std::min(safe_best_cost, ch.net_ops);
                    auto it = best_safe_by_T.find(ch.target);
                    if (it == best_safe_by_T.end() || ch.net_ops < it->second.net_ops) {
                        best_safe_by_T[ch.target] = ch;
                    }
                    safe_cands.push_back(std::move(ch));
                };

                // C1) Instant 0..3-op exact screen across ALL T_rem on K_safe (D3 active since |K_safe| <= 38!)
                std::vector<uint8_t> safe_bloom_hits;
                engine.probe_bloom_batch(T_rem, safe_bloom_hits);
                int safe_cheap = 0;
                for (size_t ti = 0; ti < T_rem.size(); ++ti) {
                    uint64_t T = T_rem[ti];
                    if (std::binary_search(K_safe.begin(), K_safe.end(), T)) {
                        record_safe(CandidateChain{T, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
                        ++safe_cheap;
                        continue;
                    }
                    std::vector<StepOp> steps;
                    if (engine.resolve_d1(T, steps)) {
                        record_safe(CandidateChain{T, 0ULL, std::move(steps), 1, MOD_BEAM_K_D1, false, false});
                        ++safe_cheap;
                        continue;
                    }
                    if (safe_bloom_hits[ti]) {
                        if (engine.resolve_d2(T, steps)) {
                            CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D2, false, false};
                            int net = 0;
                            if (verify_chain_against_K(ch, K_safe, L, net)) {
                                ch.net_ops = net;
                                ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
                                record_safe(std::move(ch));
                                ++safe_cheap;
                            }
                            continue;
                        }
                        if (engine.is_d3_active() && engine.resolve_d3(T, steps)) {
                            CandidateChain ch{T, 0ULL, std::move(steps), 0, MOD_BEAM_D3, false, false};
                            int net = 0;
                            if (verify_chain_against_K(ch, K_safe, L, net)) {
                                ch.net_ops = net;
                                ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
                                record_safe(std::move(ch));
                                ++safe_cheap;
                            }
                        }
                    }
                }

                // C2) Batched Multi-Target D2 +- D3 & D2*K +- D3 & (D2 +- D3)/K on K_safe (D3 is active!)
                if (engine.is_d3_active() && safe_cheap < 3) {
                    std::vector<std::vector<CandidateChain>> s_batch_out;
                    int b_max_ops = (max_bits >= 55) ? 7 : 6;
                    engine.run_batch_d2_d3_stream(T_rem, b_max_ops, cfg.stream_range_radius, 3, s_batch_out);
                    for (auto& bucket : s_batch_out) {
                        for (auto& ch : bucket) record_safe(std::move(ch));
                    }
                }

                // Rank remaining targets against K_safe
                std::vector<TProbeRank> safe_trank;
                safe_trank.reserve(T_rem.size());
                for (size_t ti = 0; ti < T_rem.size(); ++ti) {
                    uint64_t T = T_rem[ti];
                    auto it = best_safe_by_T.find(T);
                    if (it != best_safe_by_T.end() && it->second.net_ops <= 2) continue;
                    int bt = bit_len(T);
                    auto lit = std::lower_bound(K_safe.begin(), K_safe.end(), T);
                    int min_diff_b = bt;
                    if (lit != K_safe.end()) min_diff_b = std::min(min_diff_b, bit_len(*lit - T));
                    if (lit != K_safe.begin()) min_diff_b = std::min(min_diff_b, bit_len(T - *std::prev(lit)));
                    double prio = static_cast<double>(min_diff_b) * 0.65 + static_cast<double>(bt) * 0.35;
                    if (((ti + static_cast<size_t>(k) + static_cast<size_t>(seed_offset)) % 4U) == 0U) prio -= 2.5;
                    safe_trank.push_back(TProbeRank{ti, prio});
                }
                std::sort(safe_trank.begin(), safe_trank.end(), [](const TProbeRank& a, const TProbeRank& b) {
                    return a.prio < b.prio;
                });

                // C3) Multi-Target QR-Product-MITM on K_safe (fast on |K_safe| <= 38!)
                if (cfg.enable_qr_mitm && !safe_trank.empty()) {
                    std::vector<uint64_t> qr_t;
                    qr_t.reserve(std::min<size_t>(safe_trank.size(), 24));
                    for (size_t qi = 0; qi < safe_trank.size() && qr_t.size() < 24; ++qi) {
                        qr_t.push_back(T_rem[safe_trank[qi].idx]);
                    }
                    int qr_cap = (max_bits >= 55) ? 7 : ((max_bits >= 45) ? 6 : 5);
                    QRConfig qrcfg;
                    qrcfg.max_chains_out = 4;
                    qrcfg.strict_cap_ops = qr_cap;
                    qrcfg.max_d2_work = 24000000ULL;
                    qrcfg.enable_qr_d1 = true;
                    qrcfg.enable_qr_d2 = true;
                    qrcfg.enable_d1_shifts = false;
                    std::vector<std::vector<CandidateChain>> qr_out;
                    engine.run_batch_qr_stream(qr_t, qr_cap, qrcfg, qr_out);
                    for (auto& bucket : qr_out) {
                        for (auto& ch : bucket) record_safe(std::move(ch));
                    }
                }

                // C4) GPU Backward Peel Beam (cap = 8) on K_safe
                if (!safe_trank.empty() &&
                    (safe_best_cost > 3 || static_cast<int>(best_safe_by_T.size()) < max_branches)) {
                    int m_safe_probe = (sec_per_layer >= 0.75) ? 3 : ((sec_per_layer >= 0.30) ? 2 : 1);
                    m_safe_probe = std::min<int>(m_safe_probe, static_cast<int>(safe_trank.size()));
                    const int s_beam_cap = (max_bits >= 55) ? 8 : ((max_bits >= 45) ? 7 : 6);
                    for (int pi_t = 0; pi_t < m_safe_probe; ++pi_t) {
                        uint64_t T = T_rem[safe_trank[pi_t].idx];
                        int cur_best_T = s_beam_cap + 1;
                        auto it = best_safe_by_T.find(T);
                        if (it != best_safe_by_T.end()) cur_best_T = it->second.net_ops;
                        int cap = std::min(s_beam_cap, cur_best_T - 1);
                        if (cap < 2) continue;

                        BeamConfig bcfg;
                        bcfg.beam_width = std::min(cfg.beam_width, (sec_per_layer >= 0.45) ? 24576 : 16384);
                        bcfg.expand_width = std::min(cfg.expand_width, (sec_per_layer >= 0.45) ? 12288 : 8192);
                        bcfg.d1_div_subset = 4096;
                        bcfg.max_chains_out = 4;
                        bcfg.enable_d1_peel = true;
                        bcfg.enable_exact_div = true;
                        bcfg.enable_large_div_d1_interm = cfg.enable_large_div_d10;
                        bcfg.stop_on_strict_win = (safe_best_cost <= 5);

                        std::vector<CandidateChain> bcands;
                        engine.run_backward_beam(T, cap, bcfg, bcands);
                        for (auto& ch : bcands) record_safe(std::move(ch));
                    }
                }

                // C5) Full-D2 Stream (cap = 7, m_stream = 1) on K_safe for LargeDiv d>10 & QR-D1 shifts!
                if (!safe_trank.empty() && safe_best_cost >= 5) {
                    uint64_t T = T_rem[safe_trank[0].idx];
                    const int s_cap = (max_bits >= 55) ? 7 : 6;
                    auto it = best_safe_by_T.find(T);
                    int cur_best_T = (it != best_safe_by_T.end()) ? it->second.net_ops : (s_cap + 1);
                    int cap = std::min(s_cap, cur_best_T - 1);
                    if (cap >= 5) {
                        StreamConfig scfg;
                        scfg.max_shift_targets = 20;
                        scfg.max_large_div_k = cfg.enable_large_div_d10 ? 12 : 0;
                        scfg.max_large_div_d1 = cfg.enable_large_div_d10 ? 4 : 0;
                        scfg.enable_large_div_d10 = cfg.enable_large_div_d10;
                        scfg.range_radius = 48;
                        scfg.max_chains_out = 6;
                        scfg.enable_d2_addsub = true;
                        scfg.enable_d2_shift = true;
                        scfg.enable_d2_mulk = (cap >= 6);
                        scfg.enable_7op_mulk = (cap >= 7 && max_bits >= 55);
                        scfg.enable_qr_d1 = cfg.enable_qr_mitm;
                        scfg.enable_qr_d2 = false;
                        scfg.enable_qr_d1_shifts = cfg.enable_qr_mitm;

                        std::vector<CandidateChain> scands;
                        engine.run_full_d2_stream(T, cap, scfg, scands);
                        for (auto& ch : scands) record_safe(std::move(ch));
                    }
                }

                // Score K_safe candidates with progressive liveness penalty and push under gate = R (48)!
                std::vector<ScoredCand> safe_scored;
                safe_scored.reserve(safe_cands.size());
                for (size_t ci = 0; ci < safe_cands.size(); ++ci) {
                    const auto& ch = safe_cands[ci];
                    std::vector<uint64_t> T_after;
                    T_after.reserve(T_rem.size());
                    for (uint64_t t : T_rem) {
                        if (t != ch.target && t != ch.target2) T_after.push_back(t);
                    }
                    double sc = score_candidate_marginal(ch, K_safe, safe_D1, T_after, alpha_shared);
                    double lpen = w_live * chain_liveness_penalty_v51(ch, cur_live, last_step, R);
                    safe_scored.push_back(ScoredCand{ci, sc + lpen, ch.net_ops});
                }
                std::sort(safe_scored.begin(), safe_scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
                    if (std::abs(a.score - b.score) > 1e-6) return a.score < b.score;
                    return a.net_ops < b.net_ops;
                });

                const int safe_gate = std::max(R, normal_peak_gate);
                thorough_tries = 0;
                for (size_t sci = 0; sci < safe_scored.size() && expanded < max_branches && sci < 16; ++sci) {
                    const auto& ch = safe_cands[safe_scored[sci].idx];
                    if (!accept_branch_key(ch)) continue;
                    if (try_push_cand(ch, safe_gate)) {
                        ++expanded;
                        if (safe_gate <= R) ++res.tail_live_pushes_le48;
                    }
                }

                // If still 0 expanded under R (48), allow tight R + 2 (50) on K_safe before wider rescue!
                if (expanded == 0 && normal_peak_gate <= R && rescue_peak_gate > R) {
                    const int gate_50 = std::min(rescue_peak_gate, R + 2);
                    thorough_tries = 0;
                    for (size_t sci = 0; sci < safe_scored.size() && expanded < 1 && sci < 12; ++sci) {
                        if (try_push_cand(safe_cands[safe_scored[sci].idx], gate_50)) {
                            ++expanded;
                            ++res.tail_live_pushes_le50;
                        }
                    }
                }

                // Last-resort rescues ONLY if expanded == 0
                if (expanded == 0) {
                    uint64_t T_fb = !safe_trank.empty() ? T_rem[safe_trank[0].idx] : T_rem.front();
                    CandidateChain qch;
                    if (build_qsplit_gpu_chain_fullk(T_fb, K_safe, L, engine, qch)) {
                        thorough_tries = 0;
                        if (try_push_cand(qch, safe_gate)) {
                            ++expanded;
                            if (safe_gate <= R) ++res.tail_live_pushes_le48;
                        } else if (rescue_peak_gate > safe_gate &&
                                   try_push_cand(qch, std::min(rescue_peak_gate, R + 2))) {
                            ++expanded;
                            ++res.tail_live_pushes_le50;
                        } else if (try_push_cand(qch, rescue_peak_gate)) {
                            ++expanded;
                        }
                    }
                }
                if (expanded == 0) {
                    thorough_tries = 0;
                    for (size_t sci = 0; sci < scored.size() && expanded < 1 && sci < 12; ++sci) {
                        if (try_push_cand(all_cands[scored[sci].idx], rescue_peak_gate)) {
                            ++expanded;
                        }
                    }
                }
                if (expanded == 0) {
                    uint64_t T_fb = T_rem.front();
                    auto fch = build_guaranteed_fallback_chain(T_fb, K_safe, L);
                    if (try_push_cand(fch, rescue_peak_gate + 4)) ++expanded;
                }
            }
        }
    }

    // Evaluate completed rollouts in beam[K_total]: prioritize up to 6 feasible (peak <= R)
    // AND up to 6 remat-ready (peak > R, preferring <= R + 4) so no <= R rollout is ever skipped!
    std::vector<size_t> fin_feas;
    std::vector<size_t> fin_over;
    for (size_t i = 0; i < beam[K_total].size(); ++i) {
        if (beam[K_total][i].peak_live <= R) fin_feas.push_back(i);
        else fin_over.push_back(i);
    }
    std::sort(fin_feas.begin(), fin_feas.end(), [&](size_t a, size_t b) {
        if (beam[K_total][a].ops != beam[K_total][b].ops) return beam[K_total][a].ops < beam[K_total][b].ops;
        return beam[K_total][a].peak_live < beam[K_total][b].peak_live;
    });
    std::sort(fin_over.begin(), fin_over.end(), [&](size_t a, size_t b) {
        int ta = (beam[K_total][a].peak_live <= R + 4) ? 0 : 1;
        int tb = (beam[K_total][b].peak_live <= R + 4) ? 0 : 1;
        if (ta != tb) return ta < tb;
        int sa = beam[K_total][a].ops + 2 * std::max(0, beam[K_total][a].peak_live - R);
        int sb = beam[K_total][b].ops + 2 * std::max(0, beam[K_total][b].peak_live - R);
        if (sa != sb) return sa < sb;
        return beam[K_total][a].peak_live < beam[K_total][b].peak_live;
    });

    std::vector<size_t> eval_order;
    for (size_t i = 0; i < std::min<size_t>(fin_feas.size(), 6); ++i) eval_order.push_back(fin_feas[i]);
    for (size_t i = 0; i < std::min<size_t>(fin_over.size(), 6); ++i) eval_order.push_back(fin_over[i]);

    for (size_t idx_f : eval_order) {
        const auto& fin = beam[K_total][idx_f];
        ++res.rollouts_evaluated;
        ++res.remat_attempts;
        SsaDag clean_dag = run_dce(puzzle, fin.dag);

        std::vector<santa2026::Instruction> s_prog;
        santa2026::VerifyResult s_vr;
        RematReport rr;
        if (!remat_compact_dag_to_48(puzzle, clean_dag, ++sched_seed, cfg.max_remat_ops, s_prog, s_vr, rr)) {
            continue;
        }
        if (rr.remat_ops_added > 0) ++res.remat_successes;

        if (!res.valid || s_vr.length < res.vr.length ||
            (s_vr.length == res.vr.length && s_vr.peak_live_regs < res.vr.peak_live_regs)) {
            res.valid = true;
            res.vr = s_vr;
            res.prog = std::move(s_prog);
            res.pre_dce_ops = fin.ops;
            res.max_k = static_cast<int>(fin.K.size());
            res.joint_steps = fin.joint_steps;
            res.batch_d2d3_steps = fin.batch_d2d3_steps;
            res.qsplit_steps = fin.qsplit_steps;
            res.qr_steps = fin.qr_steps;
            for (int ci = 0; ci < 10; ++ci) res.qr_by_cost[ci] = fin.qr_by_cost[ci];
            for (int ti2 = 0; ti2 < 27; ++ti2) res.qr_by_tier[ti2] = fin.qr_by_tier[ti2];
            res.best_remat = rr;
        }
    }

    return res;
}

}  // namespace

// ---------------- v4 Upgrade 2B: 2-Phase Batched Target Epochs ----------------

bool run_two_phase_epoch_cold(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    bool interleaved_split,
    double time_budget_sec,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    int& out_pre_dce_ops,
    int& out_pinned_trunk,
    int* out_qr_steps,
    uint64_t* out_qr_by_cost,
    uint64_t* out_qr_by_tier) {
    out_pre_dce_ops = 0;
    out_pinned_trunk = 0;
    if (out_qr_steps) *out_qr_steps = 0;
    if (out_qr_by_cost) for (int ci = 0; ci < 10; ++ci) out_qr_by_cost[ci] = 0;
    if (out_qr_by_tier) for (int ti = 0; ti < 27; ++ti) out_qr_by_tier[ti] = 0;
    if (time_budget_sec < 4.0) return false;

    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::vector<uint64_t> all_t;
    all_t.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) all_t.push_back(static_cast<uint64_t>(t));
    std::sort(all_t.begin(), all_t.end());
    all_t.erase(std::unique(all_t.begin(), all_t.end()), all_t.end());

    const int NT = static_cast<int>(all_t.size());
    if (NT < 8) return false;

    std::vector<uint64_t> T_p1, T_p2;
    if (interleaved_split) {
        for (int i = 0; i < NT; ++i) {
            if ((i & 1) == 0) T_p1.push_back(all_t[i]);
            else T_p2.push_back(all_t[i]);
        }
    } else {
        int half = NT / 2;
        T_p1.assign(all_t.begin(), all_t.begin() + half);
        T_p2.assign(all_t.begin() + half, all_t.end());
    }

    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    uint64_t local_seed = seed;

    // Phase 1: Solve T_p1 in Full-K with <= 48 registers
    santa2026::Puzzle p1 = puzzle;
    p1.targets.clear();
    p1.targets.reserve(T_p1.size());
    for (uint64_t t : T_p1) p1.targets.push_back(static_cast<int64_t>(t));

    int w_epoch = std::min(4, std::max(2, cfg.beam_states - 2));
    FullKPassResult r1 = run_single_fullk_pass(
        p1, engine, cfg, w_epoch, std::min(3, cfg.branch_per_state),
        cfg.alpha_shared + 0.15, 34, R, cfg.soft_peak_cap,
        interleaved_split ? 0 : 2, time_budget_sec * 0.48, local_seed);
    if (!r1.valid) return false;

    // Simulate Phase 1 to collect exact live register contents at end of prog1 + accidental T_p2 hits
    std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
    std::vector<uint8_t> reg_ok(static_cast<size_t>(R), 0U);
    std::unordered_set<uint64_t> orig_starts;
    for (size_t i = 0; i < puzzle.starting_values.size() && i < static_cast<size_t>(R); ++i) {
        regs[i] = static_cast<uint64_t>(puzzle.starting_values[i]);
        reg_ok[i] = 1U;
        orig_starts.insert(regs[i]);
    }
    std::unordered_set<uint64_t> hit_vals(orig_starts.begin(), orig_starts.end());
    for (const auto& ins : r1.prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) return false;
        if (!reg_ok[ins.i] || !reg_ok[ins.j]) return false;
        uint64_t out = 0ULL;
        if (!eval_op(char_to_op(ins.op), regs[ins.i], regs[ins.j], L, out)) return false;
        regs[ins.d] = out;
        reg_ok[ins.d] = 1U;
        hit_vals.insert(out);
    }

    std::vector<uint64_t> T_p2_rem;
    for (uint64_t t : T_p2) {
        if (!hit_vals.count(t)) T_p2_rem.push_back(t);
    }
    if (T_p2_rem.empty()) {
        auto vr = santa2026::verify_program(puzzle, r1.prog, true);
        if (!vr.valid || vr.peak_live_regs > R) return false;
        out_prog = std::move(r1.prog);
        out_vr = std::move(vr);
        out_pre_dce_ops = r1.pre_dce_ops;
        out_pinned_trunk = 0;
        return true;
    }

    // Select compact pinned shared trunk (<= 22 distinct values ALREADY in physical registers at end of prog1!)
    struct LiveRegVal {
        uint64_t val;
        int phys_reg;
        double score;
    };
    std::unordered_map<uint64_t, int> distinct_live;
    for (int r = 0; r < R; ++r) {
        if (reg_ok[r] && regs[r] >= 1ULL && regs[r] <= L) {
            distinct_live.emplace(regs[r], r);
        }
    }
    if (distinct_live.empty()) return false;

    std::vector<LiveRegVal> ranked;
    ranked.reserve(distinct_live.size());
    std::array<int, 16> band_seen{};
    for (const auto& kv : distinct_live) {
        uint64_t v = kv.first;
        double sc = 0.0;
        if (v == 1ULL) sc += 1e6;
        if (orig_starts.count(v)) sc += 5e5;
        if (v <= 32ULL) sc += 6000.0;
        int bv = bit_len(v);
        int b = std::clamp((bv - 1) / 4, 0, 15);
        if (band_seen[b] < 2) { sc += 2800.0; ++band_seen[b]; }
        // Bonus if close to a remaining Phase-2 target
        for (uint64_t t : T_p2_rem) {
            uint64_t diff = (t > v) ? (t - v) : (v - t);
            int pdrop = bit_len(t) - bit_len(diff);
            if (pdrop >= 4) sc += static_cast<double>(pdrop) * 180.0;
        }
        ranked.push_back(LiveRegVal{v, kv.second, sc});
    }
    std::sort(ranked.begin(), ranked.end(), [](const LiveRegVal& a, const LiveRegVal& b) {
        return a.score > b.score;
    });

    const int trunk_cap = std::min<int>(22, std::min<int>(R - 12, static_cast<int>(ranked.size())));
    if (trunk_cap <= 0) return false;
    ranked.resize(static_cast<size_t>(trunk_cap));
    out_pinned_trunk = trunk_cap;

    // Phase 2: Solve T_p2_rem starting strictly from the pinned trunk in virtual regs [0 .. trunk_cap - 1]
    santa2026::Puzzle p2 = puzzle;
    p2.starting_values.clear();
    p2.starting_values.reserve(static_cast<size_t>(trunk_cap));
    for (const auto& rv : ranked) p2.starting_values.push_back(static_cast<int64_t>(rv.val));
    p2.targets.clear();
    p2.targets.reserve(T_p2_rem.size());
    for (uint64_t t : T_p2_rem) p2.targets.push_back(static_cast<int64_t>(t));

    double p2_budget = std::max(3.0, time_budget_sec - elapsed() - 0.8);
    FullKPassResult r2 = run_single_fullk_pass(
        p2, engine, cfg, w_epoch, std::min(3, cfg.branch_per_state),
        cfg.alpha_shared, 36, R, cfg.soft_peak_cap,
        interleaved_split ? 1 : 3, p2_budget, local_seed);
    if (!r2.valid) return false;

    // Bijection-remap Phase 2 virtual registers onto physical end-of-Phase-1 registers!
    std::vector<int> perm(static_cast<size_t>(R), -1);
    std::vector<uint8_t> phys_used(static_cast<size_t>(R), 0U);
    for (int s = 0; s < trunk_cap; ++s) {
        perm[s] = ranked[s].phys_reg;
        phys_used[perm[s]] = 1U;
    }
    int next_phys = 0;
    for (int v = trunk_cap; v < R; ++v) {
        while (next_phys < R && phys_used[next_phys]) ++next_phys;
        if (next_phys >= R) return false;
        perm[v] = next_phys;
        phys_used[next_phys] = 1U;
        ++next_phys;
    }

    std::vector<santa2026::Instruction> combined = r1.prog;
    combined.reserve(r1.prog.size() + r2.prog.size());
    for (auto ins : r2.prog) {
        ins.i = perm[ins.i];
        ins.j = perm[ins.j];
        ins.d = perm[ins.d];
        combined.push_back(ins);
    }

    out_pre_dce_ops = static_cast<int>(combined.size());
    auto dce_comb = dce_physical_program(puzzle, combined);
    auto vr = santa2026::verify_program(puzzle, dce_comb, true);
    if (!vr.valid || vr.peak_live_regs > R) {
        vr = santa2026::verify_program(puzzle, combined, true);
        if (!vr.valid || vr.peak_live_regs > R) return false;
        dce_comb = std::move(combined);
    }

    // Optional fast post-stitch cross-phase DAG compaction (keeps dce_comb if not strictly better)
    SsaDag comb_dag;
    if (lift_program_to_dag(puzzle, dce_comb, comb_dag)) {
        comb_dag = run_dce(puzzle, comb_dag);
        std::vector<santa2026::Instruction> s_prog;
        santa2026::VerifyResult s_vr;
        if (schedule_and_verify_dag(puzzle, comb_dag, ++local_seed, false, 2, s_prog, s_vr)) {
            if (s_vr.length < vr.length ||
                (s_vr.length == vr.length && s_vr.peak_live_regs < vr.peak_live_regs)) {
                dce_comb = std::move(s_prog);
                vr = std::move(s_vr);
            }
        }
    }

    if (out_qr_steps) *out_qr_steps = r1.qr_steps + r2.qr_steps;
    if (out_qr_by_cost) for (int ci = 0; ci < 10; ++ci) out_qr_by_cost[ci] = r1.qr_by_cost[ci] + r2.qr_by_cost[ci];
    if (out_qr_by_tier) for (int ti = 0; ti < 27; ++ti) out_qr_by_tier[ti] = r1.qr_by_tier[ti] + r2.qr_by_tier[ti];
    out_prog = std::move(dce_comb);
    out_vr = std::move(vr);
    return true;
}

// ---------------- Main Entry Point: RegBeam-v4 Hybrid Cold + Warm Solver ----------------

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

    auto consider_fullk = [&](const FullKPassResult& pr, const std::string& kind_label) {
        rep.cold_rollouts_evaluated += pr.rollouts_evaluated;
        rep.remat_attempts += pr.remat_attempts;
        rep.remat_successes += pr.remat_successes;
        rep.tail_live_invocations += pr.tail_live_invocations;
        rep.tail_live_pushes_le48 += pr.tail_live_pushes_le48;
        rep.tail_live_pushes_le50 += pr.tail_live_pushes_le50;
        rep.quota_feasible_preserved += pr.quota_feasible_preserved;
        if (!pr.valid) return;
        if (rep.fullk_best_ops == 0 || pr.vr.length < rep.fullk_best_ops) {
            rep.fullk_best_ops = pr.vr.length;
        }
        if (!have_best || pr.vr.length < best_vr.length ||
            (pr.vr.length == best_vr.length && pr.vr.peak_live_regs < best_vr.peak_live_regs)) {
            have_best = true;
            best_vr = pr.vr;
            best_prog = pr.prog;
            best_pre_dce = pr.pre_dce_ops;
            best_evict = EvictionTelemetry{};
            best_evict.max_live_bank = pr.max_k;
            best_joint_used = pr.joint_steps;
            best_batch_used = pr.batch_d2d3_steps;
            best_qsplit_used = pr.qsplit_steps;
            rep.cold_qr_selected_wins = pr.qr_steps;
            for (int ci = 0; ci < 10; ++ci) rep.qr_selected_by_cost[ci] = pr.qr_by_cost[ci];
            for (int ti2 = 0; ti2 < 27; ++ti2) rep.qr_selected_by_tier[ti2] = pr.qr_by_tier[ti2];
            rep.winning_pass_kind = (pr.best_remat.remat_ops_added > 0) ? (kind_label + "_remat") : kind_label;
            rep.lrm_fallback_used = false;
            rep.remat_ops_used_best = pr.best_remat.remat_ops_added;
            rep.remat_peak_before_best = pr.best_remat.peak_before;
            rep.remat_peak_after_best = pr.best_remat.peak_after;
        }
    };

    // =========================================================================
    // RegBeam-v5.1 Cold Portfolio (Sliding-Window Monolithic Full-K Unlock):
    //   Pass 0: fullk_tight_48 (48% budget, gate=48, rescue=52) + Tail-Live K_safe(38) + Quota
    //   Pass 1: fullk_remat    (up to 78% budget, gate=soft_peak_cap=56, rescue=60) + Quota
    //   Pass 2: two_phase      (ONLY as backstop if Pass 0+1 did NOT land monolithic <= 48!)
    //   Pass 3: fullk_tight_48_div (if Pass 0+1 landed & budget remains: diverse tight-48 seed!)
    //   Pass 4: LiveRegMachine emergency backstop ONLY if !have_best!
    // =========================================================================
    {
        // Pass 0: Sliding-Window Tight-48 Monolithic Full-K (48% of cold_time_sec, rescue=52)
        double b0 = std::max(5.0, cfg.cold_time_sec * 0.48);
        int rescue0 = std::min(std::max(R + 4, cfg.soft_peak_cap), R + 4);
        auto r0 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, std::max(4, cfg.beam_states)), cfg.branch_per_state,
            cfg.alpha_shared, 34, R, rescue0, 0, b0, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r0, "fullk_tight_48");
    }

    if (elapsed() < cfg.cold_time_sec * 0.80 || !have_best) {
        // Pass 1: Soft-Cap Remat Full-K (soft_peak_cap = 56, diverse alpha)
        double b1 = std::max(5.0, cfg.cold_time_sec * 0.78 - elapsed());
        int gate1 = std::max(R, cfg.soft_peak_cap);
        auto r1 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, std::max(4, cfg.beam_states)), cfg.branch_per_state,
            std::max(0.25, cfg.alpha_shared - 0.15), 40, gate1, gate1 + 4,
            2, b1, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r1, "fullk_remat");
    }

    if (!have_best && cfg.enable_two_phase_epochs && K_total >= 12) {
        // Pass 2: 2-Phase Batched Target Epochs ONLY as backstop if Pass 0+1 failed to land!
        for (int split_i = 0; split_i < 2; ++split_i) {
            double rem = std::max(10.0, cfg.cold_time_sec * 0.96 - elapsed());
            double eb = (split_i == 0) ? std::max(8.0, rem * 0.52) : std::max(8.0, rem);
            std::vector<santa2026::Instruction> e_prog;
            santa2026::VerifyResult e_vr;
            int e_pre = 0;
            int e_trunk = 0;
            int e_qr = 0;
            uint64_t e_qr_cost[10]{};
            uint64_t e_qr_tier[27]{};
            bool ok = run_two_phase_epoch_cold(
                puzzle, engine, cfg, (split_i == 0), eb, ++sched_seed,
                e_prog, e_vr, e_pre, e_trunk, &e_qr, e_qr_cost, e_qr_tier);
            ++rep.cold_passes_completed;
            if (ok) {
                ++rep.cold_rollouts_evaluated;
                ++rep.epoch2_rollouts_valid;
                if (rep.epoch2_best_ops == 0 || e_vr.length < rep.epoch2_best_ops) {
                    rep.epoch2_best_ops = e_vr.length;
                }
                if (!have_best || e_vr.length < best_vr.length ||
                    (e_vr.length == best_vr.length && e_vr.peak_live_regs < best_vr.peak_live_regs)) {
                    have_best = true;
                    best_vr = e_vr;
                    best_prog = std::move(e_prog);
                    best_pre_dce = e_pre;
                    best_evict = EvictionTelemetry{};
                    best_evict.max_live_bank = e_trunk;
                    best_joint_used = 0;
                    best_batch_used = 0;
                    best_qsplit_used = 0;
                    rep.cold_qr_selected_wins = e_qr;
                    for (int ci = 0; ci < 10; ++ci) rep.qr_selected_by_cost[ci] = e_qr_cost[ci];
                    for (int ti2 = 0; ti2 < 27; ++ti2) rep.qr_selected_by_tier[ti2] = e_qr_tier[ti2];
                    rep.winning_pass_kind = (split_i == 0) ? "two_phase_interleaved" : "two_phase_lowhigh";
                    rep.lrm_fallback_used = false;
                    rep.remat_ops_used_best = 0;
                }
            }
        }
    }

    if (have_best && elapsed() < cfg.cold_time_sec * 0.90) {
        // Pass 3: Extra Sliding-Window Tight-48 Monolithic Diversity Pass if time remains!
        double b3 = std::max(4.0, cfg.cold_time_sec * 0.96 - elapsed());
        int rescue3 = std::min(std::max(R + 4, cfg.soft_peak_cap), R + 4);
        auto r3 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, cfg.beam_states), cfg.branch_per_state,
            std::max(0.20, cfg.alpha_shared - 0.20), 34, R, rescue3,
            1, b3, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r3, "fullk_tight_48_div");
    }

    // Pass 4: Emergency LiveRegMachine backstop ONLY if !have_best (guaranteed 100% feasibility!)
    if (!have_best) {
        const int r_base = std::clamp(cfg.reg_cap, 36, std::min(46, R - 2));
        const double pass_deadline = std::max(elapsed() + 15.0, cfg.cold_time_sec * 1.05);

        EvictionPolicy ev_pol;
        ev_pol.reg_cap = r_base;
        ev_pol.backbone_per_low_band = 2;
        ev_pol.backbone_per_hi_band = 1;
        ev_pol.target_affinity_w = 1.0;
        ev_pol.coupled_target_w = 1.0;

        std::vector<std::vector<BeamState>> beam(static_cast<size_t>(K_total + 1));
        for (int sv = 0; sv < 4; ++sv) {
            BeamState init_st;
            init_st.machine = build_seed_variant(puzzle, sv, all_targets_vec, all_targets_set);
            auto K0 = init_st.machine.export_live_K();
            for (uint64_t t : all_targets_vec) {
                if (!std::binary_search(K0.begin(), K0.end(), t)) init_st.T_rem.push_back(t);
            }
            init_st.est_rem = estimate_remaining_ops(K0, init_st.T_rem);
            int covered = K_total - static_cast<int>(init_st.T_rem.size());
            beam[covered].push_back(std::move(init_st));
        }

        for (int k = 0; k < K_total; ++k) {
            auto& layer = beam[k];
            if (layer.empty()) continue;
            int W_eff = (elapsed() > pass_deadline) ? 1 : 3;
            std::sort(layer.begin(), layer.end(), [](const BeamState& a, const BeamState& b) {
                return (static_cast<double>(a.machine.prog.size()) + a.est_rem) <
                       (static_cast<double>(b.machine.prog.size()) + b.est_rem);
            });
            if (static_cast<int>(layer.size()) > W_eff) layer.resize(static_cast<size_t>(W_eff));

            for (const auto& st : layer) {
                const auto& T_rem = st.T_rem;
                if (T_rem.empty()) continue;
                std::vector<uint64_t> cur_K = st.machine.export_live_K();
                engine.build_index(cur_K, L, true);

                std::vector<CandidateChain> all_cands;
                if (engine.is_d3_active()) {
                    std::vector<std::vector<CandidateChain>> batch_out;
                    engine.run_batch_d2_d3_stream(T_rem, (max_bits >= 55) ? 7 : 6, cfg.stream_range_radius, 2, batch_out);
                    for (auto& b : batch_out) for (auto& ch : b) all_cands.push_back(std::move(ch));
                }
                if (all_cands.empty()) {
                    uint64_t T_fb = T_rem.front();
                    BeamConfig bcfg;
                    bcfg.beam_width = 16384;
                    bcfg.expand_width = 8192;
                    bcfg.max_chains_out = 2;
                    bcfg.enable_large_div_d1_interm = cfg.enable_large_div_d10;
                    bcfg.stop_on_strict_win = true;
                    engine.run_backward_beam(T_fb, 8, bcfg, all_cands);
                    if (all_cands.empty()) {
                        CandidateChain qch;
                        if (build_qsplit_gpu_chain(T_fb, cur_K, L, engine, qch)) all_cands.push_back(std::move(qch));
                        else all_cands.push_back(build_guaranteed_fallback_chain(T_fb, cur_K, L));
                    }
                }
                std::sort(all_cands.begin(), all_cands.end(), [](const CandidateChain& a, const CandidateChain& b) {
                    return a.net_ops < b.net_ops;
                });
                const auto& ch = all_cands.front();
                BeamState next_st = st;
                std::unordered_set<uint64_t> newly_cov{ch.target};
                if (ch.target2 != 0ULL) newly_cov.insert(ch.target2);
                for (const auto& s : ch.steps) if (all_targets_set.count(s.out)) newly_cov.insert(s.out);
                next_st.T_rem.clear();
                for (uint64_t t : T_rem) if (!newly_cov.count(t)) next_st.T_rem.push_back(t);
                if (next_st.machine.emit_chain(ch, next_st.T_rem, all_targets_set, ev_pol) < 0) continue;
                auto next_K = next_st.machine.export_live_K();
                next_st.est_rem = estimate_remaining_ops(next_K, next_st.T_rem);
                int next_cov = K_total - static_cast<int>(next_st.T_rem.size());
                if (next_cov > k && next_cov <= K_total) beam[next_cov].push_back(std::move(next_st));
            }
            layer.clear();
        }

        ++rep.cold_passes_completed;
        for (const auto& fin : beam[K_total]) {
            ++rep.cold_rollouts_evaluated;
            int pre_dce = static_cast<int>(fin.machine.prog.size());
            auto dce_prog = dce_physical_program(puzzle, fin.machine.prog);
            auto vr = santa2026::verify_program(puzzle, dce_prog, true);
            if (!vr.valid || vr.peak_live_regs > R) {
                vr = santa2026::verify_program(puzzle, fin.machine.prog, true);
                if (!vr.valid || vr.peak_live_regs > R) continue;
                dce_prog = fin.machine.prog;
            }
            if (!have_best || vr.length < best_vr.length) {
                have_best = true;
                best_vr = vr;
                best_prog = std::move(dce_prog);
                best_pre_dce = pre_dce;
                best_evict = fin.machine.telemetry;
                rep.winning_pass_kind = "live_reg_fallback";
                rep.lrm_fallback_used = true;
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

    // Exact program-level LargeDiv d>10 telemetry for Arm 1
    count_program_divs(puzzle, rep.arm1_program,
                       rep.arm1_total_divs, rep.arm1_large_divs_d10, rep.arm1_target_large_divs_d10);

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
            rep.warm_attribution,
            cfg.enable_qr_mitm,
            &rep.warm_qr_selected_wins,
            rep.qr_selected_by_cost,
            rep.qr_selected_by_tier);
        rep.arm2a_elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        if (wvr.valid && wvr.peak_live_regs <= R &&
            (wvr.length < rep.arm2a_ops ||
             (wvr.length == rep.arm2a_ops && wvr.peak_live_regs < rep.arm2a_peak))) {
            rep.arm2a_ops = wvr.length;
            rep.arm2a_peak = wvr.peak_live_regs;
            rep.arm2a_program = std::move(wprog);
        }
    }

    count_program_divs(puzzle, rep.arm2a_program,
                       rep.arm2a_total_divs, rep.arm2a_large_divs_d10, rep.arm2a_target_large_divs_d10);

    rep.engine_stats = engine.stats();
    return rep;
}

}  // namespace regbeam_v5_1
