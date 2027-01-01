#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include "regbeam_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "reg_sched.hpp"

namespace regbeam_v5 {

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

// Optionally record verified wide schedules (peak 49..56, shorter than HEAD_LENGTH)
// for downstream register-compaction rescue when WIDE_PATH and HEAD_LENGTH are set.
static reg_sched::ScheduleResult capture_wide(reg_sched::ScheduleResult sr) {
    const char* path = std::getenv("WIDE_PATH");
    const char* head_env = std::getenv("HEAD_LENGTH");
    if (!path || !*path || !head_env || !*head_env) return sr;
    const int head_len = std::atoi(head_env);
    if (head_len <= 0 || !sr.verified || !sr.valid_program ||
        sr.peak_registers < 49 || sr.peak_registers > 56 ||
        sr.program.size() >= static_cast<size_t>(head_len)) {
        return sr;
    }
    const auto text = santa2026::serialize_program(from_sched_prog(sr.program));
    static std::mutex mu;
    static std::unordered_set<std::string> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(text).second) {
        std::ofstream(path, std::ios::app) << text << '\n';
    }
    return sr;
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

    reg_sched::ScheduleResult sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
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
    int qr_steps = 0;
    int overshoot_qr_steps = 0;
    int factor_down_steps = 0;
    int anchor_shift_steps = 0;
    uint64_t qr_by_cost[10]{};
    uint64_t qr_by_tier[27]{};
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

// (DagLiveness & compute_dag_liveness hoisted to public regbeam_v5 API in v5.6)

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

struct DagPressureMetrics {
    int peak = 0;
    int64_t phi = 0;
    int hot_steps = 0;
};

DagPressureMetrics compute_dag_pressure(const SsaDag& dag, const std::vector<int>& topo_order, int R) {
    SsaDag tmp;
    const SsaDag* ref = &dag;
    if (static_cast<int>(topo_order.size()) == static_cast<int>(dag.nodes.size()) - dag.n_starts) {
        if (reorder_dag_by_topo(dag, topo_order, tmp)) ref = &tmp;
    }
    const int N = static_cast<int>(ref->nodes.size());
    const int S = ref->n_starts;
    const int n_ops = std::max(0, N - S);
    DagLiveness dl = compute_dag_liveness(*ref);
    DagPressureMetrics m;

    int live_cnt = 0;
    for (int s = 0; s < S; ++s) {
        if (dl.death[s] >= 0) ++live_cnt;
    }
    m.peak = std::max(S, live_cnt);
    std::vector<int> step_peak(static_cast<size_t>(n_ops), 0);
    for (int t = 0; t < n_ops; ++t) {
        int u = S + t;
        int a = ref->nodes[u].pred_a;
        int b = ref->nodes[u].pred_b;
        int dying = 0;
        if (a >= 0 && dl.death[a] == t) ++dying;
        if (b >= 0 && b != a && dl.death[b] == t) ++dying;
        int need = (dying > 0) ? live_cnt : (live_cnt + 1);
        step_peak[t] = need;
        if (need > m.peak) m.peak = need;
        if (need > R) {
            int64_t ex = static_cast<int64_t>(need - R);
            m.phi += ex * ex;
        }
        live_cnt -= dying;
        if (dl.death[u] > t) ++live_cnt;
    }
    for (int sp : step_peak) {
        if (sp == m.peak) ++m.hot_steps;
    }
    return m;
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
    std::vector<uint64_t>& out_K,
    std::vector<int>* out_remap = nullptr) {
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
    if (out_remap != nullptr) *out_remap = std::move(remap);
}

bool append_chains_to_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& kept_dag,
    const std::vector<const CandidateChain*>& chains,
    SsaDag& out_dag,
    int anchor_node_id = -1) {
    out_dag = kept_dag;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    // Insert each replacement chain right after its latest external operand so the
    // inherited clone-preserving topological order stays register-tight for 0.05ms direct alloc.
    for (const CandidateChain* ch : chains) {
        if (!ch) continue;
        const int N = static_cast<int>(out_dag.nodes.size());
        const int S = out_dag.n_starts;
        std::unordered_map<uint64_t, int> val_to_id;
        val_to_id.reserve(out_dag.nodes.size() * 2 + 64);
        for (int id = 0; id < N; ++id) {
            uint64_t v = out_dag.nodes[id].val;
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

        // Collect new steps with temporary negative indices (-1 - idx) for internal step references
        struct PendingStep {
            Op op;
            int pa;
            int pb;
            uint64_t out;
        };
        std::vector<PendingStep> pending;
        pending.reserve(ch->steps.size());
        int max_ext_pred = S - 1;

        for (const StepOp& st : ch->steps) {
            if (val_to_id.find(st.out) != val_to_id.end()) continue;
            auto ita = val_to_id.find(st.a);
            auto itb = val_to_id.find(st.b);
            if (ita == val_to_id.end() || itb == val_to_id.end()) return false;
            uint64_t check = 0ULL;
            if (!eval_op(st.op, st.a, st.b, L, check) || check != st.out) return false;
            int pa = ita->second;
            int pb = itb->second;
            if (pa >= 0) max_ext_pred = std::max(max_ext_pred, pa);
            if (pb >= 0) max_ext_pred = std::max(max_ext_pred, pb);
            int p_idx = static_cast<int>(pending.size());
            pending.push_back(PendingStep{st.op, pa, pb, st.out});
            val_to_id.emplace(st.out, -1 - p_idx);
        }
        if (val_to_id.find(ch->target) == val_to_id.end()) return false;

        if (!pending.empty()) {
            const int k_new = static_cast<int>(pending.size());
            const int insert_pos = std::clamp(max_ext_pred + 1, S, N);
            SsaDag next_dag;
            next_dag.n_starts = S;
            next_dag.nodes.reserve(static_cast<size_t>(N + k_new));
            for (int u = 0; u < insert_pos; ++u) {
                next_dag.nodes.push_back(out_dag.nodes[u]);
            }
            for (int pi = 0; pi < k_new; ++pi) {
                int pa = (pending[pi].pa < 0) ? (insert_pos + (-1 - pending[pi].pa)) : pending[pi].pa;
                int pb = (pending[pi].pb < 0) ? (insert_pos + (-1 - pending[pi].pb)) : pending[pi].pb;
                next_dag.nodes.push_back(SsaNode{pending[pi].op, pa, pb, pending[pi].out, false});
            }
            for (int u = insert_pos; u < N; ++u) {
                SsaNode nd = out_dag.nodes[u];
                if (!nd.is_start) {
                    if (nd.pred_a >= insert_pos) nd.pred_a += k_new;
                    if (nd.pred_b >= insert_pos) nd.pred_b += k_new;
                }
                next_dag.nodes.push_back(nd);
            }
            out_dag = std::move(next_dag);
        }
    }

    out_dag = run_dce(puzzle, out_dag);
    return true;
}

}  // namespace

// ---------------- Public SSA / Scheduling API ----------------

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

KSafeSet build_k_safe_set(
    const SsaDag& kept_dag,
    const DagLiveness& kept_live,
    int t_ins,
    int R,
    const std::vector<uint8_t>* exclude_nodes) {
    KSafeSet ks;
    const int N = static_cast<int>(kept_dag.nodes.size());
    const int S = kept_dag.n_starts;
    const int n_ops = std::max(0, N - S);
    const int t = std::clamp(t_ins, 0, n_ops);
    const int insert_pos = S + t;

    std::vector<int> suffix_max(static_cast<size_t>(t + 1), 0);
    for (int k = t - 1; k >= 0; --k) {
        int lv = (k < static_cast<int>(kept_live.live_at.size())) ? kept_live.live_at[k] : 0;
        suffix_max[k] = std::max(lv, suffix_max[k + 1]);
    }

    std::unordered_map<uint64_t, bool> val_is_live;
    ks.val_to_node.reserve(static_cast<size_t>(insert_pos) * 2 + 16);
    val_is_live.reserve(static_cast<size_t>(insert_pos) * 2 + 16);

    for (int u = 0; u < insert_pos; ++u) {
        if (exclude_nodes != nullptr && u < static_cast<int>(exclude_nodes->size()) && (*exclude_nodes)[u]) {
            continue;
        }
        const bool is_start = kept_dag.nodes[u].is_start;
        const int du = (u < static_cast<int>(kept_live.death.size())) ? kept_live.death[u] : -1;
        const bool is_live = (du >= t) || (is_start && t == 0);
        bool is_safe_gap = false;
        if (!is_live) {
            int gap_start = std::clamp(std::max(0, du), 0, t);
            if (suffix_max[gap_start] <= R - 2) {
                is_safe_gap = true;
            }
        }
        if (!is_live && !is_safe_gap) continue;

        uint64_t v = kept_dag.nodes[u].val;
        auto it = ks.val_to_node.find(v);
        if (it == ks.val_to_node.end()) {
            ks.val_to_node.emplace(v, u);
            val_is_live.emplace(v, is_live);
            if (is_live) ++ks.live_count;
            else ++ks.safe_gap_count;
        } else {
            bool prev_live = val_is_live[v];
            if ((is_live && !prev_live) || (is_live == prev_live && u > it->second)) {
                if (is_live && !prev_live) {
                    --ks.safe_gap_count;
                    ++ks.live_count;
                }
                it->second = u;
                val_is_live[v] = is_live;
            }
        }
    }

    ks.values.reserve(ks.val_to_node.size());
    for (const auto& kv : ks.val_to_node) ks.values.push_back(kv.first);
    std::sort(ks.values.begin(), ks.values.end());
    return ks;
}

bool append_chain_at_step(
    const santa2026::Puzzle& puzzle,
    const SsaDag& kept_dag,
    const std::vector<const CandidateChain*>& chains,
    int insert_step,
    const std::unordered_map<uint64_t, int>& safe_val_to_node,
    SsaDag& out_dag,
    const std::vector<int>& replace_node_ids) {
    const int N = static_cast<int>(kept_dag.nodes.size());
    const int S = kept_dag.n_starts;
    const int n_ops = std::max(0, N - S);
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    if (insert_step < 0 || insert_step > n_ops) return false;
    const int insert_pos = S + insert_step;

    std::vector<uint8_t> is_replaced(static_cast<size_t>(N), 0U);
    for (size_t ci = 0; ci < replace_node_ids.size() && ci < chains.size(); ++ci) {
        int old_id = replace_node_ids[ci];
        if (old_id < 0) continue;
        if (old_id < S || old_id >= N) return false;
        is_replaced[old_id] = 1U;
    }
    for (size_t ci = 0; ci < replace_node_ids.size() && ci < chains.size(); ++ci) {
        int old_id = replace_node_ids[ci];
        if (old_id < 0) continue;
        for (int w = S; w < N; ++w) {
            if (is_replaced[w]) continue;
            if (kept_dag.nodes[w].pred_a == old_id || kept_dag.nodes[w].pred_b == old_id) {
                if (w < insert_pos) return false;
            }
        }
    }

    SsaDag next_dag;
    next_dag.n_starts = S;
    size_t extra_steps = 0;
    for (const CandidateChain* ch : chains) {
        if (ch) extra_steps += ch->steps.size();
    }
    next_dag.nodes.reserve(static_cast<size_t>(N) + extra_steps);
    std::vector<int> remap(static_cast<size_t>(N), -1);

    for (int u = 0; u < insert_pos; ++u) {
        if (u >= S && is_replaced[u]) continue;
        SsaNode nd = kept_dag.nodes[u];
        if (!nd.is_start) {
            nd.pred_a = (nd.pred_a >= 0 && nd.pred_a < N) ? remap[nd.pred_a] : -1;
            nd.pred_b = (nd.pred_b >= 0 && nd.pred_b < N) ? remap[nd.pred_b] : -1;
            if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        }
        remap[u] = static_cast<int>(next_dag.nodes.size());
        next_dag.nodes.push_back(nd);
    }

    std::unordered_map<uint64_t, int> local_v2id;
    local_v2id.reserve(safe_val_to_node.size() * 2 + extra_steps * 2 + 16);
    for (const auto& kv : safe_val_to_node) {
        int old_u = kv.second;
        if (old_u < 0 || old_u >= insert_pos) continue;
        if (old_u >= S && is_replaced[old_u]) continue;
        int rid = remap[old_u];
        if (rid >= 0) local_v2id.emplace(kv.first, rid);
    }

    for (size_t ci = 0; ci < chains.size(); ++ci) {
        const CandidateChain* ch = chains[ci];
        if (!ch) continue;
        for (const StepOp& st : ch->steps) {
            if (local_v2id.find(st.out) != local_v2id.end()) continue;
            auto ita = local_v2id.find(st.a);
            auto itb = local_v2id.find(st.b);
            if (ita == local_v2id.end() || itb == local_v2id.end()) return false;
            uint64_t chk = 0ULL;
            if (!eval_op(st.op, st.a, st.b, L, chk) || chk != st.out) return false;
            int nid = static_cast<int>(next_dag.nodes.size());
            next_dag.nodes.push_back(SsaNode{st.op, ita->second, itb->second, st.out, false});
            local_v2id.emplace(st.out, nid);
        }
        auto it_t = local_v2id.find(ch->target);
        if (it_t == local_v2id.end()) return false;
        if (ci < replace_node_ids.size() && replace_node_ids[ci] >= S && replace_node_ids[ci] < N) {
            remap[replace_node_ids[ci]] = it_t->second;
        }
    }

    for (int u = insert_pos; u < N; ++u) {
        if (is_replaced[u]) continue;
        SsaNode nd = kept_dag.nodes[u];
        if (!nd.is_start) {
            nd.pred_a = (nd.pred_a >= 0 && nd.pred_a < N) ? remap[nd.pred_a] : -1;
            nd.pred_b = (nd.pred_b >= 0 && nd.pred_b < N) ? remap[nd.pred_b] : -1;
            if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        }
        remap[u] = static_cast<int>(next_dag.nodes.size());
        next_dag.nodes.push_back(nd);
    }

    for (int u = S; u < static_cast<int>(next_dag.nodes.size()); ++u) {
        if (next_dag.nodes[u].pred_a < 0 || next_dag.nodes[u].pred_a >= u ||
            next_dag.nodes[u].pred_b < 0 || next_dag.nodes[u].pred_b >= u) {
            return false;
        }
    }

    out_dag = run_dce(puzzle, next_dag);
    return true;
}

double compute_effective_beam_cost(
    int ops,
    double est_rem,
    int peak_live,
    int R,
    double peak_excess_lambda,
    double soft_pk) {
    double excess_R = std::max(0.0, static_cast<double>(peak_live - R));
    double excess_soft = std::max(0.0, static_cast<double>(peak_live) - soft_pk);
    return static_cast<double>(ops) + est_rem
         + peak_excess_lambda * excess_R
         + 0.25 * excess_soft;
}

bool try_allocate_dag_direct(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int R = puzzle.registers;
    const int n_ops = N - S;
    if (n_ops <= 0 || S > R) return false;

    DagLiveness dl = compute_dag_liveness(dag);
    std::vector<int> node_reg(static_cast<size_t>(N), -1);
    std::vector<uint8_t> reg_used(static_cast<size_t>(R), 0U);
    for (int s = 0; s < S; ++s) {
        node_reg[s] = s;
        if (dl.death[s] >= 0) reg_used[s] = 1U;
    }

    std::vector<santa2026::Instruction> prog;
    prog.reserve(static_cast<size_t>(n_ops));
    for (int t = 0; t < n_ops; ++t) {
        int u = S + t;
        const SsaNode& nd = dag.nodes[u];
        if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        int ra = node_reg[nd.pred_a];
        int rb = node_reg[nd.pred_b];
        if (ra < 0 || rb < 0) return false;

        if (dl.death[nd.pred_a] == t) reg_used[ra] = 0U;
        if (dl.death[nd.pred_b] == t) reg_used[rb] = 0U;

        int d = -1;
        if (!reg_used[ra]) d = ra;
        else if (!reg_used[rb]) d = rb;
        else {
            for (int r = 0; r < R; ++r) {
                if (!reg_used[r]) { d = r; break; }
            }
        }
        if (d < 0) return false;

        prog.push_back(santa2026::Instruction{op_to_char(nd.op), ra, rb, d});
        if (dl.death[u] > t) {
            node_reg[u] = d;
            reg_used[d] = 1U;
        }
    }

    auto vr = santa2026::verify_program(puzzle, prog, true);
    if (!vr.valid || vr.peak_live_regs > R) return false;
    out_prog = std::move(prog);
    out_vr = std::move(vr);
    return true;
}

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
    // 0.05 ms direct linear-scan fast path on the DAG's inherited clone-preserving topological order
    if (try_allocate_dag_direct(puzzle, dag, out_prog, out_vr)) return true;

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

        reg_sched::ScheduleResult sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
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

        reg_sched::ScheduleResult sr = capture_wide(reg_sched::schedule_value_set(spec, vset, opts));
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

// ---------------- v5.4 Phase C: Clone-Elimination (C1) & Live-Only Clone-Cone Resynthesis (C2) ----------------

// ---------------- v5.5 Phase C1 (Fast & Thorough Clone Re-Merge + 2-Clone Pair Merge), C2, and C3 ----------------

namespace {

std::vector<int> compute_excl_clone_cone_helper(
    const SsaDag& dag,
    int root_u,
    const std::vector<std::vector<int>>& consumers,
    const std::unordered_map<uint64_t, std::vector<int>>& val_occ,
    const std::unordered_set<uint64_t>& tset) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    std::vector<uint8_t> in_cone(static_cast<size_t>(N), 0U);
    std::vector<int> rem_cons(static_cast<size_t>(N), 0);
    std::vector<int> cone;
    std::vector<int> q;
    if (root_u < S || root_u >= N) return cone;
    in_cone[root_u] = 1U;
    cone.push_back(root_u);
    q.push_back(root_u);

    auto has_other_copy = [&](int x) -> bool {
        auto it = val_occ.find(dag.nodes[x].val);
        if (it == val_occ.end()) return false;
        for (int id : it->second) {
            if (id != x && !in_cone[id]) return true;
        }
        return false;
    };

    while (!q.empty()) {
        int x = q.back();
        q.pop_back();
        int preds[2] = {dag.nodes[x].pred_a, dag.nodes[x].pred_b};
        for (int pi = 0; pi < 2; ++pi) {
            int p = preds[pi];
            if (pi == 1 && p == preds[0]) continue;
            if (p < S || p >= N || in_cone[p]) continue;
            ++rem_cons[p];
            if (rem_cons[p] == static_cast<int>(consumers[p].size())) {
                if (tset.count(dag.nodes[p].val) && !has_other_copy(p)) continue;
                in_cone[p] = 1U;
                cone.push_back(p);
                q.push_back(p);
            }
        }
    }
    return cone;
}

}  // namespace

int run_fast_phase_c1_sweep(
    const santa2026::Puzzle& puzzle,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    uint64_t& sched_seed,
    double time_limit_sec,
    bool allow_thorough,
    bool allow_pair_merge,
    std::map<std::string, ModuleAttribution>* out_attr,
    int* out_clone_merge_wins,
    int* out_clone_merge_ops) {
    if (time_limit_sec <= 0.01 || !out_vr.valid) return 0;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    SsaDag cur_dag;
    if (!lift_program_to_dag(puzzle, out_prog, cur_dag)) return 0;
    cur_dag = run_dce(puzzle, cur_dag);

    const int init_len = out_vr.length;
    const int R = puzzle.registers;
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    auto try_sched_c1 = [&](const SsaDag& cand_dag,
                            std::vector<santa2026::Instruction>& prog_out,
                            santa2026::VerifyResult& vr_out) -> bool {
        if (try_allocate_dag_direct(puzzle, cand_dag, prog_out, vr_out)) return true;

        reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand_dag);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = R;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = allow_thorough ? 25.0 : 20.0;
        opts.seed = ++sched_seed;
        opts.verify = true;
        opts.check_competition_limits = true;
        auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
        if (sr.feasible && sr.verified) {
            auto prog = from_sched_prog(sr.program);
            auto vr = santa2026::verify_program(puzzle, prog, true);
            if (vr.valid && vr.peak_live_regs <= R) {
                prog_out = std::move(prog);
                vr_out = std::move(vr);
                return true;
            }
        }
        if (allow_thorough) {
            int fast_pk = sr.peak_registers;
            if (fast_pk <= 0) fast_pk = compute_dag_pressure(cand_dag, {}, R).peak;
            if (fast_pk > 0 && fast_pk <= R + 3) {
                opts.mode = reg_sched::Mode::Thorough;
                opts.time_budget_ms = 120.0;
                opts.seed = ++sched_seed;
                auto srt = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
                if (srt.feasible && srt.verified) {
                    auto prog = from_sched_prog(srt.program);
                    auto vr = santa2026::verify_program(puzzle, prog, true);
                    if (vr.valid && vr.peak_live_regs <= R) {
                        prog_out = std::move(prog);
                        vr_out = std::move(vr);
                        return true;
                    }
                }
            }
        }
        return false;
    };

    while (elapsed() < time_limit_sec) {
        const int N = static_cast<int>(cur_dag.nodes.size());
        const int S = cur_dag.n_starts;
        std::unordered_map<uint64_t, std::vector<int>> val_occ;
        val_occ.reserve(static_cast<size_t>(N) * 2 + 16);
        std::vector<std::vector<int>> consumers(static_cast<size_t>(N));
        for (int u = 0; u < N; ++u) {
            val_occ[cur_dag.nodes[u].val].push_back(u);
            if (!cur_dag.nodes[u].is_start) {
                int a = cur_dag.nodes[u].pred_a;
                int b = cur_dag.nodes[u].pred_b;
                if (a >= 0) consumers[a].push_back(u);
                if (b >= 0 && b != a) consumers[b].push_back(u);
            }
        }

        struct MergeCand {
            int u2;
            int u1;
            int cone_sz;
            int span;
        };
        std::vector<MergeCand> mcands;
        for (const auto& kv : val_occ) {
            const auto& occ = kv.second;
            if (occ.size() < 2) continue;
            for (size_t i = 1; i < occ.size(); ++i) {
                int u2 = occ[i];
                if (u2 < S || cur_dag.nodes[u2].is_start) continue;
                auto cone = compute_excl_clone_cone_helper(cur_dag, u2, consumers, val_occ, tset);
                int csz = static_cast<int>(cone.size());
                int u1_prev = occ[i - 1];
                mcands.push_back(MergeCand{u2, u1_prev, csz, u2 - u1_prev});
                if (i >= 2 && occ[0] != u1_prev) {
                    mcands.push_back(MergeCand{u2, occ[0], csz, u2 - occ[0]});
                }
            }
        }
        if (mcands.empty()) break;

        std::sort(mcands.begin(), mcands.end(), [](const MergeCand& a, const MergeCand& b) {
            if (a.cone_sz != b.cone_sz) return a.cone_sz > b.cone_sz;
            return a.span < b.span;
        });

        bool step_improved = false;
        int tried = 0;
        const int max_tries = allow_thorough ? 30 : 28;
        for (const auto& mc : mcands) {
            if (tried >= max_tries || elapsed() >= time_limit_sec) break;
            ++tried;

            SsaDag cand_dag = cur_dag;
            for (int w = mc.u2 + 1; w < N; ++w) {
                if (cand_dag.nodes[w].pred_a == mc.u2) cand_dag.nodes[w].pred_a = mc.u1;
                if (cand_dag.nodes[w].pred_b == mc.u2) cand_dag.nodes[w].pred_b = mc.u1;
            }
            cand_dag = run_dce(puzzle, cand_dag);
            int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
            if (cand_ops >= out_vr.length) continue;

            std::vector<santa2026::Instruction> prog;
            santa2026::VerifyResult vr;
            if (try_sched_c1(cand_dag, prog, vr) && vr.length < out_vr.length) {
                int saved = out_vr.length - vr.length;
                out_vr = vr;
                out_prog = std::move(prog);
                lift_program_to_dag(puzzle, out_prog, cur_dag);
                cur_dag = run_dce(puzzle, cur_dag);
                if (out_attr != nullptr) {
                    (*out_attr)["phase_c1_clone_merge"].wins += 1;
                    (*out_attr)["phase_c1_clone_merge"].ops_saved += saved;
                }
                if (out_clone_merge_wins != nullptr) *out_clone_merge_wins += 1;
                if (out_clone_merge_ops != nullptr) *out_clone_merge_ops += saved;
                step_improved = true;
                break;
            }
        }
        if (step_improved) continue;

        // 2-Clone Pair Merge (Arm 2a Thorough C1 only)
        if (allow_pair_merge && elapsed() < time_limit_sec * 0.92) {
            std::vector<MergeCand> uniq_u2;
            std::unordered_set<int> seen_u2;
            for (const auto& mc : mcands) {
                if (seen_u2.insert(mc.u2).second) {
                    uniq_u2.push_back(mc);
                    if (uniq_u2.size() >= 18) break;
                }
            }
            if (uniq_u2.size() >= 2) {
                std::vector<std::unordered_set<int>> ancs(uniq_u2.size());
                for (size_t i = 0; i < uniq_u2.size(); ++i) {
                    std::vector<std::pair<int, int>> q{{uniq_u2[i].u2, 0}};
                    for (size_t qi = 0; qi < q.size(); ++qi) {
                        int x = q[qi].first;
                        int dep = q[qi].second;
                        if (x < S || dep >= 4) continue;
                        int p[2] = {cur_dag.nodes[x].pred_a, cur_dag.nodes[x].pred_b};
                        for (int k = 0; k < 2; ++k) {
                            if (p[k] >= S && ancs[i].insert(p[k]).second) {
                                q.push_back({p[k], dep + 1});
                            }
                        }
                    }
                }
                struct PairCand {
                    size_t i;
                    size_t j;
                    int score;
                };
                std::vector<PairCand> pcands;
                for (size_t i = 0; i < uniq_u2.size(); ++i) {
                    for (size_t j = i + 1; j < uniq_u2.size(); ++j) {
                        int shared = 0;
                        for (int a : ancs[i]) {
                            if (ancs[j].count(a)) ++shared;
                        }
                        if (ancs[i].count(uniq_u2[j].u2) || ancs[j].count(uniq_u2[i].u2)) shared += 4;
                        bool same_val = (cur_dag.nodes[uniq_u2[i].u2].val == cur_dag.nodes[uniq_u2[j].u2].val);
                        int dist = std::abs(uniq_u2[i].u2 - uniq_u2[j].u2);
                        if (shared == 0 && !same_val && dist > 40) continue;
                        int sc = shared * 20 + (same_val ? 15 : 0) + (uniq_u2[i].cone_sz + uniq_u2[j].cone_sz) * 3 - dist / 10;
                        pcands.push_back(PairCand{i, j, sc});
                    }
                }
                std::sort(pcands.begin(), pcands.end(), [](const PairCand& a, const PairCand& b) {
                    return a.score > b.score;
                });

                int pair_tries = 0;
                for (const auto& pc : pcands) {
                    if (pair_tries >= 14 || elapsed() >= time_limit_sec) break;
                    ++pair_tries;
                    MergeCand ma = uniq_u2[pc.i];
                    MergeCand mb = uniq_u2[pc.j];
                    if (ma.u2 > mb.u2) std::swap(ma, mb);
                    int target_a = ma.u1;
                    int target_b = (mb.u1 == ma.u2) ? ma.u1 : mb.u1;
                    if (target_a >= ma.u2 || target_b >= mb.u2) continue;

                    SsaDag cand_dag = cur_dag;
                    for (int w = ma.u2 + 1; w < N; ++w) {
                        if (cand_dag.nodes[w].pred_a == ma.u2) cand_dag.nodes[w].pred_a = target_a;
                        if (cand_dag.nodes[w].pred_b == ma.u2) cand_dag.nodes[w].pred_b = target_a;
                    }
                    for (int w = mb.u2 + 1; w < N; ++w) {
                        if (cand_dag.nodes[w].pred_a == mb.u2) cand_dag.nodes[w].pred_a = target_b;
                        if (cand_dag.nodes[w].pred_b == mb.u2) cand_dag.nodes[w].pred_b = target_b;
                    }
                    cand_dag = run_dce(puzzle, cand_dag);
                    int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                    if (cand_ops >= out_vr.length) continue;

                    std::vector<santa2026::Instruction> prog;
                    santa2026::VerifyResult vr;
                    if (try_sched_c1(cand_dag, prog, vr) && vr.length < out_vr.length) {
                        int saved = out_vr.length - vr.length;
                        out_vr = vr;
                        out_prog = std::move(prog);
                        lift_program_to_dag(puzzle, out_prog, cur_dag);
                        cur_dag = run_dce(puzzle, cur_dag);
                        if (out_attr != nullptr) {
                            (*out_attr)["phase_c1_pair_merge"].wins += 1;
                            (*out_attr)["phase_c1_pair_merge"].ops_saved += saved;
                        }
                        if (out_clone_merge_wins != nullptr) *out_clone_merge_wins += 1;
                        if (out_clone_merge_ops != nullptr) *out_clone_merge_ops += saved;
                        step_improved = true;
                        break;
                    }
                }
            }
        }

        if (!step_improved) break;
    }

    return std::max(0, init_len - out_vr.length);
}

bool run_phase_c3_peak_shed(
    const santa2026::Puzzle& puzzle,
    SsaDag& cur_dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    uint64_t& sched_seed,
    double thorough_ms,
    std::map<std::string, ModuleAttribution>* out_attr,
    int* out_c3_peak_sheds) {
    const int R = puzzle.registers;
    if (!out_vr.valid || out_vr.peak_live_regs < R) return false;

    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    bool improved = false;

    auto accept_c3 = [&](std::vector<santa2026::Instruction>&& prog,
                         const santa2026::VerifyResult& vr,
                         const char* attr_key) -> bool {
        if (!vr.valid || vr.peak_live_regs > R) return false;
        bool strict_ops = (vr.length < out_vr.length);
        bool peak_drop = (vr.length == out_vr.length && vr.peak_live_regs < out_vr.peak_live_regs);
        if (!strict_ops && !peak_drop) return false;
        int saved = strict_ops ? (out_vr.length - vr.length) : 0;
        bool shed = (vr.peak_live_regs < out_vr.peak_live_regs);
        out_vr = vr;
        out_prog = std::move(prog);
        lift_program_to_dag(puzzle, out_prog, cur_dag);
        cur_dag = run_dce(puzzle, cur_dag);
        if (out_attr != nullptr) {
            (*out_attr)[attr_key].wins += 1;
            (*out_attr)[attr_key].ops_saved += saved;
        }
        if (shed && out_c3_peak_sheds != nullptr) *out_c3_peak_sheds += 1;
        improved = true;
        return true;
    };

    // Step 3a: Exact clone-preserving FixedDag Thorough schedule (NO ValueSet deduplication!)
    {
        reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cur_dag);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = R;
        opts.early_stop_at_target = false;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = thorough_ms;
        opts.seed = ++sched_seed;
        opts.verify = true;
        opts.check_competition_limits = true;
        auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
        if (sr.feasible && sr.verified) {
            auto prog = from_sched_prog(sr.program);
            auto vr = santa2026::verify_program(puzzle, prog, true);
            if (accept_c3(std::move(prog), vr, "phase_c3_fixeddag_thorough") &&
                out_vr.peak_live_regs < R) {
                return true;
            }
        }
    }

    if (out_vr.peak_live_regs < R) return improved;

    auto try_sched_c3_fast = [&](const SsaDag& cand_dag,
                                 bool try_fast_sched,
                                 std::vector<santa2026::Instruction>& p_out,
                                 santa2026::VerifyResult& vr_out) -> bool {
        if (try_allocate_dag_direct(puzzle, cand_dag, p_out, vr_out)) {
            if (vr_out.length < out_vr.length ||
                (vr_out.length == out_vr.length && vr_out.peak_live_regs < out_vr.peak_live_regs)) {
                return true;
            }
        }
        if (!try_fast_sched) return false;
        reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand_dag);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = R;
        opts.early_stop_at_target = false;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 25.0;
        opts.seed = ++sched_seed;
        opts.verify = true;
        opts.check_competition_limits = true;
        auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > R) return false;
        if (vr.length < out_vr.length ||
            (vr.length == out_vr.length && vr.peak_live_regs < out_vr.peak_live_regs)) {
            p_out = std::move(prog);
            vr_out = std::move(vr);
            return true;
        }
        return false;
    };

    // Step 3b-i: Neutral 0-op duplicate consumer rebalancing (redirect w > u2 from u1 -> u2)
    {
        const int N = static_cast<int>(cur_dag.nodes.size());
        std::unordered_map<uint64_t, std::vector<int>> val_occ;
        val_occ.reserve(static_cast<size_t>(N) * 2 + 16);
        for (int u = 0; u < N; ++u) val_occ[cur_dag.nodes[u].val].push_back(u);

        SsaDag rebal = cur_dag;
        int redirected = 0;
        for (const auto& kv : val_occ) {
            const auto& occ = kv.second;
            if (occ.size() < 2) continue;
            for (int w = occ[1] + 1; w < N; ++w) {
                if (rebal.nodes[w].is_start) continue;
                int latest = -1;
                for (int id : occ) {
                    if (id < w) latest = id;
                }
                if (latest < 0) continue;
                for (int id : occ) {
                    if (id == latest || id >= w) continue;
                    if (rebal.nodes[w].pred_a == id) { rebal.nodes[w].pred_a = latest; ++redirected; }
                    if (rebal.nodes[w].pred_b == id) { rebal.nodes[w].pred_b = latest; ++redirected; }
                }
            }
        }
        if (redirected > 0) {
            rebal = run_dce(puzzle, rebal);
            std::vector<santa2026::Instruction> prog;
            santa2026::VerifyResult vr;
            if (try_sched_c3_fast(rebal, true, prog, vr)) {
                if (accept_c3(std::move(prog), vr, "phase_c3_clone_rebalance") &&
                    out_vr.peak_live_regs < R) {
                    return true;
                }
            }
        }
    }

    // Step 3b-ii: Neutral 0-op hotspot-crossing node late-shift (move node u right before first_cons[u])
    {
        const int N = static_cast<int>(cur_dag.nodes.size());
        const int S = cur_dag.n_starts;
        const int n_ops = N - S;
        if (n_ops > 2) {
            DagLiveness dl = compute_dag_liveness(cur_dag);
            int t_first = -1, t_last = -1;
            for (int t = 0; t < n_ops; ++t) {
                if (dl.live_at[t] >= dl.peak) {
                    if (t_first < 0) t_first = t;
                    t_last = t;
                }
            }
            if (t_first >= 0) {
                std::vector<int> first_cons(static_cast<size_t>(N), N);
                for (int w = S; w < N; ++w) {
                    int pa = cur_dag.nodes[w].pred_a;
                    int pb = cur_dag.nodes[w].pred_b;
                    if (pa >= S && w < first_cons[pa]) first_cons[pa] = w;
                    if (pb >= S && w < first_cons[pb]) first_cons[pb] = w;
                }

                struct ShiftCand {
                    int u;
                    int dest;
                    int bonus;
                };
                std::vector<ShiftCand> scands;
                for (int u = S; u < N; ++u) {
                    int fc = first_cons[u];
                    if (fc >= N || fc <= u + 1) continue;
                    int step_u = u - S;
                    int step_fc = fc - S;
                    if (!(step_u <= t_last && step_fc > t_first)) continue;
                    int pa = cur_dag.nodes[u].pred_a;
                    int pb = cur_dag.nodes[u].pred_b;
                    int alive_preds = 0;
                    if (pa >= 0 && dl.death[pa] >= step_fc) ++alive_preds;
                    if (pb >= 0 && dl.death[pb] >= step_fc) ++alive_preds;
                    int span_hot = std::min(step_fc, t_last + 1) - std::max(step_u, t_first);
                    scands.push_back(ShiftCand{u, fc, alive_preds * 100 + span_hot});
                }
                std::sort(scands.begin(), scands.end(), [](const ShiftCand& a, const ShiftCand& b) {
                    return a.bonus > b.bonus;
                });

                int fast_sched_tries = 0;
                for (size_t si = 0; si < std::min<size_t>(scands.size(), 24); ++si) {
                    const auto& sc = scands[si];
                    std::vector<int> topo;
                    topo.reserve(static_cast<size_t>(n_ops));
                    for (int w = S; w < N; ++w) {
                        if (w == sc.u) continue;
                        if (w == sc.dest) topo.push_back(sc.u);
                        topo.push_back(w);
                    }
                    SsaDag shifted;
                    if (!reorder_dag_by_topo(cur_dag, topo, shifted)) continue;
                    DagPressureMetrics pm = compute_dag_pressure(shifted, {}, R);
                    bool do_fast = (fast_sched_tries < 4 && pm.peak <= dl.peak);
                    if (do_fast) ++fast_sched_tries;
                    std::vector<santa2026::Instruction> prog;
                    santa2026::VerifyResult vr;
                    if (try_sched_c3_fast(shifted, do_fast, prog, vr)) {
                        if (accept_c3(std::move(prog), vr, "phase_c3_late_shift") &&
                            out_vr.peak_live_regs < R) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    return improved;
}

bool run_phase_c_clone_consolidation(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    SsaDag& cur_dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    uint64_t& sched_seed,
    double time_limit_sec,
    bool enable_qr_mitm,
    std::map<std::string, ModuleAttribution>& out_attr,
    int* out_clone_merge_wins,
    int* out_clone_merge_ops,
    int* out_clone_resynth_wins,
    int* out_clone_resynth_ops,
    bool run_c1,
    bool run_c2) {
    if (time_limit_sec <= 0.05 || !out_vr.valid) return false;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    auto try_sched_c = [&](const SsaDag& cand_dag,
                           std::vector<santa2026::Instruction>& prog_out,
                           santa2026::VerifyResult& vr_out) -> bool {
        if (try_allocate_dag_direct(puzzle, cand_dag, prog_out, vr_out)) return true;

        reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand_dag);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = R;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 25.0;
        opts.seed = ++sched_seed;
        opts.verify = true;
        opts.check_competition_limits = true;
        auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
        if (sr.feasible && sr.verified) {
            auto prog = from_sched_prog(sr.program);
            auto vr = santa2026::verify_program(puzzle, prog, true);
            if (vr.valid && vr.peak_live_regs <= R) {
                prog_out = std::move(prog);
                vr_out = std::move(vr);
                return true;
            }
        }
        int fast_pk = sr.peak_registers;
        if (fast_pk <= 0) fast_pk = compute_dag_pressure(cand_dag, {}, R).peak;
        if (fast_pk > 0 && fast_pk <= R + 3) {
            opts.mode = reg_sched::Mode::Thorough;
            opts.time_budget_ms = 120.0;
            opts.seed = ++sched_seed;
            auto srt = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
            if (srt.feasible && srt.verified) {
                auto prog = from_sched_prog(srt.program);
                auto vr = santa2026::verify_program(puzzle, prog, true);
                if (vr.valid && vr.peak_live_regs <= R) {
                    prog_out = std::move(prog);
                    vr_out = std::move(vr);
                    return true;
                }
            }
        }
        return false;
    };

    bool any_improved = false;

    if (run_c1) {
        double c1_budget = run_c2 ? (time_limit_sec * 0.50) : time_limit_sec;
        int saved_c1 = run_fast_phase_c1_sweep(
            puzzle, out_prog, out_vr, sched_seed, c1_budget,
            /*allow_thorough=*/true, /*allow_pair_merge=*/true,
            &out_attr, out_clone_merge_wins, out_clone_merge_ops);
        if (saved_c1 > 0) {
            lift_program_to_dag(puzzle, out_prog, cur_dag);
            cur_dag = run_dce(puzzle, cur_dag);
            any_improved = true;
        }
    }

    while (run_c2 && elapsed() < time_limit_sec) {
        const int N = static_cast<int>(cur_dag.nodes.size());
        const int S = cur_dag.n_starts;
        std::unordered_map<uint64_t, std::vector<int>> val_occ;
        val_occ.reserve(static_cast<size_t>(N) * 2 + 16);
        std::vector<std::vector<int>> consumers(static_cast<size_t>(N));
        for (int u = 0; u < N; ++u) {
            val_occ[cur_dag.nodes[u].val].push_back(u);
            if (!cur_dag.nodes[u].is_start) {
                int a = cur_dag.nodes[u].pred_a;
                int b = cur_dag.nodes[u].pred_b;
                if (a >= 0) consumers[a].push_back(u);
                if (b >= 0 && b != a) consumers[b].push_back(u);
            }
        }

        struct ResynthCand {
            int u2;
            std::vector<int> cone;
        };
        std::vector<ResynthCand> rcands;
        std::unordered_set<int> seen_roots;
        for (const auto& kv : val_occ) {
            const auto& occ = kv.second;
            if (occ.size() < 2) continue;
            for (size_t i = 1; i < occ.size(); ++i) {
                int u2 = occ[i];
                if (u2 < S || cur_dag.nodes[u2].is_start) continue;
                auto cone = compute_excl_clone_cone_helper(cur_dag, u2, consumers, val_occ, tset);
                if (static_cast<int>(cone.size()) >= 2) {
                    if (seen_roots.insert(u2).second) {
                        rcands.push_back(ResynthCand{u2, std::move(cone)});
                    }
                } else if (static_cast<int>(cone.size()) == 1) {
                    if (seen_roots.insert(u2).second) {
                        rcands.push_back(ResynthCand{u2, std::move(cone)});
                    }
                    if (consumers[u2].size() == 1) {
                        int w = consumers[u2][0];
                        if (w > u2 && w < N && !cur_dag.nodes[w].is_start && seen_roots.insert(w).second) {
                            auto wcone = compute_excl_clone_cone_helper(cur_dag, w, consumers, val_occ, tset);
                            if (static_cast<int>(wcone.size()) >= 2) {
                                rcands.push_back(ResynthCand{w, std::move(wcone)});
                            }
                        }
                    }
                }
            }
        }
        if (rcands.empty()) break;

        std::sort(rcands.begin(), rcands.end(), [](const ResynthCand& a, const ResynthCand& b) {
            if (a.cone.size() != b.cone.size()) return a.cone.size() > b.cone.size();
            return a.u2 < b.u2;
        });

        bool step_improved = false;
        int tried_clones = 0;
        for (const auto& rc : rcands) {
            if (tried_clones >= 18 || elapsed() >= time_limit_sec) break;
            ++tried_clones;

            const int u2 = rc.u2;
            const int cone_sz = static_cast<int>(rc.cone.size());
            const int step_u2 = u2 - S;
            const uint64_t val_u2 = cur_dag.nodes[u2].val;

            std::vector<uint8_t> in_cone(static_cast<size_t>(N), 0U);
            for (int x : rc.cone) in_cone[x] = 1U;

            std::unordered_map<uint64_t, int> live_val_to_node;
            std::unordered_map<uint64_t, int> live_val_death;
            live_val_to_node.reserve(64);
            std::vector<uint64_t> K_live;
            K_live.reserve(64);

            for (int w = 0; w < u2; ++w) {
                if (in_cone[w]) continue;
                int max_ext_step = -1;
                for (int c : consumers[w]) {
                    if (!in_cone[c]) max_ext_step = std::max(max_ext_step, c - S);
                }
                if (max_ext_step >= step_u2) {
                    uint64_t vw = cur_dag.nodes[w].val;
                    auto it = live_val_to_node.find(vw);
                    if (it == live_val_to_node.end()) {
                        live_val_to_node[vw] = w;
                        live_val_death[vw] = max_ext_step;
                        K_live.push_back(vw);
                    } else if (max_ext_step > live_val_death[vw]) {
                        it->second = w;
                        live_val_death[vw] = max_ext_step;
                    }
                }
            }
            if (K_live.empty()) continue;
            std::sort(K_live.begin(), K_live.end());
            K_live.erase(std::unique(K_live.begin(), K_live.end()), K_live.end());

            auto splice_chain_at_u2 = [&](const CandidateChain& ch, SsaDag& out_cand) -> bool {
                out_cand.n_starts = S;
                out_cand.nodes.clear();
                out_cand.nodes.reserve(static_cast<size_t>(N + ch.steps.size()));
                std::vector<int> remap(static_cast<size_t>(N), -1);

                for (int w = 0; w < u2; ++w) {
                    if (in_cone[w]) continue;
                    SsaNode nd = cur_dag.nodes[w];
                    if (!nd.is_start) {
                        nd.pred_a = remap[nd.pred_a];
                        nd.pred_b = remap[nd.pred_b];
                        if (nd.pred_a < 0 || nd.pred_b < 0) return false;
                    }
                    remap[w] = static_cast<int>(out_cand.nodes.size());
                    out_cand.nodes.push_back(nd);
                }

                std::unordered_map<uint64_t, int> local_v2id;
                local_v2id.reserve(live_val_to_node.size() * 2 + ch.steps.size() * 2 + 16);
                for (const auto& kv : live_val_to_node) {
                    int rid = remap[kv.second];
                    if (rid >= 0) local_v2id.emplace(kv.first, rid);
                }

                for (const StepOp& st : ch.steps) {
                    if (local_v2id.count(st.out)) continue;
                    auto ita = local_v2id.find(st.a);
                    auto itb = local_v2id.find(st.b);
                    if (ita == local_v2id.end() || itb == local_v2id.end()) return false;
                    uint64_t chk = 0ULL;
                    if (!eval_op(st.op, st.a, st.b, L, chk) || chk != st.out) return false;
                    int nid = static_cast<int>(out_cand.nodes.size());
                    out_cand.nodes.push_back(SsaNode{st.op, ita->second, itb->second, st.out, false});
                    local_v2id.emplace(st.out, nid);
                }

                auto it_u2 = local_v2id.find(val_u2);
                if (it_u2 == local_v2id.end()) return false;
                int new_u2_id = it_u2->second;
                remap[u2] = new_u2_id;

                for (int w = u2 + 1; w < N; ++w) {
                    if (in_cone[w]) continue;
                    SsaNode nd = cur_dag.nodes[w];
                    if (!nd.is_start) {
                        nd.pred_a = (nd.pred_a == u2) ? new_u2_id : remap[nd.pred_a];
                        nd.pred_b = (nd.pred_b == u2) ? new_u2_id : remap[nd.pred_b];
                        if (nd.pred_a < 0 || nd.pred_b < 0) return false;
                    }
                    remap[w] = static_cast<int>(out_cand.nodes.size());
                    out_cand.nodes.push_back(nd);
                }

                out_cand = run_dce(puzzle, out_cand);
                return true;
            };

            std::vector<CandidateChain> cands;
            const int cap = std::min(7, cone_sz - 1);

            if (live_val_to_node.count(val_u2)) {
                cands.push_back(CandidateChain{val_u2, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
            } else if (cap >= 1) {
                engine.build_index(K_live, L, true);
                int best_net = cap + 1;

                std::vector<StepOp> dsteps;
                if (engine.resolve_d1(val_u2, dsteps)) {
                    cands.push_back(CandidateChain{val_u2, 0ULL, std::move(dsteps), 1, MOD_BEAM_K_D1, false, false});
                    best_net = 1;
                } else if (cap >= 2 && engine.resolve_d2(val_u2, dsteps)) {
                    CandidateChain ch{val_u2, 0ULL, std::move(dsteps), 0, MOD_BEAM_D2, false, false};
                    int net = 0;
                    if (verify_chain_against_K(ch, K_live, L, net) && net <= cap) {
                        ch.net_ops = net;
                        best_net = std::min(best_net, net);
                        cands.push_back(std::move(ch));
                    }
                } else if (cap >= 3 && engine.is_d3_active() && engine.resolve_d3(val_u2, dsteps)) {
                    CandidateChain ch{val_u2, 0ULL, std::move(dsteps), 0, MOD_BEAM_D3, false, false};
                    int net = 0;
                    if (verify_chain_against_K(ch, K_live, L, net) && net <= cap) {
                        ch.net_ops = net;
                        best_net = std::min(best_net, net);
                        cands.push_back(std::move(ch));
                    }
                }

                if (cap >= 2 && best_net > 1) {
                    BeamConfig bcfg;
                    bcfg.beam_width = 16384;
                    bcfg.expand_width = 8192;
                    bcfg.d1_div_subset = 4096;
                    bcfg.max_chains_out = 6;
                    bcfg.strict_cap_ops = std::min(cap, best_net - 1);
                    bcfg.enable_d1_peel = true;
                    bcfg.enable_exact_div = true;
                    bcfg.enable_large_div_d1_interm = true;
                    bcfg.stop_on_strict_win = false;
                    if (bcfg.strict_cap_ops >= 1) {
                        engine.run_backward_beam(val_u2, bcfg.strict_cap_ops, bcfg, cands);
                        for (const auto& ch : cands) best_net = std::min(best_net, ch.net_ops);
                    }
                }

                if (enable_qr_mitm && cap >= 3 && best_net > 2) {
                    QRConfig qrcfg;
                    qrcfg.max_chains_out = 4;
                    qrcfg.strict_cap_ops = std::min(cap, best_net - 1);
                    qrcfg.max_shift_targets = 8;
                    qrcfg.enable_qr_d1 = true;
                    qrcfg.enable_qr_d2 = (qrcfg.strict_cap_ops >= 4);
                    qrcfg.enable_d1_shifts = false;
                    if (qrcfg.strict_cap_ops >= 3) {
                        engine.run_qr_stream_single(val_u2, qrcfg.strict_cap_ops, qrcfg, cands);
                    }
                }
            }

            if (cands.empty()) continue;
            std::sort(cands.begin(), cands.end(), [](const CandidateChain& a, const CandidateChain& b) {
                return a.net_ops < b.net_ops;
            });

            for (size_t ci = 0; ci < std::min<size_t>(cands.size(), 4); ++ci) {
                const auto& ch = cands[ci];
                if (ch.net_ops >= cone_sz) break;

                SsaDag cand_dag;
                if (!splice_chain_at_u2(ch, cand_dag)) continue;
                int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                if (cand_ops >= out_vr.length) continue;

                std::vector<santa2026::Instruction> prog;
                santa2026::VerifyResult vr;
                if (try_sched_c(cand_dag, prog, vr) && vr.length < out_vr.length) {
                    int saved = out_vr.length - vr.length;
                    out_vr = vr;
                    out_prog = std::move(prog);
                    lift_program_to_dag(puzzle, out_prog, cur_dag);
                    cur_dag = run_dce(puzzle, cur_dag);
                    out_attr["phase_c2_clone_resynth"].wins += 1;
                    out_attr["phase_c2_clone_resynth"].ops_saved += saved;
                    if (out_clone_resynth_wins != nullptr) *out_clone_resynth_wins += 1;
                    if (out_clone_resynth_ops != nullptr) *out_clone_resynth_ops += saved;
                    any_improved = true;
                    step_improved = true;
                    break;
                }
            }
            if (step_improved) break;
        }
        if (!step_improved) break;
    }

    return any_improved;
}


// ---------------- Arm 2a: Post-Cold 15x Faster Clone-Preserving GPU Warm + Phase C ----------------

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
    uint64_t* out_qr_by_tier,
    int* out_neutral_peak_sheds,
    int* out_clone_merge_wins,
    int* out_clone_merge_ops,
    int* out_clone_resynth_wins,
    int* out_clone_resynth_ops,
    int* out_c3_peak_sheds,
    int* out_phaseA_safe_found,
    int* out_phaseA_safe_accepted,
    int* out_phaseA_safe_ops_saved,
    int* out_phaseB_safe_found,
    int* out_phaseB_safe_accepted,
    int* out_phaseB_safe_ops_saved,
    bool enable_overshoot_qr,
    bool enable_anchor_shift) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    out_rounds = 0;
    out_strict_found = 0;
    out_strict_rejected = 0;
    out_attr.clear();
    if (out_neutral_peak_sheds != nullptr) *out_neutral_peak_sheds = 0;
    if (out_clone_merge_wins != nullptr) *out_clone_merge_wins = 0;
    if (out_clone_merge_ops != nullptr) *out_clone_merge_ops = 0;
    if (out_clone_resynth_wins != nullptr) *out_clone_resynth_wins = 0;
    if (out_clone_resynth_ops != nullptr) *out_clone_resynth_ops = 0;
    if (out_c3_peak_sheds != nullptr) *out_c3_peak_sheds = 0;
    if (out_phaseA_safe_found != nullptr) *out_phaseA_safe_found = 0;
    if (out_phaseA_safe_accepted != nullptr) *out_phaseA_safe_accepted = 0;
    if (out_phaseA_safe_ops_saved != nullptr) *out_phaseA_safe_ops_saved = 0;
    if (out_phaseB_safe_found != nullptr) *out_phaseB_safe_found = 0;
    if (out_phaseB_safe_accepted != nullptr) *out_phaseB_safe_accepted = 0;
    if (out_phaseB_safe_ops_saved != nullptr) *out_phaseB_safe_ops_saved = 0;

    out_vr = santa2026::verify_program(puzzle, init_prog, true);
    out_prog = init_prog;
    if (!out_vr.valid) return;

    SsaDag cur_dag;
    if (!lift_program_to_dag(puzzle, init_prog, cur_dag)) return;
    cur_dag = run_dce(puzzle, cur_dag);

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;
    uint64_t sched_seed = seed;
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    // Budget-disciplined clone-preserving warm scheduler:
    //   1) 0.05 ms try_allocate_dag_direct
    //   2) 20 ms reg_sched Fast (FixedDag)
    //   3) ONLY if fast_peak <= R + 3: Thorough 120ms + 160ms w/ recomp (FixedDag)
    //   4) ONLY if spare_recomp >= 1 && fast_peak <= R + 5: remat_compact_dag_to_48(warm_fast_mode=true, <=300ms)
    auto try_schedule_warm_strict = [&](const SsaDag& cand_dag,
                                        int spare_recomp,
                                        std::vector<santa2026::Instruction>& p_out,
                                        santa2026::VerifyResult& vr_out) -> bool {
        if (try_allocate_dag_direct(puzzle, cand_dag, p_out, vr_out)) return true;

        reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand_dag);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = R;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 20.0;
        opts.seed = ++sched_seed;
        opts.verify = true;
        opts.check_competition_limits = true;

        auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
        if (sr.feasible && sr.verified) {
            auto prog = from_sched_prog(sr.program);
            auto vr = santa2026::verify_program(puzzle, prog, true);
            if (vr.valid && vr.peak_live_regs <= R) {
                p_out = std::move(prog);
                vr_out = std::move(vr);
                return true;
            }
        }

        int fast_peak = sr.peak_registers;
        if (fast_peak <= 0) fast_peak = compute_dag_pressure(cand_dag, {}, R).peak;

        if (fast_peak > 0 && fast_peak <= R + 3) {
            opts.mode = reg_sched::Mode::Thorough;
            opts.time_budget_ms = 120.0;
            opts.seed = ++sched_seed;
            auto srt = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
            if (srt.feasible && srt.verified) {
                auto prog = from_sched_prog(srt.program);
                auto vr = santa2026::verify_program(puzzle, prog, true);
                if (vr.valid && vr.peak_live_regs <= R) {
                    p_out = std::move(prog);
                    vr_out = std::move(vr);
                    return true;
                }
            }
            if (srt.peak_registers > 0) fast_peak = std::min(fast_peak, srt.peak_registers);

            if (spare_recomp > 0) {
                opts.max_recomputations = spare_recomp;
                opts.time_budget_ms = 160.0;
                opts.seed = ++sched_seed;
                auto srr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
                if (srr.feasible && srr.verified) {
                    auto prog = from_sched_prog(srr.program);
                    auto vr = santa2026::verify_program(puzzle, prog, true);
                    if (vr.valid && vr.peak_live_regs <= R) {
                        p_out = std::move(prog);
                        vr_out = std::move(vr);
                        return true;
                    }
                }
            }
        }

        if (spare_recomp >= 1 && fast_peak > 0 && fast_peak <= R + 5) {
            RematReport rr;
            std::vector<santa2026::Instruction> rm_prog;
            santa2026::VerifyResult rm_vr;
            // warm_fast_mode=true runs 300ms Stage 4A + immediate 200ms mini-C1 check!
            if (remat_compact_dag_to_48(
                    puzzle, cand_dag, ++sched_seed, spare_recomp + 2,
                    rm_prog, rm_vr, rr,
                    /*allow_stage4b_fallback=*/false,
                    /*stage4a_time_ms=*/300.0,
                    /*warm_fast_mode=*/true) &&
                rm_vr.valid && rm_vr.peak_live_regs <= R && rm_vr.length < out_vr.length) {
                p_out = std::move(rm_prog);
                vr_out = std::move(rm_vr);
                return true;
            }
        }
        return false;
    };

    auto schedule_min_peak_neutral = [&](const SsaDag& cand_dag,
                                         std::vector<santa2026::Instruction>& p_out,
                                         santa2026::VerifyResult& vr_out) -> bool {
        {
            std::vector<santa2026::Instruction> dprog;
            santa2026::VerifyResult dvr;
            if (try_allocate_dag_direct(puzzle, cand_dag, dprog, dvr) &&
                (dvr.length < out_vr.length ||
                 (dvr.length == out_vr.length && dvr.peak_live_regs < out_vr.peak_live_regs))) {
                p_out = std::move(dprog);
                vr_out = std::move(dvr);
                return true;
            }
        }
        reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand_dag);
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = R;
        opts.early_stop_at_target = false;
        opts.allow_cross_recipes = false;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 25.0;
        opts.seed = ++sched_seed;
        opts.verify = true;
        opts.check_competition_limits = true;
        auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
        if (!sr.feasible || !sr.verified) return false;
        auto prog = from_sched_prog(sr.program);
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (!vr.valid || vr.peak_live_regs > R) return false;
        p_out = std::move(prog);
        vr_out = std::move(vr);
        return true;
    };

    for (int round = 0; round < max_rounds && elapsed() < time_budget_sec * 0.96; ++round) {
        bool step1_c1_improved = false;
        bool step2_c2_improved = false;
        bool step3_c3_shed = false;
        bool round_improved = false;
        bool pair_improved = false;
        bool end_c1_improved = false;
        bool round_peak_shed = false;
        ++out_rounds;

        // Step 1 (Phase C1 Clone Re-Merge — Thorough + 2-Clone Pair Merge) FIRST!
        {
            double rem_c1 = time_budget_sec * 0.96 - elapsed();
            if (rem_c1 > 0.25) {
                double c1_budget = std::min(6.0, rem_c1 * 0.25);
                step1_c1_improved = run_phase_c_clone_consolidation(
                    puzzle, engine, cur_dag, out_prog, out_vr, sched_seed,
                    c1_budget, enable_qr_mitm, out_attr,
                    out_clone_merge_wins, out_clone_merge_ops,
                    out_clone_resynth_wins, out_clone_resynth_ops,
                    /*run_c1=*/true, /*run_c2=*/false);
            }
        }

        // Step 2 (Phase C2 Live-Only Clone-Cone GPU Resynthesis: size >= 2 and size == 1 clones)
        {
            double rem_c2 = time_budget_sec * 0.96 - elapsed();
            if (rem_c2 > 0.25) {
                double c2_budget = std::min(8.0, rem_c2 * 0.30);
                step2_c2_improved = run_phase_c_clone_consolidation(
                    puzzle, engine, cur_dag, out_prog, out_vr, sched_seed,
                    c2_budget, enable_qr_mitm, out_attr,
                    out_clone_merge_wins, out_clone_merge_ops,
                    out_clone_resynth_wins, out_clone_resynth_ops,
                    /*run_c1=*/false, /*run_c2=*/true);
            }
        }

        // Step 3 (Phase C3 Peak-Shedding Unlock when peak == R: clone-preserving FixedDag Thorough 350ms + neutral reorder)
        if (out_vr.peak_live_regs >= R && elapsed() < time_budget_sec * 0.94) {
            step3_c3_shed = run_phase_c3_peak_shed(
                puzzle, cur_dag, out_prog, out_vr, sched_seed,
                /*thorough_ms=*/350.0, &out_attr, out_c3_peak_sheds);
        }

        // Fast scheduler for peak-safe K_safe candidates: 0.05ms direct -> 25ms Fast -> (if pk<=R+2) 100ms Thorough
        auto try_schedule_warm_safe = [&](const SsaDag& cand_dag,
                                          std::vector<santa2026::Instruction>& p_out,
                                          santa2026::VerifyResult& vr_out) -> bool {
            if (try_allocate_dag_direct(puzzle, cand_dag, p_out, vr_out)) return true;

            reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand_dag);
            reg_sched::ScheduleOptions opts;
            opts.mode = reg_sched::Mode::Fast;
            opts.target_registers = R;
            opts.early_stop_at_target = true;
            opts.allow_cross_recipes = false;
            opts.prune_dead_nodes = true;
            opts.minimize_peak_strictly = true;
            opts.max_recomputations = 0;
            opts.time_budget_ms = 25.0;
            opts.seed = ++sched_seed;
            opts.verify = true;
            opts.check_competition_limits = true;

            auto sr = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
            if (sr.feasible && sr.verified) {
                auto prog = from_sched_prog(sr.program);
                auto vr = santa2026::verify_program(puzzle, prog, true);
                if (vr.valid && vr.peak_live_regs <= R) {
                    p_out = std::move(prog);
                    vr_out = std::move(vr);
                    return true;
                }
            }
            int fast_pk = sr.peak_registers;
            if (fast_pk <= 0) fast_pk = compute_dag_pressure(cand_dag, {}, R).peak;
            if (fast_pk > 0 && fast_pk <= R + 2) {
                opts.mode = reg_sched::Mode::Thorough;
                opts.time_budget_ms = 100.0;
                opts.seed = ++sched_seed;
                auto srt = capture_wide(reg_sched::schedule_fixed_dag(spec, fd, opts));
                if (srt.feasible && srt.verified) {
                    auto prog = from_sched_prog(srt.program);
                    auto vr = santa2026::verify_program(puzzle, prog, true);
                    if (vr.valid && vr.peak_live_regs <= R) {
                        p_out = std::move(prog);
                        vr_out = std::move(vr);
                        return true;
                    }
                }
            }
            return false;
        };

        auto min_consumer_step_in_dag = [](const SsaDag& d, int node_id) -> int {
            const int N = static_cast<int>(d.nodes.size());
            const int S = d.n_starts;
            int min_step = std::max(0, N - S);
            if (node_id < S || node_id >= N) return min_step;
            for (int w = S; w < N; ++w) {
                if (d.nodes[w].pred_a == node_id || d.nodes[w].pred_b == node_id) {
                    min_step = std::min(min_step, w - S);
                }
            }
            return min_step;
        };

        auto mapped_step_before_node = [](const SsaDag& orig_dag, const std::vector<int>& remap, int orig_node, int n_kept_ops) -> int {
            int cnt = 0;
            const int lim = std::min(orig_node, static_cast<int>(remap.size()));
            for (int u = orig_dag.n_starts; u < lim; ++u) {
                if (remap[u] >= 0) ++cnt;
            }
            return std::clamp(cnt, 0, n_kept_ops);
        };

        auto count_gap_operands = [](const CandidateChain& ch, const KSafeSet& ks, const DagLiveness& dl, int slot_t) -> int {
            std::unordered_set<uint64_t> seen;
            int gap_cnt = 0;
            for (const auto& st : ch.steps) {
                uint64_t ops[2] = {st.a, st.b};
                for (uint64_t v : ops) {
                    if (!seen.insert(v).second) continue;
                    auto it = ks.val_to_node.find(v);
                    if (it != ks.val_to_node.end()) {
                        int u = it->second;
                        if (u >= 0 && u < static_cast<int>(dl.death.size()) && dl.death[u] < slot_t) {
                            ++gap_cnt;
                        }
                    }
                }
            }
            return gap_cnt;
        };

        // Phase A-Safe + Phase A: Single-target GPU rip-out
        //   v5.6 Upgrade 1: When peak >= R, run exact peak-safe K_safe(t_ins) (+ 1 alt low-pressure slot t_low) FIRST!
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
        for (int ti_ord = 0; ti_ord < NT && elapsed() < time_budget_sec * 0.86; ++ti_ord) {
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
            const bool at_peak_cap = (out_vr.peak_live_regs >= R);
            const bool allow_neutral = at_peak_cap;
            const int search_cap = allow_neutral ? std::min(8, ex) : (ex - 1);

            std::vector<uint8_t> rmask(cur_dag.nodes.size(), 0U);
            for (int u : ca.excl_nodes[ti]) rmask[u] = 1U;
            SsaDag kept_dag;
            std::vector<uint64_t> K_kept;
            std::vector<int> kept_remap;
            extract_kept(cur_dag, rmask, kept_dag, K_kept, &kept_remap);
            if (K_kept.empty()) continue;

            // ---- v5.6 Upgrade 1: Phase A-Safe on exact K_safe(kept_dag, t_ins, R) when peak >= R ----
            bool phase_a_safe_won = false;
            if (at_peak_cap) {
                DagLiveness kept_live = compute_dag_liveness(kept_dag);
                const int n_kept_ops = std::max(0, static_cast<int>(kept_dag.nodes.size()) - kept_dag.n_starts);
                int old_t_kept = (ca.target_node[ti] >= 0 && ca.target_node[ti] < static_cast<int>(kept_remap.size()))
                                     ? kept_remap[ca.target_node[ti]]
                                     : -1;
                int max_allowed_step = (old_t_kept >= kept_dag.n_starts)
                                           ? min_consumer_step_in_dag(kept_dag, old_t_kept)
                                           : n_kept_ops;
                int t_ins = std::min(
                    mapped_step_before_node(cur_dag, kept_remap, ca.target_node[ti], n_kept_ops),
                    max_allowed_step);
                std::vector<int> rep_ids;
                if (old_t_kept >= kept_dag.n_starts) rep_ids.push_back(old_t_kept);

                auto run_phase_a_safe_slot = [&](int slot_t, bool is_alt_slot) -> bool {
                    std::vector<uint8_t> excl_mask;
                    if (old_t_kept >= kept_dag.n_starts) {
                        excl_mask.assign(kept_dag.nodes.size(), 0U);
                        excl_mask[old_t_kept] = 1U;
                    }
                    KSafeSet ks = build_k_safe_set(
                        kept_dag, kept_live, slot_t, R,
                        excl_mask.empty() ? nullptr : &excl_mask);
                    if (ks.values.empty()) return false;

                    const int strict_cap = std::min(8, ex - 1);
                    if (strict_cap < 1) return false;

                    std::vector<CandidateChain> scands;
                    if (ks.val_to_node.count(T)) {
                        scands.push_back(CandidateChain{T, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
                    } else {
                        engine.build_index(ks.values, L, false);

                        BeamConfig bcfg;
                        bcfg.beam_width = (ex >= 6) ? 65536 : 32768;
                        bcfg.expand_width = (ex >= 6) ? 32768 : 16384;
                        bcfg.d1_div_subset = 8192;
                        bcfg.max_chains_out = 16;
                        bcfg.strict_cap_ops = strict_cap;
                        bcfg.enable_d1_peel = true;
                        bcfg.enable_exact_div = true;
                        bcfg.enable_large_div_d1_interm = true;
                        bcfg.stop_on_strict_win = false;
                        engine.run_backward_beam(T, strict_cap, bcfg, scands);

                        if (strict_cap >= 3) {
                            int best_found = ex + 1;
                            for (const auto& c : scands) best_found = std::min(best_found, c.net_ops);
                            StreamConfig scfg;
                            scfg.max_shift_targets = (ex >= 7) ? 32 : 20;
                            scfg.max_large_div_k = 16;
                            scfg.max_large_div_d1 = 6;
                            scfg.enable_large_div_d10 = true;
                            scfg.range_radius = 64;
                            scfg.max_chains_out = 16;
                            scfg.strict_cap_ops = strict_cap;
                            scfg.enable_d2_addsub = (strict_cap >= 5 && best_found >= ex - 1);
                            scfg.enable_d2_shift = (strict_cap >= 6 && best_found >= ex - 1);
                            scfg.enable_d2_mulk = (strict_cap >= 5 && best_found >= ex - 1);
                            scfg.enable_7op_mulk = (ex >= 8 && best_found >= ex - 1);
                            scfg.enable_qr_d1 = enable_qr_mitm;
                            scfg.enable_qr_d2 = enable_qr_mitm && (strict_cap >= 4);
                            scfg.enable_qr_d1_shifts = enable_qr_mitm && (strict_cap >= 4);
                            scfg.enable_overshoot_qr = enable_overshoot_qr;
                            scfg.enable_anchor_shift = enable_anchor_shift;
                            if (scfg.enable_d2_addsub || scfg.enable_d2_mulk || scfg.enable_qr_d1 || scfg.enable_qr_d2) {
                                engine.run_full_d2_stream(T, strict_cap, scfg, scands);
                            }
                        }
                    }

                    if (scands.empty()) return false;
                    struct SRC { int idx; int net; int gap; };
                    std::vector<SRC> svec;
                    svec.reserve(scands.size());
                    for (size_t i = 0; i < scands.size(); ++i) {
                        if (scands[i].net_ops < ex) {
                            svec.push_back(SRC{
                                static_cast<int>(i),
                                scands[i].net_ops,
                                count_gap_operands(scands[i], ks, kept_live, slot_t)});
                        }
                    }
                    if (svec.empty()) return false;
                    std::sort(svec.begin(), svec.end(), [](const SRC& a, const SRC& b) {
                        if (a.net != b.net) return a.net < b.net;
                        return a.gap < b.gap;
                    });

                    int tried = 0;
                    for (const auto& sr : svec) {
                        if (tried >= 8) break;
                        ++tried;
                        const auto& ch = scands[sr.idx];
                        SsaDag cand_dag;
                        if (!append_chain_at_step(puzzle, kept_dag, {&ch}, slot_t, ks.val_to_node, cand_dag, rep_ids)) {
                            continue;
                        }
                        int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                        if (cand_ops >= out_vr.length) continue;

                        ++out_strict_found;
                        if (out_phaseA_safe_found != nullptr) *out_phaseA_safe_found += 1;
                        std::vector<santa2026::Instruction> prog;
                        santa2026::VerifyResult vr;
                        bool sched_ok = try_schedule_warm_safe(cand_dag, prog, vr);
                        if (!sched_ok || vr.length >= out_vr.length) {
                            ++out_strict_rejected;
                            continue;
                        }
                        int saved = out_vr.length - vr.length;
                        out_vr = vr;
                        out_prog = std::move(prog);
                        lift_program_to_dag(puzzle, out_prog, cur_dag);
                        cur_dag = run_dce(puzzle, cur_dag);
                        if (out_phaseA_safe_accepted != nullptr) *out_phaseA_safe_accepted += 1;
                        if (out_phaseA_safe_ops_saved != nullptr) *out_phaseA_safe_ops_saved += saved;
                        std::string mkey = std::string(is_alt_slot ? "phaseA_safe_tlow_" : "phaseA_safe_")
                                         + source_module_name(ch.source);
                        out_attr[mkey].wins += 1;
                        out_attr[mkey].ops_saved += saved;
                        record_qr_win(ch);
                        round_improved = true;
                        need_refresh = true;
                        return true;
                    }
                    return false;
                };

                phase_a_safe_won = run_phase_a_safe_slot(t_ins, false);
                if (!phase_a_safe_won && elapsed() < time_budget_sec * 0.86) {
                    int lo = std::max(0, t_ins - 40);
                    int hi = std::min(max_allowed_step, t_ins + 40);
                    int best_t_low = -1;
                    int best_live = R;
                    int best_dist = 1000000;
                    for (int t = lo; t <= hi; ++t) {
                        if (t == t_ins) continue;
                        int lv = (t < n_kept_ops) ? kept_live.live_at[t] : 0;
                        if (lv > R - 3) continue;
                        int dist = std::abs(t - t_ins);
                        if (lv < best_live || (lv == best_live && dist < best_dist)) {
                            best_live = lv;
                            best_dist = dist;
                            best_t_low = t;
                        }
                    }
                    if (best_t_low >= 0) {
                        phase_a_safe_won = run_phase_a_safe_slot(best_t_low, true);
                    }
                }
            }
            if (phase_a_safe_won) continue;

            // ---- Secondary pass: Standard K_kept Phase A (capped at 4 strict tries when peak == R) ----
            engine.build_index(K_kept, L, false);

            std::vector<CandidateChain> cands;
            BeamConfig bcfg;
            bcfg.beam_width = (ex >= 6) ? 65536 : 32768;
            bcfg.expand_width = (ex >= 6) ? 32768 : 16384;
            bcfg.d1_div_subset = 8192;
            bcfg.max_chains_out = allow_neutral ? 24 : 16;
            bcfg.strict_cap_ops = search_cap;
            bcfg.enable_d1_peel = true;
            bcfg.enable_exact_div = true;
            bcfg.enable_large_div_d1_interm = true;
            bcfg.stop_on_strict_win = false;
            engine.run_backward_beam(T, search_cap, bcfg, cands);

            if (search_cap >= 3) {
                int best_found = ex + 1;
                for (const auto& c : cands) best_found = std::min(best_found, c.net_ops);
                StreamConfig scfg;
                scfg.max_shift_targets = (ex >= 7) ? 32 : 20;
                scfg.max_large_div_k = 16;
                scfg.max_large_div_d1 = 6;
                scfg.enable_large_div_d10 = true;
                scfg.range_radius = 64;
                scfg.max_chains_out = 16;
                scfg.strict_cap_ops = search_cap;
                scfg.enable_d2_addsub = (search_cap >= 5 && best_found >= ex - 1);
                scfg.enable_d2_shift = (search_cap >= 6 && best_found >= ex - 1);
                scfg.enable_d2_mulk = (search_cap >= 5 && best_found >= ex - 1);
                scfg.enable_7op_mulk = (ex >= 8 && best_found >= ex - 1);
                scfg.enable_qr_d1 = enable_qr_mitm;
                scfg.enable_qr_d2 = enable_qr_mitm && (search_cap >= 4);
                scfg.enable_qr_d1_shifts = enable_qr_mitm && (search_cap >= 4);
                scfg.enable_overshoot_qr = enable_overshoot_qr;
                scfg.enable_anchor_shift = enable_anchor_shift;
                if (scfg.enable_d2_addsub || scfg.enable_d2_mulk || scfg.enable_qr_d1 || scfg.enable_qr_d2) {
                    engine.run_full_d2_stream(T, search_cap, scfg, cands);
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

            const int max_tried_strict = at_peak_cap ? 4 : 8;
            int tried_strict = 0;
            int tried_neutral = 0;
            for (const auto& rc : rvec) {
                const auto& ch = cands[rc.idx];
                if (ch.net_ops > ex) break;
                if (ch.net_ops == ex && !allow_neutral) break;

                if (ch.net_ops < ex) {
                    if (tried_strict >= max_tried_strict) continue;
                    ++tried_strict;

                    SsaDag cand_dag;
                    if (!append_chains_to_dag(puzzle, kept_dag, {&ch}, cand_dag, ca.target_node[ti])) continue;
                    int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                    if (cand_ops > out_vr.length) continue;
                    if (cand_ops == out_vr.length && !allow_neutral) continue;

                    if (cand_ops < out_vr.length) {
                        ++out_strict_found;
                        int spare_recomp = std::min(6, std::max(0, out_vr.length - cand_ops - 1));
                        std::vector<santa2026::Instruction> prog;
                        santa2026::VerifyResult vr;
                        bool sched_ok = try_schedule_warm_strict(cand_dag, spare_recomp, prog, vr);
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
                    } else if (allow_neutral && tried_neutral < 4) {
                        ++tried_neutral;
                        std::vector<santa2026::Instruction> prog;
                        santa2026::VerifyResult vr;
                        if (schedule_min_peak_neutral(cand_dag, prog, vr) &&
                            vr.length == out_vr.length && vr.peak_live_regs < out_vr.peak_live_regs) {
                            out_vr = vr;
                            out_prog = std::move(prog);
                            lift_program_to_dag(puzzle, out_prog, cur_dag);
                            cur_dag = run_dce(puzzle, cur_dag);
                            out_attr["neutral_peak_shed_phaseA"].wins += 1;
                            if (out_neutral_peak_sheds != nullptr) *out_neutral_peak_sheds += 1;
                            round_peak_shed = true;
                            need_refresh = true;
                            break;
                        }
                    }
                } else {
                    // Neutral candidate (ch.net_ops == ex) on pk == R: accept iff strictly lower peak!
                    if (tried_neutral >= 4) break;
                    ++tried_neutral;
                    SsaDag cand_dag;
                    if (!append_chains_to_dag(puzzle, kept_dag, {&ch}, cand_dag, ca.target_node[ti])) continue;
                    int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                    if (cand_ops > out_vr.length) continue;

                    std::vector<santa2026::Instruction> prog;
                    santa2026::VerifyResult vr;
                    if (schedule_min_peak_neutral(cand_dag, prog, vr) &&
                        (vr.length < out_vr.length ||
                         (vr.length == out_vr.length && vr.peak_live_regs < out_vr.peak_live_regs))) {
                        if (vr.length < out_vr.length) {
                            int saved = out_vr.length - vr.length;
                            out_attr[source_module_name(ch.source)].wins += 1;
                            out_attr[source_module_name(ch.source)].ops_saved += saved;
                            record_qr_win(ch);
                            round_improved = true;
                        } else {
                            out_attr["neutral_peak_shed_phaseA"].wins += 1;
                            if (out_neutral_peak_sheds != nullptr) *out_neutral_peak_sheds += 1;
                            round_peak_shed = true;
                        }
                        out_vr = vr;
                        out_prog = std::move(prog);
                        lift_program_to_dag(puzzle, out_prog, cur_dag);
                        cur_dag = run_dce(puzzle, cur_dag);
                        need_refresh = true;
                        break;
                    }
                }
            }
        }

        // Phase B-Safe + Phase B: 2-target pair rip-out (skipped when Phase A already improved)
        if (!round_improved && elapsed() < time_budget_sec * 0.93) {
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
            struct PC { int ti; int tj; int sh; int jx; int dist; std::vector<int> r2; };

            // ---- v5.6 Upgrade 2: Phase B-Safe on K_safe(max(t_i, t_j)) for nearby & high-excl pairs ----
            if (out_vr.peak_live_regs >= R) {
                std::vector<PC> nearby_pairs;
                std::vector<PC> high_pairs;
                for (int a = 0; a < NT2; ++a) {
                    if (ca.excl_cost[a] < 2 || ca.target_node[a] < cur_dag.n_starts) continue;
                    for (int b = a + 1; b < NT2; ++b) {
                        if (ca.excl_cost[b] < 2 || ca.target_node[b] < cur_dag.n_starts) continue;
                        auto pit = pnodes.find({a, b});
                        std::vector<int> r2;
                        if (pit != pnodes.end()) r2 = pit->second;
                        int sh = static_cast<int>(r2.size());
                        int jx = ca.excl_cost[a] + ca.excl_cost[b] + sh;
                        if (jx < 4) continue;
                        int dist = std::abs(ca.target_node[a] - ca.target_node[b]);
                        if (dist <= 45) {
                            nearby_pairs.push_back(PC{a, b, sh, jx, dist, std::move(r2)});
                        } else if (sh > 0 || jx >= 10) {
                            high_pairs.push_back(PC{a, b, sh, jx, dist, std::move(r2)});
                        }
                    }
                }
                std::sort(nearby_pairs.begin(), nearby_pairs.end(), [](const PC& x, const PC& y) {
                    int sx = x.jx + 2 * x.sh;
                    int sy = y.jx + 2 * y.sh;
                    if (sx != sy) return sx > sy;
                    return x.dist < y.dist;
                });
                std::sort(high_pairs.begin(), high_pairs.end(), [](const PC& x, const PC& y) {
                    int sx = x.jx + 2 * x.sh;
                    int sy = y.jx + 2 * y.sh;
                    if (sx != sy) return sx > sy;
                    return x.dist < y.dist;
                });

                std::vector<PC> safe_pairs;
                safe_pairs.reserve(16);
                for (size_t i = 0; i < std::min<size_t>(nearby_pairs.size(), 12); ++i) {
                    safe_pairs.push_back(nearby_pairs[i]);
                }
                for (size_t i = 0; i < std::min<size_t>(high_pairs.size(), 4); ++i) {
                    safe_pairs.push_back(high_pairs[i]);
                }

                int cross_checks = 0;
                for (const auto& pc : safe_pairs) {
                    if (pair_improved || elapsed() >= time_budget_sec * 0.93) break;
                    std::vector<uint8_t> rmask(cur_dag.nodes.size(), 0U);
                    for (int u : ca.excl_nodes[pc.ti]) rmask[u] = 1U;
                    for (int u : ca.excl_nodes[pc.tj]) rmask[u] = 1U;
                    for (int u : pc.r2) rmask[u] = 1U;

                    SsaDag kept_dag;
                    std::vector<uint64_t> K_pair_full;
                    std::vector<int> pair_remap;
                    extract_kept(cur_dag, rmask, kept_dag, K_pair_full, &pair_remap);
                    if (K_pair_full.empty()) continue;

                    DagLiveness kept_live = compute_dag_liveness(kept_dag);
                    const int n_kept_ops = std::max(0, static_cast<int>(kept_dag.nodes.size()) - kept_dag.n_starts);
                    int ti_kept = (ca.target_node[pc.ti] >= 0 && ca.target_node[pc.ti] < static_cast<int>(pair_remap.size()))
                                      ? pair_remap[ca.target_node[pc.ti]]
                                      : -1;
                    int tj_kept = (ca.target_node[pc.tj] >= 0 && ca.target_node[pc.tj] < static_cast<int>(pair_remap.size()))
                                      ? pair_remap[ca.target_node[pc.tj]]
                                      : -1;
                    int max_step = n_kept_ops;
                    if (ti_kept >= kept_dag.n_starts) max_step = std::min(max_step, min_consumer_step_in_dag(kept_dag, ti_kept));
                    if (tj_kept >= kept_dag.n_starts) max_step = std::min(max_step, min_consumer_step_in_dag(kept_dag, tj_kept));

                    int t_ins_i = mapped_step_before_node(cur_dag, pair_remap, ca.target_node[pc.ti], n_kept_ops);
                    int t_ins_j = mapped_step_before_node(cur_dag, pair_remap, ca.target_node[pc.tj], n_kept_ops);
                    int t_ins = std::clamp(std::max(t_ins_i, t_ins_j), 0, max_step);

                    std::vector<uint8_t> excl_mask;
                    if (ti_kept >= kept_dag.n_starts || tj_kept >= kept_dag.n_starts) {
                        excl_mask.assign(kept_dag.nodes.size(), 0U);
                        if (ti_kept >= kept_dag.n_starts) excl_mask[ti_kept] = 1U;
                        if (tj_kept >= kept_dag.n_starts) excl_mask[tj_kept] = 1U;
                    }
                    KSafeSet ks = build_k_safe_set(
                        kept_dag, kept_live, t_ins, R,
                        excl_mask.empty() ? nullptr : &excl_mask);

                    uint64_t Ta = ca.unique_targets[pc.ti];
                    uint64_t Tb = ca.unique_targets[pc.tj];
                    int tried_safe_pair = 0;

                    if (!ks.values.empty()) {
                        for (int ord = 0; ord < 2 && !pair_improved && tried_safe_pair < 6 && elapsed() < time_budget_sec * 0.93; ++ord) {
                            uint64_t T1 = (ord == 0) ? Ta : Tb;
                            uint64_t T2 = (ord == 0) ? Tb : Ta;
                            std::vector<int> rep_ids;
                            if (ti_kept >= kept_dag.n_starts || tj_kept >= kept_dag.n_starts) {
                                rep_ids = (ord == 0) ? std::vector<int>{ti_kept, tj_kept} : std::vector<int>{tj_kept, ti_kept};
                            }

                            int budget1 = std::min(8, pc.jx - 1);
                            if (budget1 < 1) continue;
                            std::vector<CandidateChain> c1;
                            if (ks.val_to_node.count(T1)) {
                                c1.push_back(CandidateChain{T1, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
                            } else {
                                engine.build_index(ks.values, L, false);
                                BeamConfig bcfg;
                                bcfg.beam_width = 32768;
                                bcfg.expand_width = 16384;
                                bcfg.max_chains_out = 4;
                                bcfg.strict_cap_ops = budget1;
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
                            }
                            if (c1.empty()) continue;
                            std::sort(c1.begin(), c1.end(), [](const CandidateChain& a, const CandidateChain& b) {
                                return a.net_ops < b.net_ops;
                            });

                            for (size_t ci = 0; ci < std::min<size_t>(c1.size(), 4) && !pair_improved && tried_safe_pair < 6; ++ci) {
                                int rem_b = pc.jx - c1[ci].net_ops - 1;
                                if (rem_b < 0) continue;
                                std::vector<uint64_t> K_mid = ks.values;
                                bool t2_in_mid = ks.val_to_node.count(T2) > 0;
                                for (const auto& st : c1[ci].steps) {
                                    K_mid.push_back(st.out);
                                    if (st.out == T2) t2_in_mid = true;
                                }
                                std::sort(K_mid.begin(), K_mid.end());
                                K_mid.erase(std::unique(K_mid.begin(), K_mid.end()), K_mid.end());

                                std::vector<CandidateChain> c2;
                                if (t2_in_mid) {
                                    c2.push_back(CandidateChain{T2, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
                                } else {
                                    int budget2 = std::min(8, rem_b);
                                    if (budget2 < 1) continue;
                                    engine.build_index(K_mid, L, false);
                                    BeamConfig bcfg;
                                    bcfg.beam_width = 32768;
                                    bcfg.expand_width = 16384;
                                    bcfg.max_chains_out = 4;
                                    bcfg.strict_cap_ops = budget2;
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
                                }
                                if (c2.empty()) continue;
                                std::sort(c2.begin(), c2.end(), [](const CandidateChain& a, const CandidateChain& b) {
                                    return a.net_ops < b.net_ops;
                                });

                                for (size_t cj = 0; cj < std::min<size_t>(c2.size(), 4) && tried_safe_pair < 6; ++cj) {
                                    if (c1[ci].net_ops + c2[cj].net_ops >= pc.jx) break;
                                    SsaDag cand_dag;
                                    if (!append_chain_at_step(puzzle, kept_dag, {&c1[ci], &c2[cj]}, t_ins, ks.val_to_node, cand_dag, rep_ids)) {
                                        continue;
                                    }
                                    int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                                    if (cand_ops >= out_vr.length) continue;

                                    ++tried_safe_pair;
                                    ++out_strict_found;
                                    if (out_phaseB_safe_found != nullptr) *out_phaseB_safe_found += 1;
                                    std::vector<santa2026::Instruction> prog;
                                    santa2026::VerifyResult vr;
                                    bool sched_ok = try_schedule_warm_safe(cand_dag, prog, vr);
                                    if (!sched_ok || vr.length >= out_vr.length) {
                                        ++out_strict_rejected;
                                        continue;
                                    }
                                    int saved = out_vr.length - vr.length;
                                    out_vr = vr;
                                    out_prog = std::move(prog);
                                    lift_program_to_dag(puzzle, out_prog, cur_dag);
                                    cur_dag = run_dce(puzzle, cur_dag);
                                    if (out_phaseB_safe_accepted != nullptr) *out_phaseB_safe_accepted += 1;
                                    if (out_phaseB_safe_ops_saved != nullptr) *out_phaseB_safe_ops_saved += saved;
                                    const char* key = (c1[ci].is_qr || c2[cj].is_qr)
                                                          ? "phaseB_safe_pair_ripout_qr"
                                                          : "phaseB_safe_pair_ripout";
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

                    // Cross-target peak-safe check: synthesize T_ripped from K_safe + T_anchor right after T_anchor!
                    if (!pair_improved && pc.dist <= 45 && cross_checks < 10 && elapsed() < time_budget_sec * 0.93) {
                        ++cross_checks;
                        int pair_t[2] = {pc.ti, pc.tj};
                        for (int dir = 0; dir < 2 && !pair_improved && elapsed() < time_budget_sec * 0.93; ++dir) {
                            int ripped = pair_t[dir];
                            int anchor_t = pair_t[1 - dir];
                            int ex_r = ca.excl_cost[ripped];
                            if (ex_r < 2) continue;
                            uint64_t T_r = ca.unique_targets[ripped];
                            uint64_t T_a = ca.unique_targets[anchor_t];

                            std::vector<uint8_t> rmask1(cur_dag.nodes.size(), 0U);
                            for (int u : ca.excl_nodes[ripped]) rmask1[u] = 1U;
                            SsaDag kept1;
                            std::vector<uint64_t> K1_unused;
                            std::vector<int> rmap1;
                            extract_kept(cur_dag, rmask1, kept1, K1_unused, &rmap1);
                            int anchor_node_k = (ca.target_node[anchor_t] >= 0 && ca.target_node[anchor_t] < static_cast<int>(rmap1.size()))
                                                    ? rmap1[ca.target_node[anchor_t]]
                                                    : -1;
                            if (anchor_node_k < kept1.n_starts) continue;

                            const int n_k1_ops = std::max(0, static_cast<int>(kept1.nodes.size()) - kept1.n_starts);
                            int t_cross = (anchor_node_k - kept1.n_starts) + 1;
                            if (t_cross < 1 || t_cross > n_k1_ops) continue;
                            int old_r_k = (ca.target_node[ripped] >= 0 && ca.target_node[ripped] < static_cast<int>(rmap1.size()))
                                              ? rmap1[ca.target_node[ripped]]
                                              : -1;
                            if (old_r_k >= kept1.n_starts && t_cross > min_consumer_step_in_dag(kept1, old_r_k)) continue;
                            int orig_t_r = mapped_step_before_node(cur_dag, rmap1, ca.target_node[ripped], n_k1_ops);
                            if (t_cross == orig_t_r) continue;

                            DagLiveness k1_live = compute_dag_liveness(kept1);
                            std::vector<uint8_t> excl1;
                            if (old_r_k >= kept1.n_starts) {
                                excl1.assign(kept1.nodes.size(), 0U);
                                excl1[old_r_k] = 1U;
                            }
                            KSafeSet ks_x = build_k_safe_set(
                                kept1, k1_live, t_cross, R,
                                excl1.empty() ? nullptr : &excl1);
                            // T_anchor was just produced at t_cross - 1; holding it 1 step is safe if live_at[t_cross - 1] <= R - 1
                            if (k1_live.live_at[t_cross - 1] <= R - 1 && !ks_x.val_to_node.count(T_a)) {
                                ks_x.val_to_node.emplace(T_a, anchor_node_k);
                                ks_x.values.push_back(T_a);
                                std::sort(ks_x.values.begin(), ks_x.values.end());
                            }
                            if (ks_x.values.empty() || !ks_x.val_to_node.count(T_a)) continue;

                            int cap_x = std::min(7, ex_r - 1);
                            std::vector<CandidateChain> xcands;
                            if (ks_x.val_to_node.count(T_r)) {
                                xcands.push_back(CandidateChain{T_r, 0ULL, {}, 0, MOD_BEAM_K_D1, false, false});
                            } else {
                                engine.build_index(ks_x.values, L, false);
                                BeamConfig bcfg;
                                bcfg.beam_width = 16384;
                                bcfg.expand_width = 8192;
                                bcfg.d1_div_subset = 4096;
                                bcfg.max_chains_out = 8;
                                bcfg.strict_cap_ops = cap_x;
                                engine.run_backward_beam(T_r, cap_x, bcfg, xcands);
                                if (enable_qr_mitm && cap_x >= 3) {
                                    QRConfig qrcfg;
                                    qrcfg.max_chains_out = 4;
                                    qrcfg.strict_cap_ops = cap_x;
                                    qrcfg.max_shift_targets = 8;
                                    qrcfg.enable_qr_d1 = true;
                                    qrcfg.enable_qr_d2 = (cap_x >= 4);
                                    qrcfg.enable_d1_shifts = false;
                                    engine.run_qr_stream_single(T_r, cap_x, qrcfg, xcands);
                                }
                            }
                            if (xcands.empty()) continue;
                            std::sort(xcands.begin(), xcands.end(), [](const CandidateChain& a, const CandidateChain& b) {
                                return a.net_ops < b.net_ops;
                            });
                            std::vector<int> rep1;
                            if (old_r_k >= kept1.n_starts) rep1.push_back(old_r_k);
                            for (size_t xi = 0; xi < std::min<size_t>(xcands.size(), 4); ++xi) {
                                if (xcands[xi].net_ops >= ex_r) break;
                                SsaDag cand_dag;
                                if (!append_chain_at_step(puzzle, kept1, {&xcands[xi]}, t_cross, ks_x.val_to_node, cand_dag, rep1)) {
                                    continue;
                                }
                                int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                                if (cand_ops >= out_vr.length) continue;

                                ++out_strict_found;
                                if (out_phaseB_safe_found != nullptr) *out_phaseB_safe_found += 1;
                                std::vector<santa2026::Instruction> prog;
                                santa2026::VerifyResult vr;
                                bool sched_ok = try_schedule_warm_safe(cand_dag, prog, vr);
                                if (!sched_ok || vr.length >= out_vr.length) {
                                    ++out_strict_rejected;
                                    continue;
                                }
                                int saved = out_vr.length - vr.length;
                                out_vr = vr;
                                out_prog = std::move(prog);
                                lift_program_to_dag(puzzle, out_prog, cur_dag);
                                cur_dag = run_dce(puzzle, cur_dag);
                                if (out_phaseB_safe_accepted != nullptr) *out_phaseB_safe_accepted += 1;
                                if (out_phaseB_safe_ops_saved != nullptr) *out_phaseB_safe_ops_saved += saved;
                                out_attr["phaseB_safe_cross_target"].wins += 1;
                                out_attr["phaseB_safe_cross_target"].ops_saved += saved;
                                record_qr_win(xcands[xi]);
                                pair_improved = true;
                                break;
                            }
                        }
                    }
                }
            }

            // ---- Secondary pass: Standard K_pair Phase B on shared-node pairs ----
            if (!pair_improved && elapsed() < time_budget_sec * 0.93) {
                std::vector<PC> pairs;
                for (auto& kv : pnodes) {
                    int a = kv.first.first, b = kv.first.second;
                    int sh = static_cast<int>(kv.second.size());
                    int jx = ca.excl_cost[a] + ca.excl_cost[b] + sh;
                    int dist = std::abs(ca.target_node[a] - ca.target_node[b]);
                    if (jx >= 4) pairs.push_back(PC{a, b, sh, jx, dist, std::move(kv.second)});
                }
                std::sort(pairs.begin(), pairs.end(), [](const PC& x, const PC& y) {
                    if (x.sh != y.sh) return x.sh > y.sh;
                    return x.jx > y.jx;
                });

                const int max_b_attempts = (out_vr.peak_live_regs >= R) ? 8 : 20;
                const int max_b_tried = (out_vr.peak_live_regs >= R) ? 3 : 6;
                int attempts = 0;
                for (const auto& pc : pairs) {
                    if (attempts >= max_b_attempts || elapsed() >= time_budget_sec * 0.93) break;
                    ++attempts;
                    const bool allow_neutral_b = (out_vr.peak_live_regs >= R);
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
                    int tried_strict_pair = 0;
                    for (int ord = 0; ord < 2 && !pair_improved && tried_strict_pair < max_b_tried && elapsed() < time_budget_sec * 0.93; ++ord) {
                        uint64_t T1 = (ord == 0) ? Ta : Tb;
                        uint64_t T2 = (ord == 0) ? Tb : Ta;
                        engine.build_index(K_pair, L, false);

                        int budget1 = std::min(8, allow_neutral_b ? pc.jx : (pc.jx - 1));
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

                        for (size_t ci = 0; ci < std::min<size_t>(c1.size(), 4) && !pair_improved && tried_strict_pair < max_b_tried; ++ci) {
                            int rem_b = pc.jx - c1[ci].net_ops - (allow_neutral_b ? 0 : 1);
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
                            for (size_t cj = 0; cj < std::min<size_t>(c2.size(), 4) && tried_strict_pair < max_b_tried; ++cj) {
                                int sum_ops = c1[ci].net_ops + c2[cj].net_ops;
                                if (sum_ops > pc.jx || (sum_ops == pc.jx && !allow_neutral_b)) break;
                                SsaDag cand_dag;
                                if (!append_chains_to_dag(puzzle, kept_dag, {&c1[ci], &c2[cj]}, cand_dag)) continue;
                                int cand_ops = static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts;
                                if (cand_ops > out_vr.length) continue;
                                if (cand_ops == out_vr.length && !allow_neutral_b) continue;

                                std::vector<santa2026::Instruction> prog;
                                santa2026::VerifyResult vr;
                                bool sched_ok = false;
                                if (cand_ops < out_vr.length) {
                                    ++tried_strict_pair;
                                    ++out_strict_found;
                                    int spare = std::min(6, std::max(0, out_vr.length - cand_ops - 1));
                                    sched_ok = try_schedule_warm_strict(cand_dag, spare, prog, vr);
                                    if (!sched_ok) ++out_strict_rejected;
                                } else {
                                    sched_ok = schedule_min_peak_neutral(cand_dag, prog, vr);
                                }
                                if (sched_ok &&
                                    (vr.length < out_vr.length ||
                                     (vr.length == out_vr.length && vr.peak_live_regs < out_vr.peak_live_regs))) {
                                    if (vr.length < out_vr.length) {
                                        int saved = out_vr.length - vr.length;
                                        const char* key = (c1[ci].is_qr || c2[cj].is_qr)
                                                        ? "pair_ripout_qr"
                                                        : source_module_name(MOD_PAIR_RIPOUT);
                                        out_attr[key].wins += 1;
                                        out_attr[key].ops_saved += saved;
                                        if (c1[ci].is_qr) record_qr_win(c1[ci]);
                                        if (c2[cj].is_qr) record_qr_win(c2[cj]);
                                        pair_improved = true;
                                    } else {
                                        out_attr["neutral_peak_shed_phaseB"].wins += 1;
                                        if (out_neutral_peak_sheds != nullptr) *out_neutral_peak_sheds += 1;
                                        round_peak_shed = true;
                                    }
                                    out_vr = vr;
                                    out_prog = std::move(prog);
                                    lift_program_to_dag(puzzle, out_prog, cur_dag);
                                    cur_dag = run_dce(puzzle, cur_dag);
                                    break;
                                }
                            }
                        }
                    }
                    if (pair_improved) break;
                }
            }
        }

        // Step 5: End-of-Round Phase C1 sweep whenever Phase A/B made any edit!
        if (round_improved || pair_improved || round_peak_shed) {
            double rem_for_c = time_budget_sec * 0.98 - elapsed();
            if (rem_for_c > 0.20) {
                double c_budget = std::min(4.0, rem_for_c);
                end_c1_improved = run_phase_c_clone_consolidation(
                    puzzle, engine, cur_dag, out_prog, out_vr, sched_seed,
                    c_budget, enable_qr_mitm, out_attr,
                    out_clone_merge_wins, out_clone_merge_ops,
                    out_clone_resynth_wins, out_clone_resynth_ops,
                    /*run_c1=*/true, /*run_c2=*/false);
            }
        }

        if (!step1_c1_improved && !step2_c2_improved && !step3_c3_shed &&
            !round_improved && !pair_improved && !end_c1_improved && !round_peak_shed) {
            break;
        }
    }
}

// ---------------- v4 Upgrade 2A: Selective Cheap-Core Rematerialization ----------------

namespace {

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

// ---------------- v5.2 Stage 4A (Any-Depth Cone Splitter) & Stage 4B (Physical Target-Cone Re-Emitter) ----------------

namespace {

bool build_any_depth_cone_remat_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& in_dag,
    int target_u,
    int t_late,
    const std::vector<int>& cone_nodes,
    const std::unordered_map<uint64_t, int>& live_val_to_node,
    int unit_fallback_node,
    SsaDag& out_dag) {
    const int N = static_cast<int>(in_dag.nodes.size());
    const int S = in_dag.n_starts;
    const int insert_node_pos = S + t_late;
    if (insert_node_pos < S || insert_node_pos >= N || cone_nodes.empty()) return false;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    std::vector<int> remap(static_cast<size_t>(N), -1);
    out_dag.n_starts = S;
    out_dag.nodes.clear();
    out_dag.nodes.reserve(static_cast<size_t>(N) + cone_nodes.size() + 2);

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

    // Clone cone_nodes in ascending ID order (guaranteed topological!)
    std::unordered_map<int, int> clone_map;
    clone_map.reserve(cone_nodes.size() * 2 + 8);
    for (int orig : cone_nodes) {
        if (orig < S || orig >= insert_node_pos) return false;
        const SsaNode& nd = in_dag.nodes[orig];

        // Zero-dependency unit remat (val == 1 -> w / w)
        if (nd.val == 1ULL && unit_fallback_node >= 0 && remap[unit_fallback_node] >= 0) {
            int rw = remap[unit_fallback_node];
            uint64_t chk = 0ULL;
            if (eval_op(OP_DIV, out_dag.nodes[rw].val, out_dag.nodes[rw].val, L, chk) && chk == 1ULL) {
                int cid = static_cast<int>(out_dag.nodes.size());
                out_dag.nodes.push_back(SsaNode{OP_DIV, rw, rw, 1ULL, false});
                clone_map[orig] = cid;
                continue;
            }
        }

        auto resolve_pred = [&](int p) -> int {
            if (p < 0) return -1;
            auto itc = clone_map.find(p);
            if (itc != clone_map.end()) return itc->second;
            if (p != target_u) {
                auto itl = live_val_to_node.find(in_dag.nodes[p].val);
                if (itl != live_val_to_node.end() && itl->second < insert_node_pos && remap[itl->second] >= 0) {
                    return remap[itl->second];
                }
            }
            if (in_dag.nodes[p].is_start && remap[p] >= 0) return remap[p];
            return -1;
        };

        int ra = resolve_pred(nd.pred_a);
        int rb = resolve_pred(nd.pred_b);
        if (ra < 0 || rb < 0) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(nd.op, out_dag.nodes[ra].val, out_dag.nodes[rb].val, L, chk) || chk != nd.val) {
            return false;
        }
        int cid = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(SsaNode{nd.op, ra, rb, nd.val, false});
        clone_map[orig] = cid;
    }

    if (clone_map.find(target_u) == clone_map.end()) return false;

    // Emit nodes >= insert_node_pos, rewiring every late read of any cloned cone node to its fresh clone!
    for (int id = insert_node_pos; id < N; ++id) {
        SsaNode nd = in_dag.nodes[id];
        if (!nd.is_start) {
            auto ita = clone_map.find(nd.pred_a);
            auto itb = clone_map.find(nd.pred_b);
            nd.pred_a = (ita != clone_map.end()) ? ita->second : remap[nd.pred_a];
            nd.pred_b = (itb != clone_map.end()) ? itb->second : remap[nd.pred_b];
            if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        }
        remap[id] = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(nd);
    }

    out_dag = run_dce(puzzle, out_dag);
    return true;
}

// (compute_dag_pressure & try_allocate_dag_direct hoisted above schedule_and_verify_dag in v5.4)

// v5.3 Stage 4B: Hard-Capped (remat_ops <= 60) 2-Epoch Cut on the Monolithic DAG `clean`.
// Partitions targets in topological cur_order into E1 (first half) and E2 (second half),
// emits E1 with <= 20 greedy max-coverage shared hubs pinned at the epoch boundary via a
// 1-register sequential barrier, then emits only the missing E2 nodes + E2 targets.
// Strictly REJECTS any result with vr.length > base_ops + max_s4b_remat_ops (60)!
bool stage4b_two_epoch_monolithic_cut(
    const santa2026::Puzzle& puzzle,
    const SsaDag& clean,
    const std::vector<int>& cur_order,
    uint64_t seed,
    int max_s4b_remat_ops,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr) {
    SsaDag ord_dag = clean;
    if (static_cast<int>(cur_order.size()) == static_cast<int>(clean.nodes.size()) - clean.n_starts) {
        SsaDag tmp;
        if (reorder_dag_by_topo(clean, cur_order, tmp)) {
            ord_dag = std::move(tmp);
        }
    }

    const int N = static_cast<int>(ord_dag.nodes.size());
    const int S = ord_dag.n_starts;
    const int base_ops = N - S;
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    if (N <= S || R <= 8 || max_s4b_remat_ops < 0) return false;

    std::unordered_set<uint64_t> target_vals;
    for (int64_t t : puzzle.targets) target_vals.insert(static_cast<uint64_t>(t));

    // Unique target nodes ordered strictly by topological position in ord_dag
    std::vector<int> target_nodes;
    std::unordered_set<uint64_t> seen_tval;
    for (int u = 0; u < N; ++u) {
        uint64_t v = ord_dag.nodes[u].val;
        if (target_vals.count(v) && seen_tval.insert(v).second) {
            target_nodes.push_back(u);
        }
    }
    const int NT = static_cast<int>(target_nodes.size());
    if (NT < 4) return false;

    // Candidate split points centered at exact half (16 / 16 for NT == 32)
    std::vector<int> splits;
    for (int cand : {NT / 2, NT / 2 - 2, NT / 2 + 2}) {
        if (cand >= 2 && cand <= NT - 2) {
            if (std::find(splits.begin(), splits.end(), cand) == splits.end()) {
                splits.push_back(cand);
            }
        }
    }
    if (splits.empty()) splits.push_back(NT / 2);

    std::vector<int> pin_caps;
    for (int cap : {std::min(20, R - 14), std::min(14, R - 14)}) {
        if (cap >= S && std::find(pin_caps.begin(), pin_caps.end(), cap) == pin_caps.end()) {
            pin_caps.push_back(cap);
        }
    }
    if (pin_caps.empty()) pin_caps.push_back(std::min(20, std::max(S, R - 12)));

    auto mark_ancestors = [&](const std::vector<int>& roots, std::vector<uint8_t>& vis) {
        vis.assign(static_cast<size_t>(N), 0U);
        std::vector<int> st;
        st.reserve(static_cast<size_t>(N));
        for (int r : roots) {
            if (r >= 0 && r < N && !vis[r]) {
                vis[r] = 1U;
                st.push_back(r);
            }
        }
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (ord_dag.nodes[u].is_start) continue;
            int a = ord_dag.nodes[u].pred_a;
            int b = ord_dag.nodes[u].pred_b;
            if (a >= 0 && !vis[a]) { vis[a] = 1U; st.push_back(a); }
            if (b >= 0 && !vis[b]) { vis[b] = 1U; st.push_back(b); }
        }
    };

    bool have_best = false;
    std::vector<santa2026::Instruction> best_prog;
    santa2026::VerifyResult best_vr{};
    uint64_t local_seed = seed + 31337ULL;

    for (int split_idx : splits) {
        std::vector<int> e1_targets(target_nodes.begin(), target_nodes.begin() + split_idx);
        std::vector<int> e2_targets(target_nodes.begin() + split_idx, target_nodes.end());

        std::vector<uint8_t> in_e1, in_e2;
        mark_ancestors(e1_targets, in_e1);
        mark_ancestors(e2_targets, in_e2);

        // Keep all start nodes needed by E2 pinned so E2 can always recompute from starts
        std::vector<int> e2_needed_starts;
        for (int s = 0; s < S; ++s) {
            if (in_e2[s]) e2_needed_starts.push_back(s);
        }

        std::vector<int> shared_nonstart;
        for (int u = S; u < N; ++u) {
            if (in_e1[u] && in_e2[u]) shared_nonstart.push_back(u);
        }

        int e1_nonstart_cnt = 0;
        for (int u = S; u < N; ++u) {
            if (in_e1[u]) ++e1_nonstart_cnt;
        }

        auto count_e2_missing = [&](const std::vector<uint8_t>& pinned_mask, int extra_pin, std::vector<uint8_t>* out_need) -> int {
            std::vector<uint8_t> need(static_cast<size_t>(N), 0U);
            std::vector<int> st;
            st.reserve(static_cast<size_t>(N));
            for (int tn : e2_targets) {
                if (pinned_mask[tn] || tn == extra_pin) continue;
                if (!need[tn]) {
                    need[tn] = 1U;
                    st.push_back(tn);
                }
            }
            int cnt = 0;
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                if (ord_dag.nodes[u].is_start) continue;
                ++cnt;
                int a = ord_dag.nodes[u].pred_a;
                int b = ord_dag.nodes[u].pred_b;
                if (a >= 0 && !pinned_mask[a] && a != extra_pin && !need[a]) {
                    need[a] = 1U;
                    st.push_back(a);
                }
                if (b >= 0 && !pinned_mask[b] && b != extra_pin && !need[b]) {
                    need[b] = 1U;
                    st.push_back(b);
                }
            }
            if (out_need != nullptr) *out_need = std::move(need);
            return cnt;
        };

        for (int k_pin : pin_caps) {
            if (k_pin < static_cast<int>(e2_needed_starts.size())) continue;

            // Greedy max-marginal-coverage selection of <= k_pin shared boundary hubs
            std::vector<uint8_t> pinned(static_cast<size_t>(N), 0U);
            std::unordered_set<uint64_t> pinned_vals;
            int n_pinned = 0;
            for (int s : e2_needed_starts) {
                if (pinned_vals.insert(ord_dag.nodes[s].val).second) {
                    pinned[s] = 1U;
                    ++n_pinned;
                }
            }
            while (n_pinned < k_pin) {
                std::vector<uint8_t> cur_need;
                int cur_miss = count_e2_missing(pinned, -1, &cur_need);
                int best_u = -1;
                int best_saved = 0;
                for (int u : shared_nonstart) {
                    if (pinned[u] || !cur_need[u]) continue;
                    if (pinned_vals.count(ord_dag.nodes[u].val)) continue;
                    int next_miss = count_e2_missing(pinned, u, nullptr);
                    int saved = cur_miss - next_miss;
                    if (saved > best_saved) {
                        best_saved = saved;
                        best_u = u;
                    }
                }
                if (best_u < 0 || best_saved <= 0) break;
                pinned[best_u] = 1U;
                pinned_vals.insert(ord_dag.nodes[best_u].val);
                ++n_pinned;
            }

            // Quick lower-bound reject if even ideal pinning overflows hard cap
            int est_e2_miss = count_e2_missing(pinned, -1, nullptr);
            if (e1_nonstart_cnt + est_e2_miss > base_ops + max_s4b_remat_ops + 12) continue;

            // Build E1 sub-DAG (starts 0..S-1 + all in_e1 non-start nodes in ascending order)
            SsaDag e1_dag;
            e1_dag.n_starts = S;
            std::vector<int> orig_to_e1(static_cast<size_t>(N), -1);
            for (int s = 0; s < S; ++s) {
                orig_to_e1[s] = s;
                e1_dag.nodes.push_back(ord_dag.nodes[s]);
            }
            for (int u = S; u < N; ++u) {
                if (!in_e1[u]) continue;
                SsaNode nd = ord_dag.nodes[u];
                nd.pred_a = orig_to_e1[nd.pred_a];
                nd.pred_b = orig_to_e1[nd.pred_b];
                if (nd.pred_a < 0 || nd.pred_b < 0) continue;
                orig_to_e1[u] = static_cast<int>(e1_dag.nodes.size());
                e1_dag.nodes.push_back(nd);
            }
            const int M_real = static_cast<int>(e1_dag.nodes.size());
            if (M_real <= S) continue;

            std::vector<int> e1_t_ids;
            std::vector<uint64_t> e1_t_vals;
            for (int tn : e1_targets) {
                int id1 = orig_to_e1[tn];
                if (id1 >= 0) {
                    e1_t_vals.push_back(e1_dag.nodes[id1].val);
                    if (id1 >= S) e1_t_ids.push_back(id1);
                }
            }
            if (e1_t_ids.empty()) continue;

            std::vector<int> pin_e1_ids;
            for (int u = 0; u < N; ++u) {
                if (pinned[u] && orig_to_e1[u] >= 0) {
                    pin_e1_ids.push_back(orig_to_e1[u]);
                }
            }

            // Construct FixedDag directly with 1-register sequential E1-target barrier + pin sinks
            // (all barrier nodes have any_defined_unit = false so reg_sched strictly enforces deps!)
            reg_sched::FixedDag fd1;
            fd1.num_nodes = M_real;
            fd1.values.resize(static_cast<size_t>(M_real));
            fd1.is_start.assign(static_cast<size_t>(M_real), false);
            fd1.is_target.assign(static_cast<size_t>(M_real), false);
            fd1.pred_a.assign(static_cast<size_t>(M_real), -1);
            fd1.pred_b.assign(static_cast<size_t>(M_real), -1);
            fd1.op.assign(static_cast<size_t>(M_real), reg_sched::Op::Add);
            fd1.any_defined_unit.assign(static_cast<size_t>(M_real), false);
            fd1.start_node_ids.resize(static_cast<size_t>(S));

            std::unordered_set<uint64_t> e1_tset(e1_t_vals.begin(), e1_t_vals.end());
            for (int i = 0; i < M_real; ++i) {
                const auto& nd = e1_dag.nodes[i];
                fd1.values[i] = nd.val;
                fd1.is_start[i] = nd.is_start;
                fd1.is_target[i] = (e1_tset.count(nd.val) > 0);
                if (nd.is_start) {
                    fd1.start_node_ids[i] = i;
                } else {
                    fd1.pred_a[i] = nd.pred_a;
                    fd1.pred_b[i] = nd.pred_b;
                    fd1.op[i] = to_sched_op(nd.op);
                    if (nd.op == OP_DIV && nd.pred_a == nd.pred_b && nd.val == 1ULL) {
                        fd1.any_defined_unit[i] = true;
                    }
                }
            }

            auto add_fd1_node = [&](uint64_t val, reg_sched::Op op, int pa, int pb, bool is_tgt) -> int {
                int nid = fd1.num_nodes++;
                fd1.values.push_back(val);
                fd1.is_start.push_back(false);
                fd1.is_target.push_back(is_tgt);
                fd1.pred_a.push_back(pa);
                fd1.pred_b.push_back(pb);
                fd1.op.push_back(op);
                fd1.any_defined_unit.push_back(false);
                return nid;
            };

            // Sequential 1-register barrier over all E1 non-start targets: u_k == 1
            int u_prev = add_fd1_node(1ULL, reg_sched::Op::Div, e1_t_ids[0], e1_t_ids[0], false);
            for (size_t k = 1; k < e1_t_ids.size(); ++k) {
                int tk = e1_t_ids[k];
                int bk = add_fd1_node(e1_dag.nodes[tk].val, reg_sched::Op::Div, tk, u_prev, false);
                u_prev = add_fd1_node(1ULL, reg_sched::Op::Div, bk, bk, false);
            }
            int e1_done = u_prev;

            // Pin sinks: p_id / e1_done == p_id, forcing every p_id to stay live until AFTER e1_done!
            if (pin_e1_ids.empty()) {
                fd1.is_target[e1_done] = true;
            } else {
                for (int pid : pin_e1_ids) {
                    add_fd1_node(e1_dag.nodes[pid].val, reg_sched::Op::Div, pid, e1_done, true);
                }
            }

            reg_sched::PuzzleSpec spec1 = to_sched_spec(puzzle);
            spec1.targets = e1_t_vals;

            reg_sched::ScheduleOptions o1;
            o1.mode = reg_sched::Mode::Fast;
            o1.target_registers = R;
            o1.early_stop_at_target = true;
            o1.allow_cross_recipes = false;
            o1.prune_dead_nodes = false;
            o1.minimize_peak_strictly = true;
            o1.max_recomputations = 0;
            o1.time_budget_ms = 60.0;
            o1.seed = ++local_seed;
            o1.verify = true;
            o1.check_competition_limits = true;

            auto sr1 = capture_wide(reg_sched::schedule_fixed_dag(spec1, fd1, o1));
            if (!sr1.feasible || !sr1.verified) {
                o1.mode = reg_sched::Mode::Thorough;
                o1.time_budget_ms = 320.0;
                o1.seed = ++local_seed;
                sr1 = capture_wide(reg_sched::schedule_fixed_dag(spec1, fd1, o1));
            }
            if (!sr1.feasible || !sr1.verified || sr1.topo_order.size() != sr1.program.size()) continue;

            // Strip dummy barrier ops (keep strictly real E1 instructions < M_real)
            std::vector<santa2026::Instruction> prog1;
            prog1.reserve(static_cast<size_t>(M_real - S));
            for (size_t idx = 0; idx < sr1.program.size(); ++idx) {
                if (sr1.topo_order[idx] < M_real) {
                    const auto& si = sr1.program[idx];
                    prog1.push_back(santa2026::Instruction{
                        reg_sched::op_to_char(si.op),
                        static_cast<int>(si.i),
                        static_cast<int>(si.j),
                        static_cast<int>(si.d)});
                }
            }

            // Simulate prog1 on R physical registers to collect exact resident registers at end of E1
            std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
            std::vector<uint8_t> reg_ok(static_cast<size_t>(R), 0U);
            std::unordered_set<uint64_t> hit_vals;
            for (size_t s = 0; s < puzzle.starting_values.size() && s < static_cast<size_t>(R); ++s) {
                regs[s] = static_cast<uint64_t>(puzzle.starting_values[s]);
                reg_ok[s] = 1U;
                hit_vals.insert(regs[s]);
            }
            bool sim_ok = true;
            for (const auto& ins : prog1) {
                if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) {
                    sim_ok = false; break;
                }
                if (!reg_ok[ins.i] || !reg_ok[ins.j]) {
                    sim_ok = false; break;
                }
                uint64_t out = 0ULL;
                if (!eval_op(char_to_op(ins.op), regs[ins.i], regs[ins.j], L, out)) {
                    sim_ok = false; break;
                }
                regs[ins.d] = out;
                reg_ok[ins.d] = 1U;
                hit_vals.insert(out);
            }
            if (!sim_ok) continue;

            std::unordered_map<uint64_t, int> res_val_to_reg;
            res_val_to_reg.reserve(static_cast<size_t>(R * 2));
            for (int r = 0; r < R; ++r) {
                if (reg_ok[r] && regs[r] >= 1ULL && regs[r] <= L) {
                    res_val_to_reg.emplace(regs[r], r);
                }
            }

            // Collect E2 targets not already produced during E1
            std::vector<int> e2_rem_targets;
            for (int tn : e2_targets) {
                if (!hit_vals.count(ord_dag.nodes[tn].val)) {
                    e2_rem_targets.push_back(tn);
                }
            }
            if (e2_rem_targets.empty()) {
                auto dce_p = dce_physical_program(puzzle, prog1);
                auto vr = santa2026::verify_program(puzzle, dce_p, true);
                if (vr.valid && vr.peak_live_regs <= R && vr.length <= base_ops + max_s4b_remat_ops) {
                    if (!have_best || vr.length < best_vr.length ||
                        (vr.length == best_vr.length && vr.peak_live_regs < best_vr.peak_live_regs)) {
                        have_best = true;
                        best_prog = std::move(dce_p);
                        best_vr = vr;
                    }
                }
                continue;
            }

            // Reverse BFS on ord_dag from e2_rem_targets stopping at ANY resident physical register!
            std::vector<uint8_t> e2_vis(static_cast<size_t>(N), 0U);
            std::vector<int> st = e2_rem_targets;
            for (int tn : e2_rem_targets) e2_vis[tn] = 1U;
            std::vector<int> e2_missing;
            std::vector<uint64_t> e2_boundary_vals;
            std::unordered_set<uint64_t> e2_boundary_set;
            bool e2_start_lost = false;

            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                uint64_t uv = ord_dag.nodes[u].val;
                if (res_val_to_reg.count(uv)) {
                    if (e2_boundary_set.insert(uv).second) e2_boundary_vals.push_back(uv);
                    continue;
                }
                if (ord_dag.nodes[u].is_start) {
                    e2_start_lost = true;
                    break;
                }
                e2_missing.push_back(u);
                int a = ord_dag.nodes[u].pred_a;
                int b = ord_dag.nodes[u].pred_b;
                if (a >= 0 && !e2_vis[a]) { e2_vis[a] = 1U; st.push_back(a); }
                if (b >= 0 && !e2_vis[b]) { e2_vis[b] = 1U; st.push_back(b); }
            }
            if (e2_start_lost || e2_missing.empty()) continue;

            const int M2 = static_cast<int>(e2_missing.size());
            if (static_cast<int>(prog1.size()) + M2 > base_ops + max_s4b_remat_ops) continue;

            std::sort(e2_missing.begin(), e2_missing.end());
            const int S2 = static_cast<int>(e2_boundary_vals.size());
            if (S2 <= 0 || S2 > R) continue;

            // Build E2 SSA DAG starting strictly from resident boundary values
            SsaDag e2_dag;
            e2_dag.n_starts = S2;
            e2_dag.nodes.reserve(static_cast<size_t>(S2 + M2));
            std::unordered_map<uint64_t, int> bval_to_e2start;
            bval_to_e2start.reserve(static_cast<size_t>(S2 * 2 + 8));
            for (int s = 0; s < S2; ++s) {
                e2_dag.nodes.push_back(SsaNode{OP_ADD, -1, -1, e2_boundary_vals[s], true});
                bval_to_e2start[e2_boundary_vals[s]] = s;
            }
            std::vector<int> orig_to_e2(static_cast<size_t>(N), -1);
            bool e2_build_ok = true;
            for (int u : e2_missing) {
                const SsaNode& nd = ord_dag.nodes[u];
                auto resolve_e2 = [&](int p) -> int {
                    if (p < 0) return -1;
                    if (orig_to_e2[p] >= 0) return orig_to_e2[p];
                    auto it = bval_to_e2start.find(ord_dag.nodes[p].val);
                    if (it != bval_to_e2start.end()) return it->second;
                    return -1;
                };
                int ra = resolve_e2(nd.pred_a);
                int rb = resolve_e2(nd.pred_b);
                if (ra < 0 || rb < 0) { e2_build_ok = false; break; }
                orig_to_e2[u] = static_cast<int>(e2_dag.nodes.size());
                e2_dag.nodes.push_back(SsaNode{nd.op, ra, rb, nd.val, false});
            }
            if (!e2_build_ok) continue;

            santa2026::Puzzle p2 = puzzle;
            p2.starting_values.clear();
            p2.starting_values.reserve(static_cast<size_t>(S2));
            for (uint64_t bv : e2_boundary_vals) p2.starting_values.push_back(static_cast<int64_t>(bv));
            p2.targets.clear();
            p2.targets.reserve(e2_rem_targets.size());
            for (int tn : e2_rem_targets) p2.targets.push_back(static_cast<int64_t>(ord_dag.nodes[tn].val));

            reg_sched::PuzzleSpec spec2 = to_sched_spec(p2);
            reg_sched::FixedDag fd2 = dag_to_fixed_dag(p2, e2_dag);
            int e2_spare = std::min(12, std::max(0, (base_ops + max_s4b_remat_ops) - (static_cast<int>(prog1.size()) + M2)));

            reg_sched::ScheduleOptions o2;
            o2.mode = reg_sched::Mode::Fast;
            o2.target_registers = R;
            o2.early_stop_at_target = true;
            o2.allow_cross_recipes = false;
            o2.prune_dead_nodes = true;
            o2.minimize_peak_strictly = true;
            o2.max_recomputations = 0;
            o2.time_budget_ms = 60.0;
            o2.seed = ++local_seed;
            o2.verify = true;
            o2.check_competition_limits = true;

            auto sr2 = capture_wide(reg_sched::schedule_fixed_dag(spec2, fd2, o2));
            if (!sr2.feasible || !sr2.verified) {
                o2.mode = reg_sched::Mode::Thorough;
                o2.max_recomputations = e2_spare;
                o2.time_budget_ms = 360.0;
                o2.seed = ++local_seed;
                sr2 = capture_wide(reg_sched::schedule_fixed_dag(spec2, fd2, o2));
            }
            if (!sr2.feasible || !sr2.verified) continue;

            // Bijection-remap E2 virtual registers [0..R-1] onto exact physical registers after E1
            std::vector<int> perm(static_cast<size_t>(R), -1);
            std::vector<uint8_t> phys_used(static_cast<size_t>(R), 0U);
            bool perm_ok = true;
            for (int s = 0; s < S2; ++s) {
                int pr = res_val_to_reg[e2_boundary_vals[s]];
                if (pr < 0 || pr >= R || phys_used[pr]) { perm_ok = false; break; }
                perm[s] = pr;
                phys_used[pr] = 1U;
            }
            if (!perm_ok) continue;
            int next_phys = 0;
            for (int v = S2; v < R; ++v) {
                while (next_phys < R && phys_used[next_phys]) ++next_phys;
                if (next_phys >= R) { perm_ok = false; break; }
                perm[v] = next_phys;
                phys_used[next_phys] = 1U;
                ++next_phys;
            }
            if (!perm_ok) continue;

            std::vector<santa2026::Instruction> combined = prog1;
            combined.reserve(prog1.size() + sr2.program.size());
            for (const auto& si : sr2.program) {
                combined.push_back(santa2026::Instruction{
                    reg_sched::op_to_char(si.op),
                    perm[static_cast<int>(si.i)],
                    perm[static_cast<int>(si.j)],
                    perm[static_cast<int>(si.d)]});
            }

            auto dce_comb = dce_physical_program(puzzle, combined);
            auto vr = santa2026::verify_program(puzzle, dce_comb, true);
            if (!vr.valid || vr.peak_live_regs > R) {
                vr = santa2026::verify_program(puzzle, combined, true);
                if (!vr.valid || vr.peak_live_regs > R) continue;
                dce_comb = std::move(combined);
            }

            // HARD CAP: Reject any Stage 4B program exceeding base_ops + max_s4b_remat_ops (+60)!
            if (vr.length > base_ops + max_s4b_remat_ops) continue;

            if (!have_best || vr.length < best_vr.length ||
                (vr.length == best_vr.length && vr.peak_live_regs < best_vr.peak_live_regs)) {
                have_best = true;
                best_prog = std::move(dce_comb);
                best_vr = vr;
            }
        }
    }

    if (!have_best) return false;
    out_prog = std::move(best_prog);
    out_vr = std::move(best_vr);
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
    RematReport& out_remat,
    bool allow_stage4b_fallback,
    double stage4a_time_ms,
    bool warm_fast_mode) {
    out_remat = RematReport{};
    SsaDag clean = run_dce(puzzle, dag_in);
    const int base_ops = static_cast<int>(clean.nodes.size()) - clean.n_starts;
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    // Stage 0 Direct Fast Path (0.05 ms): accept inherited clone-preserving topological order immediately!
    if (try_allocate_dag_direct(puzzle, clean, out_prog, out_vr)) {
        out_remat.ok = true;
        out_remat.peak_before = out_vr.peak_live_regs;
        out_remat.peak_after = out_vr.peak_live_regs;
        out_remat.remat_ops_added = 0;
        out_remat.remat_stage_won = "stage0_direct";
        return true;
    }

    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    uint64_t local_seed = seed + 101ULL;

    // v5.5 Upgrade 2: Immediate Post-Stage-4A/4B Phase C1 Clone Re-Merge Sweep
    //   Runs <=1.8s greedy C1 compaction in cold mode (<=0.20s mini-C1 in warm_fast_mode)
    //   so every beam[32] candidate across all 4 cold passes is ranked by TRUE post-C1 length!
    auto finalize_post_c1 = [&]() {
        out_remat.remat_ops_pre_c1 = out_remat.remat_ops_added;
        out_remat.post_s4a_c1_ops_saved = 0;
        if (out_remat.ok && out_remat.remat_ops_added > 0) {
            const double c1_budget_sec = warm_fast_mode ? 0.20 : 1.80;
            int saved = run_fast_phase_c1_sweep(
                puzzle, out_prog, out_vr, local_seed, c1_budget_sec,
                /*allow_thorough=*/false, /*allow_pair_merge=*/false,
                nullptr, nullptr, nullptr);
            if (saved > 0) {
                out_remat.post_s4a_c1_ops_saved = saved;
                out_remat.peak_after = out_vr.peak_live_regs;
                out_remat.remat_ops_added = std::max(0, out_vr.length - base_ops);
            }
        }
    };

    auto accept_sched = [&](const reg_sched::ScheduleResult& sr, int fallback_r, const char* stage_label) -> bool {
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
        out_remat.remat_stage_won = stage_label;
        finalize_post_c1();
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
    opts0.time_budget_ms = warm_fast_mode ? 20.0 : 40.0;
    opts0.seed = seed;
    opts0.verify = true;
    opts0.check_competition_limits = true;

    reg_sched::ScheduleResult sr0 = capture_wide(reg_sched::schedule_fixed_dag(spec, fd0, opts0));
    out_remat.peak_before = sr0.peak_registers;
    if (accept_sched(sr0, 0, "stage0")) return true;

    // Stage 1: Thorough FixedDag + ValueSet cross-recipe (0 extra ops!) — skipped in warm_fast_mode
    if (!warm_fast_mode) {
        reg_sched::ScheduleOptions ot = opts0;
        ot.mode = reg_sched::Mode::Thorough;
        ot.time_budget_ms = 240.0;
        ot.seed = seed + 11ULL;
        auto srt = capture_wide(reg_sched::schedule_fixed_dag(spec, fd0, ot));
        if (srt.peak_registers > 0 && (out_remat.peak_before <= 0 || srt.peak_registers < out_remat.peak_before)) {
            out_remat.peak_before = srt.peak_registers;
            sr0 = srt;
        }
        if (accept_sched(srt, 0, "stage1")) return true;

        std::vector<uint64_t> vset;
        vset.reserve(clean.nodes.size());
        for (const auto& nd : clean.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        ot.allow_cross_recipes = true;
        ot.time_budget_ms = 260.0;
        ot.seed = seed + 23ULL;
        auto srv = capture_wide(reg_sched::schedule_value_set(spec, vset, ot));
        if (accept_sched(srv, 0, "stage1")) return true;
    }

    if (max_remat_ops <= 0 && !allow_stage4b_fallback) return false;

    // Stage 2: Built-in reg_sched ValueSet & FixedDag recomputation repair — skipped in warm_fast_mode
    if (!warm_fast_mode && max_remat_ops > 0) {
        std::vector<uint64_t> vset;
        vset.reserve(clean.nodes.size());
        for (const auto& nd : clean.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

        reg_sched::ScheduleOptions orep = opts0;
        orep.mode = reg_sched::Mode::Thorough;
        orep.allow_cross_recipes = true;
        orep.max_recomputations = std::min(max_remat_ops, 20);
        orep.time_budget_ms = 420.0;
        orep.seed = seed + 41ULL;
        auto srv = capture_wide(reg_sched::schedule_value_set(spec, vset, orep));
        if (accept_sched(srv, srv.num_recomputations, "stage2")) return true;

        orep.allow_cross_recipes = false;
        orep.time_budget_ms = 360.0;
        orep.seed = seed + 59ULL;
        auto srf = capture_wide(reg_sched::schedule_fixed_dag(spec, fd0, orep));
        if (accept_sched(srf, srf.num_recomputations, "stage2")) return true;
    }

    // Stage 3: Iterative Explicit Cheap-Core Multi-Cut Rematerializer — skipped in warm_fast_mode
    auto t_stage3 = std::chrono::steady_clock::now();
    SsaDag work = clean;
    int cur_peak = (sr0.peak_registers > 0) ? sr0.peak_registers : compute_dag_pressure(clean, {}, R).peak;
    std::vector<int> cur_order = sr0.topo_order;

    for (int iter = 0; !warm_fast_mode && iter < std::min(max_remat_ops, 24) && cur_peak > R; ++iter) {
        double ms_elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_stage3).count();
        if (ms_elapsed > 1400.0) break;

        int added_so_far = (static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops;
        if (added_so_far >= max_remat_ops) break;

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

            int t_late = -1;
            int early_c = 0;
            for (int cs : cons_steps[u]) {
                if (cs <= t_mid) ++early_c;
                else if (t_late < 0 || cs < t_late) t_late = cs;
            }
            if (t_late < 0 || (early_c == 0 && !work.nodes[u].is_start)) continue;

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

            if (val_u == 1ULL) {
                int w = live_nodes.front();
                cands.push_back(CheapRematAction{u, t_late, 0, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, w, w, 1ULL});
                got_for_u = true;
            }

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
            auto csr = capture_wide(reg_sched::schedule_fixed_dag(spec, cfd, copts));
            if (accept_sched(csr, 0, "stage3")) {
                if (cands[ci].kind == 0) ++out_remat.unit_remats;
                else if (cands[ci].kind == 1) ++out_remat.depth1_remats;
                else ++out_remat.depth2_remats;
                return true;
            }
            if (csr.peak_registers > 0 && csr.peak_registers < best_pk) {
                best_pk = csr.peak_registers;
                best_ops_n = static_cast<int>(cand_dag.nodes.size());
                best_dag = std::move(cand_dag);
                best_ord = std::move(csr.topo_order);
                best_kind = cands[ci].kind;
                improved = true;
            } else if (csr.peak_registers > 0 && csr.peak_registers == best_pk &&
                       improved && static_cast<int>(cand_dag.nodes.size()) < best_ops_n) {
                best_ops_n = static_cast<int>(cand_dag.nodes.size());
                best_dag = std::move(cand_dag);
                best_ord = std::move(csr.topo_order);
                best_kind = cands[ci].kind;
            }
        }

        if (!improved) break;
        work = std::move(best_dag);
        cur_peak = best_pk;
        cur_order = std::move(best_ord);
        if (best_kind == 0) ++out_remat.unit_remats;
        else if (best_kind == 1) ++out_remat.depth1_remats;
        else if (best_kind == 2) ++out_remat.depth2_remats;

        if (cur_peak <= R + 2) {
            int rem_r = std::min(8, std::max(0, max_remat_ops - ((static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops)));
            reg_sched::FixedDag wfd = dag_to_fixed_dag(puzzle, work);
            reg_sched::ScheduleOptions wopts = opts0;
            wopts.mode = reg_sched::Mode::Thorough;
            wopts.max_recomputations = rem_r;
            wopts.time_budget_ms = 280.0;
            wopts.seed = ++local_seed;
            auto wsr = capture_wide(reg_sched::schedule_fixed_dag(spec, wfd, wopts));
            if (accept_sched(wsr, wsr.num_recomputations, "stage3")) return true;
        }
    }

    // =========================================================================
    // Stage 4A (v5.3): Smooth Excess-Pressure Potential Phi Cone Rematerializer
    //   Phi = sum_t max(0, live(t) - R)^2
    //   Accepts strict drops in (cur_peak, Phi) without premature plateau bailout!
    //   Budget: 15.0s (default), lateral_streak <= 8, max_remat_ops = 70, top 14 cands/step,
    //   plus reg_sched Thorough (max_recomp=12, 600ms) whenever cur_peak <= R + 4 (<= 52)!
    // =========================================================================
    if (cur_peak > R && max_remat_ops > 0) {
        out_remat.stage4a_triggered = true;
        auto t_stage4a = std::chrono::steady_clock::now();
        int lateral_streak = 0;
        int last_thorough_peak = 999;
        int iters_since_thorough = 99;

        auto try_thorough_snap = [&](int max_rec_cap, double budget_ms) -> bool {
            int cur_added = (static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops;
            int rem_r = std::min(max_rec_cap, std::max(0, max_remat_ops - cur_added));
            reg_sched::FixedDag wfd = dag_to_fixed_dag(puzzle, work);
            reg_sched::ScheduleOptions wopts = opts0;
            wopts.mode = reg_sched::Mode::Thorough;
            wopts.max_recomputations = rem_r;
            wopts.time_budget_ms = budget_ms;
            wopts.seed = ++local_seed;
            auto wsr = capture_wide(reg_sched::schedule_fixed_dag(spec, wfd, wopts));
            if (accept_sched(wsr, wsr.num_recomputations, "stage4a")) {
                out_remat.stage4a_succeeded = true;
                return true;
            }
            if (wsr.num_recomputations == 0 && wsr.peak_registers > 0 && wsr.peak_registers < cur_peak &&
                wsr.topo_order.size() == work.nodes.size() - static_cast<size_t>(work.n_starts)) {
                cur_peak = wsr.peak_registers;
                cur_order = std::move(wsr.topo_order);
                lateral_streak = 0;
            }
            return false;
        };

        if (cur_peak <= R + 4) {
            if (try_thorough_snap(warm_fast_mode ? 6 : 12, warm_fast_mode ? 100.0 : 600.0)) return true;
            last_thorough_peak = cur_peak;
            iters_since_thorough = 0;
        }

        const int max_s4a_iters = std::max(max_remat_ops, 70);
        for (int iter = 0; iter < max_s4a_iters && cur_peak > R; ++iter) {
            double ms_elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_stage4a).count();
            if (ms_elapsed > stage4a_time_ms) break;

            int added_so_far = (static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops;
            if (added_so_far >= max_remat_ops) break;

            if (static_cast<int>(cur_order.size()) == static_cast<int>(work.nodes.size()) - work.n_starts) {
                SsaDag reord;
                if (reorder_dag_by_topo(work, cur_order, reord)) {
                    work = std::move(reord);
                    cur_order.clear();
                }
            }

            const int N = static_cast<int>(work.nodes.size());
            const int S = work.n_starts;
            const int n_ops = N - S;
            if (n_ops <= 2) break;

            DagLiveness dl = compute_dag_liveness(work);
            DagPressureMetrics cur_pm = compute_dag_pressure(work, {}, R);
            if (cur_pm.peak > 0 && cur_pm.peak < cur_peak) cur_peak = cur_pm.peak;
            int64_t cur_phi = cur_pm.phi;
            std::vector<int> hot_exact;
            std::vector<int> excess_steps;
            for (int t = 0; t < n_ops; ++t) {
                if (dl.live_at[t] > R) excess_steps.push_back(t);
                if (dl.live_at[t] == dl.peak) hot_exact.push_back(t);
            }
            if (hot_exact.empty() || excess_steps.empty()) break;

            // Anchor on up to 3 hotspot positions (center, first, last of peak + wide excess center)
            std::vector<int> anchors;
            auto push_anchor = [&](int ta) {
                if (std::find(anchors.begin(), anchors.end(), ta) == anchors.end()) anchors.push_back(ta);
            };
            push_anchor(hot_exact[hot_exact.size() / 2]);
            push_anchor(hot_exact.front());
            push_anchor(hot_exact.back());
            if (anchors.size() < 3) push_anchor(excess_steps[excess_steps.size() / 2]);

            std::vector<std::vector<int>> cons_steps(static_cast<size_t>(N));
            for (int id = S; id < N; ++id) {
                int step = id - S;
                int a = work.nodes[id].pred_a;
                int b = work.nodes[id].pred_b;
                if (a >= 0) cons_steps[a].push_back(step);
                if (b >= 0 && b != a) cons_steps[b].push_back(step);
            }

            struct ConeCand {
                int u = -1;
                int t_late = -1;
                int cone_sz = 0;
                double phi_red_est = 0.0;
                int reopened_starts = 0;
                int unit_fallback = -1;
                double score = 0.0;
                std::vector<int> cone_nodes;
                std::unordered_map<uint64_t, int> live_val_to_node;
            };
            std::vector<ConeCand> cands;
            std::unordered_set<uint64_t> seen_pairs;

            for (int t_anchor : anchors) {
                for (int u = S; u < N; ++u) {
                    if (dl.birth[u] >= t_anchor) continue;
                    int t_late = -1;
                    int last_early = dl.birth[u];
                    for (int cs : cons_steps[u]) {
                        if (cs <= t_anchor) last_early = std::max(last_early, cs);
                        else if (t_late < 0 || cs < t_late) t_late = cs;
                    }
                    if (t_late < 0) continue;

                    uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) |
                                    static_cast<uint64_t>(static_cast<uint32_t>(t_late));
                    if (!seen_pairs.insert(pkey).second) continue;

                    // Values already live at t_late (free to read without extending across t_anchor!)
                    int unit_fb = -1;
                    std::unordered_map<uint64_t, int> live_v2n;
                    live_v2n.reserve(static_cast<size_t>(cur_peak * 2 + 16));
                    for (int w = 0; w < S + t_late; ++w) {
                        if (w == u) continue;
                        if (dl.birth[w] < t_late && dl.death[w] >= t_late) {
                            if (unit_fb < 0) unit_fb = w;
                            auto it = live_v2n.find(work.nodes[w].val);
                            if (it == live_v2n.end() || dl.death[w] > dl.death[it->second]) {
                                live_v2n[work.nodes[w].val] = w;
                            }
                        }
                    }

                    // Exact minimal rematerialization cone via reverse BFS (ANY depth!)
                    std::unordered_set<int> cone_set;
                    std::vector<int> q;
                    cone_set.insert(u);
                    q.push_back(u);
                    std::unordered_set<int> reopened_s;
                    bool ok_cone = true;
                    for (size_t qi = 0; qi < q.size(); ++qi) {
                        int cur = q[qi];
                        const SsaNode& nd = work.nodes[cur];
                        if (nd.is_start) continue;
                        if (nd.val == 1ULL && unit_fb >= 0) continue;
                        int preds[2] = {nd.pred_a, nd.pred_b};
                        for (int p : preds) {
                            if (p < 0) { ok_cone = false; break; }
                            if (p != u && live_v2n.find(work.nodes[p].val) != live_v2n.end()) continue;
                            if (work.nodes[p].is_start) {
                                if (dl.death[p] < t_late) reopened_s.insert(p);
                                continue;
                            }
                            if (cone_set.insert(p).second) {
                                if (static_cast<int>(cone_set.size()) + added_so_far > max_remat_ops) {
                                    ok_cone = false;
                                    break;
                                }
                                q.push_back(p);
                            }
                        }
                        if (!ok_cone) break;
                    }
                    if (!ok_cone || cone_set.empty()) continue;

                    std::vector<int> cone_nodes(cone_set.begin(), cone_set.end());
                    std::sort(cone_nodes.begin(), cone_nodes.end());
                    const int cone_sz = static_cast<int>(cone_nodes.size());
                    if (added_so_far + cone_sz > max_remat_ops) continue;

                    // Exact estimated smooth Phi reduction: sum_{t in (last_early, t_late)} (2*(live(t)-R) - 1)
                    double phi_red = 0.0;
                    for (int t = std::max(0, last_early + 1); t < t_late && t < n_ops; ++t) {
                        if (dl.live_at[t] > R) {
                            phi_red += static_cast<double>(2 * (dl.live_at[t] - R) - 1);
                        }
                    }
                    for (int c : cone_nodes) {
                        if (c == u) continue;
                        if (dl.birth[c] < t_late && dl.death[c] >= t_late) {
                            int c_early = dl.birth[c];
                            for (int cs : cons_steps[c]) {
                                if (cs < t_late) c_early = std::max(c_early, cs);
                            }
                            for (int t = std::max(0, c_early + 1); t < t_late && t < n_ops; ++t) {
                                if (dl.live_at[t] > R) {
                                    phi_red += static_cast<double>(2 * (dl.live_at[t] - R) - 1);
                                }
                            }
                        }
                    }
                    for (int s_id : reopened_s) {
                        int s_end = std::max(-1, dl.death[s_id]);
                        for (int t = std::max(0, s_end + 1); t < t_late && t < n_ops; ++t) {
                            if (dl.live_at[t] >= R) {
                                phi_red -= static_cast<double>(2 * (dl.live_at[t] - R) + 1);
                            }
                        }
                    }
                    if (phi_red <= 0.0) {
                        if (dl.live_at[t_anchor] > R && last_early <= t_anchor) {
                            phi_red = 0.5;
                        } else {
                            continue;
                        }
                    }

                    int reop = static_cast<int>(reopened_s.size());
                    double sc = phi_red / (static_cast<double>(cone_sz) + 0.5 + 1.5 * static_cast<double>(reop));
                    cands.push_back(ConeCand{
                        u, t_late, cone_sz, phi_red, reop, unit_fb, sc,
                        std::move(cone_nodes), std::move(live_v2n)});
                }
            }

            if (cands.empty()) break;

            // Select up to 14 diverse top spanning candidates (top 10 by Phi_red/(cone+0.5) + top 4 smallest cone)
            std::vector<size_t> by_score(cands.size()), by_size(cands.size());
            std::iota(by_score.begin(), by_score.end(), 0);
            std::iota(by_size.begin(), by_size.end(), 0);
            std::sort(by_score.begin(), by_score.end(), [&](size_t a, size_t b) {
                if (std::abs(cands[a].score - cands[b].score) > 1e-9) return cands[a].score > cands[b].score;
                return cands[a].cone_sz < cands[b].cone_sz;
            });
            std::sort(by_size.begin(), by_size.end(), [&](size_t a, size_t b) {
                if (cands[a].reopened_starts != cands[b].reopened_starts)
                    return cands[a].reopened_starts < cands[b].reopened_starts;
                if (cands[a].cone_sz != cands[b].cone_sz) return cands[a].cone_sz < cands[b].cone_sz;
                return cands[a].phi_red_est > cands[b].phi_red_est;
            });

            const size_t top_score_cap = warm_fast_mode ? 6U : 10U;
            const size_t total_sel_cap = warm_fast_mode ? 8U : 14U;
            std::vector<size_t> selected;
            std::unordered_set<size_t> sel_set;
            for (size_t idx : by_score) {
                if (selected.size() >= top_score_cap) break;
                if (sel_set.insert(idx).second) selected.push_back(idx);
            }
            for (size_t idx : by_size) {
                if (selected.size() >= total_sel_cap) break;
                if (sel_set.insert(idx).second) selected.push_back(idx);
            }

            bool found_better = false;
            int best_pk = cur_peak;
            int64_t best_phi = cur_phi;
            int best_nodes = 1e9;
            int best_cone_sz = 0;
            SsaDag best_dag;
            std::vector<int> best_ord;

            // Track best lateral move (same peak, smallest Phi then smallest cone) while lateral_streak < 8
            bool found_lateral = false;
            int64_t lat_phi = std::numeric_limits<int64_t>::max();
            int lat_cone_sz = 1e9;
            SsaDag lat_dag;
            std::vector<int> lat_ord;

            for (size_t ci : selected) {
                if (std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_stage4a).count() > stage4a_time_ms) {
                    break;
                }
                const auto& cc = cands[ci];
                SsaDag cand_dag;
                if (!build_any_depth_cone_remat_dag(
                        puzzle, work, cc.u, cc.t_late, cc.cone_nodes,
                        cc.live_val_to_node, cc.unit_fallback, cand_dag)) {
                    continue;
                }
                int cand_added = (static_cast<int>(cand_dag.nodes.size()) - cand_dag.n_starts) - base_ops;
                if (cand_added > max_remat_ops) continue;

                // Instant direct check on cand_dag's own inherited topological order
                DagPressureMetrics pm_dir = compute_dag_pressure(cand_dag, {}, R);
                if (pm_dir.peak <= R) {
                    std::vector<santa2026::Instruction> dprog;
                    santa2026::VerifyResult dvr;
                    if (try_allocate_dag_direct(puzzle, cand_dag, dprog, dvr)) {
                        out_prog = std::move(dprog);
                        out_vr = std::move(dvr);
                        out_remat.ok = true;
                        out_remat.peak_after = out_vr.peak_live_regs;
                        out_remat.remat_ops_added = std::max(0, out_vr.length - base_ops);
                        out_remat.stage4a_remats += 1;
                        out_remat.stage4a_cone_ops += cc.cone_sz;
                        out_remat.stage4a_max_cone_size = std::max(out_remat.stage4a_max_cone_size, cc.cone_sz);
                        out_remat.stage4a_succeeded = true;
                        out_remat.remat_stage_won = "stage4a";
                        finalize_post_c1();
                        return true;
                    }
                }

                reg_sched::FixedDag cfd = dag_to_fixed_dag(puzzle, cand_dag);
                reg_sched::ScheduleOptions copts = opts0;
                copts.time_budget_ms = warm_fast_mode ? 15.0 : 30.0;
                copts.seed = ++local_seed;
                auto csr = capture_wide(reg_sched::schedule_fixed_dag(spec, cfd, copts));
                if (accept_sched(csr, 0, "stage4a")) {
                    out_remat.stage4a_remats += 1;
                    out_remat.stage4a_cone_ops += cc.cone_sz;
                    out_remat.stage4a_max_cone_size = std::max(out_remat.stage4a_max_cone_size, cc.cone_sz);
                    out_remat.stage4a_succeeded = true;
                    return true;
                }

                // Take the monotonically better schedule between cand_dag's inherited order and reg_sched
                int cand_pk = pm_dir.peak;
                int64_t cand_phi = pm_dir.phi;
                std::vector<int> cand_ord;
                if (csr.peak_registers > 0) {
                    DagPressureMetrics pm_s = compute_dag_pressure(cand_dag, csr.topo_order, R);
                    int spk = std::min(csr.peak_registers, pm_s.peak > 0 ? pm_s.peak : csr.peak_registers);
                    if (spk < cand_pk || (spk == cand_pk && pm_s.phi < cand_phi)) {
                        cand_pk = spk;
                        cand_phi = pm_s.phi;
                        cand_ord = std::move(csr.topo_order);
                    }
                }
                int cand_n = static_cast<int>(cand_dag.nodes.size());

                bool strict_improve = (cand_pk < cur_peak) ||
                                      (cand_pk == cur_peak && cand_phi < cur_phi);
                if (strict_improve) {
                    bool beats = !found_better ||
                                 (cand_pk < best_pk) ||
                                 (cand_pk == best_pk && cand_phi < best_phi) ||
                                 (cand_pk == best_pk && cand_phi == best_phi && cand_n < best_nodes);
                    if (beats) {
                        found_better = true;
                        best_pk = cand_pk;
                        best_phi = cand_phi;
                        best_nodes = cand_n;
                        best_cone_sz = cc.cone_sz;
                        best_dag = std::move(cand_dag);
                        best_ord = std::move(cand_ord);
                    }
                } else if (cand_pk == cur_peak && lateral_streak < 8) {
                    if (!found_lateral || cand_phi < lat_phi ||
                        (cand_phi == lat_phi && cc.cone_sz < lat_cone_sz)) {
                        found_lateral = true;
                        lat_phi = cand_phi;
                        lat_cone_sz = cc.cone_sz;
                        lat_dag = std::move(cand_dag);
                        lat_ord = std::move(cand_ord);
                    }
                }
            }

            if (found_better) {
                if (best_pk < cur_peak || best_phi < cur_phi) lateral_streak = 0;
                work = std::move(best_dag);
                cur_peak = best_pk;
                cur_order = std::move(best_ord);
                out_remat.stage4a_remats += 1;
                out_remat.stage4a_cone_ops += best_cone_sz;
                out_remat.stage4a_max_cone_size = std::max(out_remat.stage4a_max_cone_size, best_cone_sz);
            } else if (found_lateral) {
                ++lateral_streak;
                work = std::move(lat_dag);
                cur_order = std::move(lat_ord);
                out_remat.stage4a_remats += 1;
                out_remat.stage4a_cone_ops += lat_cone_sz;
                out_remat.stage4a_max_cone_size = std::max(out_remat.stage4a_max_cone_size, lat_cone_sz);
            } else {
                break;
            }

            ++iters_since_thorough;
            // Whenever cur_peak <= R + 4 (<= 52), run reg_sched Thorough to snap cheaply!
            if (cur_peak <= R + 4 &&
                (cur_peak < last_thorough_peak || cur_peak <= R + 2 || iters_since_thorough >= 2)) {
                if (try_thorough_snap(warm_fast_mode ? 6 : 12, warm_fast_mode ? 100.0 : 600.0)) return true;
                last_thorough_peak = std::min(last_thorough_peak, cur_peak);
                iters_since_thorough = 0;
            }
        }

        // Final Thorough FixedDag (+ ValueSet in cold mode only) repair attempt on Stage 4A work DAG
        if (cur_peak <= R + 4) {
            if (try_thorough_snap(warm_fast_mode ? 6 : 12, warm_fast_mode ? 100.0 : 600.0)) return true;

            if (!warm_fast_mode) {
                int rem_r = std::min(12, std::max(0, max_remat_ops - ((static_cast<int>(work.nodes.size()) - work.n_starts) - base_ops)));
                std::vector<uint64_t> vset;
                vset.reserve(work.nodes.size());
                for (const auto& nd : work.nodes) vset.push_back(nd.val);
                std::sort(vset.begin(), vset.end());
                vset.erase(std::unique(vset.begin(), vset.end()), vset.end());

                reg_sched::ScheduleOptions fopts = opts0;
                fopts.mode = reg_sched::Mode::Thorough;
                fopts.allow_cross_recipes = true;
                fopts.max_recomputations = rem_r;
                fopts.time_budget_ms = 600.0;
                fopts.seed = ++local_seed;
                auto fsr = capture_wide(reg_sched::schedule_value_set(spec, vset, fopts));
                if (accept_sched(fsr, fsr.num_recomputations, "stage4a")) {
                    out_remat.stage4a_succeeded = true;
                    return true;
                }
            }
        }
    }

    // =========================================================================
    // Stage 4B (v5.3): Hard-Capped (remat_ops <= 60) 2-Epoch Monolithic DAG Cut
    //   Replaces broken recursive tree re-emitter; strictly rejects > +60 ops so
    //   Pass 2 (two_phase) stays active as the clean fallback!
    // =========================================================================
    if (allow_stage4b_fallback) {
        out_remat.stage4b_triggered = true;
        constexpr int kStage4BMaxRematOps = 60;
        std::vector<santa2026::Instruction> fb_prog;
        santa2026::VerifyResult fb_vr;
        if (stage4b_two_epoch_monolithic_cut(
                puzzle, clean, sr0.topo_order, seed + 997ULL, kStage4BMaxRematOps, fb_prog, fb_vr)) {
            if (fb_vr.valid && fb_vr.peak_live_regs <= R && fb_vr.length <= base_ops + kStage4BMaxRematOps) {
                out_prog = std::move(fb_prog);
                out_vr = std::move(fb_vr);
                out_remat.ok = true;
                out_remat.peak_after = out_vr.peak_live_regs;
                out_remat.remat_ops_added = std::max(0, out_vr.length - base_ops);
                out_remat.stage4b_succeeded = true;
                out_remat.stage4b_remat_ops = out_remat.remat_ops_added;
                out_remat.remat_stage_won = "stage4b";
                finalize_post_c1();
                return true;
            }
        }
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
    int overshoot_qr_steps = 0;
    int factor_down_steps = 0;
    int anchor_shift_steps = 0;
    uint64_t qr_by_cost[10]{};
    uint64_t qr_by_tier[27]{};
    int rollouts_evaluated = 0;
    int remat_attempts = 0;
    int remat_successes = 0;
    int stage4a_triggers = 0;
    int stage4a_successes = 0;
    int stage4b_triggers = 0;
    int stage4b_successes = 0;
    int post_s4a_c1_total_ops_saved = 0;
    RematReport best_remat{};
};

FullKPassResult run_single_fullk_pass(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    int beam_states,
    int branch_per_state,
    double alpha_shared,
    double peak_excess_lambda,
    int soft_peak_base,
    int soft_peak_end,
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
        if (!check_partial_dag_peak(puzzle, init_st.dag, normal_peak_gate, ++sched_seed, false, pk0)) {
            pk0 = std::min(R - 4, init_st.ops + init_st.dag.n_starts);
        }
        init_st.peak_live = pk0;
        init_st.est_rem = estimate_remaining_ops(init_st.K, init_st.T_rem);
        int covered = K_total - static_cast<int>(init_st.T_rem.size());
        beam[covered].push_back(std::move(init_st));
    }

    for (int k = 0; k < K_total; ++k) {
        auto& layer = beam[k];
        if (layer.empty()) continue;

        int W_eff = beam_states;
        const double beam_budget = (pass_budget_sec >= 12.0) ? (pass_budget_sec - 6.0) : (pass_budget_sec * 0.85);
        double time_left = beam_budget - elapsed();
        int layers_left = std::max(1, K_total - k);
        double sec_per_layer = time_left / static_cast<double>(layers_left);
        if (sec_per_layer < 0.35) W_eff = std::min(W_eff, 1);
        else if (sec_per_layer < 0.70) W_eff = std::min(W_eff, 2);
        else if (sec_per_layer < 1.30) W_eff = std::min(W_eff, 4);

        const int soft_end_eff = (peak_excess_lambda <= 1e-12)
                               ? std::max(R - 2, normal_peak_gate - 4)
                               : std::min(R, soft_peak_end);
        const double soft_pk = static_cast<double>(soft_peak_base) +
            static_cast<double>(std::max(0, soft_end_eff - soft_peak_base)) *
            (static_cast<double>(k) / static_cast<double>(std::max(1, K_total)));

        std::sort(layer.begin(), layer.end(), [&](const DagBeamState& a, const DagBeamState& b) {
            double fa = compute_effective_beam_cost(a.ops, a.est_rem, a.peak_live, R, peak_excess_lambda, soft_pk);
            double fb = compute_effective_beam_cost(b.ops, b.est_rem, b.peak_live, R, peak_excess_lambda, soft_pk);
            if (std::abs(fa - fb) > 1e-6) return fa < fb;
            if (peak_excess_lambda > 1e-12 && a.peak_live != b.peak_live) return a.peak_live < b.peak_live;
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

        const int peak_gate = (normal_peak_gate <= R && k < K_total - 4)
                            ? std::min(R, R - 1)
                            : normal_peak_gate;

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
                qrcfg.enable_overshoot_qr = cfg.enable_overshoot_qr;
                qrcfg.enable_anchor_shift = cfg.enable_anchor_shift;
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

            // 7) Score & expand top-B distinct branches with v4 raised soft-peak gate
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
                double lpen = 0.005 * static_cast<double>(chain_liveness_penalty(ch, cur_live, last_step, R));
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

            if (peak_excess_lambda <= 1e-12) {
                // Exact v5.3 fast transition expansion (no peak_excess_lambda penalty or extra eval_pool overhead)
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
            } else {
                struct EvalBranch {
                    size_t cand_idx;
                    SsaDag cand_dag;
                    int new_pk;
                    double eff_score;
                };
                std::vector<EvalBranch> eval_pool;
                int pool_cap = std::max(max_branches * 3, 9);
                if (sec_per_layer < 0.35) pool_cap = std::min(pool_cap, 4);
                else if (sec_per_layer < 0.70) pool_cap = std::min(pool_cap, 6);
                eval_pool.reserve(static_cast<size_t>(pool_cap));

                const double base_excess_R = std::max(0.0, static_cast<double>(st.peak_live - R));
                const double base_excess_soft = std::max(0.0, static_cast<double>(st.peak_live) - soft_pk);

                for (size_t sci = 0; sci < scored.size() && static_cast<int>(eval_pool.size()) < pool_cap && sci < 18; ++sci) {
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

                    SsaDag cand_dag;
                    if (!append_chain_no_dce(puzzle, st.dag, ch, cand_dag)) continue;
                    int new_pk = 0;
                    bool ok = check_partial_dag_peak(puzzle, cand_dag, peak_gate, ++sched_seed, false, new_pk);
                    if (!ok && eval_pool.empty() && thorough_tries < 2) {
                        ++thorough_tries;
                        ok = check_partial_dag_peak(puzzle, cand_dag, peak_gate, ++sched_seed, true, new_pk);
                    }
                    if (!ok) continue;

                    const int n_cov = (ch.target2 != 0ULL) ? 2 : 1;
                    double delta_ex_R = std::max(0.0, static_cast<double>(new_pk - R)) - base_excess_R;
                    double delta_ex_soft = std::max(0.0, static_cast<double>(new_pk) - soft_pk) - base_excess_soft;
                    double eff_sc = scored[sci].score
                                  + (peak_excess_lambda * delta_ex_R + 0.25 * delta_ex_soft) / static_cast<double>(n_cov);
                    eval_pool.push_back(EvalBranch{scored[sci].idx, std::move(cand_dag), new_pk, eff_sc});
                }

                std::sort(eval_pool.begin(), eval_pool.end(), [](const EvalBranch& a, const EvalBranch& b) {
                    if (std::abs(a.eff_score - b.eff_score) > 1e-6) return a.eff_score < b.eff_score;
                    if (a.new_pk != b.new_pk) return a.new_pk < b.new_pk;
                    return a.cand_dag.nodes.size() < b.cand_dag.nodes.size();
                });

                for (size_t ei = 0; ei < eval_pool.size() && expanded < max_branches; ++ei) {
                    const auto& ch = all_cands[eval_pool[ei].cand_idx];
                    DagBeamState next_st;
                    next_st.dag = std::move(eval_pool[ei].cand_dag);
                    next_st.K.reserve(next_st.dag.nodes.size());
                    for (const auto& nd : next_st.dag.nodes) next_st.K.push_back(nd.val);
                    std::sort(next_st.K.begin(), next_st.K.end());
                    next_st.K.erase(std::unique(next_st.K.begin(), next_st.K.end()), next_st.K.end());

                    std::unordered_set<uint64_t> newly_cov;
                    for (const auto& s : ch.steps) {
                        if (all_targets_set.count(s.out)) newly_cov.insert(s.out);
                    }
                    next_st.T_rem.reserve(T_rem.size());
                    for (uint64_t t : T_rem) {
                        if (!newly_cov.count(t)) next_st.T_rem.push_back(t);
                    }
                    next_st.peak_live = eval_pool[ei].new_pk;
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
                        ++expanded;
                    }
                }
            }

            // Peak-safe rescue + v4 raised soft-cap continuation (up to rescue_peak_gate = 62..66)
            if (expanded == 0) {
                thorough_tries = 0;
                auto K_safe = extract_peak_safe_K(st.dag, 44);
                engine.build_index(K_safe, L, true);
                uint64_t T_fb = T_rem.front();
                std::vector<CandidateChain> safe_c;
                BeamConfig scfg;
                scfg.beam_width = 16384;
                scfg.expand_width = 8192;
                scfg.max_chains_out = 4;
                scfg.enable_large_div_d1_interm = cfg.enable_large_div_d10;
                scfg.stop_on_strict_win = true;
                engine.run_backward_beam(T_fb, 8, scfg, safe_c);
                for (const auto& ch : safe_c) {
                    if (try_push_cand(ch, std::max(R, normal_peak_gate))) { ++expanded; break; }
                }
                if (expanded == 0) {
                    CandidateChain qch;
                    if (build_qsplit_gpu_chain_fullk(T_fb, K_safe, L, engine, qch)) {
                        if (try_push_cand(qch, std::max(R, normal_peak_gate))) ++expanded;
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
                    auto fch = build_guaranteed_fallback_chain(T_fb, K_safe, L);
                    if (try_push_cand(fch, rescue_peak_gate + 6)) ++expanded;
                }
            }
        }
    }

    // Evaluate completed rollouts in beam[K_total]; remat_compact_dag_to_48 runs immediate post-Stage-4A C1
    // so every candidate is ranked by TRUE post-C1 compacted length!
    std::sort(beam[K_total].begin(), beam[K_total].end(), [&](const DagBeamState& a, const DagBeamState& b) {
        if (peak_excess_lambda <= 1e-12) {
            if (a.ops != b.ops) return a.ops < b.ops;
            return a.peak_live < b.peak_live;
        }
        double fa = compute_effective_beam_cost(a.ops, 0.0, a.peak_live, R, peak_excess_lambda, static_cast<double>(R));
        double fb = compute_effective_beam_cost(b.ops, 0.0, b.peak_live, R, peak_excess_lambda, static_cast<double>(R));
        if (std::abs(fa - fb) > 1e-6) return fa < fb;
        if (a.peak_live != b.peak_live) return a.peak_live < b.peak_live;
        return a.ops < b.ops;
    });

    std::vector<size_t> uniq_fin;
    std::unordered_set<uint64_t> seen_fin;
    for (size_t i = 0; i < beam[K_total].size() && uniq_fin.size() < 5; ++i) {
        uint64_t fp = splitmix64(hash_k_set(beam[K_total][i].K))
                    ^ splitmix64(static_cast<uint64_t>(beam[K_total][i].ops) * 1315423911ULL + static_cast<uint64_t>(beam[K_total][i].peak_live));
        if (seen_fin.insert(fp).second) uniq_fin.push_back(i);
    }

    auto t_remat_eval = std::chrono::steady_clock::now();
    for (size_t ufi = 0; ufi < uniq_fin.size(); ++ufi) {
        size_t fi = uniq_fin[ufi];
        double eval_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_remat_eval).count();
        if (res.valid && eval_sec > 14.0) break;
        if (!res.valid && ufi > 0 && eval_sec > 22.0) break;
        const auto& fin = beam[K_total][fi];
        ++res.rollouts_evaluated;
        ++res.remat_attempts;
        SsaDag clean_dag = run_dce(puzzle, fin.dag);

        std::vector<santa2026::Instruction> s_prog;
        santa2026::VerifyResult s_vr;
        RematReport rr;
        bool ok_rm = remat_compact_dag_to_48(puzzle, clean_dag, ++sched_seed, cfg.max_remat_ops, s_prog, s_vr, rr, true);
        if (rr.stage4a_triggered) ++res.stage4a_triggers;
        if (rr.stage4a_succeeded) ++res.stage4a_successes;
        if (rr.stage4b_triggered) ++res.stage4b_triggers;
        if (rr.stage4b_succeeded) ++res.stage4b_successes;
        res.post_s4a_c1_total_ops_saved += rr.post_s4a_c1_ops_saved;
        if (!ok_rm) continue;
        if (rr.remat_ops_added > 0 || rr.remat_ops_pre_c1 > 0) ++res.remat_successes;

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
        cfg.alpha_shared + 0.15, 0.0, 34, std::max(R - 2, R - 4), R, cfg.soft_peak_cap,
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
        cfg.alpha_shared, 0.0, 36, std::max(R - 2, R - 4), R, cfg.soft_peak_cap,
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
        rep.stage4a_triggers += pr.stage4a_triggers;
        rep.stage4a_successes += pr.stage4a_successes;
        rep.stage4b_triggers += pr.stage4b_triggers;
        rep.stage4b_successes += pr.stage4b_successes;
        rep.post_s4a_c1_total_ops_saved += pr.post_s4a_c1_total_ops_saved;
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
            if (pr.best_remat.remat_stage_won == "stage4a") {
                rep.winning_pass_kind = kind_label + "_s4a";
            } else if (pr.best_remat.remat_stage_won == "stage4b") {
                rep.winning_pass_kind = kind_label + "_s4b";
            } else if (pr.best_remat.remat_ops_added > 0 || pr.best_remat.remat_ops_pre_c1 > 0) {
                rep.winning_pass_kind = kind_label + "_remat";
            } else {
                rep.winning_pass_kind = kind_label;
            }
            rep.best_remat_stage = pr.best_remat.remat_stage_won;
            rep.lrm_fallback_used = false;
            rep.remat_ops_pre_c1_best = pr.best_remat.remat_ops_pre_c1;
            rep.post_s4a_c1_ops_saved_best = pr.best_remat.post_s4a_c1_ops_saved;
            rep.remat_ops_used_best = pr.best_remat.remat_ops_added;
            rep.remat_peak_before_best = pr.best_remat.peak_before;
            rep.remat_peak_after_best = pr.best_remat.peak_after;
        }
    };

    // =========================================================================
    // RegBeam-v5.5 Cold Portfolio (Restored v5.3 Portfolio + 2nd fullk_div_seed Pass):
    //   peak_excess_lambda = 0.0 on all 4 passes + Immediate Post-Stage-4A C1 Ranking!
    //   Pass 0 (fullk_tight,         28%): gate=R, rescue=soft_peak_cap, seed_v=0
    //   Pass 1 (fullk_unconstrained, 24%): gate=soft_peak_cap, rescue=+4, seed_v=2
    //   Pass 2 (fullk_div_seed_a,    26%): alpha-0.15, soft=38, gate=soft_peak_cap, seed_v=1
    //   Pass 3 (fullk_div_seed_b,    22%): seed+31337, alpha+0.10, soft=36, gate=soft_peak_cap, seed_v=3
    //   Pass 4 (two_phase) & Pass 5 (LRM): strictly !have_best emergency backstops!
    // =========================================================================
    {
        // Pass 0: fullk_tight (28% cold budget — exact v5.3 fullk_tight)
        double b0 = std::max(6.0, cfg.cold_time_sec * 0.28);
        auto r0 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, std::max(4, cfg.beam_states)), cfg.branch_per_state,
            cfg.alpha_shared,
            /*peak_excess_lambda=*/0.0,
            /*soft_peak_base=*/34,
            /*soft_peak_end=*/std::max(R - 2, R - 4),
            /*normal_peak_gate=*/R,
            /*rescue_peak_gate=*/cfg.soft_peak_cap,
            0, b0, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r0, "fullk_tight");
    }

    if (elapsed() < cfg.cold_time_sec * 0.58 || !have_best) {
        // Pass 1: fullk_unconstrained (24% cold budget — exact v5.3 fullk_unconstrained)
        double b1 = std::max(6.0, cfg.cold_time_sec * 0.52 - elapsed());
        auto r1 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, std::max(4, cfg.beam_states)), cfg.branch_per_state,
            std::min(0.85, cfg.alpha_shared + 0.25),
            /*peak_excess_lambda=*/0.0,
            /*soft_peak_base=*/42,
            /*soft_peak_end=*/std::max(R - 2, cfg.soft_peak_cap - 4),
            /*normal_peak_gate=*/cfg.soft_peak_cap,
            /*rescue_peak_gate=*/cfg.soft_peak_cap + 4,
            2, b1, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r1, "fullk_unconstrained");
    }

    if (elapsed() < cfg.cold_time_sec * 0.82 || !have_best) {
        // Pass 2: fullk_div_seed_a (26% cold budget — exact v5.3 fullk_div_seed, won 8/10 in v5.3!)
        double b2 = std::max(6.0, cfg.cold_time_sec * 0.78 - elapsed());
        auto r2 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, cfg.beam_states), cfg.branch_per_state,
            std::max(0.20, cfg.alpha_shared - 0.15),
            /*peak_excess_lambda=*/0.0,
            /*soft_peak_base=*/38,
            /*soft_peak_end=*/std::max(R - 2, cfg.soft_peak_cap - 4),
            /*normal_peak_gate=*/cfg.soft_peak_cap,
            /*rescue_peak_gate=*/cfg.soft_peak_cap + 4,
            1, b2, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r2, "fullk_div_seed_a");
    }

    if (elapsed() < cfg.cold_time_sec * 0.96 || !have_best) {
        // Pass 3: fullk_div_seed_b (22% cold budget — alternate seed +31337, seed_v=3, alpha+0.10, soft=36)
        sched_seed += 31337ULL;
        double b3 = std::max(6.0, cfg.cold_time_sec * 0.98 - elapsed());
        auto r3 = run_single_fullk_pass(
            puzzle, engine, cfg,
            std::min(6, cfg.beam_states), cfg.branch_per_state,
            std::min(0.85, cfg.alpha_shared + 0.10),
            /*peak_excess_lambda=*/0.0,
            /*soft_peak_base=*/36,
            /*soft_peak_end=*/std::max(R - 2, cfg.soft_peak_cap - 4),
            /*normal_peak_gate=*/cfg.soft_peak_cap,
            /*rescue_peak_gate=*/cfg.soft_peak_cap + 4,
            3, b3, sched_seed);
        ++rep.cold_passes_completed;
        consider_fullk(r3, "fullk_div_seed_b");
    }


    if (!have_best && cfg.enable_two_phase_epochs && K_total >= 12) {
        // Pass 2: 2-Phase Batched Target Epochs (strictly !have_best backstop)
        for (int split_i = 0; split_i < 2; ++split_i) {
            double rem = std::max(12.0, cfg.cold_time_sec * 1.05 - elapsed());
            if (have_best && rem < 8.0) break;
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
            rep.qr_selected_by_tier,
            &rep.warm_neutral_peak_sheds,
            &rep.clone_merge_wins,
            &rep.clone_merge_ops,
            &rep.clone_resynth_wins,
            &rep.clone_resynth_ops,
            &rep.c3_peak_sheds,
            &rep.phaseA_safe_found,
            &rep.phaseA_safe_accepted,
            &rep.phaseA_safe_ops_saved,
            &rep.phaseB_safe_found,
            &rep.phaseB_safe_accepted,
            &rep.phaseB_safe_ops_saved,
            cfg.enable_overshoot_qr,
            cfg.enable_anchor_shift);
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

// ============================================================================
// v6 GPU-LNS-RegBeam: Multi-Target & Hub-Cluster GPU Ruin-and-Recreate
// ============================================================================

namespace {

bool append_chain_lns(
    const santa2026::Puzzle& puzzle,
    const SsaDag& base_dag,
    const DagLiveness& base_live,
    const CandidateChain& ch,
    SsaDag& out_dag) {
    out_dag = base_dag;
    std::unordered_map<uint64_t, int> val_to_id;
    val_to_id.reserve(base_dag.nodes.size() * 2 + 64);
    // Prefer the existing node with the latest death (tie-break: latest node id)
    // so newly appended steps cause minimal live-range extension across clones.
    for (size_t i = 0; i < base_dag.nodes.size(); ++i) {
        uint64_t v = base_dag.nodes[i].val;
        int nid = static_cast<int>(i);
        auto it = val_to_id.find(v);
        if (it == val_to_id.end()) {
            val_to_id.emplace(v, nid);
        } else {
            int prev_id = it->second;
            int d_new = (i < base_live.death.size()) ? base_live.death[i] : nid;
            int d_old = (static_cast<size_t>(prev_id) < base_live.death.size()) ? base_live.death[prev_id] : prev_id;
            if (d_new > d_old || (d_new == d_old && nid > prev_id)) {
                it->second = nid;
            }
        }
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
        val_to_id[st.out] = nid;
    }
    if (val_to_id.find(ch.target) == val_to_id.end()) return false;
    if (ch.target2 != 0ULL && val_to_id.find(ch.target2) == val_to_id.end()) return false;
    return true;
}

std::vector<uint64_t> compute_program_val_set(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog) {
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    std::vector<uint64_t> regs(static_cast<size_t>(R), 0ULL);
    std::vector<uint64_t> vals;
    vals.reserve(puzzle.starting_values.size() + prog.size());
    for (size_t i = 0; i < puzzle.starting_values.size() && static_cast<int>(i) < R; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        regs[i] = v;
        vals.push_back(v);
    }
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) continue;
        uint64_t out = 0ULL;
        if (eval_op(char_to_op(ins.op), regs[ins.i], regs[ins.j], L, out)) {
            regs[ins.d] = out;
            vals.push_back(out);
        }
    }
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    return vals;
}

double jaccard_similarity_vals(
    const std::vector<uint64_t>& a,
    const std::vector<uint64_t>& b) {
    if (a.empty() && b.empty()) return 1.0;
    size_t i = 0;
    size_t j = 0;
    size_t inter = 0;
    size_t uni = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++inter;
            ++uni;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++uni;
            ++i;
        } else {
            ++uni;
            ++j;
        }
    }
    uni += (a.size() - i) + (b.size() - j);
    return (uni == 0U) ? 1.0 : (static_cast<double>(inter) / static_cast<double>(uni));
}

bool dag_has_clones(const SsaDag& dag) {
    std::unordered_set<uint64_t> seen;
    seen.reserve(dag.nodes.size() * 2 + 16);
    for (const auto& nd : dag.nodes) {
        if (!seen.insert(nd.val).second) return true;
    }
    return false;
}

int count_freed_ops_for_mask(
    const SsaDag& dag,
    const DagReachability& dr,
    const TargetBitset& mask) {
    int freed = 0;
    const int N = static_cast<int>(dag.nodes.size());
    for (int u = dag.n_starts; u < N; ++u) {
        if (!dr.reach[u].has_outside(mask)) ++freed;
    }
    return freed;
}

std::vector<int> mask_to_indices(const TargetBitset& mask, int NT) {
    std::vector<int> out;
    for (int ti = 0; ti < NT; ++ti) {
        if (mask.test(ti)) out.push_back(ti);
    }
    return out;
}

bool propose_lns_ruin_subset(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    LnsNeighborhood nb,
    int nb_call_idx,
    std::unordered_set<uint64_t>& seen_ruin_keys,
    std::mt19937_64& rng,
    LnsRuinResult& out_ruin) {
    const int NT = static_cast<int>(dr.unique_targets.size());
    std::vector<int> nonstart_targets;
    nonstart_targets.reserve(static_cast<size_t>(NT));
    for (int ti = 0; ti < NT; ++ti) {
        if (dr.target_node[ti] >= cur_dag.n_starts) {
            nonstart_targets.push_back(ti);
        }
    }
    const int n_ns = static_cast<int>(nonstart_targets.size());
    if (n_ns < 3) return false;

    // Non-start targets sorted by topological birth node index
    std::vector<int> birth_order = nonstart_targets;
    std::sort(birth_order.begin(), birth_order.end(), [&](int a, int b) {
        return dr.target_node[a] < dr.target_node[b];
    });
    std::vector<int> birth_pos(static_cast<size_t>(NT), -1);
    for (int pos = 0; pos < n_ns; ++pos) birth_pos[birth_order[pos]] = pos;

    auto try_accept_indices = [&](const std::vector<int>& idxs) -> bool {
        if (idxs.size() < 2U) return false;
        TargetBitset mask;
        mask.reset(NT);
        for (int ti : idxs) {
            if (ti >= 0 && ti < NT && dr.target_node[ti] >= cur_dag.n_starts) mask.set(ti);
        }
        int m_cnt = mask.popcount();
        if (m_cnt < 2 || m_cnt > std::min(12, n_ns - 1)) return false;
        uint64_t key = mask.hash();
        if (seen_ruin_keys.count(key)) return false;

        LnsRuinResult cand = ruin_target_subset(puzzle, cur_dag, dr, mask_to_indices(mask, NT));
        if (!cand.valid) return false;
        int m_miss = static_cast<int>(cand.R_T_missing.size());
        if (m_miss < 2 || cand.freed_ops < m_miss + 2) return false;
        seen_ruin_keys.insert(key);
        out_ruin = std::move(cand);
        return true;
    };

    if (nb == LNS_HUB_CLUSTER) {
        struct HubCand {
            TargetBitset mask;
            int freed;
            int m;
            double score;
        };
        std::vector<HubCand> hubs;
        std::unordered_set<uint64_t> local_seen;
        const int N = static_cast<int>(cur_dag.nodes.size());
        const int max_hub_m = std::min(11, n_ns - 1);

        for (int u = cur_dag.n_starts; u < N; ++u) {
            int pc = dr.reach[u].popcount();
            if (pc < 2 || pc > max_hub_m) continue;
            uint64_t h = dr.reach[u].hash();
            if (!local_seen.insert(h).second) continue;
            int freed = count_freed_ops_for_mask(cur_dag, dr, dr.reach[u]);
            if (freed < pc + 2) continue;
            double sc = static_cast<double>(freed) / static_cast<double>(pc);
            if (pc >= 3 && pc <= 6) sc += 0.25;
            hubs.push_back(HubCand{dr.reach[u], freed, pc, sc});
        }

        // Also build expanded hub clusters from top 2..3-target hubs by adding 1..2 topologically adjacent targets
        std::sort(hubs.begin(), hubs.end(), [](const HubCand& a, const HubCand& b) {
            if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
            return a.freed > b.freed;
        });

        std::vector<HubCand> expanded;
        const size_t base_n = std::min<size_t>(hubs.size(), 16U);
        for (size_t hi = 0; hi < base_n; ++hi) {
            if (hubs[hi].m > 4 || hubs[hi].m + 2 > max_hub_m) continue;
            auto idxs = mask_to_indices(hubs[hi].mask, NT);
            int min_p = n_ns;
            int max_p = -1;
            for (int ti : idxs) {
                if (birth_pos[ti] >= 0) {
                    min_p = std::min(min_p, birth_pos[ti]);
                    max_p = std::max(max_p, birth_pos[ti]);
                }
            }
            for (int add_n = 1; add_n <= 2; ++add_n) {
                TargetBitset em = hubs[hi].mask;
                int added = 0;
                for (int d = 1; d < n_ns && added < add_n; ++d) {
                    if (max_p + d < n_ns && !em.test(birth_order[max_p + d])) {
                        em.set(birth_order[max_p + d]);
                        ++added;
                    }
                    if (added < add_n && min_p - d >= 0 && !em.test(birth_order[min_p - d])) {
                        em.set(birth_order[min_p - d]);
                        ++added;
                    }
                }
                int pc = em.popcount();
                if (pc < 3 || pc > max_hub_m) continue;
                uint64_t eh = em.hash();
                if (!local_seen.insert(eh).second) continue;
                int freed = count_freed_ops_for_mask(cur_dag, dr, em);
                if (freed < pc + 2) continue;
                double sc = static_cast<double>(freed) / static_cast<double>(pc) + 0.15;
                expanded.push_back(HubCand{em, freed, pc, sc});
            }
        }
        for (auto& ec : expanded) hubs.push_back(std::move(ec));

        std::sort(hubs.begin(), hubs.end(), [](const HubCand& a, const HubCand& b) {
            if (std::abs(a.score - b.score) > 1e-6) return a.score > b.score;
            return a.freed > b.freed;
        });

        // Filter to unseen hubs and pick top (or randomized top-3 on later calls)
        std::vector<size_t> unseen_idx;
        for (size_t i = 0; i < hubs.size(); ++i) {
            if (!seen_ruin_keys.count(hubs[i].mask.hash())) unseen_idx.push_back(i);
        }
        if (unseen_idx.empty()) return false;

        size_t pick_pool = (nb_call_idx == 0) ? 1U : std::min<size_t>(3U, unseen_idx.size());
        size_t start_off = static_cast<size_t>(rng() % pick_pool);
        for (size_t k = 0; k < unseen_idx.size(); ++k) {
            size_t ui = unseen_idx[(start_off + k) % unseen_idx.size()];
            if (try_accept_indices(mask_to_indices(hubs[ui].mask, NT))) return true;
        }
        return false;
    }

    if (nb == LNS_WORST_M) {
        static constexpr int kSizesBig[4] = {4, 6, 8, 10};
        static constexpr int kSizesSmall[4] = {3, 4, 6, 8};
        const int cur_ops = static_cast<int>(cur_dag.nodes.size()) - cur_dag.n_starts;
        const bool small_mode = (cur_ops <= 165 || n_ns <= 14);
        const int* sizes = small_mode ? kSizesSmall : kSizesBig;
        const int max_m = std::min(small_mode ? 8 : 12, n_ns - 1);
        const int min_m = (n_ns <= 4) ? 2 : 3;
        if (max_m < min_m) return false;

        for (int attempt = 0; attempt < 16; ++attempt) {
            int M = std::clamp(sizes[(nb_call_idx + attempt) % 4], min_m, max_m);
            std::vector<std::pair<double, int>> ranked;
            ranked.reserve(static_cast<size_t>(n_ns));
            std::uniform_real_distribution<double> noise_dist(0.82, 1.18);
            for (int ti : nonstart_targets) {
                double mult = (attempt == 0 && nb_call_idx < 4) ? 1.0 : noise_dist(rng);
                ranked.push_back({dr.amort_cost[ti] * mult, ti});
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                if (std::abs(a.first - b.first) > 1e-9) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int> chosen;
            chosen.reserve(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) chosen.push_back(ranked[i].second);
            if (try_accept_indices(chosen)) return true;
        }
        return false;
    }

    if (nb == LNS_EARLY_EPOCH) {
        static constexpr int kEarlySizes[3] = {6, 8, 10};
        const int max_m = std::min(12, n_ns - 2);
        if (max_m < 3) return false;

        for (int attempt = 0; attempt < 16; ++attempt) {
            int M = std::clamp(kEarlySizes[(nb_call_idx + attempt) % 3], 3, max_m);
            std::vector<int> chosen;
            chosen.reserve(static_cast<size_t>(M));
            if (attempt < 5) {
                int shift = std::min(attempt, std::max(0, n_ns - M - 1));
                for (int i = 0; i < M; ++i) chosen.push_back(birth_order[shift + i]);
            } else {
                int pool_sz = std::min(n_ns - 1, M + 5);
                std::vector<int> pool(birth_order.begin(), birth_order.begin() + pool_sz);
                std::shuffle(pool.begin(), pool.end(), rng);
                chosen.assign(pool.begin(), pool.begin() + M);
            }
            if (try_accept_indices(chosen)) return true;
        }
        return false;
    }

    // LNS_TOPO_WINDOW
    {
        static constexpr int kWinSizes[3] = {4, 6, 8};
        const int max_m = std::min(10, n_ns - 2);
        if (max_m < 3) return false;

        for (int attempt = 0; attempt < 24; ++attempt) {
            int M = std::clamp(kWinSizes[(nb_call_idx + attempt) % 3], 3, max_m);
            int max_start = std::max(0, n_ns - M);
            int start = (max_start == 0) ? 0 : static_cast<int>(rng() % static_cast<uint64_t>(max_start + 1));
            std::vector<int> chosen;
            chosen.reserve(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) chosen.push_back(birth_order[start + i]);
            if (try_accept_indices(chosen)) return true;
        }
        return false;
    }
}

}  // namespace

DagReachability compute_dag_reachability(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag) {
    DagReachability dr;
    dr.unique_targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) dr.unique_targets.push_back(static_cast<uint64_t>(t));
    std::sort(dr.unique_targets.begin(), dr.unique_targets.end());
    dr.unique_targets.erase(
        std::unique(dr.unique_targets.begin(), dr.unique_targets.end()),
        dr.unique_targets.end());

    const int NT = static_cast<int>(dr.unique_targets.size());
    const int N = static_cast<int>(dag.nodes.size());

    std::unordered_map<uint64_t, int> target_to_idx;
    target_to_idx.reserve(static_cast<size_t>(NT) * 2 + 8);
    for (int ti = 0; ti < NT; ++ti) target_to_idx[dr.unique_targets[ti]] = ti;

    dr.target_node.assign(static_cast<size_t>(NT), -1);
    dr.reach.resize(static_cast<size_t>(N));
    for (int u = 0; u < N; ++u) dr.reach[u].reset(NT);

    // Match run_dce: root the earliest node realizing each unique target
    for (int u = 0; u < N; ++u) {
        auto it = target_to_idx.find(dag.nodes[u].val);
        if (it != target_to_idx.end() && dr.target_node[it->second] < 0) {
            dr.target_node[it->second] = u;
            dr.reach[u].set(it->second);
        }
    }

    // Backward reachability propagation
    for (int u = N - 1; u >= 0; --u) {
        if (dag.nodes[u].is_start || dr.reach[u].empty()) continue;
        int a = dag.nodes[u].pred_a;
        int b = dag.nodes[u].pred_b;
        if (a >= 0 && a < u) dr.reach[a].or_with(dr.reach[u]);
        if (b >= 0 && b < u) dr.reach[b].or_with(dr.reach[u]);
    }

    dr.amort_cost.assign(static_cast<size_t>(NT), 0.0);
    for (int u = dag.n_starts; u < N; ++u) {
        int pc = dr.reach[u].popcount();
        if (pc <= 0) continue;
        double share = 1.0 / static_cast<double>(pc);
        for (int ti = 0; ti < NT; ++ti) {
            if (dr.reach[u].test(ti)) dr.amort_cost[ti] += share;
        }
    }
    return dr;
}

LnsRuinResult ruin_target_subset(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    const std::vector<int>& ruined_target_indices) {
    (void)puzzle;
    LnsRuinResult res;
    const int N = static_cast<int>(cur_dag.nodes.size());
    const int S = cur_dag.n_starts;
    const int NT = static_cast<int>(dr.unique_targets.size());
    if (N <= S || NT <= 0 || static_cast<int>(dr.reach.size()) != N) return res;

    TargetBitset ruin_mask;
    ruin_mask.reset(NT);
    for (int ti : ruined_target_indices) {
        if (ti >= 0 && ti < NT && dr.target_node[ti] >= S) {
            ruin_mask.set(ti);
        }
    }
    if (ruin_mask.empty()) return res;

    std::vector<uint8_t> keep(static_cast<size_t>(N), 0U);
    for (int u = 0; u < S && u < N; ++u) keep[u] = 1U;
    int freed_hubs = 0;
    for (int u = S; u < N; ++u) {
        if (dr.reach[u].has_outside(ruin_mask)) {
            keep[u] = 1U;
        } else {
            if (dr.reach[u].popcount() >= 2) ++freed_hubs;
        }
    }

    res.kept_dag.n_starts = S;
    res.kept_dag.nodes.clear();
    res.kept_dag.nodes.reserve(static_cast<size_t>(N));
    std::vector<int> remap(static_cast<size_t>(N), -1);
    for (int u = 0; u < N; ++u) {
        if (!keep[u]) continue;
        SsaNode nd = cur_dag.nodes[u];
        if (!nd.is_start) {
            if (nd.pred_a < 0 || nd.pred_b < 0 || remap[nd.pred_a] < 0 || remap[nd.pred_b] < 0) {
                return LnsRuinResult{};
            }
            nd.pred_a = remap[nd.pred_a];
            nd.pred_b = remap[nd.pred_b];
        }
        remap[u] = static_cast<int>(res.kept_dag.nodes.size());
        res.kept_dag.nodes.push_back(nd);
    }

    res.K_kept.reserve(res.kept_dag.nodes.size());
    for (const auto& nd : res.kept_dag.nodes) res.K_kept.push_back(nd.val);
    std::sort(res.K_kept.begin(), res.K_kept.end());
    res.K_kept.erase(std::unique(res.K_kept.begin(), res.K_kept.end()), res.K_kept.end());

    for (int ti = 0; ti < NT; ++ti) {
        uint64_t t = dr.unique_targets[ti];
        if (!std::binary_search(res.K_kept.begin(), res.K_kept.end(), t)) {
            res.R_T_missing.push_back(t);
        }
    }

    res.ruined_target_indices = mask_to_indices(ruin_mask, NT);
    res.cur_ops = N - S;
    res.kept_ops = static_cast<int>(res.kept_dag.nodes.size()) - S;
    res.freed_ops = res.cur_ops - res.kept_ops;
    res.freed_shared_hubs = freed_hubs;
    res.valid = !res.R_T_missing.empty();
    return res;
}

// v6.4 Mode 2B DCE-First Macro-Suffix Ruin: cuts the DAG at prefix_frac of non-start
// nodes, rips ALL suffix targets (up to max_rip_targets, keeping the latest births),
// and runs exact backward DCE on the kept prefix so dead prefix cones are freed before
// joint GPU RegBeam re-synthesis of the ripped targets.
LnsRuinResult ruin_macro_suffix_dce(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    double prefix_frac,
    int max_rip_targets) {
    LnsRuinResult res;
    const int N = static_cast<int>(cur_dag.nodes.size());
    const int S = cur_dag.n_starts;
    const int NT = static_cast<int>(dr.unique_targets.size());
    if (N <= S || NT <= 0 || static_cast<int>(dr.reach.size()) != N) return res;

    std::vector<int> nonstart_targets;
    nonstart_targets.reserve(static_cast<size_t>(NT));
    for (int ti = 0; ti < NT; ++ti) {
        if (dr.target_node[ti] >= S) nonstart_targets.push_back(ti);
    }
    const int n_ns = static_cast<int>(nonstart_targets.size());
    if (n_ns < 4) return res;

    std::sort(nonstart_targets.begin(), nonstart_targets.end(), [&](int a, int b) {
        return dr.target_node[a] < dr.target_node[b];
    });

    const double frac = std::clamp(prefix_frac, 0.20, 0.85);
    const int cut_node = S + static_cast<int>(std::lround(frac * static_cast<double>(N - S)));

    std::vector<int> ripped;
    for (int ti : nonstart_targets) {
        if (dr.target_node[ti] >= cut_node) ripped.push_back(ti);
    }
    if (static_cast<int>(ripped.size()) > max_rip_targets) {
        ripped.erase(ripped.begin(), ripped.end() - max_rip_targets);
    }
    if (ripped.size() < 3U) return res;

    res = ruin_target_subset(puzzle, cur_dag, dr, ripped);
    if (!res.valid) return LnsRuinResult{};

    res.prefix_ops_before_dce = N - S;
    res.prefix_dce_freed = res.freed_ops;
    res.suffix_cut_frac = frac;

    // Mode 2B safety pass: exact backward DCE on the kept prefix DAG (idempotent when
    // ruin already stripped every dead cone; frees any residual dead prefix ops).
    SsaDag dced = run_dce(puzzle, res.kept_dag);
    int dced_ops = static_cast<int>(dced.nodes.size()) - dced.n_starts;
    if (dced_ops < res.kept_ops) {
        res.prefix_dce_freed += res.kept_ops - dced_ops;
        res.kept_dag = std::move(dced);
        res.kept_ops = dced_ops;
        res.freed_ops = res.cur_ops - res.kept_ops;
        res.K_kept.clear();
        res.K_kept.reserve(res.kept_dag.nodes.size());
        for (const auto& nd : res.kept_dag.nodes) res.K_kept.push_back(nd.val);
        std::sort(res.K_kept.begin(), res.K_kept.end());
        res.K_kept.erase(std::unique(res.K_kept.begin(), res.K_kept.end()), res.K_kept.end());
    }
    return res;
}

// v6.4 Dual-Hub Coupled LNS Ruin: rips TWO top coupled hubs simultaneously
// (8..14 targets) prioritizing positive cross-hub target synergy, escaping the
// cross-hub local minima that single-hub v6.3 cannot.
LnsRuinResult ruin_dual_hub_coupled(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    int call_idx,
    std::unordered_set<uint64_t>& seen_ruin_keys,
    std::mt19937_64& rng,
    int max_rip_targets) {
    LnsRuinResult res;
    const int NT = static_cast<int>(dr.unique_targets.size());
    const int N = static_cast<int>(cur_dag.nodes.size());
    const int S = cur_dag.n_starts;
    if (N <= S || NT <= 0 || static_cast<int>(dr.reach.size()) != N) return res;

    const int min_m = 6;
    const int max_m = std::clamp(max_rip_targets, min_m, std::min(14, std::max(min_m, NT - 1)));
    const int hub_pc_cap = std::max(2, max_m / 2);

    struct HubCand {
        TargetBitset mask;
        int pc;
        int freed;
        double sc;
    };
    std::vector<HubCand> hubs;
    std::unordered_set<uint64_t> local_seen;
    for (int u = S; u < N; ++u) {
        int pc = dr.reach[u].popcount();
        if (pc < 2 || pc > hub_pc_cap) continue;
        if (!local_seen.insert(dr.reach[u].hash()).second) continue;
        int freed = count_freed_ops_for_mask(cur_dag, dr, dr.reach[u]);
        double sc = static_cast<double>(freed) / static_cast<double>(pc);
        if (pc >= 3 && pc <= 6) sc += 0.25;
        hubs.push_back(HubCand{dr.reach[u], pc, freed, sc});
    }
    if (hubs.size() < 2U) return res;
    std::sort(hubs.begin(), hubs.end(), [](const HubCand& a, const HubCand& b) {
        return a.sc > b.sc;
    });

    struct PairCand {
        TargetBitset umask;
        int um;
        int syn;
        double sc;
    };
    std::vector<PairCand> pairs;
    const size_t pool = std::min<size_t>(hubs.size(), 12U);
    for (size_t i = 0; i < pool; ++i) {
        for (size_t j = i + 1; j < pool; ++j) {
            TargetBitset um = hubs[i].mask;
            um.or_with(hubs[j].mask);
            int um_cnt = um.popcount();
            if (um_cnt < min_m || um_cnt > max_m) continue;
            if (seen_ruin_keys.count(um.hash())) continue;
            int syn = 0;
            for (int ti = 0; ti < NT; ++ti) {
                if (hubs[i].mask.test(ti) && hubs[j].mask.test(ti)) ++syn;
            }
            double sc = static_cast<double>(hubs[i].freed + hubs[j].freed) / static_cast<double>(um_cnt)
                      + 0.30 * static_cast<double>(syn);
            pairs.push_back(PairCand{um, um_cnt, syn, sc});
        }
    }
    if (pairs.empty()) return res;
    std::sort(pairs.begin(), pairs.end(), [](const PairCand& a, const PairCand& b) {
        if (std::abs(a.sc - b.sc) > 1e-6) return a.sc > b.sc;
        return a.um > b.um;
    });

    size_t pick_pool = (call_idx == 0) ? 1U : std::min<size_t>(3U, pairs.size());
    size_t start_off = static_cast<size_t>(rng() % pick_pool);
    for (size_t k = 0; k < pairs.size(); ++k) {
        const PairCand& cand = pairs[(start_off + k) % pairs.size()];
        std::vector<int> idxs = mask_to_indices(cand.umask, NT);
        LnsRuinResult r = ruin_target_subset(puzzle, cur_dag, dr, idxs);
        if (!r.valid) continue;
        int m_miss = static_cast<int>(r.R_T_missing.size());
        if (m_miss < 3 || r.freed_ops < m_miss) continue;
        seen_ruin_keys.insert(cand.umask.hash());
        r.dual_hub_synergy = cand.syn;
        return r;
    }
    return res;
}

// v6.4 Overshoot-QR + Exact Small-Divisor Factor-Down chain proposals (T' = T * d <= L,
// closed via QR then T = T' / d adds exactly 1 division op; batch shifts live in the engine).
void propose_factor_down_d2_chains(
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& T_rem,
    uint64_t L,
    int max_ops,
    GpuRegBeamEngine& engine,
    std::vector<CandidateChain>& out_chains) {
    (void)sorted_K;
    (void)L;
    if (T_rem.empty() || max_ops < 3) return;
    QRConfig qrcfg;
    qrcfg.max_chains_out = 4;
    qrcfg.strict_cap_ops = max_ops;
    qrcfg.max_d2_work = 24000000ULL;
    qrcfg.enable_qr_d1 = true;
    qrcfg.enable_qr_d2 = false;
    qrcfg.enable_d1_shifts = false;
    qrcfg.enable_overshoot_qr = true;
    qrcfg.enable_anchor_shift = false;
    std::vector<std::vector<CandidateChain>> per_t;
    engine.run_batch_qr_stream(T_rem, max_ops, qrcfg, per_t);
    for (auto& bucket : per_t) {
        for (auto& ch : bucket) {
            if (ch.is_factor_down || ch.is_overshoot_qr) {
                out_chains.push_back(std::move(ch));
            }
        }
    }
}

// v6.4 High-Anchor Shifted Bilinear Closer: probes T' = |T - H| and T' = T + H <= L for the
// top high-bit registers H in K_high into the QR/D1/D2 bilinear tables so RegBeam spots
// 3-5 op closures of the form T = u * q +- r (+- H).
void propose_high_anchor_shifted_chains(
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& T_rem,
    uint64_t L,
    int max_ops,
    GpuRegBeamEngine& engine,
    std::vector<CandidateChain>& out_chains) {
    (void)sorted_K;
    (void)L;
    if (T_rem.empty() || max_ops < 3) return;
    QRConfig qrcfg;
    qrcfg.max_chains_out = 4;
    qrcfg.strict_cap_ops = max_ops;
    qrcfg.enable_qr_d1 = true;
    qrcfg.enable_qr_d2 = false;
    qrcfg.enable_d1_shifts = false;
    qrcfg.enable_overshoot_qr = true;
    qrcfg.enable_anchor_shift = true;
    std::vector<std::vector<CandidateChain>> per_t;
    engine.run_anchor_shift_qr_batch(T_rem, max_ops, qrcfg, per_t);
    for (auto& bucket : per_t) {
        for (auto& ch : bucket) {
            out_chains.push_back(std::move(ch));
        }
    }
}

LnsRecreateResult recreate_subset_on_kept_dag(
    const santa2026::Puzzle& puzzle,
    const LnsRuinResult& ruin,
    int cur_best_ops,
    int cur_best_peak,
    GpuRegBeamEngine& engine,
    const LnsConfig& cfg,
    uint64_t iter_seed,
    uint64_t& sched_seed) {
    LnsRecreateResult res;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    if (!ruin.valid || ruin.R_T_missing.empty()) return res;

    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const int R = puzzle.registers;
    const int M = static_cast<int>(ruin.R_T_missing.size());
    std::unordered_set<uint64_t> missing_set(ruin.R_T_missing.begin(), ruin.R_T_missing.end());
    const int max_bits = bit_len(ruin.R_T_missing.back());

    const int beam_states = (M <= 6) ? cfg.beam_states_small_m : cfg.beam_states;
    const int branch_per_state = cfg.branch_per_state;
    const double alpha_shared = cfg.alpha_shared;
    const double peak_excess_lambda = (cur_best_peak >= R - 1) ? 0.85 : 0.35;
    const int normal_peak_gate = std::max(R + 10, cfg.soft_peak_cap);
    const int rescue_peak_gate = normal_peak_gate + 6;
    const int seed_offset = static_cast<int>(iter_seed & 0x7FFFULL);

    std::vector<std::vector<DagBeamState>> beam(static_cast<size_t>(M + 1));

    // Layer 0: exact kept_dag + R_T_missing
    {
        DagBeamState init_st;
        init_st.dag = ruin.kept_dag;
        init_st.K = ruin.K_kept;
        init_st.T_rem = ruin.R_T_missing;
        init_st.ops = ruin.kept_ops;
        DagLiveness dl0 = compute_dag_liveness(init_st.dag);
        init_st.peak_live = std::min(dl0.peak, cur_best_peak > 0 ? cur_best_peak : dl0.peak);
        init_st.est_rem = estimate_remaining_ops(init_st.K, init_st.T_rem);
        beam[0].push_back(std::move(init_st));
    }

    const double beam_budget = std::max(2.5, cfg.iter_budget_sec * 0.78);

    for (int k = 0; k < M; ++k) {
        auto& layer = beam[k];
        if (layer.empty()) continue;

        double time_left = beam_budget - elapsed();
        int layers_left = std::max(1, M - k);
        double sec_per_layer = time_left / static_cast<double>(layers_left);
        int W_eff = beam_states;
        if (sec_per_layer < 0.30) W_eff = std::min(W_eff, 1);
        else if (sec_per_layer < 0.65) W_eff = std::min(W_eff, 2);
        else if (sec_per_layer < 1.15) W_eff = std::min(W_eff, 4);

        const double soft_pk = static_cast<double>(std::max(R - 4, cur_best_peak - 2)) +
            static_cast<double>(std::max(0, R - std::max(R - 4, cur_best_peak - 2))) *
            (static_cast<double>(k) / static_cast<double>(std::max(1, M)));

        std::sort(layer.begin(), layer.end(), [&](const DagBeamState& a, const DagBeamState& b) {
            double fa = compute_effective_beam_cost(a.ops, a.est_rem, a.peak_live, R, peak_excess_lambda, soft_pk);
            double fb = compute_effective_beam_cost(b.ops, b.est_rem, b.peak_live, R, peak_excess_lambda, soft_pk);
            if (std::abs(fa - fb) > 1e-6) return fa < fb;
            if (a.peak_live != b.peak_live) return a.peak_live < b.peak_live;
            return a.ops < b.ops;
        });

        std::vector<DagBeamState> pruned;
        pruned.reserve(static_cast<size_t>(W_eff));
        std::unordered_set<uint64_t> seen_states;
        for (auto& st : layer) {
            if (static_cast<int>(pruned.size()) >= W_eff) break;
            // Critical LNS pruning: discard hopeless states early
            if (cur_best_ops > 0) {
                if (st.ops + static_cast<int>(st.T_rem.size()) > cur_best_ops + 4) continue;
                double heur_slack = 8.0 + static_cast<double>(std::max(0, static_cast<int>(st.T_rem.size()) - 4));
                if (k >= 1 && (static_cast<double>(st.ops) + st.est_rem > static_cast<double>(cur_best_ops) + heur_slack)) {
                    continue;
                }
            }
            uint64_t fp = hash_t_rem(st.T_rem) ^ splitmix64(hash_k_set(st.K));
            if (!seen_states.insert(fp).second) continue;
            pruned.push_back(std::move(st));
        }
        layer.clear();
        if (pruned.empty()) continue;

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

            // Dynamic per-target op cap based on remaining budget vs cur_best_ops
            int dyn_budget_cap = (max_bits >= 55) ? 8 : ((max_bits >= 45) ? 7 : 6);
            if (cur_best_ops > 0) {
                int rem_allow = (cur_best_ops + 5) - st.ops - (static_cast<int>(T_rem.size()) - 1);
                if (rem_allow < 2) continue;
                dyn_budget_cap = std::min(dyn_budget_cap, rem_allow);
            }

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

            // 2) Batched Multi-Target D2 +- D3 & D2*K +- D3 & (D2 +- D3)/K when |K| <= 56
            if (engine.is_d3_active() && cheap_targets < 3) {
                std::vector<std::vector<CandidateChain>> batch_out;
                int b_max_ops = std::min(dyn_budget_cap, (max_bits >= 55) ? 7 : 6);
                if (b_max_ops >= 3) {
                    engine.run_batch_d2_d3_stream(T_rem, b_max_ops, cfg.stream_range_radius, 3, batch_out);
                    for (auto& bucket : batch_out) {
                        for (auto& ch : bucket) record_single(std::move(ch));
                    }
                }
            }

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
                if (((ti + static_cast<size_t>(k) + static_cast<size_t>(seed_offset)) % 4U) == 0U) prio -= 3.0;
                trank.push_back(TProbeRank{ti, prio});
            }
            std::sort(trank.begin(), trank.end(), [](const TProbeRank& a, const TProbeRank& b) {
                return a.prio < b.prio;
            });

            // 2b) Multi-Target QR-Product-MITM (k_stream_qr_d1 + k_stream_qr_d2)
            if (cfg.enable_qr_mitm && !trank.empty() &&
                (best_single_cost >= 3 || static_cast<int>(best_single_by_T.size()) < branch_per_state) &&
                sec_per_layer >= 0.20) {
                std::vector<uint64_t> qr_targets;
                qr_targets.reserve(std::min<size_t>(trank.size(), 16U));
                for (size_t qi = 0; qi < trank.size() && qr_targets.size() < 16U; ++qi) {
                    qr_targets.push_back(T_rem[trank[qi].idx]);
                }
                int qr_cap = std::min(dyn_budget_cap, (max_bits >= 55) ? 7 : ((max_bits >= 45) ? 6 : 5));
                if (qr_cap >= 3) {
                    QRConfig qrcfg;
                    qrcfg.max_chains_out = 4;
                    qrcfg.strict_cap_ops = qr_cap;
                    qrcfg.max_d2_work = (sec_per_layer >= 0.85) ? 48000000ULL : 24000000ULL;
                    qrcfg.enable_qr_d1 = true;
                    qrcfg.enable_qr_d2 = true;
                    qrcfg.enable_d1_shifts = false;
                    qrcfg.enable_overshoot_qr = cfg.enable_overshoot_qr;
                    qrcfg.enable_anchor_shift = cfg.enable_anchor_shift;
                    std::vector<std::vector<CandidateChain>> qr_out;
                    engine.run_batch_qr_stream(qr_targets, qr_cap, qrcfg, qr_out);
                    for (auto& bucket : qr_out) {
                        for (auto& ch : bucket) {
                            best_single_cost = std::min(best_single_cost, ch.net_ops);
                            record_single(std::move(ch));
                        }
                    }
                }
            }

            // 2c) v6.4 Overshoot-QR + Exact Small-Divisor Factor-Down lifts (T' = T * d <= L, T = T' / d)
            if (cfg.enable_overshoot_qr && !trank.empty() && sec_per_layer >= 0.18) {
                std::vector<CandidateChain> fd_cands;
                propose_factor_down_d2_chains(
                    cur_K, T_rem, L, std::min(dyn_budget_cap + 1, 8), engine, fd_cands);
                for (auto& ch : fd_cands) {
                    best_single_cost = std::min(best_single_cost, ch.net_ops);
                    record_single(std::move(ch));
                }
            }

            // 2d) v6.4 High-Anchor Shifted Bilinear QR closer (T' = |T - H| and T + H <= L for H in K_high)
            if (cfg.enable_anchor_shift && !trank.empty() && sec_per_layer >= 0.18) {
                std::vector<CandidateChain> as_cands;
                propose_high_anchor_shifted_chains(
                    cur_K, T_rem, L, std::min(dyn_budget_cap + 1, 8), engine, as_cands);
                for (auto& ch : as_cands) {
                    best_single_cost = std::min(best_single_cost, ch.net_ops);
                    record_single(std::move(ch));
                }
            }

            // 3) GPU Backward Peel Beam
            if (best_single_cost >= 3 || static_cast<int>(best_single_by_T.size()) < branch_per_state) {
                int m_probe = cfg.probe_targets;
                if (sec_per_layer < 0.60) m_probe = std::min(m_probe, 3);
                else if (sec_per_layer < 1.10) m_probe = std::min(m_probe, 4);
                if (best_single_cost <= 3) m_probe = std::min(m_probe, 3);
                m_probe = std::min<int>(m_probe, static_cast<int>(trank.size()));

                for (int pi_t = 0; pi_t < m_probe; ++pi_t) {
                    uint64_t T = T_rem[trank[pi_t].idx];
                    int cur_best_T = dyn_budget_cap + 1;
                    auto it = best_single_by_T.find(T);
                    if (it != best_single_by_T.end()) cur_best_T = it->second.net_ops;
                    int cap = std::min(dyn_budget_cap, cur_best_T - 1);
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

            // 4) Full-D2(K) Streaming MITM + LargeDiv d>10 + Shifted QR-D1
            if (!engine.is_d3_active() &&
                (best_single_cost >= 4 || static_cast<int>(best_single_by_T.size()) < 2) &&
                sec_per_layer >= 0.35) {
                int m_stream = (sec_per_layer >= 0.85) ? 2 : 1;
                m_stream = std::min<int>(m_stream, static_cast<int>(trank.size()));
                const int s_cap_max = std::min(dyn_budget_cap, (max_bits >= 55) ? 7 : 6);
                for (int si_t = 0; si_t < m_stream; ++si_t) {
                    uint64_t T = T_rem[trank[si_t].idx];
                    auto it = best_single_by_T.find(T);
                    int cur_best_T = (it != best_single_by_T.end()) ? it->second.net_ops : (s_cap_max + 1);
                    int cap = std::min(s_cap_max, cur_best_T - 1);
                    if (cap < 4) continue;

                    StreamConfig scfg;
                    scfg.max_shift_targets = (sec_per_layer >= 0.85) ? 28 : 16;
                    scfg.max_large_div_k = cfg.enable_large_div_d10 ? 14 : 0;
                    scfg.max_large_div_d1 = cfg.enable_large_div_d10 ? 6 : 0;
                    scfg.enable_large_div_d10 = cfg.enable_large_div_d10;
                    scfg.range_radius = 48;
                    scfg.max_chains_out = 6;
                    scfg.enable_d2_addsub = true;
                    scfg.enable_d2_shift = true;
                    scfg.enable_d2_mulk = (cap >= 6);
                    scfg.enable_7op_mulk = (cap >= 7 && max_bits >= 55 && sec_per_layer >= 0.85);
                    scfg.enable_qr_d1 = cfg.enable_qr_mitm;
                    scfg.enable_qr_d2 = false;
                    scfg.enable_qr_d1_shifts = cfg.enable_qr_mitm;

                    std::vector<CandidateChain> scands;
                    engine.run_full_d2_stream(T, cap, scfg, scands);
                    for (auto& ch : scands) {
                        best_single_cost = std::min(best_single_cost, ch.net_ops);
                        record_single(std::move(ch));
                    }
                    if (best_single_cost <= 3 && static_cast<int>(best_single_by_T.size()) >= branch_per_state) {
                        break;
                    }
                }
            }

            // 5) 2-Target Joint Pair Proposals
            if (T_rem.size() >= 2U && k + 2 <= M) {
                propose_joint_pair_steps(cur_K, T_rem, L, best_single_by_T, engine, all_cands);
            }

            // 6) Deep fallback ONLY if no candidate found
            if (all_cands.empty()) {
                uint64_t T_fb = T_rem.front();
                std::vector<CandidateChain> deep_c;
                BeamConfig dcfg;
                dcfg.beam_width = std::min(65536, cfg.beam_width);
                dcfg.expand_width = std::min(32768, cfg.expand_width);
                dcfg.max_chains_out = 3;
                dcfg.enable_large_div_d1_interm = cfg.enable_large_div_d10;
                dcfg.stop_on_strict_win = true;
                engine.run_backward_beam(T_fb, std::min(9, dyn_budget_cap + 2), dcfg, deep_c);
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

            // 7) Score & expand top-B distinct branches with peak-aware effective-cost ranking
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
                double lpen = 0.005 * static_cast<double>(chain_liveness_penalty(ch, cur_live, last_step, R));
                scored.push_back(ScoredCand{ci, sc + lpen, ch.net_ops});
            }
            std::sort(scored.begin(), scored.end(), [](const ScoredCand& a, const ScoredCand& b) {
                if (std::abs(a.score - b.score) > 1e-6) return a.score < b.score;
                return a.net_ops < b.net_ops;
            });

            int max_branches = branch_per_state;
            if (W_eff <= 2) max_branches = std::min(max_branches, 2);

            struct EvalBranch {
                size_t cand_idx;
                SsaDag cand_dag;
                int new_pk;
                double eff_score;
            };
            std::vector<EvalBranch> eval_pool;
            int pool_cap = std::max(max_branches * 3, 8);
            if (sec_per_layer < 0.35) pool_cap = std::min(pool_cap, 4);
            else if (sec_per_layer < 0.70) pool_cap = std::min(pool_cap, 6);
            eval_pool.reserve(static_cast<size_t>(pool_cap));

            std::unordered_set<uint64_t> branch_keys;
            int thorough_tries = 0;
            const double base_excess_R = std::max(0.0, static_cast<double>(st.peak_live - R));
            const double base_excess_soft = std::max(0.0, static_cast<double>(st.peak_live) - soft_pk);

            for (size_t sci = 0; sci < scored.size() && static_cast<int>(eval_pool.size()) < pool_cap && sci < 18U; ++sci) {
                const auto& ch = all_cands[scored[sci].idx];
                // Quick pre-append op prune
                int n_cov_est = (ch.target2 != 0ULL) ? 2 : 1;
                if (cur_best_ops > 0 && st.ops + ch.net_ops + std::max(0, static_cast<int>(T_rem.size()) - n_cov_est) > cur_best_ops + 4) {
                    continue;
                }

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

                SsaDag cand_dag;
                if (!append_chain_lns(puzzle, st.dag, cur_live, ch, cand_dag)) continue;

                // Fast peak estimate: if direct liveness <= R, skip reg_sched call (<0.05ms)!
                DagLiveness cdl = compute_dag_liveness(cand_dag);
                int new_pk = cdl.peak;
                bool ok = (new_pk <= R);
                if (!ok) {
                    ok = check_partial_dag_peak(puzzle, cand_dag, normal_peak_gate, ++sched_seed, false, new_pk);
                    if (!ok && eval_pool.empty() && thorough_tries < 2) {
                        ++thorough_tries;
                        ok = check_partial_dag_peak(puzzle, cand_dag, normal_peak_gate, ++sched_seed, true, new_pk);
                    }
                }
                if (!ok) continue;

                double delta_ex_R = std::max(0.0, static_cast<double>(new_pk - R)) - base_excess_R;
                double delta_ex_soft = std::max(0.0, static_cast<double>(new_pk) - soft_pk) - base_excess_soft;
                double eff_sc = scored[sci].score
                              + (peak_excess_lambda * delta_ex_R + 0.25 * delta_ex_soft) / static_cast<double>(n_cov_est);
                eval_pool.push_back(EvalBranch{scored[sci].idx, std::move(cand_dag), new_pk, eff_sc});
            }

            std::sort(eval_pool.begin(), eval_pool.end(), [](const EvalBranch& a, const EvalBranch& b) {
                if (std::abs(a.eff_score - b.eff_score) > 1e-6) return a.eff_score < b.eff_score;
                if (a.new_pk != b.new_pk) return a.new_pk < b.new_pk;
                return a.cand_dag.nodes.size() < b.cand_dag.nodes.size();
            });

            int expanded = 0;
            for (size_t ei = 0; ei < eval_pool.size() && expanded < max_branches; ++ei) {
                const auto& ch = all_cands[eval_pool[ei].cand_idx];
                DagBeamState next_st;
                next_st.dag = std::move(eval_pool[ei].cand_dag);
                next_st.K.reserve(next_st.dag.nodes.size());
                for (const auto& nd : next_st.dag.nodes) next_st.K.push_back(nd.val);
                std::sort(next_st.K.begin(), next_st.K.end());
                next_st.K.erase(std::unique(next_st.K.begin(), next_st.K.end()), next_st.K.end());

                std::unordered_set<uint64_t> newly_cov;
                newly_cov.insert(ch.target);
                if (ch.target2 != 0ULL) newly_cov.insert(ch.target2);
                for (const auto& s : ch.steps) {
                    if (missing_set.count(s.out)) newly_cov.insert(s.out);
                }
                next_st.T_rem.reserve(T_rem.size());
                for (uint64_t t : T_rem) {
                    if (!newly_cov.count(t)) next_st.T_rem.push_back(t);
                }
                next_st.peak_live = eval_pool[ei].new_pk;
                next_st.ops = static_cast<int>(next_st.dag.nodes.size()) - next_st.dag.n_starts;
                next_st.qr_steps = st.qr_steps + (ch.is_qr ? 1 : 0);
                next_st.overshoot_qr_steps = st.overshoot_qr_steps + (ch.is_overshoot_qr ? 1 : 0);
                next_st.factor_down_steps = st.factor_down_steps + (ch.is_factor_down ? 1 : 0);
                next_st.anchor_shift_steps = st.anchor_shift_steps + (ch.is_anchor_shift ? 1 : 0);
                next_st.est_rem = estimate_remaining_ops(next_st.K, next_st.T_rem);

                int next_cov = M - static_cast<int>(next_st.T_rem.size());
                if (next_cov > k && next_cov <= M) {
                    if (cur_best_ops <= 0 || next_st.ops + static_cast<int>(next_st.T_rem.size()) <= cur_best_ops + 4) {
                        beam[next_cov].push_back(std::move(next_st));
                        ++expanded;
                    }
                }
            }

            // Rescue continuation if peak gate blocked all branches
            if (expanded == 0 && !scored.empty()) {
                for (size_t sci = 0; sci < scored.size() && expanded < 1 && sci < 6U; ++sci) {
                    const auto& ch = all_cands[scored[sci].idx];
                    SsaDag cand_dag;
                    if (!append_chain_lns(puzzle, st.dag, cur_live, ch, cand_dag)) continue;
                    int new_pk = 0;
                    if (!check_partial_dag_peak(puzzle, cand_dag, rescue_peak_gate, ++sched_seed, false, new_pk)) continue;
                    DagBeamState next_st;
                    next_st.dag = std::move(cand_dag);
                    next_st.K.reserve(next_st.dag.nodes.size());
                    for (const auto& nd : next_st.dag.nodes) next_st.K.push_back(nd.val);
                    std::sort(next_st.K.begin(), next_st.K.end());
                    next_st.K.erase(std::unique(next_st.K.begin(), next_st.K.end()), next_st.K.end());
                    std::unordered_set<uint64_t> newly_cov;
                    newly_cov.insert(ch.target);
                    if (ch.target2 != 0ULL) newly_cov.insert(ch.target2);
                    for (const auto& s : ch.steps) if (missing_set.count(s.out)) newly_cov.insert(s.out);
                    for (uint64_t t : T_rem) if (!newly_cov.count(t)) next_st.T_rem.push_back(t);
                    next_st.peak_live = new_pk;
                    next_st.ops = static_cast<int>(next_st.dag.nodes.size()) - next_st.dag.n_starts;
                    next_st.qr_steps = st.qr_steps + (ch.is_qr ? 1 : 0);
                    next_st.overshoot_qr_steps = st.overshoot_qr_steps + (ch.is_overshoot_qr ? 1 : 0);
                    next_st.factor_down_steps = st.factor_down_steps + (ch.is_factor_down ? 1 : 0);
                    next_st.anchor_shift_steps = st.anchor_shift_steps + (ch.is_anchor_shift ? 1 : 0);
                    next_st.est_rem = estimate_remaining_ops(next_st.K, next_st.T_rem);
                    int next_cov = M - static_cast<int>(next_st.T_rem.size());
                    if (next_cov > k && next_cov <= M &&
                        (cur_best_ops <= 0 || next_st.ops + static_cast<int>(next_st.T_rem.size()) <= cur_best_ops + 4)) {
                        beam[next_cov].push_back(std::move(next_st));
                        ++expanded;
                    }
                }
            }
        }
    }

    // Evaluate completed rollouts in beam[M] with 0-remat fast path -> Stage 4A remat -> quick C1+C2 squeeze
    std::sort(beam[M].begin(), beam[M].end(), [&](const DagBeamState& a, const DagBeamState& b) {
        double fa = compute_effective_beam_cost(a.ops, 0.0, a.peak_live, R, peak_excess_lambda, static_cast<double>(R));
        double fb = compute_effective_beam_cost(b.ops, 0.0, b.peak_live, R, peak_excess_lambda, static_cast<double>(R));
        if (std::abs(fa - fb) > 1e-6) return fa < fb;
        if (a.ops != b.ops) return a.ops < b.ops;
        return a.peak_live < b.peak_live;
    });

    std::vector<size_t> uniq_fin;
    std::unordered_set<uint64_t> seen_fin;
    for (size_t i = 0; i < beam[M].size() && uniq_fin.size() < 5U; ++i) {
        uint64_t fp = splitmix64(hash_k_set(beam[M][i].K))
                    ^ splitmix64(static_cast<uint64_t>(beam[M][i].ops) * 1315423911ULL + static_cast<uint64_t>(beam[M][i].peak_live));
        if (seen_fin.insert(fp).second) uniq_fin.push_back(i);
    }

    auto t_eval = std::chrono::steady_clock::now();
    for (size_t ufi = 0; ufi < uniq_fin.size(); ++ufi) {
        double eval_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_eval).count();
        if (res.valid && res.vr.length < cur_best_ops && eval_sec > 3.5) break;
        if (ufi > 0 && eval_sec > 6.5) break;

        const auto& fin = beam[M][uniq_fin[ufi]];
        SsaDag clean_dag = run_dce(puzzle, fin.dag);
        int clean_ops = static_cast<int>(clean_dag.nodes.size()) - clean_dag.n_starts;
        if (cur_best_ops > 0 && clean_ops > cur_best_ops + 4) continue;

        ++res.rollouts_evaluated;
        std::vector<santa2026::Instruction> s_prog;
        santa2026::VerifyResult s_vr;
        bool ok_sched = false;

        // Fast 0-remat path: direct (0.05ms) -> Fast (25ms) -> Thorough (250ms) -> ValueSet (250ms)
        if (schedule_and_verify_dag(puzzle, clean_dag, ++sched_seed, true, 0, s_prog, s_vr)) {
            ok_sched = true;
        } else if (cur_best_ops <= 0 || clean_ops <= cur_best_ops + 1) {
            // Remat path (Stage 4A Smooth-Phi + immediate post-S4A Phase C1!)
            int remat_cap = (cur_best_ops > 0)
                          ? std::clamp(cur_best_ops - clean_ops + 6, 8, cfg.max_remat_ops)
                          : cfg.max_remat_ops;
            RematReport rr;
            double s4a_ms = (cur_best_ops > 0 && clean_ops < cur_best_ops) ? 4500.0 : 2500.0;
            if (remat_compact_dag_to_48(
                    puzzle, clean_dag, ++sched_seed, remat_cap, s_prog, s_vr, rr,
                    /*allow_stage4b_fallback=*/false, s4a_ms, /*warm_fast_mode=*/true)) {
                ok_sched = true;
            }
        }

        if (!ok_sched || !s_vr.valid || s_vr.peak_live_regs > R) continue;

        // Quick 5s Phase C1 + C2 clone squeeze whenever cand_len <= cur_best_ops + 4 and clones exist
        if (cfg.c12_squeeze_sec > 0.2 && (cur_best_ops <= 0 || s_vr.length <= cur_best_ops + 4)) {
            SsaDag s_dag;
            if (lift_program_to_dag(puzzle, s_prog, s_dag) && dag_has_clones(s_dag)) {
                std::map<std::string, ModuleAttribution> tmp_attr;
                run_phase_c_clone_consolidation(
                    puzzle, engine, s_dag, s_prog, s_vr, sched_seed,
                    cfg.c12_squeeze_sec, cfg.enable_qr_mitm, tmp_attr,
                    nullptr, nullptr, nullptr, nullptr,
                    /*run_c1=*/true, /*run_c2=*/true);
            }
        }

        if (!res.valid || s_vr.length < res.vr.length ||
            (s_vr.length == res.vr.length && s_vr.peak_live_regs < res.vr.peak_live_regs)) {
            res.valid = true;
            res.prog = std::move(s_prog);
            res.vr = s_vr;
            res.clean_ops = clean_ops;
            res.remat_ops = std::max(0, s_vr.length - clean_ops);
            res.qr_steps = fin.qr_steps;
            res.overshoot_qr_steps = fin.overshoot_qr_steps;
            res.factor_down_steps = fin.factor_down_steps;
            res.anchor_shift_steps = fin.anchor_shift_steps;
        }
    }

    res.elapsed_sec = elapsed();
    return res;
}

LnsSolveReport run_gpu_lns_solve(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuRegBeamEngine& engine,
    const LnsConfig& cfg) {
    LnsSolveReport rep;
    rep.puzzle_id = puzzle.id;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    engine.reset_stats();
    const int R = puzzle.registers;

    auto vr0 = santa2026::verify_program(puzzle, init_prog, true);
    if (!vr0.valid || vr0.peak_live_regs > R) {
        rep.error = "Invalid init program: " + vr0.error;
        rep.wall_sec = elapsed();
        return rep;
    }

    rep.valid = true;
    rep.init_ops = vr0.length;
    rep.init_pk = vr0.peak_live_regs;

    // Pre-populate all 4 neighborhood stats entries for telemetry schema compatibility
    static constexpr LnsNeighborhood kAllNbs[6] = {
        LNS_HUB_CLUSTER, LNS_WORST_M, LNS_EARLY_EPOCH, LNS_TOPO_WINDOW,
        LNS_DUAL_HUB, LNS_MACRO_SUFFIX
    };
    static constexpr LnsNeighborhood kDefaultNbs[3] = {
        LNS_HUB_CLUSTER, LNS_WORST_M, LNS_EARLY_EPOCH
    };
    static constexpr LnsNeighborhood kHubHeavyFallback[2] = {
        LNS_HUB_CLUSTER, LNS_WORST_M
    };
    for (LnsNeighborhood nb : kAllNbs) {
        rep.nb_stats[lns_neighborhood_name(nb)] = LnsNeighborhoodStats{};
    }

    std::vector<santa2026::Instruction> best_prog = init_prog;
    santa2026::VerifyResult best_vr = vr0;
    std::vector<santa2026::Instruction> cur_prog = init_prog;
    santa2026::VerifyResult cur_vr = vr0;

    std::vector<uint64_t> init_vals = compute_program_val_set(puzzle, init_prog);
    std::vector<uint64_t> cur_vals = init_vals;

    SsaDag cur_dag;
    if (!lift_program_to_dag(puzzle, cur_prog, cur_dag)) {
        rep.error = "Failed to lift init program to SSA DAG";
        rep.final_ops = best_vr.length;
        rep.final_pk = best_vr.peak_live_regs;
        rep.final_program = best_prog;
        rep.wall_sec = elapsed();
        return rep;
    }
    DagReachability cur_dr = compute_dag_reachability(puzzle, cur_dag);

    uint64_t sched_seed = cfg.seed + 17ULL;
    std::mt19937_64 rng(cfg.seed ^ 0xA5A55A5A9E3779B9ULL);

    auto run_quick_warm_polish = [&](double budget_sec) {
        if (budget_sec < 2.5 || cfg.post_win_warm_rounds <= 0) return;
        std::vector<santa2026::Instruction> wprog;
        santa2026::VerifyResult wvr;
        int w_rounds = 0;
        int w_found = 0;
        int w_rej = 0;
        int w_qr = 0;
        std::map<std::string, ModuleAttribution> wattr;
        run_gpu_warm_polish(
            puzzle, best_prog, engine,
            budget_sec, cfg.post_win_warm_rounds, ++sched_seed,
            wprog, wvr, w_rounds, w_found, w_rej, wattr,
            cfg.enable_qr_mitm, &w_qr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            cfg.enable_overshoot_qr, cfg.enable_anchor_shift);
        rep.lns_qr_selected_wins += w_qr;
        for (const auto& kv : wattr) {
            rep.post_warm_attribution[kv.first].wins += kv.second.wins;
            rep.post_warm_attribution[kv.first].ops_saved += kv.second.ops_saved;
        }
        if (wvr.valid && wvr.peak_live_regs <= R &&
            (wvr.length < best_vr.length ||
             (wvr.length == best_vr.length && wvr.peak_live_regs < best_vr.peak_live_regs))) {
            int saved = best_vr.length - wvr.length;
            if (saved > 0) {
                ++rep.post_warm_wins;
                rep.post_warm_ops_saved += saved;
            }
            best_prog = std::move(wprog);
            best_vr = wvr;
            cur_prog = best_prog;
            cur_vr = best_vr;
            if (lift_program_to_dag(puzzle, cur_prog, cur_dag)) {
                cur_dr = compute_dag_reachability(puzzle, cur_dag);
                cur_vals = compute_program_val_set(puzzle, cur_prog);
            }
        }
    };

    const double final_warm_reserve = std::min(cfg.post_win_warm_sec, cfg.lns_time_sec * 0.16);
    const double lns_loop_deadline = std::max(4.0, cfg.lns_time_sec - final_warm_reserve);

    std::unordered_set<uint64_t> seen_ruin_keys;
    int nb_call_counts[6] = {0, 0, 0, 0, 0, 0};
    int nb_cursor = 0;
    int stall_since_hop = 0;
    int total_freed_ops = 0;
    int total_freed_hubs = 0;

    const LnsMode eff_mode = [&]() {
        if (cfg.lns_hub_only) return LNS_MODE_HUB_ONLY;
        if (cfg.lns_mode != LNS_MODE_DEFAULT) return cfg.lns_mode;
        if (cfg.hub_heavy_schedule) return LNS_MODE_HUB_HEAVY;
        return LNS_MODE_DEFAULT;
    }();
    rep.lns_mode_used = lns_mode_name(eff_mode);

    while (elapsed() < lns_loop_deadline - 1.0) {
        LnsNeighborhood chosen_nb = LNS_HUB_CLUSTER;
        LnsRuinResult ruin;
        bool got_ruin = false;

        auto try_propose = [&](LnsNeighborhood nb) -> bool {
            bool ok = false;
            if (nb == LNS_DUAL_HUB) {
                LnsRuinResult r = ruin_dual_hub_coupled(
                    puzzle, cur_dag, cur_dr, nb_call_counts[LNS_DUAL_HUB],
                    seen_ruin_keys, rng);
                if (r.valid && r.R_T_missing.size() >= 3U) {
                    ruin = std::move(r);
                    ok = true;
                }
            } else if (nb == LNS_MACRO_SUFFIX) {
                static constexpr double kMacroFracs[3] = {0.35, 0.50, 0.65};
                LnsRuinResult r = ruin_macro_suffix_dce(
                    puzzle, cur_dag, cur_dr,
                    kMacroFracs[nb_call_counts[LNS_MACRO_SUFFIX] % 3], 22);
                if (r.valid && r.R_T_missing.size() >= 3U) {
                    ruin = std::move(r);
                    ok = true;
                }
            } else {
                ok = propose_lns_ruin_subset(
                    puzzle, cur_dag, cur_dr, nb, nb_call_counts[nb],
                    seen_ruin_keys, rng, ruin);
            }
            if (ok) {
                ++nb_call_counts[nb];
                chosen_nb = nb;
                got_ruin = true;
            }
            return ok;
        };

        if (eff_mode == LNS_MODE_HUB_ONLY) {
            if (try_propose(LNS_HUB_CLUSTER)) {
                // v6.3 hub-only path preserved verbatim (hub first, graceful worst_m fallback)
            } else if (!seen_ruin_keys.empty()) {
                // Recycle seen_ruin_keys only when a valid hub still exists so worst_m dedup stays intact on hubless DAGs.
                std::unordered_set<uint64_t> fresh_keys;
                if (propose_lns_ruin_subset(
                        puzzle, cur_dag, cur_dr, LNS_HUB_CLUSTER, nb_call_counts[LNS_HUB_CLUSTER],
                        fresh_keys, rng, ruin)) {
                    seen_ruin_keys = std::move(fresh_keys);
                    ++nb_call_counts[LNS_HUB_CLUSTER];
                    chosen_nb = LNS_HUB_CLUSTER;
                    got_ruin = true;
                } else {
                    try_propose(LNS_WORST_M);
                }
            } else {
                try_propose(LNS_WORST_M);
            }
        } else if (eff_mode == LNS_MODE_HUB_HEAVY) {
            LnsNeighborhood primary_nb = lns_hub_heavy_slot(nb_cursor);
            int start_idx = (primary_nb == LNS_WORST_M) ? 1 : 0;
            for (int tries = 0; tries < 2 && !got_ruin; ++tries) {
                LnsNeighborhood try_nb = kHubHeavyFallback[(start_idx + tries) % 2];
                try_propose(try_nb);
            }
        } else if (eff_mode == LNS_MODE_DUAL_HUB) {
            if (!try_propose(LNS_DUAL_HUB)) {
                if (!try_propose(LNS_HUB_CLUSTER)) try_propose(LNS_WORST_M);
            }
        } else if (eff_mode == LNS_MODE_MACRO_SUFFIX) {
            if (!try_propose(LNS_MACRO_SUFFIX)) {
                if (!try_propose(LNS_HUB_CLUSTER)) try_propose(LNS_WORST_M);
            }
        } else if (eff_mode == LNS_MODE_HYBRID) {
            LnsNeighborhood primary_nb = lns_hybrid_slot(nb_cursor);
            if (!try_propose(primary_nb)) {
                if (!try_propose(LNS_HUB_CLUSTER)) try_propose(LNS_WORST_M);
            }
        } else {
            LnsNeighborhood primary_nb = kDefaultNbs[nb_cursor % 3];
            int start_idx = 0;
            for (int k = 0; k < 3; ++k) {
                if (kDefaultNbs[k] == primary_nb) {
                    start_idx = k;
                    break;
                }
            }
            for (int tries = 0; tries < 3 && !got_ruin; ++tries) {
                try_propose(kDefaultNbs[(start_idx + tries) % 3]);
            }
        }
        ++nb_cursor;

        if (!got_ruin) {
            if (!seen_ruin_keys.empty()) {
                // Exhausted distinct ruins in current basin; reset seen set once and continue
                seen_ruin_keys.clear();
                continue;
            }
            break;
        }

        const std::string nb_name = lns_neighborhood_name(chosen_nb);
        auto& nbs = rep.nb_stats[nb_name];
        ++rep.lns_iters;
        ++nbs.attempts;
        nbs.total_freed_ops += ruin.freed_ops;
        total_freed_ops += ruin.freed_ops;
        total_freed_hubs += ruin.freed_shared_hubs;
        if (chosen_nb == LNS_MACRO_SUFFIX) {
            rep.macro_suffix_prefix_dce_total += ruin.prefix_dce_freed;
            rep.macro_suffix_prefix_dce_max = std::max(rep.macro_suffix_prefix_dce_max, ruin.prefix_dce_freed);
        }

        double rem_loop = lns_loop_deadline - elapsed();
        LnsConfig iter_cfg = cfg;
        iter_cfg.iter_budget_sec = std::min(cfg.iter_budget_sec, std::max(3.5, rem_loop));

        uint64_t iter_seed = splitmix64(cfg.seed + static_cast<uint64_t>(rep.lns_iters) * 1315423911ULL);
        LnsRecreateResult cand = recreate_subset_on_kept_dag(
            puzzle, ruin, cur_vr.length, cur_vr.peak_live_regs,
            engine, iter_cfg, iter_seed, sched_seed);

        if (!cand.valid || !cand.vr.valid || cand.vr.peak_live_regs > R) {
            ++stall_since_hop;
            continue;
        }

        if (cand.vr.length < cur_vr.length) {
            // Strict op win!
            cur_prog = std::move(cand.prog);
            cur_vr = cand.vr;
            if (lift_program_to_dag(puzzle, cur_prog, cur_dag)) {
                cur_dr = compute_dag_reachability(puzzle, cur_dag);
                cur_vals = compute_program_val_set(puzzle, cur_prog);
            }
            seen_ruin_keys.clear();
            stall_since_hop = 0;

            if (cur_vr.length < best_vr.length) {
                int saved = best_vr.length - cur_vr.length;
                ++rep.lns_strict_wins;
                ++nbs.strict_wins;
                nbs.ops_saved += saved;
                rep.lns_qr_selected_wins += cand.qr_steps;
                rep.overshoot_qr_selected_wins += cand.overshoot_qr_steps;
                rep.factor_down_selected_wins += cand.factor_down_steps;
                rep.anchor_shift_selected_wins += cand.anchor_shift_steps;
                best_prog = cur_prog;
                best_vr = cur_vr;

                // Quick 22s v5.6 warm polish immediately after a strict win!
                double warm_rem = std::min(cfg.post_win_warm_sec, lns_loop_deadline - elapsed());
                if (warm_rem >= 5.0) {
                    run_quick_warm_polish(warm_rem);
                    seen_ruin_keys.clear();
                }
            }
        } else if (cand.vr.length == cur_vr.length && cand.vr.peak_live_regs < cur_vr.peak_live_regs) {
            // Strict peak win!
            cur_prog = std::move(cand.prog);
            cur_vr = cand.vr;
            if (lift_program_to_dag(puzzle, cur_prog, cur_dag)) {
                cur_dr = compute_dag_reachability(puzzle, cur_dag);
                cur_vals = compute_program_val_set(puzzle, cur_prog);
            }
            seen_ruin_keys.clear();
            stall_since_hop = 0;
            ++rep.lns_peak_wins;
            ++nbs.peak_wins;
            if (cur_vr.length < best_vr.length ||
                (cur_vr.length == best_vr.length && cur_vr.peak_live_regs < best_vr.peak_live_regs)) {
                best_prog = cur_prog;
                best_vr = cur_vr;
            }
        } else if (cand.vr.length == cur_vr.length &&
                   cfg.lateral_stall_period > 0 &&
                   stall_since_hop >= cfg.lateral_stall_period) {
            // Neutral lateral move after >= 4 stalled iterations if Jaccard similarity < 0.96
            std::vector<uint64_t> cand_vals = compute_program_val_set(puzzle, cand.prog);
            double jsim = jaccard_similarity_vals(cur_vals, cand_vals);
            if (jsim < cfg.lateral_max_jaccard_sim) {
                cur_prog = std::move(cand.prog);
                cur_vr = cand.vr;
                if (lift_program_to_dag(puzzle, cur_prog, cur_dag)) {
                    cur_dr = compute_dag_reachability(puzzle, cur_dag);
                    cur_vals = std::move(cand_vals);
                }
                seen_ruin_keys.clear();
                ++rep.lns_lateral_hops;
                ++nbs.lateral_hops;
                stall_since_hop = 0;
            } else {
                ++stall_since_hop;
            }
        } else {
            ++stall_since_hop;
        }
    }

    // Final end-of-LNS v5.6 warm polish pass
    double final_warm_budget = std::min(cfg.post_win_warm_sec, std::max(0.0, cfg.lns_time_sec - elapsed()));
    if (final_warm_budget >= 3.0) {
        run_quick_warm_polish(final_warm_budget);
    }

    std::vector<uint64_t> final_vals = compute_program_val_set(puzzle, best_prog);
    rep.final_ops = best_vr.length;
    rep.final_pk = best_vr.peak_live_regs;
    rep.delta_ops = best_vr.length - vr0.length;
    rep.avg_freed_ops = (rep.lns_iters > 0) ? (static_cast<double>(total_freed_ops) / static_cast<double>(rep.lns_iters)) : 0.0;
    rep.avg_freed_hubs = (rep.lns_iters > 0) ? (static_cast<double>(total_freed_hubs) / static_cast<double>(rep.lns_iters)) : 0.0;
    rep.jaccard_dist_vs_init = 1.0 - jaccard_similarity_vals(init_vals, final_vals);
    rep.wall_sec = elapsed();
    rep.engine_stats = engine.stats();
    rep.final_program = std::move(best_prog);
    return rep;
}

}  // namespace regbeam_v5
