#pragma once

#include "potential.hpp"
#include "types.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jbs {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct PackedRecipe {
    uint8_t op = 0;
    uint8_t i = 0;
    uint8_t j = 0;
};

// Fast generation-stamped open-addressing hash map for D1 candidates (size 16384).
// O(1) clear via generation increment -> zero memset in hot loop.
class FlatValMap {
public:
    static constexpr size_t CAP = 16384;
    static constexpr size_t MASK = CAP - 1;

    struct Slot {
        uint64_t key = 0;
        uint32_t gen = 0;
        PackedRecipe recipe{};
    };

    FlatValMap() : slots_(CAP) {}

    void clear() noexcept {
        ++gen_;
        if (gen_ == 0) {
            for (auto& s : slots_) s.gen = 0;
            gen_ = 1;
        }
    }

    bool insert(uint64_t key, PackedRecipe r) noexcept {
        size_t idx = static_cast<size_t>(splitmix64(key)) & MASK;
        for (size_t probe = 0; probe < CAP; ++probe) {
            auto& s = slots_[idx];
            if (s.gen != gen_) {
                s.key = key;
                s.gen = gen_;
                s.recipe = r;
                return true;
            }
            if (s.key == key) return false;
            idx = (idx + 1) & MASK;
        }
        return false;
    }

    bool find(uint64_t key, PackedRecipe& out) const noexcept {
        size_t idx = static_cast<size_t>(splitmix64(key)) & MASK;
        for (size_t probe = 0; probe < CAP; ++probe) {
            const auto& s = slots_[idx];
            if (s.gen != gen_) return false;
            if (s.key == key) {
                out = s.recipe;
                return true;
            }
            idx = (idx + 1) & MASK;
        }
        return false;
    }

private:
    std::vector<Slot> slots_;
    uint32_t gen_ = 1;
};

struct TraceNode {
    int32_t prev = -1;
    Instr ins{};
};

struct BeamState {
    std::array<uint64_t, 48> active_regs{};
    uint8_t n_active = 0;
    uint64_t solved_mask = 0;
    int32_t trace_tail = -1;
    float sort_key = 0.0f;
    float exact_phi = 0.0f;
    int d1_harvests = 0;
    int d2_harvests = 0;
    int direct_hits = 0;

    uint64_t state_hash() const noexcept {
        uint64_t h = splitmix64(solved_mask ^ 0x517cc1b727220a95ULL);
        for (uint8_t k = 0; k < n_active; ++k) {
            h ^= splitmix64(active_regs[k]);
        }
        return h;
    }
};

struct SolverConfig {
    PotentialConfig pot{};
    int beam_width = 32;
    int active_cap = 44;
    int max_steps = 520;
    int max_children_per_parent = 6;
    double seconds_budget = 55.0;
    int threads = 4;
    uint64_t seed = 10701;
    bool run_portfolio = true;
};

struct SolveStats {
    int raw_ops = 0;
    int final_ops = 0;
    int dce_removed = 0;
    int beam_solved_targets = 0;
    int fallback_targets = 0;
    int d1_harvests = 0;
    int d2_harvests = 0;
    int direct_hits = 0;
    int peak_live_regs = 0;
    int steps_expanded = 0;
    int runs_completed = 0;
    int winning_run = 0;
    int winning_beam_width = 0;
    double avg_ms_per_step = 0.0;
    double elapsed_sec = 0.0;
    int first_run_ops = 0;
    int first_run_beam_solved = 0;
    DagMetrics dag{};
};

struct SolveResult {
    std::vector<Instr> program;
    SolveStats stats{};
    bool valid = false;
};

inline int binary_build_cost(uint64_t x, const uint64_t* active_regs, int n_active, int& existing_slot) noexcept {
    existing_slot = -1;
    if (x == 0) return 0;
    for (int k = 0; k < n_active; ++k) {
        if (active_regs[k] == x) {
            existing_slot = k;
            return 0;
        }
    }
    if (x == 1) return 0;
    return bit_length_u64(x) + std::popcount(x) - 2;
}

inline void emit_binary_build(
    uint64_t x,
    uint8_t reg_one,
    uint8_t dst,
    std::vector<Instr>& out
) {
    if (x <= 1) return;
    int msb = bit_length_u64(x) - 1;
    out.push_back(Instr{OP_ADD, reg_one, reg_one, dst});
    if ((x >> (msb - 1)) & 1ULL) {
        out.push_back(Instr{OP_ADD, dst, reg_one, dst});
    }
    for (int bit = msb - 2; bit >= 0; --bit) {
        out.push_back(Instr{OP_ADD, dst, dst, dst});
        if ((x >> bit) & 1ULL) {
            out.push_back(Instr{OP_ADD, dst, reg_one, dst});
        }
    }
}

inline std::vector<Instr> reconstruct_trace(const std::vector<TraceNode>& arena, int32_t tail) {
    std::vector<Instr> rev;
    int32_t cur = tail;
    while (cur >= 0) {
        rev.push_back(arena[static_cast<size_t>(cur)].ins);
        cur = arena[static_cast<size_t>(cur)].prev;
    }
    std::reverse(rev.begin(), rev.end());
    return rev;
}

// Exact clean fallback completion for any targets still unsolved after beam search.
// Strictly uses only reserved scratch registers (never corrupts active_regs, guarantees <= R_cap).
inline int complete_remaining_targets_fallback(
    const Puzzle& pz,
    const BeamState& st,
    int active_cap,
    std::vector<Instr>& prog
) {
    const int n_targets = static_cast<int>(pz.targets.size());
    std::vector<uint64_t> missing;
    for (int i = 0; i < n_targets; ++i) {
        if ((st.solved_mask & (uint64_t{1} << i)) == 0) {
            missing.push_back(pz.targets[static_cast<size_t>(i)]);
        }
    }
    if (missing.empty()) return 0;

    const int R_cap = pz.registers;
    const uint8_t scratch_b = static_cast<uint8_t>(R_cap - 1);
    const uint8_t scratch_a = static_cast<uint8_t>(R_cap - 2);
    const uint8_t scratch_one = static_cast<uint8_t>(active_cap);

    int one_slot = -1;
    for (int k = 0; k < st.n_active; ++k) {
        if (st.active_regs[static_cast<size_t>(k)] == 1ULL) {
            one_slot = k;
            break;
        }
    }
    uint8_t reg_one = (one_slot >= 0) ? static_cast<uint8_t>(one_slot) : scratch_one;
    bool one_ready = (one_slot >= 0);

    auto ensure_one = [&]() {
        if (!one_ready) {
            prog.push_back(Instr{OP_DIV, 0, 0, reg_one});
            one_ready = true;
        }
    };

    FlatValMap d1_map;
    d1_map.clear();
    for (int a = 0; a < st.n_active; ++a) {
        uint64_t va = st.active_regs[static_cast<size_t>(a)];
        for (int b = a; b < st.n_active; ++b) {
            uint64_t vb = st.active_regs[static_cast<size_t>(b)];
            uint64_t out = 0;
            if (eval_op(OP_ADD, va, vb, pz.value_limit, out)) {
                d1_map.insert(out, PackedRecipe{OP_ADD, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
            }
            if (eval_op(OP_MUL, va, vb, pz.value_limit, out)) {
                d1_map.insert(out, PackedRecipe{OP_MUL, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
            }
            if (va > vb) {
                d1_map.insert(va - vb, PackedRecipe{OP_SUB, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
                if ((va % vb) == 0) {
                    d1_map.insert(va / vb, PackedRecipe{OP_DIV, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
                }
            } else if (vb > va) {
                d1_map.insert(vb - va, PackedRecipe{OP_SUB, static_cast<uint8_t>(b), static_cast<uint8_t>(a)});
                if ((vb % va) == 0) {
                    d1_map.insert(vb / va, PackedRecipe{OP_DIV, static_cast<uint8_t>(b), static_cast<uint8_t>(a)});
                }
            } else {
                d1_map.insert(1ULL, PackedRecipe{OP_DIV, static_cast<uint8_t>(a), static_cast<uint8_t>(b)});
            }
        }
    }

    int completed_by_fallback = 0;
    for (uint64_t T : missing) {
        ++completed_by_fallback;

        PackedRecipe r1{};
        if (d1_map.find(T, r1)) {
            prog.push_back(Instr{r1.op, r1.i, r1.j, scratch_b});
            continue;
        }

        bool hit_d2 = false;
        for (int c = 0; c < st.n_active && !hit_d2; ++c) {
            uint64_t vc = st.active_regs[static_cast<size_t>(c)];
            PackedRecipe rm{};
            uint8_t op2 = 0;
            bool m_first = true;
            if (T > vc && d1_map.find(T - vc, rm)) {
                op2 = OP_ADD; m_first = true; hit_d2 = true;
            } else if (static_cast<u128>(T) + vc <= pz.value_limit && d1_map.find(T + vc, rm)) {
                op2 = OP_SUB; m_first = true; hit_d2 = true;
            } else if (vc > T && d1_map.find(vc - T, rm)) {
                op2 = OP_SUB; m_first = false; hit_d2 = true;
            } else if ((T % vc) == 0 && d1_map.find(T / vc, rm)) {
                op2 = OP_MUL; m_first = true; hit_d2 = true;
            } else if (static_cast<u128>(T) * vc <= pz.value_limit && d1_map.find(T * vc, rm)) {
                op2 = OP_DIV; m_first = true; hit_d2 = true;
            } else if ((vc % T) == 0 && d1_map.find(vc / T, rm)) {
                op2 = OP_DIV; m_first = false; hit_d2 = true;
            }
            if (hit_d2) {
                prog.push_back(Instr{rm.op, rm.i, rm.j, scratch_a});
                if (m_first) {
                    prog.push_back(Instr{op2, scratch_a, static_cast<uint8_t>(c), scratch_b});
                } else {
                    prog.push_back(Instr{op2, static_cast<uint8_t>(c), scratch_a, scratch_b});
                }
            }
        }
        if (hit_d2) continue;

        ensure_one();

        enum class PlanKind { DirectBin, AddAnchor, Horner };
        PlanKind best_kind = PlanKind::DirectBin;
        int dummy_slot = -1;
        int best_cost = binary_build_cost(T, st.active_regs.data(), st.n_active, dummy_slot);
        int best_r_slot = -1;
        uint64_t best_q = 0;
        uint64_t best_rem = 0;
        bool best_sub_rem = false;

        for (int k = 0; k < st.n_active; ++k) {
            uint64_t r = st.active_regs[static_cast<size_t>(k)];
            uint64_t diff = (T > r) ? (T - r) : (r - T);
            if (diff == 0) continue;
            int es = -1;
            int c = binary_build_cost(diff, st.active_regs.data(), st.n_active, es) + 1;
            if (c < best_cost) {
                best_cost = c;
                best_kind = PlanKind::AddAnchor;
                best_r_slot = k;
                best_rem = diff;
                best_sub_rem = (r > T);
            }
        }

        for (int k = 0; k < st.n_active; ++k) {
            uint64_t r = st.active_regs[static_cast<size_t>(k)];
            if (r < 2 || r >= T) continue;
            uint64_t q0 = T / r;
            uint64_t r0 = T % r;
            for (int variant = 0; variant < 2; ++variant) {
                uint64_t q = (variant == 0) ? q0 : (q0 + 1);
                uint64_t rem = (variant == 0) ? r0 : (r - r0);
                bool sub_rem = (variant == 1);
                if (variant == 1) {
                    if (r0 == 0) continue;
                    if (static_cast<u128>(q) * r > pz.value_limit) continue;
                }
                if (q < 2) continue;
                int qs = -1, rs = -1;
                int cq = binary_build_cost(q, st.active_regs.data(), st.n_active, qs);
                int crem = (rem > 0) ? (binary_build_cost(rem, st.active_regs.data(), st.n_active, rs) + 1) : 0;
                int tot = cq + 1 + crem;
                if (tot < best_cost) {
                    best_cost = tot;
                    best_kind = PlanKind::Horner;
                    best_r_slot = k;
                    best_q = q;
                    best_rem = rem;
                    best_sub_rem = sub_rem;
                }
            }
        }

        auto materialize = [&](uint64_t val, uint8_t dst_reg) -> uint8_t {
            if (val == 1ULL) return reg_one;
            for (int k = 0; k < st.n_active; ++k) {
                if (st.active_regs[static_cast<size_t>(k)] == val) {
                    return static_cast<uint8_t>(k);
                }
            }
            emit_binary_build(val, reg_one, dst_reg, prog);
            return dst_reg;
        };

        if (best_kind == PlanKind::DirectBin) {
            if (T == 1ULL) {
                prog.push_back(Instr{OP_DIV, reg_one, reg_one, scratch_b});
            } else {
                emit_binary_build(T, reg_one, scratch_b, prog);
            }
        } else if (best_kind == PlanKind::AddAnchor) {
            uint8_t d_reg = materialize(best_rem, scratch_a);
            if (best_sub_rem) {
                prog.push_back(Instr{OP_SUB, static_cast<uint8_t>(best_r_slot), d_reg, scratch_b});
            } else {
                prog.push_back(Instr{OP_ADD, static_cast<uint8_t>(best_r_slot), d_reg, scratch_b});
            }
        } else {
            uint8_t q_reg = materialize(best_q, scratch_a);
            prog.push_back(Instr{OP_MUL, q_reg, static_cast<uint8_t>(best_r_slot), scratch_a});
            if (best_rem > 0) {
                uint8_t rem_reg = materialize(best_rem, scratch_b);
                if (best_sub_rem) {
                    prog.push_back(Instr{OP_SUB, scratch_a, rem_reg, scratch_b});
                } else {
                    prog.push_back(Instr{OP_ADD, scratch_a, rem_reg, scratch_b});
                }
            }
        }
    }
    return completed_by_fallback;
}

struct ProposedChild {
    BeamState state{};
    int parent_idx = -1;
    uint8_t step_delta = 1;
    Instr ins1{};
    Instr ins2{};
};

struct SingleRunOut {
    std::vector<Instr> program;
    int raw_ops = 0;
    int dce_removed = 0;
    int beam_solved = 0;
    int fallback_targets = 0;
    int d1_harvests = 0;
    int d2_harvests = 0;
    int direct_hits = 0;
    int peak_live_regs = 0;
    int steps_expanded = 0;
    double avg_ms_per_step = 0.0;
    bool valid = false;
};

inline SingleRunOut run_single_beam(
    const Puzzle& pz,
    const SolverConfig& cfg,
    double deadline_sec,
    std::chrono::steady_clock::time_point t_start
) {
    SingleRunOut res;
    const int n_targets = static_cast<int>(pz.targets.size());
    if (n_targets == 0) {
        res.valid = true;
        return res;
    }
    if (n_targets > 64) {
        throw std::runtime_error("Puzzle has > 64 targets, exceeding uint64_t solved_mask");
    }

    const int R_cap = pz.registers;
    const int n_starts = static_cast<int>(pz.starting_values.size());
    const int min_scratch = (R_cap >= 16) ? 4 : 3;
    int active_cap = std::min(cfg.active_cap, R_cap - min_scratch);
    if (active_cap < n_starts) active_cap = n_starts;
    const uint8_t scratch_t = static_cast<uint8_t>(R_cap - 1);
    const uint8_t scratch_m = static_cast<uint8_t>(R_cap - 2);

    const uint64_t all_targets_mask =
        (n_targets == 64) ? ~uint64_t{0} : ((uint64_t{1} << n_targets) - 1ULL);

    std::unordered_map<uint64_t, int> target_to_idx;
    target_to_idx.reserve(static_cast<size_t>(n_targets) * 2 + 8);
    for (int i = 0; i < n_targets; ++i) {
        target_to_idx[pz.targets[static_cast<size_t>(i)]] = i;
    }

    BeamState init;
    init.n_active = static_cast<uint8_t>(n_starts);
    init.solved_mask = 0;
    for (int i = 0; i < n_starts; ++i) {
        uint64_t sv = pz.starting_values[static_cast<size_t>(i)];
        init.active_regs[static_cast<size_t>(i)] = sv;
        auto it = target_to_idx.find(sv);
        if (it != target_to_idx.end()) {
            init.solved_mask |= (uint64_t{1} << it->second);
        }
    }

    if (init.solved_mask == all_targets_mask) {
        res.valid = true;
        res.beam_solved = n_targets;
        return res;
    }

    StatePotentialCache init_cache;
    init_cache.build(init.active_regs.data(), init.n_active, pz.targets, init.solved_mask, cfg.pot);
    init.exact_phi = init_cache.total_phi;
    init.sort_key = init_cache.total_phi;

    const int max_steps = std::max(10, cfg.max_steps);
    std::vector<std::vector<BeamState>> buckets(static_cast<size_t>(max_steps + 3));
    buckets[0].push_back(init);

    std::vector<TraceNode> arena;
    arena.reserve(static_cast<size_t>(max_steps * cfg.beam_width * 2));

    bool found_complete = false;
    int best_complete_ops = max_steps + 1;
    BeamState best_complete_state{};

    BeamState best_partial_state = init;
    int best_partial_unsolved = n_targets - std::popcount(init.solved_mask);

    const int n_threads = std::max(1, cfg.threads);
    omp_set_num_threads(n_threads);

    struct ThreadScratch {
        FlatValMap d1_map;
        StatePotentialCache cache;
        struct CandEntry {
            uint64_t val = 0;
            PackedRecipe rec{};
            StatePotentialCache::CandScore sc{};
        };
        std::vector<CandEntry> cands;
        std::vector<ProposedChild> props;
        std::unordered_set<uint64_t> active_set;
    };
    std::vector<ThreadScratch> tscratch(static_cast<size_t>(n_threads));
    for (auto& ts : tscratch) {
        ts.cands.reserve(4096);
        ts.props.reserve(64);
        ts.active_set.reserve(128);
    }

    double step_ms_sum = 0.0;
    int steps_done = 0;
    int last_nonempty_step = 0;

    for (int step = 0; step < max_steps && step < best_complete_ops; ++step) {
        auto& cur_beam = buckets[static_cast<size_t>(step)];
        if (cur_beam.empty()) continue;

        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - t_start).count() >= deadline_sec) {
            break;
        }

        last_nonempty_step = step;
        auto t_step0 = now;

        for (const auto& st : cur_beam) {
            int rem = n_targets - std::popcount(st.solved_mask);
            if (rem < best_partial_unsolved ||
                (rem == best_partial_unsolved && st.exact_phi < best_partial_state.exact_phi)) {
                best_partial_unsolved = rem;
                best_partial_state = st;
            }
            if (st.solved_mask == all_targets_mask) {
                found_complete = true;
                best_complete_ops = step;
                best_complete_state = st;
                break;
            }
        }
        if (found_complete && step >= best_complete_ops) break;

        if (static_cast<int>(cur_beam.size()) > cfg.beam_width) {
            std::sort(cur_beam.begin(), cur_beam.end(), [](const BeamState& a, const BeamState& b) {
                return a.sort_key < b.sort_key;
            });
            std::unordered_set<uint64_t> seen_h;
            seen_h.reserve(cur_beam.size() * 2 + 8);
            std::vector<BeamState> dedup;
            dedup.reserve(static_cast<size_t>(cfg.beam_width));
            for (const auto& st : cur_beam) {
                if (seen_h.insert(st.state_hash()).second) {
                    dedup.push_back(st);
                    if (static_cast<int>(dedup.size()) >= cfg.beam_width) break;
                }
            }
            cur_beam.swap(dedup);
        }

        const int B_sz = static_cast<int>(cur_beam.size());
        std::vector<std::vector<ProposedChild>> per_parent_props(static_cast<size_t>(B_sz));

        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
        for (int p_idx = 0; p_idx < B_sz; ++p_idx) {
            int tid = omp_get_thread_num();
            auto& ts = tscratch[static_cast<size_t>(tid)];
            const BeamState& parent = cur_beam[static_cast<size_t>(p_idx)];

            ts.d1_map.clear();
            ts.cands.clear();
            ts.props.clear();
            ts.active_set.clear();

            for (uint8_t k = 0; k < parent.n_active; ++k) {
                ts.active_set.insert(parent.active_regs[k]);
            }

            ts.cache.build(
                parent.active_regs.data(),
                parent.n_active,
                pz.targets,
                parent.solved_mask,
                cfg.pot
            );
            const bool is_full = (parent.n_active >= active_cap);

            auto try_add = [&](uint64_t v, uint8_t op, uint8_t ri, uint8_t rj) {
                if (v == 0 || v > pz.value_limit) return;
                if (ts.active_set.count(v)) return;
                PackedRecipe rec{op, ri, rj};
                if (ts.d1_map.insert(v, rec)) {
                    ThreadScratch::CandEntry ce;
                    ce.val = v;
                    ce.rec = rec;
                    ts.cands.push_back(ce);
                }
            };

            for (uint8_t a = 0; a < parent.n_active; ++a) {
                uint64_t va = parent.active_regs[a];
                for (uint8_t b = a; b < parent.n_active; ++b) {
                    uint64_t vb = parent.active_regs[b];
                    u128 s128 = static_cast<u128>(va) + vb;
                    if (s128 <= pz.value_limit) {
                        try_add(static_cast<uint64_t>(s128), OP_ADD, a, b);
                    }
                    u128 m128 = static_cast<u128>(va) * vb;
                    if (m128 <= pz.value_limit) {
                        try_add(static_cast<uint64_t>(m128), OP_MUL, a, b);
                    }
                    if (va > vb) {
                        try_add(va - vb, OP_SUB, a, b);
                        if ((va % vb) == 0) try_add(va / vb, OP_DIV, a, b);
                    } else if (vb > va) {
                        try_add(vb - va, OP_SUB, b, a);
                        if ((vb % va) == 0) try_add(vb / va, OP_DIV, b, a);
                    } else {
                        try_add(1ULL, OP_DIV, a, b);
                    }
                }
            }

            std::vector<size_t> d1_hit_indices;
            for (size_t ci = 0; ci < ts.cands.size(); ++ci) {
                auto& ce = ts.cands[ci];
                ce.sc = ts.cache.score_candidate(ce.val, is_full, cfg.pot);
                uint64_t h = splitmix64(ce.val ^ (cfg.seed + static_cast<uint64_t>(step) * 1315423911ULL));
                float jitter = static_cast<float>(h & 1023ULL) * 1e-5f;
                ce.sc.rank_score += jitter;
                if (ce.sc.n_direct_hits > 0) {
                    d1_hit_indices.push_back(ci);
                }
            }

            auto emit_1op_child = [&](const ThreadScratch::CandEntry& ce, bool is_d1_harvest) {
                ProposedChild pc;
                pc.parent_idx = p_idx;
                pc.step_delta = 1;
                pc.state = parent;

                uint64_t new_solved = parent.solved_mask;
                auto it = target_to_idx.find(ce.val);
                bool hit_target = (it != target_to_idx.end() &&
                                   (parent.solved_mask & (uint64_t{1} << it->second)) == 0);
                if (hit_target) {
                    new_solved |= (uint64_t{1} << it->second);
                    ++pc.state.direct_hits;
                    if (is_d1_harvest) ++pc.state.d1_harvests;
                }

                uint8_t dst = scratch_t;
                bool keep_in_active = !hit_target;
                float rem_phi_gain = ce.sc.phi_gain;
                if (hit_target) {
                    int t_u = -1;
                    for (int u = 0; u < ts.cache.n_unsolved; ++u) {
                        if (ts.cache.unsolved_T[static_cast<size_t>(u)] == ce.val) {
                            t_u = u;
                            break;
                        }
                    }
                    float hit_self_gain = (t_u >= 0)
                                              ? (ts.cache.best_d[static_cast<size_t>(t_u)] + cfg.pot.lambda_unsolved)
                                              : 0.0f;
                    float other_gain = ce.sc.phi_gain - hit_self_gain;
                    if (other_gain > (is_full ? 1.5f : 0.25f)) {
                        keep_in_active = true;
                    } else {
                        keep_in_active = false;
                        rem_phi_gain = hit_self_gain;
                    }
                }

                if (keep_in_active) {
                    if (!is_full) {
                        dst = parent.n_active;
                        pc.state.active_regs[dst] = ce.val;
                        pc.state.n_active = static_cast<uint8_t>(parent.n_active + 1);
                    } else {
                        dst = static_cast<uint8_t>(ce.sc.best_victim >= 0 ? ce.sc.best_victim : ts.cache.victim0);
                        pc.state.active_regs[dst] = ce.val;
                    }
                } else {
                    dst = scratch_t;
                }

                pc.ins1 = Instr{ce.rec.op, ce.rec.i, ce.rec.j, dst};
                pc.state.solved_mask = new_solved;
                pc.state.exact_phi = ts.cache.total_phi - rem_phi_gain;
                float synergy_boost = (cfg.pot.mode == ScoringMode::DeepHubBonus)
                                          ? 0.45f * std::max(0.0f, ce.sc.rank_score - ce.sc.phi_gain)
                                          : 0.0f;
                pc.state.sort_key = pc.state.exact_phi - synergy_boost;
                ts.props.push_back(pc);
            };

            for (size_t hi = 0; hi < d1_hit_indices.size() && hi < 3; ++hi) {
                emit_1op_child(ts.cands[d1_hit_indices[hi]], true);
            }

            if (step + 2 <= max_steps && step + 2 < best_complete_ops) {
                struct D2Hit {
                    uint64_t T = 0;
                    uint64_t m_val = 0;
                    int t_bit = -1;
                    PackedRecipe rec_m{};
                    uint8_t op2 = 0;
                    uint8_t reg_c = 0;
                    bool m_first = true;
                    float score = -1e9f;
                };
                D2Hit best_d2[2];
                int n_d2 = 0;

                for (int u = 0; u < ts.cache.n_unsolved; ++u) {
                    uint64_t T = ts.cache.unsolved_T[static_cast<size_t>(u)];
                    int t_bit = ts.cache.unsolved_idx[static_cast<size_t>(u)];
                    PackedRecipe dummy{};
                    if (ts.d1_map.find(T, dummy)) continue;

                    bool found_for_u = false;
                    D2Hit cur{};
                    for (uint8_t c = 0; c < parent.n_active; ++c) {
                        uint64_t vc = parent.active_regs[c];
                        PackedRecipe rm{};
                        uint64_t mv = 0;
                        uint8_t op2 = 0;
                        bool mf = true;
                        bool ok = false;

                        if (T > vc && ts.d1_map.find(T - vc, rm)) {
                            mv = T - vc; op2 = OP_ADD; mf = true; ok = true;
                        } else if (static_cast<u128>(T) + vc <= pz.value_limit &&
                                   ts.d1_map.find(T + vc, rm)) {
                            mv = T + vc; op2 = OP_SUB; mf = true; ok = true;
                        } else if (vc > T && ts.d1_map.find(vc - T, rm)) {
                            mv = vc - T; op2 = OP_SUB; mf = false; ok = true;
                        } else if ((T % vc) == 0 && ts.d1_map.find(T / vc, rm)) {
                            mv = T / vc; op2 = OP_MUL; mf = true; ok = true;
                        } else if (static_cast<u128>(T) * vc <= pz.value_limit &&
                                   ts.d1_map.find(T * vc, rm)) {
                            mv = T * vc; op2 = OP_DIV; mf = true; ok = true;
                        } else if ((vc % T) == 0 && ts.d1_map.find(vc / T, rm)) {
                            mv = vc / T; op2 = OP_DIV; mf = false; ok = true;
                        }

                        if (ok) {
                            auto m_sc = ts.cache.score_candidate(mv, is_full, cfg.pot);
                            float sc = ts.cache.best_d[static_cast<size_t>(u)] + cfg.pot.lambda_unsolved +
                                       0.5f * std::max(0.0f, m_sc.phi_gain);
                            if (!found_for_u || sc > cur.score) {
                                found_for_u = true;
                                cur = D2Hit{T, mv, t_bit, rm, op2, c, mf, sc};
                            }
                        }
                    }

                    if (found_for_u) {
                        if (n_d2 < 2) {
                            best_d2[n_d2++] = cur;
                            if (n_d2 == 2 && best_d2[1].score > best_d2[0].score) {
                                std::swap(best_d2[0], best_d2[1]);
                            }
                        } else if (cur.score > best_d2[1].score) {
                            best_d2[1] = cur;
                            if (best_d2[1].score > best_d2[0].score) {
                                std::swap(best_d2[0], best_d2[1]);
                            }
                        }
                    }
                }

                for (int di = 0; di < n_d2; ++di) {
                    const auto& h = best_d2[di];
                    ProposedChild pc;
                    pc.parent_idx = p_idx;
                    pc.step_delta = 2;
                    pc.state = parent;

                    auto m_sc = ts.cache.score_candidate(h.m_val, is_full, cfg.pot);
                    uint8_t dst_m = scratch_m;
                    bool keep_m = (m_sc.phi_gain > (is_full ? 2.5f : 0.8f));
                    if (keep_m) {
                        if (!is_full) {
                            dst_m = parent.n_active;
                            pc.state.active_regs[dst_m] = h.m_val;
                            pc.state.n_active = static_cast<uint8_t>(parent.n_active + 1);
                        } else {
                            int vslot = (ts.cache.victim0 != h.reg_c) ? ts.cache.victim0 : ts.cache.victim1;
                            if (vslot != h.reg_c && vslot >= 0 && vslot < parent.n_active) {
                                dst_m = static_cast<uint8_t>(vslot);
                                pc.state.active_regs[dst_m] = h.m_val;
                            } else {
                                dst_m = scratch_m;
                            }
                        }
                    }

                    uint64_t new_solved = parent.solved_mask | (uint64_t{1} << h.t_bit);
                    auto it_m = target_to_idx.find(h.m_val);
                    if (it_m != target_to_idx.end()) {
                        new_solved |= (uint64_t{1} << it_m->second);
                    }

                    pc.ins1 = Instr{h.rec_m.op, h.rec_m.i, h.rec_m.j, dst_m};
                    if (h.m_first) {
                        pc.ins2 = Instr{h.op2, dst_m, h.reg_c, scratch_t};
                    } else {
                        pc.ins2 = Instr{h.op2, h.reg_c, dst_m, scratch_t};
                    }
                    pc.state.solved_mask = new_solved;
                    ++pc.state.d2_harvests;

                    StatePotentialCache tmp_c;
                    tmp_c.build(pc.state.active_regs.data(), pc.state.n_active, pz.targets, new_solved, cfg.pot);
                    pc.state.exact_phi = tmp_c.total_phi;
                    pc.state.sort_key = tmp_c.total_phi;
                    ts.props.push_back(pc);
                }
            }

            const int K = std::min(cfg.max_children_per_parent, static_cast<int>(ts.cands.size()));
            if (K > 0) {
                std::partial_sort(
                    ts.cands.begin(),
                    ts.cands.begin() + K,
                    ts.cands.end(),
                    [](const ThreadScratch::CandEntry& a,
                       const ThreadScratch::CandEntry& b) {
                        return a.sc.rank_score > b.sc.rank_score;
                    }
                );
                for (int ci = 0; ci < K; ++ci) {
                    if (ts.cands[static_cast<size_t>(ci)].sc.n_direct_hits > 0) continue;
                    emit_1op_child(ts.cands[static_cast<size_t>(ci)], false);
                }
            }

            per_parent_props[static_cast<size_t>(p_idx)] = ts.props;
        }

        std::vector<ProposedChild> next1, next2;
        for (int p_idx = 0; p_idx < B_sz; ++p_idx) {
            for (const auto& pc : per_parent_props[static_cast<size_t>(p_idx)]) {
                if (pc.step_delta == 1) next1.push_back(pc);
                else next2.push_back(pc);
            }
        }

        auto commit_bucket = [&](std::vector<ProposedChild>& list, int target_step) {
            if (target_step > max_steps || target_step >= best_complete_ops || list.empty()) return;
            std::sort(list.begin(), list.end(), [](const ProposedChild& a, const ProposedChild& b) {
                return a.state.sort_key < b.state.sort_key;
            });

            auto& dst_bucket = buckets[static_cast<size_t>(target_step)];
            std::unordered_set<uint64_t> seen_h;
            seen_h.reserve(dst_bucket.size() + list.size() + 16);
            for (const auto& ex : dst_bucket) seen_h.insert(ex.state_hash());

            const int max_per_parent = std::max(2, cfg.beam_width / 4);
            std::vector<int> parent_cnt(static_cast<size_t>(B_sz), 0);
            std::vector<size_t> deferred;
            int added = 0;

            auto accept = [&](const ProposedChild& pc) {
                BeamState child = pc.state;
                int32_t t1 = static_cast<int32_t>(arena.size());
                arena.push_back(TraceNode{child.trace_tail, pc.ins1});
                if (pc.step_delta == 2) {
                    int32_t t2 = static_cast<int32_t>(arena.size());
                    arena.push_back(TraceNode{t1, pc.ins2});
                    child.trace_tail = t2;
                } else {
                    child.trace_tail = t1;
                }
                dst_bucket.push_back(child);
                ++added;
            };

            for (size_t i = 0; i < list.size() && added < cfg.beam_width; ++i) {
                const auto& pc = list[i];
                uint64_t h = pc.state.state_hash();
                if (seen_h.count(h)) continue;
                if (parent_cnt[static_cast<size_t>(pc.parent_idx)] >= max_per_parent) {
                    deferred.push_back(i);
                    continue;
                }
                seen_h.insert(h);
                ++parent_cnt[static_cast<size_t>(pc.parent_idx)];
                accept(pc);
            }
            for (size_t idx : deferred) {
                if (added >= cfg.beam_width) break;
                const auto& pc = list[idx];
                uint64_t h = pc.state.state_hash();
                if (seen_h.count(h)) continue;
                seen_h.insert(h);
                accept(pc);
            }
        };

        commit_bucket(next1, step + 1);
        commit_bucket(next2, step + 2);

        cur_beam.clear();
        cur_beam.shrink_to_fit();

        auto t_step1 = std::chrono::steady_clock::now();
        step_ms_sum += std::chrono::duration<double, std::milli>(t_step1 - t_step0).count();
        ++steps_done;
    }

    for (int s = last_nonempty_step; s <= max_steps && s < best_complete_ops; ++s) {
        for (const auto& st : buckets[static_cast<size_t>(s)]) {
            int rem = n_targets - std::popcount(st.solved_mask);
            if (rem < best_partial_unsolved ||
                (rem == best_partial_unsolved && st.exact_phi < best_partial_state.exact_phi)) {
                best_partial_unsolved = rem;
                best_partial_state = st;
            }
            if (st.solved_mask == all_targets_mask) {
                found_complete = true;
                best_complete_ops = s;
                best_complete_state = st;
                break;
            }
        }
    }

    auto finalize_candidate = [&](const BeamState& st) -> SingleRunOut {
        SingleRunOut cand;
        std::vector<Instr> raw = reconstruct_trace(arena, st.trace_tail);
        int beam_solved = std::popcount(st.solved_mask);
        int fb = 0;
        if (st.solved_mask != all_targets_mask) {
            fb = complete_remaining_targets_fallback(pz, st, active_cap, raw);
        }
        cand.raw_ops = static_cast<int>(raw.size());
        std::vector<Instr> pruned = eliminate_dead_code(pz, raw);
        auto vr = verify_program_strict(pz, pruned);
        if (!vr.valid) {
            vr = verify_program_strict(pz, raw);
            pruned = raw;
        }
        cand.program = std::move(pruned);
        cand.dce_removed = cand.raw_ops - static_cast<int>(cand.program.size());
        cand.beam_solved = beam_solved;
        cand.fallback_targets = fb;
        cand.d1_harvests = st.d1_harvests;
        cand.d2_harvests = st.d2_harvests;
        cand.direct_hits = st.direct_hits;
        cand.peak_live_regs = vr.peak_live_regs;
        cand.steps_expanded = steps_done;
        cand.avg_ms_per_step = steps_done > 0 ? (step_ms_sum / static_cast<double>(steps_done)) : 0.0;
        cand.valid = vr.valid;
        return cand;
    };

    if (found_complete) {
        res = finalize_candidate(best_complete_state);
    } else {
        res = finalize_candidate(best_partial_state);
        int check_step = std::min(max_steps, last_nonempty_step + 1);
        auto& bk = buckets[static_cast<size_t>(check_step)];
        std::sort(bk.begin(), bk.end(), [](const BeamState& a, const BeamState& b) {
            return a.exact_phi < b.exact_phi;
        });
        for (size_t i = 0; i < bk.size() && i < 3; ++i) {
            auto alt = finalize_candidate(bk[i]);
            if (alt.valid && (!res.valid || alt.program.size() < res.program.size())) {
                res = std::move(alt);
            }
        }
    }
    return res;
}

// Portfolio runner within seconds_budget: runs primary beam_width first (recording first_run_ops),
// then explores diversified beam widths & potential schedules (within the same ScoringMode)
// to test how far the paradigm scales within the CPU budget.
inline SolveResult solve_puzzle_joint_beam(const Puzzle& pz, const SolverConfig& base_cfg) {
    auto t0 = std::chrono::steady_clock::now();
    SolveResult best;

    struct Schedule {
        int beam_w;
        float alpha_q;
        float lambda;
        float finish_conv;
        float synergy_w;
        int max_steps;
    };

    std::vector<Schedule> scheds;
    scheds.push_back({
        base_cfg.beam_width,
        base_cfg.pot.alpha_q,
        base_cfg.pot.lambda_unsolved,
        base_cfg.pot.finish_convexity,
        base_cfg.pot.synergy_weight,
        base_cfg.max_steps
    });

    if (base_cfg.run_portfolio) {
        int w_med = std::max(base_cfg.beam_width, 48);
        int w_wide = std::max(base_cfg.beam_width * 2, 64);
        int w_xl = std::max(base_cfg.beam_width * 3, 96);
        scheds.push_back({w_med, 1.20f, 18.0f, 8.0f, 2.5f, base_cfg.max_steps});
        scheds.push_back({w_med, 1.30f, 14.0f, 5.0f, 1.8f, base_cfg.max_steps});
        scheds.push_back({w_wide, 1.25f, 20.0f, 10.0f, 3.0f, base_cfg.max_steps});
        scheds.push_back({w_wide, 1.15f, 16.0f, 6.0f, 2.2f, base_cfg.max_steps});
        scheds.push_back({w_xl, 1.25f, 16.0f, 7.0f, 2.4f, base_cfg.max_steps});
        scheds.push_back({w_med, 1.10f, 24.0f, 12.0f, 3.5f, base_cfg.max_steps});
        scheds.push_back({w_wide, 1.35f, 12.0f, 4.0f, 1.5f, base_cfg.max_steps});
    }

    int runs_done = 0;
    int first_ops = 0;
    int first_bs = 0;

    for (size_t ri = 0; ri < scheds.size(); ++ri) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ri > 0 && elapsed >= base_cfg.seconds_budget * 0.92) break;

        SolverConfig cfg = base_cfg;
        cfg.beam_width = scheds[ri].beam_w;
        cfg.pot.alpha_q = scheds[ri].alpha_q;
        cfg.pot.lambda_unsolved = scheds[ri].lambda;
        cfg.pot.finish_convexity = scheds[ri].finish_conv;
        cfg.pot.synergy_weight = scheds[ri].synergy_w;
        cfg.max_steps = scheds[ri].max_steps;
        cfg.seed = base_cfg.seed + static_cast<uint64_t>(ri) * 7919ULL;

        // Tighten max_steps once we already have a complete solution
        if (best.valid && !best.program.empty()) {
            cfg.max_steps = std::min(cfg.max_steps, static_cast<int>(best.program.size()) + 16);
        }

        double run_deadline = base_cfg.seconds_budget;
        if (ri == 0 && base_cfg.run_portfolio) {
            run_deadline = std::min(base_cfg.seconds_budget, std::max(12.0, base_cfg.seconds_budget * 0.35));
        }

        auto out = run_single_beam(pz, cfg, run_deadline, t0);
        ++runs_done;
        if (ri == 0) {
            first_ops = static_cast<int>(out.program.size());
            first_bs = out.beam_solved;
        }

        if (out.valid && (!best.valid || out.program.size() < best.program.size() ||
                          (out.program.size() == best.program.size() &&
                           out.peak_live_regs < best.stats.peak_live_regs))) {
            best.program = std::move(out.program);
            best.valid = true;
            best.stats.raw_ops = out.raw_ops;
            best.stats.final_ops = static_cast<int>(best.program.size());
            best.stats.dce_removed = out.dce_removed;
            best.stats.beam_solved_targets = out.beam_solved;
            best.stats.fallback_targets = out.fallback_targets;
            best.stats.d1_harvests = out.d1_harvests;
            best.stats.d2_harvests = out.d2_harvests;
            best.stats.direct_hits = out.direct_hits;
            best.stats.peak_live_regs = out.peak_live_regs;
            best.stats.steps_expanded = out.steps_expanded;
            best.stats.avg_ms_per_step = out.avg_ms_per_step;
            best.stats.winning_run = static_cast<int>(ri);
            best.stats.winning_beam_width = cfg.beam_width;
        }
    }

    best.stats.runs_completed = runs_done;
    best.stats.first_run_ops = first_ops;
    best.stats.first_run_beam_solved = first_bs;
    best.stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    best.stats.dag = compute_dag_metrics(pz, best.program);
    return best;
}

} // namespace jbs
