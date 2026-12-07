#pragma once

// Clean-room fast fallback C++ seed constructor (shared bank + signed base-B Horner + reg_sched).
// Used only when --init does not provide a seed program for a puzzle ID.

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "reg_sched.hpp"
#include "verifier.hpp"

namespace d2_engine {

inline reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
    spec.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) spec.targets.push_back(static_cast<uint64_t>(v));
    spec.value_limit = static_cast<uint64_t>(p.value_limit);
    spec.num_registers = p.registers;
    return spec;
}

inline std::vector<santa2026::Instruction> from_sched_program(
    const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

inline std::vector<reg_sched::Instruction> to_sched_program(
    const std::vector<santa2026::Instruction>& prog) {
    std::vector<reg_sched::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        reg_sched::Op op = reg_sched::Op::Add;
        reg_sched::char_to_op(ins.op, op);
        out.push_back(reg_sched::Instruction{
            op,
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)});
    }
    return out;
}

// Build a compact clean-room seed using a shared digit bank + signed base-B Horner representation,
// trying several radices B in {16, 32, 64, 128, 256} and picking the shortest verified 48-reg schedule.
inline std::vector<santa2026::Instruction> build_clean_seed_program(
    const santa2026::Puzzle& puzzle,
    uint64_t seed = 1) {
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    const auto spec = to_sched_spec(puzzle);

    std::vector<santa2026::Instruction> best_prog;

    auto try_radix = [&](uint64_t B) {
        if (B > L) return;
        std::unordered_set<uint64_t> vals;
        for (int64_t s : puzzle.starting_values) vals.insert(static_cast<uint64_t>(s));

        auto add_val = [&](uint64_t v) {
            if (v >= 1ULL && v <= L) vals.insert(v);
        };

        // Always include 1 (via reg[0]/reg[0])
        add_val(1ULL);
        // Build small powers of 2 up to B
        uint64_t p = 1ULL;
        while (p * 2ULL <= B && p * 2ULL <= L) {
            p *= 2ULL;
            add_val(p);
        }
        // Build half-radix digits 1..B/2 via addition from powers of 2 / earlier digits
        uint64_t half_B = B / 2ULL;
        for (uint64_t d = 2ULL; d <= half_B && d <= L; ++d) {
            if (vals.count(d)) continue;
            // d = 2^k + rem or 2^k - rem
            uint64_t hi = 1ULL;
            while (hi * 2ULL <= d) hi *= 2ULL;
            if (vals.count(d - hi)) {
                add_val(d);
            } else {
                // Ensure binary addition chain
                uint64_t cur = hi;
                for (int bit = 62; bit >= 0; --bit) {
                    uint64_t bitv = 1ULL << bit;
                    if (bitv < hi && (d & bitv)) {
                        cur += bitv;
                        add_val(cur);
                    }
                }
            }
        }
        add_val(B);

        // Emit each target via signed base-B Horner (digits in [-B/2, B/2])
        for (int64_t t_signed : puzzle.targets) {
            uint64_t t = static_cast<uint64_t>(t_signed);
            if (vals.count(t)) continue;

            // Compute signed balanced digits in [-half_B, half_B]
            std::vector<int64_t> digits;
            uint64_t rem = t;
            while (rem > 0ULL) {
                uint64_t r = rem % B;
                rem /= B;
                if (r > half_B) {
                    digits.push_back(static_cast<int64_t>(r) - static_cast<int64_t>(B));
                    rem += 1ULL;
                } else {
                    digits.push_back(static_cast<int64_t>(r));
                }
            }
            if (digits.empty()) continue;

            // Evaluate Horner top-down, guarding against intermediate overflow > L!
            uint64_t acc = static_cast<uint64_t>(digits.back());
            if (!vals.count(acc)) {
                // fallback binary build of acc
                uint64_t cur = 0ULL;
                for (int bit = 62; bit >= 0; --bit) {
                    if (cur > 0ULL) {
                        cur *= 2ULL;
                        add_val(cur);
                    }
                    if (acc & (1ULL << bit)) {
                        cur += 1ULL;
                        add_val(cur);
                    }
                }
            }
            bool ok = true;
            for (int idx = static_cast<int>(digits.size()) - 2; idx >= 0; --idx) {
                int64_t d = digits[idx];
                __extension__ unsigned __int128 prod =
                    static_cast<unsigned __int128>(acc) * static_cast<unsigned __int128>(B);
                if (prod > L) {
                    ok = false;
                    break;
                }
                acc = static_cast<uint64_t>(prod);
                add_val(acc);
                if (d > 0) {
                    if (acc > L - static_cast<uint64_t>(d)) {
                        ok = false;
                        break;
                    }
                    acc += static_cast<uint64_t>(d);
                    add_val(acc);
                } else if (d < 0) {
                    uint64_t ad = static_cast<uint64_t>(-d);
                    if (acc <= ad) {
                        ok = false;
                        break;
                    }
                    acc -= ad;
                    add_val(acc);
                }
            }

            if (!ok || acc != t) {
                // Ceiling-safe unsigned base-B Horner (never exceeds t <= L!)
                std::vector<uint64_t> udigits;
                uint64_t urem = t;
                while (urem > 0ULL) {
                    udigits.push_back(urem % B);
                    urem /= B;
                }
                // Make sure every unsigned digit is buildable from half_B
                for (uint64_t ud : udigits) {
                    if (ud > 0ULL && !vals.count(ud)) {
                        if (ud < B && vals.count(B - ud)) {
                            add_val(ud);  // B - (B - ud)
                        } else {
                            uint64_t cur = 0ULL;
                            for (int bit = 62; bit >= 0; --bit) {
                                if (cur > 0ULL) { cur *= 2ULL; add_val(cur); }
                                if (ud & (1ULL << bit)) { cur += 1ULL; add_val(cur); }
                            }
                        }
                    }
                }
                uint64_t uacc = udigits.back();
                for (int idx = static_cast<int>(udigits.size()) - 2; idx >= 0; --idx) {
                    uacc *= B;
                    add_val(uacc);
                    if (udigits[idx] > 0ULL) {
                        uacc += udigits[idx];
                        add_val(uacc);
                    }
                }
            }
        }

        std::vector<uint64_t> vset(vals.begin(), vals.end());
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = puzzle.registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = false;
        opts.max_recomputations = 0;
        opts.seed = seed ^ B;
        opts.verify = true;

        auto sr = reg_sched::schedule_value_set(spec, vset, opts);
        if (!sr.feasible) {
            opts.mode = reg_sched::Mode::Thorough;
            opts.time_budget_ms = 120.0;
            opts.max_recomputations = 2;
            sr = reg_sched::schedule_value_set(spec, vset, opts);
        }
        if (sr.feasible && sr.verified) {
            auto cand = from_sched_program(sr.program);
            auto vr = santa2026::verify_program(puzzle, cand, false);
            if (vr.valid && (best_prog.empty() || cand.size() < best_prog.size())) {
                best_prog = std::move(cand);
            }
        }
    };

    if (L <= 64ULL) {
        try_radix(4ULL);
        try_radix(8ULL);
    } else {
        for (uint64_t B : {16ULL, 32ULL, 64ULL, 128ULL}) {
            if (B <= L) try_radix(B);
        }
    }

    // Ultimate ceiling-safe binary fallback (uses only 2 registers, always valid)
    if (best_prog.empty()) {
        std::vector<santa2026::Instruction> prog;
        int reg_one = 0;
        bool has_one = false;
        for (size_t i = 0; i < puzzle.starting_values.size(); ++i) {
            if (puzzle.starting_values[i] == 1) {
                reg_one = static_cast<int>(i);
                has_one = true;
                break;
            }
        }
        int scratch = puzzle.registers - 1;
        if (!has_one) {
            reg_one = puzzle.registers - 2;
            prog.push_back({'/', 0, 0, reg_one});
        }
        for (int64_t t_signed : puzzle.targets) {
            uint64_t t = static_cast<uint64_t>(t_signed);
            bool already = false;
            for (int64_t s : puzzle.starting_values) {
                if (static_cast<uint64_t>(s) == t) already = true;
            }
            if (already || t == 1ULL) continue;
            int msb = 63;
            while (msb > 0 && ((t >> msb) & 1ULL) == 0ULL) --msb;
            // Start scratch = 2 = 1 + 1 (or 1)
            bool init = false;
            for (int b = msb - 1; b >= 0; --b) {
                if (!init) {
                    prog.push_back({'+', reg_one, reg_one, scratch});
                    init = true;
                } else {
                    prog.push_back({'+', scratch, scratch, scratch});
                }
                if ((t >> b) & 1ULL) {
                    prog.push_back({'+', scratch, reg_one, scratch});
                }
            }
        }
        best_prog = std::move(prog);
    }

    return best_prog;
}

}  // namespace d2_engine
