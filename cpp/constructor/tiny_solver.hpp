#pragma once

#include "types.hpp"
#include "verifier.hpp"

#include <bit>
#include <queue>
#include <unordered_map>
#include <vector>

namespace elf {

// Exact optimal solver for small puzzles where value_limit <= 63 (bitmask over 1..value_limit).
// Uses A* / best-first search with admissible heuristic h(mask) = popcount(target_mask & ~mask).
inline bool solve_tiny_exact(const Puzzle& p, Program& out_prog, size_t max_states = 1500000) {
    if (p.value_limit == 0 || p.value_limit > 63) return false;
    if (p.targets.size() > 16) return false;

    const uint64_t lim = p.value_limit;
    uint64_t start_mask = 0;
    std::array<int8_t, 64> init_reg{};
    init_reg.fill(-1);
    for (size_t k = 0; k < p.starting_values.size(); ++k) {
        uint64_t v = p.starting_values[k];
        if (v >= 1 && v <= lim) {
            start_mask |= (1ULL << v);
            init_reg[v] = static_cast<int8_t>(k);
        }
    }

    uint64_t target_mask = 0;
    for (uint64_t t : p.targets) {
        if (t == 0 || t > lim) return false;
        target_mask |= (1ULL << t);
    }

    if ((target_mask & ~start_mask) == 0ULL) {
        out_prog.clear();
        return true;
    }

    struct Node {
        uint64_t parent_mask;
        uint8_t op;
        uint8_t val_a;
        uint8_t val_b;
        uint8_t val_out;
        uint8_t dist;
    };

    // Bucketed A* (since f = g + h is small integer <= 64)
    std::unordered_map<uint64_t, Node> visited;
    visited.reserve(65536);
    visited.emplace(start_mask, Node{0, 0, 0, 0, 0, 0});

    std::array<std::vector<uint64_t>, 64> buckets;
    int h0 = std::popcount(target_mask & ~start_mask);
    buckets[h0].push_back(start_mask);
    int cur_f = h0;

    uint64_t goal_mask = 0;
    bool found = false;

    while (cur_f < 64) {
        while (cur_f < 64 && buckets[cur_f].empty()) ++cur_f;
        if (cur_f >= 64) break;
        uint64_t mask = buckets[cur_f].back();
        buckets[cur_f].pop_back();

        auto it_cur = visited.find(mask);
        if (it_cur == visited.end()) continue;
        uint8_t g = it_cur->second.dist;
        int h = std::popcount(target_mask & ~mask);
        if (g + h > cur_f) continue;

        if (h == 0) {
            goal_mask = mask;
            found = true;
            break;
        }
        // Check register bound: total distinct values must fit in registers (<= 48)
        if (std::popcount(mask) >= p.registers) continue;
        if (visited.size() >= max_states) break;

        // Extract active values in mask
        uint8_t vals[64];
        int nv = 0;
        uint64_t tmp = mask;
        while (tmp) {
            int v = std::countr_zero(tmp);
            vals[nv++] = static_cast<uint8_t>(v);
            tmp &= tmp - 1;
        }

        auto try_add = [&](uint8_t op, uint8_t a, uint8_t b, uint64_t res) {
            if (res == 0 || res > lim) return;
            uint64_t bit = 1ULL << res;
            if (mask & bit) return;
            uint64_t nmask = mask | bit;
            uint8_t ng = static_cast<uint8_t>(g + 1);
            auto it = visited.find(nmask);
            if (it != visited.end() && it->second.dist <= ng) return;
            visited[nmask] = Node{mask, op, a, b, static_cast<uint8_t>(res), ng};
            int nf = ng + std::popcount(target_mask & ~nmask);
            if (nf < 64) buckets[nf].push_back(nmask);
        };

        for (int ia = 0; ia < nv; ++ia) {
            uint8_t a = vals[ia];
            for (int ib = ia; ib < nv; ++ib) {
                uint8_t b = vals[ib];
                if (static_cast<uint64_t>(a) + b <= lim) try_add(OP_ADD, a, b, a + b);
                if (static_cast<uint64_t>(a) * b <= lim) try_add(OP_MUL, a, b, static_cast<uint64_t>(a) * b);
                if (b > a) try_add(OP_SUB, b, a, b - a);
                if (a > b) try_add(OP_SUB, a, b, a - b);
                if (a % b == 0) try_add(OP_DIV, a, b, a / b);
                if (b % a == 0) try_add(OP_DIV, b, a, b / a);
            }
        }
    }

    if (!found) return false;

    // Reconstruct instructions
    std::vector<Node> steps;
    uint64_t cur = goal_mask;
    while (cur != start_mask) {
        const Node& nd = visited[cur];
        steps.push_back(nd);
        cur = nd.parent_mask;
    }
    std::reverse(steps.begin(), steps.end());

    std::array<int8_t, 64> val_reg = init_reg;
    int next_reg = static_cast<int>(p.starting_values.size());
    Program prog;
    prog.reserve(steps.size());
    for (const auto& st : steps) {
        if (next_reg >= p.registers) return false;
        int ra = val_reg[st.val_a];
        int rb = val_reg[st.val_b];
        if (ra < 0 || rb < 0) return false;
        uint8_t rd = static_cast<uint8_t>(next_reg++);
        prog.push_back(Instr{st.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), rd});
        val_reg[st.val_out] = static_cast<int8_t>(rd);
    }

    if (!verify_program(p, prog).ok) return false;
    out_prog = std::move(prog);
    return true;
}

} // namespace elf
