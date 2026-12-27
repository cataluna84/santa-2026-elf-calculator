#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <vector>

#include "../cpp/d3_twoptr_mitm/d3_table.hpp"
#include "../cpp/sm_hub_lns/sm_beam.hpp"

namespace {

bool sharing(const sm_hub::ExactPoolIndex& pool) {
    sm_hub::BeamConfig cfg;
    cfg.budget_ops = 3;
    std::mt19937_64 rng(1);
    auto run = [&](const std::vector<uint64_t>& targets,
                   const std::vector<sm_hub::AlgebraicAnchor>& anchors = {}) {
        return sm_hub::run_multi_target_beam(pool, anchors, targets, cfg, rng, nullptr);
    };
    const auto result = run({8, 16});
    if (!result.complete || result.ops_used != 3 || result.steps.size() != 3) return false;
    std::set<uint64_t> known{2};
    for (const auto& step : result.steps) {
        uint64_t out = 0;
        if (!known.contains(step.a) || !known.contains(step.b) ||
            !sm_hub::eval_op(step.op, step.a, step.b, pool.limit, out) || out != step.out) return false;
        known.insert(out);
    }
    if (!known.contains(8) || !known.contains(16)) return false;

    // With one-step recipes, 4 has to enter through the child or the supplied anchor.
    cfg.max_recipe_ops = 1;
    if (!run({4, 16, 32}).complete) return false;
    sm_hub::AlgebraicAnchor anchor;
    anchor.val = 4;
    anchor.steps = {{sm_hub::OP_MUL, 2, 2, 4}};
    const auto seeded = run({16, 32}, {anchor});
    if (!seeded.complete || seeded.anchors_committed != 1) return false;

    cfg.max_recipe_ops = 6;
    cfg.budget_ops = 2;
    if (run({8, 16}).complete) return false;
    cfg.budget_ops = 1;
    return run({2, 4, 4}).complete && !run({4, 8}).complete;
}

bool division(const sm_hub::ExactPoolIndex& pool) {
    std::vector<sm_hub::OpStep> recipe;
    int cost = 0;
    using sm_hub::beam_detail::solve_target;
    if (!solve_target(pool, {6, 30}, 5, 1, recipe, cost) || cost != 1 || recipe.size() != 1)
        return false;
    if (recipe[0].op != sm_hub::OP_DIV || recipe[0].a != 30 ||
        recipe[0].b != 6 || recipe[0].out != 5) return false;
    return !solve_target(pool, {6, 31}, 5, 1, recipe, cost) &&
           !solve_target(pool, {6, 30}, 5, 0, recipe, cost) &&
           solve_target(pool, {6}, 1, 1, recipe, cost) && cost == 1;
}

bool radix() {
    using d3_twoptr::D3RawEntry;
    std::vector<D3RawEntry> scratch;
    for (uint32_t n : {70000U, 65535U, 65536U, 70003U}) {
        std::vector<D3RawEntry> data;
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t key = n == 70003U ? uint64_t((n - i) % 211U) << 29 : n - i;
            data.push_back({key, i, ~i});
        }
        auto expected = data;
        std::stable_sort(expected.begin(), expected.end(),
                         [](auto a, auto b) { return a.val < b.val; });
        d3_twoptr::parallel_radix_sort_d3(data, scratch, n == 70003U ? uint64_t{211} << 29 : n, 4);
        for (uint32_t i = 0; i < n; ++i) {
            if (data[i].val != expected[i].val || data[i].lhs != expected[i].lhs ||
                data[i].meta != expected[i].meta) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
#ifdef _OPENMP
    int team = 0;
#pragma omp parallel num_threads(4)
    {
#pragma omp single
        team = omp_get_num_threads();
    }
    std::cout << "max=" << omp_get_max_threads() << " team=" << team << '\n';
#endif
    sm_hub::ExactPoolIndex pool;
    pool.build({2}, {}, {}, 1000);
    const bool shared = sharing(pool), quotient = division(pool), sorted = radix();
    std::cout << "sharing=" << shared << " division=" << quotient << " radix=" << sorted << '\n';
    return shared && quotient && sorted ? 0 : 1;
}
