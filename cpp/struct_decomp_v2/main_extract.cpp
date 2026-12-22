// Stage 1 CLI: Multi-Basin Global Rational, Affine & Monomial Hypergraph Extraction (C++20).

#include "common.hpp"
#include "hypergraph_extract.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
    std::string puzzles_csv;
    std::string ids_arg;
    std::string out_json;
    int threads = 4;
    uint64_t seed = 20262401ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << f << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--puzzles") puzzles_csv = need(a);
        else if (a == "--ids") ids_arg = need(a);
        else if (a == "--out-json") out_json = need(a);
        else if (a == "--threads") threads = std::max(1, std::stoi(need(a)));
        else if (a == "--seed") seed = std::stoull(need(a));
    }

    if (puzzles_csv.empty() || out_json.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " --puzzles <csv> [--ids <file|list>] --out-json <json> [--threads N] [--seed S]\n";
        return 2;
    }

    auto all_puzzles = sd2::load_puzzles_csv(puzzles_csv);
    std::vector<sd2::PuzzleData> puzzles;
    if (!ids_arg.empty()) {
        auto id_list = sd2::parse_ids_arg(ids_arg);
        std::unordered_map<std::string, std::size_t> by_id;
        for (std::size_t i = 0; i < all_puzzles.size(); ++i) by_id[all_puzzles[i].id] = i;
        for (const auto& id : id_list) {
            auto it = by_id.find(id);
            if (it != by_id.end()) puzzles.push_back(all_puzzles[it->second]);
        }
    } else {
        puzzles = std::move(all_puzzles);
    }

    const int nP = static_cast<int>(puzzles.size());
    std::vector<sd2::PuzzleHypergraph> hgs(static_cast<std::size_t>(nP));
    std::vector<double> elapsed_ms(static_cast<std::size_t>(nP), 0.0);

    auto t_all = std::chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
    for (int i = 0; i < nP; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        hgs[static_cast<std::size_t>(i)] = sd2::extract_puzzle_hypergraph(
            puzzles[static_cast<std::size_t>(i)],
            seed + static_cast<uint64_t>(i) * 1009ULL);
        auto t1 = std::chrono::steady_clock::now();
        elapsed_ms[static_cast<std::size_t>(i)] =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    sd2::write_hypergraphs_json(out_json, hgs);
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();

    for (int i = 0; i < nP; ++i) {
        const auto& hg = hgs[static_cast<std::size_t>(i)];
        std::cout << "[EXTRACT] " << hg.id
                  << " nodes=" << hg.nodes.size()
                  << " edges=" << hg.edges.size()
                  << " consts=" << hg.const_costs.size()
                  << " rat=" << hg.rat_pairs_found
                  << " sm=" << hg.smooth_hubs_found
                  << " atoms=" << hg.atom_hubs_found
                  << " d2m=" << hg.deg2_monomials
                  << " d3m=" << hg.deg3_monomials
                  << " 2hub=" << hg.two_hub_edges
                  << " " << std::fixed << std::setprecision(1) << elapsed_ms[static_cast<std::size_t>(i)] << "ms\n";
    }
    std::cout << "[EXTRACT DONE] puzzles=" << nP << " wall=" << std::fixed << std::setprecision(2) << wall_s << "s\n";
    return 0;
}
