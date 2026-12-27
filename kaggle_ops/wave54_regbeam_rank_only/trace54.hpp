#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace w54 {
inline bool rank_only = false;
inline int iter = 0;
inline std::string mode;

// These codes describe the original predicate; only the final estimate skip is configurable.
enum Rule { Pass=0, Count=1, Estimate=2 };
inline Rule rule(int k, int best, int ops, int n, double est) {
    if (best > 0) {
        if (ops + n > best + 4) return Count;
        double slack = 8.0 + static_cast<double>(std::max(0, n - 4));
        if (k >= 1 && static_cast<double>(ops) + est > static_cast<double>(best) + slack) return Estimate;
    }
    return Pass;
}
inline bool reject(Rule r) {
    return r == Count || (r == Estimate && !rank_only);
}

template<class Dag>
uint64_t signature(const Dag& dag) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(dag.n_starts);
    for (const auto& nd : dag.nodes) {
        mix(nd.val);
        mix(static_cast<uint64_t>(nd.op));
        mix(nd.pred_a);
        mix(nd.pred_b);
    }
    return h;
}

struct Visit {
    int iteration;
    std::string neighborhood;
    int layer, width, n, ops, best, peak;
    double est;
    uint64_t pool, dag;
    Rule decision;
    int inherited;
    int skipped = 0, duplicate = 0, admitted = 0, expanded = 0, children = 0;
    int considered = 0, op_block = 0, branch_dup = 0, invalid = 0, peak_block = 0;
    int evaluated = 0, post_block = 0, rescue = 0, rescue_invalid = 0, rescue_peak = 0;
    int unvisited = 0;
};
struct Completion {
    int iteration;
    std::string neighborhood;
    int best, raw, via;
    uint64_t graph;
    // 0 beyond cap; 1 duplicate; 2 selected but time-limited; 3 cost; 4 schedule; 5 valid
    int status = 0, dce = -1, remat = 0, remat_added = 0, scheduled = -1, final_ops = -1;
};
inline std::vector<Visit> visits;
inline std::vector<Completion> ends;

inline void write(const std::string& path) {
    std::ofstream g(path + ".visits.csv");
    g << "iteration,nb,layer,width,n,ops,best,peak,est,pool,dag,decision,inherited,skipped,duplicate,admitted,expanded,children,considered,op_block,branch_dup,invalid,peak_block,evaluated,post_block,rescue,rescue_invalid,rescue_peak,unvisited\n"
      << std::setprecision(17);
    for (const auto& v: visits) {
        g << v.iteration << ',' << v.neighborhood << ',' << v.layer << ',' << v.width << ',' << v.n
          << ',' << v.ops << ',' << v.best << ',' << v.peak << ',' << v.est << ',' << v.pool << ',' << v.dag
          << ',' << v.decision << ',' << v.inherited << ',' << v.skipped << ',' << v.duplicate << ',' << v.admitted
          << ',' << v.expanded << ',' << v.children << ',' << v.considered << ',' << v.op_block << ',' << v.branch_dup
          << ',' << v.invalid << ',' << v.peak_block << ',' << v.evaluated << ',' << v.post_block << ',' << v.rescue
          << ',' << v.rescue_invalid << ',' << v.rescue_peak << ',' << v.unvisited << '\n';
    }
    std::ofstream f(path + ".finish.csv");
    f << "iteration,nb,best,raw,via,graph,status,dce,remat,remat_added,scheduled,final_ops\n";
    for (const auto& v: ends) {
        f << v.iteration << ',' << v.neighborhood << ',' << v.best << ',' << v.raw << ',' << v.via
          << ',' << v.graph << ',' << v.status << ',' << v.dce << ',' << v.remat << ',' << v.remat_added
          << ',' << v.scheduled << ',' << v.final_ops << '\n';
    }
    g.close(); f.close();
    if (!g || !f) throw std::runtime_error("trace write failed");
}

inline int sentinels(const std::string& path) {
    int checked = 0;
    for (int k : {0, 1, 10}) for (int best : {-1, 0, 199})
    for (int n : {1, 4, 5, 21}) for (int ops : {81, 203-n, 204-n}) {
        double edge = static_cast<double>(best + 8 + std::max(0,n-4));
        double lo = std::nextafter(edge,-std::numeric_limits<double>::infinity()) - ops;
        double hi = std::nextafter(edge,std::numeric_limits<double>::infinity()) - ops;
        for (double est : {lo, edge-ops, hi, 155.068}) {
            int legacy = 0;
            if (best > 0) {
                if (ops+n > best+4) legacy = 1;
                else if (k>=1 && ops+est > best+8.0+std::max(0,n-4)) legacy=2;
            }
            Rule r = rule(k,best,ops,n,est);
            if (static_cast<int>(r)!=legacy || reject(r)!=(legacy==1 || (!rank_only && legacy==2))) return 81;
            ++checked;
        }
    }
    if (rule(1,199,81,21,155.068)!=Estimate || rule(0,199,81,21,155.068)!=Pass ||
        rule(1,199,183,21,155.068)!=Count || rule(1,199,81,21,143.0)!=Pass) return 82;
    for (int ops : {81,183,60}) {
        Rule r = rule(1,199,ops,21,155.068);
        visits.push_back({1,"macro_suffix",1,4,21,ops,199,43,155.068,11,12,r,0});
        visits.back().skipped = reject(r);
        visits.back().expanded = visits.back().admitted = !reject(r);
    }
    ends.push_back({1,"macro_suffix",199,198,rank_only,13,5,198,0,0,198,198});
    write(path);
    std::cout << "sentinels=" << checked << " rank_only=" << rank_only << " witness_skipped="
              << reject(rule(1,199,81,21,155.068)) << '\n';
    return 0;
}
}
