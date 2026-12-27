#pragma once

#include "value_set.hpp"
#include "../d3_twoptr_mitm/twoptr_matcher.hpp"

#include <chrono>
#include <unordered_map>

namespace triwalk::rederive {

using Clock = std::chrono::steady_clock;
using Step = d3_twoptr::OpStep;
using Path = std::vector<Step>;
using Values = std::vector<uint64_t>;
using Dag = reg_sched::FixedDag;

struct Stats {
    uint64_t tries = 0, queries = 0, hits = 0, accepts = 0, lateral = 0;
    uint64_t peak_rejects = 0, partial = 0, deep_queries = 0;
    double seconds = 0;
    Stats& operator+=(const Stats& s) {
        tries += s.tries;
        queries += s.queries;
        hits += s.hits;
        accepts += s.accepts;
        lateral += s.lateral;
        peak_rejects += s.peak_rejects;
        partial += s.partial;
        deep_queries += s.deep_queries;
        seconds += s.seconds;
        return *this;
    }
};

struct Cut {
    int root;
    int freed = 1;
    std::vector<bool> blocked;
    Values kept;
};

inline std::vector<int> readers(const Dag& d) {
    std::vector<int> counts(d.num_nodes);
    for (int i = 0; i < d.num_nodes; ++i) {
        if (d.is_start[i]) continue;
        ++counts[d.pred_a[i]];
        if (d.pred_b[i] != d.pred_a[i]) ++counts[d.pred_b[i]];
    }
    return counts;
}

// Lifted instruction IDs are topological. A helper is private only after
// its last distinct consumer dies. A transient target is itself a use.
inline Cut cut(const Dag& d, std::vector<int> refs, int root) {
    Cut c{root, 1, std::vector<bool>(d.num_nodes), {}};
    c.blocked[root] = true;
    for (int i = root; i >= 0; --i) {
        if (!c.blocked[i]) continue;
        auto drop = [&](int p) {
            if (--refs[p] == 0 && !d.is_start[p] && !d.is_target[p]) {
                c.blocked[p] = true;
                ++c.freed;
            }
        };
        drop(d.pred_a[i]);
        if (d.pred_a[i] != d.pred_b[i]) drop(d.pred_b[i]);
    }
    // Descendants still execute, but are not available for the new recipe.
    for (int i = root + 1; i < d.num_nodes; ++i)
        c.blocked[i] = c.blocked[d.pred_a[i]] || c.blocked[d.pred_b[i]];
    for (int i = 0; i < d.num_nodes; ++i)
        if (!c.blocked[i]) c.kept.push_back(d.values[i]);
    std::sort(c.kept.begin(), c.kept.end());
    c.kept.erase(std::unique(c.kept.begin(), c.kept.end()), c.kept.end());
    return c;
}

inline bool has(const Values& a, uint64_t x) {
    return std::binary_search(a.begin(), a.end(), x);
}

// Invert a final operation with one known input. No multiplication or
// addition is evaluated until the result is known to fit.
template<class Accept>
inline bool inverse(uint64_t t, uint64_t k, uint64_t limit, Accept accept) {
    using namespace d3_twoptr;
    return (t > k && accept(t-k, Step{OP_ADD,t-k,k,t})) ||
           (t <= limit-k && accept(t+k, Step{OP_SUB,t+k,k,t})) ||
           (k > t && accept(k-t, Step{OP_SUB,k,k-t,t})) ||
           (k > 1 && t%k == 0 && accept(t/k, Step{OP_MUL,t/k,k,t})) ||
           (k > 1 && t <= limit/k && accept(t*k, Step{OP_DIV,t*k,k,t})) ||
           (k >= t && k%t == 0 && accept(k/t, Step{OP_DIV,k,k/t,t}));
}

struct Index {
    const Values& k;
    const uint64_t limit;
    Values one, two;
    StampedU64Set one_set;

    Index(const Values& kept, uint64_t cap) : k(kept), limit(cap) {
        for (size_t i = 0; i < k.size(); ++i)
            for (size_t j = 0; j <= i; ++j) expand(k[i], k[j], one);
        unique(one);
        one_set.init(one.size());
        for (auto x : one) one_set.insert(x);
    }

    void expand(uint64_t a, uint64_t b, Values& dst) const {
        if (a < b) std::swap(a, b);
        if (a <= limit-b) dst.push_back(a+b);
        if (a > b) dst.push_back(a-b);
        if (a <= limit/b) dst.push_back(a*b);
        if (a%b == 0) dst.push_back(a/b);
    }

    static void unique(Values& a) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }

    // Packed D3Table witnesses use byte-sized K indices. Large incumbents
    // exceed 256 nodes, so stream only values and recover witnesses on hits.
    bool materialize(Clock::time_point until) {
        if (k.empty() || one.size() > 96000000 / (4*k.size()+2)) return false;
        two.reserve((4*k.size()+2) * one.size());
        for (auto x : one) {
            if (Clock::now() >= until) return false;
            for (auto y : k) expand(x, y, two);
            if (x <= limit-x) two.push_back(x+x);
            if (x <= limit/x) two.push_back(x*x);
        }
        Values tmp(two.size());
        std::vector<size_t> buckets(65536);
        for (int shift = 0; shift < 64 && (limit >> shift); shift += 16) {
            if (Clock::now() >= until) return false;
            std::fill(buckets.begin(), buckets.end(), 0);
            for (auto x : two) ++buckets[(x >> shift) & 65535];
            size_t pos = 0;
            for (auto& b : buckets) { size_t count = b; b = pos; pos += count; }
            for (auto x : two) tmp[buckets[(x >> shift) & 65535]++] = x;
            tmp.swap(two);
        }
        two.erase(std::unique(two.begin(), two.end()), two.end());
        return true;
    }

    bool direct(uint64_t t, int cost, Path& out) const {
        if (has(k, t)) return true;
        if (!cost) return false;
        if (one_set.contains(t)) {
            for (auto x : k)
                if (inverse(t, x, limit, [&](auto y, Step s) {
                    if (!has(k,y)) return false;
                    out.push_back(s);
                    return true;
                })) return true;
            return false;
        }
        if (cost < 2) return false;
        auto append = [&](uint64_t y, Step s) {
            if (!one_set.contains(y) || !direct(y,1,out)) return false;
            out.push_back(s);
            return true;
        };
        for (auto x : k)
            if (inverse(t,x,limit,append)) return true;
        if (t%2 == 0 && append(t/2, {d3_twoptr::OP_ADD,t/2,t/2,t})) return true;
        auto r = isqrt_u64(t);
        return r*r == t && append(r, {d3_twoptr::OP_MUL,r,r,t});
    }

    // D1 op D1, D2 op D1, D2 op D2. The frozen matchers scan sorted
    // operands. The smaller list is enough to check products and quotients.
    bool split(uint64_t t, int cost, Path& out) const {
        using namespace d3_twoptr;
        const Values& a = cost == 5 ? two : one;
        const Values& b = cost == 3 ? one : two;
        if (a.empty() || b.empty()) return false;
        Step last{};
        auto sum = [&](size_t i, size_t j) { last = {OP_ADD,a[i],b[j],t}; };
        auto diff = [&](size_t j, size_t i) { last = {OP_SUB,b[j],a[i],t}; };
        if (cost == 4) {
            d3_twoptr::detail::twoptr_sum_small_large(a,b,t,1,sum);
            if (!last.out) d3_twoptr::detail::twoptr_diff_large_minus_small(b,a,t,limit,1,diff);
            if (!last.out) d3_twoptr::detail::twoptr_diff_small_minus_large(a,b,t,1,
                [&](size_t i, size_t j) { last = {OP_SUB,a[i],b[j],t}; });
        } else {
            d3_twoptr::detail::twoptr_same_sum(a,t,1,sum);
            if (!last.out) d3_twoptr::detail::twoptr_same_diff(a,t,limit,1,diff);
        }
        if (!last.out) {
            for (auto x : a) {
                if (x > 1 && t%x == 0 && has(b,t/x)) last = {OP_MUL,x,t/x,t};
                else if (x > 1 && x <= limit/t && has(b,x*t)) last = {OP_DIV,x*t,x,t};
                else if (cost == 4 && x >= t && x%t == 0 && has(b,x/t)) last = {OP_DIV,x,x/t,t};
                if (last.out) break;
                if (cost != 4 && x > t/x && x > limit/t) break;
            }
        }
        if (!last.out || !direct(last.a,2,out) || !direct(last.b,2,out)) return false;
        out.push_back(last);
        return true;
    }

    bool shallow(uint64_t t, int budget, Path& out) const {
        if (direct(t,budget,out)) return true;
        if (budget < 3) return false;
        if (split(t,3,out)) return true;
        for (auto x : k)
            if (inverse(t,x,limit,[&](auto y, Step s) {
                if (!direct(y,2,out)) return false;
                out.push_back(s);
                return true;
            })) return true;
        return false;
    }

    bool deep(uint64_t t, int budget, Path& out) const {
        if (split(t,4,out)) return true;
        if (budget < 5) return false;
        // QR: t = q*x +/- r, q in D2, x in D1, r kept.
        for (auto x : one) {
            if (x <= 1) continue;
            for (auto q : {t/x, t/x+1}) {
                if (q <= 1 || q > limit/x) continue;
                auto p = q*x;
                auto r = p > t ? p-t : t-p;
                if (has(k,r) && has(two,q) && direct(x,1,out) && direct(q,2,out)) {
                    out.push_back({d3_twoptr::OP_MUL,x,q,p});
                    out.push_back({p > t ? d3_twoptr::OP_SUB : d3_twoptr::OP_ADD,p,r,t});
                    return true;
                }
            }
        }
        return split(t,5,out);
    }
};

// Keep every old consumer edge pinned to the root's instruction ID. Dead
// helpers become unreachable and are pruned by the fixed-DAG scheduler.
inline reg_sched::ScheduleResult schedule(const PuzzleContext& ctx, Dag d, const Cut& c,
                                          const Path& path, uint64_t seed) {
    std::unordered_map<uint64_t,int> available;
    for (int i = 0; i < d.num_nodes; ++i)
        if (!c.blocked[i]) available.emplace(d.values[i], i);
    if (path.empty() || path.back().out != d.values[c.root]) return {};
    for (const auto& s : path) {
        if (available.count(s.out)) continue;
        if (!available.count(s.a) || !available.count(s.b)) return {};
        auto op = static_cast<reg_sched::Op>(s.op);
        uint64_t z = 0;
        if (!reg_sched::eval_op(op,s.a,s.b,ctx.value_limit,z) || z != s.out) return {};
        int i = c.root;
        if (s.out != d.values[c.root]) {
            i = d.num_nodes++;
            d.values.push_back(z);
            d.pred_a.push_back(-1);
            d.pred_b.push_back(-1);
            d.op.push_back(op);
            d.is_start.push_back(false);
            d.is_target.push_back(false);
            d.any_defined_unit.push_back(false);
        } else if (&s != &path.back()) return {};
        d.pred_a[i] = available.at(s.a);
        d.pred_b[i] = available.at(s.b);
        d.op[i] = op;
        available.emplace(z,i);
    }
    reg_sched::ScheduleOptions opts;
    opts.target_registers = ctx.num_registers;
    opts.allow_cross_recipes = false;
    opts.early_stop_at_target = true;
    opts.seed = seed;
    auto result = reg_sched::schedule_fixed_dag(ctx.spec,d,opts);
    if (!result.feasible && result.peak_registers <= ctx.num_registers + 4) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.time_budget_ms = 50;
        result = reg_sched::schedule_fixed_dag(ctx.spec,d,opts);
    }
    return result;
}

struct Shift { uint64_t u; Step last; };

inline std::vector<Shift> shifts(uint64_t t, const Values& k, uint64_t limit) {
    std::vector<Shift> last;
    for (auto g : k) {
        if (t > g) last.push_back({t-g,{d3_twoptr::OP_ADD,t-g,g,t}});
        if (t <= limit-g) last.push_back({t+g,{d3_twoptr::OP_SUB,t+g,g,t}});
        if (g > t) last.push_back({g-t,{d3_twoptr::OP_SUB,g,g-t,t}});
    }
    return last;
}

template<class Offer>
bool shifted(Index& idx, uint64_t t, int budget, Clock::time_point until, Stats& st, Offer offer) {
    std::vector<Shift> misses;
    std::vector<Path> hits;
    auto probe = [&](Shift query, bool deep) {
        auto [u,last] = query;
        Path steps;
        if (deep) ++st.deep_queries;
        else ++st.queries;
        if (deep ? idx.deep(u,budget,steps) : idx.shallow(u,budget,steps)) {
            ++st.hits;
            steps.push_back(last);
            hits.push_back(std::move(steps));
        } else if (!deep) misses.push_back(query);
    };
    auto submit = [&]() {
        std::stable_sort(hits.begin(),hits.end(),[](const Path& a, const Path& b) {
            return a.size() < b.size();
        });
        for (auto& steps : hits) if (offer(steps)) return true;
        hits.clear();
        return false;
    };
    for (auto last : shifts(t,idx.k,idx.limit)) {
        if (Clock::now() >= until) { ++st.partial; return submit(); }
        probe(last,false);
    }
    if (submit()) return true;
    if (budget >= 4 && !misses.empty()) {
        if (!idx.materialize(until)) { ++st.partial; return false; }
        for (auto last : misses) {
            if (Clock::now() >= until) { ++st.partial; return false; }
            probe(last,true);
            if (!hits.empty() && submit()) return true;
        }
    }
    return false;
}

template<class Offer>
bool hub(Index& idx, uint64_t t, int budget, Clock::time_point until, Stats& st, Offer offer) {
    Path steps;
    ++st.queries;
    if (!idx.shallow(t,budget,steps)) {
        if (budget < 4) return false;
        if (!idx.materialize(until)) { ++st.partial; return false; }
        ++st.deep_queries;
        if (!idx.deep(t,budget,steps)) return false;
    }
    ++st.hits;
    if (offer(steps)) return true;
    // A tie often reproduces the old helper. Try other two-write witnesses
    // before giving up on this hub.
    if (steps.size() != 2) return false;
    for (auto x : idx.k) {
        if (inverse(t,x,idx.limit,[&](auto y, Step last) {
            if (y == steps.front().out || !idx.one_set.contains(y)) return false;
            Path alternative;
            if (!idx.direct(y,1,alternative)) return false;
            alternative.push_back(last);
            return offer(alternative);
        })) return true;
    }
    return false;
}

template<class Accept>
bool sweep(const PuzzleContext& ctx, const std::vector<reg_sched::Instruction>& program,
           bool hubs, bool lateral, Clock::time_point until, Stats& st, Accept accept) {
    auto d = reg_sched::lift_program_to_fixed_dag(ctx.spec,program);
    const auto refs = readers(d);
    std::vector<Cut> cuts;
    for (int i = 0; i < d.num_nodes; ++i) {
        if (d.is_start[i]) continue;
        if (hubs ? refs[i] < 2 : (!d.is_target[i] || refs[i] != 0)) continue;
        auto c = cut(d,refs,i);
        if (c.freed >= (hubs ? 2 : 4) && !has(c.kept,d.values[i])) cuts.push_back(std::move(c));
    }
    // Test inexpensive budgets first so one large split cannot starve the
    // remaining roots. Strict improvements restart on the new graph.
    std::stable_sort(cuts.begin(),cuts.end(),[](const Cut& a, const Cut& b) {
        return a.freed < b.freed;
    });
    for (const auto& c : cuts) {
        if (Clock::now() >= until) break;
        ++st.tries;
        uint64_t t = d.values[c.root];
        Index idx(c.kept,ctx.value_limit);
        auto offer = [&](const Path& path) {
            if (Clock::now() >= until) return false;
            const int len = static_cast<int>(program.size());
            const int cost = static_cast<int>(path.size());
            if (cost > c.freed || (cost == c.freed && !(hubs && lateral))) return false;
            auto result = schedule(ctx,d,c,path,splitmix64(t));
            if (!result.feasible || !result.verified || result.peak_registers > ctx.num_registers) {
                if (result.valid_program && result.peak_registers >= 49 && result.peak_registers <= 52)
                    ++st.peak_rejects;
                return false;
            }
            bool tie = result.num_instructions == len;
            if (result.num_instructions > len || (tie && !(hubs && lateral))) return false;
            if (!accept(std::move(result),tie)) return false;
            ++st.accepts;
            if (tie) ++st.lateral;
            return true;
        };
        if (hubs ? hub(idx,t,c.freed-(lateral ? 0 : 1),until,st,offer)
                 : shifted(idx,t,c.freed-2,until,st,offer)) return true;
    }
    return false;
}

}  // namespace triwalk::rederive
