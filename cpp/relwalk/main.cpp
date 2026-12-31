#include <atomic>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <omp.h>
#include "relwalk.hpp"
#include "reg_sched.hpp"
#define main sm_main
#include "../sm_hub_lns/main.cpp"  // CSV and program I/O helpers
#undef main

using relwalk::u64;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool pack(const santa2026::Puzzle& p, const relwalk::Walker& w, bool thorough, u64 seed, std::vector<santa2026::Instruction>& out, int& peak) {
    reg_sched::FixedDag fd{};
    std::vector<int> id(relwalk::MAXN, -1);
    std::unordered_set<u64> tset(p.targets.begin(), p.targets.end());
    for (int i = 0; i < w.nn; ++i) {
        const int s = w.ord[i];
        const u64 v = w.val[s];
        id[static_cast<size_t>(s)] = fd.num_nodes++;
        fd.values.push_back(v);
        fd.is_start.push_back(i < w.nstart);
        fd.is_target.push_back(tset.count(v) != 0);
        int a = w.par[s][0], b = w.par[s][1];
        auto op = reg_sched::Op::Add;
        const bool unit = i >= w.nstart && a == -2;
        if (i >= w.nstart && !unit) {
            if (w.val[a] < w.val[b]) std::swap(a, b);
            const u64 x = w.val[a], y = w.val[b];
            op = x + y == v ? reg_sched::Op::Add : x - y == v ? reg_sched::Op::Sub : static_cast<unsigned __int128>(x) * y == v ? reg_sched::Op::Mul : reg_sched::Op::Div;
        } else if (unit) op = reg_sched::Op::Div;
        fd.pred_a.push_back(i < w.nstart || unit ? -1 : id[static_cast<size_t>(a)]);
        fd.pred_b.push_back(i < w.nstart || unit ? -1 : id[static_cast<size_t>(b)]);
        fd.op.push_back(op);
        fd.any_defined_unit.push_back(unit);
    }
    reg_sched::PuzzleSpec spec{};
    for (int64_t v : p.starting_values) { spec.starting_values.push_back(static_cast<u64>(v)); fd.start_node_ids.push_back(id[static_cast<size_t>(w.look(static_cast<u64>(v)))]); }
    for (int64_t t : p.targets) spec.targets.push_back(static_cast<u64>(t));
    spec.value_limit = static_cast<u64>(p.value_limit);
    spec.num_registers = p.registers;
    reg_sched::ScheduleOptions o{};
    o.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
    o.target_registers = p.registers;
    o.minimize_peak_strictly = true;
    o.max_recomputations = 0;
    o.time_budget_ms = thorough ? 400.0 : 40.0;
    o.seed = seed;
    const auto sr = reg_sched::schedule_fixed_dag(spec, fd, o);
    peak = sr.peak_registers;
    if (!sr.feasible || !sr.verified || sr.program.empty()) return false;
    out.clear();
    for (const auto& q : sr.program) out.push_back({reg_sched::op_to_char(q.op), static_cast<int>(q.i), static_cast<int>(q.j), static_cast<int>(q.d)});
    const auto vr = santa2026::verify_program(p, out, true);
    return vr.valid && vr.peak_live_regs <= p.registers;
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const char* k, const char* d) { return a.count(k) ? a[k] : std::string(d); };
    for (const char* k : {"--puzzles", "--init", "--ids", "--out"})
        if (!a.count(k)) { std::fprintf(stderr, "missing %s\nusage: relwalk --puzzles CSV --init CSV --ids ID,... --out CSV [--seconds N] [--threads N] [--seeds N] [--seed N] [--kmax HEAT] [--cycle SECONDS] [--log JSONL] [--wide-dir DIR]\n", k); return 2; }
    const auto pz = load_puzzles_csv(a["--puzzles"]);
    auto init = load_programs_csv(a["--init"]);
    std::map<std::string, santa2026::Puzzle> P;
    for (const auto& p : pz) P[p.id] = p;
    const auto ids = parse_ids_arg(a["--ids"]);
    const double sec = std::stod(get("--seconds", "20"));
    const int threads = std::stoi(get("--threads", "3")), seeds = std::stoi(get("--seeds", "1"));
    const u64 seed0 = std::stoull(get("--seed", "1"));
    relwalk::Config cfg;
    cfg.window = std::stoi(get("--window", "2"));
    cfg.p_hub = std::stod(get("--p-hub", "0.04"));
    cfg.p_keep = std::stod(get("--p-keep", "0.05"));
    cfg.p_two = std::stod(get("--p-two", "0.1"));
    cfg.tabu = std::stoi(get("--tabu", "60"));
    const double kmax = std::stod(get("--kmax", "0")), cyc = std::stod(get("--cycle", "5")), cold = std::stod(get("--cold", "0"));
    cfg.pick = std::stoi(get("--pick", "6"));
    const double deadline = std::stod(get("--deadline", "1e9"));
    const bool scale = get("--scale-time", "0") == "1";
    const double tstart = now();
    std::mutex mu;
    std::map<std::string, std::pair<int, std::string>> bestp;
    std::map<std::string, int> head;
    FILE* log = std::fopen(get("--log", "/dev/null").c_str(), "a");
    // rewritten after every win so a killed run keeps its results
    auto flush = [&] {
        const std::string tmp = a["--out"] + ".tmp";
        {
            std::ofstream f(tmp);
            f << "id,program\n";
            for (const auto& [id, v] : bestp) if (v.first < head[id]) { f << id << ",\""; for (char c : v.second) { if (c == '"') f << '"'; f << c; } f << "\"\n"; }
        }
        std::rename(tmp.c_str(), a["--out"].c_str());
    };
    const int jobs = static_cast<int>(ids.size()) * seeds;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int j = 0; j < jobs; ++j) {
        const std::string& id = ids[static_cast<size_t>(j % static_cast<int>(ids.size()))];
        if (now() - tstart > deadline) continue;
        const santa2026::Puzzle& p = P.at(id);
        std::vector<santa2026::Instruction> h;
        std::string err;
        { std::lock_guard<std::mutex> g(mu); if (!santa2026::parse_program_json(init[id], h, err)) continue; }
        const auto hv = santa2026::verify_program(p, h, true);
        if (!hv.valid) { std::fprintf(stderr, "bad head %s\n", id.c_str()); continue; }
        std::vector<u64> reg(64, 0), vals, starts, tg;
        for (size_t i = 0; i < p.starting_values.size(); ++i) { reg[i] = static_cast<u64>(p.starting_values[i]); starts.push_back(reg[i]); }
        for (int64_t t : p.targets) tg.push_back(static_cast<u64>(t));
        for (const auto& q : h) { const u64 x = reg[static_cast<size_t>(q.i)], y = reg[static_cast<size_t>(q.j)]; const u64 v = q.op == '+' ? x + y : q.op == '-' ? x - y : q.op == '*' ? x * y : x / y; reg[static_cast<size_t>(q.d)] = v; vals.push_back(v); }
        const double jsec = scale ? sec * std::min(1.0, hv.length / 80.0) : sec;
        const double jcyc = scale ? cyc * jsec / sec : cyc;
        const u64 seed = seed0 * 1000003ULL + static_cast<u64>(j);
        auto w = std::make_unique<relwalk::Walker>(seed);
        w->cfg = cfg;
        if (!w->init(starts, tg, vals, static_cast<u64>(p.value_limit))) { std::fprintf(stderr, "init fail %s\n", id.c_str()); continue; }
        const double t0 = now();
        std::string trace;
        int lastc = 0, cmax = 0;
        const std::unordered_set<u64> headvals(vals.begin(), vals.end());
        // [size where the cycle ended, largest size reached, share of values kept from the head]
        auto endCycle = [&] {
            int same = 0;
            for (int i = w->nstart; i < w->nn; ++i) same += static_cast<int>(headvals.count(w->val[w->ord[i]]));
            trace += (trace.empty() ? "[" : ",[") + std::to_string(w->size()) + "," + std::to_string(cmax) + "," + std::to_string(100 * same / std::max(1, w->size())) + "]";
            cmax = 0;
        };
        int have = hv.length, tried = 0, minpk = 99;
        double nextpack = 0, tbest = 0;
        std::vector<santa2026::Instruction> bp;
        int wlen = hv.length, wpk = 99;
        std::string wide;
        auto noteWide = [&](int pk) {
            if (w->size() > wlen || (w->size() == wlen && pk >= wpk)) return;
            wlen = w->size(); wpk = pk; wide.clear();
            for (int i = w->nstart; i < w->nn; ++i) {
                const int sl = w->ord[i], a0 = w->par[sl][0], b0 = w->par[sl][1];
                wide += std::to_string(w->val[sl]) + " " + std::to_string(a0 < 0 ? 0 : w->val[a0]) + " " + std::to_string(b0 < 0 ? 0 : w->val[b0]) + ";";
            }
        };
        while (true) {
            if (kmax > 0) {
                const double t = (now() - t0) / jcyc;
                const int c = static_cast<int>(t);
                if (c != lastc) { endCycle(); lastc = c; }
                const double f = t - c, g = f / 0.85;
                w->cfg.kappa = g < 1 ? kmax * (1 - g) * (1 - g) : 0;
                if (cold > 0 && c == 0 && w->cfg.kappa > 0) w->cfg.kappa += cold * (1 - g);
            }
            cmax = std::max(cmax, w->size());
            for (int k = 0; k < 256; ++k) {
                w->step();
                if (w->size() < have) {
                    const double t = now();
                    if (t >= nextpack) {
                        int pk = 99;
                        const bool th = tried % 6 == 5;
                        std::vector<santa2026::Instruction> o;
                        if (w->audit() && pack(p, *w, th, w->rng.next(), o, pk)) { if (static_cast<int>(o.size()) < have) { have = static_cast<int>(o.size()); bp = o; tbest = t - t0; tried = 0; minpk = pk; } }
                        else { ++tried; if (pk > p.registers) noteWide(pk); minpk = std::min(minpk, pk); nextpack = now() + std::min(1.0, 0.02 * tried); }
                    }
                }
            }
            if (now() - t0 >= jsec) break;
        }
        endCycle();
        std::lock_guard<std::mutex> g(mu);
        head.emplace(id, hv.length);
        auto& b = bestp[id];
        if (b.second.empty() || have < b.first) { b = {have, bp.empty() ? init[id] : serialize_program_json(bp)}; init[id] = b.second; flush(); }
        if (!wide.empty() && wlen < have && a.count("--wide-dir")) { std::ofstream wf(a["--wide-dir"] + "/" + id + ".wide.txt"); wf << id << "\n" << wlen << " " << wpk << " " << have << "\n" << wide << "\n"; }
        const auto& s = w->st;
        std::fprintf(log, "{\"id\":\"%s\",\"seed\":%llu,\"head\":%d,\"best\":%d,\"walk\":%d,\"tbest\":%.1f,\"kit_s\":%.1f,\"swaps\":%llu,\"frees\":%llu,\"hubs\":%llu,\"hubwins\":%llu,\"twos\":%llu,\"kept\":%llu,\"minpk\":%d,\"ok\":%d,\"cycles\":[%s]}\n", id.c_str(), static_cast<unsigned long long>(seed), hv.length, have, w->best, tbest, static_cast<double>(s.it) / jsec / 1e3, static_cast<unsigned long long>(s.swaps), static_cast<unsigned long long>(s.frees), static_cast<unsigned long long>(s.hubs), static_cast<unsigned long long>(s.hubwins), static_cast<unsigned long long>(s.twos), static_cast<unsigned long long>(s.kept), minpk, w->audit() && w->consistent() ? 1 : 0, trace.c_str());
        std::fflush(log);
    }
    flush();
    int h = 0, b = 0, wins = 0;
    for (const auto& [id, v] : bestp) { h += head[id]; b += v.first; wins += v.first < head[id]; }
    std::printf("puzzles=%zu head=%d best=%d delta=%d wins=%d\n", bestp.size(), h, b, b - h, wins);
}
