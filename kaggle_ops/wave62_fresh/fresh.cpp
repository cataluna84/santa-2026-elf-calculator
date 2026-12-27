#include "cpp/triwalk_v11/engine.hpp"
#include <stdexcept>

namespace tw = triwalk;
namespace rs = reg_sched;
using Program = std::vector<rs::Instruction>;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static Program load(tw::PuzzleRecord& p) {
    int ns, nt, n;
    auto& s = p.spec;
    require(bool(std::cin >> p.id >> s.value_limit >> ns >> nt >> n), "header");
    s.num_registers = 48;
    s.starting_values.resize(ns);
    s.targets.resize(nt);
    for (auto& v : s.starting_values) std::cin >> v;
    for (auto& v : s.targets) std::cin >> v;
    auto& vp = p.verifier_puzzle;
    vp.id = p.id;
    vp.value_limit = static_cast<int64_t>(s.value_limit);
    vp.registers = 48;
    vp.starting_values.assign(s.starting_values.begin(), s.starting_values.end());
    vp.targets.assign(s.targets.begin(), s.targets.end());
    Program result;
    for (int l = 0; l < n; ++l) {
        char op;
        int a,b,d;
        rs::Instruction ins;
        require(bool(std::cin >> op >> a >> b >> d) && rs::char_to_op(op, ins.op), "instruction");
        require(std::min({a,b,d}) >= 0 && std::max({a,b,d}) < 48, "operand");
        ins.i=a; ins.j=b; ins.d=d;
        result.push_back(ins);
    }
    return result;
}

static void emit(const tw::PuzzleRecord& p, const Program& program) {
    require(tw::strict_verify_program(p, program).valid, "invalid output");
    std::cout << rs::program_to_json(program) << '\n';
}

static void initialize(const tw::PuzzleRecord& p, const tw::PuzzleContext& ctx,
                       const Program& raw, uint64_t seed) {
    // The only incumbent is the verified raw input. Compaction is optional
    // improvement, never an excuse to seed another program or skip the walk.
    auto init = raw;
    rs::ScheduleOptions opt;
    opt.mode=rs::Mode::Fast;
    opt.target_registers=48;
    opt.early_stop_at_target=true;
    opt.allow_cross_recipes=true;
    opt.prune_dead_nodes=true;
    opt.minimize_peak_strictly=false;
    opt.max_recomputations=0;
    opt.seed=seed;
    opt.verify=true;
    auto c = rs::compact_program(ctx.spec, raw, opt);
    bool adopted = c.feasible && c.verified && c.program.size() <= raw.size();
    if (adopted) init = c.program;
    auto values = tw::detail::values_from_program(ctx, init);
    tw::ClosureScratch sc;
    bool quenched=false;
    if (tw::quench_value_set(ctx, values, sc, nullptr, false)) {
        auto q = rs::try_schedule_48(ctx.spec, values, 0, seed ^ 17ULL);
        if (q.feasible && q.verified && q.program.size()<init.size()) {
            init=q.program;
            quenched=true;
        }
    }
    std::cout << "compact_feasible=" << (c.feasible && c.verified)
              << " adopted=" << adopted << " quenched=" << quenched << '\n';
    emit(p, init);
}

static void search(const tw::PuzzleRecord& p, const tw::PuzzleContext& ctx,
                   const Program& init, uint64_t seed, double budget) {
    auto v=tw::strict_verify_program(p,init);
    require(v.valid,"bad start");
    rs::ScheduleResult s;
    s.feasible=s.valid_program=s.verified=true;
    s.peak_registers=v.peak_live_regs;
    s.num_instructions=v.length;
    s.program=init;
    tw::EngineConfig cfg;
    cfg.seconds_per_puzzle=budget;
    cfg.seed=seed;
    cfg.enable_multi_island=cfg.enable_cold_island=cfg.enable_memetic=false;
    // A hard 48-register state always has a concrete replayable endpoint.
    cfg.enable_soft_reg=false;
    cfg.soft_reg_cap=48;
    auto values=tw::detail::values_from_program(ctx,init);
    auto ir=tw::detail::run_triwalk_island(p,ctx,values,s,cfg,0,budget,seed,nullptr);
    const auto& t=ir.stats;
    require(ir.best_sched.feasible && ir.best_sched.verified && ir.best_len<=v.length &&
            int(ir.best_sched.program.size())==ir.best_len && ir.final_iterations>0,"incomplete walk");
    std::cout << "iterations=" << ir.final_iterations << " moves=" << t.total_moves
              << " neutral=" << t.neutral_accepts << " kicks=" << t.ils_kicks
              << " kick_accepts=" << t.ils_accepts << " cone=" << t.cone_tries
              << " lateral=" << t.lateral_tries << " hub=" << t.hub_tries
              << " graph_end_ops=" << ir.final_state_length
              << " engine_ms=" << int(t.elapsed_sec*1000) << '\n';
    emit(p,ir.best_sched.program);
    emit(p,ir.endpoint);
}

int main(int argc,char** argv) {
    try {
        require(argc==4,"args");
        std::string mode=argv[1];
        auto seed=std::stoull(argv[2]);
        double seconds=std::stod(argv[3]);
        tw::PuzzleRecord p;
        auto prog=load(p);
        require(tw::strict_verify_program(p,prog).valid,"unverified input");
        tw::PuzzleContext ctx;
        ctx.init(p.spec);
        if(mode=="init") initialize(p,ctx,prog,seed);
        else {
            require(mode=="walk" && (seconds==60 || seconds==1),"budget");
            search(p,ctx,prog,seed,seconds);
        }
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
