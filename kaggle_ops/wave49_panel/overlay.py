"""Build-time telemetry overlay for disposable worker copies, never the source tree."""
from pathlib import Path
import shutil


def splice(path, needle, text):
    src = path.read_text()
    if src.count(needle) != 1:
        raise ValueError(f"Frozen splice point mismatch: {path.name} {needle!r}")
    path.write_text(src.replace(needle, text))


def prepare():
    for suffix in ('9', '11'):
        tree = Path(f'cpp/panel_v{suffix}')
        shutil.copytree(f'cpp/triwalk_v{suffix}', tree)
        # Report a fallback rather than silently treating the head as solver output.
        eng = tree/'engine.hpp'
        splice(eng, '#pragma once', '#pragma once\n#include <cstdlib>')
        splice(eng, '        out.best_program = fallback_init_prog;', '''        std::cerr << "PANEL_FALLBACK\\n";
        out.best_program = fallback_init_prog;''')
        splice(eng, '    out.verify = vo;\n    out.stats.best_length = vo.length;',
               '''    if (std::getenv("PANEL_WARM"))
        std::cerr << "PANEL_WARM " << pz.id << " " << out.stats.used_init << " " << init_len << "\\n";
    out.verify = vo;
    out.stats.best_length = vo.length;''')
    eng = Path('cpp/panel_v11/engine.hpp')
    splice(eng.with_name('test_triwalk.cpp'), 'int main() {', '''int main() {
    {
        using namespace triwalk::rederive;
        using reg_sched::Op;
        auto pz = make_puzzle("trace", {2}, {4294967298ULL,8589934592ULL}, 1000000000000ULL);
        triwalk::PuzzleContext ctx;
        ctx.init(pz.spec);
        std::vector<reg_sched::Instruction> program(5, {Op::Mul,1,1,1});
        program.front() = {Op::Mul,0,0,1};
        program.push_back({Op::Add,1,0,2});
        program.push_back({Op::Add,1,1,3});
        std::ostringstream log;
        Stats stats;
        sweep(ctx,program,true,false,Clock::time_point::max(),stats,
              [](auto&&,bool) { return false; },&log);
        CHECK(log.str().starts_with("H 5 5 1 1 1 0 0 0 0 0 "), "deep hub trace mismatch");
        pz = make_puzzle("trace", {2,1}, {4294967297ULL}, 1000000000000ULL);
        ctx.init(pz.spec);
        program.assign(5, {Op::Mul,2,2,2});
        program.front() = {Op::Mul,0,0,2};
        program.push_back({Op::Add,2,1,2});
        std::ostringstream log2;
        sweep(ctx,program,false,false,Clock::time_point::max(),stats,
              [](auto&&,bool) { return false; },&log2);
        CHECK(log2.str().starts_with("S 6 6 2 4 4 0 0 0 0 0 "), "deep shift trace mismatch");
    }''')
    red = eng.with_name('rederive.hpp')
    splice(eng, '        last_rebuild_hash = cur_zhash;', '''        last_rebuild_hash = cur_zhash;
        std::ofstream audit;
        if (initial && std::getenv("PANEL_TRACE")) {
            audit.open(std::getenv("PANEL_TRACE"));
            audit << santa2026::serialize_program(to_verifier_program(cur_prog)) << '\\n';
        }
        bool first_graph = audit.is_open();''')
    splice(eng, '            auto before = counts.tries;', '''            auto before = counts.tries;
            if (first_graph) audit << (hubs ? "BEGIN H\\n" : "BEGIN S\\n");''')
    splice(eng, '''                    })) {
                target_costs = compute_target_exclusive_costs(ctx,cur_V,sc);''',
           '''                    }, first_graph ? &audit : nullptr)) {
                first_graph = false;
                target_costs = compute_target_exclusive_costs(ctx,cur_V,sc);''')
    splice(eng, '        if (cfg.shifted_deep) run(false, initial ? time_budget_sec*0.47 : 1.25);',
           '''        if (cfg.shifted_deep) run(false, initial ? time_budget_sec*0.47 : 1.25);
        if (audit.is_open()) audit << "END\\n";''')
    splice(red, '#include <chrono>', '#include <chrono>\n#include <ostream>')
    splice(red, '''        if (Clock::now() >= until) break;
        ++st.tries;''', '''        if (Clock::now() >= until) {
            if (audit) *audit << "TIME\\n";
            break;
        }
        ++st.tries;''')
    splice(red, 'bool hubs, bool lateral, Clock::time_point until, Stats& st, Accept accept) {',
           '''bool hubs, bool lateral, Clock::time_point until, Stats& st, Accept accept,
           std::ostream* audit = nullptr) {''')
    splice(red, '''        ++st.tries;
        uint64_t t = d.values[c.root];''', '''        const auto before = st;
        const auto started = audit ? Clock::now() : Clock::time_point{};
        int witnesses = 0;
        ++st.tries;
        uint64_t t = d.values[c.root];''')
    splice(red, '            auto result = schedule(ctx,d,c,path,splitmix64(t));',
           '''            auto result = schedule(ctx,d,c,path,splitmix64(t));
            if (audit && result.valid_program) ++witnesses;''')
    splice(red, '''        if (hubs ? hub(idx,t,c.freed-(lateral ? 0 : 1),until,st,offer)
                 : shifted(idx,t,c.freed-2,until,st,offer)) return true;''',
           '''        const bool changed = hubs ? hub(idx,t,c.freed-(lateral ? 0 : 1),until,st,offer)
                                  : shifted(idx,t,c.freed-2,until,st,offer);
        if (audit) {
            *audit << (hubs ? "H" : "S") << ' ' << c.root + 1 - static_cast<int>(ctx.unique_starts.size())
                   << ' ' << c.freed << ' ' << c.kept.size()
                   << ' ' << st.queries-before.queries << ' ' << st.deep_queries-before.deep_queries
                   << ' ' << st.hits-before.hits << ' ' << witnesses << ' ' << st.accepts-before.accepts
                   << ' ' << st.partial-before.partial << ' ' << st.peak_rejects-before.peak_rejects
                   << ' ' << std::chrono::duration<double>(Clock::now()-started).count() << '\\n';
        }
        if (changed) return true;''')


if __name__ == '__main__':
    if not Path('/kaggle/working').is_dir():
        raise SystemExit("Private Kaggle worker only")
    prepare()
