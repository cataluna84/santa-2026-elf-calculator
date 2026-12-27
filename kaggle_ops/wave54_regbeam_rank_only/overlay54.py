"""Generate two source overlays from fixed Wave 51 sources, never modify originals."""
import difflib
from hashlib import sha256
from pathlib import Path

RUN = Path(__file__).resolve().parents[2]/'runs/wave54_regbeam_rank_only'
ROOT = RUN.parents[1]
SRC = ROOT/'cuda/regbeam_v6_4_gpu'


def generate(ref):
    diff = []
    for file in ('main.cpp','regbeam_solver.cpp'):
        original = SRC/file
        assert sha256(original.read_bytes()).hexdigest() == ref[f'cuda/regbeam_v6_4_gpu/{file}']
        text = original.read_text()
        lines = [''] + text.splitlines(keepends=True)
        lines[1] = '#include "trace54.hpp"\n' + lines[1]

        def before(n, code):
            lines[n] = code+'\n'+lines[n]

        def after(n, code):
            lines[n] += code+'\n'

        if file=='main.cpp':
            after(322, '    bool gate_test = false;')
            after(386, '''        else if (arg == "--rank-only") {
            std::string flag = need_val("--rank-only");
            if (flag != "0" && flag != "1") return 71;
            w54::rank_only = flag == "1";
        }
        else if (arg == "--gate-test") gate_test = true;''')
            before(398, '''    if (gate_test) return w54::sentinels(stats_json);
    std::cout << "rank_only=" << w54::rank_only << " seed=" << cfg.seed << std::endl;''')
            after(495, '            w54::write(stats_json);')
        else:
            after(813, '''    size_t visit54 = 0;
    bool via54 = false;''')
            before(7580, '        size_t scanned54 = 0;')
            lines[7581] = '''            if (static_cast<int>(pruned.size()) >= W_eff) {
                w54::visits.back().unvisited = static_cast<int>(layer.size() - scanned54);
                break;
            }
            ++scanned54;
'''
            # Compare the actual decision with a verbatim extraction of both original predicates.
            original_rule = ''.join('    '+line for line in lines[7583:7590]).replace('continue;', 'return 1;', 1).replace('continue;', 'return 2;')
            assert original_rule.count('return')==2
            lines[7582:7593] = ['']*11
            lines[7582] = '''            int prior54 = [&]() {
''' + original_rule + '''                return 0;
            }();
            auto rule54 = w54::rule(k, cur_best_ops, st.ops, static_cast<int>(st.T_rem.size()), st.est_rem);
            if (prior54 != static_cast<int>(rule54)) throw std::runtime_error("predicate drift");
            uint64_t fp = hash_t_rem(st.T_rem) ^ splitmix64(hash_k_set(st.K));
            st.visit54 = w54::visits.size();
            w54::visits.push_back({w54::iter, w54::mode, k, W_eff, static_cast<int>(st.T_rem.size()),
                st.ops, cur_best_ops, st.peak_live, st.est_rem, fp, w54::signature(st.dag), rule54, st.via54});
            auto& v54 = w54::visits.back();
            if (w54::reject(rule54)) { v54.skipped = 1; continue; }
            if (!seen_states.insert(fp).second) { v54.duplicate = 1; continue; }
            v54.admitted = 1;
            st.via54 |= rule54 == w54::Estimate;
            pruned.push_back(std::move(st));
'''
            after(7600, '            auto& visit54 = w54::visits[st.visit54];')
            before(7628, '            visit54.expanded = 1;')
            before(7908, '                ++visit54.considered;')
            before(7912, '                    ++visit54.op_block;')
            for n, key in [(7922,'branch_dup'),(7928,'invalid'),(7941,'peak_block'),
                           (7998,'rescue_invalid'),(8000,'rescue_peak')]:
                assert 'continue;' in lines[n]
                lines[n] = lines[n].replace('continue;', '{ ++visit54.'+key+'; continue; }')
            before(7947, '                ++visit54.evaluated;')
            before(7998, '                    ++visit54.rescue;')
            for n in (7959,8001):
                after(n, '                    next_st.via54 = st.via54;')
            for n in (7985,8020):
                before(n, '                    ++visit54.post_block;')
            for n in (7987,8022):
                before(n, '                        --visit54.post_block; ++visit54.children;')
            before(8040, '''    const size_t base54 = w54::ends.size();
    for (const auto& fin : beam[M]) {
        w54::ends.push_back({w54::iter, w54::mode, cur_best_ops, fin.ops,
                             fin.via54, w54::signature(fin.dag)});
    }''')
            lines[8044] = '''        bool fresh54 = seen_fin.insert(fp).second;
        w54::ends[base54+i].status = fresh54 ? 2 : 1;
        if (fresh54) uniq_fin.push_back(i);
'''
            after(8055, '''        auto& end54 = w54::ends[base54 + uniq_fin[ufi]];
        end54.dce = clean_ops;
        end54.status = 3;''')
            before(8063, '        end54.status = 4;')
            before(8073, '            end54.remat = 1;')
            after(8076, '                end54.remat_added = rr.remat_ops_added;')
            after(8080, '''        end54.status = 5;
        end54.scheduled = s_vr.length;''')
            before(8095, '        end54.final_ops = s_vr.length;')
            after(8337, '''        w54::iter = rep.lns_iters;
        w54::mode = nb_name;''')
        modified = ''.join(lines)
        output = RUN/'overlay'/file
        output.parent.mkdir(exist_ok=True)
        output.write_text(modified)
        diff.extend(difflib.unified_diff(text.splitlines(True),modified.splitlines(True),
                       fromfile='a/cuda/regbeam_v6_4_gpu/'+file,tofile='b/cuda/regbeam_v6_4_gpu/'+file))
    (RUN/'instrumentation.diff').write_text(''.join(diff))
