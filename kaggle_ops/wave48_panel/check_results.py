"""Verify the two arms independently from solver logs and raw result files."""
import csv
import json
import re
from pathlib import Path
from check_inputs import RUN, INPUT, CURRENT, FROZEN, ROOT, digest, programs, verified, rows, launch
from src.store import BestProgramStore


def load(path):
    return json.loads(path.read_text())


def score(result):
    return result.length, result.peak_live_regs


def main():
    inputs = load(RUN/'input_checks.json')
    assert digest(FROZEN) == inputs['baseline_sha256']
    assert digest(ROOT/'src/verifier.py') == inputs['verifier_sha256']
    assert digest(ROOT/'data/puzzles.csv') == inputs['puzzles_sha256']
    head = programs(FROZEN)
    h = verified(FROZEN, full=True).per_puzzle
    cohort = rows(RUN/'cohort.csv','puzzle_id')
    manifest = load(RUN/'batch_manifest.json')
    analysis = load(RUN/'local_analysis.json')
    posts = {p['ref']:p for p in analysis['post_server_checks']}
    assert len(manifest['workers']) == len(posts) == 4
    evidence = []
    out = {}
    arm_results = {}
    log_pattern = (r'\[\s*\d+/\d+\]\s+(scored_\d+)\s+fam=.*?init=\s*(\d+) -> best=\s*(\d+)'
                   r'.*?moves=\s*(\d+).*?t=([\d.]+)s OK')
    for i, worker in enumerate(manifest['workers']):
        ref = f'{launch.OWNER}/{launch.WORKER_SLUGS[i]}'
        srv = posts[ref]
        assert worker['kernel_ref'] == ref
        assert srv['current_version_number'] > 0
        assert srv['is_private'] and not any(srv[k] for k in ['enable_gpu','enable_tpu','enable_internet'])
        prefix = f'shard_{i:02}'
        folder = RUN/prefix
        wrapper = load(folder/f'{prefix}_summary.json')
        assert wrapper['batch_id'] == RUN.name and wrapper['shard_index'] == i
        assert wrapper['status'] == 'ok' and wrapper['gpu_count'] == 0 and wrapper['mode'] == 'cpu'
        assert wrapper['bundle_info']['tar_sha256'] == inputs['bundle_sha256']
        assert wrapper['threads'] == 4
        for f in wrapper['produced_files']:
            assert digest(folder/f['rel_path']) == f['sha256'], f['rel_path']
        build = (folder/f'{prefix}_build.log').read_text()
        assert 'rc=0 timed_out=False' in build
        sent = load(INPUT/f'{prefix}_plan.json')
        ids = sent['ordered_ids']
        summary = load(folder/f'{prefix}_tw9_summary.json')
        assert summary['completed_chunks'] == summary['total_chunks'] == len(summary['chunks'])
        assert len(set(ids)) == 25 and not set(ids).intersection(out)
        assert [p for c in summary['chunks'] for p in c['ids']] == ids
        for p in ids:
            out[p] = dict(id=p,group=cohort[p]['group'],stratum=cohort[p]['stratum'],
                          slack=int(cohort[p]['slack_ops']),worker=i+1,head_ops=h[p].length,head_peak=h[p].peak_live_regs)
        ev = dict(worker=i+1,version=srv['current_version_number'],private=srv['is_private'],
                  gpu=srv['enable_gpu'],tpu=srv['enable_tpu'],internet=srv['enable_internet'],
                  wrapper_status=wrapper['status'],wall_s=wrapper['total_sec'],inner_s=summary['wall_sec'],
                  compiled=True,chunks=summary['total_chunks'],output_hashes_checked=len(wrapper['produced_files']))
        for arm in [1,2]:
            key = f'arm{arm}'
            detail = summary['per_arm'][str(arm)]
            assert detail['completed_puzzles'] == 25 and detail['invalid_blocked'] == 0
            rawpath = folder/f'{prefix}_{key}_raw.csv'
            bestpath = folder/f'{prefix}_{key}_best.csv'
            raw = programs(rawpath)
            best = programs(bestpath)
            assert list(raw) == list(best) == ids
            vr = verified(rawpath).per_puzzle
            vb = verified(bestpath).per_puzzle
            for ci,chunk in enumerate(summary['chunks']):
                group = chunk['ids']
                cr = chunk['arms'][str(arm)]
                assert not cr['timed_out'] and cr['rc']==0 and cr['recovered']==len(group)
                fn = f'{prefix}_chunk_{ci:02}_{key}'
                text = (folder/f'{fn}.log').read_text()
                stats = load(folder/f'{fn}_summary.json')
                assert stats['valid']==stats['puzzles']==len(group)
                assert stats['total_init_ops']==sum(h[p].length for p in group)
                assert stats['total_best_ops']==sum(vr[p].length for p in group)
                seed = 48010090 + i*10000 + ci*100
                assert f'--seconds-per-puzzle 90 --threads 4 --islands 4 --seed {seed} ' in text
                assert f'--init /tmp/santa_work/inputs/{prefix}_new.csv' in text
                pools = ','.join(f'/tmp/santa_work/inputs/{prefix}_p{j}.csv' for j in (1,2))
                assert (f'--pool-csvs {pools}' in text) if arm==2 else ('--pool-csvs' not in text)
                assert f'init_loaded=25 pool_loaded={50 if arm==2 else 0}' in text
                assert ('--no-17e' in text) == (chunk['band']=='55-64b')
                assert '--no-cold-island' in text
                hits = re.findall(log_pattern,text)
                assert [x[0] for x in hits]==group, (fn,group,hits)
                for p,old,new,moves,t in hits:
                    assert int(old)==h[p].length and int(new)==vr[p].length
                    assert int(moves)>0 and float(t)>0, (p,moves,t)
                    out[p]['seed'] = seed
                    out[p][key+'_s'] = float(t)
                    out[p][key+'_moves'] = int(moves)
            for p in ids:
                assert score(vb[p]) == min(score(h[p]),score(vr[p]))
                assert best[p] == (raw[p] if score(vr[p]) < score(h[p]) else head[p])
                out[p][key+'_raw_ops'],out[p][key+'_raw_peak'] = score(vr[p])
                out[p][key+'_ops'],out[p][key+'_peak'] = score(vb[p])
                out[p][key+'_saved'] = h[p].length - vb[p].length
                arm_results[p,arm] = score(vb[p]),best[p]
            ev[key] = dict(verified_raw=len(vr),verified_best=len(vb),raw_sha256=digest(rawpath),
                           regressions=detail['regressed_blocked'],pool_rows=50 if arm==2 else 0,
                           elapsed_sec=round(sum(c['arms'][str(arm)]['elapsed_sec'] for c in summary['chunks']),2),
                           offspring=detail['agg_move_stats']['memetic_offspring'],
                           memetic_won=detail['agg_move_stats']['memetic_won'])
        evidence.append(ev)
    assert set(out)==set(cohort) and len(out)==100
    winners = {}
    merged = head.copy()
    for p,r in out.items():
        a = min((1,2),key=lambda a:arm_results[p,a][0])
        sc, prog = arm_results[p,a]
        r['combined_ops'], r['combined_peak'] = sc
        r['saved'] = h[p].length - sc[0]
        r['diagnostic_arm'] = a if sc < score(h[p]) else 0
        r['selected_arm'] = a if sc[0] < h[p].length else 0
        if r['selected_arm']:
            winners[p] = merged[p] = prog
    assert programs(RUN/'winners_tw9_public_head100.csv') == winners
    assert programs(RUN/'merged_all100_verified.csv') == {p:merged[p] for p in cohort}
    assert len(winners) == len(analysis['improved_puzzles'])
    assert len(winners) == analysis['slack_puzzles_improved'] + analysis['control_puzzles_improved']
    assert len(analysis['peak_only_diagnostics']) == sum(r['saved']==0 and r['diagnostic_arm']!=0 for r in out.values())
    arm_reports = {}
    for a in (1,2):
        key = f'arm{a}'
        assert sum(r[key+'_saved'] for r in out.values())==analysis[key+'_ops_saved']
        csv_path = RUN/f'{key}_full_verified.csv'
        combined = {p:arm_results[p,a][1] if p in cohort and out[p][key+'_saved'] > 0 else v
                    for p,v in head.items()}
        launch.write_csv_map(csv_path, list(combined), {p:json.dumps(v,separators=(',',':')) for p,v in combined.items()})
        comparison = verified(csv_path,full=True)
        assert programs(csv_path)==combined and sum(p not in cohort and combined[p]==head[p] for p in head)==900
        assert comparison.total_score == 123757 - analysis[key+'_ops_saved']
        arm_reports[key] = comparison.to_summary_dict()
    assert sum(r['saved'] for r in out.values()) == analysis['combined_ops_saved']
    with (RUN/'paired_results.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(next(iter(out.values()))))
        writer.writeheader()
        writer.writerows(out[p] for p in sorted(out))
    report = dict(shards=evidence,arm_scores=arm_reports,paired_puzzles=len(out),
                  verified_raw_results=2*len(out),peak_only_diagnostics=len(analysis['peak_only_diagnostics']),
                  strict_length_wins=sum(int(r['saved']>0) for r in out.values()),
                  distinct_savings=analysis['combined_ops_saved'],infra_failures=0)
    (RUN/'result_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    current = programs(CURRENT)
    store = BestProgramStore()
    assert current == {p:store.get(p)['program'] for p in store.scored_puzzles}
    print('Current head synchronized to store:',sum(map(len,current.values())), 'unchanged from frozen:',current==head)


if __name__ == '__main__':
    main()
