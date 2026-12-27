"""Read-only replay of the single private Wave 54 job, writing only scratch files."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

from trace_analysis import RUN,OUT,read,write_csv
sys.path.insert(0,str(RUN.parents[1]))
from kaggle_ops.run_wave54_regbeam_rank_only import (
    HEAD,PUZZLES,HASH,PUZZLE_HASH,FLAGS,ROOT,indexed,sha)
from src.verifier import verify_submission_csv


def differences(series):
    return dict(wins=sum(x>0 for x in series),ties=series.count(0),losses=sum(x<0 for x in series),
                total=sum(series),mean=statistics.mean(series),median=statistics.median(series),
                worst=min(series),best=max(series))


def replay(arm,head,replacements):
    scratch=RUN/f'scratch_{arm}.csv'
    if not replacements:
        scratch.write_bytes(HEAD.read_bytes())
    else:
        with scratch.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['id','program'],lineterminator='\n')
            writer.writeheader()
            writer.writerows(replacements.get(p,r) for p,r in head.items())
    actual=indexed(scratch,'id')
    assert list(actual)==list(head) and {p for p in head if actual[p]!=head[p]}==set(replacements)
    assert all(actual[p]==r for p,r in replacements.items())
    v=verify_submission_csv(scratch,PUZZLES)
    peak=max(r.peak_live_regs for r in v.per_puzzle.values())
    assert v.valid and v.valid_count==1000 and peak<=48
    return dict(**v.to_summary_dict(),peak=peak,changed=list(replacements),sha256=sha(scratch))


def main():
    assert __debug__
    d=read(RUN/'panel.json')
    assert sha(HEAD)==HASH==d['baseline_sha']
    assert sha(PUZZLES)==PUZZLE_HASH==d['puzzles_sha']
    assert sha(ROOT/'src/verifier.py')=='2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'
    assert d['original']==read(ROOT/'runs/wave51_regbeam_v6_4_merged24/panel.json')['sources']
    assert all(sha(ROOT/k)==h for k,h in d['original'].items())
    assert d['flags']==FLAGS and sha(RUN/'starts.csv')==d['starts_sha']
    head=indexed(HEAD,'id')
    starts=indexed(RUN/'starts.csv','id')
    base=verify_submission_csv(HEAD,PUZZLES)
    assert base.valid and base.total_score==123757 and base.valid_count==1000
    ids=['scored_'+p for p in '0170 0790 0106 0493 0400 0916 0442 0662'.split()]
    assert ids==[x['id'] for x in d['panel']]==list(starts)
    assert all(head[p]==starts[p] for p in ids)
    job,wrap=(read(OUT/(k+'.json')) for k in ['pilot','shard_00_summary'])
    sent=read(RUN/'dataset/bundle_manifest.json')
    assert sha(RUN/'dataset/solver_bundle.bundle')==sent['bundle_tar_sha256']==wrap['bundle_info']['tar_sha256']
    for f in sent['files']:
        path=Path(f['path'])
        local=(RUN/path.name if path.parts[0]=='runners' or path.name=='trace54.hpp' else
               RUN/'overlay'/path.name if path.name in ['main.cpp','regbeam_solver.cpp'] else ROOT/path)
        assert sha(local)==f['sha256']
    for f in wrap['produced_files']:
        assert sha(OUT/f['rel_path'])==f['sha256']
    assert wrap['status']=='ok' and not wrap['run']['timed_out'] and wrap['run']['returncode']==0
    assert wrap['gpu_count']==2 and len(job['devices'])==2 and all('T4' in d[1] for d in job['devices'])
    assert job['tests']==[[f'sentinels=432 rank_only={a} witness_skipped={1-a}',[3,1]] for a in [0,1]]
    assert job['status']=='complete' and job['starts_verified']==len(job['rounds'])==8
    tags=[f'{p}_{a}' for p in ids for a in [0,1]]
    assert tags==job['completed'] and {f.stem for f in OUT.glob('scored_*.csv') if '.' not in f.stem}==set(tags)
    replacements=[{},{}]
    cases=[]
    pairs=[]
    for i,x in enumerate(d['panel']):
        p=x['id']
        v0=base.per_puzzle[p]
        assert (v0.length,v0.peak_live_regs)==(x['ops'],x['peak'])
        assert sha256(head[p]['program'].encode()).hexdigest()==x['program_hash']
        assert x['seed']==450100+1009*i and x['gpu']==[0,1,1,0,0,1,1,0][i]
        row=job['rounds'][i]
        assert row['id']==p and row['projected']<=1460 and row['projected_end_with_margin']<=1460
        times=list(row['timing'].values())
        latest=max(t['end'] for t in times)
        overlap=min(t['end'] for t in times)-max(t['start'] for t in times)
        assert overlap>0
        lengths=[]
        for a in [0,1]:
            tag=f'{p}_{a}'
            gpu=x['gpu']^a
            t=row['timing'][tag]
            raw=OUT/(tag+'.csv')
            check=verify_submission_csv(raw,PUZZLES,require_all_ids=False)
            assert check.valid and check.valid_count==1 and list(check.per_puzzle)==[p]
            v=check.per_puzzle[p]
            assert v.valid and 0<v.peak_live_regs<=48
            result=read(OUT/(tag+'.json'))
            r,=result['puzzles']
            assert result['mode']=='gpu_lns_v6' and r['lns_mode']=='hybrid' and r['id']==p and r['valid'] and not r['error']
            assert (r['init_ops'],r['init_pk'])==(v0.length,v0.peak_live_regs)
            assert (r['final_ops'],r['final_pk'])==(v.length,v.peak_live_regs)
            cmd=job['plans'][i][a]
            assert cmd[0]=='/tmp/santa_work/cuda/regbeam_v6_4_gpu/regbeam_v6_4_gpu'
            assert cmd[1]=='--puzzles' and cmd[2]==wrap['competition_dir']+'/puzzles.csv'
            assert cmd[3:]==['--ids',p,'--lns-init','/tmp/santa_work/runners/starts.csv',*FLAGS,
                '--seed',str(x['seed']),'--gpu',str(gpu),'--rank-only',str(a),
                '--out-csv',f'/kaggle/working/{tag}.csv','--stats-json',f'/kaggle/working/{tag}.json']
            log=(OUT/(tag+'.log')).read_text()
            assert log.splitlines()[0]=='$ '+' '.join(cmd)
            assert f"rank_only={a} seed={x['seed']}\n" in log and f"GPU={gpu} mode=GPU_LNS_V6" in log
            assert 'lns_time_sec=150 iter_sec=10 warm_sec=22' in log and 'lns_mode=hybrid overshoot_qr=1 anchor_shift=1' in log
            assert f'[DONE LNS GPU {gpu}]' in log and 'fallback' not in log.lower() and 'error' not in log.lower()
            eng=r['engine']
            assert r['lns_iters']>0 and eng['beam_calls']+eng['stream_calls']>0
            fields=('id','group','stratum','seed','slack','ops','peak','program_hash')
            saved=v0.length-v.length
            lengths.append(v.length)
            cases.append(dict(**{k:x[k] for k in fields},arm=a,gpu=gpu,valid=v.valid,raw_sha=sha(raw),
                 raw_ops=v.length,raw_peak=v.peak_live_regs,raw_saved=saved,strict_saved=max(0,saved),
                 iterations=r['lns_iters'],strict=r['lns_strict_wins'],peak_wins=r['lns_peak_wins'],
                 hops=r['lns_lateral_hops'],warm_wins=r['post_warm_wins'],warm_saved=r['post_warm_ops_saved'],
                 solve_sec=r['wall_sec'],process_sec=t['end']-t['start'],idle_tail_sec=latest-t['end'],**eng))
            if saved>0:
                replacements[a][p]=indexed(raw,'id')[p]
        pairs.append(dict(id=p,group=x['group'],head=v0.length,control=lengths[0],rank=lengths[1],
                          raw_advantage=lengths[0]-lengths[1],advantage=min(v0.length,lengths[0])-min(v0.length,lengths[1]),
                          round_sec=row['elapsed'],overlap_sec=overlap))
    write_csv('cases.csv',cases)
    write_csv('pairs.csv',pairs)
    scores=[replay(a,head,replacements[a]) for a in [0,1]]
    for a in [0,1]:
        assert scores[a]['total_score']==123757-sum(r['strict_saved'] for r in cases if r['arm']==a)
    assert scores[0]['total_score']-scores[1]['total_score']==sum(r['advantage'] for r in pairs)
    result=dict(scores=scores,total_sec=wrap['total_sec'])
    for group in ['all','slack','control']:
        rows=[r for r in pairs if group=='all' or r['group']==group]
        result[group]=dict(advantage=differences([r['advantage'] for r in rows]),
                           raw_advantage=differences([r['raw_advantage'] for r in rows]),
                           control=differences([r['head']-r['control'] for r in rows]),
                           rank=differences([r['head']-r['rank'] for r in rows]))
    (RUN/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    main()
