"""Replay the saved CUDA outputs without solver code or service writes."""
from pathlib import Path
from collections import Counter
import statistics
import json
from parents import HERE,ROOT,HEAD,DATA,HASH,check,table,dump,read,write,load_puzzles,sha,verify_submission_csv
from validate import inputs,inspect,graph

OUT=HERE/'outputs'


def verify_meta():
    check()
    d=read(HERE/'panel.json')
    wrapper=read(OUT/'shard_00_summary.json')
    sent=read(HERE/'dataset/bundle_manifest.json')
    assert wrapper['status']=='ok' and wrapper['run']['returncode']==0 and not wrapper['run']['timed_out']
    assert sent['bundle_tar_sha256']==wrapper['bundle_info']['tar_sha256']==sha(HERE/'dataset/solver_bundle.bundle')
    for f in sent['files']:
        rel=f['path']
        assert sha((ROOT if '/' in rel else HERE)/rel)==f['sha256']
    for f in wrapper['produced_files']:
        assert sha(OUT/f['rel_path'])==f['sha256'],f['rel_path']
    j=read(OUT/'pilot.json')
    assert len(j['devices'])==wrapper['gpu_count']==2
    assert all('T4' in s[1] for s in j['devices'])
    assert j['tests']==['cuda_positive=3:2 negative=41 deep=ok']*2
    assert j['parents']==24 and j['elapsed']<1930
    assert j['status']==('complete' if j['gate']['expand'] else 'stopped_at_gate')
    assert len(j['rounds'])==(12 if j['gate']['expand'] else 3)
    return d,j,wrapper


def score(head,winners,title):
    path=HERE/('scratch_'+title+'.csv')
    if winners:
        dump(path,[dict(id=p,program=winners[p]['program']) if p in winners else r for p,r in head.items()])
    else:
        path.write_bytes(HEAD.read_bytes())
    replay=table(path)
    assert list(head)==list(replay) and {p for p in head if head[p]!=replay[p]}==set(winners)
    v=verify_submission_csv(path,DATA)
    assert v.valid and v.valid_count==1000 and v.total_score==123757-sum(r['saved'] for r in winners.values())
    peak=max(r.peak_live_regs for r in v.per_puzzle.values())
    assert peak<=48
    return dict(**v.to_summary_dict(),peak=peak,sha=sha(path),changes={p:r['arm'] for p,r in winners.items()})


def dist(a):
    return dict(total=sum(a),wins=sum(x>0 for x in a),ties=a.count(0),losses=sum(x<0 for x in a),
                mean=statistics.mean(a),median=statistics.median(a),low=min(a),high=max(a))


def main():
    assert __debug__
    d,j,w=verify_meta()
    puzzles=load_puzzles(DATA)
    head=table(HEAD)
    parents=inputs(puzzles,d['panel'],HERE/'warm.csv')
    assert sha(HEAD)==d['head']==HASH
    assert [x['id'] for x in d['panel']]==['scored_'+x for x in '0964 0016 0766 0207 0110 0840 0965 0906 0442 0400 0859 0448'.split()]
    baseline=verify_submission_csv(HEAD,DATA)
    assert baseline.valid and baseline.valid_count==1000 and baseline.total_score==123757
    rows=[]
    pairs=[]
    reports=[{},{}]
    gate=dict(novel_siblings=0,wins=0)
    for i,row in enumerate(j['rounds']):
        x=d['panel'][i]
        pid=x['id']
        pair=parents[pid]
        assert row['id']==pid and len(row['arms'])==2 and row['projected']<1930
        assert pair[0][0]==head[pid]['program']
        src=x['sibling']
        origin=ROOT/src.get('file',src['source_ref'])
        assert table(origin)[pid]['program']==pair[1][0]
        p=puzzles[pid]
        assert x['gpu']==i%2 and x['seed']==550701+1009*i
        overlap=min(a['end'] for a in row['arms'])-max(a['start'] for a in row['arms'])
        assert overlap>0
        for arm,a in enumerate(row['arms']):
            tag=pid+'_'+str(arm)
            assert a['tag']==tag and a['rc']==0 and a['end']-a['start']<145
            cmd = a['cmd']
            assert Path(cmd[0]).name == 'walk' and Path(cmd[-1]).name == tag
            assert cmd[1:-1] == [str(x['gpu']^arm),str(x['seed']),'120']
            stats=inspect(OUT,tag,x,p,pair,arm)
            assert stats==a['stats'] and stats['valid']<=512
            assert stats['ms']>=119900 or stats['saved']>0 or stats['valid']==512
            raw=(OUT/(tag+'.raw')).read_text().strip()
            if stats['saved']:
                reports[arm][pid]=dict(program=raw,saved=stats['saved'],arm=arm)
            if i<3:
                gate['novel_siblings']+=arm==1 and stats['novel_outside_pair']>0
                gate['wins']+=stats['saved']>0
            rows.append(dict(id=pid,arm=arm,slack=x['slack'],changed_terminals=x['terminals'],
                             different_helpers=x['sib_only'],seconds=a['end']-a['start'],**stats))
        assert rows[-1]['initial']!=rows[-2]['initial']
        pairs.append(dict(id=pid,ops=x['ops'],head_saved=rows[-2]['saved'],sibling_saved=rows[-1]['saved'],
                          advantage=rows[-1]['saved']-rows[-2]['saved'],overlap=overlap,elapsed=row['elapsed']))
    gate['expand']=gate['novel_siblings']>=2 or gate['wins']>0
    assert gate==j['gate'] and len(list(OUT.glob('scored_*.raw')))==len(rows)
    assert len(list(OUT.glob('scored_*.events')))==len(rows)
    dump(HERE/'cases.csv',rows)
    dump(HERE/'pairs.csv',pairs)
    union=reports[0].copy()
    for pid,r in reports[1].items():
        if r['saved']>union.get(pid,{}).get('saved',0):
            union[pid]=r
    scores={n:score(head,results,n) for n,results in zip(['head','sibling','union'],[*reports,union])}
    keys='calls hits bin_loss blocked over repeat complete raw_short dce_short fresh sched valid fail strict strict_fail neutral up bridge_success epochs d2 d3 d4 d5 ms novel_after_start novel_outside_pair unseen_values saved'.split()
    totals=[{k:sum(r[k] for r in rows if r['arm']==a) for k in keys} for a in (0,1)]
    final=dict(scores=scores,totals=totals,wall=w['total_sec'],gate=gate,
               verified_raw=len(rows),verified_events=sum(r['valid'] for r in rows),
               distribution={k:dist([r[k] for r in pairs]) for k in ['head_saved','sibling_saved','advantage']})
    write(HERE/'results.json',final)
    print(json.dumps(final,indent=2))


if __name__=='__main__':
    main()
