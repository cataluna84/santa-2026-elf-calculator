"""Single CPU worker. Selected memberships frozen before any actual arithmetic."""
from collections import Counter
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from time import time,monotonic
import sys
from affine import Graph,digest,region
from solve import fixtures,compare,ARMS,LIMIT,MAX_ORDERS
from src.verifier import load_puzzles

PRIORITY=['scored_'+i for i in ('0993','0442','0580','0992')]
HISTORY={'scored_0098':172,'scored_0105':135}
ROOT=Path(os.environ['JOINT_OUTPUT'])
DEADLINE=float(os.environ['WORK_BY'])
tasks={}
graphs={}


def save(file,x):
    p=ROOT/file
    t=Path(str(p)+'.tmp')
    t.write_text(json.dumps(x,separators=(',',':'))+'\n')
    t.replace(p)


def report(event,**values):
    print(json.dumps(dict(event=event,utc=time(),**values)),flush=True)


def rows(path):
    with open(path,newline='') as f:
        data=list(csv.DictReader(f))
    assert len({r['id'] for r in data})==len(data)
    return {r['id']:json.loads(r['program']) for r in data}


def structure(puzzles):
    old=rows('history.csv')
    assert set(old)==set(HISTORY)
    checked={}
    for pid,expected in HISTORY.items():
        g=Graph(puzzles[pid],old[pid])
        assert len(g.program)==expected
        proposed=g.windows()
        records=[]
        for H in proposed:
            item,reason,reg=region(g,H)
            records.append(dict(item,first=reason or 'one_direction'))
        checked[pid]=dict(length=expected,source=digest(old[pid]),windows=len(proposed),
                          multiread=sum(len(g.uses[z])>=2 for z in g.helpers),regions=records)
    return checked


def select(puzzles):
    families=json.loads(Path('family.json').read_text())
    live=rows('reference.csv')
    assert len(live)==1000 and sum(map(len,live.values()))==123687
    index={}
    choices={}
    for pid,prog in sorted(live.items()):
        if pid=='scored_0051' or pid in HISTORY:
            continue
        g=Graph(puzzles[pid],prog)
        options=g.windows()
        peak=g.peak
        index[pid]=dict(id=pid,source=digest(prog),helper_set=digest(sorted(g.helpers)),
                        length=len(prog),peak=peak,stratum='cap' if peak==48 else 'near' if peak>=40 else 'lower',
                        count=len(options),anchors=len(g.anchors),priority=pid in PRIORITY,
                        family=families.get(pid,'unknown'))
        if options:
            choices[pid]=options
    sortkey=lambda i:(-len(choices[i]),-index[i]['anchors'],hashlib.sha256(('santa-next-v1|'+i).encode()).hexdigest())
    chosen=[i for i in PRIORITY if i in choices]
    while len(chosen)<min(24,len(choices)):
        progress=False
        for category in ['cap','near','lower']:
            candidates=[i for i in choices if i not in chosen and index[i]['stratum']==category]
            if candidates:
                chosen.append(min(candidates,key=sortkey))
                progress=True
            if len(chosen)>=24:
                break
        assert progress
    panel=[]
    for pid in chosen:
        graphs[pid]=g=Graph(puzzles[pid],live[pid])
        tasks[pid]=choices[pid]
        panel.append(dict(index[pid],windows=[[g.index[z] for z in H] for H in choices[pid]]))
    assert len(chosen)<=24 and all(0<len(tasks[i])<=32 for i in chosen)
    save('eligibility.json',list(index.values()))
    manifest=dict(panel=panel,seed=None,arms=ARMS,per_arm_s=LIMIT,max_graphs_per_arm=MAX_ORDERS,
                  threads=4,reference='fb6202a0e16cab7c2ee303789affa69f947724855f210281ccd150a1c2ac1ddc',
                  total_eligible=len(choices),screened=len(index),priority={i:index[i]['count'] for i in PRIORITY})
    save('panel.json',manifest)
    return manifest,[(pid,j) for j in range(32) for pid in chosen if j<len(tasks[pid])]


def run_one(key):
    pid,j=key
    start=monotonic()
    g=graphs[pid]
    result,wins=compare(g,tasks[pid][j])
    return dict(result,id=pid,window=j,seconds=monotonic()-start),wins


def main():
    assert __debug__ and ROOT.is_dir() and len(os.sched_getaffinity(0))<=4
    puzzles=load_puzzles(sys.argv[1])
    checks=fixtures()
    checks['history']=structure(puzzles)
    save('fixtures.json',checks)
    report('controls',positive=checks['positive']['arms']['joint']['counts'],negative=checks['negative_loss'])
    manifest,items=select(puzzles)
    report('panel',ids=len(manifest['panel']),windows=len(items),priority=manifest['priority'],manifest=digest(manifest))
    results=[]
    pilot={}
    projected=False
    status='complete'
    cutoff=DEADLINE
    start=monotonic()
    with (ROOT/'regions.jsonl').open('x',buffering=1) as log,(ROOT/'wins.private.jsonl').open('x',buffering=1) as raw:
        with multiprocessing.get_context('fork').Pool(4) as pool:
            for off in range(0,len(items),4):
                if monotonic()+1>=cutoff:
                    status='deadline'
                    break
                batch=items[off:off+4]
                future=pool.map_async(run_one,batch,chunksize=1)
                try:
                    finished=future.get(timeout=max(0.01,cutoff-monotonic()))
                except multiprocessing.TimeoutError:
                    status='deadline'
                    break
                for (pid,j),(r,wins) in zip(batch,finished,strict=True):
                    assert r['id']==pid and r['window']==j
                    for w in wins:
                        print(json.dumps(dict(w,id=pid,window=j),separators=(',',':')),file=raw)
                    print(json.dumps(r,separators=(',',':')),file=log)
                    results.append(r)
                elapsed=monotonic()-start
                if len(results)%64==0:
                    report('covered',regions=len(results),seconds=elapsed)
                if not projected and (elapsed>=31 or len(results)==len(items)):
                    projected=True
                    remaining=elapsed*(len(items)-len(results))/len(results)
                    left=DEADLINE-monotonic()
                    cutoff=min(DEADLINE,monotonic()+2*remaining+5)
                    pilot=dict(seconds=elapsed,measured=len(results),projection=remaining,
                               allowed_remaining=cutoff-monotonic(),available=left)
                    report('pilot',**pilot)
                    if remaining+5>=left and len(results)<len(items):
                        status='projection'
                        break
    totals={arm:Counter() for arm in ARMS}
    for r in results:
        for arm,v in r.get('arms',{}).items():
            totals[arm].update(v['counts'])
            totals[arm]['timeout']+=v['first']=='timed_out'
    measured=totals['joint']
    if status=='complete':
        assert len(results)==len(items)
        if any(count['timeout'] for count in totals.values()):
            status='incomplete_comparison'
        elif not any('arms' in r for r in results):
            status='no_direction'
        elif not measured['tuples']:
            status='no_nonzero_tuple'
        elif not measured['strict']:
            status='no_affordable_tuple'
        elif not measured['valid']:
            status='no_valid_placement'
    summary=dict(status=status,panel=digest(manifest),expected=len(items),finished=len(results),pilot=pilot,
                 arms=totals,seconds=monotonic()-start,first=Counter(r['first'] for r in results))
    save('evidence.json',summary)
    report('finished',**summary)


if __name__=='__main__':
    main()
