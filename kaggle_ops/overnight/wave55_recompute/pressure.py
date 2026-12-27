"""Fixed-order pressure metadata only. No alternative instruction or order generated."""
import csv
from collections import defaultdict, Counter
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import os
import signal
import sys

signal.alarm(14)
assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
HEAD=ROOT/'submissions/frontier_merged_head_20261226.csv'
CHECK=ROOT/'runs/wave58_public_followup/candidate_123687.csv'
DATA=ROOT/'data/puzzles.csv'
VER=ROOT/'src/verifier.py'
DIGESTS={HEAD:'69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
         CHECK:'fb6202a0e16cab7c2ee303789affa69f947724855f210281ccd150a1c2ac1ddc',
         DATA:'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
         VER:'2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'}
for path,h in DIGESTS.items():
    assert sha256(path.read_bytes()).hexdigest()==h
spec=importlib.util.spec_from_file_location('pinned_verifier',VER)
ver=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=ver
spec.loader.exec_module(ver)
ps=ver.load_puzzles(DATA)


def digest(x):
    return sha256(json.dumps(x, separators=(',',':')).encode()).hexdigest()


def trace(p, rows):
    regs=list(range(-len(p.starting_values),0))+[None]*(p.registers-len(p.starting_values))
    values=dict(zip(regs,p.starting_values))
    at=defaultdict(list)
    for k,v in values.items():
        at[v].append(k)
    deps={}
    for i,(op,x,y,d) in enumerate(rows,1):
        left,right=regs[x],regs[y]
        a,b=values[left],values[right]
        values[i]={'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op]
        regs[d]=i
        at[values[i]].append(i)
        deps[i]=(left,right)
    return values,deps,{v:k for v,k in at.items() if len(k)>1 and k[-1]>0}


def pressure(deps):
    pending=Counter(k for row in deps.values() for k in row)
    live={x for x in pending if x<0}
    demand={}
    occupancy={}
    for i,row in deps.items():
        assert set(row) <= live
        for k in row:
            pending[k]-=1
            if not pending[k]:
                live.remove(k)
        demand[i]=len(live)+1
        if pending[i]:
            live.add(i)
        occupancy[i]=len(live)
    assert not live
    return dict(max_temp=max(demand.values()),max_live=max(occupancy.values()),
                cap=[i for i,n in demand.items() if n==48],
                above=[i for i,n in demand.items() if n>48],
                live_above=[i for i,n in occupancy.items() if n>48]),demand


def detail(pid,rows,values,deps,dup,res):
    value,=dup
    first,last=dup[value]
    consumers={i:[k for k,r in deps.items() if i in r] for i in (first,last)}
    recipes=[]
    all_edges=[]
    for i,(op,x,y,d) in enumerate(rows,1):
        left,right=deps[i]
        a,b=values[left],values[right]
        if i in (first,last):
            recipes.append(dict(write=i,inst=[op,x,y,d],inputs=[left,right],args=[a,b]))
        if i!=last:
            if op in ('+','*') and a>b:
                a,b=b,a
            all_edges.append((values[i],op,a,b))
    joined={i:tuple(first if k==last else k for k in r) for i,r in deps.items() if i!=last}
    raw,base=pressure(deps)
    after,used=pressure(joined)
    assert raw['max_live']==res.peak_live_regs and not raw['above']
    changed=[i for i,t in used.items() if base[i]!=t]
    assert all(used[i]==base[i]+1 for i in changed)
    necessary=set()
    demanded=set(ps[pid].targets)-set(ps[pid].starting_values)
    for i in reversed(joined):
        if values[i] in demanded:
            necessary.add(i)
            demanded.update(values[v] for v in joined[i])
    return dict(pid=pid,program=digest(rows),graph=digest(sorted(all_edges)),writes=len(rows),
                unique_writes=len(joined),target=value in ps[pid].targets,value=value,
                recipes=recipes,consumers=consumers,
                consumer_sites={k:rows[k-1] for part in consumers.values() for k in part},
                required=len(necessary),raw=raw,merged=after,
                extra_slot=[changed[0],changed[-1],len(changed)] if changed else [])


def run(path):
    result=ver.verify_submission_csv(path,DATA,require_all_ids=True,compute_diagnostics=True)
    assert result.valid and result.valid_count==1000
    repeats=[]
    count=0
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            pid=row['id']
            rows=json.loads(row['program'])
            values,deps,dup=trace(ps[pid],rows)
            count+=len(rows)
            if dup:
                repeats.append(detail(pid,rows,values,deps,dup,result.per_puzzle[pid]))
    assert count==result.total_score
    return dict(name=path.name,sha256=DIGESTS[path],score=count,valid=result.valid_count,
                peak=max(r.peak_live_regs for r in result.per_puzzle.values()),repeats=repeats)


if __name__=='__main__':
    for path in (HEAD,CHECK):
        print(json.dumps(run(path)))
