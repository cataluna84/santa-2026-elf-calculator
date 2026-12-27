"""Common exact replay and matched budgets, worker side only."""
from collections import Counter
from pathlib import Path
from time import monotonic
import json
import subprocess

from affine import (Graph, Puzzle, verify_program, digest, region, menu, choices, value,
                    existing, substitute)

LIMIT=3.0
MAX_ORDERS=8
ARMS=('fixed','window','joint')


def combined(g,r,new):
    d,drop,safe,middle,exits=r
    assert set(exits)<=set(new)
    keep={z:row for z,row in g.ops.items() if z not in drop}
    # Negative identities keep a newly derived number separate from a
    # same-valued survivor that depends on the region (never a free input).
    dag={}
    for z,(op,a,b) in keep.items():
        dag[z]=(op,-a if a in drop else a,-b if b in drop else b)
    have=set(safe)
    for z,(op,a,b) in new.items():
        assert z not in have and {a,b}<=have
        assert value(op,a,b,g.p.value_limit)==z
        dag[-z]=(op,a if a in safe else -a,b if b in safe else -b)
        have.add(z)
    need={-z for z in exits}
    for z in reversed(new):
        if -z in need:
            need.update(k for k in dag[-z][1:] if k<0)
        else:
            del dag[-z]
    assert all(a in dag or a in safe for _,a,b in dag.values())
    assert all(b in dag or b in safe for _,a,b in dag.values())
    return dag


def stream(g,r,dag,early):
    d,drop,safe,middle,exits=r
    have=set(g.p.starting_values)
    placed=[]
    def visit(z):
        if z in have:
            return
        op,a,b=dag[z]
        visit(a)
        visit(b)
        placed.append((op,a,b,z))
        have.add(z)
    if early:
        for z in dag:
            if z<0:
                visit(z)
    for z in g.ops:
        if z in exits:
            visit(-z)
        elif z in dag:
            visit(z)
    assert len(placed)==len(dag)
    return placed


def allocate(p,rows):
    uses=Counter(t for op,a,b,z in rows for t in (a,b))
    live={v:i for i,v in enumerate(p.starting_values) if uses[v]}
    free=set(range(p.registers))-set(live.values())
    out=[]
    for op,a,b,z in rows:
        x,y=live[a],live[b]
        for t in (a,b):
            uses[t]-=1
            if not uses[t]:
                free.add(live.pop(t))
        if not free:
            return None
        k=min(free)
        out.append([op,x,y,k])
        if uses[z]:
            live[z]=k
            free.remove(k)
    check=verify_program(p,out)
    assert check.valid and check.peak_live_regs<=48 and check.length==len(rows)
    return out,check.peak_live_regs


def propose(g,H,r,arm,m):
    if arm=='window':
        out=existing(g,r,LIMIT)
        if out is not None:
            yield 0,None,out
    else:
        if arm=='joint':
            options=choices(H,r[0],m)
        else:
            options=[(0,H)] if all(z in m for z in H) else []
        for step,ports in options:
            fail,new=substitute(g,H,r,m,ports)
            yield step,fail,new


def arm_run(g,H,r,arm,m):
    start=monotonic()
    stats=Counter()
    pool={}
    attempts=[]
    wins=[]
    status=None
    try:
        for step,err,new in propose(g,H,r,arm,m):
            stats['tuples']+=1
            if err:
                stats[err]+=1
            else:
                dag=combined(g,r,new)
                if len(dag)<len(g.ops):
                    stats['strict']+=1
                    identity=digest(sorted(dag.items()))
                    key=(len(dag),identity)
                    if len(pool)<MAX_ORDERS or key<max(pool):
                        pool[key]=(step,dag)
                        if len(pool)>MAX_ORDERS:
                            del pool[max(pool)]
                else:
                    stats['ties_or_worse']+=1
            if monotonic()-start>LIMIT:
                status='timed_out'
                break
    except subprocess.TimeoutExpired:
        status='timed_out'
    stats['scheduled_graphs']=0
    for (length,key),(step,dag) in sorted(pool.items()):
        if monotonic()-start>=LIMIT:
            status='timed_out'
            break
        stats['scheduled_graphs']+=1
        record=dict(graph=key,writes=length,step_hash=digest(step),valid=False)
        if arm=='joint':
            assert step and sum(k!=0 for k in r[0])>=3
            record['moved']=sum(k!=0 for k in r[0])
            record['outside_one_step_menu']=sum(z<0 and -z not in m for z in dag)
        for early in (False,True):
            placed=allocate(g.p,stream(g,r,dag,early))
            if placed:
                prog,peak=placed
                assert len(prog)==length<len(g.program)
                record.update(valid=True,peak=peak,recipe=digest(prog),order='early' if early else 'just-in-time')
                wins.append(dict(program=prog,step=step,graph=key,arm=arm,ports=[g.index[v] for v in H],peak=peak))
                stats['valid']+=1
                break
        if not record['valid']:
            stats['no_slots']+=1
        attempts.append(record)
    seconds=monotonic()-start
    if seconds>LIMIT:
        status='timed_out'
    if status is None:
        if not stats['tuples']:
            status='no_constructive_tuple'
        elif not stats['strict']:
            status='out_of_bounds' if stats['bounds']==stats['tuples'] else 'no_net_saving'
        else:
            status='verified' if wins else 'no_slots'
    return dict(first=status,seconds=seconds,counts=dict(stats),attempts=attempts),wins


def compare(g,H):
    info,loss,r=region(g,H)
    if loss:
        info['first']=loss
        return info,[]
    start=monotonic()
    m=menu(r[2],g.p.value_limit)
    info.update(menu_size=len(m),shared_seconds=monotonic()-start,arms={})
    arms=info['arms']
    wins=[]
    for arm in ARMS:
        result,verified=arm_run(g,H,r,arm,m)
        arms[arm]=result
        wins.extend(verified)
    info['first']=arms['joint']['first']
    return info,wins


def fixtures():
    p=Puzzle('toy',(2,3,5,7,8),(52,58),100,12)
    prog=[['*',0,2,5],['*',2,3,6],['*',1,2,7],['+',5,3,8],
          ['+',8,6,9],['+',7,4,10],['+',10,6,11]]
    graph=Graph(p,prog)
    H=(35,10,15)
    assert H in graph.windows()
    info,ok=compare(graph,H)
    assert info['nullity']==1
    assert any(r['arm']=='joint' and len(r['program'])<=6 for r in ok)
    assert all(r['arm']!='fixed' for r in ok)
    d,drop,safe,middle,exits=region(graph,H)[2]
    m=menu(safe,100)
    assert any(ports==(40,5,10) for step,ports in choices(H,d,m))
    assert info['arms']['window']['first']!='timed_out'
    assert existing(graph,(None,{10,15},graph.start,[],[10]),LIMIT) is not None
    q=Puzzle('negative',p.starting_values,p.targets+(33,),100,12)
    invalid=Graph(q,prog+[['-',6,0,11]])
    neg,why,r=region(invalid,H)
    assert r is None and why=='not_one_direction' and neg['nullity']==0
    assert H not in invalid.windows()
    return dict(positive=info,negative=neg,negative_loss=why)
