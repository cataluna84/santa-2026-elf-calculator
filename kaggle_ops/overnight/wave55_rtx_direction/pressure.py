"""Metadata replay of the original DAG only, never a new formula or a schedule search."""
from collections import Counter
import json
import os
import signal
from proof import Cut, HIST, merge, schedule, verify_program


def inspect(cut, stream, label):
    old = {v:i for i,v in enumerate(cut.nodes,1)}
    use = Counter(x for _,a,b,_ in stream for x in (a,b))
    live = {x for x in cut.p.starting_values if use[x]}
    samples=[]
    first=None
    for i,(op,a,b,x) in enumerate(stream,1):
        assert a in live and b in live
        before=len(live)
        for t in (a,b):
            use[t]-=1
            if not use[t]:
                live.remove(t)
        demand=len(live)+1
        if demand>cut.p.registers and first is None:
            first=dict(at=i,old_write=old[x],parents=[old.get(v,0) for v in (a,b)],
                       incoming=before,after_last_reads=len(live),need=demand)
        if use[x]:
            live.add(x)
        samples.append((demand,old[x],len(live)))
    peak=max(d for d,_,_ in samples)
    return dict(label=label,rows=len(stream),peak_demand=peak,peak_live=max(v for _,_,v in samples),
                peak_old_writes=[w for d,w,_ in samples if d==peak],
                near_cap=sum(s>=45 for s,_,_ in samples),first=first)


def main():
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    signal.alarm(10)
    cut=Cut(HIST)
    original=list(cut.nodes.values())
    a,b,c,side=cut.roots
    mid,=cut.external[a]
    old_tail=[cut.nodes[mid],cut.nodes[b]]
    old=merge(cut.k,[cut.old[0],cut.old[2],cut.old[3],old_tail])
    assert len(old)==18 and set(old)|set(cut.base)==set(original)
    # Evaluate the recorded fixed placement rule once on the unchanged input.
    positions={v:0 for v in cut.p.starting_values}
    positions.update({v:i for i,(_,_,_,v) in enumerate(cut.base,1)})
    for _,x,y,z in old:
        positions[z]=max(positions[x],positions[y])
    fixed=sorted(cut.base+old,key=lambda r:positions[r[-1]])
    stats=[inspect(cut,stream,label) for stream,label in
           [(original,'original'),(cut.base,'survivors'),(fixed,'same_DAG_earliest')]]
    forward=schedule(cut.p,cut.base,old)
    assert (forward is None)==bool(stats[-1]['first'])
    if forward is not None:
        assert verify_program(cut.p,forward).valid
    assert verify_program(cut.p,cut.program).peak_live_regs==stats[0]['peak_live']
    print(json.dumps(dict(registers=cut.p.registers,case=cut.name,stats=stats)))


if __name__=='__main__':
    main()
