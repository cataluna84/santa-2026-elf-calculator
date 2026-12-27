"""Independent checks from the unfiltered archive. Never searches."""
import csv
from collections import Counter,defaultdict
import hashlib
import os
import signal
import json
import sys
from proof import BASE,HIST,PANEL,Cut,HEAD,ROOT,verify_program,digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def topo(p,rows):
    seen=set(p.starting_values)
    for op,a,b,z in rows:
        assert a in seen and b in seen and z not in seen and 0<z<=p.value_limit
        assert op in '+-*/' and len(op)==1
        if op=='+': assert a+b==z
        if op=='-': assert a-b==z
        if op=='*': assert a*b==z
        if op=='/': assert z*b==a
        seen.add(z)
    assert set(p.targets)<=seen


def canonical(rows):
    return sorted((op,b,a,z) if op in '+*' and a>b else (op,a,b,z) for op,a,b,z in rows)


def slots(p,rows):
    live=set()
    pressure=[]
    for op,a,b,z in reversed(rows):
        live.discard(z)
        pressure.append(len(live)+1)
        live.update((a,b))
    assert live<=set(p.starting_values)
    pressure.reverse()
    peak=max(pressure)
    return [peak,sum(max(t-48,0) for t in pressure),sum(t+16*max(t-45,0) for t in pressure)],pressure


def replay(p,rows,claimed):
    topo(p,rows)
    m,pressure=slots(p,rows)
    assert m==claimed['metrics'] and claimed['valid']==(m[0]<=p.registers==48)
    last={t:i for i,(_,a,b,_) in enumerate(rows) for t in (a,b)}
    regs=list(p.starting_values)+[None]*(p.registers-len(p.starting_values))
    program=[]
    for i,(op,a,b,z) in enumerate(rows):
        x,y=regs.index(a),regs.index(b)
        dest=next((k for k,t in enumerate(regs) if last.get(t,-1)<=i),None)
        if dest is None:
            assert not claimed['valid'] and pressure[i]==49 and max(pressure[:i],default=0)<=48
            return None,dict(first=i+1,live=48,last_reads=len({v for v in (a,b) if last[v]==i}),
                             transient=z not in last,over=sum(t>48 for t in pressure))
        regs[dest]=z
        program.append([op,x,y,dest])
    check=verify_program(p,program)
    assert claimed['valid'] and digest(program)==claimed['program_hash'] and check.valid
    assert check.length==len(rows) and check.peak_live_regs==claimed['peak']==m[0]<=48
    return program,None


def proofs(c,r):
    side=r['side']
    k=set(c.k)
    have=set(k)
    stream=[]
    for part,root in zip(r['parts'],[side,2,3],strict=True):
        assert part[-1][3]==c.roots[root]
        local=set(k)
        for op,a,b,z in part:
            assert a in local and b in local and z not in local
            assert 0<z<=c.cap and (a+b==z if op=='+' else a-b==z if op=='-' else
                                  a*b==z if op=='*' else op=='/' and z*b==a)
            local.add(z)
            if z not in have:
                stream.append((op,a,b,z))
                have.add(z)
        assert local & set(c.roots)=={c.roots[root]}
    assert len(stream)==r['cost']<=c.budget
    a,b=c.roots[:2]
    u,v=c.offsets
    forced=[('+',b,u,b+u),('-',b+u,v,a)] if side else [('-',a,u,a-u),('+',a-u,v,b)]
    stream+=forced
    assert stream==list(map(tuple,r['steps']))
    rows=c.base+stream
    assert len(rows)<len(c.program)
    assert digest(canonical(rows))==r['dag'] and digest(sorted(rows))==r['ordered']
    topo(c.p,rows)
    # Replay earliest-ready independently of the implementation's buckets.
    order=[]
    left=stream[:]
    ready=set(c.p.starting_values)
    for base in [None]+c.base:
        if base:
            order.append(base)
            ready.add(base[3])
        pending=[]
        for step in left:
            if step[1] in ready and step[2] in ready:
                order.append(step)
                ready.add(step[3])
            else:
                pending.append(step)
        left=pending
    assert not left and sorted(order)==sorted(rows)
    return order


def case(spec,dest):
    c=Cut(spec)
    historic=spec==HIST
    folder=BASE/('order' if historic else 'screen')
    discovery=BASE/('gate' if historic else 'screen')
    state=json.loads((folder/(c.name+'.json')).read_text())
    raw=discovery/(c.name+'.private.jsonl')
    base=folder/(c.name+'.base.private.json')
    shared=json.loads(base.read_text())
    assert list(map(tuple,shared['base']))==c.base and shared['roots']==c.roots and shared['offsets']==c.offsets
    pairs=folder/(c.name+'.pairs.jsonl')
    assert digest(c.program)==state['input_digest'] and sha(raw)==state['archive_sha']
    expected=state['retained']
    groups={}
    counts=[Counter(),Counter()]
    seen=set()
    for line in raw.read_text().splitlines():
        r=json.loads(line)
        side=r['side']
        assert side in (0,1)
        keys=[side,2,3]
        ix=0
        for j,root in zip(r['ticket'],keys,strict=True):
            assert j//256==root and j%256<expected[root]
            ix=ix*expected[root]+j%256
        assert ix==r['ordinal'] and (side,ix) not in seen
        seen.add((side,ix))
        counts[side][r['cost']]+=1
        order=proofs(c,r)
        k=r['dag']
        if k in groups:
            old,prior=groups[k]
            assert old['side']==side and canonical(order)==canonical(prior)
            if ix>old['ordinal']:
                continue
        groups[k]=(r,order)
    report=dict(name=c.name,reference=len(c.program),raw_sha=sha(raw),base_sha=sha(base),pairs_sha=sha(pairs))
    recovered=[]
    rows=defaultdict(list)
    counter=Counter()
    for line in pairs.read_text().splitlines():
        row=json.loads(line)
        record,orig=groups.pop(row['dag'])
        assert all(row[key]==record[key] for key in ('ordered','ordinal','side','dag'))
        assert row['length']==len(orig)
        old,f0=replay(c.p,orig,row['control'])
        now=orig.copy()
        score=row['control']['metrics']
        assert len(row['moves'])<=24 and row['scans']==len(row['moves'])+(row['stop']=='stationary')
        for src,dst,value in row['moves']:
            assert score[0]>48 and 0<=src<len(orig) and 0<=dst<len(orig)
            now.insert(dst,now.pop(src))
            topo(c.p,now)
            assert value==slots(c.p,now)[0] and value<score
            score=value
        assert sorted(now)==sorted(orig) and digest(sorted(now))==row['ordered']
        new,f1=replay(c.p,now,row['treatment'])
        row.update(control_failure=f0,treatment_failure=f1,before=digest(orig),after=digest(now))
        if old:
            assert old==new
        if new:
            recovered.append((new,row))
        rows[row['side']].append(row)
        counter[row['side']]+=int(new is not None and not old)
    assert not groups
    for i,label in enumerate(['forward','reverse']):
        target=state[label]
        selected=rows[i]
        controls=sum(r['control']['valid'] for r in selected)
        placed=sum(r['treatment']['valid'] for r in selected)
        assert counts[i]==Counter({int(k):v for k,v in target.get('costs',{}).items() if int(k)<=c.budget})
        assert target['strict']==target['exported']==sum(counts[i].values())
        assert target['distinct']==len(selected) and target['control_fit']==controls
        assert target['treatment_fit']==placed and target['rescued']==counter[i]
        report[label]=dict(strict=target['strict'],distinct=len(selected),earliest=controls,placed=placed,
            rescued=counter[i],first_block=Counter(r['control_failure']['first'] for r in selected if r['control_failure']),
            stops=Counter(r['stop'] for r in selected),moves=Counter(len(r['moves']) for r in selected),
            slots=Counter(f"{r['control']['metrics'][0]}->{r['treatment']['metrics'][0]}" for r in selected))
    with (dest/(c.name+'.checked.jsonl')).open('x') as f:
        for r in rows[0]+rows[1]:
            print(json.dumps(r,separators=(',',':')),file=f)
    print(json.dumps(report))
    return report,recovered


def main():
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    signal.alarm(40)
    assert sys.argv[1] in ('gate','screen')
    dest=BASE/sys.argv[1]
    if dest.name=='gate':
        data,ok=case(HIST,dest)
        data['passed']=any(r['side']==1 and not r['control']['valid'] and len(prog)<=224 and
                           r['treatment']['peak']<=48 for prog,r in ok)
        print('passed',data['passed'])
    else:
        assert json.loads((BASE/'gate/replay.json').read_text())['passed']
        data={}
        candidates=[]
        for spec in PANEL:
            report,ok=case(spec,dest)
            data[report['name']]=report
            for program,row in ok:
                candidates.append(dict(id=spec[0],case=report['name'],program=program,dag=row['dag'],
                                       side=row['side'],baseline=report['reference'],control=row['control']['valid']))
        with (dest/'eligible.private.json').open('x') as fp:
            json.dump(candidates,fp)
    with (dest/'replay.json').open('x') as fp:
        json.dump(data,fp,indent=1)


if __name__=='__main__':
    main()
