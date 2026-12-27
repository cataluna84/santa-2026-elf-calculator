import os
from hashlib import sha256
from placement import Placement,fixture
from proof import earliest
import csv
import json
from pathlib import Path
import signal
import sys
from time import time
from device import Device
from index import controls
from engine import controls10, Match, save
from proof import Cut, HIST, PANEL, HEAD, digest
from supervise import BASE, BEGIN, WALL, emit


def case(gpu, spec, pilot, remaining, absolute):
    c = Cut(spec)
    start = time()
    m = Match(gpu,c)
    build = time()-start
    n = m.count
    after = time()
    row = 0
    if pilot:
        while row < n and time()-after < 31:
            through = min(n,row+16)
            m.idx.scan(row,through)
            row = through
        elapsed = time()-after
        estimate = (n-row)*elapsed/row + remaining*(build+n*elapsed/row)
        allowance = 2*estimate + 12*(remaining+1)
        if time()+allowance >= absolute:
            raise RuntimeError('Projected launch exceeds guard')
        gpu.deadline = time()+allowance
        save(gpu.out/'deadline', gpu.deadline)
        emit('pilot', build=build, rows=row, total=n, seconds=elapsed,
             projected_remaining=estimate, allowance=allowance, deadline=gpu.deadline)
    for first in range(row,n,64):
        through = min(n,first+64)
        m.idx.scan(first,through)
        emit('scan', name=c.name, through=through, total=n, seconds=time()-after)
    summary = m.summary()
    emit('verified_coverage', name=c.name, hits=summary['hits'], retained=m.n, rows=n)
    summary.update(name=c.name,budget=c.budget,input_digest=digest(c.program),removed=c.removed)
    export=gpu.out/(c.name+'.private.jsonl')
    with export.open('x') as target:
        for side,label in enumerate(('forward','reverse')):
            stats=m.direction(side,target)
            summary[label]=stats
            emit('direction',name=c.name,label=label,**{k:v for k,v in stats.items() if k!='stripes'})
        os.fsync(target.fileno())
    summary.update(archive_sha=sha256(export.read_bytes()).hexdigest(),export_seconds=time()-start)
    save(gpu.out/(c.name+'.json'),summary)
    place(gpu,c,export,summary,start,build,absolute)


def place(gpu,c,export,summary,start,build,absolute):
    assert summary['archive_sha']==sha256(export.read_bytes()).hexdigest()
    assert summary['input_digest']==digest(c.program)
    save(gpu.out/(c.name+'.base.private.json'),dict(base=c.base,roots=c.roots,offsets=c.offsets))
    # Launch no placement until both directions have persisted all strict tickets.
    groups={}
    with export.open() as target:
        for row in target:
            r=json.loads(row)
            key=(r['side'],r['dag'])
            if key not in groups or r['ordinal']<groups[key]['ordinal']:
                groups[key]=r
    total=len(groups)
    emit('exported',name=c.name,distinct=total,strict=sum(summary[label]['strict'] for label in ('forward','reverse')))
    placer=Placement(gpu)
    paired=[]
    now=time()
    previous=gpu.deadline
    pilot_done=False
    with (gpu.out/(c.name+'.pairs.jsonl')).open('x',buffering=1) as target:
        for i,((side,dag),r) in enumerate(sorted(groups.items())):
            stream=earliest(c.p,c.base,list(map(tuple,r['steps'])))
            assert digest(sorted(stream))==r['ordered']
            pair=placer.compare(c.p,stream)
            pair.update(side=side,dag=dag,ordinal=r['ordinal'],ordered=r['ordered'],length=len(stream))
            paired.append(pair)
            target.write(json.dumps(pair,separators=(',',':'))+'\n')
            count=i+1
            sample=time()-now
            if not pilot_done and (count>=min(12,total) or sample>=31):
                estimate=sample*(total-count)/count
                if estimate>120 and sample<30 and count<total:
                    continue
                if time()+2*estimate+15>=absolute:
                    raise RuntimeError('Placement projection does not fit')
                gpu.deadline=max(previous,time()+2*estimate+15)
                save(gpu.out/'deadline',gpu.deadline)
                emit('placement_pilot',name=c.name,groups=total,measured=count,seconds=sample,
                     predicted=estimate,deadline=gpu.deadline)
                pilot_done=True
    assert len(paired)==total
    for side,label in enumerate(('forward','reverse')):
        sidepairs=[p for p in paired if p['side']==side]
        summary[label].update(distinct=len(sidepairs),
            control_fit=sum(p['control']['valid'] for p in sidepairs),
            treatment_fit=sum(p['treatment']['valid'] for p in sidepairs),
            rescued=sum(p['treatment']['valid'] and not p['control']['valid'] for p in sidepairs))
        emit('placement',name=c.name,label=label,**{k:v for k,v in summary[label].items() if k not in ('stripes','costs')})
    summary.update(seconds=time()-start,discovery_build_s=build,scans=sum(p['scans'] for p in paired))
    save(gpu.out/(c.name+'.json'),summary)
    gpu.report('case_complete')


def main():
    out, absolute = Path(sys.argv[1]), float(sys.argv[2])
    assert __debug__ and absolute<=float(BEGIN.read_text())+WALL-20
    assert out.parent==BASE and time()+60<absolute
    signal.setitimer(signal.ITIMER_REAL,absolute-time())
    if out.name!='control':
        assert (BASE/'control/pass').is_file()
    if out.name=='screen':
        assert json.loads((BASE/'gate/replay.json').read_text())['passed'] is True
    gpu=Device(out,absolute)
    try:
        if out.name=='control':
            controls(gpu)
            controls10(gpu)
            fixture(gpu)
            (out/'pass').touch()
        elif out.name=='gate':
            case(gpu,HIST,True,0,absolute)
        elif out.name=='order':
            c=Cut(HIST)
            export=BASE/'gate'/(c.name+'.private.jsonl')
            summary=json.loads((BASE/'gate'/(c.name+'.json')).read_text())
            assert summary['archive_sha']=='47fcf508dc84e1fc7b6e24d4d5103f448b5a7a3ce07fb0379f5695227d375155'
            assert not (BASE/'gate'/(c.name+'.pairs.jsonl')).read_bytes()
            assert not any(json.loads(line)[1]==8 for line in (BASE/'gate/kernel.jsonl').read_text().splitlines())
            place(gpu,c,export,summary,time(),None,absolute)
        else:
            assert out.name=='screen'
            for i,spec in enumerate(PANEL):
                case(gpu,spec,i==0,len(PANEL)-1-i,absolute)
    finally:
        gpu.close()


if __name__=='__main__':
    main()
