"""Check completeness relative to the bounded GPU menus and interval logs. No device access."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal

BASE = Path(__file__).resolve().parent


def events(items, name):
    return [r for r in items if r['event']==name]


def one(items, name):
    result, = events(items,name)
    return result


def iso(epoch):
    return datetime.fromtimestamp(epoch,timezone.utc).isoformat()


def process(phase):
    path = BASE/phase
    with (BASE/(phase+'.log')).open() as f:
        records = [json.loads(l) for l in f if l.startswith('{')]
    assert one(records,'stopped')['code']==(1 if phase=='control' else 0)
    samples = events(records,'telemetry')
    assert len(samples)>=4 and not any(r['stop'] for r in samples)
    start = one(records,'started')['start']
    end = records[-1]['t']
    assert end < one(records,'started')['wall_cut']
    launched = one(records,'released')
    assert launched['worst_ms']<80
    kernels = [json.loads(l) for l in (path/'kernel.jsonl').read_text().splitlines()]
    assert len(kernels)==launched['kernels']
    assert all(start<=k[0]<end and k[6] < .08 and k[7] >= 4.98*k[6] and k[2]>=0
               and 0<k[3]*k[5]<=4194304 for k in kernels)
    assert launched['kernel_wall']/(end-start)<.4
    assert sum(k[6] for k in kernels) <= launched['kernel_wall']+len(kernels)*1e-7
    assert max(s['temp'] for s in samples)<78 and min(s['free'] for s in samples)>=2560
    assert max(s['process_MiB'] for s in samples)<=2048 and max(s['power'] for s in samples)<155
    assert max(r.get('memory',0) for r in records) <= 2**31
    if phase.startswith('control'):
        assert one(records,'controls_passed')['kernels']==14
        if phase=='control2':
            cases=events(records,'boundary_control')
            assert [r['limit'] for r in cases]==[120,87,86]
            assert cases[0]['counts'][1]==0
            assert cases[1]['result']['best']['cost']==6 and cases[1]['result']['scheduled']
            assert cases[2]['result']['valid'] is False
    else:
        pilot=one(records,'pilot')
        assert end < pilot['deadline'] and pilot['seconds']>=30
        assert len(events(records,'case_complete'))==len(events(records,'indexed'))
        for r in events(records,'indexed'):
            state=json.loads((path/(r['name']+'.json')).read_text())
            planned=state['rows']
            assert r['total']==state['index'] and r['queries']==planned
            assert r['n']+r['d1']+r['d2']==r['total']
            finish,=[e for e in events(records,'verified_coverage') if e['name']==r['name']]
            counts=[0]*planned
            for ts,mode,off,width,row,rows,secs,nap in kernels:
                if mode!=3 or not r['t']-.0001 <= ts <= finish['t']+.0001:
                    continue
                for q in range(row,row+rows):
                    assert counts[q]==off
                    counts[q]+=width
            assert counts==state['covered']==[r['total']]*planned
            print(phase,r['name'],planned,'rows',sum(counts),'lanes',state['retained'],'menus')
            for i,label in enumerate(('forward','reverse')):
                direction=state[label]
                assert direction['combinations']==state['retained'][i]*state['retained'][2]*state['retained'][3]
                if direction['valid']:
                    assert direction['processed']==direction['combinations']
                    hist={int(k):v for k,v in direction.get('costs',{}).items()}
                    assert sum(hist.values())==direction['processed']
                    assert direction['strict']==sum(v for k,v in hist.items() if k<=state['budget'])
                else:
                    assert not direction['processed']
                assert direction['scheduled']<=direction['attempts']<=direction['strict']
                print(label,direction['processed'],'checked',direction['strict'],'strict',
                      direction['scheduled'],'scheduled')
    return dict(phase=phase,start=start,end=end,seconds=end-start,
                gpu=launched['kernel_wall'],worst=launched['worst_ms'],calls=len(kernels),
                temp=max(r['temp'] for r in samples),power=max(r['power'] for r in samples),
                free=min(r['free'] for r in samples),memory=max(r['process_MiB'] for r in samples),
                peak_alloc=max(r.get('memory',0) for r in records),
                pauses=sum(r['pause'] for r in samples),samples=len(samples))


def audit():
    phases=['control2','gate']
    if (BASE/'control.log').exists():
        phases.insert(0,'control')
    gate=json.loads((BASE/'gate/replay.json').read_text())
    if (BASE/'screen').exists():
        assert gate['passed']
        phases.append('screen')
        for variant in ('forward','reverse','scratch'):
            p=BASE/'screen'/variant
            record=json.loads(p.with_suffix('.verified.json').read_text())
            assert record['valid'] and record['valid_count']==record['expected_count']==1000 and record['error_count']==0
            print(variant,record['total_score'],hashlib.sha256(p.with_suffix('.csv').read_bytes()).hexdigest())
    runs=[process(s) for s in phases]
    t0=float((BASE/'first-start').read_text())
    assert all(a['end']<b['start'] for a,b in zip(runs,runs[1:]))
    assert runs[-1]['end']-t0<2700 and runs[0]['start']==t0
    data=dict(start=iso(t0),end=iso(runs[-1]['end']),elapsed=runs[-1]['end']-t0,
              process_s=sum(r['seconds'] for r in runs),kernel_s=sum(r['gpu'] for r in runs),
              runs=runs)
    print(json.dumps(data))


if __name__=='__main__':
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    signal.alarm(15)
    audit()
