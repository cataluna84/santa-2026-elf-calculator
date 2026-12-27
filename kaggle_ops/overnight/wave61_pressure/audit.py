"""Reconstruct all scan, support crossing and fixed-graph placement intervals from host logs."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import signal
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent


def iso(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()


def obj(path):
    return json.loads(path.read_text())


def logs(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.startswith(('{','['))]


def process(phase,t0):
    path=BASE/phase
    events=logs(BASE/(phase+'.log'))
    def data(key):
        return [e for e in events if e['event']==key]
    def one(key):
        r,=data(key)
        return r
    state=one('started')
    assert state['out']==phase and state['wall_cut']==t0+2675
    assert one('stopped')['code']==(1 if phase=='gate' else 0)
    samples=data('telemetry')
    assert len(samples)>=4 and not any(r['stop'] for r in samples)
    assert all(not r['pause'] for r in samples[:3])
    start=state['start']
    end=events[-1]['t']
    assert end<state['wall_cut']
    device=one('released')
    assert device['worst_ms']<80
    kernels=logs(path/'kernel.jsonl')
    assert len(kernels)==device['kernels']
    assert all(start<=k[0]<end and k[6]<.08 and k[7]>=4.98*k[6] and k[2]>=0
               and 0<k[3]*k[5]<=4194304 for k in kernels)
    assert device['kernel_wall']/(end-start)<.4
    assert abs(sum(k[6] for k in kernels)-device['kernel_wall'])<len(kernels)*1e-7
    assert max(s['temp'] for s in samples)<78 and min(s['free'] for s in samples)>=2560
    assert max(s['process_MiB'] for s in samples)<=2048 and max(s['power'] for s in samples)<155
    assert max(e.get('memory',0) for e in events)<=1500*2**20
    scans=[]
    if phase=='control':
        assert one('controls_passed')['kernels']==14
        toy=data('ticket_control')
        assert [r['limit'] for r in toy]==[120,87,86]
        assert toy[0]['counts'][1]==0 and toy[2]['result']['valid'] is False
        assert toy[1]['result']['strict']==toy[1]['result']['exported']==290
        assert toy[1]['result']['processed']==756
        for r in data('placement_fixture'):
            assert r['pair']['control']['valid'] is False and r['pair']['treatment']['valid']==(r['cap']==2)
        assert len(data('placement_fixture'))==2
    elif phase in ('gate','screen'):
        pilot=one('pilot')
        assert pilot['seconds']>=30 and end<pilot['deadline']
        assert len(data('indexed'))==(1 if phase=='gate' else 3)
        for index in data('indexed'):
            name=index['name']
            summary=obj(path/(name+'.json'))
            n=summary['rows']
            assert index['total']==summary['index'] and index['queries']==n
            assert index['n']+index['d1']+index['d2']==index['total']
            finish,=[e for e in data('verified_coverage') if e['name']==name]
            complete,=[e for e in data('exported') if e['name']==name]
            widths=[0]*n
            crossing=[[],[]]
            for ts,mode,base,width,row,rows,took,nap in kernels:
                if index['t']<=ts<=finish['t'] and mode==3:
                    for q in range(row,row+rows):
                        assert widths[q]==base
                        widths[q]+=width
                if finish['t']<=ts<=complete['t'] and mode in (0,1):
                    assert row==summary['budget'] and rows==1 and width<=32768
                    crossing[mode].append([base,width])
            assert widths==summary['covered']==[index['total']]*n
            cross=[]
            for i,label in enumerate(('forward','reverse')):
                direction=summary[label]
                assert direction['combinations']==summary['retained'][i]*summary['retained'][2]*summary['retained'][3]
                assert crossing[i]==[s[:2] for s in direction['stripes']]
                used=0
                for base,width,total in direction['stripes']:
                    assert base==used and 0<=total<=width
                    used+=width
                assert used==direction['processed']==(direction['combinations'] if direction['valid'] else 0)
                hist={int(k):v for k,v in direction.get('costs',{}).items()}
                assert used==sum(hist.values()) and sum(s[2] for s in direction['stripes'])==direction['exported']
                assert direction['strict']==direction['exported']==sum(v for k,v in hist.items() if k<=summary['budget'])
                cross.append(dict(valid=direction['valid'],processed=used,strict=direction['strict'],ties=direction.get('ties',0),
                                  minimum=min(hist,default=None),budget=summary['budget']))
            scans.append(dict(name=name,queries=n,index=summary['index'],lanes=sum(widths),hits=summary['hits'],
                        menus=summary['retained'],cross=cross))
    if phase=='gate':
        assert not any(k[1]==8 for k in kernels)
        assert (path/'scored_0209_217.pairs.jsonl').stat().st_size==0
        assert 'TypeError' in (BASE/'gate.log').read_text()
    if phase=='order':
        assert all(k[1]==8 for k in kernels)
        pilot=one('placement_pilot')
        assert end<pilot['t']+2*pilot['predicted']+15
    cursor=0
    runs=0
    mode8=[k for k in kernels if k[1]==8]
    if phase in ('order','screen'):
        for name in [e['name'] for e in data('exported')]:
            pairs=logs(path/(name+'.pairs.jsonl'))
            for pair in pairs:
                prev=cursor
                for _ in range(pair['scans']):
                    seen=0
                    while seen<pair['length']**2:
                        item=mode8[cursor]
                        assert item[2]==seen and item[4:6]==[0,1]
                        seen+=item[3]
                        cursor+=1
                    assert seen==pair['length']**2
                    runs+=1
                assert cursor-prev==pair['calls']
        assert cursor==len(mode8)
    return dict(phase=phase,rc=one('stopped')['code'],start=start,end=end,seconds=end-start,scans=scans,
        placement_scans=runs,placement_lanes=sum(k[3] for k in mode8),
        gpu=device['kernel_wall'],worst=device['worst_ms'],calls=len(kernels),duty=device['kernel_wall']/(end-start),
        temp=max(r['temp'] for r in samples),power=max(r['power'] for r in samples),
        free=min(r['free'] for r in samples),memory=max(r['process_MiB'] for r in samples),
        peak_alloc=max(r.get('memory',0) for r in events),
        pauses=sum(r['pause'] for r in samples),samples=len(samples))


def audit():
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    signal.alarm(18)
    phases=['control','gate','order']
    gate=BASE/'gate/replay.json'
    if sys.argv[1]=='screen':
        assert obj(gate)['passed']
        phases.append('screen')
    else:
        assert sys.argv[1]=='gate'
    t0=float((BASE/'first-start').read_text())
    runs=[process(s,t0) for s in phases]
    assert all(a['end']<b['start'] for a,b in zip(runs,runs[1:]))
    if 'screen' in phases:
        saved=gate.with_name('replay-time.json')
        verified=obj(saved) if saved.exists() else gate.stat().st_mtime
        assert runs[2]['end']<verified<runs[-1]['start']
    assert runs[-1]['end']-t0<2700 and runs[0]['start']==t0
    data=dict(start=iso(t0),end=iso(runs[-1]['end']),elapsed=runs[-1]['end']-t0,
              process_s=sum(r['seconds'] for r in runs),kernel_s=sum(r['gpu'] for r in runs),runs=runs)
    print(json.dumps(data))


if __name__=='__main__':
    audit()
