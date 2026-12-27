"""Verify received data only; no local scheduling or search."""
import json
import signal
from collections import Counter
from inputs import (HERE,PID,PINS,DATA,FROZEN,OTHER,GRAPH,p,program,trace,identity,packet,sha,digest,
                    check,canon,verify_program,verify_submission_csv,write)

OUT=HERE/'outputs'
read=lambda path:json.loads(path.read_text())


def verify_data():
    check()
    evidence=read(OUT/'evidence.json')
    assert evidence['packet']==digest(packet())
    assert evidence['source']==sha(HERE/'window.cpp')
    assert 0<=evidence['arrived']-evidence['epoch']<3600
    assert evidence['elapsed']<180 and evidence['threads']==1 and evidence['children_released']
    assert evidence['status']=='finished'
    assert evidence['controls']==dict(unmerged=48,fixed=49,above=[107,108,120,121,126,127,128],toy_initial=3)
    assert evidence['toy']['feasible'] and not evidence['impossible']['feasible']
    assert sorted(evidence['toy']['order'])==[1,2,3,4,5] and evidence['toy']['order']!=[1,2,3,4,5]
    for key,width in [('toy',5),('impossible',5),('actual',24)]:
        r=evidence[key]
        assert r['scanned']==1<<width
        assert len(r['levels'])==width+1
        prior=1
        for k,level in enumerate(r['levels']):
            assert level['k']==k and level['reachable']==prior
            assert 0<=level['dead']<=prior
            assert 0<=level['fresh']<=level['ready']-level['blocked']<=level['ready']<=prior*(width-k)
            prior=level['fresh']
        assert prior==0 and r['levels'][-1]['reachable']==int(r['feasible'])
    r=evidence['actual']
    assert 0<r['seconds'] < r['cutoff_s'] < 90 and r['pilot_s']>0 and r['pilot_masks']==262144
    assert (r['carry'],r['enter'],r['exit'])==(35,47,48)
    return r


def check_trace(result):
    order=result['order']
    assignment=read(OUT/'assignment.json')
    assert sorted(order)==list(range(106,130))
    expected=list(range(1,106))+order+list(range(130,139))+list(range(140,260))
    assert [r[0] for r in assignment]==expected and len(expected)==258
    old=program(FROZEN)
    oldparents,oldrecipes=trace(old)
    reg=[-1,-2]+[None]*46
    candidate=[]
    for z,x,y,d in assignment:
        assert all(type(k) is int and 0<=k<48 for k in (x,y,d))
        pa=[18 if t==139 else t for t in oldparents[z]]
        assert [reg[x],reg[y]]==pa
        candidate.append([old[z-1][0],x,y,d])
        reg[d]=z
    assert candidate[0][:3]==old[0][:3]
    verified=verify_program(p,canon(candidate))
    assert verified.valid and verified.length==258 and verified.peak_live_regs<=48
    newparents,newrecipes=trace(candidate)
    assert [oldrecipes[k-1] for k in expected]==newrecipes
    removed=oldrecipes[138]
    assert Counter(newrecipes)+Counter([removed])==Counter(oldrecipes)
    assert identity(newrecipes)==GRAPH and len(set(z for z,_,_,_ in newrecipes))==258
    return candidate,verified.peak_live_regs


def patch(path,program,score):
    original=path.read_bytes()
    lines=original.splitlines(keepends=True)
    assert len(lines)==1001 and lines[0].rstrip()==b'id,program'
    n,=[i for i,line in enumerate(lines) if line.startswith(PID.encode()+b',')]
    end=lines[n][len(lines[n].rstrip(b'\r\n')):]
    lines[n]=(PID+',"'+canon(program).replace('"','""')+'"').encode()+end
    dest=HERE/f'scratch_{score-1}.csv'
    with dest.open('xb') as f:
        f.write(b''.join(lines))
    diff=[i for i,(a,b) in enumerate(zip(original.splitlines(True),dest.read_bytes().splitlines(True),strict=True)) if a!=b]
    assert diff==[n] and sha(path)==PINS[path]
    verify=verify_submission_csv(dest,DATA,require_all_ids=True,compute_diagnostics=True)
    assert verify.valid and verify.valid_count==1000 and verify.total_score==score-1 and not verify.errors
    assert verify.per_puzzle[PID].length==258
    peak=max(v.peak_live_regs for v in verify.per_puzzle.values())
    assert peak<=48
    return dict(filename=dest.name,sha256=sha(dest),original_sha=PINS[path],changed=[PID],
                peak=peak,**verify.to_summary_dict())


def main():
    signal.alarm(15)
    r=verify_data()
    levels=r['levels']
    data=dict(feasible=r['feasible'],reachable=sum(t['reachable'] for t in levels),
              deepest=max(t['k'] for t in levels if t['reachable']),
              blocked=sum(t['blocked'] for t in levels),
              ready=sum(t['ready'] for t in levels),dead=sum(t['dead'] for t in levels),
              first_dead=next((t for t in levels if t['dead']),None))
    if r['feasible']:
        candidate,peak=check_trace(r)
        data.update(recipe_digest=GRAPH,program_digest=digest(candidate),peak0051=peak,
                    files=[patch(FROZEN,candidate,123757),patch(OTHER,candidate,123687)])
    else:
        assert not r['order'] and not (OUT/'assignment.json').exists() and data['first_dead']
    check()
    write(HERE/'audit.json',data)
    print(canon(data))


if __name__=='__main__':
    main()
