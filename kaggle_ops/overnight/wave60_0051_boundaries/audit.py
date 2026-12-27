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
    assert evidence['source']==sha(HERE/'boundary.cpp')
    assert 0<=evidence['arrived']-evidence['epoch']<3600
    assert evidence['elapsed']<240 and evidence['threads']==1 and evidence['children_released']
    assert evidence['child_as_mib']==512 and evidence['status']=='finished'
    assert evidence['controls']==dict(unmerged=48,fixed=49,above=[107,108,120,121,126,127,128],toy_initial=3)
    assert evidence['toy_negative'] and sorted(evidence['toy_order'])==list(range(1,6))
    assert evidence['toy_order']!=list(range(1,6))
    assert evidence['pilot_size']==32768 and evidence['pilot_s']>0 and evidence['budget_s']<=105
    ctrl=evidence['control']
    assert ctrl['complete_negative'] and not ctrl['truncated'] and ctrl['sets']==52
    assert (ctrl['ready'],ctrl['blocked'],ctrl['dead'])==(422,322,7)
    assert ctrl['levels']==[1,9,18,14,6,3,1]+[0]*18
    for s in evidence['sparse']:
        assert s['sets']==sum(s['levels'])<=s['state_cap']
        assert (s['truncated']+s['hit']+s['complete_negative'])==1
    hit=[s for s in evidence['sparse'] if s['hit']]
    if hit:
        assert hit==[evidence['sparse'][-1]] and not evidence['beams'] and evidence['walk'] is None
        s=hit[0]
        for i,j in zip((k for k in range(1,260) if k!=139),evidence['order'],strict=True):
            if not s['low']<=i<=s['high']:
                assert i==j
    found=hit+[s for s in [evidence['walk']]+evidence['beams'] if s and s['hit']]
    assert len(found)==int(bool(evidence['order']))
    return evidence


def check_trace(result):
    expected=result['order']
    assignment=read(OUT/'assignment.json')
    normal=[i for i in range(1,260) if i!=139]
    assert sorted(expected)==normal
    assert any((z<106 or z>129) and z!=k for z,k in zip(normal,expected))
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
    data=dict(feasible=bool(r['order']),control=r['control']['sets'],
              windows=len(r['sparse']),walk=bool(r['walk']),beams=len(r['beams']))
    if r['order']:
        old=[i for i in range(1,260) if i!=139]
        order=r['order']
        candidate,peak=check_trace(r)
        assert r['valid_allocation_peak']<=48
        changed=[i for i,j in zip(old,order) if i!=j]
        advance=[i for i,j in zip(order,old) if i>=130 and j<130]
        delay=[i for i,j in zip(order,old) if i<106 and j>=106]
        data.update(recipe_digest=GRAPH,program_digest=digest(candidate),peak0051=peak,
                    changed_positions=len(changed),range=[min(changed),max(changed)],
                    max_shift=max(abs(order.index(i)-j) for j,i in enumerate(old)),
                    advanced_suffix=advance,delayed_prefix=delay,
                    files=[patch(FROZEN,candidate,123757),patch(OTHER,candidate,123687)])
    else:
        assert not (OUT/'assignment.json').exists()
    check()
    write(HERE/'audit.json',data)
    print(canon(data))


if __name__=='__main__':
    main()
