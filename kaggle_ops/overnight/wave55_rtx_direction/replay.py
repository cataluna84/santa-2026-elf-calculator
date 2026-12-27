import os
import signal
import json
import sys
from proof import Cut, HIST, PANEL, digest, verify_program, merge
from supervise import BASE, emit


def replay(spec, phase, name):
    cut = Cut(spec)
    directory = BASE/phase
    record = json.loads((directory/(cut.name+'.json')).read_text())
    best = record[name]['best']
    if not best:
        return {'passed':False, 'retained':record['retained'], 'phase':phase,
                'strict':record[name]['strict'], 'valid':record[name]['valid']}
    actual = json.loads((directory/(cut.name+'_'+name+'_private.json')).read_text())
    program = actual['program']
    assert digest(program) == best['digest']
    chk = verify_program(cut.p,program)
    assert chk.valid and chk.length < len(cut.program) and chk.peak_live_regs <= 48
    regs = list(cut.p.starting_values)+[None]*(cut.p.registers-len(cut.p.starting_values))
    recorded = {}
    for op,i,j,d in program:
        x,y = regs[i],regs[j]
        z = regs[d] = {'+':x+y,'-':x-y,'*':x*y,'/':x//y}[op]
        assert z not in recorded and z not in cut.p.starting_values
        recorded[z] = (op,x,y,z)
    untouched = {s[3] for s in cut.base}
    assert all(recorded[s[3]]==s for s in cut.base)
    new = {x:r for x,r in recorded.items() if x not in untouched}
    assert len(new) <= cut.budget+2
    a,b,c,s = cut.roots
    u,v = cut.offsets
    if name=='reverse':
        a,b=b,a
    op,mid,right,_ = new[b]
    assert right==v and mid in new and op==('+' if name=='forward' else '-')
    assert new[mid] == ('-' if name=='forward' else '+',a,u,mid)
    assert {a,c,s} <= new.keys()
    assert not any(x in (mid,b) or y in (mid,b) for z,(_,x,y,_) in new.items() if z != b)
    assert all(set(cut.roots).intersection(s[3] for s in part)=={goal}
               for part,goal in zip(actual['parts'],(a,c,s)))
    assert set(new)=={q[3] for q in actual['steps']} and len(new)==best['writes']
    return dict(passed=True,name=cut.name,direction=name,before=len(cut.program),
                after=len(program),released=len(cut.removed),replacement=len(new),
                input=digest(cut.program),output=digest(program),peak=chk.peak_live_regs,
                root_costs=best['sizes'],kept=record['kept_digest'])


if __name__=='__main__':
    signal.alarm(14)
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    phase = sys.argv[1]
    assert phase in ('gate','screen')
    if phase=='gate':
        r = replay(HIST,phase,'reverse')
    else:
        r = [replay(spec,phase,d) for spec in PANEL for d in ('forward','reverse')]
    with (BASE/phase/'replay.json').open('x') as f:
        json.dump(r,f,indent=1)
    emit('independent_replay',result=r)
