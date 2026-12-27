"""Input and output verification only. Imported both on Kaggle and locally."""
import csv
from hashlib import sha256
import json

from src.verifier import verify_program


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def graph(p,prog):
    v=verify_program(p,prog,compute_diagnostics=True)
    assert v.valid and v.peak_live_regs<=48 and not v.dead_non_target_ops
    reg=dict(enumerate(p.starting_values))
    rules={}
    for op,i,j,d in json.loads(prog):
        a,b=reg[i],reg[j]
        out={'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op]
        assert out not in rules and out not in p.starting_values
        rules[out]=(a,b,'+-*/'.index(op))
        reg[d]=out
    h=14695981039346656037
    for x in sorted(rules):
        for y in [x,*rules[x]]:
            h=((h^y)*1099511628211)&((1<<64)-1)
    return set(rules),h,v


def inputs(puzzles,panel,f):
    assert __debug__
    with f.open(newline='') as s:
        data=list(csv.DictReader(s))
    assert [r['id'] for r in data]==[x['id'] for x in panel] and len(data)==12
    out={}
    for x,r in zip(panel,data):
        pid=x['id']
        p=puzzles[pid]
        pair=[]
        for name in ['head','sib']:
            prog=r[name]
            values,signature,v=graph(p,prog)
            assert sha256(prog.encode()).hexdigest()==x[name+'_sha']
            assert v.length==x['ops'] and v.peak_live_regs==x[name+'_peak']
            pair.append((prog,values,signature))
        assert len(pair[0][1]-pair[1][1])==x['head_only']>0
        assert len(pair[1][1]-pair[0][1])==x['sib_only']>0
        assert pair[0][2]!=pair[1][2]
        out[pid]=pair
    return out


def as_input(p,prog):
    ins=json.loads(prog)
    return '\n'.join(' '.join(map(str,r)) for r in [
        (p.value_limit,len(p.starting_values),len(p.targets),len(ins)),
        p.starting_values,p.targets,*ins])+'\n'


def inspect(out,tag,x,p,pair,arm):
    fields=(out/(tag+'.log')).read_text().strip().split()
    stats={k:int(v) for k,v in (item.split('=') for item in fields)}
    assert stats['gpu']==(x['gpu']^arm) and stats['seed']==x['seed']
    initial,values,signature=pair[arm]
    both=values|pair[arm^1][1]
    assert stats['initial']==signature and stats['ops']==x['ops']
    assert stats['calls']==sum(stats['d'+str(i)] for i in range(2,6))>0
    assert stats['hits']==sum(stats[k] for k in ['bin_loss','blocked','over','repeat','complete'])
    assert stats['sched']==stats['valid']+stats['fail']
    assert stats['valid']==stats['strict']+stats['neutral']
    raw=(out/(tag+'.raw')).read_text().strip()
    _,_,v=graph(p,raw)
    assert v.length==stats['final']<=x['ops'] and (v.length<x['ops'])==bool(stats['strict'])
    strict=novel=novel_both=0
    observed=set()
    seen=set()
    with (out/(tag+'.events')).open() as s:
        for row in s:
            prog=row.strip()
            cur,h,ev=graph(p,prog)
            assert h!=signature and h not in seen and ev.length<=x['ops']
            seen.add(h)
            if ev.length<x['ops']:
                assert raw==prog
                strict+=1
            novel+=bool(cur-values)
            novel_both+=bool(cur-both)
            observed.update(cur-both)
    if not strict:
        assert json.loads(initial)==json.loads(raw)
    assert len(seen)==stats['valid'] and strict==stats['strict']
    return dict(**stats,raw_sha=sha(out/(tag+'.raw')),peak=v.peak_live_regs,
                novel_after_start=novel,novel_outside_pair=novel_both,
                unseen_values=len(observed),saved=x['ops']-v.length)
