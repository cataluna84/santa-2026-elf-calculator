import csv, hashlib, json
from src.verifier import verify_program


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def graph(p, prog):
    v=verify_program(p,prog,compute_diagnostics=True)
    assert v.valid and v.peak_live_regs<=48 and not v.dead_non_target_ops
    rules={}
    regs=dict(enumerate(p.starting_values))
    for op,i,j,d in json.loads(prog):
        a,b=regs[i],regs[j]
        x={'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op]
        if op in '+*' and a>b:
            a,b=b,a
        assert x not in rules and x not in p.starting_values
        rules[x]=('+-*/'.index(op),a,b)
        regs[d]=x
    return rules,v


def inputs(puzzles, panel, f):
    assert __debug__
    with f.open(newline='') as s:
        rows=list(csv.DictReader(s))
    assert [r['id'] for r in rows]==[x['id'] for x in panel]==['scored_0016','scored_0207','scored_0964']
    out={}
    for x,r in zip(panel,rows):
        p=puzzles[x['id']]
        pair=[]
        for col in ('head','sib'):
            prog=r[col]
            assert hashlib.sha256(prog.encode()).hexdigest()==x[col+'_sha']
            g,v=graph(p,prog)
            assert len(g)==v.length==x['ops'] and v.peak_live_regs==x[col+'_peak']
            pair.append(g)
        h,b=pair
        assert len(h.keys()-b.keys())==len(b.keys()-h.keys())==x['head_only']==x['sib_only']
        assert len(h.keys()|b.keys()|set(p.starting_values))<320
        diff={k for k in h.keys()&b.keys() if h[k]!=b[k]}
        assert len(diff)==x['changes'] and len(diff&set(p.targets))==x['terminals']
        out[r['id']]=pair
    return out


def encode(puzzles, pairs):
    rows=[]
    for k,(h,b) in pairs.items():
        p=puzzles[k]
        rows.extend([(k,p.value_limit,len(p.starting_values),len(p.targets),len(h)),p.starting_values,p.targets])
        rows.extend((x,*rule) for parent in (h,b) for x,rule in parent.items())
    return ''.join(' '.join(map(str,row))+'\n' for row in rows)
