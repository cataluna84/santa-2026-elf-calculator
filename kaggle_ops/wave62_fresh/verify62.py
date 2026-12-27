import csv
import hashlib
import json
from pathlib import Path
from src.verifier import verify_program


HEAD_SHA='fb6202a0e16cab7c2ee303789affa69f947724855f210281ccd150a1c2ac1ddc'
DATA_SHA='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
VER_SHA='2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'
OLD_SHA='69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'
REV='971e214b2d92ee1eaf68df4c027cc8ff4cd4e2bb'


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def write(path,d):
    path.write_text(json.dumps(d,indent=2)+'\n')


def read(path):
    return json.loads(path.read_text())


def table(path,col='id'):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    out={r[col]:r for r in rows}
    assert len(out)==len(rows)
    return out


def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def inspect(p,raw):
    v=verify_program(p,raw,compute_diagnostics=True)
    if not v.valid or v.peak_live_regs>48:
        raise ValueError(f'{p.id}: invalid row {v.error_step}')
    reg=dict(enumerate(p.starting_values))
    outputs=set()
    equations=[]
    for op,l,r,z in json.loads(raw):
        a,b=reg[l],reg[r]
        x={'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op]
        reg[z]=x
        outputs.add(x)
        if op in '+*' and b<a:
            a,b=b,a
        equations.append((x,op,a,b))
    values=outputs-set(p.starting_values)-set(p.targets)
    return dict(ops=v.length,peak=v.peak_live_regs,sha=digest(raw),pool=digest(json.dumps(sorted(values))),
                graph=digest(json.dumps(sorted(equations)))),values


def encode(p,raw):
    program=json.loads(raw)
    return ''.join(' '.join(map(str,r))+'\n' for r in [
        (p.id,p.value_limit,len(p.starting_values),len(p.targets),len(program)),
        p.starting_values,p.targets,*program])
