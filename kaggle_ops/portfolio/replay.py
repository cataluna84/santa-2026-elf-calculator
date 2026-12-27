"""Independent replay from CSV. No imports from the selector or repository."""
from pathlib import Path
from hashlib import sha256
import csv
import json

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'runs/portfolio_replay'
CANDIDATE=HERE/'candidate_123687.csv'
PIN='fb6202a0e16cab7c2ee303789affa69f947724855f210281ccd150a1c2ac1ddc'


def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        r=csv.DictReader(f,strict=True)
        rows=list(r)
    assert len(rows)==len(set(i['id'] for i in rows))==1000
    assert all(None not in i and None not in i.values() for i in rows)
    return r.fieldnames,rows


def check(p,cell):
    assert len(cell.encode())<=131072
    steps=json.loads(cell)
    assert type(steps)==list and len(steps)<=4096
    ceiling=int(p['value_limit'])
    starts=json.loads(p['starting_values'])
    count=int(p['registers'])
    assert len(starts)<=count==48
    registers=dict(enumerate(starts))
    missing=set(json.loads(p['targets']))-set(starts)
    produced=set(starts)
    repeated=0
    greatest=-1
    for ins in steps:
        assert type(ins)==list and len(ins)==4
        op,a,b,z=ins
        assert all(type(j)==int and 0<=j<48 for j in (a,b,z))
        greatest=max(greatest,a,b,z)
        x,y=registers[a],registers[b]
        if op=='+': v=x+y
        elif op=='-': v=x-y
        elif op=='*': v=x*y
        else:
            assert op=='/' and not x%y
            v=x//y
        assert 1<=v<=ceiling
        registers[z]=v
        missing.discard(v)
        repeated+=v in produced
        produced.add(v)
    assert not missing
    return len(steps),greatest,repeated


def main():
    if not __debug__:
        raise ValueError('Requires assertions')
    assert sha256(CANDIDATE.read_bytes()).hexdigest()==PIN
    _,sample=read(ROOT/'data/sample_submission.csv')
    _,puzzles=read(ROOT/'data/puzzles.csv')
    _,old=read(ROOT/'submissions/frontier_merged_head_20261226.csv')
    _,released=read(ROOT/'runs/ref_public/wave58_ozertuu/v113/submission.csv')
    _,own=read(ROOT/'submissions/cleanroom_wave8_current.csv')
    _,audit=read(HERE/'lineage.csv')
    cols,rows=read(CANDIDATE)
    assert cols==['id','program']
    total=0;kept=0;wins=0;own_ties=0;repeat=0;maxreg=-1
    for i,(r,p,q,h,n,c,m) in enumerate(zip(rows,puzzles,sample,old,released,own,audit,strict=True),1):
        assert r['id']==p['id']==q['id']==h['id']==n['id']==c['id']==m['id']==f'scored_{i:04d}'
        cell=r['program']
        length,reg,dups=check(p,cell)
        maxreg=max(maxreg,reg)
        repeat+=dups
        total+=length
        previous,external,clean=[len(json.loads(a['program'])) for a in (h,n,c)]
        assert length==min(previous,external,clean)==int(m['selected_length'])
        assert sha256(cell.encode()).hexdigest()==m['sha256']
        if previous==length:
            kept+=1
            assert cell==h['program']
        else:
            wins+=1
            assert previous>length and cell==n['program']
        if clean==length:
            own_ties+=1
            assert json.loads(cell)==json.loads(c['program'])
    assert (total,kept,wins,own_ties)==(123687,958,42,71)
    summary=dict(ids=len(rows),order_matches_sample=True,ops=total,max_register_index=maxreg,
                 repeated_outputs=repeat,kept=kept,strict=wins,own_retained=own_ties,sha256=PIN)
    (HERE/'independent.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    main()
