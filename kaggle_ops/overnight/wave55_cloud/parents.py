"""Freeze verified equal-cost warm siblings and record lineage. No search."""
from pathlib import Path
import csv,json,hashlib,sys

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
ROOT=RUNS.parent
sys.path.insert(0,str(ROOT))
from src.verifier import load_puzzles,verify_program,verify_submission_csv

DATA=ROOT/'data/puzzles.csv'
HEAD=ROOT/'submissions/frontier_merged_head_20261226.csv'
HASH='69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'
PH='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
VH='2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'
W47=RUNS/'wave47_public_frontier_merge'
W48=RUNS/'wave48_cpu_tw9_public_head100'


def digest(v):
    return hashlib.sha256(v).hexdigest()


def sha(f):
    return digest(f.read_bytes())


def check():
    assert __debug__ and sha(HEAD)==HASH==sha(ROOT/'submissions/head_current.csv')
    assert sha(DATA)==PH and sha(ROOT/'src/verifier.py')==VH
    assert sha(ROOT/'cpp/scheduler/reg_sched.hpp')=='4b6c808aeb072d911aa94cb01aea6f900d76aa092ecb02be000b829ed7a21fe3'


def read(f):
    return json.loads(f.read_text())


def write(f,d):
    f.write_text(json.dumps(d,indent=2)+'\n')


def rows(f):
    with f.open(newline='') as s:
        yield from csv.DictReader(s)


def table(f,key='id'):
    rs=list(rows(f))
    out={r[key]:r for r in rs}
    assert len(rs)==len(out)
    return out


def dump(f,data):
    with f.open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def saved():
    for pattern in ('wave48_cpu_tw9_public_head100/shard_*/shard_*_arm?_raw.csv',
                    'wave50_cpu_panel/outputs/scored_????_v*.csv',
                    'wave51_regbeam_v6_4_merged24/outputs/scored_????.csv',
                    'wave54_regbeam_rank_only/outputs/scored_????_?.csv'):
        for f in sorted(RUNS.glob(pattern)):
            yield f,dict(origin='own_return',source_ref=f.relative_to(ROOT).as_posix())
    known={s['ref']:s for s in read(W47/'scan_out/scan_report.json')['sources']}
    for f in sorted(W47.glob('*/**/submission*.csv')):
        key=f.parent.name.replace('__','/',1)
        if key not in known or f.parent.parent.name not in ('datasets','kernels'):
            continue
        r=known[key]
        if not r.get('license'):
            continue
        yield f,dict(origin='cached_public',source_ref=key,license=r['license'],author=key.split('/')[0],
                     file=f.relative_to(ROOT).as_posix())


def graph(p,prog):
    v=verify_program(p,prog,compute_diagnostics=True)
    assert v.valid and v.peak_live_regs<=48
    regs=dict(enumerate(p.starting_values))
    vals=set(regs.values())
    recipes={}
    for op,i,j,d in json.loads(prog):
        a,b=regs[i],regs[j]
        out={'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op]
        if op in '+*' and a>b:
            a,b=b,a
        recipes[out]=(op,a,b)
        regs[d]=out
        vals.add(out)
    return vals,recipes,v


def main():
    check()
    assert not (HERE/'upload.lock').exists()
    baseline=verify_submission_csv(HEAD,DATA)
    assert baseline.valid and baseline.total_score==123757 and baseline.valid_count==1000
    ps=load_puzzles(DATA)
    cohort=table(W48/'cohort.csv','puzzle_id')
    attrs=table(W47/'scan_out/attribution.csv','puzzle_id')
    head=table(HEAD)
    base={p:graph(ps[p],head[p]['program']) for p in cohort}
    best={}
    seen=set()
    for f,origin in saved():
        for r in rows(f):
            p=r.get('id')
            if p not in cohort or 'program' not in r:
                continue
            prog=r['program']
            av,ar,a=base[p]
            if prog==head[p]['program'] or (p,prog) in seen:
                continue
            seen.add((p,prog))
            if len(json.loads(prog))!=a.length:
                continue
            bv,br,b=graph(ps[p],prog)
            if not (bv-av and av-bv) or b.length!=a.length:
                continue
            common=av&bv
            changes=sum(ar.get(v)!=br.get(v) for v in common)
            targets=sum(ar.get(v)!=br.get(v) for v in ps[p].targets)
            if not changes:
                continue
            score=(min(len(bv-av),len(av-bv)),targets,changes,origin['origin']=='own_return')
            if p in best and score<=best[p][0]:
                continue
            info=dict(id=p,ops=a.length,slack=int(cohort[p]['slack_ops']),group=cohort[p]['group'],
                      stratum=cohort[p]['stratum'],head_peak=a.peak_live_regs,sib_peak=b.peak_live_regs,
                      head_only=len(av-bv),sib_only=len(bv-av),common=len(common),changes=changes,terminals=targets,
                      head_sha=digest(head[p]['program'].encode()),sib_sha=digest(prog.encode()),
                      head_origin={k:attrs[p][k] for k in ['origin','source_ref','license']},sibling=origin)
            best[p]=(score,info,prog)
    order=sorted(best,key=lambda p:(p!='scored_0964',cohort[p]['group']!='slack',-best[p][0][0],
                                    -best[p][1]['slack'],-best[p][1]['terminals'],p))
    write(HERE/'eligible.json',[best[p][1] for p in order])
    dump(HERE/'siblings.csv',[dict(id=p,program=best[p][2]) for p in order])
    print('eligible',len(best),'known gaps',sum(best[p][1]['slack']>0 for p in order))
    for p in order[:22]:
        v=best[p][1]
        print(p,*(v[k] for k in ['ops','slack','head_only','sib_only','changes','terminals']),v['sibling']['origin'])


if __name__=='__main__':
    main()
