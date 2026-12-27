from pathlib import Path
from fractions import Fraction
from collections import Counter
import sys
import json

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'runs/wave62_fresh'
sys.path.insert(0,str(ROOT))
from src.verifier import load_puzzles
from verify62 import HEAD_SHA,DATA_SHA,VER_SHA,OLD_SHA,REV,table,sha,read,write,dump,digest,inspect

HEAD=ROOT/'runs/wave58_public_followup/candidate_123687.csv'
DATA=ROOT/'data/puzzles.csv'
OLD=ROOT/'submissions/frontier_merged_head_20261226.csv'
FAMILY=ROOT/'runs/wave42_tpu_probe_and_gap_audit/head_135783_anatomy.json'
W48=ROOT/'runs/wave48_cpu_tw9_public_head100/cohort.csv'
W55=ROOT/'runs/wave55_cloud/panel.json'
FIX=['scored_'+v for v in '0292 0350 0797 0478'.split()]
LONG=['scored_'+v for v in '0993 0442 0580 0992'.split()]
REPLAY={'scored_0459':(78,77),'scored_0078':(98,96)}
SEEDS=[620001,620002,620003]


def check():
    if not __debug__:raise RuntimeError('assertions required')
    assert sha(HEAD)==HEAD_SHA and sha(DATA)==DATA_SHA and sha(ROOT/'src/verifier.py')==VER_SHA
    assert sha(OLD)==OLD_SHA and sha(ROOT/'src/__init__.py')=='b9f16af749f9aaea3d7ef30f3678f26eb959485864ccc761b2d0e85c3fb8da1b'


def main():
    check()
    HERE.mkdir(parents=True, exist_ok=False)
    meta={r['id']:r for r in read(FAMILY)['per_puzzle_summary']}
    prev=table(W48,'puzzle_id')
    eq={x['id'] for x in read(W55)['panel']}
    h=table(HEAD);old=table(OLD);ps=load_puzzles(DATA)
    assert len(h)==len(ps)==1000 and list(h)==list(ps)
    own=sorted((ROOT/'submissions').glob('cleanroom*.csv'))
    assert len(own)==8
    chosen={}
    counts=Counter()
    new={k:len(json.loads(r['program'])) for k,r in h.items()}
    for path in own:
        data=table(path)
        assert set(data)==set(h)
        for k,a in new.items():
            if a>=100 and k not in LONG: continue
            prog=data[k]['program']
            b=len(json.loads(prog))
            if not 11*a<=10*b<=13*a:continue
            bmeta,y=inspect(ps[k],prog)
            ameta,x=inspect(ps[k],h[k]['program'])
            assert bmeta['ops']==b and ameta['ops']==a
            counts[k]+=1
            intersection=len(x&y);union=len(x|y)
            score=(not(x-y and y-x),Fraction(intersection,union) if union else Fraction(1),b,path.name)
            if k not in chosen or score<chosen[k][0]:
                chosen[k]=(score,path.name,prog,ameta,bmeta,intersection,union,len(x-y),len(y-x))
    reserved=set(FIX+LONG+list(REPLAY))
    assert sum(k in chosen and n<100 for k,n in new.items())==294
    assert set(FIX+LONG)<=set(chosen)
    key=lambda k:digest('santa-next-v1|'+k)
    def draw(family):
        pool=sorted([k for k in h if k in chosen and k not in reserved and new[k]<100 and
                     meta[k]['family']==family],key=key)
        assert len(pool)>=4
        return pool[:4]
    multi=draw('multiplicative')
    holdout=sum((draw(fam) for fam in ('independent','mixed','shared')),[])
    # Each round pairs long and short jobs early, with no cross-arm result sharing.
    selected=[FIX[0],LONG[0],FIX[1],LONG[1],FIX[2],LONG[2],FIX[3],LONG[3],*multi]
    assert len(set(selected+holdout+list(REPLAY)))==26
    assert [chosen[k][4]['ops'] for k in FIX]==[53,56,83,87]
    screen=[];warm=[]
    for k in selected:
        _,src,prog,a,b,intersection,union,ap,bp=chosen[k]
        assert ap and bp
        screen.append(dict(id=k,family=meta[k]['family'],stratum=meta[k]['stratum'],
                           cohort='contrast' if k in LONG else 'specified' if k in FIX else 'draw',
                           A=a,B=b,archive=src,eligible_archives=counts[k],overlap=intersection/union,
                           intersection=intersection,union=union,private_A=ap,private_B=bp,
                           wave48=k in prev,wave55=k in eq,total_prior_exposure='unknown'))
        warm.append(dict(id=k,A=h[k]['program'],B=prog))
    controls={}
    for k,(o,a) in REPLAY.items():
        before=old[k]['program'];after=h[k]['program']
        v=inspect(ps[k],before)[0];w=inspect(ps[k],after)[0]
        assert (v['ops'],w['ops'])==(o,a)
        controls[k]=dict(A=v,B=w)
        warm.append(dict(id=k,A=before,B=after))
    entries=[]
    for k in sorted(h,key=key):
        reason=('screen' if k in selected else 'reserved' if k in holdout else 'control' if k in REPLAY
                else 'long' if new[k]>=100 else 'no_start' if k not in chosen else 'not_drawn')
        entries.append(dict(id=k,sort=key(k),ops=new[k],family=meta[k]['family'],wave48=k in prev,
                            wave55=k in eq,eligible_archives=counts[k],role=reason))
    dump(HERE/'selection.csv',entries)
    dump(HERE/'warm.csv',warm)
    write(HERE/'manifest.json',dict(reference=HEAD_SHA,verifier=VER_SHA,puzzles=DATA_SHA,revision=REV,
          snapshots={p.name:sha(p) for p in own},metadata={p.relative_to(ROOT).as_posix():sha(p) for p in (FAMILY,W48,W55,OLD)},
          panel=screen,seeds=SEEDS,aa_seed=620000,controls=controls,holdout=holdout,
          salt='santa-next-v1|',selection=sha(HERE/'selection.csv'),warm=sha(HERE/'warm.csv'),
          seconds=60,minimum_distinct=9,session_limit=2700,acquisition=3600))
    for x in screen:
        print(x['id'],x['family'],x['A']['ops'],x['B']['ops'],x['archive'],round(x['overlap'],3))
    print('reserved',holdout,'manifest',sha(HERE/'manifest.json'))


if __name__=='__main__':
    main()
