"""Worker-only runner; the solver sees one validated program through stdin."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess,sys,time

ROOT=Path(os.environ['SANTA_WORK_DIR'])
OUT=Path(os.environ['SANTA_OUTPUT_DIR'])
CSV=Path(os.environ['SANTA_PUZZLES_CSV'])
START=float(os.environ['E01_START'])
UTC=float(os.environ['E01_UTC'])
EXPIRY=int(os.environ['E01_EXPIRY'])
sys.path.insert(0,str(ROOT))
from src.verifier import Puzzle,load_puzzles
from verify62 import DATA_SHA,HEAD_SHA,VER_SHA,encode,inspect,sha,table,read,write

job=dict(start=UTC,expiry=EXPIRY,cores=os.cpu_count(),controls={},rounds=[],initializations=[])
hard=2310.
command=[str(ROOT/'walk')]
inits={}
private={}


def elapsed():
    return time.monotonic()-START


def save(state):
    job.update(status=state,elapsed=elapsed(),utc=time.time())
    write(OUT/'pilot.json',job)
    write(OUT/'private.json',private)


def limit(n):
    if elapsed()+n>=hard:
        raise TimeoutError('phase watchdog')


def telemetry(text):
    return {k:int(v) for k,v in (term.split('=') for term in text.split())}


def build():
    limit(220)
    save('build')
    cmd='g++ -O3 -std=c++20 -march=native -Wall -fopenmp fresh.cpp -o walk'
    t=elapsed()
    with (OUT/'build.log').open('w') as f:
        subprocess.run(cmd.split(),cwd=ROOT,check=True,timeout=200,stdout=f,stderr=subprocess.STDOUT)
    job.update(build_s=elapsed()-t,binary_sha=sha(ROOT/'walk'),compiler=cmd)
    save('controls')


def call(mode,p,raw,seed,seconds,tag):
    cap=seconds+18 if seconds else 10
    limit(cap)
    t=elapsed()
    proc=subprocess.run(command+[mode,str(seed),str(seconds)],input=encode(p,raw),
                        text=True,capture_output=True,cwd=ROOT,timeout=cap)
    cost=elapsed()-t
    if proc.stderr:
        (OUT/(tag+'.err')).write_text(proc.stderr[:3000])
    private[tag]=proc.stdout
    if proc.returncode:
        raise RuntimeError(f'{tag} rc={proc.returncode}')
    stats,*programs=proc.stdout.splitlines()
    assert len(programs)==(2 if seconds else 1)
    measured=[inspect(p,v)[0] for v in programs]
    return dict(start=t,cost=cost,rc=proc.returncode,stats=telemetry(stats)),programs,measured


def smoke():
    p=Puzzle(id='toy',starting_values=(2,3),targets=(5,6),value_limit=100,registers=48)
    pos=json.dumps([['+',0,0,2],['+',2,0,3],['+',0,1,4]])
    neg=json.dumps([['+',1,1,3],['+',0,1,4]])
    for tag,s in [('plant',pos),('minimal',neg)]:
        info,progs,vs=call('init',p,s,4,0,tag)
        assert vs[0]['ops']==2
        details,_,end=call('walk',p,s,4,1,tag+'_walk')
        assert end[0]['ops']==2 and details['stats']['iterations']>0
        job['controls'][tag]=[inspect(p,s)[0]['ops'],vs[0]['ops'],end[0]['ops']]
    save('init')


def init(p,raw,tag,arm,seed):
    info,programs,metrics=call('init',p,raw,seed,0,tag+'_init')
    before=inspect(p,raw)[0]
    assert metrics[0]['ops']<=before['ops']
    info.update(id=p.id,arm=arm,seed=seed,tag=tag,raw=before,compact=metrics[0])
    inits[tag]=(p,programs[0],info)
    job['initializations'].append(info)
    return metrics[0]


def run_one(item):
    tag,slot=item
    p,s,x=inits[tag]
    info,programs,metrics=call('walk',p,s,x['seed'],60,tag)
    assert metrics[0]['ops']<=x['compact']['ops'] and info['stats']['iterations']>0
    assert info['stats']['engine_ms']>=57000
    info.update(id=p.id,arm=x['arm'],seed=x['seed'],tag=tag,slot=slot,best=metrics[0],endpoint=metrics[1])
    return info


def batch(tags,number,phase):
    assert len(set(tags))==4
    limit(80)
    begin=elapsed()
    r=dict(phase=phase,number=number,start=begin,tags=tags,observed=[])
    job['rounds'].append(r)
    save(phase)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs=[pool.submit(run_one,(tag,slot)) for slot,tag in enumerate(tags)]
        for tag,fut in zip(tags,futs):
            try:
                r['observed'].append(fut.result())
            except Exception as err:
                r['observed'].append(dict(tag=tag,error=type(err).__name__))
    r['seconds']=elapsed()-begin
    save(phase)
    assert all('error' not in info for info in r['observed']), 'failed arm'
    print(phase,number,round(r['seconds'],3),round(elapsed(),3),flush=True)
    return r['seconds']


def main():
    global hard
    assert __debug__ and EXPIRY-3600<=UTC<EXPIRY and elapsed()<80
    assert not any(Path('/dev').glob('nvidia[0-9]*'))
    assert os.cpu_count()>=4 and int(os.environ['OMP_NUM_THREADS'])==1
    save('validate')
    digests=read(ROOT/'checks.json')
    assert all(sha(ROOT/k)==v for k,v in digests.items()) and sha(CSV)==DATA_SHA
    m=read(ROOT/'manifest.json')
    assert m['verifier']==VER_SHA and m['reference']==HEAD_SHA and m['warm']==sha(ROOT/'warm.csv')
    assert m['seconds']==60 and m['minimum_distinct']==9 and len(set(m['seeds']))==3
    raw=table(ROOT/'warm.csv')
    puzzles=load_puzzles(CSV)
    ids=[x['id'] for x in m['panel']]
    assert len(set(ids))==12 and set(raw)==set(ids)|set(m['controls']) and not set(raw)&set(m['holdout'])
    for row in m['panel']:
        k=row['id']
        for arm in 'AB':
            assert inspect(puzzles[k],raw[k][arm])[0]==row[arm]
    for k,ctrl in m['controls'].items():
        replays=[inspect(puzzles[k],raw[k][arm])[0] for arm in 'AB']
        assert replays==[ctrl['A'],ctrl['B']] and replays[1]['ops']<replays[0]['ops']
        job['controls'][k]=[v['ops'] for v in replays]
    build()
    smoke()
    ids[1],ids[7]=ids[7],ids[1]
    distinct=set(ids)
    rounds=[]
    for s,seed in enumerate(m['seeds']):
        for j in range(0,12,2):
            tags=[]
            for i,k in enumerate(ids[j:j+2]):
                pair=[]
                for arm in 'AB':
                    tag=f'{k}_{s}_{arm}'
                    pair.append(init(puzzles[k],raw[k][arm],tag,arm,seed))
                if pair[0]['pool']==pair[1]['pool'] or pair[0]['graph']==pair[1]['graph']:
                    distinct.discard(k)
                order='AB' if (s+i+j//2)%2==0 else 'BA'
                tags.extend(f'{k}_{s}_{arm}' for arm in order)
            shift=(j//2+2*s)%4
            rounds.append(tags[shift:]+tags[:shift])
            save('init')
    job['exposed']=sorted(distinct)
    save('exposure')
    assert len(distinct)>=m['minimum_distinct']
    aa=[]
    for k in ids[:2]:
        pair=[]
        for side in ('left','right'):
            tag=f'{k}_aa_{side}'
            pair.append(init(puzzles[k],raw[k]['A'],tag,'A',m['aa_seed']))
            aa.append(tag)
        job.setdefault('aa_init_match',{})[k]=pair[0]['sha']==pair[1]['sha']
    aa_s=batch(aa,-1,'aa')
    pilot=batch(rounds[0],0,'pilot')
    eta=max(aa_s,pilot)*(len(rounds)-1)
    hard=min(hard,elapsed()+2*eta)
    job.update(pilot_s=pilot,projected_remaining=eta,stop_s=hard,aa_s=aa_s)
    save('projection')
    assert elapsed()+1.2*eta+90<hard
    for i,tags in enumerate(rounds[1:],1):
        batch(tags,i,'screen')
    assert len(job['rounds'])==19 and elapsed()<hard
    save('complete')


try:
    main()
except Exception as exc:
    job.update(first_failure=job.get('status','early'),error=type(exc).__name__)
    save('failed')
    raise
