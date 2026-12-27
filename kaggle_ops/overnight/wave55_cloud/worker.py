"""Inside the private offline worker only."""
import csv,json,os,subprocess,sys,time
from pathlib import Path

STOP=int(os.environ['SANTA_DEADLINE'])
start=float(os.environ['W55_START'])
ROOT=Path(os.environ['SANTA_WORK_DIR'])
OUT=Path(os.environ['SANTA_OUTPUT_DIR'])
CSV=Path(os.environ['SANTA_PUZZLES_CSV'])
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(ROOT))
from src.verifier import load_puzzles
from validate import sha,inputs,inspect,as_input
job=dict(status='startup',rounds=[],tests=[])


def elapsed():
    return time.monotonic()-start


def guard(seconds):
    if time.time()+seconds>=STOP-200 or elapsed()+seconds>=1930:
        raise TimeoutError('Insufficient session or overnight time')


def save():
    job['elapsed']=elapsed()
    (OUT/'pilot.json').write_text(json.dumps(job,indent=2)+'\n')


def build():
    job['status']='build'
    save()
    t=elapsed()
    with (OUT/'build.log').open('w') as f:
        for cmd,limit in [
            ('nvcc -O3 -std=c++17 -arch=sm_75 -c join.cu -o join.o',45),
            ('g++ -O3 -std=c++20 -Wall -Icpp/scheduler -c walk.cpp -o walk.o',75),
            ('nvcc -arch=sm_75 walk.o join.o -o walk',25)]:
            guard(limit+10)
            print(cmd,file=f,flush=True)
            subprocess.run(cmd.split(),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=limit)
    job.update(build_sec=elapsed()-t,binary_sha=sha(ROOT/'walk'),status='tests')
    save()
    for gpu in range(2):
        guard(15)
        s=subprocess.check_output([str(ROOT/'walk'),str(gpu),'check'],cwd=ROOT,text=True,timeout=12)
        assert s.strip()=='cuda_positive=3:2 negative=41 deep=ok'
        job['tests'].append(s.strip())
        save()


def main():
    assert __debug__
    guard(1780)
    d=json.loads((ROOT/'panel.json').read_text())
    assert all(sha(ROOT/k)==v for k,v in d['files'].items())
    assert sha(CSV)==d['puzzles']
    panel=d['panel']
    puzzles=load_puzzles(CSV)
    starts=inputs(puzzles,panel,ROOT/'warm.csv')
    job['parents']=len(starts)*2
    guard(30)
    smi=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free',
                                 '--format=csv,noheader,nounits'],text=True,timeout=15)
    devices=[[x.strip() for x in row] for row in csv.reader(smi.splitlines())]
    job['devices']=devices
    assert len(devices)==2 and all(idx==str(i) and n in ('Tesla T4','NVIDIA Tesla T4','NVIDIA T4')
                                   and int(free)>=11000 for i,(idx,n,free) in enumerate(devices))
    build()
    job['status']='probe'
    cost=135
    signal=wins=0
    for i,x in enumerate(panel):
        remaining=len(panel)-i
        projection=cost*remaining+45
        guard(projection)
        p=x['id']
        q=puzzles[p]
        pair=starts[p]
        procs={}
        t=elapsed()
        row=dict(id=p,start=t,projected=t+projection,arms=[])
        job['rounds'].append(row)
        save()
        try:
            for arm in (0,1):
                guard(150)
                tag=p+'_'+str(arm)
                src=ROOT/(tag+'.txt')
                src.write_text(as_input(q,pair[arm][0]))
                cmd=[str(ROOT/'walk'),str(x['gpu']^arm),str(x['seed']),'120',str(OUT/tag)]
                with src.open() as f,(OUT/(tag+'.log')).open('w') as log:
                    row['arms'].append(dict(tag=tag,cmd=cmd,start=elapsed()))
                    procs[arm]=subprocess.Popen(cmd,stdin=f,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            while procs:
                guard(10)
                if elapsed()-t>145:
                    raise TimeoutError(p+' child')
                for arm in list(procs):
                    rc=procs[arm].poll()
                    if rc is None:
                        continue
                    procs.pop(arm)
                    row['arms'][arm].update(end=elapsed(),rc=rc)
                    if rc!=0:
                        raise RuntimeError(p+' solver exit '+str(arm))
                if procs:
                    time.sleep(.1)
            for arm,r in enumerate(row['arms']):
                guard(15)
                stats=inspect(OUT,r['tag'],x,q,pair,arm)
                r['stats']=stats
                wins+=stats['saved']>0
                signal+=arm==1 and stats['novel_outside_pair']>0
                print(r['tag'],stats['calls'],stats['complete'],stats['novel_outside_pair'],stats['saved'],flush=True)
        finally:
            for child in procs.values():
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
            row['elapsed']=elapsed()-t
            save()
        cost=max(cost,row['elapsed']+6)
        row['forecast']=elapsed()+cost*(remaining-1)+45
        if i==2:
            job['gate']=dict(novel_siblings=signal,wins=wins,expand=signal>=2 or wins>0)
            if not job['gate']['expand']:
                job['status']='stopped_at_gate'
                return
            job['status']='extended'
        save()
    job['status']='complete'


try:
    main()
except Exception as e:
    job.update(failed_at=job['status'],status='failed',reason=str(e)[:350])
    raise
finally:
    save()
