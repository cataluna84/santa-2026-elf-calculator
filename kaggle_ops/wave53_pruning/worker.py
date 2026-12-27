"""Single-core host replay. Build, predicate gates and one ordered diagnostic only."""
import csv
import json
import hashlib
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from src.verifier import load_puzzles, verify_program

OUT = Path(os.environ["SANTA_OUTPUT_DIR"])
PUZ = Path(os.environ["SANTA_PUZZLES_CSV"])
BASE = 'cuda/regbeam_v6_4_gpu'
CFG = json.loads(Path('frozen.json').read_text())


def require(condition,why):
    if not condition:
        raise RuntimeError(why)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def save(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2))


def usage():
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def execute(cmd,timeout):
    start,cpu = time.monotonic(),usage()
    print('command:',*cmd,flush=True)
    p = subprocess.run(cmd,timeout=timeout)
    result = dict(wall=time.monotonic()-start,cpu=usage()-cpu,rc=p.returncode)
    print(result,flush=True)
    require(not p.returncode,'failed audit component')
    return result


def build():
    require(sha(PUZ)==CFG['puzzles_sha'] and sha('head.csv')==CFG['head_sha'],'input hash')
    for path,h in CFG['sources'].items():
        require(sha(path)==h,'changed: '+path)
    p=load_puzzles(PUZ)
    with open('head.csv') as f:
        rows=list(csv.DictReader(f))
    require([r['id'] for r in rows]==[q['id'] for q in CFG['panel']],'case order')
    for x,r in zip(CFG['panel'],rows):
        vr=verify_program(p[r['id']],r['program'])
        require(vr.valid and (vr.length,vr.peak_live_regs,vr.dead_non_target_ops)==(x['ops'],x['peak'],0)
                and hashlib.sha256(r['program'].encode()).hexdigest()==x['program_hash'],'reference mismatch')
        print("VERIFIED",r['id'],vr.length,vr.peak_live_regs)
    compiled=execute(['g++','-O2','-std=c++20','-DREGBEAM_CPU_HOST_TEST','-Wall','-Wextra',
                      '-fopenmp','-ffunction-sections','-fdata-sections','-Wl,--gc-sections',
                      '-Icpp/include','-Icpp/scheduler','-I'+BASE,'audit.cpp',
                      BASE+'/gpu_engine_cpu_stub.cpp','-lpthread','-o','audit'],145)
    sentinels=execute(['./audit','checks'],5)
    save('preflight.json',dict(core=sorted(os.sched_getaffinity(0)),build=compiled,
                               sentinels=sentinels,binary=sha('audit')))


def run():
    checks=json.loads((OUT/'preflight.json').read_text())
    require(sha('audit')==checks['binary'] and sorted(os.sched_getaffinity(0))==checks['core'],'build drift')
    results=dict(stop='incomplete',cases=[],core=checks['core'])
    deadline=None
    save('audit.json',results)
    for i,x in enumerate(CFG['panel']):
        pid=x['id']
        timeout=14.6 if deadline is None else min(14.6,deadline-time.monotonic())
        require(timeout>0,'wall budget')
        stat=execute(['./audit',str(PUZ),pid,str(x['seed']),str(OUT)],timeout)
        stat['id']=pid
        results['cases'].append(stat)
        save('audit.json',results)
        require(stat['cpu']<15 and sum(r['cpu'] for r in results['cases'])<60,'CPU cap')
        with (OUT/(pid+'_cuts.csv')).open() as f:
            cuts=list(csv.DictReader(f))
        with (OUT/(pid+'_layers.csv')).open() as f:
            layers=list(csv.DictReader(f))
        require([r['pct'] for r in cuts]==['35','50','65'],'missing cut')
        for c in cuts:
            a=[r for r in layers if r['pct']==c['pct']]
            eligible=int(c['eligible'])
            require([int(r['k']) for r in a]==list(range((int(c['M'])+1)*eligible)) and
                    all(int(r['finish'])==x['ops'] for r in a),'layer coverage')
        if i==0:
            # One file read per case, with headroom for partial peak checks and startup.
            projection=3*max(0.5,stat['wall'],stat['cpu'])
            budget=min(43.8,2*projection)
            require(projection*1.25<budget and stat['cpu']+1.25*projection<60,'pilot fit')
            results.update(projection=projection,timeout=budget)
            print('PILOT PASS',projection,budget)
            deadline=time.monotonic()+budget
    results['stop']='complete'
    save('audit.json',results)


if __name__=='__main__':
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    require(os.environ['SANTA_THREADS']=='1' and len(os.sched_getaffinity(0))==1,'affinity')
    {'build':build,'run':run}[sys.argv[1]]()
