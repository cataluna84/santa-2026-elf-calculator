import os, subprocess, json, sys, time
from pathlib import Path

start=float(os.environ['W56_START'])
ROOT=Path(os.environ['SANTA_WORK_DIR'])
OUT=Path(os.environ['SANTA_OUTPUT_DIR'])
CSV=Path(os.environ['SANTA_PUZZLES_CSV'])
sys.path.insert(0,str(ROOT))
from src.verifier import load_puzzles
from verify56 import inputs, sha, encode, graph


def elapsed():
    return time.monotonic()-start


job=dict(status='startup',start=float(os.environ['W56_UTC']),expiry=int(os.environ['W56_EXPIRY']))


def save(state):
    job.update(status=state,elapsed=elapsed())
    (OUT/'pilot.json').write_text(json.dumps(job,indent=2)+'\n')


def main():
    assert __debug__ and job['start']<job['expiry'] and elapsed()<60
    save('check')
    d=json.loads((ROOT/'panel.json').read_text())
    assert sha(CSV)==d['puzzles'] and all(sha(ROOT/k)==v for k,v in d['files'].items())
    puzzles=load_puzzles(CSV)
    pairs=inputs(puzzles,d['panel'],ROOT/'warm.csv')
    job['parents']=2*len(pairs)
    data=encode(puzzles,pairs)
    save('build')
    t=elapsed()
    assert t<90
    with (OUT/'build.log').open('w') as log:
        subprocess.run('g++ -std=c++20 -O3 -Wall -Icpp/scheduler mix.cpp -o mix'.split(),cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,timeout=90,check=True)
    job.update(build_sec=elapsed()-t,binary_sha=sha(ROOT/'mix'))
    save('screen')
    sec=int(min(900,990-elapsed()))
    assert sec>=800
    with (OUT/'trace.log').open('w') as log:
        subprocess.run([str(ROOT/'mix'),str(OUT),str(sec)],cwd=ROOT,input=data,text=True,
                       stdout=log,stderr=subprocess.STDOUT,timeout=sec+3,check=True)
    save('verify')
    job['candidates']={}
    for f in OUT.glob('scored_*.raw'):
        pid=f.stem.rsplit('_',1)[0]
        _,prog=f.read_text().splitlines()
        g,v=graph(puzzles[pid],prog)
        assert v.length<len(pairs[pid][0])
        job['candidates'][f.name]=dict(length=len(g),peak=v.peak_live_regs,sha=sha(f))
    assert elapsed()<1020
    save('complete')


main()
