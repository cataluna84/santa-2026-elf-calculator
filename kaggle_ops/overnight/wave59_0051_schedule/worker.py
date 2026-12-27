"""One offline CPU task. No inputs except the anonymized predecessor list."""
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

root = Path(os.environ['SANTA_WORK_DIR'])
queue_epoch = int(os.environ['SANTA_QUEUE_EPOCH'])
job = json.loads((root/'packet.json').read_text())
source = (root/'window.cpp').read_text()
input_hash = '72ebfec9bc51e0b2278f0b592cdd68116d08ce8b704a3284432bbc1e23f5ff22'
out = Path(os.environ['SANTA_OUTPUT_DIR'])
start = time.monotonic()
utc = time.time()
active = None


def elapsed():
    return time.monotonic()-start


def expired(*args):
    if active is not None and active.poll() is None:
        os.killpg(active.pid,signal.SIGKILL)
    raise TimeoutError('global deadline')


def run(cmd,seconds,folder,data=''):
    global active
    supervisor = os.getpid()

    def no_orphan():
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=supervisor:
            os._exit(126)

    remaining=min(seconds,180-elapsed())
    assert remaining>0
    active=subprocess.Popen(cmd,cwd=folder,start_new_session=True,preexec_fn=no_orphan,
                            text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        text,err=active.communicate(data,timeout=remaining)
        if active.returncode:
            print('failed child',active.returncode,err[:1800],flush=True)
            raise RuntimeError('child failure')
        return text
    finally:
        if active.poll() is None:
            os.killpg(active.pid,signal.SIGKILL)
            active.wait(timeout=2)
        active=None


def assign(rows,starts,cap):
    uses=Counter(k for pair in rows.values() for k in pair)
    live={-i-1:i for i in range(starts)}
    free=set(range(cap))-set(live.values())
    plan=[]
    demand={}
    for i,(a,b) in rows.items():
        x,y=live[a],live[b]
        for k in (a,b):
            uses[k]-=1
            if not uses[k]:
                free.add(live.pop(k))
        demand[i]=len(live)+1
        assert free
        dest=min(free)
        plan.append([i,x,y,dest])
        if uses[i]:
            live[i]=dest
            free.remove(dest)
    assert not live
    return plan,max(demand.values()),[i for i,v in demand.items() if v>48]


def main():
    assert __debug__ and out.is_dir() and not Path('/dev/nvidia0').exists()
    if not queue_epoch<=utc<queue_epoch+3600:
        (out/'expired.json').write_text(json.dumps(dict(utc=utc,epoch=queue_epoch)))
        return
    for sig in (signal.SIGALRM,signal.SIGTERM):
        signal.signal(sig,expired)
    signal.alarm(185)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    assert len(os.sched_getaffinity(0))==1
    for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[var]='1'
    assert hashlib.sha256(json.dumps(job,separators=(',',':')).encode()).hexdigest()==input_hash
    report=dict(arrived=utc,epoch=queue_epoch,packet=input_hash,source=hashlib.sha256(source.encode()).hexdigest(),
                threads=1,child_guard=180,alarm=185)
    original={i:r for i,r in enumerate(job['parents'],1)}
    assert original[1]==[-1,-1] and original[18]==original[139]==[-1,4]
    merged={i:[18 if a==139 else a for a in r] for i,r in original.items() if i!=139}
    assert [i for i,r in merged.items() if 18 in r]==[23,140]
    orig,raw,over=assign(original,2,48)
    fixed,peak,loss=assign(merged,2,49)
    assert (len(orig),raw,len(fixed),peak)==(259,48,258,49) and not over
    assert loss==[107,108,120,121,126,127,128]
    toy={1:(-1,-1),2:(1,-1),3:(-1,-1),4:(3,-1),5:(1,1)}
    assert assign(toy,1,3)[1]==3
    report['controls']=dict(unmerged=raw,fixed=peak,above=loss,toy_initial=3)
    data='258 106 129 48\n'+''.join(f'{z} {x} {y}\n' for z,(x,y) in merged.items())
    with tempfile.TemporaryDirectory() as temp:
        Path(temp,'window.cpp').write_text(source)
        now=elapsed()
        run(['g++','-std=c++20','-O3','-march=native','-Wall','-Wextra','window.cpp','-o','window'],50,temp)
        report['build_s']=elapsed()-now
        proof=json.loads(run(['./window'],103,temp,data))
    report.update(proof)
    assert not proof['impossible']['feasible'] and proof['toy']['feasible']
    perm=proof['toy']['order']
    assert sorted(perm)==list(toy) and perm!=list(toy)
    assert assign({i:toy[i] for i in perm},1,2)[1]==2
    result=proof['actual']
    assert result['scanned']==1<<24 and (result['enter'],result['exit'],result['carry'])==(47,48,35)
    if result['feasible']:
        order=result['order']
        assert sorted(order)==list(range(106,130))
        perm=[i for i in merged if i<106]+order+[i for i in merged if i>129]
        trace,peak,over=assign({i:merged[i] for i in perm},2,48)
        assert peak<=48 and not over and len(trace)==258
        (out/'assignment.json').write_text(json.dumps(trace))
        report['valid_allocation_peak']=peak
    else:
        assert not result['order']
    assert elapsed()<180
    report.update(elapsed=elapsed(),status='finished',children_released=active is None)
    (out/'evidence.json').write_text(json.dumps(report,indent=1))
    print('finished',result['feasible'],result['scanned'],elapsed(),flush=True)


if __name__=='__main__':
    main()
