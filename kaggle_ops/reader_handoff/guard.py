import ctypes
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
CARD = '00000000:01:00.0'
ID = 'NVIDIA GeForce RTX 2070'
clock = time.monotonic
started = clock()
hard = started+1800
out = Path(sys.argv[1])
inputs = [Path(path) for path in sys.argv[2:]]
assert out.is_absolute() and len(inputs) == 3 and all(path.is_absolute() and path.is_file() for path in inputs)
assert not out.resolve().is_relative_to(BASE.parents[1])
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) >= 2
parent = os.getpid()
os.sched_setaffinity(0, {cpus[-2]})
assert os.getpriority(os.PRIO_PROCESS, 0) >= 15 and len(os.sched_getaffinity(0)) == 1
out.mkdir(mode=0o700)
fp = (out/'guard.jsonl').open('x', buffering=1)
fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
identity = None
history = []


def log(event, **details):
    print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          elapsed=round(clock()-started, 4), event=event, **details)), file=fp)


def smi(fields):
    data = subprocess.check_output(['nvidia-smi', '-i', CARD, '--query-'+fields,
                                    '--format=csv,noheader,nounits'], text=True, timeout=1.5)
    return [list(map(str.strip, row.split(','))) for row in data.splitlines() if row.strip()]


def sample(phase, pid=None):
    global identity
    row, = smi('gpu=index,pci.bus_id,name,uuid,display_active,memory.total,memory.free,'
               'temperature.gpu,power.draw,utilization.gpu,utilization.memory')
    assert row[:3] == ['0', CARD, ID] and row[4] == 'Disabled'
    if identity is None:
        identity = row[3]
        assert identity.startswith('GPU-') and len(identity) == 40
        log('device', index=0, bus=CARD, model=ID, uuid_sha256=hashlib.sha256(identity.encode()).hexdigest(),
            display=False)
    assert row[3] == identity
    total, free, temp, watts, load, memory = map(float, row[5:])
    assert total == 8192 and 0 <= load <= 100 and 0 <= memory <= 100 and 0 < free <= total
    assert temp == temp and 0 < watts < 1000
    apps = smi('compute-apps=gpu_uuid,pid,used_memory')
    assert all(card == identity and float(mib) >= 0 for card, _, mib in apps)
    job = sum(float(mib) for _, task, mib in apps if str(pid) == task)
    present = any(str(pid) == task for _, task, _ in apps)
    high = load >= 68 or memory >= 65 or watts >= 110 or free < (4550 if phase == 'pre' else 3276) or job >= 1600
    stop = watts >= 155 or free < 2560 or job > 2048
    values = dict(free=free, temp=temp, watts=watts, load=load, mem_util=memory,
                  job=job, present=present, other_apps=len(apps)-int(present), pause=high, stop=stop)
    history.append(values)
    log(phase, **values)
    if stop:
        raise RuntimeError('hard pressure stop')
    if phase == 'post' and present:
        raise RuntimeError('GPU not released')
    return high, present


def child_guard():
    os.sched_setaffinity(0, {cpus[-1]})
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        os._exit(126)


def usage(which):
    r = resource.getrusage(which)
    return dict(user_s=r.ru_utime, system_s=r.ru_stime, max_rss_KiB=r.ru_maxrss)


def run():
    child = None
    ok = 0
    pre = clock()
    try:
        while ok < 5:
            high, _ = sample('pre')
            ok = 0 if high else ok+1
            if clock()-pre >= 12:
                raise RuntimeError('preflight pressure')
            time.sleep(.55)
        (out/'guard').touch()
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=identity, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                           CUDA_CACHE_DISABLE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                           MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        child = subprocess.Popen([sys.executable, '-Bu', str(BASE/'handoff.py'), str(out), *map(str, inputs),
                                  str(hard)], cwd=BASE.parents[1], env=environment,
                                 preexec_fn=child_guard, start_new_session=True)
        launch = clock()
        paused = None
        pause = out/'pause'
        while child.poll() is None:
            high, present = sample('during', child.pid)
            if present:
                (out/'observed').touch()
            elif (out/'active').exists() and (out/'observed').exists():
                raise RuntimeError('device process disappeared')
            if high:
                pause.touch()
                if paused is None:
                    paused = clock()
                if clock()-paused >= 12:
                    raise RuntimeError('persistent pressure')
            else:
                pause.unlink(missing_ok=True)
                paused = None
            ref = out/'worker'
            age = time.time()-ref.stat().st_mtime if ref.exists() else clock()-launch
            if age >= 12 or clock() >= hard-10:
                raise TimeoutError('worker heartbeat or block deadline')
            (out/'guard').touch()
            time.sleep(.38)
        log('exit', status=child.returncode)
        if child.returncode:
            raise RuntimeError('trial failed', child.returncode)
        if not (out/'observed').exists():
            raise RuntimeError('no process sampling')
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=3)
            log('terminated')
        sample('post', child.pid if child else None)
        log('release', guard=usage(resource.RUSAGE_SELF), children=usage(resource.RUSAGE_CHILDREN),
            duration=clock()-started, max_job=max(v['job'] for v in history),
            min_free=min(v['free'] for v in history), max_power=max(v['watts'] for v in history),
            max_load=max(v['load'] for v in history), max_temp=max(v['temp'] for v in history),
            pauses=sum(v['pause'] for v in history))
        fp.close()


def terminate(sig, frame):
    raise InterruptedError('external signal', sig)


for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
    signal.signal(sig, terminate)
signal.alarm(1795)
run()
