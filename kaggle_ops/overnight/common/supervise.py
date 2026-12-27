import ctypes as c
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
UNTIL = float(os.environ.get('SANTA_DEADLINE', '0'))
WALL = {
    'wave55_rtx': 3600, 'wave55_rtx_joint': 2700,
    'wave55_rtx_triple': 1800, 'wave55_rtx_delete': 1800,
    'wave55_rtx_direction': 2700, 'wave61_pressure': 2700,
}[BASE.name]
BEGIN = BASE / 'first-start'
PY = sys.executable


def emit(event, **values):
    print(json.dumps(dict(event=event, t=time.time(), **values)), flush=True)


def smi(query):
    rows = subprocess.check_output(['nvidia-smi', '--query-' + query,
                                    '--format=csv,noheader,nounits'],
                                   timeout=2, text=True).strip().splitlines()
    return [list(map(str.strip, row.split(','))) for row in rows]


def check(pid, pending):
    row, = smi('gpu=index,name,temperature.gpu,utilization.gpu,utilization.memory,power.draw,memory.free')
    if row[:2] != ['0', os.environ['SANTA_DEVICE_NAME']]:
        raise RuntimeError('Wrong display device')
    temp, util, mem, power, free = map(float, row[2:])
    ours = sum(float(mib) for p, mib in smi('compute-apps=pid,used_memory') if p == str(pid))
    stop = temp >= 78 or free < 2560 or ours > 2048 or power >= 155
    high = (temp >= 67 or util >= 68 or mem >= 65 or power >= 110 or
            free < (4550 if pending else 3276))
    emit('telemetry', temp=temp, util=util, memory_util=mem, power=power,
         free=free, process_MiB=ours, pause=high, stop=stop)
    if stop:
        raise RuntimeError('Hard resource stop')
    return high


def run():
    assert os.getpriority(os.PRIO_PROCESS, 0) >= 12 and len(os.sched_getaffinity(0)) == 1
    now = time.time()
    if now + 140 > UNTIL:
        raise RuntimeError('No safe launch window')
    if not BEGIN.exists():
        with BEGIN.open('x') as f:
            f.write(str(now))
    margin = 25 if BASE.name in {'wave55_rtx_direction', 'wave61_pressure'} else 10
    absolute = min(UNTIL - 10, float(BEGIN.read_text()) + WALL - margin)
    if now + 120 > absolute:
        raise RuntimeError('Experiment expired')
    signal.setitimer(signal.ITIMER_REAL, absolute - now + 5)
    out = BASE / sys.argv[1]
    phases = {
        'wave55_rtx_direction': {'control2', 'gate', 'screen'},
        'wave61_pressure': {'control', 'gate', 'order', 'screen'},
        'wave55_rtx_joint': {'control01', 'screen01', 'screen02', 'screen03'},
    }
    if out.parent != BASE or out.name not in phases.get(BASE.name, {'control01', 'screen01'}):
        raise ValueError('Unknown phase')
    out.mkdir()
    emit('started', start=now, wall_cut=absolute, out=out.name)
    for _ in range(3):
        if check(None, True):
            raise RuntimeError('Preflight desktop contention')
        time.sleep(0.65)
    # In addition to the group timeout and the child's own deadline, kill
    # the worker if the watchdog itself is unexpectedly terminated.
    def prevent_orphan():
        if c.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
            os._exit(126)
    parent = os.getpid()
    initial = 28 if out.name in {'control', 'control2'} else (95 if margin == 25 else 100)
    deadline = min(now + initial, absolute)
    pause = out / 'pause'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_CACHE_DISABLE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    child = subprocess.Popen([PY, '-Bu', str(BASE / 'search.py'), str(out),
                              str(absolute)], preexec_fn=prevent_orphan, env=env)
    blocked = 0
    hard = time.monotonic() + max(0, absolute-time.time())
    try:
        while child.poll() is None:
            if time.time() > deadline or time.monotonic() > hard:
                raise RuntimeError('Guard timeout')
            if (out / 'deadline').exists():
                deadline = min(absolute, float((out / 'deadline').read_text()))
            high = check(child.pid, False)
            blocked = blocked + 1 if high else 0
            if blocked >= 5:
                raise RuntimeError('Sustained contention')
            if high:
                pause.touch()
            else:
                pause.unlink(missing_ok=True)
            (out / 'heartbeat').touch()
            try:
                child.wait(timeout=1.25)
            except subprocess.TimeoutExpired:
                pass
        if child.returncode:
            raise RuntimeError(f'Worker exit {child.returncode}')
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
        emit('stopped', code=child.returncode, seconds=time.time() - now,
             since_start=time.time() - float(BEGIN.read_text()))
    check(None, False)


if __name__ == '__main__':
    run()
