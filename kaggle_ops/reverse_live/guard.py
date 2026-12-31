import ctypes
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from policy import (age, check_setup, digest, input_pack, keys, priority, settings,
                    source_hash, stamp, terminate_group, timeout, writer)
from occupancy import CARD, MODEL, Unverified, fingerprint, load, sample as checked_sample
clock = time.monotonic
started = clock()
priority()
out, pack = map(Path, sys.argv[1:3])
manifest_sha, phase, seconds, cutoff, signature, config = sys.argv[3:]
seconds = int(seconds)
assert phase in ('pilot', 'remaining')
assert 20 <= seconds <= (896 if phase == 'pilot' else 7200)
deadline = datetime.datetime.fromisoformat(cutoff)
assert deadline.tzinfo and time.time()+seconds+2 < deadline.timestamp()
hard = started+seconds
assert out.is_absolute() and pack.is_absolute() and pack.is_dir() and not pack.is_symlink()
assert not out.resolve().is_relative_to(BASE) and not out.resolve().is_relative_to(pack.resolve())
assert not pack.resolve().is_relative_to(BASE)
assert len(manifest_sha) == len(signature) == 64
assert signature == source_hash() and config == digest(settings())
anchor = Path(os.environ['SANTA_DESKTOP_COHORT'])
commitment = (BASE/'cohort.sha256').read_text().strip()
bound = load(anchor, commitment)
assert out.name == phase
if phase == 'remaining':
    prior = out.parent/'pilot'
    receipt = json.loads((prior/'release.json').read_bytes())
    pilot = (prior/'sealed.json').read_bytes()
    seal = json.loads(pilot)
    assert receipt['complete'] and receipt['sealed'] == digest(pilot)
    assert receipt['guard'] == digest((prior/'guard.jsonl').read_bytes())
    assert seal['complete'] and not seal['pilot_stop'] and seal['phase'] == 'pilot'
    assert seal['actual'] == seal['expected'] == keys('pilot')
    assert seal['manifest'] == manifest_sha and seal['source'] == signature
    assert seal['settings'] == config and seconds+receipt['duration'] <= 7200
input_pack(pack, manifest_sha)
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) >= 2
parent = os.getpid()
os.sched_setaffinity(0, {cpus[-2]})
assert os.getpriority(os.PRIO_PROCESS, 0) >= 15 and len(os.sched_getaffinity(0)) == 1
gate = (out.parent/('started-'+phase)).open('x')
locked = (BASE/'guard.py').open('rb')
fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
out.mkdir(mode=0o700)
fp = (out/'guard.jsonl').open('x', buffering=1)
fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
identity = None
history = []


def log(event, **details):
    print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          elapsed=round(clock()-started, 4), event=event, **details)), file=fp)


def sample(phase, worker=None):
    global identity
    try:
        if load(anchor, commitment) != bound:
            raise Unverified('cohort changed')
        device, _, values = checked_sample(phase, bound['salt'], bound, worker)
    except Unverified as exc:
        log('unverified', phase=phase, reason=str(exc))
        raise
    if identity is None:
        identity = device
        log('device', index=0, bus=CARD, model=MODEL, display=False, bound=True)
    assert device == identity
    high, stop, present = values['pause'], values['stop'], values['present']
    ref = out/'worker'
    beat = json.loads(ref.read_text()) if ref.exists() else None
    elapsed = age(beat, clock(), time.time(), 0) if beat else None
    values.update(heartbeat_age=elapsed, mono=clock())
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


def observe(out, launch, hard, cutoff, paused):
    stage = out/'stage'
    record = json.loads(stage.read_text()) if stage.exists() else None
    worker = out/'worker'
    progress = json.loads(worker.read_text()) if worker.exists() else None
    mono, wall = clock(), time.time()
    check_setup(record, mono)
    timeout(mono, wall, hard, cutoff, age(progress, mono, wall, launch), paused)


def run():
    log('start', phase=phase, seconds=seconds, cutoff=cutoff, source=signature, manifest=manifest_sha,
        settings=config, monotonic=started, host_nice=os.nice(0))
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
        stamp(out/'guard')
        environment = dict(PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES=identity, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                           CUDA_CACHE_DISABLE='1', CUDA_MODULE_LOADING='EAGER', OMP_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        if os.environ.get('SANTA_NVRTC'):
            environment['SANTA_NVRTC'] = os.environ['SANTA_NVRTC']
        child = subprocess.Popen([sys.executable, '-IBu', str(BASE/'run.py'), str(out), str(pack),
                                  manifest_sha, phase, str(hard)], cwd=BASE, env=environment,
                                 preexec_fn=child_guard, start_new_session=True)
        launch = clock()
        worker = (child.pid, fingerprint(bound['salt'], child.pid, True))
        paused = None
        pause = out/'pause'
        while child.poll() is None:
            observe(out, launch, hard, deadline.timestamp(), paused)
            high, present = sample('during', worker)
            if present and (out/'active').exists():
                (out/'observed').touch()
            elif not present and (out/'active').exists() and (out/'observed').exists():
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
            observe(out, launch, hard, deadline.timestamp(), paused)
            stamp(out/'guard')
            time.sleep(.38)
        log('exit', status=child.returncode)
        if child.returncode:
            raise RuntimeError('trial failed', child.returncode)
        assert signature == source_hash() and config == digest(settings())
        seal = json.loads((out/'sealed.json').read_bytes())
        assert seal['complete'] and seal['phase'] == phase and seal['manifest'] == manifest_sha
        assert seal['source'] == signature and seal['settings'] == config
        assert seal['expected'] == seal['actual'] == keys(phase)
        if not (out/'observed').exists():
            raise RuntimeError('no process sampling')
    finally:
        if terminate_group(child):
            log('terminated')
        sample('post', (child.pid, None) if child else None)
        log('release', guard=usage(resource.RUSAGE_SELF), children=usage(resource.RUSAGE_CHILDREN),
            duration=clock()-started, max_job=max(v['job'] for v in history),
            min_free=min(v['free'] for v in history), max_power=max(v['watts'] for v in history),
            max_load=max(v['load'] for v in history), max_temp=max(v['temp'] for v in history),
            max_memory_util=max(v['mem_util'] for v in history), monotonic=clock(),
            pauses=sum(v['pause'] for v in history))
        fp.close()
    assert clock() < hard and time.time() < deadline.timestamp()
    writer(out/'release.json', dict(complete=True, phase=phase, duration=clock()-started,
                                    exit=child.returncode, sealed=digest((out/'sealed.json').read_bytes()),
                                    guard=digest((out/'guard.jsonl').read_bytes())))


def terminate(sig, frame):
    raise InterruptedError('external signal', sig)


for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
    signal.signal(sig, terminate)
signal.alarm(max(1,int(hard-clock())-1))
run()
