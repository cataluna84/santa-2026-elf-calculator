import datetime
import bounds
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
VERIFIER = BASE.parents[1]/'src'/'verifier.py'
VERIFIER_HASH = '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'
CLOCK = time.monotonic
FLAGS = ('--gpu-architecture=sm_75', '--std=c++17', '--minimal', '--Ofast-compile=max')
UNITS = dict(trace=('trace', 'groups'), bank=('bank', 'catalog'), probe=('probe', 'expand'),
             canonical=('intern', 'options'), price=('halves', 'price'), order=('layout', 'emit'))
FILES = ['PLAN.md', 'audit.py', 'layout.cuh', 'catalog.cuh', 'driver.py', 'policy.py', 'guard.py', 'monitor.py',
         'diagnostics.py', 'bounds.py',
         'fixtures.py', 'run.py', 'check_guard.py', 'lease.py', 'evidence.py', *(n+'.cu' for n in UNITS)]
HARD, READY, MIN_REST, PACE = .080, .040, .004, 12
PROBE_OPERATIONS = 2176
ARMS, OPS = 'SJ', '+*-/'
MODEL = 'NVIDIA GeForce RTX 2070'
SEEDS = (104729, 130363, 155921)
OUTPUT_BYTES = 8192
STATE_BYTES = 262144
CAT_BYTES = 4194304
PAGE = 65536
LIMITS = {'trace': 384, 'groups': 64, 'bank': 256, 'catalog': 8192, 'probe': 4096,
          'expand': 42, 'intern': 168, 'options': 48, 'halves': 1024, 'price': 4096,
          'layout': 552, 'emit': 4}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(item):
    return json.dumps(item, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def assemble(unit):
    names = ['layout.cuh']
    if unit in ('bank', 'probe'):
        names.append('catalog.cuh')
    raw = b''.join((BASE/name).read_bytes() for name in [*names, unit+'.cu'])
    assert len(raw) <= 8192 and raw.count(b'ENTRY(') == 3 and b'#include' not in raw
    return raw


def source_hash():
    pins = {n: digest((BASE/n).read_bytes()) for n in FILES}
    pins['src/verifier.py'] = digest(VERIFIER.read_bytes())
    assert pins['src/verifier.py'] == VERIFIER_HASH
    return digest(''.join(f'{pins[n]}  {n}\n' for n in sorted(pins)).encode())


def phases(phase):
    if phase == 'probe':
        return []
    if phase == 'pilot':
        return [0]
    name, low, high = phase.split('_')
    lo, hi = int(low), int(high)
    assert phase == f'rows_{lo:02}_{hi:02}' and name == 'rows'
    assert 2 <= lo <= hi <= 6 or 7 <= lo <= hi <= 30
    return list(range(lo-1, hi))


def keys(phase):
    seq = []
    for i in phases(phase):
        name = f'case_{i+1:02}'
        for j, seed in enumerate(SEEDS):
            for arm in (ARMS if (i+j)%2 == 0 else ARMS[::-1]):
                seq.append([name, seed, arm, False])
        if i == 0:
            seq.extend([name, SEEDS[0], arm, True] for arm in ARMS)
    return seq


def pack_hash(folder):
    assert folder.is_absolute() and not folder.is_symlink() and folder.resolve()==folder
    assert {p.name for p in folder.iterdir()} == {'parents.csv', 'puzzles.csv'}
    assert all(p.is_file() and not p.is_symlink() for p in folder.iterdir())
    pins = {n: digest((folder/n).read_bytes()) for n in ('puzzles.csv', 'parents.csv')}
    return digest(canonical(pins))


def settings(phase):
    return dict(phase=phase, flags=FLAGS, expected=keys(phase), units=UNITS,
                native={n: digest(assemble(n)) for n in UNITS}, pages=LIMITS, copy=PAGE,
                packets=2, slots=4, operation_s=HARD, readiness_s=READY, pace=[MIN_REST, PACE],
                probe_operations=PROBE_OPERATIONS,
                sources=source_hash(), verifier=VERIFIER_HASH)

def priority():
    if not __debug__ or not sys.flags.isolated or os.getpriority(os.PRIO_PROCESS, 0) < 15:
        raise RuntimeError('requires isolated low-priority interpreter and assertions')


def writer(path, value):
    tmp = path.with_suffix('.tmp')
    if path.name in ('sealed.json', 'release.json') or path.name.endswith('.audit.json'):
        with tmp.open('xb') as handle:
            handle.write(canonical(value))
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
        directory = os.open(path.parent, os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    else:
        tmp.write_bytes(canonical(value))
        tmp.replace(path)


def frozen_hash(path):
    with path.open('rb') as handle:
        os.fsync(handle.fileno())
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def now():
    return dict(mono=CLOCK(), wall=time.time())


def heartbeat(path, seconds, prior=None):
    saved = json.loads(path.read_bytes()) if path.is_file() else None
    if prior is not None and saved != prior:
        raise RuntimeError('heartbeat replaced')
    tick = now()
    if saved is not None:
        elapsed = age(saved, **tick, default=0)
        if elapsed>seconds or (seconds==12 and elapsed>=12):
            raise TimeoutError('stale heartbeat')
    writer(path, tick)
    return tick


def dispatch_ready(out, hard, origin):
    if (out/'pause').exists():
        raise TimeoutError('dispatch paused after start')
    heartbeat_at = json.loads((out/'guard').read_bytes())
    tick = now()
    child_time(tick['mono'], hard, age(heartbeat_at, **tick, default=0))
    if tick['wall'] >= float(os.environ['SANTA_WALL_END'])-8:
        raise TimeoutError('late native call')
    if age(origin, **tick, default=0) >= HARD:
        raise TimeoutError('expired start')
    bounds.check('worker', int(HARD*10**9))


def wait_guard(out, hard, setup=None):
    while True:
        bounds.check('worker')
        if setup is not None:
            check_setup(setup, CLOCK())
        guard = json.loads((out/'guard').read_bytes())
        child_time(CLOCK(), hard, age(guard, CLOCK(), time.time(), 0))
        if time.time() >= float(os.environ['SANTA_WALL_END'])-8:
            raise TimeoutError('worker UTC cutoff')
        if not (out/'pause').exists():
            return
        time.sleep(.1)


def age(value, mono, wall, default):
    if value is None:
        return mono-default
    dt, dw = mono-value['mono'], wall-value['wall']
    if not math.isfinite(dt+dw) or min(dt, dw) < 0:
        raise RuntimeError('clock reversal')
    return max(dt, dw)


def timeout(mono, wall, hard, cutoff, seconds, paused=None):
    if seconds >= 12 or mono >= hard-5 or wall >= cutoff-5:
        raise TimeoutError('worker heartbeat or deadline')
    if paused is not None and mono-paused >= 12:
        raise TimeoutError('pressure persisted')


def child_time(mono, hard, guard_age):
    if mono >= hard-8 or guard_age > 4:
        raise TimeoutError('worker cutoff or stale guard')


def pressure(phase, total, free, watts, load, memory, job):
    if total != 8192 or not (0 <= free <= total and 0 <= job <= total
                             and 0 <= watts < 1000 and 0 <= load <= 100 and 0 <= memory <= 100):
        raise RuntimeError('invalid mandatory telemetry')
    return (watts >= 110 or load >= 68 or memory >= 65 or job >= 1600
            or free < (4550 if phase == 'pre' else 3276),
            watts >= 155 or free < 2560 or job > 2048)

def check_setup(record, mono):
    if record is None or record['finished']:
        return
    if mono-record['start'] >= 30 or mono < record['start']:
        raise TimeoutError('setup window')
    if record['begin'] is not None:
        if mono-record['begin'] >= 6 or mono < record['begin']:
            raise TimeoutError('setup call', record['name'])


def ensure_gone(child):
    if child.poll() is None:
        raise RuntimeError('worker still running')
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        return
    raise RuntimeError('worker group remains')


def stop_stamp(trace):
    try:
        return now()
    except Exception:
        trace['clock_loss'] = True
        return None


def terminate_group(child, trace=None):
    if child is None:
        return False
    killed = False
    status = child.poll()
    if status is None:
        try:
            if trace is not None:
                trace['signal_request'] = stop_stamp(trace)
            os.killpg(child.pid, signal.SIGKILL)
            killed = True
            if trace is not None:
                trace['signal_return'] = stop_stamp(trace)
        except ProcessLookupError:
            if trace is not None:
                trace['signal_missing'] = stop_stamp(trace)
        if trace is not None:
            trace['wait_begin'] = stop_stamp(trace)
        status = child.wait(timeout=bounds.allowance('reap', 3))
        if trace is not None:
            trace['wait_return'] = stop_stamp(trace)
    elif trace is not None:
        trace.setdefault('exit_observed', stop_stamp(trace))
    if trace is not None:
        trace['status'] = status
    ensure_gone(child)
    if trace is not None:
        trace['absent'] = stop_stamp(trace)
    if trace is not None and trace.get('clock_loss'):
        raise RuntimeError('lost cleanup clock')
    return killed


class Setup:
    def __init__(self, out, hard):
        self.out, self.hard = out, hard
        self.stream = (out/'setup.jsonl').open('x', buffering=1)
        self.path = out/'stage'
        self.record = dict(start=CLOCK(), seq=0, name='', begin=None, finished=False)
        writer(self.path, self.record)

    def marker(self, event, **details):
        print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              mono=CLOCK(), event=event, **self.record, **details)), file=self.stream)

    def before(self):
        wait_guard(self.out, self.hard, self.record)

    def begin(self, name, size):
        r = self.record
        if r['begin'] is not None or r['finished']:
            raise RuntimeError('overlapping setup calls')
        r.update(begin=CLOCK(), name=name, seq=r['seq']+1)
        writer(self.path, r)
        self.marker('begin', bytes=size, unit=name.split(':')[0] if ':' in name else '')

    def step(self, name, fn, *args, status=True, size=0):
        self.before()
        self.begin(name, size)
        self.before()
        bounds.check('worker', 6*10**9)
        result = fn(*args)
        end = CLOCK()
        self.marker('end', seconds=end-self.record['begin'], status=result if status else 'returned',
                    bytes=size, unit=name.split(':')[0] if ':' in name else '')
        check_setup(self.record, end)
        if status and result:
            raise RuntimeError(name, result)
        self.record['begin'] = None
        writer(self.path, self.record)
        heartbeat(self.out/'worker', 12)
        self.before()
        return result

    def finish(self):
        self.before()
        assert self.record['begin'] is None
        self.record['finished'] = True
        self.marker('ready')
        writer(self.path, self.record)
        self.stream.close()
