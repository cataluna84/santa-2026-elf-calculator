import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parent
CLOCK = time.monotonic
VERIFIER = '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'
SEEDS = (104729, 130363, 155921)
ARMS = ('independent', 'joint')
FLAGS = ('--gpu-architecture=sm_75', '--std=c++17', '--minimal', '--Ofast-compile=max')
UNITS = {
    'index': ('forge', 'catalog'),
    'propose': ('expand',),
    'select': ('begin', 'select_live'),
    'settle': ('extract', 'settle'),
    'merge': ('unroll', 'repack'),
    'controls': ('plant', 'boundary'),
}
HEADERS = ('common.h', 'arithmetic.h', 'live.h', 'split.h')
FILES = sorted([*HEADERS, *(k+'.cu' for k in UNITS), 'guard.py', 'policy.py', 'driver.py',
                'run.py', 'verifier.py', 'occupancy.py', 'cohort.sha256'])


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(item):
    return json.dumps(item, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def settings():
    units = {k: dict(size=len(assemble(k)), sha256=digest(assemble(k)), kernels=names)
             for k, names in UNITS.items()}
    return canonical(dict(source=source_hash(), units=units, flags=FLAGS, arms=ARMS, seeds=SEEDS,
                          pilot=[0, 1, 2], aa=[0, 0], arm_parity='ordinal+seed_index',
                          states=64, slots=32, rounds=320, writes_per_offer=4, probes=16,
                          index_slots=131072, index_capacity=32768, index_bound=1015808,
                          tapes=8, orders=2, tape_writes=384, completion_chunks=[25, 16],
                          widths=[48, 32, 64], launch_cap=32768, rest=[12, .004],
                          sync_limit=.08, setup_limit=[6, 30], heartbeat_limit=12))


def keys(phase):
    expected = []
    for i in (range(3) if phase == 'pilot' else range(3, 24)):
        name = f'case_{i+1:02}'
        for j, seed in enumerate(SEEDS):
            for k in (0, 1):
                expected.append([name, seed, ARMS[(i+j+k)%2], False])
        if not i:
            expected.extend([[name, SEEDS[0], arm, True] for arm in ARMS])
    return expected


def assemble(name):
    count = 2 if name in ('index', 'merge') else 4 if name in ('propose', 'settle') else 3
    data = b''.join((ROOT/f).read_bytes() for f in (*HEADERS[:count], name+'.cu'))
    if not 0 < len(data) <= 8192 or len(UNITS[name]) > 2 or b'#include' in data:
        raise ValueError('unsupported unit', name)
    return data


def source_hash():
    assert not ROOT.stat().st_mode & 0o222
    assert sorted(f.name for f in ROOT.iterdir()) == FILES
    assert all(not (ROOT/f).is_symlink() and not (ROOT/f).stat().st_mode & 0o222 for f in FILES)
    hashes = {f: digest((ROOT/f).read_bytes()) for f in FILES}
    assert hashes['verifier.py'] == VERIFIER
    return digest(''.join(hashes.values()).encode())


def input_pack(folder, checksum):
    f = folder/'puzzles.csv'
    if list(folder.iterdir()) != [f] or f.is_symlink() or f.stat().st_mode & 0o222:
        raise ValueError('expected a read-only puzzle-only pack')
    if digest(f.read_bytes()) != checksum:
        raise ValueError('wrong puzzle pack')
    with f.open(newline='', encoding='utf-8') as stream:
        data = csv.DictReader(stream, strict=True)
        if data.fieldnames != 'id starting_values targets value_limit registers'.split():
            raise ValueError('unsupported header')
        rows = list(data)
    if [r['id'] for r in rows] != [f'case_{i:02}' for i in range(1, 25)]:
        raise ValueError('wrong order or count')
    result = []
    for r in rows:
        if None in r or None in r.values():
            raise ValueError('invalid columns')
        s, t = (json.loads(r[k]) for k in ('starting_values', 'targets'))
        m, n = int(r['value_limit']), int(r['registers'])
        if not (0 < m < 1 << 64 and type(s) is list and type(t) is list
                and 0 < len(s) <= n <= 48 and t
                and all(type(x) is int and 0 < x <= m for x in s+t)
                and len(set(t)) <= 32):
            raise ValueError('unsupported input', r['id'])
        result.append((r['id'], tuple(s), tuple(dict.fromkeys(t)), m, n))
    return result


def priority():
    if not __debug__ or not sys.flags.isolated or os.getpriority(os.PRIO_PROCESS, 0) < 15:
        raise RuntimeError('requires isolated low-priority interpreter and assertions')


def writer(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(canonical(value))
    tmp.replace(path)


def stamp(path):
    writer(path, dict(mono=CLOCK(), wall=time.time()))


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


def pressure(phase, total, free, temp, watts, load, memory, job, other):
    if not (all(math.isfinite(v) for v in (total, free, temp, watts, load, memory, job))
            and total == 8192 and 0 < free <= total and 0 <= load <= 100
            and 0 <= memory <= 100 and 0 < watts < 1000 and job >= 0 and other >= 0):
        raise RuntimeError('lost telemetry')
    pause = (load >= 68 or memory >= 65 or watts >= 110 or job >= 1600 or other > 0
             or free < (4550 if phase == 'pre' else 3276))
    return pause, watts >= 155 or free < 2560 or job > 2048


def check_setup(record, mono):
    if record is None or record['finished']:
        return
    if mono-record['start'] >= 30 or mono < record['start']:
        raise TimeoutError('setup window')
    if record['begin'] is not None:
        if mono-record['begin'] >= 6 or mono < record['begin']:
            raise TimeoutError('setup call', record['name'])


def terminate_group(child):
    if child and child.poll() is None:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=3)
        return True
    return False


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
        while True:
            check_setup(self.record, CLOCK())
            guard = json.loads((self.out/'guard').read_text())
            child_time(CLOCK(), self.hard, age(guard, CLOCK(), time.time(), 0))
            if not (self.out/'pause').exists():
                return
            time.sleep(.1)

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
        result = fn(*args)
        end = CLOCK()
        self.marker('end', seconds=end-self.record['begin'], status=result if status else 'returned',
                    bytes=size, unit=name.split(':')[0] if ':' in name else '')
        check_setup(self.record, end)
        if status and result:
            raise RuntimeError(name, result)
        self.record['begin'] = None
        writer(self.path, self.record)
        stamp(self.out/'worker')
        self.before()
        return result

    def finish(self):
        self.before()
        assert self.record['begin'] is None
        self.record['finished'] = True
        self.marker('ready')
        writer(self.path, self.record)
        self.stream.close()
