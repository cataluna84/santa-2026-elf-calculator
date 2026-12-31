"""No compiler, device library, solver or verifier execution.

Run pinned to one CPU, initially at nice 14 only to check refusal.
Pass a read-only runtime, the puzzle-only directory and the expected CSV SHA-256.
"""

import ast
import ctypes as C
import datetime
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tempfile
import time


def forbid(event, args):
    if event == 'ctypes.dlopen' and args[0] is not None:
        raise RuntimeError('library load during static checks')


sys.addaudithook(forbid)
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import policy as p


def rejects(error, fn, *args):
    try:
        fn(*args)
    except error:
        return
    raise RuntimeError('did not reject', fn.__name__)


if len(sys.argv) == 3 and sys.argv[2] == 'reject':
    rejects(RuntimeError, p.priority)
    print('rejected')
    sys.exit(0)


def priorities():
    if not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError('start with -IBu')
    if len(os.sched_getaffinity(0)) != 1 or os.getpriority(os.PRIO_PROCESS, 0) != 14:
        raise RuntimeError('pin one CPU and start at nice 14')
    rejects(RuntimeError, p.priority)
    os.nice(1)
    p.priority()
    assert os.getpriority(os.PRIO_PROCESS, 0) == 15
    for flags in ('-Bu', '-IBuO'):
        cmd = [sys.executable, flags, str(Path(__file__).resolve()), str(root), 'reject']
        output = subprocess.check_output(cmd, cwd=root, env={}, timeout=3)
        assert output == b'rejected\n'


def boundaries():
    for dt in (11.999, 12., 12.154496):
        args = dt, dt, 100, 200, p.age({'mono': 0, 'wall': 0}, dt, dt, 0)
        if dt < 12:
            p.timeout(*args)
        else:
            rejects(TimeoutError, p.timeout, *args)
    p.timeout(94.999, 194.999, 100, 200, 0)
    for args in [(95, 0, 100, 200, 0), (0, 195, 100, 200, 0),
                 (12, 0, 100, 200, 0, 0), (12, 0, 100, 200, p.age(None, 12, 0, 0))]:
        rejects(TimeoutError, p.timeout, *args)
    p.child_time(91.999, 100, 4)
    rejects(TimeoutError, p.child_time, 92, 100, 0)
    rejects(TimeoutError, p.child_time, 0, 100, 4.001)
    rejects(RuntimeError, p.age, {'mono': 10, 'wall': 11}, 10, 10, 0)
    rejects(RuntimeError, p.age, {'mono': 11, 'wall': 10}, 10, 10, 0)
    assert p.age({'mono': 0, 'wall': 10}, 12, 10, 0) == 12
    assert p.age({'mono': 10, 'wall': 0}, 10, 12, 0) == 12
    fake = dict(finished=False, start=0, begin=0, name='inflight')
    p.check_setup(fake, 5.999)
    rejects(TimeoutError, p.check_setup, fake, 6)
    fake['begin'] = None
    p.check_setup(fake, 29.999)
    rejects(TimeoutError, p.check_setup, fake, 30)

    def pressure(phase='during', free=6000, temp=88, power=90, gpu=0, mem=0, job=0, other=0):
        return p.pressure(phase, 8192, free, temp, power, gpu, mem, job, other)

    assert pressure(free=3276, temp=94, power=109, gpu=67, mem=64, job=1599) == (False, False)
    assert pressure('pre', 4550) == (False, False)
    for args in [dict(phase='pre', free=4549), dict(free=3275), dict(power=110),
                 dict(gpu=68), dict(mem=65), dict(job=1600), dict(job=2048), dict(other=1)]:
        assert pressure(**args) == (True, False)
    for args in [dict(free=2559), dict(power=155), dict(job=2049)]:
        assert pressure(**args) == (True, True)
    rejects(RuntimeError, pressure, 'during', 6000, float('nan'))


def progress(tmp):
    ok = tmp/'success'
    ok.mkdir()
    p.stamp(ok/'guard')
    trial = p.Setup(ok, p.CLOCK()+100)
    worker = ok/'worker'
    assert not worker.exists()
    trial.step('fake', lambda: 0)
    beat = worker.read_bytes()
    trial.finish()
    assert beat == worker.read_bytes()
    events = [json.loads(x) for x in (ok/'setup.jsonl').read_text().splitlines()]
    assert [(e['event'], e['seq']) for e in events] == [('begin', 1), ('end', 1), ('ready', 1)]
    assert events[1]['mono'] <= json.loads(beat)['mono'] <= events[2]['mono']

    blocked = tmp/'blocked'
    blocked.mkdir()
    trial = p.Setup(blocked, p.CLOCK()+100)
    trial.begin('first', 1)
    rejects(RuntimeError, trial.begin, 'overlap', 1)
    trial.stream.close()
    assert not (blocked/'worker').exists()

    cmd = """import signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import policy
signal.alarm(4)
s = policy.Setup(Path.cwd(), time.monotonic()+100)
s.begin('stuck', 0)
print('ready')
signal.pause()
Path('control').touch()
"""
    proc = subprocess.Popen([sys.executable, '-IBu', '-c', cmd, str(root)], cwd=tmp, env={},
                            start_new_session=True, stdout=subprocess.PIPE)
    try:
        assert select.select([proc.stdout], [], [], 2)[0] and proc.stdout.readline() == b'ready\n'
        stage = json.loads((tmp/'stage').read_bytes())
        rejects(TimeoutError, p.check_setup, stage, stage['begin']+6)
        assert p.terminate_group(proc)
    finally:
        p.terminate_group(proc)
        proc.stdout.close()
    assert proc.returncode == -signal.SIGKILL and not p.terminate_group(proc)
    rejects(ProcessLookupError, os.killpg, proc.pid, 0)
    assert not (tmp/'worker').exists() and not (tmp/'control').exists()
    return dict(completions=1, begin_only_beats=0, dummy_status=proc.returncode,
                group_absent=True, controls_started=0)


def layout():
    import driver as d

    U, W, I = d.Q, d.W, d.I

    class State(C.Structure):
        _fields_ = [('values_mask', U*49), ('tags_todo_unmet', W*50), ('prices_meta', I*53)]

    class Trace(C.Structure):
        _fields_ = [('code', W*4), ('meta', I*2)]

    class Choice(C.Structure):
        _fields_ = [('state', State), ('trace', Trace), ('rank', I)]

    class Tape(C.Structure):
        _fields_ = [('state', State), ('back_id', W*(384+1024)), ('graph', I*(432*5+49)),
                    ('values', U*432)]

    class Work(C.Structure):
        _fields_ = [('beam', State*128), ('choices', Choice*2048),
                    ('hist', Trace*(320*64)), ('tapes', Tape*8)]

    assert (C.sizeof(U), C.sizeof(W), C.sizeof(I), C.sizeof(d.P)) == (8, 4, 4, 8)
    assert (C.sizeof(d.Input), C.sizeof(d.Answer), C.sizeof(d.Output)) == (664, 1552, 25040)
    assert (d.Input.regs.offset, d.Output.answers.offset) == (648, 208)
    assert (C.sizeof(State), C.sizeof(Choice), C.sizeof(Trace)) == (808, 840, 24)
    assert Work.hist.offset == d.HISTORY and C.sizeof(Work) <= 8*d.MiB
    assert d.H*36+16 <= 2*d.MiB and len(d.COUNTS) == 24
    assert d.Q_RAW*6+d.H*7 <= 1048576 and d.STEPS == 384
    return dict(input=C.sizeof(d.Input), output=C.sizeof(d.Output), state=C.sizeof(State),
                choice=C.sizeof(Choice), trace=C.sizeof(Trace), work=C.sizeof(Work),
                tape=C.sizeof(Tape), history_offset=Work.hist.offset, index=d.H*36+16)


def interfaces():
    parsed = {f: ast.parse((root/f).read_bytes(), f) for f in p.FILES if f.endswith('.py')}
    names = set()
    assert len(p.UNITS) == 6
    for unit, expected in p.UNITS.items():
        raw = p.assemble(unit).decode()
        assert tuple(re.findall(r'^K\((\w+)\)\{', raw, re.M)) == expected
        assert 'Input* p,Index* g,Work* w,Result* out,W seed,int joint,int round,int base,int end' in raw
        assert raw.count('{') == raw.count('}') and raw.count('(') == raw.count(')')
        names.update(expected)
    driver = (root/'driver.py').read_text()
    assert '(C.sizeof(Input), 2*MiB, 8*MiB, C.sizeof(Output))' in driver
    assert '[ptr for ptr, _ in self.buffers]+[W(seed), I(joint), I(rnd), I(j), I(end)]' in driver
    calls = {n.args[0].value for n in ast.walk(parsed['driver.py'])
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == 'launch'}
    assert names == calls and len(names) == 11
    pilot, rest = p.keys('pilot'), p.keys('remaining')
    assert len(pilot) == 20 and len(rest) == 126
    assert len({tuple(k) for k in pilot+rest}) == 146
    assert [k for k in pilot+rest if k[-1]] == [
        ['case_01', 104729, 'independent', True], ['case_01', 104729, 'joint', True]]
    assert pilot[2] == ['case_01', 130363, 'joint', False]
    assert rest[0] == ['case_04', 104729, 'joint', False]
    return sorted(names)


priorities()
boundaries()
with tempfile.TemporaryDirectory(dir=root.parent) as directory:
    watchdog = progress(Path(directory))
signature = p.source_hash()
data = p.settings()
folder = Path(sys.argv[2])
rows = p.input_pack(folder, sys.argv[3])
assert len(rows) == 24
report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              python=sys.version, priority=os.getpriority(os.PRIO_PROCESS, 0),
              affinity=sorted(os.sched_getaffinity(0)), rejected=['nice14', '-O', 'nonisolated'],
              watchdog=watchdog, checked=['dual-clock', 'missing', 'future', 'setup', 'pressure',
                                          'monitor-loss', 'deadlines', 'cleanup', 'schema', 'hashes'],
              age_seconds=[11.999, 12, 12.154496], setup_seconds=[5.999, 6, 29.999, 30],
              layout=layout(), kernels=interfaces(), source=signature,
              input_count=len(rows), manifest=sys.argv[3], settings=p.digest(data),
              frozen=json.loads(data),
              files={f: p.digest((root/f).read_bytes()) for f in p.FILES})
print(p.canonical(report).decode())
