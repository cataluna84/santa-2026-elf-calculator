import ctypes
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard
import policy
from guard import launch_ready, prime, spawn, watch, within
from lease import claim, exclusive, pin, transition
from monitor import CARD, MODEL, activity, device, optional, owned
from policy import (CLOCK, UNITS, assemble, canonical, check_setup, child_time, digest, keys,
                    heartbeat, now, pressure, priority, source_hash, terminate_group, timeout, writer)


def refuses(call, *args):
    try:
        call(*args)
    except (OSError, RuntimeError, AssertionError):
        return
    raise AssertionError('missing refusal')


def fixture_parent(cpu, channel):
    priority()
    assert os.sched_getaffinity(0)=={cpu} and os.environ['OMP_NUM_THREADS']=='1'
    assert len(os.listdir('/proc/self/task'))==1
    os.set_inheritable(channel, False)
    child = spawn(['/usr/bin/sleep', '3'], {}, cpu, ())
    pid = str(child.pid).encode('ascii')
    os._exit(0 if os.write(channel, pid)==len(pid) else 1)


def clocks(mono, wall=None):
    return dict(mono=mono, wall=mono if wall is None else wall)


class Script:
    pid = 'inert'
    returncode = None

    def __init__(self, endpoint, start_rx, end_rx):
        self.tick = clocks(0.)
        self.queue = [(start_rx, [1, 0., 0., 'probe', []])]
        if endpoint is not None:
            self.queue.extend([(end_rx, [-1, endpoint['mono'], endpoint['wall']]), (end_rx, None)])
        self.stop = {}
        self.receipts = []
        self.events = []

    def now(self):
        return self.tick.copy()

    def submit(self, fn, *args):
        self.pending = fn, args
        return self

    def done(self):
        return False

    def result(self):
        fn, args = self.pending
        return fn(*args)

    def shutdown(self, cancel_futures):
        assert cancel_futures

    def select(self, readers, writers, errors, delay):
        assert readers==[self] and not writers and not errors and delay>=0
        if self.queue:
            return readers, [], []
        self.tick = clocks(.080)
        return [], [], []

    def recv(self, size):
        self.tick, packet = self.queue.pop(0)
        if packet is None:
            self.returncode = 0
            return b''
        raw = canonical(packet)
        assert len(raw)<=size
        return raw

    def poll(self):
        return self.returncode

    def killpg(self, group, sig):
        assert group==self.pid
        if sig==0:
            assert self.returncode is not None
            raise ProcessLookupError
        assert sig==signal.SIGKILL and self.returncode is None
        assert self.stop['decision']==self.stop['signal_request']==self.tick
        self.tick = {k:v+.001 for k,v in self.tick.items()}

    def wait(self, timeout):
        assert timeout==3 and self.stop['signal_return']==self.tick
        self.tick = {k:v+.125 for k,v in self.tick.items()}
        self.returncode = -signal.SIGKILL
        return self.returncode

    def log(self, event, **details):
        if event in ('terminated', 'watch-fault'):
            assert self.stop['absent']==self.tick
            self.events.append((event, details))


def injected(out):
    def quiet(_):
        return None, dict(total=8192, free=6500, watts=40, load=30, memory=5)

    results = {}
    def case(name, expected, endpoint, *, start_rx=None, end_rx=None, probe=True):
        script = Script(endpoint, start_rx or clocks(0.), end_rx or endpoint)
        with (patch.object(guard, 'select', script), patch.object(guard, 'now', script.now),
              patch.object(guard, 'ThreadPoolExecutor', lambda **_:script),
              patch.object(guard, 'CLOCK', lambda: script.tick['mono']),
              patch.object(policy, 'now', script.now), patch.object(policy.os, 'killpg', script.killpg)):
            try:
                flight = watch(out, script, script, clocks(0.), clocks(0.), 25, 25, probe,
                               None, script.log, gpu=quiet, allocation=lambda *_:(False, 0),
                               optional=lambda *_:{'gap': True}, trace=script)
            except TimeoutError as error:
                assert expected!='accepted'
                stop = script.stop
                assert stop['serial']==1 and stop['status']==script.returncode==-signal.SIGKILL
                assert stop['reason']==expected and stop['decision']==script.receipts[0]['decision']
                assert stop['signal_return']==stop['wait_begin']
                assert stop['wait_return']==stop['absent']=={k:v+.125 for k,v in stop['wait_begin'].items()}
                assert stop['decision']!=stop['wait_return']
                terminated, failure = script.events
                assert terminated==('terminated', dict(serial=1, in_flight=True))
                assert failure[0]=='watch-fault' and failure[1]['stop']==stop
                if expected in ('readiness', 'hard-endpoint'):
                    assert error.args==('synchronized operation', -1)
                else:
                    assert error.args==('in-flight operation', 1)
            else:
                assert expected=='accepted' and flight.count==1 and not script.events
                assert flight.started is flight.operation is None and flight.worst==endpoint['mono']
                assert not terminate_group(script, script.stop) and script.stop['status']==0
        record, = script.receipts
        assert record['reason']==expected and record['start_rx']==(start_rx or clocks(0.))
        if expected=='expired-start':
            assert script.queue[0][1]==[-1, .002, .002] and record['decision']==start_rx
            assert record['end'] is record['end_rx'] is None
        elif expected=='missing-end':
            assert record['end'] is record['end_rx'] is None and record['decision']==clocks(.080)
        else:
            assert record['end']==endpoint and record['end_rx']==record['decision']==(end_rx or endpoint)
        results[name] = record['reason']

    assert guard.READY==policy.READY==.040 and guard.HARD==policy.HARD==.080
    with patch.object(guard, 'READY', .010):
        case('historical', 'readiness', clocks(.010756377))
    case('prospective', 'accepted', clocks(.010756377))
    case('boundary', 'accepted', clocks(.040))
    case('above', 'readiness', clocks(.040000001))
    case('queued', 'expired-start', clocks(.002), start_rx=clocks(.081), end_rx=clocks(.081))
    case('missing', 'missing-end', None)
    case('late-mono', 'late-end', clocks(.002), end_rx=clocks(.081, .003))
    case('late-wall', 'late-end', clocks(.002), end_rx=clocks(.003, .081))
    case('hard-mono', 'hard-endpoint', clocks(.081, .003))
    case('hard-wall', 'hard-endpoint', clocks(.003, .081))
    case('nonprobe', 'accepted', clocks(.050), probe=False)
    return results


def inert_children(out):
    cpu = next(iter(os.sched_getaffinity(0)))
    overdue = dict(mono=CLOCK()-4.25, wall=time.time()-4.25)
    writer(out/'guard', overdue)
    stage = dict(start=overdue['mono'], begin=overdue['mono'], name='allowed', finished=False)
    writer(out/'stage', stage)
    check_setup(stage, CLOCK())
    refuses(heartbeat, out/'guard', 4, overdue)
    assert json.loads((out/'guard').read_bytes())==overdue
    quiet = dict(mono=1, wall=1)
    fresh = dict(mono=3, wall=3)
    launch_ready(quiet, fresh, dict(mono=4, wall=4), 30, 30)
    refuses(launch_ready, quiet, fresh, dict(mono=4, wall=7.01), 30, 30)
    refuses(launch_ready, quiet, fresh, dict(mono=7.01, wall=4), 30, 30)
    refuses(launch_ready, quiet, dict(mono=12, wall=12), dict(mono=13, wall=13), 30, 30)
    def stall(*args):
        raise AssertionError('unexpected late query')

    reader, sender = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with reader, sender:
        child = spawn(['/usr/bin/sleep', '20'], {}, cpu, ())
        try:
            try:
                watch(out, child, reader, now(), overdue, CLOCK()+25, time.time()+25, False, None,
                      lambda *a, **kw: None, gpu=stall, allocation=stall, optional=stall)
            except TimeoutError as loss:
                assert loss.args==('stale guard',)
            else:
                raise AssertionError('missed stale setup guard')
            assert child.returncode==-signal.SIGKILL
        finally:
            terminate_group(child)
    (out/'guard').unlink()
    (out/'stage').unlink()
    pre = dict(mono=CLOCK()-8, wall=time.time()-8)
    fifth = dict(mono=pre['mono']+3, wall=pre['wall']+3)
    try:
        prime(out, pre, fifth, CLOCK()+25, time.time()+25, None, None, stall, gpu=stall)
    except TimeoutError as loss:
        assert loss.args==('stale preflight',)
    else:
        raise AssertionError('stale first publication')
    assert not (out/'guard').exists()

    def quiet_card(_):
        return None, dict(total=8192, free=6500, watts=40, load=30, memory=5)
    previous = prime(out, pre, now(), CLOCK()+25, time.time()+25, None, None,
                     lambda *a, **kw: None, gpu=quiet_card)
    assert json.loads((out/'guard').read_bytes())==previous
    (out/'active').touch()
    def high(_):
        watts = 40 if (out/'observed').exists() else 110
        return None, dict(total=8192, free=6500, watts=watts, load=30, memory=5)

    def held(*args):
        assert (out/'pause').exists()
        present = not (out/'observed').exists()
        return present, 200 if present else 0

    reader, sender = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with reader, sender:
        child = spawn(['/usr/bin/sleep', '20'], {}, cpu, ())
        try:
            try:
                watch(out, child, reader, now(), previous, CLOCK()+25, time.time()+25, False, None,
                      lambda *a, **kw: None, gpu=high, allocation=held, optional=stall)
            except RuntimeError as loss:
                assert loss.args==('missing worker context',)
                assert (out/'observed').exists() and (out/'pause').exists()
            else:
                raise AssertionError('missed pressure')
            assert child.returncode==-signal.SIGKILL
        finally:
            terminate_group(child)
    (out/'pause').unlink()
    (out/'observed').unlink()
    (out/'active').unlink()
    previous = heartbeat(out/'guard', 4)

    def hot(_):
        return None, dict(total=8192, free=6500, watts=155, load=30, memory=5)

    aborts = []
    def after_kill(event, **kw):
        if event=='abort':
            aborts.append(child.returncode)

    reader, sender = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with reader, sender:
        child = spawn(['/usr/bin/sleep', '20'], {}, cpu, ())
        try:
            try:
                watch(out, child, reader, now(), previous, CLOCK()+25, time.time()+25, False,
                      None, after_kill, gpu=hot, allocation=stall, optional=stall)
            except RuntimeError as loss:
                assert loss.args==('resource limit',)
            else:
                raise AssertionError('missed hard stop')
            assert aborts==[-signal.SIGKILL]
        finally:
            terminate_group(child)

    reader, sender = socket.socketpair(type=socket.SOCK_SEQPACKET)
    logs = []
    def log(event, **kw):
        logs.append((event, kw))

    def stalled(*args):
        time.sleep(.65)
        raise RuntimeError('slow telemetry')

    with reader, sender:
        child = spawn(['/usr/bin/sleep', '20'], {}, cpu, ())
        try:
            assert os.getpgid(child.pid)==child.pid
            launch = now()
            sender.sendall(canonical([1, launch['mono'], launch['wall']]))
            try:
                watch(out, child, reader, launch, previous, CLOCK()+25, time.time()+25, False,
                      None, log, gpu=stalled, allocation=stalled, optional=stalled)
            except TimeoutError as loss:
                assert loss.args==('in-flight operation', 1)
            else:
                raise AssertionError('missed stuck work')
            assert ('terminated', dict(serial=1, in_flight=True)) in logs
            assert child.returncode==-signal.SIGKILL
        finally:
            terminate_group(child)

    # The actual worker receives PDEATHSIG in spawn. Adopt the inert grandchild
    # so a missing death signal cannot be mistaken for successful cleanup.
    assert not ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    # The sampler has used threads. Only the fresh interpreter may perform
    # the production pre-exec step for the disposable grandchild.
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, 'rb') as channel:
        with os.fdopen(write_fd, 'wb'):
            helper = subprocess.run(
                [sys.executable, '-IBu', str(Path(__file__).resolve()),
                 '--fixture-parent', str(cpu), str(write_fd)],
                env=dict(PATH='/usr/bin:/bin', OMP_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL, close_fds=True, pass_fds=(write_fd,))
        assert helper.returncode==0
        message = channel.read(64)
    assert message.isdigit() and int(message)>1
    pid = int(message)
    result = os.waitpid(pid, 0)
    assert result[0]==pid and os.waitstatus_to_exitcode(result[1])==-signal.SIGKILL


def controls(out, fake):
    f = out/'card'
    f.write_bytes(digest(fake.encode()).encode())
    f.chmod(0o400)
    assert pin(f)==digest(fake.encode())
    f.chmod(0o600)
    refuses(pin, f)
    f.write_bytes(b'a'*64+b'\n')
    f.chmod(0o400)
    refuses(pin, f)
    alias = out/'alias'
    alias.symlink_to(f)
    refuses(pin, alias)
    root = out/'lease'
    with exclusive(root) as lock:
        def contender():
            with exclusive(root):
                pass
        refuses(contender)
        claim(lock, '1'*64, {'phase': 'rows_02_03'})
    with exclusive(root) as lock:
        refuses(claim, lock, '1'*64, {'phase': 'rows_02_06'})
    prior = dict(phase='pilot', manifest='2'*64, joint_dev=False)
    assert not transition(prior, 'rows_02_06', '2'*64)
    refuses(transition, prior, 'rows_02_06', '3'*64)
    refuses(transition, dict(prior, phase='rows_02_06'), 'rows_07_30', '4'*64)
    refuses(within, dict(mono=1, wall=11), 10, 11)
    refuses(within, dict(mono=10, wall=1), 10, 11)
    inert_children(out)


def main():
    priority()
    name, signature = sys.argv[1:]
    assert source_hash() == signature
    path = Path(name)
    assert path.is_absolute() and not path.exists()
    started = CLOCK()
    timeout(0, 0, 100, 100, 11.999)
    for args in [(0, 0, 100, 100, 12), (95, 0, 100, 100, 0),
                 (0, 95, 100, 100, 0), (15, 0, 100, 100, 0, 3)]:
        refuses(timeout, *args)
    child_time(91, 100, 4)
    refuses(child_time, 92, 100, 0)
    refuses(child_time, 90, 100, 4.001)
    state = dict(start=0., begin=5., finished=False, name='synthetic')
    check_setup(state, 10.999)
    refuses(check_setup, state, 11.)
    refuses(check_setup, dict(state, begin=None), 30.)
    normal = [8192, 6000, 60, 40, 5, 0]
    for kind, idx, v, expected in (
            ('pre', 1, 4549, (True, False)), ('pre', 1, 4550, (False, False)),
            ('during', 1, 3275, (True, False)), ('during', 1, 2559, (True, True)),
            ('during', 2, 110, (True, False)), ('during', 2, 155, (True, True)),
            ('during', 3, 68, (True, False)), ('during', 4, 65, (True, False)),
            ('during', 5, 1600, (True, False)), ('during', 5, 2049, (True, True))):
        sample = normal.copy()
        sample[idx] = v
        assert pressure(kind, *sample)==expected
    refuses(pressure, 'pre', 0, *normal[1:])
    fake = 'GPU-00000000-0000-0000-0000-000000000000'
    assert CARD
    fields = ['0', CARD, MODEL, fake, 'Disabled', 8192, 1200, 6992, 93, 42, 35, 3]
    approved = digest(fake.encode())
    assert device(fields, approved)[0]==fake
    for missing in ('N/A', '', 'nan', 'inf'):
        sample = fields.copy()
        sample[8] = missing
        _, metrics = device(sample, approved)
        assert metrics['temperature'] is None and metrics['temperature_gap'] and metrics['watts']==42
    for k in (5, 6, 7, 9, 10, 11):
        sample = fields.copy()
        sample[k] = 'N/A'
        refuses(device, sample, approved)
    other = fields.copy()
    other[3] = fake[:-1]+'a'
    refuses(device, other, approved)
    for k in range(5):
        wrong = fields.copy()
        wrong[k] = '?'
        refuses(device, wrong, approved)
    records = [['unknown'], ['?', '25', '?'], [fake, '73', '220']]
    assert owned(records, 73, fake)==(True, 220)
    refuses(owned, [[fake, '73', '?']], 73, fake)
    refuses(owned, [['73', '220']], 73, fake)
    refuses(owned, [['73', '220']], 73, fake, lambda: [['73']])
    assert owned([['25', '220']], 73, fake, lambda: [['25']])==(False, 0)
    assert owned([['25', '220'], [fake, '73', '15']], 73, fake)==(True, 15)
    refuses(owned, [['N/A']], 73, fake)
    refuses(owned, [['N/A']], 73, fake, lambda: [['N/A']])
    assert owned([['?', '25', '?']], 73, fake)==(False, 0)
    assert owned([['N/A']], 73, fake, lambda: [['25']])==(False, 0)
    xml = b'<r><gpu><processes><p><type>G</type></p><p><type>C+G</type></p><p><type>C</type></p><p/></processes></gpu></r>'
    unavailable = b'<r><gpu><processes>N/A</processes></gpu></r>'
    assert optional(None, reader=lambda *a, **kw: unavailable)['gap']
    counts = activity(xml, None)
    assert all(counts[k]==1 for k in ('graphics', 'mixed', 'compute', 'unknown'))
    assert optional(None, reader=lambda *a, **kw: b'broken')['gap']
    assert optional(None, reader=lambda *a, **kw: xml)['compute']==1
    assert len(keys('pilot'))==8 and len(keys('rows_02_06'))==30 and len(keys('rows_07_30'))==144
    with tempfile.TemporaryDirectory() as tmp:
        cases = injected(Path(tmp))
        controls(Path(tmp), fake)
    result = dict(complete=True, phase='inert', source=signature, seconds=CLOCK()-started,
                  injected=cases, readiness_s=policy.READY, operation_s=policy.HARD,
                  child_reaped=True, parent_death=True, stale_guard=True, stuck_work=True,
                  lease=True, device_used=False, units={n: len(assemble(n)) for n in UNITS})
    with path.open('xb') as f:
        f.write(canonical(result))
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(dict(receipt=digest(path.read_bytes()), **result)))


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--fixture-parent':
        fixture_parent(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
