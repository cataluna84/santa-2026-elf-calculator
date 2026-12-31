import ctypes
import datetime
import json
import os
import resource
import select
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds
import monitor
from diagnostics import ProbeTrace
from lease import command_hash, authorize, check_lock, exclusive, pin, shared_directory
from policy import (BASE, CLOCK, HARD, PROBE_OPERATIONS, READY, age, canonical, check_setup, digest, frozen_hash,
                    heartbeat, keys, now, pack_hash, phases, priority, settings, source_hash,
                    terminate_group, timeout, writer)


def usage(who):
    r = resource.getrusage(who)
    return dict(user_s=r.ru_utime, system_s=r.ru_stime, max_rss_KiB=r.ru_maxrss)


def spawn(args, env, cpu, descriptors):
    parent = os.getpid()

    def isolate():
        bounds.check("worker")
        os.sched_setaffinity(0, {cpu})
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid()!=parent:
            os._exit(126)

    bounds.check('worker')
    return subprocess.Popen(args, env=env, cwd=BASE, start_new_session=True,
                            preexec_fn=isolate, pass_fds=descriptors)


def observe(out, launch, hard, cutoff, paused, previous):
    bounds.check('work')
    stage = out/'stage'
    if stage.is_file():
        check_setup(json.loads(stage.read_bytes()), CLOCK())
    path = out/'worker'
    beat = json.loads(path.read_bytes()) if path.is_file() else launch
    tick = now()
    if age(previous, **tick, default=0)>4:
        raise TimeoutError('stale guard')
    timeout(tick['mono'], tick['wall'], hard, cutoff, age(beat, **tick, default=0))
    if paused and age(paused, **tick, default=0)>=12:
        raise TimeoutError('pressure persisted')


class Flight:
    def __init__(self, link, probe, trace=None):
        self.link = link
        self.operation = None
        self.started = None
        self.limit = READY if probe else HARD
        self.count = 0
        self.worst = 0.
        self.trace = trace
        self.current = None
        self.stop = trace.stop if trace is not None else {}

    def fault(self, reason, tick):
        if 'decision' not in self.stop:
            self.stop.update(reason=reason, decision=tick, serial=self.count+1)
            if self.current is not None:
                self.current.update(reason=reason, decision=tick)

    def remaining(self, tick, reason):
        left = HARD-age(self.started, **tick, default=0)
        if left<=0:
            self.fault(reason, tick)
            raise TimeoutError('in-flight operation', self.count+1)
        return left

    def wait(self, delay):
        if self.link is None:
            time.sleep(delay)
            return
        if self.started:
            delay = min(delay, self.remaining(now(), 'before-select'))
        if not select.select([self.link], [], [], delay)[0]:
            if self.started:
                self.remaining(now(), 'missing-end')
            return
        if self.started:
            self.remaining(now(), 'before-receive')
        packet = self.link.recv(512)
        received = now()
        if not packet:
            if self.started:
                self.fault('unfinished', received)
                raise RuntimeError('unfinished operation')
            self.link = None
            return
        serial, mono, wall, *what = json.loads(packet)
        if self.started is None:
            assert serial==self.count+1
            self.started = dict(mono=mono, wall=wall)
            self.operation = what
            self.current = dict(serial=serial, operation=what, start=self.started, start_rx=received,
                                end=None, end_rx=None, decision=None, reason=None)
            if self.trace is not None:
                assert serial<=PROBE_OPERATIONS
                self.trace.receipts.append(self.current)
            # An END may already be queued. It cannot restore expired supervision.
            self.remaining(received, 'expired-start')
            self.remaining(now(), 'expired-start')
        else:
            assert serial==-(self.count+1)
            self.current.update(end=dict(mono=mono, wall=wall), end_rx=received)
            dt = mono-self.started['mono']
            if age(self.started, mono, wall, 0)>HARD:
                self.fault('hard-endpoint', now())
                raise TimeoutError('synchronized operation', serial)
            self.remaining(received, 'late-end')
            decision = now()
            self.remaining(decision, 'late-end')
            if dt>self.limit:
                self.fault('readiness', decision)
                raise TimeoutError('synchronized operation', serial)
            self.current.update(reason='accepted', decision=decision)
            self.count += 1
            self.worst = max(self.worst, dt)
            self.started = self.operation = self.current = None


def watch(out, child, link, launch, previous, hard, cutoff, probe, fingerprint, log,
          gpu=monitor.gpu, allocation=monitor.allocation, optional=monitor.optional, trace=None):
    flight = Flight(link, probe, trace)
    paused = pending = activity = data = None
    inspect_at = check_at = extras_at = 0.
    pool = ThreadPoolExecutor(max_workers=2)

    def apply(reading, final):
        nonlocal paused, previous
        if reading['stop']:
            flight.fault('resource-limit', now())
            terminated = terminate_group(child, flight.stop)
            log('abort', terminated=terminated, **reading)
            raise RuntimeError('resource limit')
        if reading['pause'] and paused is None:
            paused = now()
            (out/'pause').touch()
            log('pause', **reading)
        if final:
            observe(out, launch, hard, cutoff, paused, previous)
            previous = heartbeat(out/'guard', 4, previous)
        if final and paused and not reading['pause']:
            observe(out, launch, hard, cutoff, paused, previous)
            elapsed = age(paused, **now(), default=0)
            if elapsed>=12:
                raise TimeoutError('pressure persisted')
            (out/'pause').unlink()
            log('resume', pause_s=elapsed)
            paused = None

    try:
        while child.poll() is None:
            bounds.check('work')
            if CLOCK()>=check_at:
                observe(out, launch, hard, cutoff, paused, previous)
                check_at = CLOCK()+.04
                if pending is None and CLOCK()>=inspect_at:
                    begin = CLOCK()
                    pending = pool.submit(gpu, fingerprint)
                if pending and pending.done():
                    if data is None:
                        identity, data = pending.result()
                        apply(monitor.decision('during', data), False)
                        pending = pool.submit(allocation, child.pid, identity)
                    else:
                        reading = monitor.decision('during', data, *pending.result())
                        active = (out/'active').exists()
                        if active and not reading['present'] and (out/'observed').exists():
                            raise RuntimeError('missing worker context')
                        apply(reading, not active or reading['present'])
                        if active and reading['present']:
                            (out/'observed').touch()
                        log('during', start_mono=begin, **reading)
                        pending = data = None
                        inspect_at = CLOCK()+.38
                        if activity is None and CLOCK()>=extras_at:
                            extras_at = CLOCK()+2
                            if paused:
                                log('activity', background={'gap': True})
                            else:
                                activity = pool.submit(optional, child.pid)
                if activity and activity.done():
                    log('activity', background=activity.result())
                    activity = None
            flight.wait(max(0., check_at-CLOCK()))
        flight.stop['exit_observed'] = now()
        if child.returncode!=0:
            raise RuntimeError('worker failure')
        observe(out, launch, hard, cutoff, paused, previous)
        while flight.link is not None:
            flight.wait(.04)
            observe(out, launch, hard, cutoff, paused, previous)
        if pending:
            last = pending.result(timeout=bounds.allowance('work', 3)) if bounds.receipt() else pending.result()
            reading = (monitor.decision('during', last[1]) if data is None
                       else monitor.decision('during', data, *last))
            apply(reading, False)
            log('last-query', **reading)
        if activity:
            extra = activity.result() if not bounds.receipt() or activity.done() else {'gap': True}
            log('activity', background=extra)
        observe(out, launch, hard, cutoff, paused, previous)
        return flight
    except BaseException as error:
        # Kill stuck work before waiting for any blocked telemetry futures.
        try:
            flight.fault(type(error).__name__, now())
        finally:
            if terminate_group(child, None if 'absent' in flight.stop else flight.stop):
                log('terminated', serial=flight.count+1, in_flight=bool(flight.started))
        log('watch-fault', kind=type(error).__name__, serial=flight.count+1,
            operation=flight.operation, started=flight.started, detection=now(),
            current=flight.current, stop=flight.stop)
        raise
    finally:
        failed = sys.exc_info()[0] is not None
        finish_pool(pool, [pending], failed)


def finish_pool(pool, tasks, failed):
    if not bounds.receipt():
        pool.shutdown(cancel_futures=True)
        return
    pool.shutdown(wait=False, cancel_futures=True)
    outstanding = [task for task in tasks if task is not None and not task.done()]
    if outstanding:
        try:
            _, pending = wait(outstanding, timeout=bounds.allowance('drain', 3))
            if pending:
                raise TimeoutError('telemetry did not drain')
        except Exception:
            if not failed:
                raise


def teardown(out, child, trace, fingerprint, log):
    # Never let a failed reap or post suppress the other attempts, including trace persistence.
    faults = []
    post = timing = None
    worker = child.pid if child else None
    try:
        record = trace.stop if trace is not None and 'absent' not in trace.stop else None
        if terminate_group(child, record):
            log('terminated')
    except BaseException as error:
        faults.append(('reap', type(error).__name__))
    try:
        begin = CLOCK()
        with monitor.final_queries():
            identity, data = monitor.gpu(fingerprint)
            present, job = monitor.allocation(worker, identity) if worker else (False, 0)
        post = monitor.decision('post', data, present, job)
        if post['stop'] or present or job:
            raise RuntimeError('resource or release failure')
    except BaseException as error:
        faults.append(('post', type(error).__name__))
    if trace is not None:
        try:
            timing = trace.persist(out)
        except BaseException as error:
            faults.append(('trace', type(error).__name__))
    if faults:
        log('post-failure', failures=faults, reading=post)
        raise RuntimeError('incomplete shutdown', faults)
    return worker, begin, post, timing


def within(tick, hard, cutoff):
    if tick['mono']>=hard or tick['wall']>=cutoff:
        raise TimeoutError('late release')


def launch_ready(pre, observed, launch, hard, cutoff):
    within(launch, hard-8, cutoff-8)
    if age(pre, **launch, default=0)>=12 or age(observed, **launch, default=0)>4:
        raise TimeoutError('stale preflight')


def prime(out, pre, observed, hard, cutoff, fingerprint, identity, log, gpu=monitor.gpu):
    sample = now()
    launch_ready(pre, observed, sample, hard, cutoff)
    card, latest = gpu(fingerprint)
    reading = monitor.decision('pre', latest)
    log('pre', start_mono=sample['mono'], recheck=True, **reading)
    if card!=identity or reading['stop'] or reading['pause']:
        raise RuntimeError('preflight changed')
    launch_ready(pre, observed, now(), hard, cutoff)
    # A delayed first publication must not manufacture a fresh observation.
    writer(out/'guard', sample)
    return sample


def run(fd, root, started):
    dest, phase, folder, manifest, source, duration, due, prerequisite, prior_sha = sys.argv[1:]
    out = Path(dest)
    seconds = int(duration)
    cutoff = datetime.datetime.fromisoformat(due)
    assert cutoff.tzinfo is not None
    assert cutoff.timestamp()<=datetime.datetime(2027, 1, 28, 21, 59, tzinfo=datetime.timezone.utc).timestamp()
    assert started['wall']+seconds+4<cutoff.timestamp()
    absolute = started['wall']+seconds
    assert 20<=seconds<=(90 if phase=='probe' else 1800)
    hard = started['mono']+seconds
    assert out.is_absolute() and out.name==phase and not out.exists() and not out.is_symlink()
    assert source==source_hash()
    fixed = canonical(settings(phase))
    cpus = sorted(os.sched_getaffinity(0))
    assert cpus==[6, 7]
    os.sched_setaffinity(0, {cpus[0]})
    joint_dev, command, approval = authorize(fd, out, seconds, Path(prerequisite), prior_sha,
                                              source, phase, manifest)
    bounds.check('launch')
    fingerprint = pin(Path(os.environ['SANTA_CARD_FILE']))
    if phase=='probe':
        assert folder==manifest=='-'
    else:
        assert pack_hash(Path(folder))==manifest
    out.mkdir(mode=0o700)
    (out/'settings.json').write_bytes(fixed)
    log_path = out/'guard.jsonl'
    fp = log_path.open('x', buffering=1)
    history = []

    def log(event, **kv):
        if 'watts' in kv:
            history.append(kv)
        print(json.dumps(dict(event=event, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              mono=CLOCK(), elapsed_s=CLOCK()-started['mono'], **kv)), file=fp)

    child = trace = failure = None
    log('start', phase=phase, seconds=seconds, cutoff=due, source=source, manifest=manifest,
        config=digest(fixed), previous=prior_sha, command=command, approval=approval,
        started=started, hard=hard, absolute=absolute, nice=os.nice(0), prior_dev=joint_dev, **bounds.receipt())
    try:
        quiet = 0
        pre = now()
        while quiet<5:
            bounds.check('worker')
            within(now(), hard-8, absolute-8)
            observed = now()
            identity, data = monitor.gpu(fingerprint)
            reading = monitor.decision('pre', data)
            log('pre', start_mono=observed['mono'], **reading)
            if reading['stop']:
                raise RuntimeError('preflight limit')
            if not quiet and not reading['pause']:
                log('activity', background=monitor.optional(None))
            quiet = 0 if reading['pause'] else quiet+1
            time.sleep(.55)
            if age(pre, **now(), default=0)>=12:
                raise TimeoutError('preflight pressure')
        reader, sender = socket.socketpair(type=socket.SOCK_SEQPACKET)
        with reader, sender:
            env = dict(PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES=identity, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       CUDA_CACHE_DISABLE='1', CUDA_MODULE_LOADING='EAGER', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                       SANTA_NVRTC=os.environ['SANTA_NVRTC'], SANTA_EXPECTED_PCI=monitor.CARD,
                       SANTA_WALL_END=str(absolute), SANTA_LINK=str(sender.fileno()))
            args = [sys.executable, '-IBu', str(BASE/'run.py'), dest, folder, phase, manifest,
                    str(hard), source, digest(fixed)]
            descriptors = (fd, sender.fileno())
            if phase=='probe':
                snapshot = bounds.receipt()
                env['SANTA_ENCLOSURE'] = json.dumps([snapshot['enclosure'], snapshot['inner_ns']])
                env['SANTA_CHILD_HASH'] = command
                descriptors += (bounds.FD,)
                trace = ProbeTrace()
                env['SANTA_TIMING_FD'] = str(trace.fd)
                descriptors += (trace.fd,)
            previous = prime(out, pre, observed, hard, absolute, fingerprint, identity, log)
            check_lock(root, fd)
            launch = now()
            launch_ready(pre, observed, launch, hard, absolute)
            child = spawn(args, env, cpus[1], descriptors)
            bounds.check('worker')
            sender.close()
            flight = watch(out, child, reader, launch, previous, hard, absolute,
                           phase=='probe', fingerprint, log, trace=trace)
        log('exit', status=child.returncode, operations=flight.count, max_s=flight.worst)
        if phase=='probe':
            assert flight.count==len(trace.receipts)==PROBE_OPERATIONS
        assert (out/'observed').is_file() and source_hash()==source
        sealed = (out/'sealed.json').read_bytes()
        info = json.loads(sealed)
        assert info['complete'] and info['source']==source and info['settings']==digest(fixed)
        assert info['phase']==phase and info['manifest']==manifest
        assert info['expected']==info['actual']==keys(phase)
        assert info['timing']['operations']==flight.count and info['timing']['max_s']==flight.worst
        assert digest((out/'settings.json').read_bytes())==digest(fixed)
        for name, h in info['files'].items():
            assert Path(name).name==name and digest((out/name).read_bytes())==h
        if phase!='probe' and phases(phase)[-1]<6:
            joint_dev |= bool(info['joint_wins'])
    except BaseException as error:
        failure = type(error).__name__
        raise
    finally:
        try:
            worker, begin, post, timing = teardown(out, child, trace, fingerprint, log)
        finally:
            if failure:
                log('failure', kind=failure)
        with monitor.final_queries(optional=True):
            extra = (monitor.optional(worker) if CLOCK()<hard-2 and time.time()<absolute-2
                     else {'gap': True})
        log('post', start_mono=begin, background=extra, **post)
        log('release', guard=usage(resource.RUSAGE_SELF), children=usage(resource.RUSAGE_CHILDREN),
            max_job=max(x['job'] for x in history), min_free=min(x['free'] for x in history),
            max_power=max(x['watts'] for x in history))
        fp.close()
    bounds.check('release')
    check_lock(root, fd)
    within(now(), hard, absolute)
    receipt = dict(phase=phase, complete=True, source=source, manifest=manifest, settings=digest(fixed),
                   exit=child.returncode, joint_dev=joint_dev, absent=not present, owned_MiB=job,
                   sealed=digest(sealed), guard=frozen_hash(log_path), previous=prior_sha,
                   command=command, approval=approval)
    if phase=='probe':
        receipt['timing'] = timing
    bounds.check('release')
    writer(out/'release.json', receipt)
    release = frozen_hash(out/'release.json')
    check_lock(root, fd)
    finished = now()
    within(finished, hard, absolute)
    bounds.check('release')
    print(json.dumps(dict(release=release, finished=finished, duration_s=age(started, **finished, default=0))))


def main():
    started = now()
    priority()
    if len(sys.argv)>2 and sys.argv[2]=='probe':
        assert len(sys.argv)==10 and sys.argv[3:5]==['-', '-'] and sys.argv[6]=='72'
        child_hash = command_hash(Path(sys.argv[1]), 72)
        bounds.bind(child_hash, sys.argv[5])
        bounds.check('launch')
    root = shared_directory()
    with exclusive(root) as fd:
        bounds.check('launch')
        run(fd, root, started)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print('guard stopped:', type(error).__name__, file=sys.stderr)
        sys.exit(1)
