"""Synthetic driver data and a disposable non-device child. Never query a GPU."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
from unittest.mock import patch
import uuid

sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parent)]
import occupancy as o
from policy import canonical, digest, priority

priority()
assert len(os.sched_getaffinity(0)) == 1


def deny_device(event, args):
    if event == 'subprocess.Popen' and args[0] != sys.executable:
        raise RuntimeError('unexpected subprocess')


sys.addaudithook(deny_device)
salt = '11'*32
device = 'GPU-'+str(uuid.UUID(int=1))
other = 'GPU-'+str(uuid.UUID(int=2))
row = ['0', o.CARD, o.MODEL, device, 'Disabled', '8192', '6000', '94', '25', '35', '12']
rejections = []


def refuse(label, fn, *args):
    try:
        fn(*args)
    except o.Unverified:
        rejections.append(label)
        return
    raise RuntimeError('accepted invalid fixture: '+label)


def data(entries, card=device):
    nodes = ''.join(f'<process_info><pid>{pid}</pid><type>{kind}</type>'
                    f'<used_memory>{size} MiB</used_memory></process_info>'
                    for pid, kind, size in entries)
    return (f'<nvidia_smi_log><gpu><uuid>{card}</uuid><pci><pci_bus_id>{o.CARD}</pci_bus_id>'
            f'</pci><processes>{nodes}</processes></gpu></nvidia_smi_log>').encode()


def sample(entries, expected=None, phase='pre', worker=None, ident=device, gpu=row,
           apps=None, xml=None):
    def csv(fields):
        if fields.startswith('gpu='):
            return [gpu]
        if apps is not None:
            return apps
        return [[device, str(pid), str(mib)] for pid, kind, mib in entries if kind != 'G']

    with patch.object(o, 'csv_rows', csv), patch.object(o, 'smi', return_value=(
            data(entries, ident) if xml is None else xml)):
        return o.sample(phase, salt, expected, worker, baseline=(expected is None))


def test():
    six = [(i, 'C+G', 20) for i in range(1, 7)]
    with patch.object(o, 'fingerprint', lambda salt, pid, worker=False: str(pid)):
        _, cohort, values = sample(six)
        assert values['other_apps'] == 6 and not values['pause'] and not values['stop']
        assert sample(list(reversed(six)), cohort)[1] == cohort
        assert sample([], None)[1]['count'] == 0
        refuse('seven', sample, six+[(7, 'C+G', 3)])
        refuse('new', sample, six[:-1]+[(7, 'C+G', 3)], cohort)
        refuse('missing', sample, six[:-1], cohort)
        refuse('changed-type', sample, six[:-1]+[(6, 'G', 3)], cohort)
        refuse('unknown', sample, [(1, 'N/A', 30)])
        refuse('compute', sample, [(1, 'C', 30)])
        refuse('duplicate', sample, [six[0], six[0]])
        refuse('allocation-lost', sample, [(1, 'C+G', 'N/A')])
        refuse('wrong-device', sample, six, cohort, 'pre', None, other)
        refuse('wrong-index', sample, six, cohort, 'pre', None, device, ['1']+row[1:])
        refuse('display', sample, six, cohort, 'pre', None, device, row[:4]+['Enabled']+row[5:])
        refuse('device-drift', sample, six, cohort, 'pre', None, other, row[:3]+[other]+row[4:])
        refuse('list-mismatch', sample, six, None, 'pre', None, device, row, [])
        refuse('monitor-lost', sample, six, cohort, 'pre', None, device, row, None, b'')
        for index, value, stop in ((6, 4549, False), (6, 2559, True), (8, 110, False),
                                   (8, 155, True), (9, 68, False), (10, 65, False)):
            changed = row.copy()
            changed[index] = str(value)
            effect = sample(six, cohort, gpu=changed)[2]
            assert effect['pause'] and effect['stop'] == stop

    args = [sys.executable, '-IBu', '-c', "import os;print('ready');os.read(0,1);"
            "os.execv('/usr/bin/cat',['cat'])"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True, env={}) as child:
        try:
            assert select.select([child.stdout], [], [], 2)[0]
            assert child.stdout.readline() == b'ready\n'
            pid = child.pid
            mixed = [(pid, 'C+G', 21)]
            _, expected, _ = sample(mixed)
            assert sample(mixed, expected)[1] == expected
            actual_start = o.start

            def newer(proc):
                old = actual_start(proc)
                return (old[0]+1, *old[1:])

            with patch.object(o, 'start', newer):
                refuse('PID-reuse', sample, mixed, expected)
            with patch.object(o.os, 'getuid', return_value=-1):
                refuse('different-user', sample, mixed, expected)
            with patch.object(o, 'principal', side_effect=PermissionError):
                refuse('inaccessible', sample, mixed, expected)
            own = pid, o.fingerprint(salt, pid, True)
            empty = sample([])[1]
            assert sample([], empty, 'post', own)[2]['job'] == 0
            for mib, pause, stop in ((150, False, False), (1600, True, False),
                                      (2048, True, False), (2049, True, True)):
                v = sample([(pid, 'C', mib)], empty, 'during', own)[2]
                assert (v['present'], v['job'], v['pause'], v['stop']) == (True, mib, pause, stop)
            refuse('worker-mixed', sample, mixed, empty, 'during', own)
            refuse('worker-changed', sample, [(pid, 'C', 1)], empty, 'during', (pid, 'wrong'))
            refuse('worker-not-released', sample, [(pid, 'C', 1)], empty, 'post', own)
            child.stdin.write(b'!switched\n')
            child.stdin.flush()
            assert select.select([child.stdout], [], [], 2)[0]
            assert child.stdout.readline() == b'switched\n'
            refuse('executable-change', sample, mixed, expected)
            refuse('worker-exec-change', sample, [(pid, 'C', 1)], empty, 'during', own)
        finally:
            child.stdin.close()
            child.wait(timeout=2)
        assert child.returncode == 0

    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp)
        path = parent/'test'
        raw = canonical(dict(guard=o.binding(), samples=5, evidence='22'*32, salt=salt, **expected))
        path.write_bytes(raw)
        path.chmod(0o400)
        parent.chmod(0o500)
        try:
            assert o.load(path, digest(raw)) == json.loads(raw)
            refuse('commitment', o.load, path, '00'*32)
            path.chmod(0o600)
            refuse('writable', o.load, path, digest(raw))
        finally:
            parent.chmod(0o700)


test()
print(json.dumps(dict(passed=True, device_queries=0, unchanged=True, dummy_exited=True,
                      rejections=rejections, guard=o.binding()), sort_keys=True))
