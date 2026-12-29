"""Fail closed unless all non-worker compute contexts are the frozen desktop cohort."""

import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

from policy import canonical, digest, pressure

VERSION = 'typed-context-1'
CARD = '00000000:01:00.0'
MODEL = 'NVIDIA GeForce RTX 2070'


class Unverified(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise Unverified(reason)


def binding():
    return dict(version=VERSION, monitor=digest(Path(__file__).read_bytes()),
                thresholds=digest(inspect.getsource(pressure).encode()))


def commit(salt, domain, record):
    return hashlib.sha256(bytes.fromhex(salt)+canonical([domain, record])).hexdigest()


def load(path, expected):
    try:
        path = Path(path)
        parent, info = path.parent.lstat(), path.lstat()
        require(path.is_absolute() and path.resolve(strict=True) == path and
                info.st_uid == parent.st_uid == os.getuid() == os.geteuid() != 0 and
                info.st_mode == stat.S_IFREG | 0o400 and info.st_nlink == 1 and
                parent.st_mode == stat.S_IFDIR | 0o500 and info.st_size <= 4096,
                'unsafe cohort file')
        raw = path.read_bytes()
        require(digest(raw) == expected, 'cohort commitment mismatch')
        data = json.loads(raw)
        require(data['guard'] == binding() and data['samples'] == 5 and
                0 <= data['count'] <= 6 and all(re.fullmatch('[0-9a-f]{64}', data[k])
                for k in ('salt', 'device', 'cohort', 'evidence')), 'wrong cohort binding')
        return data
    except Unverified:
        raise
    except Exception:
        raise Unverified('unreadable cohort') from None


def start(proc):
    # The executable name in stat may contain spaces and closing parentheses.
    fields = (proc/'stat').read_bytes().rsplit(b') ', 1)[1].split()
    require(fields[0] not in (b'Z', b'X', b'x') and int(fields[19]) > 0, 'inactive process')
    return tuple(int(fields[i]) for i in (19, 1, 2, 3))


def principal(proc):
    user = os.getuid()
    require(proc.stat().st_uid == user == os.geteuid() != 0, 'owner mismatch')
    with (proc/'status').open('rb') as status:
        uids = next(line for line in status if line.startswith(b'Uid:')).split()[1:]
    require([int(v) for v in uids] == [user]*4, 'owner mismatch')
    return user


def executable(proc):
    link = proc/'exe'
    target = os.readlink(link)
    require(target.startswith('/') and not target.endswith(' (deleted)'), 'unbound image')
    path = Path(target).resolve(strict=True)
    f = path.stat()
    require(stat.S_ISREG(f.st_mode) and os.path.samestat(f, link.stat()), 'image mismatch')
    return (str(path), f.st_dev, f.st_ino, f.st_size, f.st_uid, f.st_gid, f.st_mode,
            f.st_mtime_ns, f.st_ctime_ns)


def fingerprint(salt, pid, worker=False):
    try:
        proc = Path('/proc')/str(pid)
        first = start(proc)
        uid = principal(proc)
        image = executable(proc)
        boot = uuid.UUID(Path('/proc/sys/kernel/random/boot_id').read_text().strip()).hex
        require(uid == principal(proc) and image == executable(proc) and first == start(proc),
                'unstable identity')
        if worker:
            require(first[1:] == (os.getpid(), pid, pid) and
                    os.path.samefile(image[0], sys.executable), 'unproven worker')
        return commit(salt, 'worker' if worker else 'desktop', [boot, uid, pid, first[0], image])
    except Unverified:
        raise
    except Exception:
        raise Unverified('process identity unavailable') from None


def smi(*args):
    try:
        result = subprocess.run(['/usr/bin/nvidia-smi', '-i', CARD, *args],
                                capture_output=True, timeout=1.5)
        require(not result.returncode and not result.stderr, 'monitor query failed')
        return result.stdout
    except Exception:
        raise Unverified('monitor unavailable') from None


def csv_rows(fields):
    data = smi('--query-'+fields, '--format=csv,noheader,nounits')
    return [list(map(str.strip, row.split(','))) for row in data.decode().splitlines() if row.strip()]


def card(row, salt):
    require(len(row) == 11 and row[:3] == ['0', CARD, MODEL] and row[4] == 'Disabled',
            'device mismatch')
    identity = row[3]
    require(identity.startswith('GPU-') and identity == 'GPU-'+str(uuid.UUID(identity[4:])),
            'invalid device identity')
    return identity, commit(salt, 'device', row[:5]), tuple(map(float, row[5:]))


def contexts(xml, identity):
    # Type and allocation must come from one driver snapshot, not from two
    # process lists that can straddle worker startup or teardown.
    gpu, = ET.fromstring(xml).findall('gpu')
    require(gpu.findtext('uuid') == identity and gpu.findtext('pci/pci_bus_id') == CARD,
            'process device mismatch')
    block, = gpu.findall('processes')
    require(not (block.text or '').strip(), 'missing process data')
    result = {}
    for node in block:
        require(node.tag == 'process_info', 'unknown process record')
        pid = int(node.findtext('pid'))
        kind = node.findtext('type', '').strip()
        require(pid > 0 and pid not in result and kind in ('G', 'C', 'C+G', 'G+C'),
                'duplicate or unknown process')
        used = 0
        if kind != 'G':
            allocated = re.fullmatch(r'([0-9]+)\s+MiB', node.findtext('used_memory', '').strip())
            require(allocated is not None, 'unavailable allocation')
            used = int(allocated[1])
            require(0 <= used <= 8192, 'invalid allocation')
        result[pid] = kind, used
    return result


def compare_legacy(rows, identity, snapshot):
    earlier = set()
    for card_id, text, size in rows:
        pid = int(text)
        require(card_id == identity and pid not in earlier and math.isfinite(float(size))
                and 0 <= float(size) <= 8192, 'inconsistent application data')
        earlier.add(pid)
    require(earlier == {pid for pid, (kind, _) in snapshot.items() if kind != 'G'},
            'application set mismatch')


def classify(snapshot, salt, phase, worker=None):
    background = []
    present, job, graphics = False, 0, 0
    for pid, (kind, mib) in snapshot.items():
        if worker is not None and pid == worker[0]:
            require(phase == 'during' and kind == 'C' and
                    fingerprint(salt, pid, True) == worker[1], 'worker changed or not released')
            job, present = mib, True
        elif kind == 'G':
            graphics += 1
        else:
            require(kind in ('C+G', 'G+C') and len(background) < 6, 'unauthorized context')
            background.append(fingerprint(salt, pid))
    require(len(set(background)) == len(background), 'duplicate identity')
    return commit(salt, 'mixed', sorted(background)), len(background), graphics, job, present


def sample(phase, salt, expected, worker=None, baseline=False):
    try:
        row, = csv_rows('gpu=index,pci.bus_id,name,uuid,display_active,memory.total,memory.free,'
                        'temperature.gpu,power.draw,utilization.gpu,utilization.memory')
        identity, device, metrics = card(row, salt)
        require(phase in ('pre', 'during', 'post') and (baseline or expected is not None),
                'missing cohort')
        if expected is not None:
            require(device == expected['device'], 'different device')
        if baseline:
            require(phase == 'pre' and worker is None, 'invalid baseline')
            legacy = csv_rows('compute-apps=gpu_uuid,pid,used_memory')
        snapshot = contexts(smi('-q', '-x'), identity)
        if baseline:
            compare_legacy(legacy, identity, snapshot)
        cohort, count, graphics, job, present = classify(snapshot, salt, phase, worker)
        proof = dict(device=device, cohort=cohort, count=count)
        if expected is not None:
            require(all(expected[k] == v for k, v in proof.items()), 'changed desktop cohort')
        # Any unexplained other context has already caused an immediate stop.
        high, stop = pressure(phase, *metrics, job, 0)
        total, free, temp, watts, load, memory = metrics
        values = dict(total=total, used=total-free, free=free, temp=temp, watts=watts,
                      load=load, mem_util=memory, job=job, present=present, other_apps=count,
                      graphics=graphics, pause=high, stop=stop)
        return identity, proof, values
    except Unverified:
        raise
    except Exception:
        raise Unverified('unverifiable telemetry') from None
