import csv
import math
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET

import bounds
import threading
from contextlib import contextmanager

_scope = threading.local()


@contextmanager
def final_queries(optional=False):
    _scope.stage = 'optional' if optional else 'post'
    try:
        yield
    finally:
        del _scope.stage


from policy import CLOCK, MODEL, digest, pressure

CARD = os.environ.get('SANTA_EXPECTED_PCI', '').upper()


def query(*args, limit=1.5):
    try:
        stage = getattr(_scope, 'stage', None)
        if not stage:
            bounds.query_ready()
        limit = bounds.allowance(stage or 'work', limit)
        result = subprocess.run(['/usr/bin/nvidia-smi', '-i', '0', *args], check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=limit)
        return result.stdout
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError('telemetry unavailable') from None


def rows(fields):
    raw = query('--query-'+fields, '--format=csv,noheader,nounits')
    return csv.reader(raw.decode('ascii', errors='replace').splitlines(), skipinitialspace=True)


def device(values, fingerprint):
    try:
        index, pci, model, uid, display, *numbers = values
        if (index != '0' or pci.upper() != CARD or model != MODEL or display.lower() != 'disabled'
                or not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', uid)
                or digest(uid.encode('ascii'))!=fingerprint):
            raise ValueError()
        total, used, free, temperature, watts, load, mem = numbers
        total, used, free, watts, load, mem = map(float, (total, used, free, watts, load, mem))
        if not 0 <= used <= total:
            raise ValueError()
    except (ValueError, TypeError, AttributeError, UnicodeError):
        raise RuntimeError('device mismatch or missing mandatory metrics') from None
    try:
        temp = float(temperature)
        if not math.isfinite(temp):
            temp = None
    except (ValueError, TypeError, OverflowError):
        temp = None
    return uid, dict(total=total, used=used, free=free, temperature=temp, temperature_gap=temp is None,
                     watts=watts, load=load, memory=mem)


def owned(apps, worker, uid, ids=None):
    found = False
    allocation = 0
    unknown = False
    for row in apps:
        # A missing column can shift memory into the PID slot.
        if len(row)!=3 or not row[1].strip().isdigit():
            unknown = True
            continue
        if int(row[1])!=worker:
            continue
        if found or row[0]!=uid or not row[2].strip().isdigit():
            raise RuntimeError('owned memory unavailable')
        found = True
        allocation = int(row[2])
    if not found and unknown:
        # A partial table cannot prove absence. Retry only the indispensable
        # field, not unrelated processes' memory or identifying metadata.
        if ids is None:
            raise RuntimeError('unresolved worker status')
        for row in ids():
            if len(row)!=1 or not row[0].strip().isdigit() or int(row[0])==worker:
                raise RuntimeError('unresolved worker status')
    return found, allocation


def activity(raw, worker):
    root = ET.fromstring(raw)
    lists = root.findall('./gpu/processes')
    if len(lists)!=1 or (lists[0].text or '').strip():
        raise ValueError()
    result = dict(graphics=0, mixed=0, compute=0, unknown=0, attributed_MiB=0, unavailable=0)
    for item in lists[0]:
        if worker is not None and item.findtext('pid', '').strip() == str(worker):
            continue
        role = item.findtext('type', '').strip()
        group = {'G': 'graphics', 'C+G': 'mixed', 'G+C': 'mixed', 'C': 'compute'}.get(role, 'unknown')
        result[group] += 1
        alloc = re.fullmatch(r'(\d+)\s+MiB', item.findtext('used_memory', '').strip())
        if alloc:
            result['attributed_MiB'] += int(alloc[1])
        else:
            result['unavailable'] += 1
    return result


def optional(worker, reader=query):
    begin = CLOCK()
    try:
        info = activity(reader('-q', '-x', limit=.55), worker)
    except Exception:
        info = {'gap': True}
    return dict(start=begin, end=CLOCK(), utc_epoch=time.time(), **info)


def gpu(fingerprint):
    if not re.fullmatch(r'00000000:[0-9A-F]{2}:[0-9A-F]{2}\.[0-7]', CARD):
        raise RuntimeError('missing expected bus')
    record, = rows('gpu=index,pci.bus_id,name,uuid,display_active,memory.total,memory.used,'
                   'memory.free,temperature.gpu,power.draw,utilization.gpu,utilization.memory')
    return device(record, fingerprint)


def allocation(worker, uid):
    return owned(rows('compute-apps=gpu_uuid,pid,used_memory'), worker, uid,
                 lambda: rows('compute-apps=pid'))


def decision(stage, data, present=False, job=0):
    high, stop = pressure(stage, data['total'], data['free'], data['watts'], data['load'],
                          data['memory'], job)
    return dict(data, job=job, present=present, pause=high, stop=stop)
