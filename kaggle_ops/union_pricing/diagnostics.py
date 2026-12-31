import mmap
import os
import resource
import struct
import time

from policy import PROBE_OPERATIONS, canonical, frozen_hash

STAGES = ('start', 'sent', 'returned', 'synced')
COUNTERS = ('cpu_ns', 'voluntary', 'involuntary')
SAMPLE = struct.Struct('<ddQQQ')
STRIDE = SAMPLE.size+1
SIZE = PROBE_OPERATIONS*len(STAGES)*STRIDE


def position(serial, stage):
    assert 1<=serial<=PROBE_OPERATIONS and 0<=stage<len(STAGES)
    return ((serial-1)*len(STAGES)+stage)*STRIDE


def mark(buffer, serial, stage, mono, wall):
    at = position(serial, stage)
    cpu = time.thread_time_ns()
    usage = resource.getrusage(resource.RUSAGE_THREAD)
    SAMPLE.pack_into(buffer, at, mono, wall, cpu, usage.ru_nvcsw, usage.ru_nivcsw)
    # A kill between any two stores must not turn a partial sample into evidence.
    buffer[at+SAMPLE.size] = 1


def worker(buffer, serial):
    stamps = {}
    for stage, key in enumerate(STAGES):
        at = position(serial, stage)
        stamps[key] = None
        if buffer[at+SAMPLE.size]:
            mono, wall, cpu, voluntary, involuntary = SAMPLE.unpack_from(buffer, at)
            stamps[key] = dict(mono=mono, wall=wall, cpu_ns=cpu,
                               voluntary=voluntary, involuntary=involuntary)
    start, end = stamps['start'], stamps['synced']
    stamps['delta'] = {k: end[k]-start[k] for k in COUNTERS} if start and end else None
    return stamps


class ProbeTrace:
    def __init__(self):
        self.fd = os.memfd_create('probe-timing')
        os.ftruncate(self.fd, SIZE)
        self.receipts = []
        self.stop = {}

    def persist(self, out):
        path = out/'timing.jsonl'
        try:
            with mmap.mmap(self.fd, SIZE, access=mmap.ACCESS_READ) as buffer, path.open('xb') as fp:
                for serial in range(1, PROBE_OPERATIONS+1):
                    received = self.receipts[serial-1] if serial<=len(self.receipts) else None
                    stamps = worker(buffer, serial)
                    if received is not None or any(stamps.values()):
                        fp.write(canonical(dict(serial=serial, worker=stamps, guard=received))+b'\n')
                fp.write(canonical(dict(stop=self.stop))+b'\n')
            return frozen_hash(path)
        finally:
            os.close(self.fd)
