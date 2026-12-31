"""Single-use probe channel. The supervisor alone owns the sending endpoint."""
import hashlib
import json
import os
import select
import signal
import socket
import stat
import struct
import time
from pathlib import Path

NS = 10**9
FD = 9
# The later guard observation can shorten a window but never replenish it.
LIMIT = dict(launch=6, worker=48, work=51, reap=54, drain=57, post=62, optional=63, release=66)
INNER = dict(launch=64, worker=64, work=67, reap=72, drain=72, post=72, optional=72, release=72)
_current = None


def sample():
    return time.monotonic_ns(), time.time_ns()


def deadlines(start, inner):
    if len(start) != 2 or len(inner) != 2 or any(
            type(a) is not int or type(b) is not int or not 0 < a <= b for a, b in zip(start, inner)):
        raise RuntimeError('invalid origin')
    return {key: [min(a + offset*NS, b + INNER[key]*NS) for a, b in zip(start, inner)]
            for key, offset in LIMIT.items()}


class Bounds:
    def __init__(self, packet, inner, link):
        self.packet, self.inner, self.link = packet, inner, link
        self.limits = deadlines(packet['start'], inner)
        self.last = inner
        self.fault = None
        self.signal = None

    def stop(self, reason):
        if self.fault is None:
            self.fault = reason
        raise RuntimeError(self.fault)

    def remaining(self, stage, reserve=0):
        if self.fault is not None:
            self.stop(self.fault)
        if self.signal or select.select([self.link], [], [], 0)[0]:
            self.stop('cancelled')
        tick = sample()
        if any(b < a for a, b in zip(self.last, tick)):
            self.stop('clock reversal')
        self.last = tick
        left = min(a-b for a, b in zip(self.limits[stage], tick))
        if left <= reserve:
            self.stop('late '+stage)
        return left/NS

    def interrupt(self, sig, frame):
        if self.signal is None:
            self.signal = sig


def bind(command, source, inherited=None):
    global _current
    if _current is not None:
        raise RuntimeError('duplicate timing channel')
    inner = sample()
    link = socket.socket(fileno=FD)
    assert link.family == socket.AF_UNIX and link.type == socket.SOCK_SEQPACKET
    pid, uid, _ = struct.unpack('3i', link.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    assert pid > 1 and uid == os.getuid()
    if inherited is None:
        packet = json.loads(link.recv(4096, socket.MSG_DONTWAIT))
    else:
        packet, inner = inherited
    assert packet['pid'] == pid and packet['command'] == command and packet['source'] == source
    assert packet['phase'] == 'probe'
    current = Bounds(packet, inner, link)
    _current = current
    if inherited is None:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
            signal.signal(sig, current.interrupt)
    current.remaining('launch' if inherited is None else 'worker')
    if inherited is None:
        path = Path(os.environ['SANTA_ENVELOPE'])
        assert path.is_absolute() and path.resolve() == path
        directory, info = path.parent.lstat(), path.lstat()
        assert stat.S_ISDIR(directory.st_mode) and stat.S_IMODE(directory.st_mode) == 0o700
        assert directory.st_uid == info.st_uid == uid and stat.S_ISREG(info.st_mode)
        assert info.st_nlink == 1 and stat.S_IMODE(info.st_mode) == 0o600
        raw = path.read_bytes()
        claim = json.loads(raw)
        assert hashlib.sha256(raw).hexdigest() == packet['claim']
        assert claim['start'] == packet['start'] and claim['phase'] == 'probe'
        assert claim['source'] == source and claim['seconds'] == 72
        assert claim['witness'] == os.environ['SANTA_WITNESS'] == packet['witness']
        assert claim['supervisor'] == pid and claim['command_sha256'] == command
        current.remaining('launch')
    return current


def check(stage, reserve=0):
    if _current is not None:
        return _current.remaining(stage, reserve)


def query_ready():
    if _current is not None and (_current.signal or _current.fault or
                                 select.select([_current.link], [], [], 0)[0]):
        raise RuntimeError('cancelled telemetry')


def allowance(stage, limit):
    # Teardown still attempts post/trace on cancellation. It never grants more work.
    if _current is None:
        return limit
    left = min(a-b for a, b in zip(_current.limits[stage], sample()))/NS
    if left <= 0:
        raise TimeoutError('late '+stage)
    return min(limit, left)


def receipt():
    if _current is None:
        return {}
    return dict(enclosure=_current.packet, inner_ns=_current.inner, limits_ns=_current.limits)
