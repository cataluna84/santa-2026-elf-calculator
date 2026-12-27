"""Bounded four-core Linux supervisor. No remote service or credentials required."""
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

from fixtures import paths, prepare, provenance, sha, write

active = None
start = None


def elapsed():
    return time.monotonic()-start


def expired(*_):
    if active and active.poll() is None:
        os.killpg(active.pid,signal.SIGKILL)
    raise TimeoutError('worker watchdog')


def run(folder,cmd,maximum):
    global active
    parent=os.getpid()
    def protect():
        resource.setrlimit(resource.RLIMIT_AS,(3<<30,3<<30))
        resource.setrlimit(resource.RLIMIT_CPU,(560,565))
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=parent:
            os._exit(126)
    cap=min(maximum,550-elapsed())
    assert cap>0
    active=subprocess.Popen(cmd,cwd=folder,start_new_session=True,preexec_fn=protect,
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        out,err=active.communicate(timeout=cap)
        print(out,flush=True)
        if active.returncode:
            print(err[-3400:],flush=True)
            raise RuntimeError('remote process failed')
        return out
    finally:
        if active.poll() is None:
            os.killpg(active.pid,signal.SIGKILL)
            active.wait(timeout=3)
        active=None


def main():
    global start
    inputs, root = paths()
    start = time.monotonic()
    ledger = dict(utc=time.time())
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        for sig in (signal.SIGALRM, signal.SIGTERM):
            signal.signal(sig, expired)
        signal.alarm(570)
        cpus = sorted(os.sched_getaffinity(0))[:4]
        assert len(cpus) == 4
        os.sched_setaffinity(0, set(cpus))
        ledger["cpu_count"] = len(cpus)
        ledger["source"] = provenance(inputs)
        os.environ.update(
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", WORK_BY=str(start + 530),
            JOINT_OUTPUT=str(root),
        )
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            prepare(inputs, folder)
            ledger["python"] = sys.version.split()[0]
            ledger["compiler"] = run(folder, ["g++", "-dumpfullversion"], 6).strip()
            ledger["build"] = ["g++", "-std=c++20", "-O2", "window.cpp", "-o", "window"]
            build = time.monotonic()
            run(folder, ledger["build"], 45)
            ledger["build_s"] = time.monotonic() - build
            ledger["binary"] = sha(folder / "window")
            run(folder, [sys.executable, "-Bu", "runner.py", str(inputs / "puzzles.csv")], 550)
            ledger["status"] = "finished"
    finally:
        signal.alarm(0)
        ledger.update(stop=time.time(), elapsed_s=elapsed())
        write(root / "ledger.json", ledger)
        print(json.dumps(ledger), flush=True)


if __name__ == "__main__":
    main()
