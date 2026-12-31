"""CUDA driver and NVRTC harness for one Turing GPU, used by the Python GPU solvers.

One process at a time holds the lock file. The GPU is chosen by nvidia-smi index, then
pinned by UUID in CUDA_VISIBLE_DEVICES before libcuda loads, so a job cannot land on
another card. Settings come from the environment:

  SANTA_GPU_INDEX   nvidia-smi index of the compute GPU (default 0)
  SANTA_GPU_MODEL   refuse to run unless the GPU has this name (default: any)
  SANTA_GPU_LOCK    lock file (default: santa_gpu<index>.lock in the temporary directory)
  SANTA_CPU_CORES   comma-separated CPU cores to pin the host process to (default: no pinning)
  SANTA_NVRTC       path of libnvrtc (default: the usual CUDA install locations)
"""

from __future__ import annotations

import atexit
import csv
import ctypes as C
import datetime
import fcntl
import importlib.util
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

Q, I, W, P, Z = C.c_uint64, C.c_int32, C.c_uint32, C.c_void_p, C.c_size_t
at = C.byref
MiB = 1 << 20

GPU_INDEX = os.environ.get("SANTA_GPU_INDEX", "0")
EXPECTED_MODEL = os.environ.get("SANTA_GPU_MODEL", "")
LOCK_PATH = Path(os.environ.get("SANTA_GPU_LOCK") or Path(tempfile.gettempdir()) / f"santa_gpu{GPU_INDEX}.lock")
CPU_CORES = {int(c) for c in os.environ.get("SANTA_CPU_CORES", "").split(",") if c}
NVRTC_CANDIDATES = [p for p in (
    os.environ.get("SANTA_NVRTC"),
    "/usr/local/cuda/lib64/libnvrtc.so",
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so",
) if p]
REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_PATH = REPO_ROOT / "src" / "verifier.py"

DEFAULT_NVRTC_FLAGS = (
    "--gpu-architecture=sm_75",
    "--std=c++17",
)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_verifier():
    spec = importlib.util.spec_from_file_location("santa_exact_verifier", VERIFIER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def pin_cpu() -> None:
    if not CPU_CORES:
        return
    os.sched_setaffinity(0, CPU_CORES)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(len(CPU_CORES)))


def load_nvrtc() -> C.CDLL:
    errors = []
    for name in NVRTC_CANDIDATES:
        try:
            return C.CDLL(name)
        except OSError as exc:
            errors.append(str(exc))
    raise RuntimeError("libnvrtc not found; set SANTA_NVRTC: " + "; ".join(errors))


def query_gpu(timeout: float = 3.0) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            GPU_INDEX,
            "--query-gpu=index,pci.bus_id,name,uuid,display_active,memory.total,memory.used,memory.free,temperature.gpu,power.draw,utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
        ],
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )
    rows = list(csv.reader(out.decode("ascii", errors="replace").splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 12:
        raise RuntimeError(f"Unexpected nvidia-smi output: {rows!r}")
    idx, pci, name, uid, disp, total, used, free, temp, watts, load, mem = rows[0]
    if (
        idx != GPU_INDEX
        or (EXPECTED_MODEL and name != EXPECTED_MODEL)
        or not re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", uid)
    ):
        raise RuntimeError(f"GPU identity mismatch: idx={idx} name={name} uid={uid}")
    return {
        "uuid": uid,
        "name": name,
        "pci": pci.upper(),
        "total_mib": float(total),
        "used_mib": float(used),
        "free_mib": float(free),
        "temp_c": float(temp),
        "watts": float(watts),
        "gpu_util": float(load),
        "mem_util": float(mem),
    }


def query_owned_vram_mib(pid: int, gpu_uuid: str, timeout: float = 3.0) -> tuple[bool, int]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            GPU_INDEX,
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )
    found = False
    mib = 0
    for row in csv.reader(out.decode("ascii", errors="replace").splitlines(), skipinitialspace=True):
        if len(row) == 3 and row[1].strip().isdigit() and int(row[1].strip()) == pid:
            if row[0].strip() != gpu_uuid:
                raise RuntimeError(f"Owned process found on unexpected GPU UUID: {row[0]}")
            found = True
            mib += int(row[2].strip()) if row[2].strip().isdigit() else 0
    return found, mib


class RtxDevice:
    """CUDA context on the selected GPU, with telemetry sampling and full cleanup in close()."""

    def __init__(
        self,
        *,
        lock_path: Path = LOCK_PATH,
        lock_wait_s: float = 14400.0,
        watchdog_interval_s: float = 2.0,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.lock_wait_s = max(600.0, float(lock_wait_s))
        self.watchdog_interval_s = max(1.0, float(watchdog_interval_s))

        self._lock_fd: int | None = None
        self._closed = False
        self.pid = os.getpid()
        self.gpu_uuid = ""
        self.lib = None
        self.rtc = None
        self.ctx = P()
        self.modules: list[P] = []
        self.allocs: dict[int, int] = {}
        self.alloc_bytes = 0

        self.abort_event = threading.Event()
        self.stop_watchdog = threading.Event()
        self.abort_reason: str | None = None
        self.last_watchdog_mono = time.monotonic()
        self._wd_thread: threading.Thread | None = None

        self.ops = 0
        self.busy_s = 0.0
        self.max_op_s = 0.0
        self.peak_watts = 0.0
        self.peak_gpu_util = 0.0
        self.peak_mem_util = 0.0
        self.peak_temp_c = 0.0
        self.min_free_mib = float("inf")
        self.peak_job_mib = 0

        self._prev_sigint = None
        self._prev_sigterm = None

        pin_cpu()
        self._acquire_lock()
        try:
            self._init_gpu()
            self._start_watchdog()
        except Exception:
            self.close()
            raise

        atexit.register(self.close)
        self._prev_sigint = signal.signal(signal.SIGINT, self._handle_signal)
        self._prev_sigterm = signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, signum, _frame):
        self._trigger_abort(f"signal {signum}")

    def _trigger_abort(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
        self.abort_event.set()

    def _acquire_lock(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.monotonic() + self.lock_wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise RuntimeError(f"GPU lock timeout after {self.lock_wait_s}s: {self.lock_path}") from None
                time.sleep(0.5)
        os.ftruncate(fd, 0)
        os.write(fd, f"{self.pid} {utc_now()}\n".encode("ascii"))
        self._lock_fd = fd

    def _cu(self, name: str, *args) -> None:
        rc = getattr(self.lib, name)(*args)
        if rc != 0:
            raise RuntimeError(f"CUDA {name} failed with error {rc}")

    def _init_gpu(self) -> None:
        info = query_gpu()
        self.gpu_uuid = info["uuid"]
        self._record_sample(info, 0)

        # libcuda reads CUDA_VISIBLE_DEVICES once, when it loads.
        os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_uuid
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        self.lib = C.CDLL("libcuda.so.1")
        self._cu("cuInit", 0)

        count, dev = I(), I()
        self._cu("cuDeviceGetCount", at(count))
        if count.value != 1:
            raise RuntimeError(f"Expected 1 masked CUDA device, got {count.value}")
        self._cu("cuDeviceGet", at(dev), 0)

        name_buf = C.create_string_buffer(160)
        pci_buf = C.create_string_buffer(40)
        uid_buf = C.create_string_buffer(16)
        self._cu("cuDeviceGetName", name_buf, 160, dev)
        self._cu("cuDeviceGetPCIBusId", pci_buf, 40, dev)
        self._cu("cuDeviceGetUuid", uid_buf, dev)

        actual_name = name_buf.value.decode("ascii", errors="replace")
        actual_pci = pci_buf.value.decode("ascii", errors="replace").upper()
        actual_uuid = "GPU-" + str(uuid.UUID(bytes=uid_buf.raw))
        # nvidia-smi prints an 8-digit PCI domain, the driver API a 4-digit one.
        if actual_name != info["name"] or actual_pci != info["pci"][4:] or actual_uuid != self.gpu_uuid:
            raise RuntimeError(
                f"CUDA device mismatch: name={actual_name} pci={actual_pci} uuid={actual_uuid}"
            )

        major, minor = I(), I()
        self._cu("cuDeviceGetAttribute", at(major), 75, dev)
        self._cu("cuDeviceGetAttribute", at(minor), 76, dev)
        if (major.value, minor.value) != (7, 5):
            raise RuntimeError(f"Expected sm_75, got sm_{major.value}{minor.value}")

        # Flag 4 = CU_CTX_SCHED_BLOCKING_SYNC: the host sleeps instead of spinning.
        self._cu("cuCtxCreate_v2", at(self.ctx), 4, dev)
        self.rtc = load_nvrtc()

    def _record_sample(self, info: dict[str, Any], job_mib: int) -> None:
        self.peak_watts = max(self.peak_watts, info["watts"])
        self.peak_gpu_util = max(self.peak_gpu_util, info["gpu_util"])
        self.peak_mem_util = max(self.peak_mem_util, info["mem_util"])
        self.peak_temp_c = max(self.peak_temp_c, info["temp_c"])
        self.min_free_mib = min(self.min_free_mib, info["free_mib"])
        self.peak_job_mib = max(self.peak_job_mib, job_mib)

    def _start_watchdog(self) -> None:
        """Sample telemetry; never throttles the GPU."""
        self.last_watchdog_mono = time.monotonic()

        def loop():
            while not self.stop_watchdog.is_set():
                try:
                    info = query_gpu(timeout=3.0)
                    _, job_mib = query_owned_vram_mib(self.pid, self.gpu_uuid, timeout=3.0)
                    self.last_watchdog_mono = time.monotonic()
                    self._record_sample(info, job_mib)
                except Exception:
                    pass
                self.stop_watchdog.wait(self.watchdog_interval_s)

        self._wd_thread = threading.Thread(target=loop, name="rtx-telemetry", daemon=True)
        self._wd_thread.start()

    def check_guard(self) -> None:
        if self.abort_event.is_set():
            raise RuntimeError(f"aborted by: {self.abort_reason}")

    def compile_unit(
        self,
        unit_name: str,
        source: bytes | str,
        entry_names: Sequence[str],
        flags: Sequence[str] = DEFAULT_NVRTC_FLAGS,
    ) -> dict[str, P]:
        self.check_guard()
        raw = source.encode("utf-8") if isinstance(source, str) else source
        prog = P()
        rc = self.rtc.nvrtcCreateProgram(
            at(prog), raw, f"{unit_name}.cu".encode("utf-8"), 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram({unit_name}) failed: {rc}")

        opts = (C.c_char_p * len(flags))(*(f.encode("utf-8") for f in flags))
        t0 = time.monotonic()
        rc = self.rtc.nvrtcCompileProgram(prog, len(flags), opts)
        compile_s = time.monotonic() - t0
        if rc != 0:
            log_sz = Z()
            self.rtc.nvrtcGetProgramLogSize(prog, at(log_sz))
            log_buf = C.create_string_buffer(max(1, log_sz.value))
            self.rtc.nvrtcGetProgramLog(prog, log_buf)
            self.rtc.nvrtcDestroyProgram(at(prog))
            raise RuntimeError(
                f"nvrtcCompileProgram({unit_name}) failed (rc={rc}, {compile_s:.2f}s):\n{log_buf.value.decode('utf-8', errors='replace')}"
            )

        cubin_sz = Z()
        rc = self.rtc.nvrtcGetCUBINSize(prog, at(cubin_sz))
        if rc != 0 or cubin_sz.value == 0:
            self.rtc.nvrtcDestroyProgram(at(prog))
            raise RuntimeError(f"nvrtcGetCUBINSize({unit_name}) failed: rc={rc} size={cubin_sz.value}")
        cubin = C.create_string_buffer(cubin_sz.value)
        rc = self.rtc.nvrtcGetCUBIN(prog, cubin)
        self.rtc.nvrtcDestroyProgram(at(prog))
        if rc != 0 or cubin.raw[:4] != b"\x7fELF":
            raise RuntimeError(f"Invalid CUBIN for {unit_name}: rc={rc}")

        mod = P()
        self._cu("cuModuleLoadData", at(mod), cubin)
        self.modules.append(mod)
        fns: dict[str, P] = {}
        for name in entry_names:
            fn = P()
            self._cu("cuModuleGetFunction", at(fn), mod, name.encode("utf-8"))
            fns[name] = fn
        return fns

    def alloc(self, nbytes: int) -> Q:
        self.check_guard()
        if nbytes <= 0:
            raise ValueError(f"Invalid alloc size: {nbytes}")
        ptr = Q()
        self._cu("cuMemAlloc_v2", at(ptr), Z(nbytes))
        self.allocs[ptr.value] = nbytes
        self.alloc_bytes += nbytes
        return ptr

    def free(self, ptr: Q) -> None:
        addr = ptr.value
        if addr and addr in self.allocs:
            sz = self.allocs.pop(addr)
            self.alloc_bytes -= sz
            self._cu("cuMemFree_v2", ptr)

    def paced(self, _name: str, fn: Callable[[], None]) -> float:
        self.check_guard()
        t0 = time.monotonic()
        fn()
        self._cu("cuCtxSynchronize")
        dt = time.monotonic() - t0
        self.ops += 1
        self.busy_s += dt
        if dt > self.max_op_s:
            self.max_op_s = dt
        return dt

    def memset_chunked(self, ptr: Q, value: int, nbytes: int) -> None:
        self.paced("memset", lambda: self._cu("cuMemsetD8_v2", Q(ptr.value), value & 0xFF, Z(nbytes)))

    def htod_chunked(self, ptr: Q, src_buf: Any, nbytes: int) -> None:
        base_addr = C.addressof(src_buf)
        self.paced("htod", lambda: self._cu("cuMemcpyHtoD_v2", Q(ptr.value), P(base_addr), Z(nbytes)))

    def dtoh_chunked(self, ptr: Q, nbytes: int) -> bytes:
        dest = C.create_string_buffer(nbytes)
        base_addr = C.addressof(dest)
        self.paced("dtoh", lambda: self._cu("cuMemcpyDtoH_v2", P(base_addr), Q(ptr.value), Z(nbytes)))
        return dest.raw

    def launch_1d(
        self,
        name: str,
        fn: P,
        grid_x: int,
        block_x: int,
        args: Sequence[Any],
        shared_bytes: int = 0,
    ) -> float:
        params = (P * len(args))(*(C.addressof(x) for x in args))
        return self.paced(
            name,
            lambda: self._cu(
                "cuLaunchKernel",
                fn,
                int(grid_x),
                1,
                1,
                int(block_x),
                1,
                1,
                int(shared_bytes),
                P(),
                params,
                P(),
            ),
        )

    def stats(self) -> dict[str, Any]:
        return {
            "ops": self.ops,
            "busy_s": round(self.busy_s, 4),
            "max_op_ms": round(self.max_op_s * 1000.0, 3),
            "peak_watts": round(self.peak_watts, 2),
            "peak_gpu_util": round(self.peak_gpu_util, 1),
            "peak_mem_util": round(self.peak_mem_util, 1),
            "peak_temp_c": round(self.peak_temp_c, 1),
            "min_free_mib": round(self.min_free_mib, 1),
            "peak_job_mib": self.peak_job_mib,
            "alloc_mib": round(self.alloc_bytes / MiB, 2),
            "aborted": self.abort_reason,
        }

    def close(self) -> dict[str, Any]:
        if self._closed:
            return {"already_closed": True}
        self._closed = True
        self.stop_watchdog.set()
        if self._wd_thread is not None and self._wd_thread.is_alive():
            self._wd_thread.join(timeout=2.0)

        teardown_err = None
        try:
            if self.lib is not None and self.ctx.value:
                for addr in list(self.allocs.keys()):
                    try:
                        self.lib.cuMemFree_v2(Q(addr))
                    except Exception:
                        pass
                self.allocs.clear()
                self.alloc_bytes = 0
                for mod in self.modules:
                    try:
                        self.lib.cuModuleUnload(mod)
                    except Exception:
                        pass
                self.modules.clear()
                self.lib.cuCtxDestroy_v2(self.ctx)
                self.ctx = P()
        except Exception as exc:
            teardown_err = str(exc)

        post_present, post_mib = False, 0
        if self.gpu_uuid:
            for _ in range(10):
                try:
                    post_present, post_mib = query_owned_vram_mib(self.pid, self.gpu_uuid, timeout=2.0)
                    if not post_present and post_mib == 0:
                        break
                except Exception:
                    break
                time.sleep(0.1)

        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                os.close(self._lock_fd)
            except Exception:
                pass
            self._lock_fd = None

        return {
            "teardown_err": teardown_err,
            "post_present": post_present,
            "post_owned_mib": post_mib,
        }
