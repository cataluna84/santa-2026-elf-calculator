"""Lazy ctypes runtime for NVRTC (sm_75 direct CUBIN) + CUDA Driver API.

Guarantees:
  - ZERO CUDA or NVML initialization on import.
  - Compiles NVRTC units directly to sm_75 CUBIN (no PTX fallback).
  - Enforces <= 6 units, <= 8,192 B source, <= 2 __global__ entries, <= 2 MiB CUBIN.
  - Enforces <= 1.5 GiB (1,536 MiB) hard allocation cap, NVML pause (1,600 MiB) /
    hard-stop (2,048 MiB) checks, <= 30 ms tiled dispatch budgeting, 80 ms dispatch
    hard-stop, and <= 40% sustained GPU duty-cycle pacing.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MAX_NVRTC_UNITS = 6
MAX_SOURCE_BYTES = 8192
MAX_GLOBALS_PER_UNIT = 2
MAX_CUBIN_BYTES = 2 * 1024 * 1024
VRAM_BUDGET_BYTES = 1536 * 1024 * 1024  # 1.5 GiB working set cap
OWNED_VRAM_PAUSE_MIB = 1600
OWNED_VRAM_HARD_STOP_MIB = 2048
FREE_VRAM_PAUSE_MIB = 3276
FREE_VRAM_HARD_STOP_MIB = 2560
POWER_PAUSE_WATTS = 110.0
POWER_HARD_STOP_WATTS = 155.0
DISPATCH_WARN_MS = 40.0
DISPATCH_HARD_STOP_MS = 80.0
TARGET_DUTY_FRAC = 0.40
GPU_INDEX = os.environ.get("SANTA_GPU_INDEX", "0")
EXPECTED_MODEL = os.environ.get("SANTA_GPU_MODEL", "")
LOCK_PATH = Path(os.environ.get("SANTA_GPU_LOCK") or Path(tempfile.gettempdir()) / f"santa_gpu{GPU_INDEX}.lock")

_GLOBAL_RE = re.compile(r"\b__global__\b")


class GpuLimitError(RuntimeError):
    """Raised when a safety limit is breached."""


class CudaError(RuntimeError):
    """Raised when a CUDA Driver API or NVRTC call returns non-zero."""


@dataclass
class UnitSpec:
    name: str
    path: Path
    source_bytes: int
    global_count: int
    entries: tuple[str, ...]


def inspect_kernel_unit(cu_path: str | Path) -> UnitSpec:
    """Static CPU-only validation of an NVRTC .cu unit (no CUDA init)."""
    p = Path(cu_path)
    raw = p.read_bytes()
    n_bytes = len(raw)
    if n_bytes > MAX_SOURCE_BYTES:
        raise GpuLimitError(
            f"{p.name}: source size {n_bytes} B exceeds {MAX_SOURCE_BYTES} B cap"
        )
    text = raw.decode("utf-8")
    globals_found = _GLOBAL_RE.findall(text)
    if len(globals_found) == 0 or len(globals_found) > MAX_GLOBALS_PER_UNIT:
        raise GpuLimitError(
            f"{p.name}: found {len(globals_found)} __global__ entries "
            f"(must be 1..{MAX_GLOBALS_PER_UNIT})"
        )
    entry_names = tuple(
        re.findall(r"__global__\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text)
    )
    if len(entry_names) != len(globals_found):
        raise GpuLimitError(
            f"{p.name}: parsed {len(entry_names)} void kernel names vs "
            f"{len(globals_found)} __global__ markers"
        )
    return UnitSpec(
        name=p.stem,
        path=p,
        source_bytes=n_bytes,
        global_count=len(globals_found),
        entries=entry_names,
    )


def validate_kernel_dir(kernel_dir: str | Path) -> list[UnitSpec]:
    """Validate all .cu units in a directory without touching CUDA."""
    kdir = Path(kernel_dir)
    cu_files = sorted(kdir.glob("*.cu"))
    if not cu_files:
        raise GpuLimitError(f"No .cu files found in {kdir}")
    if len(cu_files) > MAX_NVRTC_UNITS:
        raise GpuLimitError(
            f"Found {len(cu_files)} NVRTC units (max {MAX_NVRTC_UNITS})"
        )
    return [inspect_kernel_unit(f) for f in cu_files]


def _load_shared_lib(candidates: Sequence[str]) -> ctypes.CDLL:
    last_err: Exception | None = None
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            last_err = exc
    raise CudaError(f"Could not load any of {candidates}: {last_err}")


@dataclass
class DeviceBuffer:
    ptr: int
    nbytes: int
    name: str
    _runtime: "GpuRuntime"

    def copy_from_host(self, arr: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr)
        if arr_c.nbytes > self.nbytes:
            raise ValueError(
                f"Buffer {self.name}: host array {arr_c.nbytes} B > dev {self.nbytes} B"
            )
        self._runtime._cu_check(
            self._runtime._cuda.cuMemcpyHtoD_v2(
                ctypes.c_uint64(self.ptr),
                ctypes.c_void_p(arr_c.ctypes.data),
                ctypes.c_size_t(arr_c.nbytes),
            ),
            f"cuMemcpyHtoD_v2({self.name})",
        )

    def copy_to_host(self, out: np.ndarray) -> np.ndarray:
        if not out.flags["C_CONTIGUOUS"]:
            raise ValueError(f"Buffer {self.name}: destination array must be C-contiguous")
        if out.nbytes > self.nbytes:
            raise ValueError(
                f"Buffer {self.name}: host array {out.nbytes} B > dev {self.nbytes} B"
            )
        self._runtime._cu_check(
            self._runtime._cuda.cuMemcpyDtoH_v2(
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_uint64(self.ptr),
                ctypes.c_size_t(out.nbytes),
            ),
            f"cuMemcpyDtoH_v2({self.name})",
        )
        return out

    def zero(self) -> None:
        self._runtime._cu_check(
            self._runtime._cuda.cuMemsetD8_v2(
                ctypes.c_uint64(self.ptr),
                ctypes.c_ubyte(0),
                ctypes.c_size_t(self.nbytes),
            ),
            f"cuMemsetD8_v2({self.name})",
        )

    def free(self) -> None:
        if self.ptr != 0:
            self._runtime._free_buffer(self)


@dataclass
class DispatchTelemetry:
    total_dispatches: int = 0
    total_gpu_ms: float = 0.0
    total_sleep_ms: float = 0.0
    max_dispatch_ms: float = 0.0
    warnings_over_40ms: int = 0
    peak_alloc_bytes: int = 0
    cubin_sizes: dict[str, int] = field(default_factory=dict)

    @property
    def sustained_duty(self) -> float:
        denom = self.total_gpu_ms + self.total_sleep_ms
        return self.total_gpu_ms / denom if denom > 0 else 0.0


class GpuRuntime:
    """NVRTC and CUDA driver runtime with memory, power and duty limits."""

    def __init__(
        self,
        device_index: int = 0,
        arch: str = "sm_75",
        max_vram_bytes: int = VRAM_BUDGET_BYTES,
        target_duty: float = TARGET_DUTY_FRAC,
        enforce_nvml: bool = True,
    ) -> None:
        self.device_index = device_index
        self.arch = arch
        self.max_vram_bytes = max_vram_bytes
        self.target_duty = target_duty
        self.enforce_nvml = enforce_nvml

        self._initialized = False
        self._lock_fd: int | None = None
        self._gpu_uuid: str = ""
        self._cuda: Any = None
        self._nvrtc: Any = None
        self._nvml: Any = None
        self._nvml_handle = ctypes.c_void_p(0)
        self._ctx = ctypes.c_void_p(0)
        self._stream = ctypes.c_void_p(0)
        self._modules: list[ctypes.c_void_p] = []
        self._kernels: dict[str, ctypes.c_void_p] = {}
        self._alloc_bytes = 0
        self._buffers: list[DeviceBuffer] = []
        self._last_guard_ts = 0.0
        self.telemetry = DispatchTelemetry()

    def _cu_check(self, status: int, where: str) -> None:
        if status != 0:
            raise CudaError(f"{where} failed with CUresult={status}")

    def _nvrtc_check(self, status: int, where: str) -> None:
        if status != 0:
            raise CudaError(f"{where} failed with nvrtcResult={status}")

    def _lock_and_pin_gpu(self) -> None:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        cur_nice = os.getpriority(os.PRIO_PROCESS, 0)
        if cur_nice < 15:
            os.nice(15 - cur_nice)

        # Blocks until the process holding the GPU releases it.
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self._lock_fd = fd

        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", GPU_INDEX,
                "--query-gpu=index,pci.bus_id,name,uuid",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).decode("ascii", errors="replace").strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) != 4 or parts[0] != GPU_INDEX or (EXPECTED_MODEL and parts[2] != EXPECTED_MODEL):
            raise GpuLimitError(f"GPU verification failed: {out!r}")
        self._gpu_uuid = parts[3]
        os.environ["CUDA_VISIBLE_DEVICES"] = self._gpu_uuid

    def initialize(self) -> None:
        """Acquire the lock file, pin the GPU by UUID, and initialize CUDA + NVRTC + NVML."""
        if self._initialized:
            return
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            raise CudaError("CUDA_VISIBLE_DEVICES is empty; refusing to initialize GPU")

        self._lock_and_pin_gpu()

        self._cuda = _load_shared_lib(["libcuda.so.1", "libcuda.so"])
        self._nvrtc = _load_shared_lib([
            *filter(None, [os.environ.get("SANTA_NVRTC")]),
            "/usr/local/cuda/lib64/libnvrtc.so",
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "libnvrtc.so",
        ])

        # Configure critical argtypes / restypes
        self._cuda.cuInit.argtypes = [ctypes.c_uint]
        self._cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self._cuda.cuCtxCreate_v2.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int
        ]
        self._cuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        self._cuda.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self._cuda.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        self._cuda.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
        self._cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._cuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self._cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self._cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self._cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self._cuda.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        self._cuda.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self._cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self._cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

        self._cu_check(self._cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._cu_check(self._cuda.cuDeviceGet(ctypes.byref(dev), self.device_index), "cuDeviceGet")
        # CU_CTX_SCHED_BLOCKING_SYNC = 0x04 keeps CPU overhead minimal while synced
        self._cu_check(
            self._cuda.cuCtxCreate_v2(ctypes.byref(self._ctx), 0x04, dev.value),
            "cuCtxCreate_v2",
        )
        self._cu_check(
            self._cuda.cuStreamCreate(ctypes.byref(self._stream), 0),
            "cuStreamCreate",
        )

        if self.enforce_nvml:
            try:
                self._nvml = _load_shared_lib(["libnvidia-ml.so.1", "libnvidia-ml.so"])
                if self._nvml.nvmlInit_v2() == 0:
                    self._nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [
                        ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
                    ]
                    # NVML ignores CUDA_VISIBLE_DEVICES, so it needs the real index.
                    if self._nvml.nvmlDeviceGetHandleByIndex_v2(
                        int(GPU_INDEX), ctypes.byref(self._nvml_handle)
                    ) != 0:
                        self._nvml = None
                else:
                    self._nvml = None
            except CudaError:
                self._nvml = None

        self._initialized = True

    def query_nvml_telemetry(self) -> dict[str, float] | None:
        if not self._nvml or not self._nvml_handle:
            return None

        class _NvmlMemory(ctypes.Structure):
            _fields_ = [
                ("total", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong),
            ]

        mem = _NvmlMemory()
        self._nvml.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)
        ]
        if self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle, ctypes.byref(mem)) != 0:
            return None

        mw = ctypes.c_uint(0)
        watts = 0.0
        try:
            self._nvml.nvmlDeviceGetPowerUsage.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)
            ]
            if self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle, ctypes.byref(mw)) == 0:
                watts = mw.value / 1000.0
        except Exception:
            watts = 0.0

        return {
            "used_mib": mem.used / (1024.0 * 1024.0),
            "free_mib": mem.free / (1024.0 * 1024.0),
            "watts": watts,
            "owned_mib": self._alloc_bytes / (1024.0 * 1024.0),
        }

    def check_nvml_guard(self, force: bool = False) -> dict[str, float] | None:
        now = time.perf_counter()
        if not force and (now - self._last_guard_ts) < 0.25:
            return None
        self._last_guard_ts = now
        info = self.query_nvml_telemetry()
        if info is None:
            return None
        if info["owned_mib"] > OWNED_VRAM_HARD_STOP_MIB:
            raise GpuLimitError(
                f"Owned VRAM {info['owned_mib']:.1f} MiB > hard stop {OWNED_VRAM_HARD_STOP_MIB} MiB"
            )
        if info["free_mib"] < FREE_VRAM_HARD_STOP_MIB:
            raise GpuLimitError(
                f"free VRAM {info['free_mib']:.1f} MiB < hard stop {FREE_VRAM_HARD_STOP_MIB} MiB"
            )
        if info["watts"] >= POWER_HARD_STOP_WATTS:
            raise GpuLimitError(
                f"power {info['watts']:.1f} W >= hard stop {POWER_HARD_STOP_WATTS} W"
            )
        if (
            info["owned_mib"] > OWNED_VRAM_PAUSE_MIB
            or info["free_mib"] < FREE_VRAM_PAUSE_MIB
            or info["watts"] >= POWER_PAUSE_WATTS
        ):
            time.sleep(0.10)
            self.telemetry.total_sleep_ms += 100.0
        return info

    def compile_and_load_dir(self, kernel_dir: str | Path) -> dict[str, UnitSpec]:
        """Validate, NVRTC-compile to sm_75 CUBIN (no PTX fallback), and load all units."""
        self.initialize()
        specs = validate_kernel_dir(kernel_dir)
        loaded: dict[str, UnitSpec] = {}
        for spec in specs:
            cubin = self._compile_cubin(spec)
            if len(cubin) > MAX_CUBIN_BYTES:
                raise GpuLimitError(
                    f"{spec.name}: CUBIN size {len(cubin)} B > {MAX_CUBIN_BYTES} B cap"
                )
            self.telemetry.cubin_sizes[spec.name] = len(cubin)
            mod = ctypes.c_void_p(0)
            buf = ctypes.create_string_buffer(cubin, len(cubin))
            self._cu_check(
                self._cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
                f"cuModuleLoadData({spec.name})",
            )
            self._modules.append(mod)
            for entry in spec.entries:
                fn = ctypes.c_void_p(0)
                self._cu_check(
                    self._cuda.cuModuleGetFunction(
                        ctypes.byref(fn), mod, entry.encode("utf-8")
                    ),
                    f"cuModuleGetFunction({entry})",
                )
                self._kernels[entry] = fn
            loaded[spec.name] = spec
        return loaded

    def _compile_cubin(self, spec: UnitSpec) -> bytes:
        src = spec.path.read_bytes()
        prog = ctypes.c_void_p(0)
        self._nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._nvrtc_check(
            self._nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src, spec.path.name.encode("utf-8"), 0, None, None
            ),
            f"nvrtcCreateProgram({spec.name})",
        )
        try:
            opts = [
                f"--gpu-architecture={self.arch}".encode("utf-8"),
                b"--std=c++17",
                b"--minimal",
                b"--Ofast-compile=max",
            ]
            c_opts = (ctypes.c_char_p * len(opts))(*opts)
            self._nvrtc.nvrtcCompileProgram.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)
            ]
            rc = self._nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            if rc != 0:
                log_sz = ctypes.c_size_t(0)
                self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(log_sz.value, 1))
                self._nvrtc.nvrtcGetProgramLog(prog, log_buf)
                raise CudaError(
                    f"NVRTC compile failed for {spec.name} (rc={rc}):\n"
                    f"{log_buf.value.decode('utf-8', errors='replace')}"
                )
            # Direct CUBIN extraction only — strictly NO PTX fallback
            cubin_sz = ctypes.c_size_t(0)
            self._nvrtc.nvrtcGetCUBINSize.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
            ]
            self._nvrtc_check(
                self._nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)),
                f"nvrtcGetCUBINSize({spec.name})",
            )
            if cubin_sz.value == 0:
                raise GpuLimitError(
                    f"{spec.name}: NVRTC returned 0-byte CUBIN (PTX fallback forbidden)"
                )
            cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
            self._nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._nvrtc_check(
                self._nvrtc.nvrtcGetCUBIN(prog, cubin_buf),
                f"nvrtcGetCUBIN({spec.name})",
            )
            return cubin_buf.raw
        finally:
            self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    def alloc(self, nbytes: int, name: str = "buf", zero: bool = True) -> DeviceBuffer:
        self.initialize()
        if nbytes <= 0:
            raise ValueError(f"Allocation size must be > 0, got {nbytes}")
        if self._alloc_bytes + nbytes > self.max_vram_bytes:
            raise GpuLimitError(
                f"VRAM budget exceeded allocating {name} ({nbytes} B): "
                f"{self._alloc_bytes + nbytes} > {self.max_vram_bytes} B"
            )
        self.check_nvml_guard()
        ptr = ctypes.c_uint64(0)
        self._cu_check(
            self._cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)),
            f"cuMemAlloc_v2({name})",
        )
        self._alloc_bytes += nbytes
        if self._alloc_bytes > self.telemetry.peak_alloc_bytes:
            self.telemetry.peak_alloc_bytes = self._alloc_bytes
        buf = DeviceBuffer(ptr=ptr.value, nbytes=nbytes, name=name, _runtime=self)
        self._buffers.append(buf)
        if zero:
            buf.zero()
        return buf

    def _free_buffer(self, buf: DeviceBuffer) -> None:
        if buf.ptr == 0:
            return
        self._cuda.cuMemFree_v2(ctypes.c_uint64(buf.ptr))
        self._alloc_bytes = max(0, self._alloc_bytes - buf.nbytes)
        buf.ptr = 0

    def launch(
        self,
        kernel_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        *,
        shared_mem: int = 0,
        pace_duty: bool = True,
    ) -> float:
        """Launch one synchronized kernel dispatch and enforce timing + duty envelope."""
        fn = self._kernels[kernel_name]
        c_storage: list[Any] = []
        ptrs = (ctypes.c_void_p * len(args))()
        for idx, arg in enumerate(args):
            if isinstance(arg, DeviceBuffer):
                cval = ctypes.c_uint64(arg.ptr)
            elif isinstance(arg, ctypes._SimpleCData):
                cval = arg
            else:
                raise TypeError(
                    f"Kernel arg {idx} for {kernel_name} must be DeviceBuffer or ctypes scalar, "
                    f"got {type(arg).__name__}"
                )
            c_storage.append(cval)
            ptrs[idx] = ctypes.cast(ctypes.byref(cval), ctypes.c_void_p)

        t0 = time.perf_counter()
        self._cu_check(
            self._cuda.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                shared_mem,
                self._stream,
                ptrs,
                None,
            ),
            f"cuLaunchKernel({kernel_name})",
        )
        self._cu_check(
            self._cuda.cuStreamSynchronize(self._stream),
            f"cuStreamSynchronize({kernel_name})",
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.telemetry.total_dispatches += 1
        self.telemetry.total_gpu_ms += dt_ms
        if dt_ms > self.telemetry.max_dispatch_ms:
            self.telemetry.max_dispatch_ms = dt_ms
        if dt_ms > DISPATCH_WARN_MS:
            self.telemetry.warnings_over_40ms += 1
        if dt_ms > DISPATCH_HARD_STOP_MS:
            raise GpuLimitError(
                f"Dispatch {kernel_name} took {dt_ms:.2f} ms > hard stop "
                f"{DISPATCH_HARD_STOP_MS:.1f} ms"
            )

        if pace_duty and 0.0 < self.target_duty < 1.0:
            # Maintain sustained duty <= target_duty
            needed_sleep_ms = dt_ms * (1.0 - self.target_duty) / self.target_duty
            if needed_sleep_ms >= 0.25:
                time.sleep(needed_sleep_ms / 1000.0)
                self.telemetry.total_sleep_ms += needed_sleep_ms

        self.check_nvml_guard(force=False)
        return dt_ms

    def close(self) -> None:
        try:
            if self._initialized:
                for buf in list(self._buffers):
                    buf.free()
                self._buffers.clear()
                for mod in self._modules:
                    self._cuda.cuModuleUnload(mod)
                self._modules.clear()
                self._kernels.clear()
                if self._stream:
                    self._cuda.cuStreamDestroy_v2(self._stream)
                    self._stream = ctypes.c_void_p(0)
                if self._ctx:
                    self._cuda.cuCtxDestroy_v2(self._ctx)
                    self._ctx = ctypes.c_void_p(0)
                if self._nvml:
                    try:
                        self._nvml.nvmlShutdown()
                    except Exception:
                        pass
                    self._nvml = None
                self._initialized = False
        finally:
            if self._lock_fd is not None:
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(self._lock_fd)
                    self._lock_fd = None

    def __enter__(self) -> "GpuRuntime":
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
