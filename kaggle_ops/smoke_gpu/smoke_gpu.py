#!/usr/bin/env python3
"""Private Kaggle GPU smoke test for Santa 2026 clean-room compute pipeline."""

import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_cmd(cmd, timeout=90):
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }
    except Exception as exc:
        return {
            "cmd": cmd,
            "returncode": -1,
            "stdout": "",
            "stderr": repr(exc),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }


def find_nvcc():
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for candidate in sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True):
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def get_gpu_info():
    q = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap",
        "--format=csv,noheader",
    ])
    gpus = []
    if q["returncode"] == 0 and q["stdout"]:
        for line in q["stdout"].splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append({
                    "index": parts[0],
                    "name": parts[1],
                    "memory_total": parts[2],
                    "memory_free": parts[3],
                    "driver_version": parts[4],
                    "compute_cap": parts[5],
                })
    smi_head = run_cmd(["nvidia-smi"])
    cuda_driver = None
    if smi_head["returncode"] == 0:
        for line in smi_head["stdout"].splitlines():
            if "CUDA Version:" in line:
                cuda_driver = line.split("CUDA Version:")[1].strip().split()[0]
                break
    return {
        "gpu_count": len(gpus),
        "gpus": gpus,
        "cuda_driver_version": cuda_driver,
        "nvidia_smi_rc": q["returncode"],
        "nvidia_smi_stderr": q["stderr"],
    }


def get_host_summary():
    mem = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="replace").splitlines():
            for key in ("MemTotal", "MemAvailable"):
                if line.startswith(key + ":"):
                    mem[key + "_GiB"] = round(int(line.split()[1]) / (1024 * 1024), 3)
    model = None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    du = shutil.disk_usage("/kaggle/working") if os.path.exists("/kaggle/working") else None
    return {
        "logical_cores": os.cpu_count(),
        "sched_affinity_cores": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu_model": model,
        "memory": mem,
        "working_free_GiB": round(du.free / (1024 ** 3), 3) if du else None,
    }


def check_competition_input():
    candidates = [
        Path("/kaggle/input/santa-2026"),
        Path("/kaggle/input/competitions/santa-2026"),
    ]
    comp_dir = next((p for p in candidates if p.is_dir()), None)
    if comp_dir is None:
        return {"found": False, "competition_dir": None}
    puzzles_path = comp_dir / "puzzles.csv"
    if not puzzles_path.is_file():
        return {"found": False, "competition_dir": str(comp_dir)}
    h = hashlib.sha256()
    line_count = 0
    with puzzles_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            line_count += chunk.count(b"\n")
    return {
        "found": True,
        "competition_dir": str(comp_dir),
        "puzzles_csv_bytes": puzzles_path.stat().st_size,
        "puzzles_csv_lines": line_count,
        "puzzles_csv_sha256": h.hexdigest(),
    }


def test_cuda(nvcc_path, compute_cap):
    if not nvcc_path:
        return {"available": False, "error": "nvcc not found"}

    cu_source = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void eval_kernel(uint64_t* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint64_t a = static_cast<uint64_t>(idx) + 1ULL;
        uint64_t b = a * 3ULL + 7ULL;
        uint64_t c = (b * b - a) / 1ULL;
        out[idx] = c;
    }
}

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        std::printf("error=no_device code=%d msg=%s\n", int(err), cudaGetErrorString(err));
        return 2;
    }
    constexpr int N = 4096;
    uint64_t expected = 0;
    for (int i = 0; i < N; ++i) {
        uint64_t a = static_cast<uint64_t>(i) + 1ULL;
        uint64_t b = a * 3ULL + 7ULL;
        expected ^= (b * b - a);
    }

    int all_ok = 1;
    for (int d = 0; d < count; ++d) {
        cudaSetDevice(d);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, d);
        std::printf("gpu%d=%s cc=%d.%d sm=%d vram_mib=%llu\n",
                    d, p.name, p.major, p.minor, p.multiProcessorCount,
                    static_cast<unsigned long long>(p.totalGlobalMem / (1024ULL * 1024ULL)));

        uint64_t* d_out = nullptr;
        err = cudaMalloc(&d_out, N * sizeof(uint64_t));
        if (err != cudaSuccess) {
            std::printf("error=malloc gpu=%d msg=%s\n", d, cudaGetErrorString(err));
            return 3;
        }
        eval_kernel<<<(N + 255) / 256, 256>>>(d_out, N);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::printf("error=sync gpu=%d msg=%s\n", d, cudaGetErrorString(err));
            cudaFree(d_out);
            return 4;
        }
        std::vector<uint64_t> h_out(N, 0);
        cudaMemcpy(h_out.data(), d_out, N * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaFree(d_out);

        uint64_t checksum = 0;
        for (int i = 0; i < N; ++i) checksum ^= h_out[i];
        int dev_ok = int(checksum == expected);
        all_ok &= dev_ok;
        std::printf("gpu%d_ok=%d checksum=%llu expected=%llu\n",
                    d, dev_ok,
                    static_cast<unsigned long long>(checksum),
                    static_cast<unsigned long long>(expected));
    }
    std::printf("ok=%d device_count=%d\n", all_ok, count);
    return all_ok ? 0 : 5;
}
"""
    arch_flag = None
    if compute_cap and "." in compute_cap:
        major, minor = compute_cap.split(".", 1)
        if major.isdigit() and minor.isdigit():
            arch_flag = f"-arch=sm_{major}{minor}"

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "smoke.cu"
        exe = Path(td) / "smoke_cuda"
        src.write_text(cu_source)

        attempts = []
        comp = None
        used_std = None
        for std_flag in ("-std=c++20", "-std=c++17"):
            cmd = [nvcc_path, "-O3", std_flag]
            if arch_flag:
                cmd.append(arch_flag)
            cmd.extend([str(src), "-o", str(exe)])
            c = run_cmd(cmd, timeout=90)
            attempts.append({
                "std": std_flag,
                "arch": arch_flag,
                "rc": c["returncode"],
                "sec": c["elapsed_sec"],
                "stderr": c["stderr"],
            })
            if c["returncode"] == 0:
                comp = c
                used_std = std_flag
                break

        run_res = run_cmd([str(exe)], timeout=60) if comp else None
        return {
            "available": True,
            "nvcc_path": nvcc_path,
            "used_std": used_std,
            "arch_flag": arch_flag,
            "compile_attempts": attempts,
            "run_rc": run_res["returncode"] if run_res else None,
            "run_sec": run_res["elapsed_sec"] if run_res else None,
            "run_stdout": run_res["stdout"] if run_res else None,
            "run_stderr": run_res["stderr"] if run_res else None,
        }


def main():
    t0 = time.perf_counter()
    nvcc_path = find_nvcc()
    nvcc_ver = run_cmd([nvcc_path, "--version"])["stdout"] if nvcc_path else None
    gpp_ver = run_cmd(["g++", "--version"])["stdout"].splitlines()[0] if shutil.which("g++") else None
    gpu_info = get_gpu_info()
    first_cc = gpu_info["gpus"][0]["compute_cap"] if gpu_info["gpus"] else None

    torch_cuda = {}
    try:
        import torch
        torch_cuda = {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "cuda_compiled_version": torch.version.cuda,
        }
    except Exception as exc:
        torch_cuda = {"error": repr(exc)}

    cuda_smoke = test_cuda(nvcc_path, first_cc)
    report = {
        "smoke_type": "gpu",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "python": sys.version.split()[0],
        },
        "host": get_host_summary(),
        "gpu_info": gpu_info,
        "toolchains": {
            "nvcc_path": nvcc_path,
            "nvcc_version": nvcc_ver,
            "g++_version": gpp_ver,
            "torch_cuda": torch_cuda,
        },
        "competition_input": check_competition_input(),
        "cuda_smoke": cuda_smoke,
    }
    report["total_script_sec"] = round(time.perf_counter() - t0, 4)

    out_path = Path("/kaggle/working/smoke_gpu.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if cuda_smoke.get("run_rc") != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
