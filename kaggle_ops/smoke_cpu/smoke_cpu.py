#!/usr/bin/env python3
"""Private Kaggle CPU smoke test for Santa 2026 clean-room compute pipeline."""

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


def run_cmd(cmd, timeout=60):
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


def get_cpu_info():
    info = {
        "logical_cores": os.cpu_count(),
        "sched_affinity_cores": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "model_name": None,
        "flags_sample": {},
    }
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        text = cpuinfo_path.read_text(errors="replace")
        for line in text.splitlines():
            if line.startswith("model name") and info["model_name"] is None:
                info["model_name"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not info["flags_sample"]:
                flags = set(line.split(":", 1)[1].strip().split())
                for flag in ("avx", "avx2", "avx512f", "avx512vl", "bmi2", "popcnt", "fma", "sse4_2"):
                    info["flags_sample"][flag] = flag in flags
    lscpu = run_cmd(["lscpu"])
    if lscpu["returncode"] == 0:
        parsed = {}
        for line in lscpu["stdout"].splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip() in (
                    "Architecture",
                    "CPU(s)",
                    "Thread(s) per core",
                    "Core(s) per socket",
                    "Socket(s)",
                    "Model name",
                    "CPU MHz",
                    "CPU max MHz",
                    "L1d cache",
                    "L2 cache",
                    "L3 cache",
                ):
                    parsed[k.strip()] = v.strip()
        info["lscpu"] = parsed
    return info


def get_mem_info():
    mem = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="replace").splitlines():
            for key in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal"):
                if line.startswith(key + ":"):
                    kb = int(line.split()[1])
                    mem[key + "_GiB"] = round(kb / (1024 * 1024), 3)
    # Check cgroup v2 or v1 memory limit if container-capped
    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(cg_path)
        if p.exists():
            raw = p.read_text(errors="replace").strip()
            if raw.isdigit():
                val = int(raw)
                if val < (1 << 50):
                    mem["cgroup_limit_GiB"] = round(val / (1024 ** 3), 3)
            else:
                mem["cgroup_limit_raw"] = raw
            break
    return mem


def get_disk_info():
    disks = {}
    for mount in ("/kaggle/working", "/tmp", "/kaggle/input"):
        if os.path.exists(mount):
            du = shutil.disk_usage(mount)
            disks[mount] = {
                "total_GiB": round(du.total / (1024 ** 3), 3),
                "free_GiB": round(du.free / (1024 ** 3), 3),
            }
    return disks


def check_tool_versions():
    tools_out = {}
    for tool, args in [
        ("g++", ["g++", "--version"]),
        ("gcc", ["gcc", "--version"]),
        ("clang++", ["clang++", "--version"]),
        ("cmake", ["cmake", "--version"]),
        ("make", ["make", "--version"]),
        ("nproc", ["nproc"]),
    ]:
        if shutil.which(tool):
            r = run_cmd(args)
            tools_out[tool] = r["stdout"].splitlines()[0] if r["stdout"] else f"rc={r['returncode']}"
        else:
            tools_out[tool] = None
    py_pkgs = {}
    for pkg in ("numpy", "scipy", "pandas", "ortools", "numba", "cython", "torch", "z3"):
        try:
            mod = __import__(pkg)
            py_pkgs[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            py_pkgs[pkg] = None
    return {"binaries": tools_out, "python_packages": py_pkgs}


def check_competition_input():
    result = {
        "input_root_entries": [],
        "competition_dir": None,
        "files": {},
        "puzzles_csv": None,
    }
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for entry in sorted(input_root.iterdir()):
            result["input_root_entries"].append(entry.name)
            if entry.is_dir() and entry.name == "competitions":
                for sub in sorted(entry.iterdir()):
                    result["input_root_entries"].append(f"competitions/{sub.name}")

    candidates = [
        Path("/kaggle/input/santa-2026"),
        Path("/kaggle/input/competitions/santa-2026"),
    ]
    comp_dir = next((p for p in candidates if p.is_dir()), None)
    if comp_dir is None:
        return result

    result["competition_dir"] = str(comp_dir)
    for fpath in sorted(comp_dir.iterdir()):
        if fpath.is_file():
            result["files"][fpath.name] = {"size_bytes": fpath.stat().st_size}

    puzzles_path = comp_dir / "puzzles.csv"
    if puzzles_path.is_file():
        h = hashlib.sha256()
        line_count = 0
        with puzzles_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
                line_count += chunk.count(b"\n")
        result["puzzles_csv"] = {
            "path": str(puzzles_path),
            "size_bytes": puzzles_path.stat().st_size,
            "line_count": line_count,
            "data_rows": max(0, line_count - 1),
            "sha256": h.hexdigest(),
        }
    return result


def test_cpp20():
    cpp_source = r"""
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <omp.h>

int main() {
    std::array<uint64_t, 48> regs{};
    regs[0] = 1;
    regs[1] = 3;
    for (int i = 2; i < 48; ++i) {
        __uint128_t prod = static_cast<__uint128_t>(regs[i - 1]) * 3ULL + regs[i - 2];
        regs[i] = static_cast<uint64_t>(prod % 1000000007ULL);
    }
    uint64_t checksum = 0;
    #pragma omp parallel for reduction(^:checksum)
    for (int i = 0; i < 2000000; ++i) {
        uint64_t x = regs[i % 48] + static_cast<uint64_t>(i);
        checksum ^= static_cast<uint64_t>(std::popcount(x)) * (x | 1ULL);
    }
    std::cout << "ok=1 threads=" << omp_get_max_threads()
              << " reg47=" << regs[47]
              << " checksum=" << checksum << "\n";
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "smoke.cpp"
        exe = Path(td) / "smoke"
        src.write_text(cpp_source)
        comp = run_cmd([
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            str(src), "-o", str(exe),
        ])
        run_res = run_cmd([str(exe)]) if comp["returncode"] == 0 else None
        return {
            "compile_cmd": "g++ -O3 -std=c++20 -march=native -fopenmp",
            "compile_rc": comp["returncode"],
            "compile_sec": comp["elapsed_sec"],
            "compile_stderr": comp["stderr"],
            "run_rc": run_res["returncode"] if run_res else None,
            "run_sec": run_res["elapsed_sec"] if run_res else None,
            "run_stdout": run_res["stdout"] if run_res else None,
            "run_stderr": run_res["stderr"] if run_res else None,
        }


def main():
    t0 = time.perf_counter()
    report = {
        "smoke_type": "cpu",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "cpu": get_cpu_info(),
        "memory": get_mem_info(),
        "disk": get_disk_info(),
        "toolchains": check_tool_versions(),
        "competition_input": check_competition_input(),
        "cpp20_smoke": test_cpp20(),
    }
    report["total_script_sec"] = round(time.perf_counter() - t0, 4)

    out_path = Path("/kaggle/working/smoke_cpu.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if report["cpp20_smoke"]["compile_rc"] != 0 or report["cpp20_smoke"]["run_rc"] != 0:
        sys.exit(1)
    if not report["competition_input"]["puzzles_csv"]:
        print("WARNING: puzzles.csv not found under /kaggle/input", file=sys.stderr)


if __name__ == "__main__":
    main()
