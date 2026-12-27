#!/usr/bin/env python3
"""Private Kaggle TPU-VM Hardware & Compute Capability Probe.
Designed to complete in < 60 seconds (<= 0.02h TPU quota).
"""

import hashlib
import json
import os
import platform
import resource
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
        "os_cpu_count": os.cpu_count(),
        "sched_affinity_cores": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "nproc": run_cmd(["nproc"])["stdout"],
        "model_name": None,
        "flags": {},
        "cgroup_cpu": {},
    }
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        text = cpuinfo_path.read_text(errors="replace")
        for line in text.splitlines():
            if line.startswith("model name") and info["model_name"] is None:
                info["model_name"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not info["flags"]:
                flags = set(line.split(":", 1)[1].strip().split())
                for flag in (
                    "sse4_2", "avx", "avx2", "fma", "bmi2", "popcnt", "adx",
                    "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512vnni", "avx512vbmi2",
                ):
                    info["flags"][flag] = flag in flags
    lscpu = run_cmd(["lscpu"])
    if lscpu["returncode"] == 0:
        parsed = {}
        for line in lscpu["stdout"].splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                parsed[k.strip()] = v.strip()
        info["lscpu"] = parsed
    for cg in (
        "/sys/fs/cgroup/cpu.max",
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
        "/sys/fs/cgroup/cpuset/cpuset.cpus",
    ):
        p = Path(cg)
        if p.exists():
            try:
                info["cgroup_cpu"][cg] = p.read_text(errors="replace").strip()
            except Exception as e:
                info["cgroup_cpu"][cg] = repr(e)
    return info


def get_mem_info():
    mem = {}
    free_h = run_cmd(["free", "-h"])
    mem["free_h"] = free_h["stdout"]
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="replace").splitlines():
            for key in ("MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "SwapTotal", "Shmem", "HugePages_Total", "Hugepagesize"):
                if line.startswith(key + ":"):
                    parts = line.split()
                    val = int(parts[1])
                    if len(parts) >= 3 and parts[2].lower() == "kb":
                        mem[key + "_GiB"] = round(val / (1024 * 1024), 3)
                    else:
                        mem[key] = val
    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(cg_path)
        if p.exists():
            raw = p.read_text(errors="replace").strip()
            if raw.isdigit():
                val = int(raw)
                mem[Path(cg_path).name + "_GiB"] = round(val / (1024 ** 3), 3) if val < (1 << 50) else "unlimited"
            else:
                mem[Path(cg_path).name] = raw
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        mem["rlimit_as"] = {"soft": soft, "hard": hard}
    except Exception:
        pass
    return mem


def get_disk_info():
    disks = {}
    for mount in ("/kaggle/working", "/tmp", "/dev/shm", "/", "/kaggle/input"):
        if os.path.exists(mount):
            du = shutil.disk_usage(mount)
            disks[mount] = {
                "total_GiB": round(du.total / (1024 ** 3), 3),
                "used_GiB": round(du.used / (1024 ** 3), 3),
                "free_GiB": round(du.free / (1024 ** 3), 3),
            }
    return disks


def check_toolchains():
    binaries = {}
    for tool, args in [
        ("g++", ["g++", "--version"]),
        ("gcc", ["gcc", "--version"]),
        ("clang++", ["clang++", "--version"]),
        ("cmake", ["cmake", "--version"]),
        ("make", ["make", "--version"]),
        ("ninja", ["ninja", "--version"]),
        ("numactl", ["numactl", "--hardware"]),
    ]:
        if shutil.which(tool):
            r = run_cmd(args)
            if tool == "numactl":
                binaries[tool] = r["stdout"][:600]
            else:
                binaries[tool] = r["stdout"].splitlines()[0] if r["stdout"] else f"rc={r['returncode']}"
        else:
            binaries[tool] = None

    py_pkgs = {}
    for pkg in ("jax", "jaxlib", "libtpu", "torch", "torch_xla", "tensorflow", "numpy", "scipy", "pandas", "numba", "cython", "ortools", "z3"):
        try:
            mod = __import__(pkg)
            py_pkgs[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            py_pkgs[pkg] = None
    return {"binaries": binaries, "python_packages": py_pkgs}


def check_competition_input():
    result = {"competition_dir": None, "puzzles_csv": None}
    for cand in (Path("/kaggle/input/competitions/santa-2026"), Path("/kaggle/input/santa-2026")):
        if cand.is_dir():
            result["competition_dir"] = str(cand)
            pz = cand / "puzzles.csv"
            if pz.is_file():
                h = hashlib.sha256()
                lines = 0
                with pz.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                        lines += chunk.count(b"\n")
                result["puzzles_csv"] = {
                    "path": str(pz),
                    "size_bytes": pz.stat().st_size,
                    "data_rows": max(0, lines - 1),
                    "sha256": h.hexdigest(),
                }
            break
    return result


def test_cpp_omp_and_ram():
    cpp_src = r"""
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <vector>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int main() {
    int max_t = omp_get_max_threads();
    std::cout << "MAX_THREADS=" << max_t << "\n";
#ifdef __AVX2__
    std::cout << "MACRO_AVX2=1\n";
#else
    std::cout << "MACRO_AVX2=0\n";
#endif
#ifdef __AVX512F__
    std::cout << "MACRO_AVX512F=1\n";
#else
    std::cout << "MACRO_AVX512F=0\n";
#endif
#ifdef __BMI2__
    std::cout << "MACRO_BMI2=1\n";
#else
    std::cout << "MACRO_BMI2=0\n";
#endif

    // 1. Strong scaling benchmark: 200M uint128+popcount ops across varying thread counts
    std::vector<int> counts = {1, 2, 4, 8, 16, 32, 48, 64, 96, 112, 128};
    counts.push_back(max_t);
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());

    const int64_t N = 160000000LL;
    double t1_sec = 0.0;
    for (int t : counts) {
        if (t > max_t) continue;
        omp_set_num_threads(t);
        auto s0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        #pragma omp parallel for reduction(^:acc) schedule(static)
        for (int64_t i = 0; i < N; ++i) {
            uint64_t a = static_cast<uint64_t>(i) * 6364136223846793005ULL + 1442695040888963407ULL;
            uint64_t b = a ^ 0xa5a5a5a55a5a5a5aULL;
            __uint128_t prod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b | 1ULL);
            uint64_t hi = static_cast<uint64_t>(prod >> 64);
            uint64_t lo = static_cast<uint64_t>(prod);
            acc ^= (hi + lo + static_cast<uint64_t>(std::popcount(lo)));
        }
        auto s1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(s1 - s0).count();
        if (t == 1) t1_sec = dt;
        double speedup = (dt > 0 && t1_sec > 0) ? (t1_sec / dt) : 0.0;
        std::cout << "OMP_SCALE threads=" << t << " sec=" << dt
                  << " speedup=" << speedup << " checksum=" << acc << "\n";
    }

    // 2. Massive-RAM random hash-table probe test: 1 GiB table (134,217,728 uint64 entries)
    // Tests both allocation/faulting speed and multi-threaded random lookup throughput!
    omp_set_num_threads(max_t);
    constexpr size_t TBL_N = 1ULL << 27; // 1 GiB
    constexpr size_t MASK = TBL_N - 1;
    auto m0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> tbl(TBL_N);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < TBL_N; ++i) {
        tbl[i] = splitmix64(i + 1);
    }
    auto m1 = std::chrono::steady_clock::now();
    double fill_sec = std::chrono::duration<double>(m1 - m0).count();

    constexpr int64_t PROBES = 80000000LL;
    uint64_t probe_xor = 0;
    auto p0 = std::chrono::steady_clock::now();
    #pragma omp parallel for reduction(^:probe_xor) schedule(static)
    for (int64_t i = 0; i < PROBES; ++i) {
        uint64_t h = splitmix64(static_cast<uint64_t>(i) ^ 0x123456789abcdef0ULL);
        probe_xor ^= tbl[h & MASK];
    }
    auto p1 = std::chrono::steady_clock::now();
    double probe_sec = std::chrono::duration<double>(p1 - p0).count();
    std::cout << "RAM_1GIB_FILL sec=" << fill_sec
              << " bw_GBs=" << (1.073741824 / fill_sec) << "\n";
    std::cout << "RAM_1GIB_PROBES n=" << PROBES << " sec=" << probe_sec
              << " Mprobes_per_sec=" << (PROBES / 1e6 / probe_sec)
              << " xor=" << probe_xor << "\n";
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe_omp.cpp"
        exe = Path(td) / "probe_omp"
        src.write_text(cpp_src)
        comp = run_cmd([
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            str(src), "-o", str(exe),
        ], timeout=60)
        run_res = run_cmd([str(exe)], timeout=120) if comp["returncode"] == 0 else None
        parsed_scale = []
        macros = {}
        ram_bench = {}
        if run_res and run_res["returncode"] == 0:
            for line in run_res["stdout"].splitlines():
                if line.startswith("MACRO_") or line.startswith("MAX_THREADS="):
                    k, v = line.split("=", 1)
                    macros[k] = int(v)
                elif line.startswith("OMP_SCALE "):
                    rec = {}
                    for tok in line.split()[1:]:
                        k, v = tok.split("=", 1)
                        rec[k] = int(v) if k in ("threads", "checksum") else round(float(v), 4)
                    parsed_scale.append(rec)
                elif line.startswith("RAM_1GIB_FILL "):
                    for tok in line.split()[1:]:
                        k, v = tok.split("=", 1)
                        ram_bench["fill_" + k] = round(float(v), 4)
                elif line.startswith("RAM_1GIB_PROBES "):
                    for tok in line.split()[1:]:
                        k, v = tok.split("=", 1)
                        ram_bench["probe_" + k] = int(v) if k in ("n", "xor") else round(float(v), 4)
        return {
            "compile_cmd": "g++ -O3 -std=c++20 -march=native -fopenmp",
            "compile_rc": comp["returncode"],
            "compile_sec": comp["elapsed_sec"],
            "compile_stderr": comp["stderr"][:500],
            "run_rc": run_res["returncode"] if run_res else None,
            "run_sec": run_res["elapsed_sec"] if run_res else None,
            "macros": macros,
            "omp_scaling": parsed_scale,
            "ram_1gib_bench": ram_bench,
            "run_stderr": run_res["stderr"][:500] if run_res else None,
        }


def test_tpu_jax():
    out = {
        "jax_available": False,
        "devices": [],
        "x64_enabled": None,
        "benchmarks": {},
        "errors": [],
    }
    try:
        import jax
        import jax.numpy as jnp
        out["jax_available"] = True
        out["jax_version"] = getattr(jax, "__version__", None)
        out["default_backend"] = jax.default_backend()
        try:
            jax.config.update("jax_enable_x64", True)
            out["x64_enabled"] = bool(jax.config.jax_enable_x64)
        except Exception as e:
            out["errors"].append(f"x64_config: {e!r}")

        devs = jax.devices()
        out["device_count"] = len(devs)
        out["local_device_count"] = jax.local_device_count()
        for d in devs:
            dinfo = {
                "id": d.id,
                "platform": d.platform,
                "device_kind": getattr(d, "device_kind", None),
                "coords": str(getattr(d, "coords", None)),
                "core_on_chip": getattr(d, "core_on_chip", None),
            }
            try:
                ms = d.memory_stats()
                if ms:
                    dinfo["memory_stats"] = {
                        k: v for k, v in ms.items()
                        if k in ("bytes_limit", "bytes_in_use", "peak_bytes_in_use", "pool_bytes")
                    }
                    if "bytes_limit" in ms:
                        dinfo["hbm_GiB"] = round(ms["bytes_limit"] / (1024 ** 3), 3)
            except Exception as e:
                dinfo["memory_stats_err"] = repr(e)
            out["devices"].append(dinfo)

        # Single-chip & multi-chip benchmarks on TPU (keep small so JIT + run < 15s)
        N = 4 * 1024 * 1024  # 4M elements per chip
        ITERS = 20

        # 1. int32 / uint32 elementwise (+, -, *)
        try:
            @jax.jit
            def bench_i32(x, y):
                def body(_, carry):
                    a, b = carry
                    c = a * b + a - b
                    return (c, a + 1)
                return jax.lax.fori_loop(0, ITERS, body, (x, y))[0]

            x32 = jnp.arange(N, dtype=jnp.int32) + 3
            y32 = jnp.arange(N, dtype=jnp.int32) * 5 + 7
            t_c0 = time.perf_counter()
            r32 = bench_i32(x32, y32).block_until_ready()
            t_compile = time.perf_counter() - t_c0
            t0 = time.perf_counter()
            r32 = bench_i32(x32, y32).block_until_ready()
            dt = time.perf_counter() - t0
            # 3 ops/elem/iter (mul, add, sub) + 1 add
            gops = (N * ITERS * 4) / 1e9 / dt
            out["benchmarks"]["int32_1chip"] = {
                "N": N, "iters": ITERS, "compile_and_first_sec": round(t_compile, 4),
                "run_sec": round(dt, 5), "Gops_per_sec": round(gops, 3),
                "dtype_actual": str(r32.dtype), "sample": int(r32[0]),
            }
        except Exception as e:
            out["errors"].append(f"int32_1chip: {e!r}")

        # 2. uint64 / int64 elementwise (+, -, *, %)
        try:
            @jax.jit
            def bench_u64(x, y):
                def body(_, carry):
                    a, b = carry
                    c = (a * b) + a - b
                    return (c, a + jnp.uint64(1))
                return jax.lax.fori_loop(0, ITERS, body, (x, y))[0]

            x64 = jnp.arange(N, dtype=jnp.uint64) + jnp.uint64(1000000000003)
            y64 = jnp.arange(N, dtype=jnp.uint64) * jnp.uint64(5) + jnp.uint64(700000000007)
            t_c0 = time.perf_counter()
            r64 = bench_u64(x64, y64).block_until_ready()
            t_compile = time.perf_counter() - t_c0
            t0 = time.perf_counter()
            r64 = bench_u64(x64, y64).block_until_ready()
            dt = time.perf_counter() - t0
            gops = (N * ITERS * 4) / 1e9 / dt
            out["benchmarks"]["uint64_1chip"] = {
                "N": N, "iters": ITERS, "compile_and_first_sec": round(t_compile, 4),
                "run_sec": round(dt, 5), "Gops_per_sec": round(gops, 3),
                "dtype_actual": str(r64.dtype), "sample": int(r64[0]),
            }
        except Exception as e:
            out["errors"].append(f"uint64_1chip: {e!r}")

        # 3. int64 exact division/mod check
        try:
            @jax.jit
            def bench_i64_div(x, y):
                q = x // y
                rem = x % y
                return q + rem

            xd = jnp.arange(1, N + 1, dtype=jnp.int64) * jnp.int64(1000003)
            yd = jnp.arange(1, N + 1, dtype=jnp.int64) + jnp.int64(17)
            t_c0 = time.perf_counter()
            rd = bench_i64_div(xd, yd).block_until_ready()
            t_compile = time.perf_counter() - t_c0
            t0 = time.perf_counter()
            rd = bench_i64_div(xd, yd).block_until_ready()
            dt = time.perf_counter() - t0
            out["benchmarks"]["int64_divmod_1chip"] = {
                "N": N, "compile_and_first_sec": round(t_compile, 4),
                "run_sec": round(dt, 5), "Gdivmod_per_sec": round((N / 1e9) / dt, 4),
                "dtype_actual": str(rd.dtype), "sample": int(rd[0]),
            }
        except Exception as e:
            out["errors"].append(f"int64_divmod_1chip: {e!r}")

        # 4. Multi-chip pmap scaling (all chips) on int32 & uint64
        if len(devs) >= 2:
            try:
                ndev = len(devs)
                @jax.pmap
                def p_i32(x, y):
                    def body(_, carry):
                        a, b = carry
                        c = a * b + a - b
                        return (c, a + 1)
                    return jax.lax.fori_loop(0, ITERS, body, (x, y))[0]

                xs = jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32) + 3, (ndev, N))
                ys = jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32) * 5 + 7, (ndev, N))
                r = p_i32(xs, ys).block_until_ready()
                t0 = time.perf_counter()
                r = p_i32(xs, ys).block_until_ready()
                dt = time.perf_counter() - t0
                gops = (ndev * N * ITERS * 4) / 1e9 / dt
                out["benchmarks"]["int32_allchips_pmap"] = {
                    "chips": ndev, "N_per_chip": N, "iters": ITERS,
                    "run_sec": round(dt, 5), "Gops_per_sec": round(gops, 3),
                }
            except Exception as e:
                out["errors"].append(f"int32_pmap: {e!r}")

            try:
                ndev = len(devs)
                @jax.pmap
                def p_u64(x, y):
                    def body(_, carry):
                        a, b = carry
                        c = (a * b) + a - b
                        return (c, a + jnp.uint64(1))
                    return jax.lax.fori_loop(0, ITERS, body, (x, y))[0]

                xs = jnp.broadcast_to(jnp.arange(N, dtype=jnp.uint64) + jnp.uint64(1000000000003), (ndev, N))
                ys = jnp.broadcast_to(jnp.arange(N, dtype=jnp.uint64) * jnp.uint64(5) + jnp.uint64(700000000007), (ndev, N))
                r = p_u64(xs, ys).block_until_ready()
                t0 = time.perf_counter()
                r = p_u64(xs, ys).block_until_ready()
                dt = time.perf_counter() - t0
                gops = (ndev * N * ITERS * 4) / 1e9 / dt
                out["benchmarks"]["uint64_allchips_pmap"] = {
                    "chips": ndev, "N_per_chip": N, "iters": ITERS,
                    "run_sec": round(dt, 5), "Gops_per_sec": round(gops, 3),
                }
            except Exception as e:
                out["errors"].append(f"uint64_pmap: {e!r}")

        # 5. bfloat16 MXU matmul check (4096x4096 on 1 chip)
        try:
            M = 4096
            @jax.jit
            def mm(a, b):
                return jnp.matmul(a, b)
            a = jnp.ones((M, M), dtype=jnp.bfloat16)
            b = jnp.ones((M, M), dtype=jnp.bfloat16)
            _ = mm(a, b).block_until_ready()
            t0 = time.perf_counter()
            for _ in range(5):
                _ = mm(a, b).block_until_ready()
            dt = (time.perf_counter() - t0) / 5.0
            tflops = (2.0 * M * M * M) / 1e12 / dt
            out["benchmarks"]["bf16_matmul_4096_1chip"] = {
                "run_sec": round(dt, 6), "TFLOPS": round(tflops, 2),
            }
        except Exception as e:
            out["errors"].append(f"bf16_matmul: {e!r}")

    except Exception as e:
        out["errors"].append(f"jax_import_or_init: {e!r}")
    return out


def main():
    t0 = time.perf_counter()
    report = {
        "probe_type": "tpu_vm",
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
        "toolchains": check_toolchains(),
        "competition_input": check_competition_input(),
        "cpp_omp_and_ram": test_cpp_omp_and_ram(),
        "tpu_jax": test_tpu_jax(),
    }
    report["total_probe_sec"] = round(time.perf_counter() - t0, 3)

    out_path = Path("/kaggle/working/tpu_probe_result.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== TPU PROBE DONE in {report['total_probe_sec']}s ===", flush=True)
    print(json.dumps({
        "cpu_count": report["cpu"]["os_cpu_count"],
        "sched_affinity": report["cpu"]["sched_affinity_cores"],
        "model": report["cpu"]["model_name"],
        "avx2": report["cpu"]["flags"].get("avx2"),
        "avx512f": report["cpu"]["flags"].get("avx512f"),
        "mem_total_GiB": report["memory"].get("MemTotal_GiB"),
        "mem_avail_GiB": report["memory"].get("MemAvailable_GiB"),
        "cgroup_mem": report["memory"].get("memory.max_GiB") or report["memory"].get("memory.max"),
        "tpu_devices": len(report["tpu_jax"].get("devices", [])),
        "tpu_kind": report["tpu_jax"]["devices"][0]["device_kind"] if report["tpu_jax"].get("devices") else None,
        "tpu_hbm_GiB": report["tpu_jax"]["devices"][0].get("hbm_GiB") if report["tpu_jax"].get("devices") else None,
        "omp_max_threads": report["cpp_omp_and_ram"].get("macros", {}).get("MAX_THREADS"),
        "total_probe_sec": report["total_probe_sec"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
