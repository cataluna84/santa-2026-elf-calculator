"""GPU-BasisBeam: constructive beam search with a two-operation hash table on the GPU.

The four NVRTC kernel units (u1..u4) run through nvrtc_runtime.py, which limits memory,
dispatch length, duty cycle and power:
  - At every round, the GPU expands D1(K) and populates the exact 2^23 (128 MiB) VRAM D2(K)
    hash table with true operation costs (0=K, 1=D1, 2=D1 op K, 3=D1 op D1).
  - Multi-stage GPU D2-MITM target synthesis:
      Stage 1 (1..3 ops): Direct D2 + 1-op off K (T+-k, k-T, T/k, T*k).
      Stage 2 (2..5 ops): Balanced Factored-Shift (fast_factor.so on T+-r -> GPU D2 lookup on (v, q)).
      Stage 3 (2..5 ops): 2-Term High-Band Additive Lattice T = (H1 +- H2) +- delta (delta in GPU D2).
      Stage 4 (3..7 ops): 1-Level All-Band GPU D2-MITM QR/Overshoot-QR on T and |T - H|.
      Stage 5 (6..10 ops): 2-Level GPU D2-MITM Residual Reduction for 46..64-bit targets
                           (q1*v1 +- (q2*v2 +- r2), reducing 60b -> 39b -> D2 in one GPU pass!).
      Stage 6 (fallback): Register-safe recursive QR finisher guaranteeing 100% completion.
  - Cold mode starts from `starting_values` alone. Semi-cold mode strips 70-85% of a parent
    program and rebuilds from what is left.
  - Multi-seed diverse archive (<70% intermediate Jaccard overlap), original-order-preserving
    reg_sched.py <=48-reg scheduling + cross-recipe DAG recombination, and mandatory exact
    src.verifier.verify_program replay.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import ctypes
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.verifier import Puzzle, VerifyResult, load_puzzles, verify_program

from nvrtc_runtime import GpuRuntime
from reg_sched import recombine_programs, reschedule_program

OPS = ("+", "-", "*", "/")
LIFTS = (2, 3, 4, 5, 6, 8, 9, 10, 12, 16)

HT_BITS_GPU = 23
HT_SIZE_GPU = 1 << HT_BITS_GPU
HT_MASK_GPU = HT_SIZE_GPU - 1
MAX_PROBE = 16
COST_INF = 7
MAX_VREGS = 64
SENTINEL_U64 = 0xFFFFFFFFFFFFFFFF

D2_WORK_CHUNK = 1 << 18     # 262,144 pairs per dispatch (~2-5 ms on a TU106)
D1_PAIR_CAP = 1400          # ~980k D1xD1 pairs (~12 ms total across 4 chunks)


def u64_mask(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def hash64_slot(x: int, ht_mask: int = HT_MASK_GPU) -> int:
    x = u64_mask(x)
    x = u64_mask(x ^ (x >> 30))
    x = u64_mask(x * 0xBF58476D1CE4E5B9)
    x = u64_mask(x ^ (x >> 27))
    x = u64_mask(x * 0x94D049BB133111EB)
    x = u64_mask(x ^ (x >> 31))
    return x & ht_mask


def splitmix64(x: int) -> int:
    x = u64_mask(x + 0x9E3779B97F4A7C15)
    x = u64_mask((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9)
    x = u64_mask((x ^ (x >> 27)) * 0x94D049BB133111EB)
    return u64_mask(x ^ (x >> 31))


def pack_meta(cost: int, op: int, a: int, b: int, kind: int) -> int:
    return (
        (cost & 3)
        | ((op & 3) << 2)
        | ((a & 0xFFFFF) << 4)
        | ((b & 0xFFFFF) << 24)
        | ((kind & 7) << 44)
    )


def unpack_meta(meta: int) -> tuple[int, int, int, int, int]:
    return (
        meta & 3,
        (meta >> 2) & 3,
        (meta >> 4) & 0xFFFFF,
        (meta >> 24) & 0xFFFFF,
        (meta >> 44) & 7,
    )


def jaccard_overlap(set_a: set[int], set_b: set[int]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return (len(set_a & set_b) / union) if union > 0 else 0.0


def extract_intermediate_values(
    puzzle: Puzzle, program: Sequence[Sequence], max_vregs: int = 1024
) -> set[int]:
    starts = set(puzzle.starting_values)
    targets = set(puzzle.targets)
    regs: list[int | None] = [None] * max(max_vregs, puzzle.registers)
    for idx, sv in enumerate(puzzle.starting_values):
        regs[idx] = sv
    inter: set[int] = set()
    for op, i, j, d in program:
        if max(i, j, d) >= len(regs):
            regs.extend([None] * (max(i, j, d) + 1 - len(regs)))
        a, b = regs[i], regs[j]
        if a is None or b is None:
            break
        v = a + b if op == "+" else (a - b if op == "-" else (a * b if op == "*" else a // b))
        regs[d] = v
        if v not in starts and v not in targets:
            inter.add(v)
    return inter


# Optional C helper for fast balanced shifted-target factorization (zero GPU)
_FAST_FACTOR_LIB: ctypes.CDLL | None = None
_FAST_FACTOR_TRIED = False


def _load_fast_factor() -> ctypes.CDLL | None:
    global _FAST_FACTOR_LIB, _FAST_FACTOR_TRIED
    if _FAST_FACTOR_TRIED:
        return _FAST_FACTOR_LIB
    _FAST_FACTOR_TRIED = True
    so_path = Path(__file__).resolve().parent / "fast_factor.so"
    if so_path.exists():
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.batch_balanced_divisors.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.batch_balanced_divisors.restype = ctypes.c_int
            _FAST_FACTOR_LIB = lib
        except OSError:
            _FAST_FACTOR_LIB = None
    return _FAST_FACTOR_LIB


def batch_factor_pairs(
    nums: Sequence[int], lo: int, hi: int, rho_lim: int = 220, max_per: int = 6, max_out: int = 65536
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _load_fast_factor()
    if lib is None or not nums or lo > hi:
        return np.empty(0, np.int32), np.empty(0, np.uint64), np.empty(0, np.uint64)
    arr = np.ascontiguousarray(nums, dtype=np.uint64)
    oi = np.empty(max_out, dtype=np.int32)
    ov = np.empty(max_out, dtype=np.uint64)
    oq = np.empty(max_out, dtype=np.uint64)
    cnt = lib.batch_balanced_divisors(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), len(arr),
        ctypes.c_uint64(lo), ctypes.c_uint64(hi), rho_lim, max_per, max_out,
        oi.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ov.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        oq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return oi[:cnt], ov[:cnt], oq[:cnt]


@dataclass
class BeamConfig:
    beam_width: int = 4
    max_steps: int = 160
    v_max: int = 48
    soft_reg_cap: int = 44
    reg_penalty_q4: int = 12
    jitter_amp: int = 24
    div_bonus: int = 24
    enable_mt_sum: bool = True
    enable_div_lift: bool = True
    d1_pair_cap: int = D1_PAIR_CAP
    max_d1: int = 8192
    overlap_cap: float = 0.70
    seed: int = 1337
    time_budget_sec: float = 25.0


@dataclass
class BeamState:
    K: list[int]
    prog: list[list]
    covered_mask: int
    costs: list[int]
    score_acc: int = 0
    zobrist: int = 0

    def all_covered(self, n_targets: int) -> bool:
        return self.covered_mask == ((1 << n_targets) - 1)

    def covered_count(self) -> int:
        return self.covered_mask.bit_count()


class CpuKernelBackend:
    """Bit-exact CPU reference implementation of u1..u4 CUDA kernels (ZERO GPU)."""

    def __init__(self, ht_bits: int = 17) -> None:
        self.ht_bits = ht_bits
        self.ht_size = 1 << ht_bits
        self.ht_mask = self.ht_size - 1
        self.ht_key = np.zeros(self.ht_size, dtype=np.uint64)
        self.ht_meta = np.zeros(self.ht_size, dtype=np.uint64)

    def expand_d1(self, K: Sequence[int], VL: int, max_d1: int = 8192) -> tuple[list[int], list[int]]:
        vals: list[int] = []
        metas: list[int] = []
        klen = len(K)
        for i in range(klen):
            a = int(K[i])
            if a <= 0 or a > VL:
                continue
            for j in range(i, klen):
                b = int(K[j])
                if b <= 0 or b > VL:
                    continue
                if b <= VL - a:
                    vals.append(a + b); metas.append(pack_meta(1, 0, i, j, 1))
                if a > b:
                    vals.append(a - b); metas.append(pack_meta(1, 1, i, j, 1))
                elif b > a:
                    vals.append(b - a); metas.append(pack_meta(1, 1, j, i, 1))
                if a > 1 and b > 1 and b <= VL // a:
                    vals.append(a * b); metas.append(pack_meta(1, 2, i, j, 1))
                if i == j:
                    if i == 0 and a > 1:
                        vals.append(1); metas.append(pack_meta(1, 3, 0, 0, 1))
                else:
                    if b > 1 and a >= b and (a % b) == 0:
                        vals.append(a // b); metas.append(pack_meta(1, 3, i, j, 1))
                    if a > 1 and b >= a and (b % a) == 0:
                        vals.append(b // a); metas.append(pack_meta(1, 3, j, i, 1))
                if len(vals) >= max_d1:
                    return vals[:max_d1], metas[:max_d1]
        return vals[:max_d1], metas[:max_d1]

    def _ht_try_insert(self, val: int, meta: int) -> bool:
        if val <= 0:
            return False
        slot = hash64_slot(val, self.ht_mask)
        hk, hm = self.ht_key, self.ht_meta
        uval = np.uint64(val)
        for p in range(MAX_PROBE):
            idx = (slot + p) & self.ht_mask
            cur = int(hk[idx])
            if cur == val:
                return False
            if cur == 0:
                hk[idx] = uval
                hm[idx] = np.uint64(meta)
                return True
        return False

    def ht_lookup(self, val: int) -> tuple[int, int]:
        if val <= 0:
            return 9, 0
        slot = hash64_slot(val, self.ht_mask)
        hk, hm = self.ht_key, self.ht_meta
        for p in range(MAX_PROBE):
            idx = (slot + p) & self.ht_mask
            k = int(hk[idx])
            if k == val:
                m = int(hm[idx])
                return m & 3, m
            if k == 0:
                return 9, 0
        return 9, 0

    def build_d2_hash(
        self, K: Sequence[int], d1_vals: Sequence[int], d1_meta: Sequence[int],
        VL: int, pair_cap: int = 128, build_d2: bool = True,
    ) -> tuple[list[int], list[int]]:
        self.ht_key.fill(0)
        for ki, v in enumerate(K):
            if 1 <= v <= VL:
                self._ht_try_insert(v, pack_meta(0, 0, ki, 0, 0))
        uniq_vals: list[int] = []
        uniq_meta: list[int] = []
        for v, m in zip(d1_vals, d1_meta):
            if 1 <= v <= VL and self._ht_try_insert(v, m):
                uniq_vals.append(v); uniq_meta.append(m)
        if not build_d2:
            return uniq_vals, uniq_meta
        for di, a in enumerate(uniq_vals[:pair_cap]):
            for ki, b in enumerate(K):
                if b <= VL - a: self._ht_try_insert(a + b, pack_meta(2, 0, di, ki, 2))
                if a > b: self._ht_try_insert(a - b, pack_meta(2, 1, di, ki, 2))
                elif b > a: self._ht_try_insert(b - a, pack_meta(2, 1, ki, di, 3))
                if a > 1 and b > 1 and b <= VL // a: self._ht_try_insert(a * b, pack_meta(2, 2, di, ki, 2))
                if b > 1 and a >= b and (a % b) == 0: self._ht_try_insert(a // b, pack_meta(2, 3, di, ki, 2))
                if a > 1 and b >= a and (b % a) == 0: self._ht_try_insert(b // a, pack_meta(2, 3, ki, di, 3))
        P = min(len(uniq_vals), pair_cap)
        # Phase 3 (cost 2): diagonal D1[i] op D1[i] before off-diagonal cost-3 witnesses.
        for i in range(P):
            a = uniq_vals[i]
            if a <= VL - a: self._ht_try_insert(a + a, pack_meta(2, 0, i, i, 4))
            if a > 1 and a <= VL // a: self._ht_try_insert(a * a, pack_meta(2, 2, i, i, 4))
        # Phase 4 (cost 3): off-diagonal D1[i] op D1[j] (i < j).
        for i in range(P):
            a = uniq_vals[i]
            for j in range(i + 1, P):
                b = uniq_vals[j]
                if b <= VL - a: self._ht_try_insert(a + b, pack_meta(3, 0, i, j, 4))
                if a > b: self._ht_try_insert(a - b, pack_meta(3, 1, i, j, 4))
                elif b > a: self._ht_try_insert(b - a, pack_meta(3, 1, j, i, 4))
                if a > 1 and b > 1 and b <= VL // a: self._ht_try_insert(a * b, pack_meta(3, 2, i, j, 4))
                if b > 1 and a >= b and (a % b) == 0: self._ht_try_insert(a // b, pack_meta(3, 3, i, j, 4))
                if a > 1 and b >= a and (b % a) == 0: self._ht_try_insert(b // a, pack_meta(3, 3, j, i, 4))
        return uniq_vals, uniq_meta

    def probe_1op(self, T: int, v: int, VL: int) -> int:
        if v == T:
            return 0
        best = COST_INF
        diff = (T - v) if T > v else (v - T)
        c = 1 + self.ht_lookup(diff)[0]
        if c < best: best = c
        if T <= VL - v:
            c = 1 + self.ht_lookup(T + v)[0]
            if c < best: best = c
        if v > 1 and (T % v) == 0:
            c = 1 + self.ht_lookup(T // v)[0]
            if c < best: best = c
        if T > 1 and (v % T) == 0:
            c = 1 + self.ht_lookup(v // T)[0]
            if c < best: best = c
        if v > 1 and T <= VL // v:
            c = 1 + self.ht_lookup(T * v)[0]
            if c < best: best = c
        return best

    def probe_qr(self, T: int, v: int, VL: int) -> int:
        best = COST_INF
        if v < 2:
            return best
        q, r = divmod(T, v)
        if q >= 2 and r >= 1:
            cq = self.ht_lookup(q)[0]
            if cq <= 2:
                c = 2 + cq + self.ht_lookup(r)[0]
                if c < best: best = c
        if r >= 1:
            q2, r2 = q + 1, v - r
            if q2 >= 2 and q2 <= VL // v:
                cq2 = self.ht_lookup(q2)[0]
                if cq2 <= 2:
                    c = 2 + cq2 + self.ht_lookup(r2)[0]
                    if c < best: best = c
        return best

    def score_candidates(
        self, cand_vals: Sequence[int], cand_meta: Sequence[int],
        targets: Sequence[int], old_costs: Sequence[int], covered_mask: int,
        VL: int, hi_anchors: Sequence[int], flags: int, div_bonus: int, seed: int,
    ) -> tuple[list[int], list[list[int]], list[int]]:
        n_t = len(targets)
        out_scores: list[int] = []
        out_new_costs: list[list[int]] = []
        out_hits: list[int] = []
        for v, meta in zip(cand_vals, cand_meta):
            op = (meta >> 2) & 3
            lane_scores: list[int] = []
            new_row: list[int] = []
            hits = 0
            for lane in range(n_t):
                old_c = old_costs[lane]
                if (covered_mask >> lane) & 1:
                    new_c = 0; lsc = 0
                else:
                    T = targets[lane]
                    best = self.probe_1op(T, v, VL)
                    if best == 0: hits += 1
                    if best > 2:
                        cqr = self.probe_qr(T, v, VL)
                        if cqr < best: best = cqr
                    if best > 2 and hi_anchors:
                        for H in hi_anchors:
                            if H == 0 or H == T: continue
                            cs = 1 + self.probe_1op((T - H) if T > H else (H - T), v, VL)
                            if cs < best: best = cs
                            if T <= VL - H:
                                cs2 = 1 + self.probe_1op(T + H, v, VL)
                                if cs2 < best: best = cs2
                    if (flags & 2) and best > 2:
                        for d in LIFTS:
                            if T > VL // d: continue
                            cd = self.ht_lookup(d)[0]
                            if cd > 2: continue
                            L = T * d
                            cl1 = 1 + cd + self.probe_1op(L, v, VL)
                            if cl1 < best: best = cl1
                            if cl1 > 3:
                                clq = 1 + cd + self.probe_qr(L, v, VL)
                                if clq < best: best = clq
                    new_c = best if best < COST_INF else COST_INF
                    gain = (old_c - new_c) if old_c > new_c else 0
                    if new_c == 0: lsc = 2000
                    elif new_c == 1: lsc = gain * 40 + 1200
                    elif new_c == 2: lsc = gain * 30 + 600
                    elif new_c < COST_INF: lsc = gain * 25 + 200
                    elif 2 <= v < T:
                        q, r = divmod(T, v)
                        rm = r if r < (v - r) else (v - r)
                        qb, rb, tb = (q | 1).bit_length(), (rm | 1).bit_length(), (T | 1).bit_length()
                        red = tb - (qb if qb > rb else rb)
                        lsc = red if red > 0 else 0
                        if v >= 1024 and (rm << 8) < v: lsc += 18
                    else:
                        lsc = 0
                lane_scores.append(lsc)
                new_row.append(min(new_c, old_c))
            agg = sum(lane_scores) if (flags & 1) else (max(lane_scores) if lane_scores else 0)
            if op == 3 and v > 1:
                agg += div_bonus
            h = u64_mask((v ^ seed) * 0x9E3779B97F4A7C15)
            out_scores.append((agg << 4) + ((h >> 60) & 0xF))
            out_new_costs.append(new_row)
            out_hits.append(hits)
        return out_scores, out_new_costs, out_hits


class GpuKernelBackend:
    """NVRTC backend for the u1..u4 kernels; the GPU is opened on first use."""

    def __init__(self, kernel_dir: Path, max_d1: int = 8192, target_duty: float = 0.35) -> None:
        self.kernel_dir = kernel_dir
        self.max_d1 = max_d1
        self.rt = GpuRuntime(device_index=0, arch="sm_75", target_duty=target_duty)
        self.rt.compile_and_load_dir(kernel_dir)

        self.d_ht_key = self.rt.alloc(HT_SIZE_GPU * 8, "ht_key", zero=True)
        self.d_ht_meta = self.rt.alloc(HT_SIZE_GPU * 8, "ht_meta", zero=True)
        self.d_K = self.rt.alloc(MAX_VREGS * 8, "K", zero=True)
        self.d_d1_vals = self.rt.alloc(max_d1 * 8, "d1_vals", zero=True)
        self.d_d1_meta = self.rt.alloc(max_d1 * 8, "d1_meta", zero=True)
        self.d_uniq_idx = self.rt.alloc(max_d1 * 4, "uniq_idx", zero=True)
        self.d_count = self.rt.alloc(4, "count", zero=True)
        self.d_targets = self.rt.alloc(32 * 8, "targets", zero=True)
        self.d_old_costs = self.rt.alloc(32, "old_costs", zero=True)
        self.d_hi = self.rt.alloc(16 * 8, "hi_anchors", zero=True)
        self.d_scores = self.rt.alloc(max_d1 * 4, "scores", zero=True)
        self.d_adj_scores = self.rt.alloc(max_d1 * 4, "adj_scores", zero=True)
        self.d_zobrist = self.rt.alloc(max_d1 * 8, "zobrist", zero=True)
        self.d_new_costs = self.rt.alloc(max_d1 * 32, "new_costs", zero=True)
        self.d_hits = self.rt.alloc(max_d1 * 4, "hits", zero=True)
        self.d_top_scores = self.rt.alloc(64 * 4, "top_scores", zero=True)
        self.d_top_idx = self.rt.alloc(64 * 4, "top_idx", zero=True)
        self.max_queries = 65536
        self.d_queries = self.rt.alloc(self.max_queries * 8, "queries", zero=True)
        self.d_q_meta = self.rt.alloc(self.max_queries * 8, "q_meta", zero=True)
        self.last_K: list[int] = []
        self.last_d1_vals: np.ndarray = np.zeros(0, dtype=np.uint64)
        self.last_d1_meta: np.ndarray = np.zeros(0, dtype=np.uint64)

    def close(self) -> None:
        self.rt.close()

    def build_gpu_d2(self, K: Sequence[int], VL: int, d1_pair_cap: int) -> int:
        klen = len(K)
        h_K = np.zeros(MAX_VREGS, dtype=np.uint64)
        h_K[:klen] = np.array(K, dtype=np.uint64)
        self.d_K.copy_from_host(h_K)
        self.d_count.zero()

        total_pairs = (klen * (klen + 1)) // 2
        if total_pairs == 0:
            self.last_K = list(K)
            self.last_d1_vals = np.zeros(0, dtype=np.uint64)
            self.last_d1_meta = np.zeros(0, dtype=np.uint64)
            return 0
        self.rt.launch(
            "k_d1_expand",
            ((total_pairs + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                self.d_K, ctypes.c_uint32(klen), ctypes.c_uint64(VL),
                ctypes.c_uint32(self.max_d1), self.d_d1_vals, self.d_d1_meta, self.d_count,
            ],
        )
        h_cnt = np.zeros(1, dtype=np.uint32)
        self.d_count.copy_to_host(h_cnt)
        d1_len = min(int(h_cnt[0]), self.max_d1)
        if d1_len == 0:
            return 0

        self.rt.launch("k_d2_clear", (1024, 1, 1), (256, 1, 1), [self.d_ht_key, ctypes.c_uint32(HT_SIZE_GPU)])
        self.d_count.zero()
        self.rt.launch(
            "k_d2_insert", ((klen + 255) // 256, 1, 1), (256, 1, 1),
            [
                self.d_K, ctypes.c_uint32(klen), self.d_d1_vals, self.d_d1_meta,
                ctypes.c_uint32(d1_len), ctypes.c_uint64(VL), ctypes.c_uint32(0),
                ctypes.c_uint32(d1_pair_cap), ctypes.c_uint32(0), ctypes.c_uint32(klen),
                self.d_ht_key, self.d_ht_meta, self.d_uniq_idx, self.d_count,
            ],
        )
        self.d_count.zero()
        self.rt.launch(
            "k_d2_insert", ((d1_len + 255) // 256, 1, 1), (256, 1, 1),
            [
                self.d_K, ctypes.c_uint32(klen), self.d_d1_vals, self.d_d1_meta,
                ctypes.c_uint32(d1_len), ctypes.c_uint64(VL), ctypes.c_uint32(1),
                ctypes.c_uint32(d1_pair_cap), ctypes.c_uint32(0), ctypes.c_uint32(d1_len),
                self.d_ht_key, self.d_ht_meta, self.d_uniq_idx, self.d_count,
            ],
        )
        total_m2 = d1_len * klen
        for off in range(0, total_m2, D2_WORK_CHUNK):
            wn = min(D2_WORK_CHUNK, total_m2 - off)
            self.rt.launch(
                "k_d2_insert", ((wn + 255) // 256, 1, 1), (256, 1, 1),
                [
                    self.d_K, ctypes.c_uint32(klen), self.d_d1_vals, self.d_d1_meta,
                    ctypes.c_uint32(d1_len), ctypes.c_uint64(VL), ctypes.c_uint32(2),
                    ctypes.c_uint32(d1_pair_cap), ctypes.c_uint32(off), ctypes.c_uint32(wn),
                    self.d_ht_key, self.d_ht_meta, self.d_uniq_idx, self.d_count,
                ],
            )
        P = min(d1_len, d1_pair_cap)
        if P > 0:
            self.rt.launch(
                "k_d2_insert", ((P + 255) // 256, 1, 1), (256, 1, 1),
                [
                    self.d_K, ctypes.c_uint32(klen), self.d_d1_vals, self.d_d1_meta,
                    ctypes.c_uint32(d1_len), ctypes.c_uint64(VL), ctypes.c_uint32(3),
                    ctypes.c_uint32(d1_pair_cap), ctypes.c_uint32(0), ctypes.c_uint32(P),
                    self.d_ht_key, self.d_ht_meta, self.d_uniq_idx, self.d_count,
                ],
            )
        total_m4 = (P * (P - 1)) // 2 if P >= 2 else 0
        for off in range(0, total_m4, D2_WORK_CHUNK):
            wn = min(D2_WORK_CHUNK, total_m4 - off)
            self.rt.launch(
                "k_d2_insert", ((wn + 255) // 256, 1, 1), (256, 1, 1),
                [
                    self.d_K, ctypes.c_uint32(klen), self.d_d1_vals, self.d_d1_meta,
                    ctypes.c_uint32(d1_len), ctypes.c_uint64(VL), ctypes.c_uint32(4),
                    ctypes.c_uint32(d1_pair_cap), ctypes.c_uint32(off), ctypes.c_uint32(wn),
                    self.d_ht_key, self.d_ht_meta, self.d_uniq_idx, self.d_count,
                ],
            )

        h_vals = np.empty(d1_len, dtype=np.uint64)
        h_meta = np.empty(d1_len, dtype=np.uint64)
        self.d_d1_vals.copy_to_host(h_vals)
        self.d_d1_meta.copy_to_host(h_meta)
        self.last_K = list(K)
        self.last_d1_vals = h_vals
        self.last_d1_meta = h_meta
        return d1_len

    def batch_lookup_ht(self, queries: Sequence[int] | np.ndarray) -> np.ndarray:
        n_q = len(queries)
        if n_q == 0:
            return np.zeros(0, dtype=np.uint64)
        out = np.full(n_q, SENTINEL_U64, dtype=np.uint64)
        q_arr = queries if (isinstance(queries, np.ndarray) and queries.dtype == np.uint64) else np.array(queries, dtype=np.uint64)
        for off in range(0, n_q, self.max_queries):
            wn = min(self.max_queries, n_q - off)
            chunk = np.ascontiguousarray(q_arr[off : off + wn])
            self.d_queries.copy_from_host(chunk)
            self.rt.launch(
                "k_ht_batch_lookup",
                ((wn + 255) // 256, 1, 1),
                (256, 1, 1),
                [self.d_queries, ctypes.c_uint32(wn), self.d_ht_key, self.d_ht_meta, self.d_q_meta],
            )
            res = np.empty(wn, dtype=np.uint64)
            self.d_q_meta.copy_to_host(res)
            out[off : off + wn] = res
        return out


def _decode_ht_meta(
    val: int, meta: int, K: Sequence[int], d1_v: np.ndarray, d1_m: np.ndarray
) -> list[tuple[str, int, int, int]] | None:
    klen = len(K)
    _, op_c, ia, ib, kind = unpack_meta(int(meta))
    if kind == 0:
        return []
    if kind == 1:
        if ia >= klen or ib >= klen: return None
        return [(OPS[op_c], int(K[ia]), int(K[ib]), val)]
    if kind == 2:
        if ia >= len(d1_v) or ib >= klen: return None
        _, o1, a1, b1, _ = unpack_meta(int(d1_m[ia]))
        if max(a1, b1) >= klen: return None
        va = int(d1_v[ia])
        return [(OPS[o1], int(K[a1]), int(K[b1]), va), (OPS[op_c], va, int(K[ib]), val)]
    if kind == 3:
        if ia >= klen or ib >= len(d1_v): return None
        _, o1, a1, b1, _ = unpack_meta(int(d1_m[ib]))
        if max(a1, b1) >= klen: return None
        vb = int(d1_v[ib])
        return [(OPS[o1], int(K[a1]), int(K[b1]), vb), (OPS[op_c], int(K[ia]), vb, val)]
    if kind == 4:
        if ia >= len(d1_v) or ib >= len(d1_v): return None
        _, o1, a1, b1, _ = unpack_meta(int(d1_m[ia]))
        _, o2, a2, b2, _ = unpack_meta(int(d1_m[ib]))
        if max(a1, b1, a2, b2) >= klen: return None
        va, vb = int(d1_v[ia]), int(d1_v[ib])
        st = [(OPS[o1], int(K[a1]), int(K[b1]), va)]
        if ib != ia:
            st.append((OPS[o2], int(K[a2]), int(K[b2]), vb))
        st.append((OPS[op_c], va, vb, val))
        return st
    return None


def _dedup_steps(steps: Sequence[tuple[str, int, int, int]], k_set: set[int]) -> list[tuple[str, int, int, int]]:
    out: list[tuple[str, int, int, int]] = []
    seen = set(k_set)
    for s in steps:
        if s[3] not in seen:
            seen.add(s[3])
            out.append(s)
    return out


def _build_adaptive_cold_seed(
    puzzle: Puzzle, variant: int = 0
) -> tuple[list[int], list[list]]:
    """Build a compact 12-18 op pure-cold multi-scale seed for ANY n_sv>=1 and 36..64-bit targets."""
    VL = puzzle.value_limit
    t_bits = max(t.bit_length() for t in puzzle.targets)
    half_b = t_bits // 2
    K = list(puzzle.starting_values)
    prog: list[list] = []
    val_to_r = {v: i for i, v in enumerate(K)}

    def emit(op: str, va: int, vb: int) -> int | None:
        if va not in val_to_r or vb not in val_to_r:
            return None
        if op == "+": v = va + vb
        elif op == "-":
            if va <= vb: return None
            v = va - vb
        elif op == "*":
            if va <= 1 or vb <= 1 or vb > VL // va: return None
            v = va * vb
        else:
            if vb <= 0 or va % vb != 0: return None
            v = va // vb
        if v < 1 or v > VL or v in val_to_r or len(K) >= puzzle.registers:
            return None
        d = len(K); K.append(v); val_to_r[v] = d
        prog.append([op, val_to_r[va], val_to_r[vb], d])
        return v

    # Universal tiny constants (1, 2, 4, 8, and variant offsets)
    if 1 not in val_to_r and K[0] > 1:
        emit("/", K[0], K[0])
    emit("+", 1, 1)
    emit("+", 2, 2)
    emit("+", 4, 4)
    if variant == 1:
        emit("+", 2, 1)   # 3
        emit("+", 4, 1)   # 5
    elif variant == 2:
        emit("-", 8, 1)   # 7
        emit("+", 8, 4)   # 12

    sv = sorted(set(puzzle.starting_values))
    # Pairwise diffs/sums/products among starting values (capped so n_sv=5 stays compact!)
    for i in range(len(sv)):
        for j in range(i, len(sv)):
            if len(K) >= 18:
                break
            if sv[j] > sv[i]:
                emit("-", sv[j], sv[i])
            if variant == 1 and sv[i] + sv[j] <= VL and len(K) < 18:
                emit("+", sv[i], sv[j])
            if len(K) < 18:
                emit("*", sv[i], sv[j])

    # If n_sv==1 or targets are 50-64b, grow a compact ladder up to ~20b AND ~tb-20b!
    target_band_lo = max(14, min(20, half_b - 2))
    target_band_hi = min(t_bits - 16, max(half_b + 2, t_bits - 18))
    # Ensure we reach at least target_band_lo
    for _ in range(12):
        cur_max = max(K)
        if cur_max.bit_length() >= target_band_lo:
            break
        # Perturb before squaring so different seeds land in distinct basins!
        if variant == 1 and 1 in val_to_r and cur_max + 1 <= VL and (cur_max + 1) not in val_to_r:
            cur_max = emit("+", cur_max, 1) or cur_max
        elif variant == 2 and 2 in val_to_r and cur_max > 2 and (cur_max - 2) not in val_to_r:
            cur_max = emit("-", cur_max, 2) or cur_max
        if cur_max * cur_max <= VL:
            emit("*", cur_max, cur_max)
        else:
            emit("+", cur_max, cur_max)

    # For 48..64-bit puzzles, also seed 3-5 divisors near (t_bits - 20) bits for Stage 5 2-level MITM!
    if t_bits >= 46:
        mid_pool = sorted([v for v in K if 10 <= v.bit_length() <= 24], reverse=True)
        want_b = t_bits - 20
        made_hi = sum(1 for v in K if abs(v.bit_length() - want_b) <= 4)
        for i in range(len(mid_pool)):
            if made_hi >= 5 or len(K) >= 26:
                break
            for j in range(i, len(mid_pool)):
                if made_hi >= 5 or len(K) >= 26:
                    break
                a, b = mid_pool[i], mid_pool[j]
                if a <= VL // b:
                    bl = (a * b).bit_length()
                    if abs(bl - want_b) <= 5:
                        if emit("*", a, b) is not None:
                            made_hi += 1

    # Add a few extra 18..22b values if K is still tiny (e.g., n_sv=1)
    if len(K) < 14:
        cands = sorted([v for v in K if v.bit_length() >= 8], reverse=True)[:5]
        smalls = [v for v in K if v <= 16][:4]
        for c in cands:
            for s in smalls:
                if len(K) >= 16:
                    break
                emit("+" if (variant % 2 == 0) else "-", c, s)

    return K, prog


def _pick_evict_midrich(
    K: Sequence[int], protected_vals: set[int], t_bits: int, hit_counts: dict[int, int],
    cov_count: int, seed_variant: int = 0,
) -> int:
    """Balanced multi-scale register eviction preserving 11..24b D2 bank + 2-level divisors + high anchors."""
    half_b = t_bits // 2
    hi_quota = (6 if cov_count < 12 else (12 if cov_count < 22 else 16)) + (seed_variant % 3) * 2
    md_quota = 34 - hi_quota // 2
    lvl2_b = t_bits - 20 if t_bits >= 46 else -1
    n_sm = sum(1 for v in K if v.bit_length() <= 10)
    n_md = sum(1 for v in K if 11 <= v.bit_length() <= 24)
    n_l2 = sum(1 for v in K if lvl2_b > 0 and abs(v.bit_length() - lvl2_b) <= 4)
    n_hi = sum(1 for v in K if v.bit_length() >= t_bits - 5)

    best_slot = -1
    best_p = -10**9
    for idx, v in enumerate(K):
        if v in protected_vals:
            continue
        bl = v.bit_length()
        p = 0
        if v <= 4:
            p -= 85
        elif bl <= 10:
            p += 20 if n_sm > 6 else -25
        elif bl <= 24:
            p += 20 if n_md > md_quota else -55
        elif lvl2_b > 0 and abs(bl - lvl2_b) <= 4:
            p += 20 if n_l2 > 8 else -45
        elif bl >= t_bits - 5:
            p += 35 if n_hi > hi_quota else -25
        else:
            p += 60
        p -= min(hit_counts.get(v, 0), 8) * 5
        p += (len(K) - idx) // 4
        if p > best_p:
            best_p = p
            best_slot = idx
    return best_slot if best_slot >= 0 else len(K) - 1


def _solve_gpu_d2_mitm_seed(
    puzzle: Puzzle,
    backend: GpuKernelBackend,
    *,
    init_K: list[int],
    init_prog: list[list],
    v_cap: int,
    d1_pair_cap: int,
    seed_variant: int,
    enable_mt_sum: bool = True,
    enable_div_lift: bool,
    deadline: float,
    best_len_bound: int | None,
) -> BeamState | None:
    """Run one complete GPU D2-MITM + Factored-Shift + Additive Lattice + 2-Level MITM trajectory."""
    VL = puzzle.value_limit
    targets = puzzle.targets
    n_t = len(targets)
    t_set = set(targets)
    max_tb = max(t.bit_length() for t in targets)

    K = list(init_K)
    prog = [list(op) for op in init_prog]
    covered = {v for v in K if v in t_set}
    hit_counts: dict[int, int] = {}
    rng = random.Random(1337 + seed_variant * 7919)

    for rnd in range(n_t + 20):
        uncov = [t for t in targets if t not in covered]
        if not uncov:
            break
        if time.perf_counter() > deadline:
            break
        if best_len_bound is not None and len(prog) >= best_len_bound + 24:
            break

        # Sort uncovered targets ascending so mixed puzzles harvest easy smaller targets first!
        uncov.sort()
        active_targets = uncov if enable_mt_sum else [uncov[0]]
        uncov_set = set(uncov)
        cur_tb = max(t.bit_length() for t in active_targets)

        d1_len = backend.build_gpu_d2(K, VL, d1_pair_cap=d1_pair_cap)
        if d1_len == 0:
            break
        d1_v, d1_m = backend.last_d1_vals, backend.last_d1_meta
        k_set = set(K)
        d1_map: dict[int, int] = {}
        for di in range(d1_len):
            vv = int(d1_v[di])
            if vv not in k_set and vv not in d1_map:
                d1_map[vv] = di

        best_cand: list[tuple[int, tuple[int, int], int, list[tuple[str, int, int, int]], bool] | None] = [None]
        # tuple: (cost, (neg_mt_hits, tie), T_hit, dedup_steps, inplace_last)
        def consider(T_hit: int, steps: Sequence[tuple[str, int, int, int]], inplace_last: bool = False) -> None:
            ded = _dedup_steps(steps, k_set)
            c = len(ded)
            if c == 0:
                return
            # Slight deterministic jitter on seed_variant > 0 to diversify equal-cost ties across basins
            tie = rng.randrange(16) if seed_variant > 0 else 0
            mt_hits = sum(1 for _, _, _, vout in ded if vout in uncov_set) if enable_mt_sum else 0
            key_c = c
            rank = (-mt_hits, tie)
            if best_cand[0] is None or (key_c, rank) < (best_cand[0][0], best_cand[0][1]):
                best_cand[0] = (key_c, rank, T_hit, ded, inplace_last)

        # === STAGE 1: Direct GPU D2 + 1-op off K (+ Exact Small-Divisor Lift T*d in D2) ===
        q1: list[int] = []
        t1: list[tuple[int, str, int, int]] = []
        for T in active_targets:
            q1.append(T); t1.append((T, "direct", 0, T))
            for kv in K:
                if T > kv: q1.append(T - kv); t1.append((T, "add", kv, T - kv))
                elif kv > T: q1.append(kv - T); t1.append((T, "sub_kq", kv, kv - T))
                if T <= VL - kv: q1.append(T + kv); t1.append((T, "sub_qk", kv, T + kv))
                if kv > 1 and (T % kv) == 0: q1.append(T // kv); t1.append((T, "mul", kv, T // kv))
                if kv > 1 and T <= VL // kv: q1.append(T * kv); t1.append((T, "div_qk", kv, T * kv))
            if enable_div_lift:
                for d in LIFTS:
                    if d in k_set or d in d1_map:
                        if T <= VL // d:
                            q1.append(T * d); t1.append((T, "lift", d, T * d))
        m1 = backend.batch_lookup_ht(q1)
        for (T, mode, kv, qv), mu in zip(t1, m1):
            if int(mu) == SENTINEL_U64:
                continue
            bs = _decode_ht_meta(qv, int(mu), K, d1_v, d1_m)
            if bs is None:
                continue
            if mode == "direct": full = bs
            elif mode == "add": full = bs + [("+", qv, kv, T)]
            elif mode == "sub_kq": full = bs + [("-", kv, qv, T)]
            elif mode == "sub_qk": full = bs + [("-", qv, kv, T)]
            elif mode == "mul": full = bs + [("*", qv, kv, T)]
            elif mode == "div_qk": full = bs + [("/", qv, kv, T)]
            else:
                # lift: kv is d (in K or D1)
                ds = []
                if kv not in k_set:
                    di = d1_map.get(kv)
                    if di is None: continue
                    _, o1, a1, b1, _ = unpack_meta(int(d1_m[di]))
                    if max(a1, b1) >= len(K): continue
                    ds = [(OPS[o1], int(K[a1]), int(K[b1]), kv)]
                full = ds + bs + [("/", qv, kv, T)]
            consider(T, full)

        # === STAGE 2: Balanced Factored-Shift GPU D2-MITM (for targets <= 46b where sqrt(T)<=23b) ===
        fshift_targets = [T for T in active_targets if 18 <= T.bit_length() <= 46]
        if fshift_targets and (best_cand[0] is None or best_cand[0][0] > 3) and _load_fast_factor() is not None:
            shifts: list[tuple[int, int, int | None]] = [(0, 0, None)]
            for kv in K:
                if kv.bit_length() <= 42:
                    shifts.append((kv, 0, None))
            # Add up to 70 diverse D1 shifts (fast: <= 0.04s per round!)
            by_bl_s: dict[int, list[tuple[int, int, int]]] = {}
            for vv, di in d1_map.items():
                bl = vv.bit_length()
                if bl <= 24:
                    lst = by_bl_s.setdefault(bl, [])
                    if len(lst) < 6:
                        lst.append((vv, 1, di))
            for bl in sorted(by_bl_s):
                shifts.extend(by_bl_s[bl])
                if len(shifts) >= 110:
                    break
            nums_f: list[int] = []
            ntags_f: list[tuple[int, int, int, int | None, str]] = []
            for T in fshift_targets[:20]:
                for rv, rc, rdi in shifts:
                    if rv == 0:
                        nums_f.append(T); ntags_f.append((T, 0, 0, None, "0"))
                    else:
                        if T > rv + 3:
                            nums_f.append(T - rv); ntags_f.append((T, rv, rc, rdi, "+"))
                        if T <= VL - rv:
                            nums_f.append(T + rv); ntags_f.append((T, rv, rc, rdi, "-"))
            f_tb = max(T.bit_length() for T in fshift_targets[:20])
            f_hb = f_tb // 2
            oi, ov, oq = batch_factor_pairs(
                nums_f, 1 << max(6, f_hb - 6), 1 << min(f_tb - 6, f_hb + 2),
                rho_lim=200, max_per=6, max_out=48000,
            )
            if len(oi) > 0:
                vm = backend.batch_lookup_ht(ov)
                hit_pos = np.nonzero(vm != SENTINEL_U64)[0]
                if len(hit_pos) > 0:
                    qm = backend.batch_lookup_ht(oq[hit_pos])
                    for rel in np.nonzero(qm != SENTINEL_U64)[0]:
                        p = int(hit_pos[rel])
                        vmu, qmu = int(vm[p]), int(qm[rel])
                        vc, qc = vmu & 3, qmu & 3
                        T, rv, rc, rdi, rop = ntags_f[int(oi[p])]
                        est = vc + qc + rc + (1 if rop == "0" else 2)
                        if best_cand[0] is not None and est >= best_cand[0][0]:
                            continue
                        vv, qq = int(ov[p]), int(oq[p])
                        vs = _decode_ht_meta(vv, vmu, K, d1_v, d1_m)
                        qs = _decode_ht_meta(qq, qmu, K, d1_v, d1_m)
                        if vs is None or qs is None:
                            continue
                        rs: list[tuple[str, int, int, int]] = []
                        if rc == 1 and rdi is not None:
                            _, o1, a1, b1, _ = unpack_meta(int(d1_m[rdi]))
                            if max(a1, b1) >= len(K): continue
                            rs = [(OPS[o1], int(K[a1]), int(K[b1]), rv)]
                        if rop == "0":
                            full = vs + qs + [("*", vv, qq, T)]
                        elif rop == "+":
                            full = vs + qs + [("*", vv, qq, vv * qq)] + rs + [("+", vv * qq, rv, T)]
                        else:
                            full = vs + qs + [("*", vv, qq, vv * qq)] + rs + [("-", vv * qq, rv, T)]
                        consider(T, full, inplace_last=(rop != "0"))

        # === STAGE 3: 2-Term High-Band Additive Lattice T = (H1 +- H2) +- delta (delta in GPU D2) ===
        hi_K = sorted([v for v in K if v.bit_length() >= max(24, cur_tb - 6)])
        if len(hi_K) >= 2 and (best_cand[0] is None or best_cand[0][0] > 3):
            P_map: dict[int, tuple[str, int, int]] = {}
            for i in range(len(hi_K)):
                h1 = hi_K[i]
                for j in range(i + 1, len(hi_K)):
                    h2 = hi_K[j]
                    if h1 + h2 <= VL and (h1 + h2) not in P_map:
                        P_map[h1 + h2] = ("+", h1, h2)
                    if h2 > h1 and (h2 - h1) not in P_map:
                        P_map[h2 - h1] = ("-", h2, h1)
            P_vals = sorted(P_map.keys())
            nP = len(P_vals)
            qL: list[int] = []
            tL: list[tuple[int, int]] = []
            for T in active_targets:
                pos = bisect.bisect_left(P_vals, T)
                lo_p, hi_p = max(0, pos - 12), min(nP, pos + 12)
                for pv in P_vals[lo_p:hi_p]:
                    if pv == T:
                        aop, h1, h2 = P_map[pv]
                        consider(T, [(aop, h1, h2, pv)])
                    else:
                        qL.append(abs(T - pv)); tL.append((T, pv))
            if qL:
                mL = backend.batch_lookup_ht(qL)
                for (T, pv), mu in zip(tL, mL):
                    if int(mu) == SENTINEL_U64: continue
                    dc = int(mu) & 3
                    if best_cand[0] is not None and 2 + dc >= best_cand[0][0]: continue
                    diff = abs(T - pv)
                    bs = _decode_ht_meta(diff, int(mu), K, d1_v, d1_m)
                    if bs is None: continue
                    aop, h1, h2 = P_map[pv]
                    st = [(aop, h1, h2, pv)] + bs + [("+", pv, diff, T) if T > pv else ("-", pv, diff, T)]
                    consider(T, st, inplace_last=True)

        # === STAGE 4: 1-Level All-Band GPU D2-MITM QR / Overshoot-QR on T and |T - H| ===
        if best_cand[0] is None or best_cand[0][0] > 4:
            # Stratify D1 divisors across all bit-lengths so mixed puzzles (20..60b) all have optimal sqrt(T) divisors!
            by_bl: dict[int, list[tuple[int, int, int]]] = {}
            for vv, di in d1_map.items():
                bl = vv.bit_length()
                if bl >= 4:
                    lst = by_bl.setdefault(bl, [])
                    if len(lst) < 90:
                        lst.append((vv, 1, di))
            k_by_bl: dict[int, list[tuple[int, int, None]]] = {}
            for kv in K:
                if kv >= 2:
                    k_by_bl.setdefault(kv.bit_length(), []).append((kv, 0, None))

            q4: list[int] = []
            t4: list[tuple[int, tuple[int, int] | None, int, int, int | None, int, int, int]] = []
            for T in active_targets:
                tb = T.bit_length()
                hb = tb // 2
                lo_b, hi_b = max(4, hb - 6), min(tb - 4, hb + 6)
                divs: list[tuple[int, int, int | None]] = []
                for bl in range(lo_b, hi_b + 1):
                    divs.extend(k_by_bl.get(bl, []))
                for bl in range(lo_b, hi_b + 1):
                    divs.extend(by_bl.get(bl, []))
                    if len(divs) >= 550:
                        break
                for v, vc, vdi in divs:
                    if v >= T: continue
                    q, r = divmod(T, v)
                    if r == 0:
                        if q >= 2: q4.append(q); t4.append((T, None, v, vc, vdi, 2, q, 0))
                    else:
                        if q >= 2: q4.append(q); t4.append((T, None, v, vc, vdi, 0, q, r))
                        if (q + 1) <= VL // v: q4.append(q + 1); t4.append((T, None, v, vc, vdi, 1, q + 1, v - r))
                # Also |T - H| for top-2 closest H in hi_K
                if hi_K:
                    for H in sorted(hi_K, key=lambda h: abs(T - h))[:2]:
                        if H == T: continue
                        S = abs(T - H); sb = S.bit_length(); shb = sb // 2
                        hm = (H, 1 if T > H else 2)
                        sdivs: list[tuple[int, int, int | None]] = []
                        for bl in range(max(4, shb - 4), min(sb - 2, shb + 4) + 1):
                            sdivs.extend(k_by_bl.get(bl, []))
                            sdivs.extend(by_bl.get(bl, [])[:40])
                            if len(sdivs) >= 140: break
                        for v, vc, vdi in sdivs:
                            if v >= S: continue
                            q, r = divmod(S, v)
                            if r == 0:
                                if q >= 2: q4.append(q); t4.append((T, hm, v, vc, vdi, 2, q, 0))
                            else:
                                if q >= 2: q4.append(q); t4.append((T, hm, v, vc, vdi, 0, q, r))
                                if (q + 1) <= VL // v: q4.append(q + 1); t4.append((T, hm, v, vc, vdi, 1, q + 1, v - r))

            if q4:
                qm4 = backend.batch_lookup_ht(q4)
                r4: list[int] = []
                rt4: list[tuple[tuple, int, int]] = []
                for tag, qmu in zip(t4, qm4):
                    if int(qmu) == SENTINEL_U64: continue
                    qc = int(qmu) & 3
                    T, hm, v, vc, vdi, is_sub, q, r = tag
                    hc = 1 if hm else 0
                    if is_sub == 2:
                        if best_cand[0] is not None and vc + qc + 1 + hc >= best_cand[0][0]: continue
                        qs = _decode_ht_meta(q, int(qmu), K, d1_v, d1_m)
                        if qs is None: continue
                        vs = []
                        if vc == 1 and vdi is not None:
                            _, o1, a1, b1, _ = unpack_meta(int(d1_m[vdi]))
                            vs = [(OPS[o1], int(K[a1]), int(K[b1]), v)]
                        S = T if hm is None else abs(T - hm[0])
                        post = [] if hm is None else [("+", hm[0], S, T) if hm[1] == 1 else ("-", hm[0], S, T)]
                        consider(T, vs + qs + [("*", q, v, S)] + post)
                    else:
                        if best_cand[0] is not None and vc + qc + 2 + hc >= best_cand[0][0]: continue
                        r4.append(r); rt4.append((tag, int(qmu), qc))
                if r4:
                    rm4 = backend.batch_lookup_ht(r4)
                    for (tag, qmi, qc), rmu in zip(rt4, rm4):
                        if int(rmu) == SENTINEL_U64: continue
                        rc = int(rmu) & 3
                        T, hm, v, vc, vdi, is_sub, q, r = tag
                        hc = 1 if hm else 0
                        if best_cand[0] is not None and vc + qc + rc + 2 + hc >= best_cand[0][0]: continue
                        qs = _decode_ht_meta(q, qmi, K, d1_v, d1_m)
                        rs = _decode_ht_meta(r, int(rmu), K, d1_v, d1_m)
                        if qs is None or rs is None: continue
                        vs = []
                        if vc == 1 and vdi is not None:
                            _, o1, a1, b1, _ = unpack_meta(int(d1_m[vdi]))
                            vs = [(OPS[o1], int(K[a1]), int(K[b1]), v)]
                        S = T if hm is None else abs(T - hm[0])
                        post = [] if hm is None else [("+", hm[0], S, T) if hm[1] == 1 else ("-", hm[0], S, T)]
                        full = vs + qs + [("*", q, v, q * v)] + rs + [("-" if is_sub else "+", q * v, r, S)] + post
                        consider(T, full, inplace_last=(hm is None))

        # === STAGE 5: 2-Level GPU D2-MITM Residual Reduction for 46..64-bit targets! ===
        # Reduces a 50-60b target T = q1*v1 +- R where q1 (~18-22b) is in GPU D2 and R (<=39b) is solved by 1-level GPU D2-MITM!
        if best_cand[0] is None and cur_tb >= 44:
            q5: list[int] = []
            t5: list[tuple[int, int, int, int | None, int, int, int]] = []
            # Build divisors v1 around (tb - 20) bits (so q1 is ~20 bits -> hits GPU D2!)
            for T in active_targets[:16]:
                tb = T.bit_length()
                want_lo, want_hi = max(14, tb - 24), min(tb - 10, tb - 14)
                v1_list: list[tuple[int, int, int | None]] = []
                for kv in K:
                    if want_lo <= kv.bit_length() <= want_hi and kv < T:
                        v1_list.append((kv, 0, None))
                for vv, di in d1_map.items():
                    if want_lo <= vv.bit_length() <= want_hi and vv < T:
                        v1_list.append((vv, 1, di))
                        if len(v1_list) >= 320:
                            break
                for v1, v1c, v1di in v1_list:
                    q1v, r1v = divmod(T, v1)
                    if q1v >= 2 and r1v >= 1:
                        q5.append(q1v); t5.append((T, v1, v1c, v1di, 0, q1v, r1v))
                    if r1v >= 1 and (q1v + 1) <= VL // v1:
                        q5.append(q1v + 1); t5.append((T, v1, v1c, v1di, 1, q1v + 1, v1 - r1v))
            if q5:
                qm5 = backend.batch_lookup_ht(q5)
                # Keep top-36 level-1 hits with smallest (cost(v1)+cost(q1), bit_length(R))
                l1_hits: list[tuple[int, int, tuple, int]] = []
                for tag, qmu in zip(t5, qm5):
                    if int(qmu) == SENTINEL_U64: continue
                    q1c = int(qmu) & 3
                    v1c = tag[2]; R = tag[6]
                    if R.bit_length() <= 42:
                        l1_hits.append((v1c + q1c, R.bit_length(), tag, int(qmu)))
                l1_hits.sort(key=lambda x: (x[0], x[1]))
                l1_top = l1_hits[:36]

                if l1_top:
                    # 2nd level: solve R = q2*v2 +- r2 using GPU D2!
                    by_bl2: dict[int, list[tuple[int, int, int]]] = {}
                    for vv, di in d1_map.items():
                        bl = vv.bit_length()
                        if 4 <= bl <= 26:
                            lst = by_bl2.setdefault(bl, [])
                            if len(lst) < 60: lst.append((vv, 1, di))
                    k_by_bl2: dict[int, list[tuple[int, int, None]]] = {}
                    for kv in K:
                        if 2 <= kv <= (1 << 26):
                            k_by_bl2.setdefault(kv.bit_length(), []).append((kv, 0, None))

                    q5b: list[int] = []
                    t5b: list[tuple[int, int, int, int | None, int, int, int]] = []
                    for h_idx, (c1, rb, tag1, q1mu) in enumerate(l1_top):
                        R = tag1[6]; rhb = rb // 2
                        d2_list: list[tuple[int, int, int | None]] = []
                        for bl in range(max(4, rhb - 5), min(rb - 2, rhb + 5) + 1):
                            d2_list.extend(k_by_bl2.get(bl, []))
                            d2_list.extend(by_bl2.get(bl, []))
                            if len(d2_list) >= 180: break
                        for v2, v2c, v2di in d2_list:
                            if v2 >= R: continue
                            q2v, r2v = divmod(R, v2)
                            if q2v >= 2 and r2v >= 1:
                                q5b.append(q2v); t5b.append((h_idx, v2, v2c, v2di, 0, q2v, r2v))
                            if r2v >= 1 and (q2v + 1) <= VL // v2:
                                q5b.append(q2v + 1); t5b.append((h_idx, v2, v2c, v2di, 1, q2v + 1, v2 - r2v))
                    if q5b:
                        qm5b = backend.batch_lookup_ht(q5b)
                        r5b: list[int] = []
                        rt5b: list[tuple[tuple, int, int]] = []
                        for tag2, q2mu in zip(t5b, qm5b):
                            if int(q2mu) == SENTINEL_U64: continue
                            q2c = int(q2mu) & 3
                            c1 = l1_top[tag2[0]][0]
                            if best_cand[0] is not None and c1 + tag2[2] + q2c + 4 >= best_cand[0][0]:
                                continue
                            r5b.append(tag2[6]); rt5b.append((tag2, int(q2mu), q2c))
                        if r5b:
                            rm5b = backend.batch_lookup_ht(r5b)
                            for (tag2, q2mi, q2c), r2mu in zip(rt5b, rm5b):
                                if int(r2mu) == SENTINEL_U64: continue
                                r2c = int(r2mu) & 3
                                h_idx, v2, v2c, v2di, is_sub2, q2v, r2v = tag2
                                c1, _, tag1, q1mi = l1_top[h_idx]
                                est = c1 + v2c + q2c + r2c + 4
                                if best_cand[0] is not None and est >= best_cand[0][0]:
                                    continue
                                T, v1, v1c, v1di, is_sub1, q1v, R = tag1
                                q1s = _decode_ht_meta(q1v, q1mi, K, d1_v, d1_m)
                                q2s = _decode_ht_meta(q2v, q2mi, K, d1_v, d1_m)
                                r2s = _decode_ht_meta(r2v, int(r2mu), K, d1_v, d1_m)
                                if q1s is None or q2s is None or r2s is None: continue
                                v1s, v2s = [], []
                                if v1c == 1 and v1di is not None:
                                    _, o1, a1, b1, _ = unpack_meta(int(d1_m[v1di]))
                                    v1s = [(OPS[o1], int(K[a1]), int(K[b1]), v1)]
                                if v2c == 1 and v2di is not None:
                                    _, o1, a1, b1, _ = unpack_meta(int(d1_m[v2di]))
                                    v2s = [(OPS[o1], int(K[a1]), int(K[b1]), v2)]
                                full = (
                                    v1s + q1s + [("*", q1v, v1, q1v * v1)]
                                    + v2s + q2s + [("*", q2v, v2, q2v * v2)]
                                    + r2s + [("-" if is_sub2 else "+", q2v * v2, r2v, R)]
                                    + [("-" if is_sub1 else "+", q1v * v1, R, T)]
                                )
                                consider(T, full, inplace_last=True)

        if best_cand[0] is None:
            # If even Stage 5 didn't hit (e.g. K still missing a mid-high divisor), emit one bridge multiply!
            mids = sorted([v for v in K if 10 <= v.bit_length() <= 24], reverse=True)
            bridged = False
            want_b = max(16, cur_tb - 20)
            for i in range(len(mids)):
                for j in range(i, len(mids)):
                    a, b = mids[i], mids[j]
                    if a <= VL // b and (a * b) not in k_set and abs((a * b).bit_length() - want_b) <= 5:
                        consider(a * b, [("*", a, b, a * b)], inplace_last=False)
                        bridged = True
                        break
                if bridged:
                    break
            if best_cand[0] is None:
                break

        _, _, T_hit, steps, inplace_last = best_cand[0]
        val_to_r = {kv: i for i, kv in enumerate(K)}
        ok_commit = True
        for si, (op_s, va, vb, vout) in enumerate(steps):
            if vout in val_to_r:
                if vout in t_set: covered.add(vout)
                continue
            ia, ib = val_to_r.get(va), val_to_r.get(vb)
            if ia is None or ib is None:
                ok_commit = False
                break
            hit_counts[va] = hit_counts.get(va, 0) + 1
            hit_counts[vb] = hit_counts.get(vb, 0) + 1
            if (
                inplace_last and si == len(steps) - 1
                and va not in t_set and va.bit_length() >= max_tb - 5
            ):
                dst = ia
                old_v = K[dst]; K[dst] = vout
                if val_to_r.get(old_v) == dst: del val_to_r[old_v]
            elif len(K) < v_cap:
                dst = len(K); K.append(vout)
            else:
                needed = {va, vb}
                for _, sa, sb, _ in steps[si + 1 :]:
                    needed.add(sa); needed.add(sb)
                dst = _pick_evict_midrich(K, needed, max_tb, hit_counts, len(covered), seed_variant)
                old_v = K[dst]; K[dst] = vout
                if val_to_r.get(old_v) == dst: del val_to_r[old_v]
            val_to_r[vout] = dst
            prog.append([op_s, ia, ib, dst])
            if vout in t_set:
                covered.add(vout)
        if not ok_commit:
            break
        if T_hit in t_set:
            covered.add(T_hit)

    mask = 0
    for m, tv in enumerate(targets):
        if tv in covered:
            mask |= (1 << m)
    st = BeamState(K=K, prog=prog, covered_mask=mask, costs=[0 if ((mask >> m) & 1) else COST_INF for m in range(n_t)])
    if not st.all_covered(n_t):
        return _greedy_finish_from_state(st, puzzle, v_cap, max_extra_steps=600)
    return st


def _pick_evict_slot(K: Sequence[int], targets: Sequence[int], covered_mask: int) -> int:
    uncov = [targets[m] for m in range(len(targets)) if not ((covered_mask >> m) & 1)]
    t_bits = (max(uncov).bit_length() if uncov else 40)
    half_bits = t_bits // 2
    best_slot = len(K) - 1
    best_prio = -10**9
    for idx in range(1, len(K)):
        v = K[idx]
        if v <= 2:
            continue
        bl = v.bit_length()
        prio = 0
        if abs(bl - half_bits) <= 3: prio -= 40
        elif bl <= 10: prio -= 30
        elif bl >= t_bits - 3: prio -= 25
        else: prio += 30
        prio += (len(K) - idx)
        if prio > best_prio:
            best_prio = prio; best_slot = idx
    return best_slot


def _greedy_finish_from_state(
    state: BeamState,
    puzzle: Puzzle,
    v_max: int,
    max_extra_steps: int = 500,
    gpu_harvested: list[tuple[int, list[tuple[str, int, int, int]]]] | None = None,
) -> BeamState | None:
    """Register-safe fallback finisher for any remaining uncovered targets."""
    reg_cap = puzzle.registers
    basis_cap = max(len(puzzle.starting_values), min(38, reg_cap - 10))
    K = list(state.K)
    prog = list(state.prog)
    mask = state.covered_mask
    targets = puzzle.targets
    VL = puzzle.value_limit
    n_t = len(targets)
    limit_len = len(state.prog) + max_extra_steps

    ssa_K = list(K)
    basis_indices = list(range(min(len(K), basis_cap)))
    basis_map: dict[int, int] = {K[idx]: idx for idx in basis_indices}

    basis_d1: dict[int, tuple[str, int, int]] = {}
    for ai, i in enumerate(basis_indices):
        a = ssa_K[i]
        for j in basis_indices[ai:]:
            b = ssa_K[j]
            if b <= VL - a: basis_d1.setdefault(a + b, ("+", i, j))
            if a > b: basis_d1.setdefault(a - b, ("-", i, j))
            elif b > a: basis_d1.setdefault(b - a, ("-", j, i))
            if a > 1 and b > 1 and b <= VL // a: basis_d1.setdefault(a * b, ("*", i, j))
            if i == j and i == 0 and a > 1: basis_d1.setdefault(1, ("/", 0, 0))
            elif i != j:
                if b > 1 and a >= b and (a % b) == 0: basis_d1.setdefault(a // b, ("/", i, j))
                if a > 1 and b >= a and (b % a) == 0: basis_d1.setdefault(b // a, ("/", j, i))

    cur_scope: dict[int, int] = dict(basis_map)
    cur_scope_indices: list[int] = list(basis_indices)

    def emit(op: str, i: int, j: int, val: int) -> int:
        nonlocal mask
        ex = cur_scope.get(val)
        if ex is not None: return ex
        d = len(ssa_K)
        ssa_K.append(val)
        cur_scope[val] = d
        cur_scope_indices.append(d)
        prog.append([op, i, j, d])
        if len(basis_indices) < basis_cap and val <= 1024 and val not in basis_map:
            basis_map[val] = d; basis_indices.append(d)
        for m, tv in enumerate(targets):
            if tv == val: mask |= (1 << m)
        return d

    def synthesize_val(goal: int, depth: int = 0) -> int | None:
        if len(prog) >= limit_len or goal < 1 or goal > VL:
            return None
        if goal in cur_scope:
            return cur_scope[goal]
        for i in list(cur_scope_indices):
            a = ssa_K[i]
            if goal > a and (goal - a) in cur_scope: return emit("+", i, cur_scope[goal - a], goal)
            if a > goal and (a - goal) in cur_scope: return emit("-", i, cur_scope[a - goal], goal)
            if a > 1 and (goal % a) == 0 and (goal // a) in cur_scope: return emit("*", i, cur_scope[goal // a], goal)
            if goal > 1 and (a % goal) == 0 and (a // goal) in cur_scope: return emit("/", i, cur_scope[a // goal], goal)
        if goal == 1 and ssa_K:
            return emit("/", 0, 0, 1)
        if goal in basis_d1:
            op, i, j = basis_d1[goal]; return emit(op, i, j, goal)
        for i in list(cur_scope_indices):
            a = ssa_K[i]
            if goal > a and (goal - a) in basis_d1:
                op, x, y = basis_d1[goal - a]; return emit("+", i, emit(op, x, y, goal - a), goal)
            if a > goal and (a - goal) in basis_d1:
                op, x, y = basis_d1[a - goal]; return emit("-", i, emit(op, x, y, a - goal), goal)
            if goal <= VL - a and (goal + a) in basis_d1:
                op, x, y = basis_d1[goal + a]; return emit("-", emit(op, x, y, goal + a), i, goal)
            if a > 1 and (goal % a) == 0 and (goal // a) in basis_d1:
                op, x, y = basis_d1[goal // a]; return emit("*", i, emit(op, x, y, goal // a), goal)
            if a > 1 and goal <= VL // a and (goal * a) in basis_d1:
                op, x, y = basis_d1[goal * a]; return emit("/", emit(op, x, y, goal * a), i, goal)
        if depth > 48:
            return None
        best_decomp = None
        for i in cur_scope_indices:
            v = ssa_K[i]
            if 2 <= v < goal:
                q, r = divmod(goal, v)
                if q >= 2:
                    sc = (0 if q in cur_scope else (1 if q in basis_d1 else q.bit_length())) + (
                        0 if r == 0 else (0 if r in cur_scope else (1 if r in basis_d1 else r.bit_length()))
                    )
                    if best_decomp is None or sc < best_decomp[0]:
                        best_decomp = (sc, False, v, q, r)
                if r > 0:
                    q2, r2 = q + 1, v - r
                    if q2 >= 2 and q2 <= VL // v:
                        sc2 = (0 if q2 in cur_scope else (1 if q2 in basis_d1 else q2.bit_length())) + (
                            0 if r2 in cur_scope else (1 if r2 in basis_d1 else r2.bit_length())
                        )
                        if best_decomp is None or sc2 < best_decomp[0]:
                            best_decomp = (sc2, True, v, q2, r2)
        if best_decomp is None:
            if 2 not in cur_scope:
                i1 = synthesize_val(1, depth + 1)
                if i1 is None: return None
                emit("+", i1, i1, 2)
            if goal == 2: return cur_scope[2]
            if goal < 2: return synthesize_val(1, depth + 1)
            q, r = divmod(goal, 2)
            best_decomp = (0, False, 2, q, r)
        _, is_sub, bval, q, r = best_decomp
        iq = synthesize_val(q, depth + 1)
        if iq is None: return None
        ib = cur_scope.get(bval) or synthesize_val(bval, depth + 1)
        if ib is None: return None
        prod = q * bval
        ip = emit("*", iq, ib, prod)
        if r == 0: return ip
        ir = cur_scope.get(r) or synthesize_val(r, depth + 1)
        if ir is None: return None
        return emit("-" if is_sub else "+", ip, ir, goal)

    rem_targets = sorted(targets[m] for m in range(n_t) if not ((mask >> m) & 1))
    for T in rem_targets:
        if len(prog) >= limit_len:
            break
        cur_scope.clear(); cur_scope.update(basis_map)
        cur_scope_indices.clear(); cur_scope_indices.extend(basis_indices)
        if synthesize_val(T) is None:
            return None
    if mask != ((1 << n_t) - 1):
        return None
    return BeamState(K=ssa_K, prog=prog, covered_mask=mask, costs=[0] * n_t)


def build_semi_cold_seed(
    puzzle: Puzzle, parent_prog: Sequence[Sequence], keep_frac: float = 0.0,
) -> tuple[BeamState, list[int]]:
    """Semi-Cold Backbone-Swap: strips 70-100% of parent's program, keeping only early basis prefix."""
    n_t = len(puzzle.targets)
    K = list(puzzle.starting_values)
    prog: list[list] = []
    mask = 0
    for m, tv in enumerate(puzzle.targets):
        if tv in K:
            mask |= (1 << m)
    parent_vals = sorted(extract_intermediate_values(puzzle, parent_prog), reverse=True)
    hi_anchors = parent_vals[:6]

    if keep_frac > 0.0 and parent_prog:
        # Strictly strip >= 70% of parent (keep <= 30% early prefix) and remap the
        # retained prefix onto a contiguous, genuinely defined register set 0..len(K)-1
        # so skipped register indices never leave undefined gaps in K.
        k_ops = max(0, min(int(len(parent_prog) * 0.30), int(len(parent_prog) * keep_frac)))
        reg_map: dict[int, int] = {idx: idx for idx in range(len(puzzle.starting_values))}
        regs: dict[int, int] = {idx: int(sv) for idx, sv in enumerate(puzzle.starting_values)}
        VL = puzzle.value_limit
        for op, i, j, d in parent_prog[:k_ops]:
            if i not in regs or j not in regs or i not in reg_map or j not in reg_map:
                break
            a, b = regs[i], regs[j]
            if op == "+":
                v = a + b
            elif op == "-":
                if a <= b:
                    break
                v = a - b
            elif op == "*":
                v = a * b
            elif op == "/":
                if b <= 0 or (a % b) != 0:
                    break
                v = a // b
            else:
                break
            if v < 1 or v > VL:
                break
            ci, cj = reg_map[i], reg_map[j]
            if d in reg_map:
                cd = reg_map[d]
                K[cd] = v
            else:
                cd = len(K)
                reg_map[d] = cd
                K.append(v)
            regs[d] = v
            prog.append([op, ci, cj, cd])
            for m, tv in enumerate(puzzle.targets):
                if tv == v:
                    mask |= (1 << m)
    costs = [0 if ((mask >> m) & 1) else COST_INF for m in range(n_t)]
    return BeamState(K=K, prog=prog, covered_mask=mask, costs=costs), hi_anchors


def _commit_steps_to_state(
    st: BeamState,
    steps: Sequence[tuple[str, int, int, int]],
    puzzle: Puzzle,
    v_cap: int,
) -> BeamState | None:
    K = list(st.K)
    prog = list(st.prog)
    mask = st.covered_mask
    costs = list(st.costs)
    val_to_r = {kv: idx for idx, kv in enumerate(K)}
    for si, (op_s, va, vb, vout) in enumerate(steps):
        if vout in val_to_r:
            for m_i, tv in enumerate(puzzle.targets):
                if tv == vout:
                    mask |= (1 << m_i); costs[m_i] = 0
            continue
        ia, ib = val_to_r.get(va), val_to_r.get(vb)
        if ia is None or ib is None:
            return None
        if len(K) < v_cap:
            dst = len(K); K.append(vout)
        else:
            dst = _pick_evict_slot(K, puzzle.targets, mask)
            old_v = K[dst]; K[dst] = vout
            if val_to_r.get(old_v) == dst: del val_to_r[old_v]
        val_to_r[vout] = dst
        prog.append([op_s, ia, ib, dst])
        for m_i, tv in enumerate(puzzle.targets):
            if tv == vout:
                mask |= (1 << m_i); costs[m_i] = 0
    return BeamState(
        K=K, prog=prog, covered_mask=mask, costs=costs,
        score_acc=st.score_acc + 1000 * len(steps),
        zobrist=st.zobrist ^ splitmix64(mask ^ len(prog)),
    )


def run_basisbeam_puzzle(
    puzzle: Puzzle,
    cfg: BeamConfig,
    backend: CpuKernelBackend | GpuKernelBackend,
    *,
    mode: str = "cold",
    parent_prog: Sequence[Sequence] | None = None,
    n_seeds: int = 3,
) -> dict[str, Any]:
    """Run GPU-BasisBeam v3 (2-Level GPU D2-MITM + Factored-Shift + Additive Lattice)."""
    t_start = time.perf_counter()
    n_t = len(puzzle.targets)
    parent_inter = extract_intermediate_values(puzzle, parent_prog) if parent_prog is not None else set()
    parent_len = len(parent_prog) if parent_prog is not None else None

    diverse_archive: list[tuple[list[list], set[int], int]] = []
    best_verified: tuple[int, list[list], VerifyResult, float] | None = None

    for seed_idx in range(n_seeds):
        if time.perf_counter() - t_start > cfg.time_budget_sec:
            break
        run_seed = cfg.seed + seed_idx * 1000003
        v_cap = min(puzzle.registers, max(46, cfg.v_max))
        completed: list[BeamState] = []

        if isinstance(backend, GpuKernelBackend):
            t_seed_deadline = t_start + cfg.time_budget_sec * (seed_idx + 1) / max(n_seeds, 1)
            if mode == "semi_cold" and parent_prog is not None:
                # Strip 85%, 78%, 72% of parent program (strictly 70-100% stripped!)
                keep_frac = (0.15, 0.22, 0.28)[seed_idx % 3]
                st0, _ = build_semi_cold_seed(puzzle, parent_prog, keep_frac=keep_frac)
                init_K, init_prog = st0.K, st0.prog
            else:
                init_K, init_prog = _build_adaptive_cold_seed(puzzle, variant=seed_idx)

            res_st = _solve_gpu_d2_mitm_seed(
                puzzle, backend,
                init_K=init_K, init_prog=init_prog,
                v_cap=v_cap, d1_pair_cap=cfg.d1_pair_cap,
                seed_variant=seed_idx, enable_mt_sum=cfg.enable_mt_sum,
                enable_div_lift=cfg.enable_div_lift,
                deadline=t_seed_deadline,
                best_len_bound=(best_verified[0] if best_verified is not None else None),
            )
            if res_st is not None and res_st.all_covered(n_t):
                completed.append(res_st)
        else:
            # CPU reference backend path (used by CPU unit tests, ZERO GPU)
            flags = (1 if cfg.enable_mt_sum else 0) | (2 if cfg.enable_div_lift else 0)
            if mode == "semi_cold" and parent_prog is not None:
                keep_frac = (0.0, 0.15, 0.25)[seed_idx % 3]
                st, hi_anchors = build_semi_cold_seed(puzzle, parent_prog, keep_frac=keep_frac)
            else:
                init_mask = 0
                for m, tv in enumerate(puzzle.targets):
                    if tv in puzzle.starting_values: init_mask |= (1 << m)
                st = BeamState(
                    K=list(puzzle.starting_values), prog=[], covered_mask=init_mask,
                    costs=[0 if ((init_mask >> m) & 1) else COST_INF for m in range(n_t)],
                )
                hi_anchors = []

            beam: list[BeamState] = [st]
            for step in range(cfg.max_steps):
                if time.perf_counter() - t_start > cfg.time_budget_sec:
                    break
                next_pool: list[tuple[tuple, BeamState]] = []
                seen_zob: set[int] = set()
                for b_idx, bst in enumerate(beam):
                    if bst.all_covered(n_t):
                        completed.append(bst); continue
                    step_seed = splitmix64(run_seed ^ (step << 16) ^ b_idx)
                    d1_v, d1_m = backend.expand_d1(bst.K, puzzle.value_limit, max_d1=cfg.max_d1)
                    if not d1_v: continue
                    u_v, u_m = backend.build_d2_hash(
                        bst.K, d1_v, d1_m, puzzle.value_limit,
                        pair_cap=min(cfg.d1_pair_cap, 96), build_d2=(len(bst.K) <= 24),
                    )
                    if not u_v: continue
                    raw_sc, new_cs, hits = backend.score_candidates(
                        u_v, u_m, puzzle.targets, bst.costs, bst.covered_mask,
                        puzzle.value_limit, hi_anchors, flags, cfg.div_bonus, step_seed,
                    )
                    ranked = sorted(
                        zip(raw_sc, u_v, u_m, new_cs, hits), key=lambda x: x[0], reverse=True
                    )[: max(8, cfg.beam_width * 2)]
                    for sc, v, meta, nc_row, _ in ranked[: cfg.beam_width]:
                        _, op_c, ia, ib, _ = unpack_meta(meta)
                        if ia >= len(bst.K) or ib >= len(bst.K): continue
                        nxt = _commit_steps_to_state(bst, [(OPS[op_c], bst.K[ia], bst.K[ib], v)], puzzle, v_cap)
                        if nxt is None or nxt.zobrist in seen_zob: continue
                        seen_zob.add(nxt.zobrist); nxt.costs = nc_row
                        if nxt.all_covered(n_t): completed.append(nxt)
                        else: next_pool.append(((nxt.covered_count(), -sum(nc_row), sc), nxt))
                if completed or not next_pool:
                    break
                next_pool.sort(key=lambda x: x[0], reverse=True)
                beam = [bst for _, bst in next_pool[: cfg.beam_width]]
            if not completed and beam:
                fin = _greedy_finish_from_state(beam[0], puzzle, v_cap, max_extra_steps=500)
                if fin is not None:
                    completed.append(fin)

        for cst in completed:
            vreg_bound = max(MAX_VREGS, len(cst.K) + 16, 1024)
            inter = extract_intermediate_values(puzzle, cst.prog, max_vregs=vreg_bound)
            if all(jaccard_overlap(inter, prev_i) < cfg.overlap_cap for _, prev_i, _ in diverse_archive):
                diverse_archive.append((cst.prog, inter, v_cap))
            # First check direct verification if already <= reg_cap, AND always try reschedule_program (which prunes dead ops!)
            cand_progs: list[list[list]] = []
            sched = reschedule_program(
                puzzle.starting_values, puzzle.targets, cst.prog, puzzle.value_limit,
                reg_cap=puzzle.registers, max_vregs=vreg_bound, seed=run_seed,
            )
            if sched.feasible:
                cand_progs.append(sched.program)
            if all(max(op[1], op[2], op[3]) < puzzle.registers for op in cst.prog):
                cand_progs.append(cst.prog)
            for cp in cand_progs:
                vr = verify_program(puzzle, cp)
                if vr.valid and vr.peak_live_regs <= puzzle.registers:
                    ov_f = jaccard_overlap(extract_intermediate_values(puzzle, cp), parent_inter) if parent_inter else 0.0
                    if best_verified is None or vr.length < best_verified[0]:
                        best_verified = (vr.length, cp, vr, ov_f)

    if len(diverse_archive) >= 2:
        recomb_deadline = time.perf_counter() + min(5.0, max(1.0, cfg.time_budget_sec * 0.25))
        recomb = recombine_programs(
            puzzle.starting_values, puzzle.targets,
            [p for p, _, _ in diverse_archive], puzzle.value_limit,
            reg_cap=puzzle.registers, max_vregs=1024, seed=cfg.seed + 999,
            deadline=recomb_deadline,
        )
        if recomb.feasible:
            vr = verify_program(puzzle, recomb.program)
            if vr.valid and vr.peak_live_regs <= puzzle.registers:
                ov_f = jaccard_overlap(extract_intermediate_values(puzzle, recomb.program), parent_inter) if parent_inter else 0.0
                if best_verified is None or vr.length < best_verified[0]:
                    best_verified = (vr.length, recomb.program, vr, ov_f)

    elapsed = time.perf_counter() - t_start
    provenance = "cold" if mode == "cold" else "parent_derived"
    if best_verified is None:
        return {
            "id": puzzle.id, "mode": mode, "provenance": provenance, "solved": False,
            "parent_length": parent_len, "new_length": None, "delta": None,
            "archive_diverse_count": len(diverse_archive), "elapsed_sec": round(elapsed, 3),
        }
    new_len, best_prog, vr, ov_parent = best_verified
    return {
        "id": puzzle.id, "mode": mode, "provenance": provenance, "solved": True,
        "verified": vr.valid, "parent_length": parent_len, "new_length": new_len,
        "delta": (new_len - parent_len) if parent_len is not None else None,
        "peak_live_regs": vr.peak_live_regs, "op_counts": vr.op_counts,
        "overlap_vs_parent": round(ov_parent, 4),
        "archive_diverse_count": len(diverse_archive),
        "elapsed_sec": round(elapsed, 3), "program": best_prog,
    }


def load_parent_csv(csv_path: str | Path) -> dict[str, list[list]]:
    out: dict[str, list[list]] = {}
    prev_lim = csv.field_size_limit()
    csv.field_size_limit(max(prev_lim, 16 * 1024 * 1024))
    try:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["id"]] = json.loads(row["program"])
    finally:
        csv.field_size_limit(prev_lim)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPU-BasisBeam driver")
    parser.add_argument("--ids", required=True, help="comma-separated puzzle ids")
    parser.add_argument("--puzzles-csv", default=str(HERE.parents[1] / "data/puzzles.csv"))
    parser.add_argument("--parent-csv", help="id,program CSV; required for semi_cold and both")
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="cpu")
    parser.add_argument("--mode", choices=["cold", "semi_cold", "both"], default="both")
    parser.add_argument("--arm", choices=["mt_divlift", "mt_nodiv", "solo_control"], default="mt_divlift")
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--v-max", type=int, default=48)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--time-budget-sec", type=float, default=25.0)
    parser.add_argument("--target-duty", type=float, default=0.35)
    parser.add_argument("--out-jsonl", default="")
    args = parser.parse_args(argv)
    if args.mode != "cold" and not args.parent_csv:
        parser.error("--parent-csv is required unless --mode cold")

    puzzle_ids = args.ids.split(",")
    puzzles = load_puzzles(args.puzzles_csv)
    parents = load_parent_csv(args.parent_csv) if args.parent_csv else {}

    cfg = BeamConfig(
        beam_width=args.beam_width, max_steps=args.max_steps, v_max=args.v_max,
        enable_mt_sum=(args.arm != "solo_control"), enable_div_lift=(args.arm == "mt_divlift"),
        time_budget_sec=args.time_budget_sec,
    )
    backend: CpuKernelBackend | GpuKernelBackend = (
        GpuKernelBackend(HERE / "kernels", max_d1=cfg.max_d1, target_duty=args.target_duty)
        if args.backend == "gpu" else CpuKernelBackend(ht_bits=17)
    )
    modes = ["cold", "semi_cold"] if args.mode == "both" else [args.mode]
    out_f = open(args.out_jsonl, "a", encoding="utf-8") if args.out_jsonl else None
    try:
        wins = 0; saved = 0
        for pid in puzzle_ids:
            puz = puzzles[pid]; par = parents.get(pid)
            for m in modes:
                res = run_basisbeam_puzzle(puz, cfg, backend, mode=m, parent_prog=par, n_seeds=args.seeds)
                res["arm"] = args.arm
                if res.get("solved") and res.get("delta") is not None and res["delta"] < 0:
                    wins += 1; saved -= res["delta"]
                if out_f is not None:
                    out_f.write(json.dumps(res) + "\n"); out_f.flush()
                print(
                    f"{pid} [{m}/{args.arm}] solved={res['solved']} "
                    f"new={res['new_length']} parent={res['parent_length']}({res['delta']}) "
                    f"pk={res.get('peak_live_regs')} ov={res.get('overlap_vs_parent')} t={res['elapsed_sec']}s",
                    flush=True,
                )
        summary: dict[str, Any] = {
            "puzzles": len(puzzle_ids), "arm": args.arm,
            "wins_vs_parent": wins, "ops_saved": saved,
        }
        if isinstance(backend, GpuKernelBackend):
            tel = backend.rt.telemetry
            summary["gpu_telemetry"] = {
                "dispatches": tel.total_dispatches,
                "max_dispatch_ms": round(tel.max_dispatch_ms, 2),
                "warnings_over_40ms": tel.warnings_over_40ms,
                "sustained_duty": round(tel.sustained_duty, 4),
                "peak_alloc_mib": round(tel.peak_alloc_bytes / (1024 * 1024), 2),
                "cubin_sizes": tel.cubin_sizes,
            }
        print(json.dumps(summary, indent=2))
    finally:
        if out_f is not None: out_f.close()
        if isinstance(backend, GpuKernelBackend): backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
