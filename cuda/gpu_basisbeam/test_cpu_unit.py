"""CPU-only unit tests for GPU-BasisBeam on synthetic puzzles.

Run with CUDA_VISIBLE_DEVICES='' so that no test can open a GPU. Covers static kernel
limits, exact arithmetic and overflow guards, hash-table priority, multi-target scoring,
register scheduling with recomputation, recombination, and a full cold and semi-cold run.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", (
    "Unit tests must run with CUDA_VISIBLE_DEVICES='' (ZERO GPU)"
)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from src.verifier import Puzzle, verify_program
from nvrtc_runtime import (
    GpuRuntime,
    GpuLimitError,
    inspect_kernel_unit,
    validate_kernel_dir,
)
from reg_sched import recombine_programs, reschedule_program
import numpy as np
from basisbeam_driver import (
    BeamConfig,
    COST_INF,
    CpuKernelBackend,
    SENTINEL_U64,
    _commit_steps_to_state,
    _decode_ht_meta,
    _solve_gpu_d2_mitm_seed,
    build_semi_cold_seed,
    hash64_slot,
    pack_meta,
    run_basisbeam_puzzle,
    unpack_meta,
)


def test_1_static_kernel_limits() -> None:
    specs = validate_kernel_dir(HERE / "kernels")
    assert len(specs) == 4, f"Expected 4 NVRTC units, got {len(specs)}"
    expected = {
        "u1_d1_expand": ("k_d1_expand", "k_ht_batch_lookup"),
        "u2_d2_hash": ("k_d2_clear", "k_d2_insert"),
        "u3_mt_probe": ("k_mt_probe", "k_score_reduce"),
        "u4_beam_step": ("k_beam_score_jitter", "k_beam_commit"),
    }
    for s in specs:
        assert s.source_bytes <= 7680, f"{s.name} too large: {s.source_bytes} B > 7680 B"
        assert 1 <= s.global_count <= 2
        assert s.entries == expected[s.name], f"{s.name} entries mismatch: {s.entries}"

    # Verify runtime refuses CUDA init when CUDA_VISIBLE_DEVICES=''
    rt = GpuRuntime()
    try:
        rt.initialize()
        raise AssertionError("GpuRuntime.initialize() should refuse empty CUDA_VISIBLE_DEVICES")
    except Exception as exc:
        assert "CUDA_VISIBLE_DEVICES" in str(exc)

    # Verify static inspector rejects oversized or 3-global units
    with tempfile.TemporaryDirectory() as td:
        bad_sz = Path(td) / "big.cu"
        bad_sz.write_text("__global__ void f(){}\n" + " " * 8200, encoding="utf-8")
        try:
            inspect_kernel_unit(bad_sz)
            raise AssertionError("Expected GpuLimitError for >8192 B")
        except GpuLimitError:
            pass

        bad_g = Path(td) / "three.cu"
        bad_g.write_text(
            "__global__ void a(){}\n__global__ void b(){}\n__global__ void c(){}\n",
            encoding="utf-8",
        )
        try:
            inspect_kernel_unit(bad_g)
            raise AssertionError("Expected GpuLimitError for 3 globals")
        except GpuLimitError:
            pass


def test_2_arithmetic_and_overflow_guards() -> None:
    cpu = CpuKernelBackend(ht_bits=14)
    VL = (1 << 60) - 1  # ~1.15e18, matching hardest Santa 2026 puzzles
    big = (1 << 59) + 12345  # big + big > VL, big * big > 2^118 (would overflow u64!)
    K = [big, (1 << 59) - 12346, 30, 6]  # big + K[1] == VL exactly; 30 % 6 == 0
    vals, metas = cpu.expand_d1(K, VL)
    assert all(1 <= v <= VL for v in vals), "Out-of-bounds value produced!"
    assert VL in vals, "Exact boundary addition a + b == VL should be allowed"
    assert 5 in vals, "Exact division 30 / 6 == 5 missing"
    assert 1 in vals, "Unit 1 from K[0]/K[0] missing"
    assert 180 in vals, "Safe multiplication 30 * 6 == 180 missing"
    # Verify subtraction never produces 0 and non-exact division (30 / 7) never fires
    K2 = [30, 7]
    v2, _ = cpu.expand_d1(K2, 1000)
    assert 0 not in v2
    assert 4 not in v2  # 30 // 7 = 4 is NOT exact!
    assert 23 in v2     # 30 - 7 = 23

    # Verify 3-bit kind witness distinguishes D1 op K (kind=2) vs K op D1 (kind=3)
    cpu2 = CpuKernelBackend(ht_bits=14)
    K3 = [100, 3]
    d1v, d1m = cpu2.expand_d1(K3, 10000)
    uv, _ = cpu2.build_d2_hash(K3, d1v, d1m, 10000, pair_cap=32, build_d2=True)
    # 100 - 9 = 91 where 9 = 3*3 is in D1 and 100 is in K (unique K - D1 => kind 3)
    cost91, meta91 = cpu2.ht_lookup(91)
    assert cost91 == 2
    _, op91, a91, b91, kind91 = unpack_meta(meta91)
    assert op91 == 1 and kind91 == 3, f"Expected K-D1 (kind=3), got op={op91} kind={kind91}"
    assert K3[a91] - uv[b91] == 91


def test_3_hash_table_min_cost_priority() -> None:
    cpu = CpuKernelBackend(ht_bits=12)
    K = [2, 4, 8]
    d1v, d1m = cpu.expand_d1(K, 1000)
    cpu.build_d2_hash(K, d1v, d1m, 1000, pair_cap=32, build_d2=True)
    # 4 is in K (cost 0) AND also 2+2 in D1 (cost 1): hash table MUST preserve cost 0!
    assert cpu.ht_lookup(4)[0] == 0
    assert cpu.ht_lookup(8)[0] == 0
    # 6 = 2+4 is in D1 (cost 1), not K
    assert cpu.ht_lookup(6)[0] == 1
    # 14 = 6+8 is in D2 (cost 2), not K or D1
    assert cpu.ht_lookup(14)[0] == 2
    # Missing value returns cost 9
    assert cpu.ht_lookup(997)[0] == 9
    # Deterministic hash64_slot matches mask
    s1 = hash64_slot(123456789012345678, cpu.ht_mask)
    assert 0 <= s1 <= cpu.ht_mask and s1 == hash64_slot(123456789012345678, cpu.ht_mask)


def test_4_multitarget_qr_overshoot_bilinear_divlift() -> None:
    cpu = CpuKernelBackend(ht_bits=14)
    # K has small blocks: 2, 3, 5, 7, 11 -> D1 has 6, 10, 12, ...
    K = [2, 3, 5, 7, 11]
    VL = 10_000_000
    d1v, d1m = cpu.expand_d1(K, VL)
    cpu.build_d2_hash(K, d1v, d1m, VL, pair_cap=48, build_d2=True)

    # 4a. Overshoot-QR: T = 10*1000 - 3 = 9997, v = 1000 (q=9, r=997 not in table; q+1=10 in D1, r2=3 in K!)
    c_over = cpu.probe_qr(9997, 1000, VL)
    assert c_over == 2 + 1 + 0, f"Expected Overshoot-QR cost 3, got {c_over}"
    # Overshoot blocked if (q+1)*v > VL
    c_blocked = cpu.probe_qr(9997, 1000, 9999)
    assert c_blocked == COST_INF, f"Overshoot-QR must respect VL; got {c_blocked}"

    # 4b. Exact Small-Divisor Lift: T = 50003 is unreachable in 1op/QR from v=300018,
    #     but L = T * 6 = 300018 == v, with d=6 in D1 (cost 1) => lift cost = 1 + 1 + 0 = 2!
    #     Actually test T = 50003 with v = 300020 => L = 300018 = v - 2 (2 in K, cost 0) => cost = 1 + 1 + 1 = 3!
    T_lift = 50003
    v_lift = 300020
    sc_on, nc_on, _ = cpu.score_candidates(
        [v_lift], [pack_meta(1, 0, 0, 1, 1)], [T_lift], [COST_INF], 0, VL, [],
        flags=0b11, div_bonus=0, seed=42
    )
    sc_off, nc_off, _ = cpu.score_candidates(
        [v_lift], [pack_meta(1, 0, 0, 1, 1)], [T_lift], [COST_INF], 0, VL, [],
        flags=0b01, div_bonus=0, seed=42
    )
    assert nc_on[0][0] == 3, f"Expected DivLift cost 3, got {nc_on[0][0]}"
    assert nc_off[0][0] == COST_INF, f"Expected no-DivLift COST_INF, got {nc_off[0][0]}"
    assert sc_on[0] > sc_off[0]

    # 4c. Bilinear high-anchor shift: T = 1_000_500, H = 1_000_000, v = 502 (diff=500=v-2)
    _, nc_bi, _ = cpu.score_candidates(
        [502], [pack_meta(1, 0, 0, 1, 1)], [1_000_500], [COST_INF], 0, VL, [1_000_000],
        flags=0b01, div_bonus=0, seed=42
    )
    assert nc_bi[0][0] == 2, f"Expected Bilinear shift cost 2, got {nc_bi[0][0]}"

    # 4d. Multi-target sum vs solo-max control arm:
    #     v_shared = 1000 helps 4 targets [1002, 1003, 1005, 1007] (each cost 1, gain=6 -> 4*(96+20)=464)
    #     v_solo   = 99999 hits 1 target [99999] directly (cost 0, gain=7 -> 112+48=160)
    targets_mt = [1002, 1003, 1005, 1007, 99999]
    old_c = [COST_INF] * 5
    sc_mt, _, _ = cpu.score_candidates(
        [1000, 99999], [pack_meta(1, 0, 0, 1, 1)] * 2, targets_mt, old_c, 0, VL, [],
        flags=0b01, div_bonus=0, seed=1
    )
    sc_solo, _, _ = cpu.score_candidates(
        [1000, 99999], [pack_meta(1, 0, 0, 1, 1)] * 2, targets_mt, old_c, 0, VL, [],
        flags=0b00, div_bonus=0, seed=1
    )
    assert sc_mt[0] > sc_mt[1], f"Multi-target arm must prefer shared basis: {sc_mt}"
    assert sc_solo[1] > sc_solo[0], f"Solo control arm must prefer direct single hit: {sc_solo}"


def test_5_transient_targets_scheduler_remat_and_recombine() -> None:
    # 5a. Relaxed 8-virtual-register program scheduled down to 5 physical registers
    #     with transient targets overwritten immediately.
    puz = Puzzle(
        id="syn_sched",
        starting_values=(3, 5),
        targets=(8, 15, 23, 64, 120),
        value_limit=10000,
        registers=5,
    )
    # Uses virtual registers 0..7 (8 virtual regs > 5 physical regs!)
    relaxed_prog = [
        ["+", 0, 1, 2],  # r2 = 8 (target!)
        ["*", 0, 1, 3],  # r3 = 15 (target!)
        ["+", 2, 3, 4],  # r4 = 23 (target, transient!)
        ["*", 2, 2, 5],  # r5 = 64 (target, transient!)
        ["*", 2, 3, 6],  # r6 = 120 (target, transient!)
        ["+", 5, 6, 7],  # r7 = 184 (dead non-target op, must be pruned!)
    ]
    sr = reschedule_program(puz.starting_values, puz.targets, relaxed_prog, puz.value_limit, reg_cap=5)
    assert sr.feasible, f"Scheduler failed: {sr.error}"
    assert sr.length == 5, f"Dead op should be pruned to 5 ops, got {sr.length}"
    vr = verify_program(puz, sr.program)
    assert vr.valid and vr.peak_live_regs <= 5, f"Verifier failed: {vr.error}, pk={vr.peak_live_regs}"

    # 5b. Recomputation: this program needs five registers unless one value is computed twice.
    puz_rm3 = Puzzle(
        id="syn_remat3",
        starting_values=(2, 3, 7),
        targets=(60, 57, 58),
        value_limit=10000,
        registers=4,
    )
    # v3 = 2+3 = 5, v4 = 3+7 = 10 (7 dies here!), v5 = 5*10 = 50,
    # t1 = 50 + 10 = 60, v7 = 50 + 5 = 55, t2 = 55 + 2 = 57, t3 = 55 + 3 = 58
    # Without remat, {2, 3, 5, 10, 50} = 5 live > 4.
    # Rematerializing v3 = 2+3 after t1 lets v3 die at v5 => peak_live drops to 4!
    prog_rm3 = [
        ["+", 0, 1, 3],  # r3 = 5  (2+3)
        ["+", 1, 2, 4],  # r4 = 10 (3+7) -> 7 dies here
        ["*", 3, 4, 5],  # r5 = 50
        ["+", 5, 4, 6],  # r6 = 60 (target)
        ["+", 5, 3, 7],  # r7 = 55
        ["+", 7, 0, 8],  # r8 = 57 (target)
        ["+", 7, 1, 9],  # r9 = 58 (target)
    ]
    sr3 = reschedule_program(
        puz_rm3.starting_values, puz_rm3.targets, prog_rm3, puz_rm3.value_limit,
        reg_cap=4, max_remat=6,
    )
    assert sr3.feasible, f"Remat scheduler failed: {sr3.error}"
    vr3 = verify_program(puz_rm3, sr3.program)
    assert vr3.valid and vr3.peak_live_regs <= 4, f"Remat verifier failed: {vr3.error} pk={vr3.peak_live_regs}"

    # 5c. Cross-recipe DAG recombination merges best halves of two diverse programs
    puz_rc = Puzzle(
        id="syn_recomb",
        starting_values=(3, 7),
        targets=(21, 100),
        value_limit=10000,
        registers=48,
    )
    # Prog A computes 21 in 1 op (3*7) and 100 clumsily in 5 ops
    prog_a = [
        ["*", 0, 1, 2],  # 21
        ["+", 2, 2, 3],  # 42
        ["+", 3, 3, 4],  # 84
        ["+", 4, 1, 5],  # 91
        ["+", 5, 0, 6],  # 94
        ["+", 6, 0, 7],  # 97
        ["+", 7, 0, 8],  # 100 (7 ops total)
    ]
    # Prog B computes 100 in 2 ops (3+7=10, 10*10=100) and 21 clumsily in 3 ops
    prog_b = [
        ["+", 0, 1, 2],  # 10
        ["*", 2, 2, 3],  # 100
        ["+", 2, 2, 4],  # 20
        ["/", 0, 0, 5],  # 1
        ["+", 4, 5, 6],  # 21 (5 ops total)
    ]
    rc = recombine_programs(puz_rc.starting_values, puz_rc.targets, [prog_a, prog_b], puz_rc.value_limit, reg_cap=48)
    assert rc.feasible and rc.length == 3, f"Expected recombined 3 ops, got {rc.length} ({rc.error})"
    vr_rc = verify_program(puz_rc, rc.program)
    assert vr_rc.valid and vr_rc.length == 3


def test_6_end_to_end_cold_and_semicold_driver() -> None:
    puz = Puzzle(
        id="syn_e2e",
        starting_values=(5, 11, 17),
        targets=(22, 55, 187, 242, 935, 1001),
        value_limit=10_000_000,
        registers=48,
    )
    cpu = CpuKernelBackend(ht_bits=14)
    cfg = BeamConfig(
        beam_width=4,
        max_steps=40,
        v_max=52,
        d1_pair_cap=32,
        time_budget_sec=5.0,
        seed=77,
    )
    res_cold = run_basisbeam_puzzle(puz, cfg, cpu, mode="cold", n_seeds=2)
    assert res_cold["solved"] and res_cold["verified"], f"Cold E2E failed: {res_cold}"
    assert res_cold["provenance"] == "cold"
    vr_c = verify_program(puz, res_cold["program"])
    assert vr_c.valid and vr_c.peak_live_regs <= 48

    # Semi-cold using the cold solution as a synthetic parent
    res_semi = run_basisbeam_puzzle(
        puz, cfg, cpu, mode="semi_cold", parent_prog=res_cold["program"], n_seeds=2
    )
    assert res_semi["solved"] and res_semi["verified"], f"Semi-cold E2E failed: {res_semi}"
    assert res_semi["provenance"] == "parent_derived"
    vr_s = verify_program(puz, res_semi["program"])
    assert vr_s.valid and vr_s.peak_live_regs <= 48


def test_7_d2_hash_diagonal_cost2_beats_offdiag_cost3() -> None:
    cpu = CpuKernelBackend(ht_bits=12)
    K = [2, 3]
    d1v, d1m = cpu.expand_d1(K, 10000)
    uv, um = cpu.build_d2_hash(K, d1v, d1m, 10000, pair_cap=32, build_d2=True)
    # 36 is reachable as 6*6 (cost 2, diagonal D1*D1) and 4*9 (cost 3, off-diagonal D1*D1).
    cost36, meta36 = cpu.ht_lookup(36)
    assert cost36 == 2, f"Expected cost 2 for 36=6*6, got cost={cost36}"
    steps = _decode_ht_meta(36, meta36, K, np.array(uv, dtype=np.uint64), np.array(um, dtype=np.uint64))
    assert steps is not None and len(steps) == 2, f"Expected 2-op witness for 36, got {steps}"


def test_8_recombine_fibonacci_dag_is_polynomial() -> None:
    # 40-step Fibonacci addition DAG with heavy shared ancestry: would take ~2^40 without memoization.
    prog_a: list[list] = []
    vals = [1, 2]
    for step in range(40):
        a_idx, b_idx = step, step + 1
        d_idx = step + 2
        prog_a.append(["+", a_idx, b_idx, d_idx])
        vals.append(vals[a_idx] + vals[b_idx])
    target = vals[-1]
    puz = Puzzle(
        id="syn_fib",
        starting_values=(1, 2),
        targets=(target,),
        value_limit=10**18,
        registers=48,
    )
    t0 = time.perf_counter()
    res = recombine_programs(
        puz.starting_values, puz.targets, [prog_a, prog_a], puz.value_limit,
        reg_cap=48, max_vregs=64, seed=11,
    )
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"Fibonacci DAG recombination took too long: {dt:.2f}s"
    assert res.feasible and res.length == 40, f"Unexpected recombine result: {res}"
    vr = verify_program(puz, res.program)
    assert vr.valid and vr.length == 40

    # Mutual cycle in combined recipe pool (A->B in prog1, B->A in prog2) must still find acyclic cover.
    puz_cyc = Puzzle(
        id="syn_cyc",
        starting_values=(2, 3),
        targets=(10, 12),
        value_limit=1000,
        registers=48,
    )
    # prog1: 5=2+3, 10=5+5, 12=10+2 (12 depends on 10)
    prog1 = [["+", 0, 1, 2], ["+", 2, 2, 3], ["+", 3, 0, 4]]
    # prog2: 6=2*3, 12=6+6, 10=12-2 (10 depends on 12)
    prog2 = [["*", 0, 1, 2], ["+", 2, 2, 3], ["-", 3, 0, 4]]
    rc_cyc = recombine_programs(
        puz_cyc.starting_values, puz_cyc.targets, [prog1, prog2], puz_cyc.value_limit,
        reg_cap=48, seed=13,
    )
    assert rc_cyc.feasible and rc_cyc.length <= 3, f"Cyclic pool recombination failed: {rc_cyc}"
    assert verify_program(puz_cyc, rc_cyc.program).valid


def test_9_semi_cold_remaps_skipped_register_gaps() -> None:
    # Reproduces the skipped-register gap case: parent writes its 3-step chain to register 47.
    puz = Puzzle(
        id="syn_gap",
        starting_values=(2, 3),
        targets=(11, 22),
        value_limit=10000,
        registers=48,
    )
    parent = [
        ["+", 0, 1, 47],   # 5 in r47
        ["+", 47, 0, 47],  # 7 in r47
        ["+", 47, 0, 47],  # 9 in r47
        ["+", 47, 0, 47],  # 11 in r47 (target)
        ["+", 47, 47, 47], # 22 in r47 (target)
        ["+", 0, 0, 2],
        ["+", 2, 0, 2],
        ["+", 2, 0, 2],
        ["+", 2, 0, 2],
        ["+", 2, 0, 2],
    ]
    assert verify_program(puz, parent).valid
    st, _ = build_semi_cold_seed(puz, parent, keep_frac=0.30)
    # Retained prefix has 3 ops writing to a single remapped slot (r2), so K is compact [2, 3, 9].
    assert st.K == [2, 3, 9], f"Expected compact K=[2, 3, 9], got {st.K}"
    assert len(st.prog) == 3
    nxt = _commit_steps_to_state(st, [("+", 9, 2, 11), ("+", 11, 11, 22)], puz, v_cap=48)
    assert nxt is not None
    vr = verify_program(puz, nxt.prog)
    assert vr.valid, f"Committed semi-cold program invalid: {vr.error}"
    sr = reschedule_program(puz.starting_values, puz.targets, nxt.prog, puz.value_limit, reg_cap=48)
    assert sr.feasible and verify_program(puz, sr.program).valid


def test_10_gpu_d2_mitm_honors_enable_mt_sum_ablation() -> None:
    # Exercise _solve_gpu_d2_mitm_seed through a CPU adapter matching GpuKernelBackend's interface.
    class _CpuD2Adapter:
        def __init__(self) -> None:
            self.cpu = CpuKernelBackend(ht_bits=14)
            self.last_d1_vals = np.zeros(0, dtype=np.uint64)
            self.last_d1_meta = np.zeros(0, dtype=np.uint64)

        def build_gpu_d2(self, K, VL, d1_pair_cap):
            d1v, d1m = self.cpu.expand_d1(K, VL)
            uv, um = self.cpu.build_d2_hash(K, d1v, d1m, VL, pair_cap=d1_pair_cap, build_d2=True)
            self.last_d1_vals = np.array(uv, dtype=np.uint64)
            self.last_d1_meta = np.array(um, dtype=np.uint64)
            return len(uv)

        def batch_lookup_ht(self, queries):
            out = np.full(len(queries), SENTINEL_U64, dtype=np.uint64)
            for idx, q in enumerate(queries):
                c, m = self.cpu.ht_lookup(int(q))
                if c <= 3:
                    out[idx] = np.uint64(m)
            return out

    # Target 19 requires 2 ops from [2, 3] (e.g. 2*3=6, 6*3=18? wait: 2+3=5, 5*3=15 -> 3 ops; or 3*3=9, 9+9=18 -> 3 ops),
    # while target 60 = 20*3? Let's pick [2, 3] with targets (29, 9):
    # uncov sorted ascending is [9, 29] -> wait, we want smaller target harder than larger target!
    # Pick K=[2, 7]: targets (19, 49).
    # Sorted ascending: uncov[0]=19 (needs 2 ops: 7+7=14? no 14+2=16; 7+2=9, 9+9=18, ... 19 needs 3 ops),
    # while uncov[1]=49 = 7*7 (1 op directly in D1!).
    puz = Puzzle(
        id="syn_mt_ablation",
        starting_values=(2, 7),
        targets=(19, 49),
        value_limit=100000,
        registers=48,
    )
    ad = _CpuD2Adapter()
    st_mt = _solve_gpu_d2_mitm_seed(
        puz, ad, init_K=[2, 7], init_prog=[], v_cap=48, d1_pair_cap=32,
        seed_variant=0, enable_mt_sum=True, enable_div_lift=False,
        deadline=time.perf_counter() + 5.0, best_len_bound=None,
    )
    st_solo = _solve_gpu_d2_mitm_seed(
        puz, ad, init_K=[2, 7], init_prog=[], v_cap=48, d1_pair_cap=32,
        seed_variant=0, enable_mt_sum=False, enable_div_lift=False,
        deadline=time.perf_counter() + 5.0, best_len_bound=None,
    )
    assert st_mt is not None and st_solo is not None
    assert verify_program(puz, st_mt.prog).valid
    assert verify_program(puz, st_solo.prog).valid
    # Multi-target mode immediately picks the 1-op target 49=7*7 on its first instruction,
    # whereas solo_control must synthesize the first target (19) before touching 49.
    assert st_mt.prog[0][:3] == ["*", 1, 1], f"Expected mt_nodiv to hit 49=7*7 first, got {st_mt.prog[:2]}"
    assert st_solo.prog[0][:3] != ["*", 1, 1], f"Expected solo_control to work on 19 first, got {st_solo.prog[:2]}"


def main() -> int:
    t0 = time.perf_counter()
    tests = [
        test_1_static_kernel_limits,
        test_2_arithmetic_and_overflow_guards,
        test_3_hash_table_min_cost_priority,
        test_4_multitarget_qr_overshoot_bilinear_divlift,
        test_5_transient_targets_scheduler_remat_and_recombine,
        test_6_end_to_end_cold_and_semicold_driver,
        test_7_d2_hash_diagonal_cost2_beats_offdiag_cost3,
        test_8_recombine_fibonacci_dag_is_polynomial,
        test_9_semi_cold_remaps_skipped_register_gaps,
        test_10_gpu_d2_mitm_honors_enable_mt_sum_ablation,
    ]
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({(time.perf_counter() - ts)*1000:.1f} ms)")
    total = time.perf_counter() - t0
    print(f"ALL {len(tests)} CPU UNIT TESTS PASSED in {total:.2f}s (ZERO GPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
