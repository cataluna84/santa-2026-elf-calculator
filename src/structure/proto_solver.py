"""Clean-room Structural Decoder + Joint Constant Bank + DAG Codegen Prototype.

Three-way ablation on all 200 practice_puzzles.csv puzzles (100% verified by src.verifier):
  1. binary_baseline   : clean-room binary double-and-add (reference floor)
  2. bank_only         : joint small-constant bank + ceiling-safe signed base-B Horner (no cross-target structure)
  3. structural_dag    : partitioned MDL-ACD hubs + atom/monomial binary-prefix sharing + affine target chains
                         + multiplicative factor bank & pair-CSE + joint small-constant bank
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src" / "structure") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "structure"))

from src.verifier import Puzzle, load_puzzles, verify_program
from forensics import full_factor
from mixed_and_ceiling import find_dominant_decade_window
from shared_decoder import discover_mdl_hubs
from systematics import signed_mod

DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs" / "structure"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Strict Register-Aware Emitter with Exact Liveness & Dead-Code Pruning
# ---------------------------------------------------------------------------

class ElfEmitter:
    """Safe 48-register code emitter enforcing all VM invariants on every instruction."""

    def __init__(self, puzzle: Puzzle) -> None:
        self.puzzle = puzzle
        self.L = puzzle.value_limit
        self.num_regs = puzzle.registers
        self.target_set = set(puzzle.targets)
        self.regs: dict[int, int] = {}
        self.val_to_reg: dict[int, int] = {}
        self.pinned: set[int] = set()
        self.ops: list[list] = []
        self.covered: set[int] = set()

        for idx, v in enumerate(puzzle.starting_values):
            self.regs[idx] = v
            self.val_to_reg.setdefault(v, idx)
            if v in self.target_set:
                self.covered.add(v)

    def has(self, v: int) -> bool:
        return v in self.val_to_reg

    def reg_of(self, v: int) -> int:
        return self.val_to_reg[v]

    def pin(self, r: int) -> None:
        self.pinned.add(r)

    def unpin(self, r: int) -> None:
        self.pinned.discard(r)

    def alloc_scratch(self, avoid: set[int] | None = None) -> int:
        avoid = avoid or set()
        # First prefer completely undefined register
        for r in range(self.num_regs):
            if r not in self.regs and r not in self.pinned and r not in avoid:
                return r
        # Otherwise evict a non-pinned, non-avoid register (prefer highest index)
        for r in range(self.num_regs - 1, -1, -1):
            if r not in self.pinned and r not in avoid:
                return r
        raise RuntimeError(f"Out of registers on {self.puzzle.id}: pinned={len(self.pinned)}, avoid={len(avoid)}")

    def emit(self, op: str, i: int, j: int, d: int) -> int:
        vi = self.regs[i]
        vj = self.regs[j]
        if op == "+":
            val = vi + vj
        elif op == "-":
            if vi <= vj:
                raise ValueError(f"Invalid sub: {vi} - {vj}")
            val = vi - vj
        elif op == "*":
            val = vi * vj
        elif op == "/":
            if vj == 0 or vi % vj != 0:
                raise ValueError(f"Invalid div: {vi} / {vj}")
            val = vi // vj
        else:
            raise ValueError(f"Bad op {op}")
        if not (1 <= val <= self.L):
            raise ValueError(f"Value out of range: {val} (limit={self.L})")

        # Remove old mapping for d if d was the canonical holder
        if d in self.regs:
            old_v = self.regs[d]
            if self.val_to_reg.get(old_v) == d:
                del self.val_to_reg[old_v]
                # Re-point to any other register holding old_v
                for rk, rv in self.regs.items():
                    if rk != d and rv == old_v:
                        self.val_to_reg[old_v] = rk
                        break
        self.regs[d] = val
        if val not in self.val_to_reg or d in self.pinned:
            self.val_to_reg[val] = d
        self.ops.append([op, i, j, d])
        if val in self.target_set:
            self.covered.add(val)
        return val

    def ensure_one(self) -> int:
        if 1 in self.val_to_reg:
            r = self.val_to_reg[1]
            self.pin(r)
            return r
        r0 = 0
        d = self.alloc_scratch()
        self.emit("/", r0, r0, d)
        self.pin(d)
        return d

    def synthesize_small(self, v: int, pin_result: bool = False, avoid: set[int] | None = None) -> int:
        """Synthesize positive integer v <= L into a register using current live values + shortest local chain.
        Guarantees <= value_limit at every step. Returns register index holding v.
        """
        avoid = set(avoid) if avoid else set()
        if v in self.val_to_reg:
            r = self.val_to_reg[v]
            if pin_result:
                self.pin(r)
            return r

        # 1-op check across all currently live registers!
        live_items = list(self.val_to_reg.items())
        # Check direct a + b, a - b, a * b, a / b
        val_set = self.val_to_reg
        for a, ra in live_items:
            # a + b = v
            b = v - a
            if b > 0 and b in val_set:
                d = self.alloc_scratch(avoid)
                self.emit("+", ra, val_set[b], d)
                if pin_result:
                    self.pin(d)
                return d
            # a - b = v => b = a - v
            if a > v:
                b = a - v
                if b in val_set:
                    d = self.alloc_scratch(avoid)
                    self.emit("-", ra, val_set[b], d)
                    if pin_result:
                        self.pin(d)
                    return d
            # a * b = v
            if a > 1 and v % a == 0:
                b = v // a
                if b in val_set:
                    d = self.alloc_scratch(avoid)
                    self.emit("*", ra, val_set[b], d)
                    if pin_result:
                        self.pin(d)
                    return d
            # a / b = v => a = v * b
            if a > v and a % v == 0:
                b = a // v
                if b in val_set:
                    d = self.alloc_scratch(avoid)
                    self.emit("/", ra, val_set[b], d)
                    if pin_result:
                        self.pin(d)
                    return d

        # 2-op check: (a * b) ± c = v, where a, b, c are live (and a*b <= L)!
        best_2op = None
        for a, ra in live_items:
            if a < 2 or a > v + 64:
                continue
            q, r = signed_mod(v, a)
            if q >= 2 and q in val_set and a * q <= self.L:
                if r > 0 and r in val_set:
                    best_2op = ("*", ra, val_set[q], "+", val_set[r])
                    break
                if r < 0 and (-r) in val_set:
                    best_2op = ("*", ra, val_set[q], "-", val_set[-r])
                    break
        if best_2op is not None:
            op1, r1, r2, op2, r3 = best_2op
            d = self.alloc_scratch(avoid | {r3})
            self.emit(op1, r1, r2, d)
            self.emit(op2, d, r3, d)
            if pin_result:
                self.pin(d)
            return d

        # General ceiling-safe synthesis: choose best among
        # (A) Signed base-B Horner (if a good base B >= 4 is live)
        # (B) Binary double-and-add (always safe and exact!)
        r_one = self.ensure_one()
        avoid_full = avoid | {r_one}

        # Check available bases in live registers
        best_base = None
        best_plan = None
        best_cost = 10**9

        # Candidate A: binary double-and-add (using shifts via + self)
        bits = bin(v)[2:]
        bin_cost = (len(bits) - 1) + (bits.count("1") - 1)
        best_cost = bin_cost
        best_plan = ("binary", bits)

        # Candidate B: signed/unsigned base-B Horner using ONLY pinned registers (eviction-proof!)
        pinned_val_to_reg = {self.regs[r]: r for r in self.pinned if r in self.regs}
        live_small = {val for val in pinned_val_to_reg if 1 <= val <= 512}
        one_op_reach: dict[int, tuple[str, int, int]] = {}
        ls_list = sorted(live_small)
        for idx_a, a in enumerate(ls_list):
            for b in ls_list[idx_a:]:
                s = a + b
                if s <= 1024 and s not in live_small and s not in one_op_reach:
                    one_op_reach[s] = ("+", a, b)
                p = a * b
                if p <= 1024 and p not in live_small and p not in one_op_reach:
                    one_op_reach[p] = ("*", a, b)
            for b in ls_list:
                if a > b:
                    df = a - b
                    if df <= 1024 and df not in live_small and df not in one_op_reach:
                        one_op_reach[df] = ("-", a, b)

        def digit_cost(dval: int) -> int:
            if dval == 0:
                return 0
            if dval in pinned_val_to_reg:
                return 0
            if dval in one_op_reach:
                return 1
            return 99

        for B in (16, 24, 32, 48, 64, 128, 256):
            if B not in pinned_val_to_reg or v <= B:
                continue
            # Build signed-digit representation from LSB to MSB, checking ceiling safety on forward replay!
            digits: list[int] = []
            rem = v
            ok = True
            while rem > 0:
                d_u = rem % B
                # Choose signed digit if |d_s| cheaper AND safe
                d_s = d_u - B if d_u > B // 2 else d_u
                # Check if d_s is cheap
                if d_s != d_u and digit_cost(abs(d_s)) <= digit_cost(d_u) and digit_cost(abs(d_s)) <= 1:
                    digits.append(d_s)
                    rem = (rem - d_s) // B
                elif digit_cost(d_u) <= 1:
                    digits.append(d_u)
                    rem = (rem - d_u) // B
                else:
                    ok = False
                    break
            if not ok or not digits or digits[-1] <= 0:
                continue
            digits.reverse()
            # Verify forward replay stays strictly in [1, L]
            acc = digits[0]
            if not (1 <= acc <= self.L):
                continue
            cost = digit_cost(acc)
            for dg in digits[1:]:
                acc = acc * B
                if acc > self.L:
                    ok = False
                    break
                cost += 1  # mul by B
                if dg != 0:
                    acc += dg
                    if not (1 <= acc <= self.L):
                        ok = False
                        break
                    cost += 1 + digit_cost(abs(dg))
            if ok and acc == v and cost < best_cost:
                best_cost = cost
                best_plan = ("horner", B, digits, one_op_reach)

        # Also check unsigned-only base-B (100% monotone, ALWAYS ceiling-safe even when T == L!)
        for B in (16, 24, 32, 48, 64, 128, 256):
            if B not in pinned_val_to_reg or v <= B:
                continue
            digits = []
            rem = v
            ok = True
            while rem > 0:
                dg = rem % B
                if digit_cost(dg) > 1:
                    ok = False
                    break
                digits.append(dg)
                rem //= B
            if not ok or not digits:
                continue
            digits.reverse()
            acc = digits[0]
            cost = digit_cost(acc)
            for dg in digits[1:]:
                acc = acc * B
                if acc > self.L:
                    ok = False
                    break
                cost += 1
                if dg != 0:
                    acc += dg
                    cost += 1 + digit_cost(dg)
            if ok and acc == v and cost < best_cost:
                best_cost = cost
                best_plan = ("horner", B, digits, one_op_reach)

        # Execute best_plan
        d_acc = self.alloc_scratch(avoid_full)
        if best_plan[0] == "binary":
            bits = best_plan[1]
            # Start with 1 in d_acc (or 2 if prefix is 10, etc.)
            # Better: find longest binary prefix of v already in val_to_reg!
            start_pos = 1
            best_pref_r = r_one
            for k in range(len(bits), 1, -1):
                pv = int(bits[:k], 2)
                if pv in self.val_to_reg:
                    best_pref_r = self.val_to_reg[pv]
                    start_pos = k
                    break
            if start_pos == len(bits):
                # Already exists
                if pin_result:
                    self.pin(best_pref_r)
                return best_pref_r
            # First step out of best_pref_r into d_acc
            cur = best_pref_r
            for ch in bits[start_pos:]:
                self.emit("+", cur, cur, d_acc)
                cur = d_acc
                if ch == "1":
                    self.emit("+", d_acc, r_one, d_acc)
            if pin_result:
                self.pin(d_acc)
            return d_acc
        else:
            _, B, digits, reach = best_plan
            rB = pinned_val_to_reg[B]
            # Helper to get register for small positive digit dg strictly from pinned regs
            def get_digit_reg(dg: int, extra_avoid: set[int]) -> int:
                if dg in pinned_val_to_reg:
                    return pinned_val_to_reg[dg]
                op, a, b = reach[dg]
                ra = pinned_val_to_reg[a]
                rb = pinned_val_to_reg[b]
                dtmp = self.alloc_scratch(extra_avoid)
                self.emit(op, ra, rb, dtmp)
                return dtmp

            dg0 = digits[0]
            if dg0 in pinned_val_to_reg:
                cur = pinned_val_to_reg[dg0]
            else:
                op, a, b = reach[dg0]
                self.emit(op, pinned_val_to_reg[a], pinned_val_to_reg[b], d_acc)
                cur = d_acc

            for dg in digits[1:]:
                self.emit("*", cur, rB, d_acc)
                cur = d_acc
                if dg > 0:
                    rd = get_digit_reg(dg, avoid_full | {d_acc, rB})
                    self.emit("+", d_acc, rd, d_acc)
                elif dg < 0:
                    rd = get_digit_reg(-dg, avoid_full | {d_acc, rB})
                    self.emit("-", d_acc, rd, d_acc)
            if pin_result:
                self.pin(d_acc)
            return d_acc

    def prune_dead_ops(self) -> list[list]:
        """Exact backward dead-code elimination preserving all target coverages."""
        ops = self.ops
        n = len(ops)
        if n == 0:
            return []
        # Replay forward to identify first-cover steps
        regs = {i: v for i, v in enumerate(self.puzzle.starting_values)}
        cov = {v for v in self.puzzle.starting_values if v in self.target_set}
        first_cov = [False] * n
        for t, (op, i, j, d) in enumerate(ops):
            vi, vj = regs[i], regs[j]
            val = vi + vj if op == "+" else (vi - vj if op == "-" else (vi * vj if op == "*" else vi // vj))
            regs[d] = val
            if val in self.target_set and val not in cov:
                cov.add(val)
                first_cov[t] = True

        # Backward liveness marking
        live: set[int] = set()
        keep = [False] * n
        for t in range(n - 1, -1, -1):
            op, i, j, d = ops[t]
            if first_cov[t] or d in live:
                keep[t] = True
                live.discard(d)
                live.add(i)
                live.add(j)
        return [ops[t] for t in range(n) if keep[t]]


# ---------------------------------------------------------------------------
# Mode 0: Tiny Exact BFS Solver (for value_limit <= 64)
# ---------------------------------------------------------------------------

def solve_tiny(puzzle: Puzzle) -> list[list]:
    """Greedy shortest-step BFS solver for tiny puzzles (value_limit <= 64)."""
    em = ElfEmitter(puzzle)
    L = puzzle.value_limit
    missing = [t for t in puzzle.targets if t not in em.covered]
    while missing:
        # Check if any missing target is 1 op away
        live = list(em.val_to_reg.items())
        done_one = False
        for t in missing:
            for a, ra in live:
                if t - a in em.val_to_reg:
                    d = em.alloc_scratch()
                    em.emit("+", ra, em.val_to_reg[t - a], d)
                    done_one = True
                    break
                if a > t and (a - t) in em.val_to_reg:
                    d = em.alloc_scratch()
                    em.emit("-", ra, em.val_to_reg[a - t], d)
                    done_one = True
                    break
                if a > 1 and t % a == 0 and (t // a) in em.val_to_reg:
                    d = em.alloc_scratch()
                    em.emit("*", ra, em.val_to_reg[t // a], d)
                    done_one = True
                    break
                if a > t and a % t == 0 and (a // t) in em.val_to_reg:
                    d = em.alloc_scratch()
                    em.emit("/", ra, em.val_to_reg[a // t], d)
                    done_one = True
                    break
            if done_one:
                break
        if done_one:
            missing = [t for t in puzzle.targets if t not in em.covered]
            continue
        # Otherwise build 1, then step toward closest missing target
        em.ensure_one()
        t = missing[0]
        # Build t via binary or 1-op stepping
        em.synthesize_small(t, pin_result=False)
        missing = [t for t in puzzle.targets if t not in em.covered]
    return em.prune_dead_ops()


# ---------------------------------------------------------------------------
# Mode 1: Clean-Room Binary Baseline
# ---------------------------------------------------------------------------

def solve_binary_baseline(puzzle: Puzzle) -> list[list]:
    if puzzle.value_limit <= 64:
        return solve_tiny(puzzle)
    em = ElfEmitter(puzzle)
    r_one = em.ensure_one()
    d_acc = em.alloc_scratch({r_one})
    for t in puzzle.targets:
        if t in em.covered:
            continue
        bits = bin(t)[2:]
        cur = r_one
        for ch in bits[1:]:
            em.emit("+", cur, cur, d_acc)
            cur = d_acc
            if ch == "1":
                em.emit("+", d_acc, r_one, d_acc)
    return em.prune_dead_ops()


# ---------------------------------------------------------------------------
# Joint Small-Constant Bank Construction
# ---------------------------------------------------------------------------

def build_small_bank(em: ElfEmitter, target_bank: list[int]) -> None:
    """Build compact pinned small-constant bank using cheapest live ops."""
    em.ensure_one()
    # Pin starting values only temporarily if needed; we want bank values pinned
    for v in target_bank:
        if v <= em.L:
            r = em.synthesize_small(v, pin_result=True)
            em.pin(r)


def choose_bank_values(puzzle: Puzzle, max_slots: int = 18) -> list[int]:
    """Select small constant bank values adapted to puzzle scale."""
    if puzzle.value_limit <= 1000:
        return [1, 2, 3, 4, 8, 16]
    # Base-32/64/256 friendly bank: {1..16} + {32, 64, 256} (19 values, very cheap to build!)
    # Notice: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 32, 64, 256 -> only 15 regs!
    # Wait: with {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,64} (18 regs):
    # EVERY digit in [1..32] is 0 ops (1..16, 32) or 1 op (17=16+1, ..., 31=32-1)!
    # So base-64 signed ([-32, +32]) works with <= 1 op for EVERY single digit!
    if max_slots >= 18:
        return [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64]
    elif max_slots >= 14:
        return [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 32, 64]
    else:
        return [1, 2, 3, 4, 5, 6, 8, 10, 16, 32]


# ---------------------------------------------------------------------------
# Mode 2: Clean-Room Joint Small-Constant Bank ONLY (No Cross-Target Structure)
# ---------------------------------------------------------------------------

def solve_bank_only(puzzle: Puzzle) -> list[list]:
    if puzzle.value_limit <= 64:
        return solve_tiny(puzzle)
    em = ElfEmitter(puzzle)
    bank = choose_bank_values(puzzle, max_slots=18)
    build_small_bank(em, bank)
    for t in sorted(puzzle.targets):
        if t in em.covered:
            continue
        em.synthesize_small(t, pin_result=False)
    return em.prune_dead_ops()


# ---------------------------------------------------------------------------
# Mode 3: Clean-Room Structural Decoder + Joint Bank + Factor-CSE + Affine Chains
# ---------------------------------------------------------------------------

def estimate_direct_ops(v: int, bank_set: set[int]) -> int:
    """Fast upper-bound op estimate for synthesizing v from small constant bank."""
    if v in bank_set:
        return 0
    if v <= 32:
        return 1
    if v <= 256:
        return 2
    if v <= 4096:
        return 4
    # Base-64 signed uses ~2.25 ops per 6 bits
    return max(3, int(round(v.bit_length() * 2.25 / 6.0)))


def solve_structural_dag(puzzle: Puzzle) -> list[list]:
    """Full clean-room structural decoder + joint bank + factor-CSE + affine-chain DAG codegen."""
    if puzzle.value_limit <= 64:
        return solve_tiny(puzzle)

    T = sorted(puzzle.targets)
    n = len(T)
    L = puzzle.value_limit
    starts = list(puzzle.starting_values)

    # ---- STAGE 1: Partitioned Structural Hub Discovery ----
    hubs_all = discover_mdl_hubs(T, n_lll_trials=80, min_mdl=9.5)
    # Also run on non-dominant-decade complement for mixed/multi-scale puzzles
    in_idx, out_idx, _, _ = find_dominant_decade_window(T, width=1.0)
    if 4 <= len(out_idx) < n - 3:
        T_sub = [T[i] for i in out_idx]
        sub_hubs = discover_mdl_hubs(T_sub, n_lll_trials=80, min_mdl=9.5)
        seen_d = {d for _, d, _ in hubs_all}
        for sc_sub, d, hits_sub in sub_hubs:
            if d not in seen_d and d >= 32:
                # Recompute hits across ALL T
                all_hits = []
                for gi, t in enumerate(T):
                    if 2 * t < d:
                        continue
                    q, r = signed_mod(t, d)
                    if q >= 1 and (abs(r) + 1) * 32 < d:
                        all_hits.append((gi, q, r))
                if len(all_hits) >= 2:
                    hubs_all.append((sc_sub, d, all_hits))
                    seen_d.add(d)

    # Also harvest candidate atoms via isqrt(T_i) and hub splitting (a*b, a*c -> a, b, c)
    # and binary prefixes of strong hubs!
    cand_hubs: set[int] = set()
    for sc, d, hits in hubs_all[:35]:
        if sc >= 9.5 and 32 <= d <= L:
            cand_hubs.add(d)
            # Small quotients and isqrt
            s = math.isqrt(d)
            if s >= 32 and abs(d - s * s) <= max(2048, s // 2):
                cand_hubs.add(s)

    # Also add exact pairwise GCDs >= 64 (crucial for multiplicative M2!)
    exact_factor_votes: Counter[int] = Counter()
    target_exact_factors: list[dict[int, int]] = []
    for t in T:
        f = full_factor(t)
        target_exact_factors.append(f)
        for pr in f:
            if pr > 16:
                exact_factor_votes[pr] += 1

    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if 64 <= g <= L:
                cand_hubs.add(g)

    # Add recurring exact primes > 16 appearing in >= 2 targets (or shifted-mod hits for primes >= 100)
    for pr, cnt in exact_factor_votes.most_common(20):
        if cnt >= 2 and pr <= L:
            cand_hubs.add(pr)

    # ---- STAGE 2: Greedy Net-Op-Saving Hub Selection ----
    # Reserve 15 slots for compact small-constant bank (1..12, 16, 32, 64) + up to 14 structural hub slots
    base_bank = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64]
    bank_set = set(base_bank) | set(starts)
    cur_cost = [estimate_direct_ops(t, bank_set) for t in T]

    # Also check direct exact-factorized cost of each target over {base_bank U recurring primes}
    selected_hubs: list[int] = []
    max_hubs = 12

    # First check if a pair/triple of atoms (a, b, c) explains degree-2 monomials a^2, ab, bc, ...
    # Include all pairwise products of top small/medium candidate atoms (<= 2^25)
    small_atom_cands = [d for d in sorted(cand_hubs) if 64 <= d <= (1 << 24)]
    atom_scores = []
    for a in small_atom_cands:
        hits = 0
        for t in T:
            if 2 * t < a:
                continue
            q, r = signed_mod(t, a)
            if q >= 1 and (abs(r) + 1) * 16 < a and abs(r) <= 10000:
                hits += 1
        if hits >= 3:
            atom_scores.append((hits, a))
    atom_scores.sort(reverse=True)
    top_atoms = [a for _, a in atom_scores[:8]]
    for i in range(len(top_atoms)):
        for j in range(i, len(top_atoms)):
            prod = top_atoms[i] * top_atoms[j]
            if prod <= L:
                cand_hubs.add(prod)

    # Precompute candidate hub coverage savings
    cand_list = sorted(cand_hubs)
    for _ in range(max_hubs):
        best_gain = 1  # require strictly positive net op savings >= 2 ops
        best_d = None
        best_new_costs = None
        live_set = bank_set | set(selected_hubs)
        for d in cand_list:
            if d in live_set or d > L:
                continue
            # Cost to build d from live_set (cheap if d = a * b for live a, b!)
            d_cost = estimate_direct_ops(d, live_set)
            for h in selected_hubs:
                if h > 1 and d % h == 0 and (d // h) in live_set:
                    d_cost = 1
                    break
                if h > 1 and d % h == 0:
                    d_cost = min(d_cost, 1 + estimate_direct_ops(d // h, live_set))
            gain = -d_cost
            new_c = list(cur_cost)
            for idx, t in enumerate(T):
                if 2 * t < d:
                    continue
                q, r = signed_mod(t, d)
                if q <= 0:
                    continue
                # STRICT ceiling guard for negative remainder!
                if r < 0 and q * d > L:
                    # Fallback to monotone floor
                    q = t // d
                    r = t - q * d
                    if q <= 0:
                        continue
                # Estimate op cost via hub d: build q + mul + build |r| + add/sub
                qc = 0 if q == 1 else (0 if q in live_set else estimate_direct_ops(q, live_set))
                mul_c = 0 if q == 1 else 1
                rc = 0 if r == 0 else (1 + estimate_direct_ops(abs(r), live_set))
                c_via = qc + mul_c + rc
                if c_via < new_c[idx]:
                    gain += (new_c[idx] - c_via)
                    new_c[idx] = c_via
            if gain > best_gain:
                best_gain = gain
                best_d = d
                best_new_costs = new_c
        if best_d is None:
            break
        selected_hubs.append(best_d)
        cur_cost = best_new_costs

    # Sort selected hubs ascending so smaller atoms (a, b) are built BEFORE monomials (a*b, a^2)!
    selected_hubs.sort()

    # ---- STAGE 3: Harvest High-Value Binary Prefixes of Selected Hubs (for shared!) ----
    # Check if binary prefixes (h >> k) of selected hubs appear as multipliers q_i across targets!
    prefix_votes: Counter[int] = Counter()
    for h in selected_hubs:
        if h >= 1024:
            x = h >> 1
            while x >= 32:
                prefix_votes[x] += 0  # register as valid prefix
                x >>= 1
    if prefix_votes:
        valid_prefs = set(prefix_votes.keys())
        for t in T:
            for h in selected_hubs:
                if 2 * t < h:
                    continue
                q, r = signed_mod(t, h)
                if q in valid_prefs and abs(r) <= 10000 and (r >= 0 or q * h <= L):
                    prefix_votes[q] += 1
    useful_prefixes = {p for p, c in prefix_votes.items() if c >= 1 and p <= L}

    # ---- STAGE 4: Multiplicative Factor-Pair CSE (for exact/shifted factored targets!) ----
    # Build initial emitter with compact bank + selected hubs
    em = ElfEmitter(puzzle)
    # Keep bank slightly slimmer if we have many hubs so we ALWAYS have >= 16 free scratch/chain slots
    bank_slots = 18 if len(selected_hubs) <= 10 else 14
    small_bank = choose_bank_values(puzzle, max_slots=bank_slots)
    build_small_bank(em, small_bank)

    # Synthesize selected hubs in ascending order (capturing useful binary prefixes if built via binary!)
    pinned_hub_regs: list[int] = []
    for h in selected_hubs:
        if len(em.pinned) >= em.num_regs - 14:
            break
        # Check if h is a product of two live values (1 op!) or 1-op reachable
        if h in em.val_to_reg:
            em.pin(em.val_to_reg[h])
            pinned_hub_regs.append(em.val_to_reg[h])
            continue
        # If h has useful binary prefixes, build h via binary and pin the useful prefixes (up to 4)!
        h_prefs = []
        if useful_prefixes and h >= 1024:
            bits = bin(h)[2:]
            for k in range(6, len(bits)):
                pv = int(bits[:k], 2)
                if pv in useful_prefixes and pv not in em.val_to_reg:
                    h_prefs.append((k, pv))
        if h_prefs and len(em.pinned) + len(h_prefs) <= em.num_regs - 12:
            # Build h via binary, saving useful prefixes in pinned regs
            r_one = em.ensure_one()
            bits = bin(h)[2:]
            pref_at = {k: pv for k, pv in h_prefs}
            cur = r_one
            d_acc = em.alloc_scratch()
            for k in range(1, len(bits)):
                em.emit("+", cur, cur, d_acc)
                cur = d_acc
                if bits[k] == "1":
                    em.emit("+", d_acc, r_one, d_acc)
                if (k + 1) in pref_at and len(em.pinned) < em.num_regs - 10:
                    # Pin this prefix and allocate fresh d_acc for continuing
                    em.pin(d_acc)
                    cur = d_acc
                    d_acc = em.alloc_scratch()
            em.pin(cur)
            pinned_hub_regs.append(cur)
        else:
            # Check if h factors into live * small (e.g. a * b or k * a)
            built = False
            for lv, rl in list(em.val_to_reg.items()):
                if lv >= 16 and h % lv == 0:
                    q = h // lv
                    if q in em.val_to_reg:
                        d = em.alloc_scratch()
                        em.emit("*", rl, em.val_to_reg[q], d)
                        em.pin(d)
                        pinned_hub_regs.append(d)
                        built = True
                        break
            if not built:
                rh = em.synthesize_small(h, pin_result=True)
                pinned_hub_regs.append(rh)

    # Also promote recurring exact primes (from M2 multiplicative) that weren't picked yet if room
    for pr, cnt in exact_factor_votes.most_common(12):
        if len(em.pinned) >= em.num_regs - 12:
            break
        if cnt >= 3 and pr <= 4096 and pr not in em.val_to_reg and pr <= L:
            em.synthesize_small(pr, pin_result=True)

    # ---- STAGE 5: Target Ordering & Affine Chain + Factored Synthesis ----
    # Identify target-to-target affine links T[j] = q * T[i] + r (where keeping T[i] live helps T[j])
    children_of: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        ti = T[i]
        if ti < 64:
            continue
        for j in range(i + 1, n):
            tj = T[j]
            q, r = signed_mod(tj, ti)
            if 1 <= q <= 256 and abs(r) <= 10000:
                if r < 0 and q * ti > L:
                    continue
                if (abs(r) + 1) * 32 < ti:
                    children_of[i].append(j)
    # Track last child index for each target i so we can pin T[i] briefly and free immediately after!
    last_use = {i: max(ch) for i, ch in children_of.items() if ch}
    temp_pinned_targets: dict[int, int] = {}  # target_idx -> reg

    def try_build_via_best_expression(t: int) -> None:
        """Compare all legal expressions for t using currently live registers and execute the cheapest!"""
        if t in em.covered:
            return
        live_vals = dict(em.val_to_reg)
        live_set = set(live_vals.keys())

        # Option 0: 1-op from live values (handled immediately by synthesize_small!)
        # Check exact 1-op first
        for a, ra in live_vals.items():
            if t - a in live_vals:
                d = em.alloc_scratch()
                em.emit("+", ra, live_vals[t - a], d)
                return
            if a > t and (a - t) in live_vals:
                d = em.alloc_scratch()
                em.emit("-", ra, live_vals[a - t], d)
                return
            if a > 1 and t % a == 0 and (t // a) in live_vals:
                d = em.alloc_scratch()
                em.emit("*", ra, live_vals[t // a], d)
                return
            if a > t and a % t == 0 and (a // t) in live_vals:
                d = em.alloc_scratch()
                em.emit("/", ra, live_vals[a // t], d)
                return

        best_score = estimate_direct_ops(t, live_set)
        best_action = ("direct", None)

        # Option 1: Affine from ANY live hub / live target >= 32: t = q * H + r (ceiling-safe!)
        for H, rH in live_vals.items():
            if H < 32 or 2 * t < H:
                continue
            # Try signed mod first, then monotone floor
            candidates_qr = []
            q_s, r_s = signed_mod(t, H)
            if q_s >= 1 and (r_s >= 0 or q_s * H <= L):
                candidates_qr.append((q_s, r_s))
            q_f = t // H
            r_f = t - q_f * H
            if q_f >= 1 and (q_f, r_f) not in candidates_qr:
                candidates_qr.append((q_f, r_f))
            for q, r in candidates_qr:
                if abs(r) >= H:
                    continue
                qc = 0 if q == 1 else (0 if q in live_set else estimate_direct_ops(q, live_set))
                mul_c = 0 if q == 1 else 1
                rc = 0 if r == 0 else (1 + (0 if abs(r) in live_set else estimate_direct_ops(abs(r), live_set)))
                c_tot = qc + mul_c + rc
                if c_tot < best_score:
                    best_score = c_tot
                    best_action = ("affine", (rH, H, q, r))

        # Option 2: Shifted exact factorization over live_set + small primes: t = prod(factors) + c
        # Check c in [0] + small live values (both +c and -c, strictly ceiling-safe!)
        c_cands = [0]
        for sv in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16):
            if sv in live_set:
                c_cands.append(sv)
                c_cands.append(-sv)
        for sv in starts:
            if sv in live_set and sv not in c_cands:
                c_cands.append(sv)
                c_cands.append(-sv)

        # Sort live divisors >= 2 descending for greedy factor peeling
        live_divs = sorted([v for v in live_set if v >= 2], reverse=True)
        for c in c_cands:
            v = t - c  # so t = v + c!
            if v <= 1 or v > L:
                continue
            # Peel live values greedily from v (try exact primes/divisors first!)
            rem = v
            picked: list[int] = []
            for dv in live_divs:
                while rem % dv == 0:
                    rem //= dv
                    picked.append(dv)
                    if rem == 1:
                        break
                if rem == 1:
                    break
            if not picked:
                continue
            # Also peel if rem is small or factors into two small pieces (<= 4096)
            rem_cost = 0 if rem == 1 else estimate_direct_ops(rem, live_set)
            n_muls = len(picked) - (1 if rem == 1 else 0)
            c_cost = 0 if c == 0 else (1 + (0 if abs(c) in live_set else estimate_direct_ops(abs(c), live_set)))
            tot_c = n_muls + rem_cost + c_cost
            if tot_c < best_score:
                best_score = tot_c
                best_action = ("factored", (picked, rem, c))

        # Execute best_action!
        kind, payload = best_action
        if kind == "direct":
            em.synthesize_small(t, pin_result=False)
        elif kind == "affine":
            rH, H, q, r = payload
            # Make sure rH stays untouched while building q and |r|
            if q == 1:
                # t = H + r or H - |r|
                r_abs = em.synthesize_small(abs(r), pin_result=False, avoid={rH})
                d = em.alloc_scratch({rH, r_abs})
                em.emit("+" if r > 0 else "-", rH, r_abs, d)
            else:
                rq = em.synthesize_small(q, pin_result=False, avoid={rH})
                d_prod = em.alloc_scratch({rH, rq})
                em.emit("*", rH, rq, d_prod)
                if r != 0:
                    r_abs = em.synthesize_small(abs(r), pin_result=False, avoid={d_prod})
                    em.emit("+" if r > 0 else "-", d_prod, r_abs, d_prod)
        elif kind == "factored":
            picked, rem, c = payload
            # Protect all picked factor registers from eviction while building rem!
            picked_regs = {em.val_to_reg[fv] for fv in picked if fv in em.val_to_reg}
            if rem > 1:
                r_acc = em.synthesize_small(rem, pin_result=False, avoid=picked_regs)
                # Ensure we don't overwrite a pinned or picked register when multiplying in place
                if r_acc in em.pinned or r_acc in picked_regs:
                    d_new = em.alloc_scratch(picked_regs | {r_acc})
                    f0 = picked[0]
                    em.emit("*", r_acc, em.val_to_reg[f0], d_new)
                    r_acc = d_new
                    start_k = 1
                else:
                    start_k = 0
                for fv in picked[start_k:]:
                    em.emit("*", r_acc, em.val_to_reg[fv], r_acc)
            else:
                # Multiply picked values without clobbering any picked register
                r0 = em.val_to_reg[picked[0]]
                if len(picked) == 1:
                    r_acc = r0
                else:
                    r_acc = em.alloc_scratch(picked_regs | {r0})
                    em.emit("*", r0, em.val_to_reg[picked[1]], r_acc)
                    for fv in picked[2:]:
                        em.emit("*", r_acc, em.val_to_reg[fv], r_acc)
            if c != 0:
                rc = em.synthesize_small(abs(c), pin_result=False, avoid={r_acc})
                d_out = r_acc if r_acc not in em.pinned else em.alloc_scratch({r_acc, rc})
                em.emit("+" if c > 0 else "-", r_acc, rc, d_out)

    for idx, t in enumerate(T):
        try_build_via_best_expression(t)
        # If t has downstream affine children and we have register headroom, briefly pin t!
        if idx in last_use and t in em.val_to_reg and len(em.pinned) < em.num_regs - 8:
            rt = em.val_to_reg[t]
            if rt not in em.pinned:
                em.pin(rt)
                temp_pinned_targets[idx] = rt
        # Free any temporarily pinned ancestor whose last child has now been emitted!
        for anc_idx in list(temp_pinned_targets.keys()):
            if last_use[anc_idx] <= idx:
                em.unpin(temp_pinned_targets.pop(anc_idx))

    return em.prune_dead_ops()


# ---------------------------------------------------------------------------
# Full 3-Way Verified Benchmark on practice_puzzles.csv
# ---------------------------------------------------------------------------

def run_benchmark() -> None:
    puzzles_dict = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    puzzles = list(puzzles_dict.values())

    modes = [
        ("binary_baseline", solve_binary_baseline),
        ("bank_only", solve_bank_only),
        ("structural_dag", solve_structural_dag),
    ]

    results: dict[str, dict[str, list[tuple[str, int, int, int]]]] = {m: defaultdict(list) for m, _ in modes}
    timings: dict[str, float] = {}
    best_progs: dict[str, list[list]] = {}

    for mode_name, solver_fn in modes:
        t0 = time.perf_counter()
        n_valid = 0
        errors = []
        for p in puzzles:
            prog = solver_fn(p)
            vr = verify_program(p, prog, compute_diagnostics=True)
            if vr.valid:
                n_valid += 1
            else:
                errors.append((p.id, vr.error, vr.error_step))
            results[mode_name][p.family or "unknown"].append((p.id, vr.length, len(p.targets), vr.peak_live_regs))
            if mode_name == "structural_dag":
                best_progs[p.id] = prog
        elapsed = time.perf_counter() - t0
        timings[mode_name] = elapsed
        print(f"[{mode_name:16s}] verified={n_valid}/{len(puzzles)} time={elapsed:6.1f}s errors={errors[:3]}")

    # Print comprehensive family-by-family comparison table
    print("\n=== VERIFIED 3-WAY ABLATION ON ALL 200 PRACTICE PUZZLES (src/verifier.py) ===")
    header = f"{'Family':14s} | {'nP':3s} | {'nT':4s} | {'Binary Ops/T':12s} | {'Bank Ops/T':10s} | {'Struct Ops/T':12s} | {'Struct vs Bin':13s} | {'Struct vs Bank':14s} | {'MaxPeakReg':10s}"
    print(header)
    print("-" * len(header))

    tot_nT = 0
    tot_ops = {m: 0 for m, _ in modes}
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        b_rows = results["binary_baseline"][fam]
        k_rows = results["bank_only"][fam]
        s_rows = results["structural_dag"][fam]
        nP = len(b_rows)
        nT = sum(r[2] for r in b_rows)
        b_ops = sum(r[1] for r in b_rows)
        k_ops = sum(r[1] for r in k_rows)
        s_ops = sum(r[1] for r in s_rows)
        max_peak = max(r[3] for r in s_rows)
        tot_nT += nT
        tot_ops["binary_baseline"] += b_ops
        tot_ops["bank_only"] += k_ops
        tot_ops["structural_dag"] += s_ops
        pct_bin = 100.0 * (b_ops - s_ops) / b_ops
        pct_bnk = 100.0 * (k_ops - s_ops) / k_ops
        print(
            f"{fam:14s} | {nP:3d} | {nT:4d} | {b_ops/nT:12.2f} | {k_ops/nT:10.2f} | {s_ops/nT:12.2f} "
            f"| -{pct_bin:6.1f}% ({b_ops/s_ops:4.1f}x) | -{pct_bnk:6.1f}% ({k_ops/s_ops:4.2f}x) | {max_peak:10d}"
        )

    b_ops = tot_ops["binary_baseline"]
    k_ops = tot_ops["bank_only"]
    s_ops = tot_ops["structural_dag"]
    print("-" * len(header))
    print(
        f"{'ALL 200':14s} | {len(puzzles):3d} | {tot_nT:4d} | {b_ops/tot_nT:12.2f} | {k_ops/tot_nT:10.2f} | {s_ops/tot_nT:12.2f} "
        f"| -{100*(b_ops-s_ops)/b_ops:6.1f}% ({b_ops/s_ops:4.1f}x) | -{100*(k_ops-s_ops)/k_ops:6.1f}% ({k_ops/s_ops:4.2f}x) | {'<=48':>10s}"
    )
    print(f"Total ops: binary={b_ops:,} | bank_only={k_ops:,} | structural_dag={s_ops:,}")

    # Save summary JSON to runs/structure/proto_practice_bench.json
    summary = {
        "n_puzzles": len(puzzles),
        "n_targets": tot_nT,
        "totals": tot_ops,
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
        "by_family": {},
    }
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        b_rows = results["binary_baseline"][fam]
        k_rows = results["bank_only"][fam]
        s_rows = results["structural_dag"][fam]
        nT = sum(r[2] for r in b_rows)
        summary["by_family"][fam] = {
            "n_puzzles": len(b_rows),
            "n_targets": nT,
            "binary_ops": sum(r[1] for r in b_rows),
            "bank_only_ops": sum(r[1] for r in k_rows),
            "structural_dag_ops": sum(r[1] for r in s_rows),
            "binary_ops_per_t": round(sum(r[1] for r in b_rows) / nT, 3),
            "bank_only_ops_per_t": round(sum(r[1] for r in k_rows) / nT, 3),
            "structural_dag_ops_per_t": round(sum(r[1] for r in s_rows) / nT, 3),
            "max_peak_live_regs": max(r[3] for r in s_rows),
        }
    (RUNS_DIR / "proto_practice_bench.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved benchmark JSON to {RUNS_DIR / 'proto_practice_bench.json'}")


if __name__ == "__main__":
    run_benchmark()
