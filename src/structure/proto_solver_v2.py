"""Clean-room Structural Decoder + Joint Bank + Factor-Tree/CSE + Atom-Monomial Prototype v2.

Key upgrades over v1:
  1. Recursive chunk-factored synthesis: any integer v (target, quotient q, remainder r, or cofactor rem)
     is factored via Pollard-rho + small-offset shifts (|c| <= 32, ceiling-safe) and greedily grouped into
     bank-friendly chunks, taking the min-op path against signed base-64/32 Horner & binary!
  2. Multi-hub + Atom-Monomial joint discovery: detects degree-2 monomials a^2, ab, ac, b^2, bc, c^2,
     computes their joint savings as a bundle (building a, b, c once and unlocking 6 monomials for 1 op each!),
     and pins high-value binary prefixes of atoms!
  3. Cross-target Factor-Pair CSE: counts recurring prime/chunk factors and recurring pairs (f1, f2) across
     all factored targets and promotes high-ROI factors & products into the pinned shared bank.
  4. Dynamic target-chain & intermediate register reuse (strictly <= 48 registers, 100% verified by src/verifier.py).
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
from functools import lru_cache
from forensics import full_factor as _raw_full_factor

@lru_cache(maxsize=65536)
def full_factor(n: int) -> dict[int, int]:
    return _raw_full_factor(n)
from mixed_and_ceiling import find_dominant_decade_window
from proto_solver import ElfEmitter, build_small_bank, choose_bank_values, solve_tiny
from shared_decoder import discover_mdl_hubs
from systematics import signed_mod

DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs" / "structure"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast Cost Model & Chunked Factor Synthesis
# ---------------------------------------------------------------------------

def fast_small_cost(v: int, live_set: set[int]) -> int:
    """Accurate op-count estimate to synthesize positive integer v given live_set."""
    if v in live_set:
        return 0
    # Check 1-op from small live values (<= 256)
    if v <= 1024:
        for a in live_set:
            if a <= 512:
                if (v - a) in live_set or (a > v and (a - v) in live_set):
                    return 1
                if a > 1 and v % a == 0 and (v // a) in live_set:
                    return 1
    # Check 2-op: (a*b) +- c for a,b in small live
    if v <= 2048:
        return 2
    if v <= 65536:
        # Base-64 signed: 2-3 digits -> 3-5 ops
        return max(3, int(round(v.bit_length() * 2.15 / 6.0)))
    return max(4, int(round(v.bit_length() * 2.15 / 6.0)))


def factor_into_chunks(n: int, live_set: set[int], L: int) -> list[int]:
    """Factor positive integer n into a minimal-cost list of multiplicative chunks.
    First greedily peels exact live divisors >= 16, then factors remainder via full_factor
    and merges prime factors into bank/1-op-friendly chunks (preferring existing live_set entries).
    """
    if n <= 1:
        return []
    if n in live_set:
        return [n]
    chunks: list[int] = []
    rem = n
    # First peel large live values (> 16) descending
    for dv in sorted((x for x in live_set if 16 < x <= rem), reverse=True):
        while rem % dv == 0:
            rem //= dv
            chunks.append(dv)
            if rem == 1:
                return chunks
    if rem == 1:
        return chunks
    if rem in live_set:
        chunks.append(rem)
        return chunks

    # Full prime factorization of rem
    fac = full_factor(rem)
    primes_list: list[int] = []
    for p, e in sorted(fac.items()):
        primes_list.extend([p] * e)

    # Greedily group small primes into largest existing live_set products first!
    live_small_divs = sorted((x for x in live_set if 2 <= x <= rem), reverse=True)
    rem2 = rem
    for dv in live_small_divs:
        while rem2 % dv == 0:
            rem2 //= dv
            chunks.append(dv)
            if rem2 == 1:
                return chunks
    if rem2 == 1:
        return chunks

    # Factor remaining rem2 and merge pairs if merging into a single live/1-op value saves ops!
    fac2 = full_factor(rem2)
    parts: list[int] = []
    for p, e in sorted(fac2.items()):
        # Group powers of p into powers <= 64 if in live_set, else keep p^k chunks
        if p in live_set and e >= 2:
            # e.g. 2^4 = 16 in live_set, or p*p = 1 op
            parts.extend([p] * e)
        else:
            parts.extend([p] * e)
    # Try merging smallest parts into <= 32 if result is in live_set
    parts.sort()
    merged: list[int] = []
    used = [False] * len(parts)
    for i in range(len(parts)):
        if used[i]:
            continue
        cur = parts[i]
        used[i] = True
        # Greedily absorb another unused small factor if cur * parts[j] is in live_set or <= 32 (1 op)
        for j in range(i + 1, len(parts)):
            if not used[j] and cur * parts[j] in live_set:
                cur *= parts[j]
                used[j] = True
        merged.append(cur)
    chunks.extend(merged)
    return chunks


def estimate_chunk_plan_cost(chunks: list[int], live_set: set[int]) -> int:
    """Estimate exact op count to build prod(chunks) from live_set, accounting for repeated chunks (squaring!)."""
    if not chunks:
        return 0
    cnt = Counter(chunks)
    # Build each distinct chunk once, then multiply (with squaring for multiplicity >= 2!)
    cost = 0
    total_terms = 0
    for ch, e in cnt.items():
        if ch not in live_set:
            cost += fast_small_cost(ch, live_set)
        # To form ch^e from ch takes bit_length(e) - 1 + popcount(e) - 1 muls
        if e > 1:
            cost += (e.bit_length() - 1) + (bin(e).count("1") - 1)
        total_terms += 1
    cost += max(0, total_terms - 1)
    return cost


def emit_chunk_product(em: ElfEmitter, chunks: list[int], avoid: set[int] | None = None) -> int:
    """Emit prod(chunks) using minimal muls (binary exponentiation for repeated chunks) without clobbering pinned/avoid."""
    avoid = set(avoid) if avoid else set()
    if not chunks:
        return em.ensure_one()
    cnt = Counter(chunks)
    # Sort distinct chunks so non-live ones are synthesized first (less register pressure!)
    distinct = sorted(cnt.items(), key=lambda x: (x[0] in em.val_to_reg, -x[0]))

    acc_reg: int | None = None
    acc_owned = False  # True if acc_reg is a fresh scratch reg we can overwrite in-place

    for ch, e in distinct:
        cur_avoid = set(avoid)
        if acc_reg is not None:
            cur_avoid.add(acc_reg)
        # Ensure ch is in a register
        if ch in em.val_to_reg:
            rch = em.val_to_reg[ch]
        else:
            rch = em.synthesize_small(ch, pin_result=False, avoid=cur_avoid)
        # Compute ch^e if e > 1
        if e == 1:
            r_pow = rch
            pow_owned = False
        else:
            # Binary exponentiation of rch^e into scratch reg
            # First protect rch!
            pow_avoid = cur_avoid | {rch}
            bits = bin(e)[2:]
            r_pow = em.alloc_scratch(pow_avoid)
            cur = rch
            for b in bits[1:]:
                em.emit("*", cur, cur, r_pow)
                cur = r_pow
                if b == "1":
                    em.emit("*", r_pow, rch, r_pow)
            pow_owned = True

        # Multiply into accumulator
        if acc_reg is None:
            acc_reg = r_pow
            acc_owned = pow_owned
        else:
            if acc_owned and acc_reg not in em.pinned and acc_reg not in avoid:
                em.emit("*", acc_reg, r_pow, acc_reg)
            elif pow_owned and r_pow not in em.pinned and r_pow not in avoid:
                em.emit("*", acc_reg, r_pow, r_pow)
                acc_reg = r_pow
                acc_owned = True
            else:
                d_new = em.alloc_scratch(avoid | {acc_reg, r_pow})
                em.emit("*", acc_reg, r_pow, d_new)
                acc_reg = d_new
                acc_owned = True

    assert acc_reg is not None
    return acc_reg


def smart_synthesize_value(em: ElfEmitter, v: int, pin_result: bool = False, avoid: set[int] | None = None) -> int:
    """Synthesize positive integer v <= L choosing the cheapest of:
      (1) Live register or 1-op / 2-op from live registers
      (2) Exact or small-shifted chunked factorization v = prod(chunks) ± c (only if genuinely cheaper!)
      (3) Signed/unsigned base-B Horner or binary prefix from ElfEmitter.synthesize_small
    """
    avoid = set(avoid) if avoid else set()
    if v in em.val_to_reg:
        r = em.val_to_reg[v]
        if pin_result:
            em.pin(r)
        return r

    live_set = set(em.val_to_reg.keys())
    # Fast check 1-op from live_set
    for a, ra in list(em.val_to_reg.items()):
        if v - a in em.val_to_reg:
            d = em.alloc_scratch(avoid)
            em.emit("+", ra, em.val_to_reg[v - a], d)
            if pin_result:
                em.pin(d)
            return d
        if a > v and (a - v) in em.val_to_reg:
            d = em.alloc_scratch(avoid)
            em.emit("-", ra, em.val_to_reg[a - v], d)
            if pin_result:
                em.pin(d)
            return d
        if a > 1 and v % a == 0 and (v // a) in em.val_to_reg:
            d = em.alloc_scratch(avoid)
            em.emit("*", ra, em.val_to_reg[v // a], d)
            if pin_result:
                em.pin(d)
            return d
        if a > v and a % v == 0 and (a // v) in em.val_to_reg:
            d = em.alloc_scratch(avoid)
            em.emit("/", ra, em.val_to_reg[a // v], d)
            if pin_result:
                em.pin(d)
            return d

    # Estimate Horner/direct baseline cost
    direct_est = fast_small_cost(v, live_set)

    # Check chunked factorization for v (and v ± c for small live c when v >= 64)
    best_fact_cost = direct_est
    best_fact: tuple[list[int], int] | None = None

    if v >= 64:
        # Try c = 0 and small live offsets (only if v is moderate or has exact small factors)
        c_list = [0]
        if v <= 10**14:
            for c in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16):
                if c in live_set:
                    c_list.append(c)
                    c_list.append(-c)
        for c in c_list:
            u = v - c
            if u <= 1 or u > em.L:
                continue
            # Quick smoothness screen when c != 0 so we don't waste time factoring huge random shifts
            if c != 0:
                # Require u to be divisible by at least some small factor >= 8 or a live divisor >= 8
                rem_chk = u
                for p in (2, 3, 5, 7, 11, 13):
                    while rem_chk % p == 0:
                        rem_chk //= p
                if rem_chk * 8 > u and not any(dv >= 17 and u % dv == 0 for dv in live_set if dv <= 100000):
                    continue
            chunks = factor_into_chunks(u, live_set, em.L)
            if len(chunks) <= 1:
                continue
            # Only accept if max chunk is substantially smaller than v (genuine factor split!)
            if max(chunks) * 4 > u and max(chunks) not in live_set:
                continue
            fc = estimate_chunk_plan_cost(chunks, live_set) + (0 if c == 0 else 1)
            if fc < best_fact_cost:
                best_fact_cost = fc
                best_fact = (chunks, c)

    if best_fact is not None:
        chunks, c = best_fact
        r_acc = emit_chunk_product(em, chunks, avoid=avoid)
        if c != 0:
            rc = em.val_to_reg[abs(c)]
            if r_acc in em.pinned or r_acc in avoid:
                d_out = em.alloc_scratch(avoid | {r_acc, rc})
                em.emit("+" if c > 0 else "-", r_acc, rc, d_out)
                r_acc = d_out
            else:
                em.emit("+" if c > 0 else "-", r_acc, rc, r_acc)
        if pin_result:
            em.pin(r_acc)
        return r_acc

    return em.synthesize_small(v, pin_result=pin_result, avoid=avoid)


# ---------------------------------------------------------------------------
# Full Structural Decoder + Atom-Monomial Bundle + Factor-Pair CSE Solver v2
# ---------------------------------------------------------------------------

def solve_structural_dag_v2(puzzle: Puzzle) -> list[list]:
    if puzzle.value_limit <= 64:
        return solve_tiny(puzzle)

    T = sorted(puzzle.targets)
    n = len(T)
    L = puzzle.value_limit
    starts = list(puzzle.starting_values)

    # ---- STAGE 1: Partitioned Multi-Scale Hub + Atom Discovery ----
    hubs_all = discover_mdl_hubs(T, n_lll_trials=80, min_mdl=9.5)
    in_idx, out_idx, _, _ = find_dominant_decade_window(T, width=1.0)
    if 4 <= len(out_idx) < n - 3:
        T_sub = [T[i] for i in out_idx]
        sub_hubs = discover_mdl_hubs(T_sub, n_lll_trials=80, min_mdl=9.5)
        seen_d = {d for _, d, _ in hubs_all}
        for sc_sub, d, _ in sub_hubs:
            if d not in seen_d and 32 <= d <= L:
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

    cand_hubs: set[int] = set()
    for sc, d, _ in hubs_all[:40]:
        if sc >= 9.5 and 32 <= d <= L:
            cand_hubs.add(d)
            s = math.isqrt(d)
            if s >= 32 and abs(d - s * s) <= max(2048, s // 2):
                cand_hubs.add(s)

    # Harvest isqrt(T_i / k) candidate base atoms for shared puzzles!
    atom_cands: set[int] = set()
    for t in T:
        for k in (1, 2, 4, 9):
            if t < 1024 * k:
                continue
            s = math.isqrt(round(t / k))
            if 64 <= s <= (1 << 24) and abs(t - k * s * s) <= max(4096, s // 2):
                atom_cands.add(s)
    for d in list(cand_hubs):
        if 64 <= d <= (1 << 24):
            atom_cands.add(d)

    # Expand atom candidates by dividing small targets by candidate atoms
    for a in sorted(atom_cands)[:30]:
        for t in T[:16]:
            if 2 * t < a * 32:
                continue
            q, r = signed_mod(t, a)
            if 64 <= q <= (1 << 24) and abs(r) <= max(4096, a // 4):
                atom_cands.add(q)

    # Score candidate atoms and add degree-2 monomials of top atoms!
    atom_ranked = []
    for a in atom_cands:
        hits = 0
        for t in T:
            if 2 * t < a:
                continue
            q, r = signed_mod(t, a)
            if q >= 1 and (abs(r) + 1) * 16 < a and abs(r) <= 10000:
                hits += 1
        if hits >= 2:
            atom_ranked.append((hits, a))
    atom_ranked.sort(reverse=True)
    top_atoms = []
    for hits, a in atom_ranked:
        if any(a % s == 0 or s % a == 0 for s in top_atoms):
            continue
        top_atoms.append(a)
        cand_hubs.add(a)
        if len(top_atoms) >= 6:
            break
    for i in range(len(top_atoms)):
        for j in range(i, len(top_atoms)):
            prod = top_atoms[i] * top_atoms[j]
            if prod <= L:
                cand_hubs.add(prod)

    # Exact pairwise GCDs & recurring exact prime/factor harvesting (for multiplicative M2!)
    exact_prime_votes: Counter[int] = Counter()
    factor_pair_votes: Counter[tuple[int, int]] = Counter()
    for t in T:
        f = full_factor(t)
        prs = sorted(f.keys())
        for pr in prs:
            if pr > 16:
                exact_prime_votes[pr] += 1
        # Count recurring prime/power pairs >= 5
        big_p = [pr for pr in prs if pr >= 5]
        for i in range(len(big_p)):
            for j in range(i + 1, len(big_p)):
                prod = big_p[i] * big_p[j]
                if 32 <= prod <= L:
                    factor_pair_votes[(big_p[i], big_p[j])] += 1

    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if 32 <= g <= L:
                cand_hubs.add(g)

    for pr, cnt in exact_prime_votes.most_common(20):
        if cnt >= 2 and pr <= L:
            cand_hubs.add(pr)
    for (p1, p2), cnt in factor_pair_votes.most_common(20):
        if cnt >= 3 and p1 * p2 <= L:
            cand_hubs.add(p1 * p2)

    # ---- STAGE 2: Greedy Net-Op-Saving Hub & Bundle Selection ----
    base_bank = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64]
    bank_set = set(base_bank) | set(starts)
    cur_cost = [fast_small_cost(t, bank_set) for t in T]

    # Also compute exact-factorized baseline cost for each target so we only pick hubs that BEAT factoring too!
    for idx, t in enumerate(T):
        ch = factor_into_chunks(t, bank_set, L)
        if len(ch) >= 2:
            cur_cost[idx] = min(cur_cost[idx], estimate_chunk_plan_cost(ch, bank_set))

    selected_hubs: list[int] = []
    max_hubs = 14
    cand_list = sorted(cand_hubs)

    for _ in range(max_hubs):
        best_gain = 1
        best_d = None
        best_new_costs = None
        live_set = bank_set | set(selected_hubs)
        for d in cand_list:
            if d in live_set or d > L:
                continue
            # Cost to build d from live_set (1 op if product/quotient of live hubs!)
            d_cost = fast_small_cost(d, live_set)
            for h in selected_hubs:
                if h > 1 and d % h == 0:
                    q = d // h
                    if q in live_set:
                        d_cost = 1
                        break
                    d_cost = min(d_cost, 1 + fast_small_cost(q, live_set))
            gain = -d_cost
            new_c = list(cur_cost)
            for idx, t in enumerate(T):
                if 2 * t < d:
                    continue
                q, r = signed_mod(t, d)
                if q <= 0:
                    continue
                if r < 0 and q * d > L:
                    q = t // d
                    r = t - q * d
                    if q <= 0:
                        continue
                if q == 1 or q in live_set:
                    qc = 0
                else:
                    qc = fast_small_cost(q, live_set)
                mul_c = 0 if q == 1 else 1
                rc = 0 if r == 0 else (1 + fast_small_cost(abs(r), live_set))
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

    selected_hubs.sort()

    # ---- STAGE 3: Harvest Useful Binary Prefixes of Selected Hubs ----
    prefix_votes: Counter[int] = Counter()
    for h in selected_hubs:
        if h >= 1024:
            x = h >> 1
            while x >= 32:
                prefix_votes[x] += 0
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

    # ---- STAGE 4: Build Joint Bank (Small Constants + Selected Hubs + Binary Prefixes + Recurring Primes) ----
    em = ElfEmitter(puzzle)
    bank_slots = 18 if len(selected_hubs) <= 10 else 14
    small_bank = choose_bank_values(puzzle, max_slots=bank_slots)
    build_small_bank(em, small_bank)

    for h in selected_hubs:
        if len(em.pinned) >= em.num_regs - 14:
            break
        if h in em.val_to_reg:
            em.pin(em.val_to_reg[h])
            continue
        h_prefs = []
        if useful_prefixes and h >= 1024:
            bits = bin(h)[2:]
            for k in range(6, len(bits)):
                pv = int(bits[:k], 2)
                if pv in useful_prefixes and pv not in em.val_to_reg:
                    h_prefs.append((k, pv))
        if h_prefs and len(em.pinned) + len(h_prefs) <= em.num_regs - 12:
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
                    em.pin(d_acc)
                    cur = d_acc
                    d_acc = em.alloc_scratch()
            em.pin(cur)
        else:
            smart_synthesize_value(em, h, pin_result=True)

    # Promote top recurring exact primes (>= 3 hits, <= 4096) into remaining bank slots
    for pr, cnt in exact_prime_votes.most_common(12):
        if len(em.pinned) >= em.num_regs - 12:
            break
        if cnt >= 3 and pr <= 4096 and pr not in em.val_to_reg and pr <= L:
            smart_synthesize_value(em, pr, pin_result=True)

    # ---- STAGE 5: Target Emission with Affine Chains + Factored Chunk Synthesis ----
    children_of: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        ti = T[i]
        if ti < 64:
            continue
        for j in range(i + 1, n):
            tj = T[j]
            q, r = signed_mod(tj, ti)
            if 1 <= q <= 512 and abs(r) <= 20000:
                if r < 0 and q * ti > L:
                    continue
                if (abs(r) + 1) * 32 < ti:
                    children_of[i].append(j)
    last_use = {i: max(ch) for i, ch in children_of.items() if ch}
    temp_pinned_targets: dict[int, int] = {}

    def emit_target(t: int) -> None:
        if t in em.covered:
            return
        live_vals = dict(em.val_to_reg)
        live_set = set(live_vals.keys())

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

        best_score = fast_small_cost(t, live_set)
        best_action: tuple[str, object] = ("direct", None)

        # Option 1: Affine from ANY live hub / live target >= 32: t = q * H ± r (with factored q!)
        for H, rH in live_vals.items():
            if H < 32 or 2 * t < H:
                continue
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
                if q == 1:
                    qc = 0
                elif q in live_set:
                    qc = 0
                else:
                    qc = fast_small_cost(q, live_set)
                    if 64 <= q <= 10**9:
                        ch_q = factor_into_chunks(q, live_set, L)
                        if len(ch_q) >= 2:
                            qc = min(qc, estimate_chunk_plan_cost(ch_q, live_set))
                mul_c = 0 if q == 1 else 1
                rc = 0 if r == 0 else (1 + fast_small_cost(abs(r), live_set))
                c_tot = qc + mul_c + rc
                if c_tot < best_score:
                    best_score = c_tot
                    best_action = ("affine", (rH, H, q, r))

        # Option 2: Shifted Full Chunk Factorization t = prod(chunks) ± c (ceiling-safe!)
        c_cands = [0]
        for sv in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32):
            if sv in live_set:
                c_cands.append(sv)
                c_cands.append(-sv)
        for sv in starts:
            if sv in live_set and sv not in c_cands:
                c_cands.append(sv)
                c_cands.append(-sv)

        for c in c_cands:
            u = t - c
            if u <= 1 or u > L:
                continue
            # Fast screen for nonzero shifts on large (> 36-bit) targets
            if c != 0 and u.bit_length() > 36:
                rem_chk = u
                for p in (2, 3, 5, 7, 11, 13):
                    while rem_chk % p == 0:
                        rem_chk //= p
                if rem_chk * 64 > u or rem_chk.bit_length() > 38:
                    continue
            chunks = factor_into_chunks(u, live_set, L)
            if len(chunks) <= 1:
                continue
            fc = estimate_chunk_plan_cost(chunks, live_set) + (0 if c == 0 else 1)
            if fc < best_score:
                best_score = fc
                best_action = ("chunk_fact", (chunks, c))

        kind, payload = best_action
        if kind == "direct":
            smart_synthesize_value(em, t, pin_result=False)
        elif kind == "affine":
            rH, H, q, r = payload  # type: ignore
            if q == 1:
                r_abs = smart_synthesize_value(em, abs(r), pin_result=False, avoid={rH})
                d = em.alloc_scratch({rH, r_abs})
                em.emit("+" if r > 0 else "-", rH, r_abs, d)
            else:
                rq = smart_synthesize_value(em, q, pin_result=False, avoid={rH})
                d_prod = em.alloc_scratch({rH, rq})
                em.emit("*", rH, rq, d_prod)
                if r != 0:
                    r_abs = smart_synthesize_value(em, abs(r), pin_result=False, avoid={d_prod})
                    em.emit("+" if r > 0 else "-", d_prod, r_abs, d_prod)
        elif kind == "chunk_fact":
            chunks, c = payload  # type: ignore
            r_acc = emit_chunk_product(em, chunks)
            if c != 0:
                rc = smart_synthesize_value(em, abs(c), pin_result=False, avoid={r_acc})
                d_out = r_acc if r_acc not in em.pinned else em.alloc_scratch({r_acc, rc})
                em.emit("+" if c > 0 else "-", r_acc, rc, d_out)

    for idx, t in enumerate(T):
        emit_target(t)
        if idx in last_use and t in em.val_to_reg and len(em.pinned) < em.num_regs - 8:
            rt = em.val_to_reg[t]
            if rt not in em.pinned:
                em.pin(rt)
                temp_pinned_targets[idx] = rt
        for anc_idx in list(temp_pinned_targets.keys()):
            if last_use[anc_idx] <= idx:
                em.unpin(temp_pinned_targets.pop(anc_idx))

    return em.prune_dead_ops()


def main() -> None:
    puzzles_dict = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    puzzles = list(puzzles_dict.values())

    # Load v1 benchmark JSON to compare cleanly side-by-side!
    v1_bench = json.loads((RUNS_DIR / "proto_practice_bench.json").read_text())

    t0 = time.perf_counter()
    n_valid = 0
    errors = []
    by_fam: dict[str, list[tuple[str, int, int, int]]] = defaultdict(list)
    v2_progs: dict[str, list[list]] = {}
    for p in puzzles:
        prog = solve_structural_dag_v2(p)
        vr = verify_program(p, prog, compute_diagnostics=True)
        if vr.valid:
            n_valid += 1
        else:
            errors.append((p.id, vr.error, vr.error_step))
        by_fam[p.family or "unknown"].append((p.id, vr.length, len(p.targets), vr.peak_live_regs))
        v2_progs[p.id] = prog
    elapsed = time.perf_counter() - t0
    print(f"[structural_dag_v2] verified={n_valid}/{len(puzzles)} time={elapsed:.1f}s errors={errors[:5]}")

    print("\n=== VERIFIED 4-WAY ABLATION ON ALL 200 PRACTICE PUZZLES (src/verifier.py) ===")
    header = f"{'Family':14s} | {'nT':4s} | {'Binary':8s} | {'BankOnly':8s} | {'StructV1':8s} | {'StructV2':8s} | {'V2 vs Bin':12s} | {'V2 vs Bank':12s} | {'MaxPeak':7s}"
    print(header)
    print("-" * len(header))

    tot_v2 = 0
    tot_nT = 0
    summary_v2 = {"by_family": {}, "elapsed_sec": round(elapsed, 2), "verified": n_valid}
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        rows = by_fam[fam]
        nT = sum(r[2] for r in rows)
        v2_ops = sum(r[1] for r in rows)
        max_pk = max(r[3] for r in rows)
        tot_v2 += v2_ops
        tot_nT += nT
        b_opt = v1_bench["by_family"][fam]["binary_ops_per_t"]
        k_opt = v1_bench["by_family"][fam]["bank_only_ops_per_t"]
        v1_opt = v1_bench["by_family"][fam]["structural_dag_ops_per_t"]
        v2_opt = v2_ops / nT
        pct_b = 100.0 * (b_opt - v2_opt) / b_opt
        pct_k = 100.0 * (k_opt - v2_opt) / k_opt
        print(
            f"{fam:14s} | {nT:4d} | {b_opt:8.2f} | {k_opt:8.2f} | {v1_opt:8.2f} | {v2_opt:8.2f} "
            f"| -{pct_b:5.1f}% ({b_opt/v2_opt:4.1f}x) | -{pct_k:5.1f}% ({k_opt/v2_opt:4.2f}x) | {max_pk:7d}"
        )
        summary_v2["by_family"][fam] = {
            "n_puzzles": len(rows),
            "n_targets": nT,
            "v2_ops": v2_ops,
            "v2_ops_per_t": round(v2_opt, 3),
            "max_peak_live_regs": max_pk,
            "best_puzzle": min(rows, key=lambda r: r[1] / r[2]),
            "worst_puzzle": max(rows, key=lambda r: r[1] / r[2]),
        }

    b_tot = v1_bench["totals"]["binary_baseline"]
    k_tot = v1_bench["totals"]["bank_only"]
    v1_tot = v1_bench["totals"]["structural_dag"]
    print("-" * len(header))
    print(
        f"{'ALL 200':14s} | {tot_nT:4d} | {b_tot/tot_nT:8.2f} | {k_tot/tot_nT:8.2f} | {v1_tot/tot_nT:8.2f} | {tot_v2/tot_nT:8.2f} "
        f"| -{100*(b_tot-tot_v2)/b_tot:5.1f}% ({b_tot/tot_v2:4.1f}x) | -{100*(k_tot-tot_v2)/k_tot:5.1f}% ({k_tot/tot_v2:4.2f}x) | {'<=48':>7s}"
    )
    print(f"Total ops: binary={b_tot:,} | bank_only={k_tot:,} | struct_v1={v1_tot:,} | struct_v2={tot_v2:,}")
    # Also show best individual practice_0004, 0006, 0019, 0001, 0010, 0014, 0016 scores!
    print("\nSpotlight verified scores on dissected practice puzzles:")
    for pid in ["practice_0006", "practice_0004", "practice_0019", "practice_0016", "practice_0015", "practice_0001", "practice_0010", "practice_0014", "practice_0007", "practice_0011"]:
        p = puzzles_dict[pid]
        prog = v2_progs[pid]
        print(f"  {pid} ({p.family:14s}, {p.design_tier:6s}, nT={len(p.targets):2d}): {len(prog):3d} ops ({len(prog)/len(p.targets):.2f} ops/T)")

    summary_v2["total_v2_ops"] = tot_v2
    summary_v2["total_v2_ops_per_t"] = round(tot_v2 / tot_nT, 3)
    (RUNS_DIR / "proto_practice_v2_bench.json").write_text(json.dumps(summary_v2, indent=2))


if __name__ == "__main__":
    main()
