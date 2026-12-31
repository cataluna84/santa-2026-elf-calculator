"""SM-GCGA host engine: state packing, exact invariant checks, parallel tempering,
value-union crossover, scheduling, and a minimal CUDA device.

Works with gpu_common/rtx_harness.RtxDevice or PlainCuda; both expose
alloc/free/htod_chunked/dtoh_chunked/launch_1d.
"""
from __future__ import annotations

import ctypes as C
import math
import random
import struct
import time

NV, NMAX, BLOCK, REGS = 256, 250, 128, 48
NPAR, NOUT, NMOVE = 8, 24, 6
MOVES = ("death", "elim", "switch", "birth", "order", "replace")
H_LIM, H_RNG, H_N, H_BOPS = 0, 8, 144, 164
O_VAL, O_RA = 192, 192 + NV * 8
O_RB, O_OPT = O_RA + NV, O_RA + 2 * NV
PERSIST = O_OPT + NV
SHBYTES = PERSIST + 4 * NV - NV + 1024 + 4 * NV * 2 + 8 * NV + 3 * NV + 16 + 32 + 26 * 4
BIG = 1 << 30
OPN = "+-*/"


def apply_op(op, a, b, lim):
    if op == 0:
        r = a + b
    elif op == 1:
        r = a - b
    elif op == 2:
        r = a * b
    else:
        if a % b:
            return None
        r = a // b
    return r if 1 <= r <= lim else None


class State:
    """Compact topologically ordered value set: slots 0..s-1 are the starts."""
    __slots__ = ("lim", "s", "val", "ra", "rb", "op", "tgt")

    def __init__(self, lim, s, val, ra, rb, op, tgt):
        self.lim, self.s, self.val, self.ra, self.rb, self.op, self.tgt = lim, s, val, ra, rb, op, tgt

    @property
    def n(self):
        return len(self.val)

    @property
    def ops(self):
        return len(self.val) - self.s

    def pruned(self):
        need, stack = set(range(self.s)), [v for v in range(self.n) if self.tgt[v]]
        while stack:
            x = stack.pop()
            if x in need:
                continue
            need.add(x)
            stack += (self.ra[x], self.rb[x])
        keep = sorted(need)
        m = {o: i for i, o in enumerate(keep)}
        return State(self.lim, self.s, [self.val[i] for i in keep],
                     [m[self.ra[i]] if i >= self.s else 0 for i in keep],
                     [m[self.rb[i]] if i >= self.s else 0 for i in keep],
                     [self.op[i] for i in keep], [self.tgt[i] for i in keep])

    def peak(self):
        """Verifier-exact register peak of the slot order."""
        last = [0] * self.n
        for k in range(self.s, self.n):
            last[self.ra[k]] = last[self.rb[k]] = k
        dies = [0] * self.n
        for v, l in enumerate(last):
            if l:
                dies[l] += 1
        live = pk = sum(1 for v in range(self.s) if last[v])
        for k in range(self.s, self.n):
            live += 1 - dies[k]
            pk = max(pk, live)
            if not last[k]:
                live -= 1
        return pk

    def errors(self, targets):
        e = []
        if len(set(self.val[self.s:])) != self.ops or set(self.val[self.s:]) & set(self.val[:self.s]):
            e.append("duplicate values")
        for k in range(self.s, self.n):
            a, b = self.ra[k], self.rb[k]
            if a >= k or b >= k:
                e.append(f"slot {k} order {a},{b}")
            elif apply_op(self.op[k], self.val[a], self.val[b], self.lim) != self.val[k]:
                e.append(f"slot {k} recipe")
        have = set(self.val)
        e += [f"target {x} missing" for x in targets if x not in have]
        return e


def from_program(prog, puz):
    s = len(puz.starting_values)
    val, ra, rb, op = list(puz.starting_values), [0] * s, [0] * s, [0] * s
    slot = {}
    for i, v in enumerate(val):
        slot.setdefault(v, i)
    reg = dict(enumerate(val))
    for o, i, j, d in prog:
        a, b, o = reg[i], reg[j], OPN.index(o)
        v = apply_op(o, a, b, puz.value_limit)
        assert v is not None, "seed program does not replay"
        reg[d] = v
        if v not in slot:
            slot[v] = len(val)
            val.append(v), ra.append(slot[a]), rb.append(slot[b]), op.append(o)
    tgt = [0] * len(val)
    for x in puz.targets:
        tgt[slot[x]] = 1
    return State(puz.value_limit, s, val, ra, rb, op, tgt).pruned()


def corrupt(st, k, rnd):
    """Add k random unused values: +k ops to recover."""
    st = State(st.lim, st.s, *(list(x) for x in (st.val, st.ra, st.rb, st.op, st.tgt)))
    base, seen = st.n, set(st.val)
    while st.n < base + k:
        i, j, o = rnd.randrange(base), rnd.randrange(base), rnd.randrange(4)
        v = apply_op(o, st.val[i], st.val[j], st.lim)
        if v is None or v in seen:
            continue
        seen.add(v)
        st.val.append(v), st.ra.append(i), st.rb.append(j), st.op.append(o), st.tgt.append(0)
    return st


def corrupt_hard(st, k, rnd):
    """+k ops by breaking k shared values: each user but one gets a private detour.

    Splits u = v o x into w = v o' y, u = w o'' z with w new, so the spare work is
    load-bearing and recovery needs real rewiring, not just dropping unused values.
    """
    cur = State(st.lim, st.s, *(list(x) for x in (st.val, st.ra, st.rb, st.op, st.tgt)))
    done = tries = 0
    while done < k and tries < 200000:
        tries += 1
        u = rnd.randrange(cur.s, cur.n)
        i, o = rnd.randrange(u), rnd.randrange(3)
        j = rnd.randrange(u)
        w = apply_op(o, cur.val[i], cur.val[j], cur.lim)
        if w is None or w in cur.val:
            continue
        g, idx = cur.val[u], {v: q for q, v in enumerate(cur.val[:u])}
        rec = None
        if g - w in idx:
            rec = (0, u, idx[g - w])
        elif w - g in idx:
            rec = (1, u, idx[w - g])
        elif g + w in idx:
            rec = (1, idx[g + w], u)
        if rec is None or cur.op[u] == 0 and {cur.ra[u], cur.rb[u]} == {i, j}:
            continue
        sh = lambda q: q + (q >= u)
        val = cur.val[:u] + [w] + cur.val[u:]
        ra = [sh(q) for q in cur.ra[:u]] + [i] + [sh(q) for q in cur.ra[u:]]
        rb = [sh(q) for q in cur.rb[:u]] + [j] + [sh(q) for q in cur.rb[u:]]
        op = cur.op[:u] + [o] + cur.op[u:]
        tgt = cur.tgt[:u] + [0] + cur.tgt[u:]
        op[u + 1], ra[u + 1], rb[u + 1] = rec
        nxt = State(cur.lim, cur.s, val, ra, rb, op, tgt)
        if nxt.pruned().ops == cur.ops + 1:
            cur, done = nxt.pruned(), done + 1
    return cur


def pack(st, rng, bops=BIG, bpeak=BIG):
    n = st.n
    assert n <= NMAX
    b = bytearray(PERSIST)
    struct.pack_into("<qQ", b, 0, st.lim, rng & (2 ** 64 - 1))
    struct.pack_into("<7i", b, H_N, n, st.s, st.ops, 0, 0, bops, bpeak)
    struct.pack_into(f"<{n}q", b, O_VAL, *st.val)
    b[O_RA:O_RA + n] = bytes(st.ra)
    b[O_RB:O_RB + n] = bytes(st.rb)
    b[O_OPT:O_OPT + n] = bytes(o | (t << 2) for o, t in zip(st.op, st.tgt))
    return bytes(b)


def unpack(b):
    n, s = struct.unpack_from("<2i", b, H_N)
    if not n:
        return None
    o = b[O_OPT:O_OPT + n]
    return State(struct.unpack_from("<q", b, 0)[0], s, list(struct.unpack_from(f"<{n}q", b, O_VAL)),
                 list(b[O_RA:O_RA + n]), list(b[O_RB:O_RB + n]), [x & 3 for x in o], [x >> 2 & 1 for x in o])


def union(a, b):
    """Values of b added to a; None when it does not fit."""
    slot = {}
    for i, v in enumerate(a.val):
        slot.setdefault(v, i)
    val, ra, rb, op, tgt = (list(x) for x in (a.val, a.ra, a.rb, a.op, a.tgt))
    for k in range(b.s, b.n):
        if b.val[k] in slot:
            continue
        if len(val) >= NMAX - 4:
            return None
        slot[b.val[k]] = len(val)
        val.append(b.val[k]), ra.append(slot[b.val[b.ra[k]]]), rb.append(slot[b.val[b.rb[k]]])
        op.append(b.op[k]), tgt.append(0)
    return State(a.lim, a.s, val, ra, rb, op, tgt)


def jaccard(a, b):
    x, y = set(a.val), set(b.val)
    return len(x & y) / len(x | y)


def to_program(st, dag_sched, puz, tries=3):
    """(program, slot-order peak); program is None when no <=48-register order was found."""
    st = st.pruned()
    nodes = [dag_sched.DagNode(v, None if i < st.s else OPN[st.op[i]], -1 if i < st.s else st.ra[i],
                               -1 if i < st.s else st.rb[i]) for i, v in enumerate(st.val)]
    pk = st.peak()
    if pk <= REGS:
        return dag_sched.emit_program(nodes, st.s, list(range(st.s, st.n)), REGS), pk
    for q in range(tries):
        prog, _, _ = dag_sched.compile_dag_to_program(puz.starting_values, puz.targets, nodes, REGS, max_remat=0,
                                                      seed=42 + q)
        if prog is not None:
            return prog, pk
    return None, pk


class PlainCuda:
    """Minimal device for a precompiled cubin, with one visible GPU per process."""

    def __init__(self, cubin_path):
        self.lib = C.CDLL("libcuda.so.1")
        self._cu("cuInit", 0)
        dev, self.ctx, self.mod = C.c_int(), C.c_void_p(), C.c_void_p()
        self._cu("cuDeviceGet", C.byref(dev), 0)
        self._cu("cuCtxCreate_v2", C.byref(self.ctx), 4, dev)
        self._cu("cuModuleLoadData", C.byref(self.mod), open(cubin_path, "rb").read())

    def _cu(self, name, *a):
        rc = getattr(self.lib, name)(*a)
        if rc:
            raise RuntimeError(f"{name} failed: {rc}")

    def function(self, name):
        fn = C.c_void_p()
        self._cu("cuModuleGetFunction", C.byref(fn), self.mod, name.encode())
        return fn

    def alloc(self, n):
        p = C.c_uint64()
        self._cu("cuMemAlloc_v2", C.byref(p), C.c_size_t(n))
        return p

    def free(self, p):
        self._cu("cuMemFree_v2", p)

    def htod_chunked(self, p, buf, n):
        self._cu("cuMemcpyHtoD_v2", C.c_uint64(p.value), C.c_void_p(C.addressof(buf)), C.c_size_t(n))

    def dtoh_chunked(self, p, n):
        d = C.create_string_buffer(n)
        self._cu("cuMemcpyDtoH_v2", C.c_void_p(C.addressof(d)), C.c_uint64(p.value), C.c_size_t(n))
        return d.raw

    def launch_1d(self, _name, fn, grid, block, args, shared=0):
        t0 = time.monotonic()
        ps = (C.c_void_p * len(args))(*(C.addressof(x) for x in args))
        self._cu("cuLaunchKernel", fn, grid, 1, 1, block, 1, 1, shared, None, ps, None)
        self._cu("cuCtxSynchronize")
        return time.monotonic() - t0


class Annealer:
    def __init__(self, dev, fn, seeds, R=144, seed=0, t_cold=0.12, t_hot=0.6, lam=(0.3, 1.0), samples=16,
                 gate=REGS + 8, mask=63, K=16, informed=20):
        self.dev, self.fn, self.R, self.seed, self.lam = dev, fn, R, seed, lam
        self.samples, self.gate, self.mask, self.informed = samples, gate, mask, informed
        assert R % K == 0
        self.K = K
        self.rnd = random.Random(seed)
        self.states, self.bests = dev.alloc(PERSIST * R), dev.alloc(PERSIST * R)
        self.params, self.out = dev.alloc(4 * NPAR * R), dev.alloc(4 * NOUT * R)
        self.slices = self.steps = 0
        self.tried, self.took = [0] * NMOVE, [0] * NMOVE
        self.swap_try = self.swap_ok = self.xovers = 0
        # R/K independent ladders; replica r stays in ladder r//K and holds rung[r] (0 cold .. K-1 hot)
        hots = t_hot if isinstance(t_hot, (list, tuple)) else [t_hot]
        self.temps = [[t_cold * (h / t_cold) ** (i / (K - 1)) for i in range(K)]
                      for h in (hots[m // len(seeds) % len(hots)] for m in range(R // K))]
        self.rung = [r % K for r in range(R)]
        self._put(self.states, b"".join(pack(seeds[r // K % len(seeds)], self.rnd.getrandbits(64)) for r in range(R)))
        self._put(self.bests, bytes(PERSIST * R))
        self._push_params()

    def _put(self, p, data, off=0):
        buf = (C.c_char * len(data)).from_buffer_copy(data)
        self.dev.htod_chunked(C.c_uint64(p.value + off), buf, len(data))

    def _lam(self, rung):
        f = rung / (self.K - 1)
        return self.lam[1] + (self.lam[0] - self.lam[1]) * f

    def _push_params(self):
        self._put(self.params, b"".join(
            struct.pack("<8i", int(1000 * self.temps[r // self.K][q]), REGS, int(1000 * self._lam(q)), r // self.K % 2, self.gate, self.mask,
                        self.samples, self.informed) for r, q in enumerate(self.rung)))

    def slice(self, steps):
        a = [C.c_uint64(x.value) for x in (self.states, self.bests, self.params, self.out)]
        dt = self.dev.launch_1d("smg2", self.fn, self.R, BLOCK,
                                a + [C.c_int32(steps), C.c_uint64(self.seed * 1000003 + self.slices)], SHBYTES)
        self.slices += 1
        self.steps += steps * self.R
        raw = struct.unpack(f"<{NOUT * self.R}i", self.dev.dtoh_chunked(self.out, 4 * NOUT * self.R))
        tel = [raw[i * NOUT:(i + 1) * NOUT] for i in range(self.R)]
        for t in tel:
            for k in range(NMOVE):
                self.tried[k] += t[6 + k]
                self.took[k] += t[12 + k]
        return dt, tel

    def energy(self, t, rung):
        return t[0] + self._lam(rung) * max(0, t[1] - REGS)

    def swap(self, tel):
        """Exchange between neighbouring rungs; detailed balance for rung-dependent energies."""
        for base in range(0, self.R, self.K):
            holder, temps = [0] * self.K, self.temps[base // self.K]
            for r in range(base, base + self.K):
                holder[self.rung[r]] = r
            for q in range(self.slices & 1, self.K - 1, 2):
                a, b = holder[q], holder[q + 1]
                d = (self.energy(tel[b], q) - self.energy(tel[a], q)) / temps[q] + (
                    self.energy(tel[a], q + 1) - self.energy(tel[b], q + 1)) / temps[q + 1]
                self.swap_try += 1
                if d <= 0 or self.rnd.random() < math.exp(-d):
                    self.rung[a], self.rung[b] = q + 1, q
                    self.swap_ok += 1
        self._push_params()

    def read(self, ptr):
        raw = self.dev.dtoh_chunked(ptr, PERSIST * self.R)
        return [raw[i * PERSIST:(i + 1) * PERSIST] for i in range(self.R)]

    def put_state(self, r, st, tel):
        self._put(self.states, pack(st, self.rnd.getrandbits(64), tel[r][2], tel[r][3]), r * PERSIST)

    def reset_best(self, r):
        self._put(self.states, struct.pack("<2i", BIG, BIG), r * PERSIST + H_BOPS)

    def crossover(self, tel, count=4):
        """Hot replicas are replaced by the value union of two others (dedups shared work)."""
        blobs = self.read(self.states)
        hot = sorted(range(self.R), key=lambda r: -self.rung[r])[:self.R // 4]
        for r in self.rnd.sample(hot, count):
            i, j = self.rnd.sample(range(self.R), 2)
            a, b = unpack(blobs[i]).pruned(), unpack(blobs[j]).pruned()
            if a.lim == b.lim and a.val != b.val:
                c = union(a, b)
                if c is not None and c.n > a.n:
                    self.put_state(r, c, tel)
                    self.xovers += 1

    def close(self):
        for p in (self.states, self.bests, self.params, self.out):
            self.dev.free(p)


def solve(dev, fn, puz, seeds, start_len, seconds, verify, dag_sched, slice_s=0.08, log=None, on_win=None, **kw):
    """Anneal one puzzle; every program returned was accepted by `verify`."""
    an = Annealer(dev, fn, seeds, **kw)
    t0, best, wins, steps, near, invalid = time.monotonic(), start_len, [], 200, {}, 0
    min_ops = BIG
    try:
        gpu_s = 0.0
        while time.monotonic() - t0 < seconds:
            dt, tel = an.slice(steps)
            gpu_s += dt
            steps = max(50, min(200000, int(steps * min(4.0, slice_s / max(dt, 1e-4)))))
            min_ops = min(min_ops, min(t[2] for t in tel))
            cand = sorted((t[2], t[3], r) for r, t in enumerate(tel) if t[2] < best)
            if cand:
                blobs = an.read(an.bests)
                for ops, pk, r in cand[:12]:
                    st = unpack(blobs[r])
                    errs = st.errors(puz.targets)
                    if errs:
                        invalid += 1
                        if log:
                            log({"event": "invalid_state", "errors": errs[:3]})
                        an.reset_best(r)
                        continue
                    if ops >= best:
                        continue
                    prog, _ = to_program(st, dag_sched, puz)
                    v = verify(puz, prog) if prog else None
                    if v is not None and v.valid and v.length < best and v.peak_live_regs <= REGS:
                        best = v.length
                        w = {"id": puz.id, "len": best, "start": start_len, "peak": v.peak_live_regs,
                             "t": round(time.monotonic() - t0, 1), "program": prog}
                        wins.append(w)
                        if on_win:
                            on_win(w)
                    else:
                        if v is not None and not v.valid:
                            invalid += 1
                        near[ops] = min(near.get(ops, 99), pk)
                        an.reset_best(r)
            an.swap(tel)
            if an.slices % 250 == 0:
                an.crossover(tel)
        cold = sorted(range(an.R), key=lambda r: an.rung[r])
        final = [unpack(b) for b in an.read(an.states)]
        invalid += sum(1 for x in final if x.errors(puz.targets))
        distinct = len({tuple(sorted(x.val)) for x in final})
        jac = [jaccard(seeds[0], final[r]) for r in cold]
        rep = {"id": puz.id, "start": start_len, "best": best, "min_ops_any_peak": min_ops, "wins": wins,
               "unscheduled": near, "invalid": invalid, "wall_s": round(time.monotonic() - t0, 1),
               "gpu_s": round(gpu_s, 1), "steps": an.steps, "steps_per_s": round(an.steps / max(gpu_s, 1e-6)),
               "tried": dict(zip(MOVES, an.tried)), "took": dict(zip(MOVES, an.took)),
               "slices": an.slices, "swap_rate": round(an.swap_ok / max(1, an.swap_try), 3), "xovers": an.xovers, "distinct": distinct,
               "ops_cold": sorted(tel[r][0] for r in cold[:an.R // 4])[an.R // 8],
               "ops_hot": sorted(tel[r][0] for r in cold[-an.R // 4:])[an.R // 8],
               "jac_cold": round(sum(jac[:an.R // 4]) / (an.R // 4), 3),
               "jac_hot": round(sum(jac[-an.R // 4:]) / (an.R // 4), 3)}
        return rep
    finally:
        an.close()
