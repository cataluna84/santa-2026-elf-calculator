"""Connected multi-target cone ruin and joint rebuild on the GPU, with a diverse archive.

--init-csv is required; there is no default parent. With --isolated an audit hook aborts
the process if it opens any data file other than --puzzles, --init-csv and --workdir.
"""
from __future__ import annotations
import argparse, csv, ctypes as C, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OPENED: set[str] = set()


def install_firewall(isolated: bool, workdir: Path, inputs) -> None:
    allowed = {os.path.realpath(p) for p in inputs}

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = os.path.realpath(os.fsdecode(args[0]))
        if not p.endswith((".csv", ".json", ".jsonl", ".zip", ".txt")):
            return
        OPENED.add(p)
        if isolated and p not in allowed and not p.startswith(str(workdir) + "/"):
            raise PermissionError(f"isolated run opened: {p}")
    sys.addaudithook(hook)


sys.path.insert(0, str(HERE.parent / "gpu_common"))
import numpy as np  # noqa: E402
from rtx_harness import RtxDevice, load_verifier, Q, W  # noqa: E402
from dag_sched import DagNode, emit_program, eval_op  # noqa: E402
sys.path.insert(0, str(HERE))
import hubgroup as HG  # noqa: E402

U64 = np.uint64
INV_DEF = {0: ("+", 0), 1: ("-", 0), 2: ("-", 1), 3: ("*", 0), 4: ("/", 0), 5: ("/", 1)}
FWD_DEF = {0: ("+", 0), 1: ("-", 0), 2: ("-", 1), 3: ("*", 0), 4: ("/", 0), 5: ("/", 1)}


def mkdef(code, v, y):
    op, sw = INV_DEF[code]
    return (op, y, v) if sw else (op, v, y)


class Gpu:
    HT = 1 << 26
    HITS = 1 << 17
    T1 = 1 << 24
    UCAP = 1 << 21
    YCAP = 1 << 18
    XCAP = 1 << 15

    def __init__(self, target_ms=14.0):
        self.target = target_ms / 1000
        self.rate = {}
        self.totals = defaultdict(float)
        self.restarts = 0
        self.open()

    def open(self):
        self.d = d = RtxDevice()
        src = (HERE / "cone_kernels.cu").read_text()
        self.fn = d.compile_unit("cone", src, ["k_insert_list", "k_insert_pairs", "k_back", "k_d2d2"])
        self.ht, self.t1 = d.alloc(self.HT * 4), d.alloc(self.T1 * 4)
        self.u, self.y = d.alloc(self.UCAP * 8), d.alloc(self.YCAP * 8)
        self.d1, self.s = d.alloc(self.YCAP * 8), d.alloc(4096 * 8)
        self.hits, self.cnt = d.alloc(self.HITS * 24), d.alloc(64)
        self.x = d.alloc(self.XCAP * 8)

    def close(self):
        if self.d is None:
            return
        s = self.d.stats()
        for k in ("busy_s", "ops"):
            self.totals[k] += s[k]
        for k in ("max_op_ms", "peak_watts", "peak_job_mib", "peak_temp_c", "peak_gpu_util", "alloc_mib"):
            self.totals[k] = max(self.totals[k], s[k])
        self.d.close()
        self.d = None

    def recover(self, exc):
        """Reopen the device after a GPU error, up to 12 times."""
        self.close()
        self.restarts += 1
        print(f"# guard: {exc}; cooling 25 s (restart {self.restarts})", flush=True)
        if self.restarts > 12:
            raise exc
        time.sleep(25)
        self.open()

    def put(self, ptr, arr):
        arr = np.ascontiguousarray(arr)
        self.d.paced("htod", lambda: self.d._cu("cuMemcpyHtoD_v2", ptr, C.c_void_p(arr.ctypes.data), C.c_size_t(arr.nbytes)))

    def clear(self, tier1=False):
        step = 32 << 20
        p, n = (self.t1, self.T1) if tier1 else (self.ht, self.HT)
        for off in range(0, n * 4, step):
            self.d.paced("clr", lambda o=off: self.d._cu("cuMemsetD8_v2", Q(p.value + o), 0, C.c_size_t(step)))

    def tab(self, tier1):
        return [self.t1, W(self.T1 - 1)] if tier1 else [self.ht, W(self.HT - 1)]

    def insert(self, ptr, n, tier1=False):
        if n:
            self.d.launch_1d("ins", self.fn["k_insert_list"], (n + 255) // 256, 256, [ptr, W(n), *self.tab(tier1)])

    def sweep(self, name, total, args, deadline=None, frac=1.0):
        """Run a ranged kernel in ~target-ms chunks; args(start, count) gives its arguments."""
        rate = self.rate.get(name, 5e7)
        done, order = 0, 0
        while done < total * frac:
            if deadline and time.monotonic() > deadline:
                break
            n = int(min(total - done, max(1 << 16, rate * self.target)))
            dt = self.d.launch_1d(name, self.fn[name], (n + 255) // 256, 256, args(done, n))
            if n > (1 << 15):
                inst = n / max(dt, 1e-5)
                rate = min(0.5 * rate + 0.5 * inst, 2.0 * rate)
            done += n
        self.rate[name] = rate
        self.totals["n_" + name] += done
        return done / max(1, total)

    def build(self, S, D1, lim):
        self.clear()
        self.put(self.s, S)
        self.put(self.d1, D1)
        for ptr, n in ((self.s, len(S)), (self.d1, len(D1))):
            self.insert(ptr, n)
        self.sweep("k_insert_pairs", len(D1) * len(S),
                   lambda a, n: [self.d1, self.s, W(len(S)), Q(lim), Q(a), Q(n), *self.tab(False)])

    def _collect(self):
        c = np.zeros(1, np.uint32)
        self.d.paced("cnt", lambda: self.d._cu("cuMemcpyDtoH_v2", C.c_void_p(c.ctypes.data), self.cnt, C.c_size_t(4)))
        n = min(int(c[0]), self.HITS)
        h = np.zeros(n, dtype=[("v", "<u8"), ("i", "<u4"), ("j", "<u4"), ("code", "<u4"), ("t", "<u4")])
        if n:
            self.d.paced("hit", lambda: self.d._cu("cuMemcpyDtoH_v2", C.c_void_p(h.ctypes.data), self.hits, C.c_size_t(h.nbytes)))
        self.totals["hits"] += int(c[0])
        return h

    def _zero(self):
        self.d.paced("z", lambda: self.d._cu("cuMemsetD8_v2", self.cnt, 0, C.c_size_t(4)))

    def back(self, u, y, lim, deadline=None, frac=1.0, yptr=None, ny=None, t1=False):
        self._zero()
        self.put(self.u, u)
        if yptr is None:
            ny = 0 if y is None else len(y)
            if ny:
                self.put(self.y, y)
            yptr = self.y
        cov = self.sweep("k_back", len(u) * max(1, ny),
                         lambda a, n: [self.u, yptr, W(ny), Q(lim), Q(a), Q(n), *self.tab(t1), self.hits, self.cnt, W(self.HITS)],
                         deadline, frac)
        return self._collect(), cov

    def pairs(self, xp, nx, yp, ny, lim, t1=False):
        if nx and ny:
            self.sweep("k_insert_pairs", nx * ny, lambda a, n: [xp, yp, W(ny), Q(lim), Q(a), Q(n), *self.tab(t1)])

    def d2d2(self, nd1, ns, tg, lim, deadline=None, base=None, t1=False):
        self._zero()
        self.put(self.y, tg)
        base = base or self.d1
        cov = self.sweep("k_d2d2", nd1 * ns,
                         lambda a, n: [base, self.s, W(ns), Q(lim), Q(a), Q(n), self.y, W(len(tg)), *self.tab(t1),
                                       self.hits, self.cnt, W(self.HITS)], deadline)
        return self._collect(), cov


LIB = C.CDLL(str(HERE / "egx.so"))
PTR = lambda a: a.ctypes.data_as(C.c_void_p)


def inv_all(u, y, lim):
    """All (v, iu, iy, code) with u one op from (v, y)."""
    a, b = u[:, None], y[None, :]
    out = []
    z = U64(lim)
    for code, mask, val in (
        (0, a > b, lambda: a - b), (1, a <= z - np.minimum(b, z), lambda: a + b), (2, b > a, lambda: b - a),
        (3, (b > 1) & (a > b) & (a % b == 0), lambda: a // b), (4, (b > 1) & (a <= z // b), lambda: a * b),
        (5, (a > 1) & (b > a) & (b % a == 0), lambda: b // a)):
        i, j = np.nonzero(mask)
        out.append((val()[i, j], i, j, np.full(len(i), code)))
    return [np.concatenate(c) for c in zip(*out)]


def make_d1(S, lim):
    n = len(S)
    i, j = np.triu_indices(n)
    a, b = S[i], S[j]
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    hi_i, lo_i = np.where(a >= b, i, j), np.where(a >= b, j, i)
    parts = []
    z = U64(lim)
    for op, m, v in (("+", hi <= z - lo, hi + lo), ("-", hi > lo, hi - lo),
                     ("*", (lo > 1) & (hi <= z // np.maximum(lo, U64(1))), hi * lo), ("/", (lo > 1) & (hi % lo == 0), hi // lo)):
        parts.append((v[m], hi_i[m], lo_i[m], np.full(int(m.sum()), "+-*/".index(op))))
    v, ii, jj, oo = [np.concatenate(c) for c in zip(*parts)]
    v, k = np.unique(v, return_index=True)
    keep = ~np.isin(v, S)
    return v[keep], ii[k][keep], jj[k][keep], oo[k][keep]


class State:
    """A program as value -> (op, a, b) plus a schedule order."""

    def __init__(self, defs, order, peak):
        self.defs, self.order, self.peak = defs, order, peak
        self.total = len(order)
        self.values = frozenset(order)
        self.visits = 0


class PuzzleRun:
    def __init__(self, pid, puz, prog, gpu, rng, log, cfg):
        self.pid, self.puz, self.gpu, self.rng, self.log, self.cfg = pid, puz, gpu, rng, log, cfg
        self.lim = puz.value_limit
        self.starts = list(dict.fromkeys(puz.starting_values))
        self.sset = set(self.starts)
        self.targets = [t for t in dict.fromkeys(puz.targets) if t not in self.sset]
        self.tset = set(self.targets)
        reg = dict(enumerate(puz.starting_values))
        defs = {}
        for op, i, j, d in prog:
            a, b = reg[i], reg[j]
            v = eval_op(op, a, b, self.lim)
            if v not in defs and v not in self.sset:
                defs[v] = (op, a, b)
            reg[d] = v
        need = self.needed(defs)
        order = [v for v in defs if v in need]
        self.parent_len = len(prog)
        self.best = State({v: defs[v] for v in order}, order, 48)
        self.best_prog = prog
        self.archive = [self.best]
        self.stats = defaultdict(float)
        self.fail_raw = self.best.total
        self.tabu = defaultdict(int)
        self.walker, self.age = None, 0
        self.hub_chain, self.strict = [], set()

    def needed(self, defs):
        need, st = set(), list(self.targets)
        while st:
            v = st.pop()
            if v in need or v in self.sset:
                continue
            need.add(v)
            st += defs[v][1:]
        return need

    def ruin(self, st, k):
        """Pick k connected targets with high exclusive-cone excess. Returns targets, cone, blocked descendants."""
        idx = {t: i for i, t in enumerate(self.targets)}
        reach = defaultdict(int)
        for v in reversed(st.order):
            if v in idx:
                reach[v] |= 1 << idx[v]
            for q in set(st.defs[v][1:]):
                reach[q] |= reach[v]
        masks = [reach[v] for v in st.order]
        cone = lambda R: sum(1 for m in masks if m & ~R == 0)
        rng = self.rng
        hubs = [v for v in st.order if 2 <= reach[v].bit_count() <= 10]
        if hubs and rng.random() < 0.6:
            R = reach[rng.choice(hubs)]
            bits = [i for i in range(len(self.targets)) if R >> i & 1]
            if len(bits) > k:
                R = sum(1 << i for i in rng.sample(bits, k))
        else:
            sc = [(cone(1 << i) + rng.random() * 3 - self.tabu[i] * 0.7, i) for i in range(len(self.targets))]
            R = 1 << max(sc)[1]
        while R.bit_count() < k:
            c0 = cone(R)
            _, i = max((cone(R | 1 << i) - c0 + rng.random() * 2.0 - self.tabu[i] * 0.5, i)
                       for i in range(len(self.targets)) if not R >> i & 1)
            R |= 1 << i
        tg = [t for t in self.targets if R >> idx[t] & 1]
        for t in tg:
            self.tabu[idx[t]] += 1
        if max(self.tabu.values()) > 6:
            self.tabu.clear()
        C_ = {v for v in st.order if reach[v] & ~R == 0}
        desc = set(tg)
        for v in st.order:
            if v not in desc and (st.defs[v][1] in desc or st.defs[v][2] in desc):
                desc.add(v)
        return tg, C_, desc

    def solve_targets(self, st, tg, cone, desc, deadline, extra=()):
        """GPU rebuild: every sampled <=5-op derivation of each destroyed target from the survivors (and added hubs)."""
        g, lim = self.gpu, self.lim
        pool = self.starts + [v for v in st.order if v not in cone and v not in desc]
        pool += [v for v in extra if v not in set(pool)]
        S = np.array(sorted(pool), dtype=U64)
        D1, di, dj, do = make_d1(S, lim)
        D1, di, dj, do = [x[:Gpu.YCAP] for x in (D1, di, dj, do)]
        g.build(S, D1, lim)
        self.stats["d1"], self.stats["pool"] = len(D1), len(S)
        Sl, D1l = S.tolist(), D1.tolist()
        d1def = lambda q: ("+-*/"[do[q]], Sl[di[q]], Sl[dj[q]])
        pend = []  # (target, defs so far, v)

        def take(h, chain, cap):
            if len(h) > cap:
                h = h[np.sort(np.random.default_rng(self.rng.getrandbits(32)).choice(len(h), cap, replace=False))]
            for r in h.tolist():
                pend.append(chain(*r))

        cap = self.cfg.hit_cap
        order = list(tg)
        self.rng.shuffle(order)
        lists = {}
        for t in order:
            T = np.array([t], dtype=U64)
            u1, _, j1, c1 = inv_all(T, S, lim)
            lists[t] = (u1, j1, c1)
            u1l = u1.tolist()
            def ch1(v, i, j, code, _t, t=t, u1l=u1l, j1=j1, c1=c1):
                u, d = u1l[i], [(t, mkdef(int(c1[i]), u1l[i], Sl[j1[i]]))]
                if code != 6:
                    d.append((u, mkdef(code, v, Sl[j])))
                return t, d, v
            h, _ = g.back(u1, None, lim)
            take(h, ch1, cap)
            h, _ = g.back(u1, None, lim, yptr=g.s, ny=len(S))
            take(h, ch1, cap)
            ud, _, jd, cd = inv_all(T, D1, lim)
            def chd(v, i, j, code, _t, t=t, ud=ud, jd=jd, cd=cd):
                u, y = int(ud[i]), D1l[jd[i]]
                d = [(t, mkdef(int(cd[i]), u, y)), (y, d1def(jd[i]))]
                if code != 6:
                    d.append((u, mkdef(code, v, Sl[j])))
                return t, d, v
            h, _ = g.back(ud, None, lim)
            take(h, chd, cap)
            lists[t] += (ud, jd, cd, chd)
        self.stats["n4"] += len(pend)
        cov = []
        for t in order:
            if time.monotonic() > deadline:
                break
            u1, j1, c1, ud, jd, cd, chd = lists[t]
            T = np.array([t], dtype=U64)
            p = self.rng.permutation if hasattr(self.rng, "permutation") else None
            h, a = g.d2d2(len(D1), len(S), T, lim, deadline)
            def ch22(v, i, j, code, _t, t=t):
                y, s = D1l[i], Sl[j]
                op, sw = FWD_DEF[code >> 4]
                x = eval_op(op, *((s, y) if sw else (y, s)), lim)
                return t, [(t, mkdef(code & 15, v, x)), (x, (op, s, y) if sw else (op, y, s)), (y, d1def(i))], v
            take(h, ch22, cap)
            h, b = g.back(ud, None, lim, deadline, yptr=g.s, ny=len(S))
            take(h, chd, cap)
            u1l = u1.tolist()
            h, c = g.back(u1, None, lim, deadline, yptr=g.d1, ny=len(D1))
            def ch1d(v, i, j, code, _t, t=t, u1l=u1l, j1=j1, c1=c1):
                y = D1l[j]
                return t, [(t, mkdef(int(c1[i]), u1l[i], Sl[j1[i]])), (u1l[i], mkdef(code, v, y)), (y, d1def(j))], v
            take(h, ch1d, cap)
            uu, i2, j2, c2 = inv_all(u1, S, lim)
            if len(uu) > Gpu.UCAP:
                uu, i2, j2, c2 = [x[: Gpu.UCAP] for x in (uu, i2, j2, c2)]
            h, e = g.back(uu, None, lim, deadline, yptr=g.s, ny=len(S))
            def ch3(v, i, j, code, _t, t=t, uu=uu, i2=i2, j2=j2, c2=c2, u1l=u1l, j1=j1, c1=c1):
                q, w = int(i2[i]), int(uu[i])
                return t, [(t, mkdef(int(c1[q]), u1l[q], Sl[j1[q]])), (u1l[q], mkdef(int(c2[i]), w, Sl[j2[i]])),
                           (w, mkdef(code, v, Sl[j]))], v
            take(h, ch3, cap)
            cov.append((a + b + c + e) / 4)
        self.stats["cov5"] += sum(cov) / max(1, len(tg))
        sols = self.close(pend, S, D1, Sl, D1l, d1def)
        # Hub pass: values produced for one destroyed target become bases for the others.
        by_val = defaultdict(set)
        for t, d, _ in sols:
            for v, _x in d:
                if v != t:
                    by_val[v].add(t)
        ps = set(Sl)
        hubs = sorted((v for v in by_val if v not in ps), key=lambda v: (-len(by_val[v]), self.rng.random()))
        self.stats["shared_hubs"] += sum(1 for v in hubs if len(by_val[v]) > 1)
        alg = set()
        for a in tg:
            alg.update(x for x in (2 * a, 3 * a, 4 * a) if x <= lim)
            for b in tg:
                if a > b:
                    alg.add(a - b)
                    x, y = a, b
                    while y:
                        x, y = y, x % y
                    if x > 1:
                        alg.update((x, a // x, b // x))
        X = np.array([*tg, *sorted(alg - ps - set(tg)), *hubs[: self.cfg.hub_cap]], dtype=U64)
        X = X[np.sort(np.unique(X, return_index=True)[1])]
        Xl = X.tolist()
        pend2 = []
        for t in tg:
            if time.monotonic() > deadline + 2:
                break
            T = np.array([t], dtype=U64)
            Xt = X[X != U64(t)]
            Xtl = Xt.tolist()
            ux, _, jx, cx = inv_all(T, Xt, lim)
            uxl = ux.tolist()
            def chx(v, i, j, code, _t, t=t):
                d = [(t, mkdef(int(cx[i]), uxl[i], Xtl[jx[i]]))]
                if code != 6:
                    d.append((uxl[i], mkdef(code, v, Sl[j])))
                return t, d, v
            for ny in (0, len(S)):
                h, _ = g.back(ux, None, lim, yptr=g.s, ny=ny)
                if len(h) > cap:
                    h = h[:cap]
                pend2 += [chx(*r) for r in h.tolist()]
            u1, j1, c1 = lists[t][:3]
            u1l = u1.tolist()
            h, _ = g.back(u1, Xt, lim)
            for v, i, j, code, _t in h.tolist()[:cap]:
                pend2.append((t, [(t, mkdef(int(c1[i]), u1l[i], Sl[j1[i]])), (u1l[i], mkdef(code, v, Xtl[j]))], v))
        self.stats["hub_hits"] += len(pend2)
        # Algebraic hubs need their own derivation; two and three ops from the survivors.
        algl = np.array(sorted(alg - ps - set(tg)), dtype=U64)
        if len(algl):
            ua, ia, ja, ca = inv_all(algl, S, lim)
            al = algl.tolist()
            h, _ = g.back(algl, None, lim)
            pend2 += [(al[r[1]], [], r[0]) for r in h.tolist()[:cap]]
            h, _ = g.back(ua, None, lim)
            pend2 += [(al[ia[r[1]]], [(al[ia[r[1]]], mkdef(int(ca[r[1]]), r[0], Sl[ja[r[1]]]))], r[0]) for r in h.tolist()[:cap]]
        sols += self.close(pend2, S, D1, Sl, D1l, d1def)
        return sols, ps

    def close(self, pend, S, D1, Sl, D1l, d1def):
        """Turn each table hit into exact defs; table false positives drop out here."""
        if not pend:
            return []
        v = np.array([p[2] for p in pend], dtype=U64)
        uv, inv = np.unique(v, return_inverse=True)
        inS, inD = np.isin(uv, S), np.isin(uv, D1)
        q = np.nonzero(~inS & ~inD)[0]
        wit = defaultdict(list)
        if len(q):
            arr = uv[q]
            m = len(arr) * 3
            o = [np.zeros(m, np.int32) for _ in range(4)]
            n = LIB.resolve_d2(PTR(arr), len(arr), PTR(S), len(S), PTR(D1), len(D1), C.c_uint64(self.lim), 3, *[PTR(x) for x in o], m)
            for a, b, c, d in zip(*[x[:n].tolist() for x in o]):
                y = D1l[b]
                wit[int(q[a])].append([(int(arr[a]), mkdef(d, y, Sl[c])), (y, d1def(b))])
        d1pos = np.searchsorted(D1, uv)
        out = []
        for (t, d, val), k in zip(pend, inv.tolist()):
            if inS[k]:
                if d:
                    out.append((t, d, val))
            elif inD[k]:
                out.append((t, d + [(val, d1def(int(d1pos[k])))], val))
            else:
                for w in wit.get(k, ()):
                    out.append((t, d + w, val))
        return out

    def extract(self, st, sols, ps, deadline_s):
        """Joint choice of one definition per value, minimising the total and fitting the registers."""
        by_val = defaultdict(set)
        for t, d, _ in sols:
            for v, _x in d:
                by_val[v].add(t)
        scored = defaultdict(list)
        for t, d, _ in sols:
            new = {v for v, _x in d if v not in ps}
            if len(new) != len({v for v, _x in d}):
                continue
            share = sum(1 for v in new if v != t and len(by_val[v]) > 1)
            scored[t].append((len(new) - 0.6 * share + 0.3 * self.rng.random(), len(new), d))
        alts = defaultdict(dict)
        key = {v: float(i) for i, v in enumerate(st.order)}
        for v in st.order:
            if v not in self.strict:
                alts[v][st.defs[v]] = 1
        for chain in self.hub_chain:
            for v, df in chain:
                alts[v].setdefault(df, 1)
        mins = {}
        for t, L in scored.items():
            L.sort(key=lambda x: x[0])
            mins[t] = min(x[1] for x in L)
            for _, _, d in L[: self.cfg.per_target]:
                for v, df in d:
                    alts[v].setdefault(df, 1)
        for m in self.archive:
            if m is not st:
                for v in m.order:
                    alts[v].setdefault(m.defs[v], 1)
        # Dropping values with no complete derivation keeps every remaining choice evaluable.
        ok = set(self.starts)
        changed = True
        while changed:
            changed = False
            for v, ds in alts.items():
                if v not in ok and any(a in ok and b in ok for _, a, b in ds):
                    ok.add(v)
                    changed = True
        vals = self.starts + [v for v in alts if v in ok]
        idx = {v: i for i, v in enumerate(vals)}
        off, A, B, D = [0] * (len(self.starts) + 1), [], [], []
        for v in vals[len(self.starts):]:
            for df in alts[v]:
                if df[1] in ok and df[2] in ok:
                    A.append(idx[df[1]]); B.append(idx[df[2]]); D.append(df)
            off.append(len(A))
        M, cap = len(vals), 48
        arr = lambda x: np.array(x, dtype=np.int32)
        offa, Aa, Ba = arr(off), arr(A), arr(B)
        init, tga = offa[:-1].copy(), arr([idx[t] for t in self.targets])
        keys = np.array([key.get(v, -1.0) for v in vals], dtype=np.float32)
        ot, op, oc, oo = np.zeros(cap, np.int32), np.zeros(cap, np.int32), np.zeros((cap, M), np.int32), np.zeros((cap, M), np.int32)
        sts = np.zeros(8, np.int64)
        n = LIB.egx_run(M, len(self.starts), PTR(offa), PTR(Aa), PTR(Ba), PTR(init), PTR(tga), len(tga), PTR(keys),
                        self.puz.registers, st.total, self.cfg.slack, C.c_uint64(self.rng.getrandbits(63)),
                        C.c_int64(int(self.cfg.evals)), C.c_double(self.cfg.temp), self.cfg.sched_iters, cap,
                        PTR(ot), PTR(op), PTR(oc), PTR(oo), PTR(sts))
        if n < 0:
            raise RuntimeError("cyclic parent")
        for i, k in enumerate(("raw", "nsched", "nfail", "imp_raw", "imp_fail")):
            if k == "raw":
                self.fail_raw = min(self.fail_raw, int(sts[0]))
            else:
                self.stats[k] += int(sts[i])
        out = []
        for s in range(n):
            order, defs = [], {}
            for x in oo[s]:
                if x < 0:
                    break
                order.append(vals[x])
                defs[vals[x]] = D[oc[s][x]]
            out.append(State(defs, order, int(op[s])))
        return out, mins, int(sts[0]), M


    # ---- Mass pass: every node's equal-cost rebuilds become free hubs for every destroyed target ----
    def units(self, st):
        """Partition the DAG into dominated units (a head plus the nodes only it needs), in topological order."""
        cons = defaultdict(set)
        for v in st.order:
            for q in st.defs[v][1:]:
                cons[q].add(v)
        cone = {}
        allv = set(st.order)
        for v in st.order:
            if len(cons[v]) == 0 or True:
                seen, s = {v}, [t for t in self.targets if t != v]
                while s:
                    w = s.pop()
                    if w in seen or w in self.sset:
                        continue
                    seen.add(w)
                    s += st.defs[w][1:]
                cone[v] = (allv - seen) | {v}
        owned = set()
        for v in st.order:
            owned |= cone[v] - {v}
        heads = [v for v in st.order if v not in owned]
        unit_of = {u: h for h in heads for u in cone[h]}
        r = self.rng
        jitter, key = r.random() < 0.7, {}
        for h in heads:
            deps = {unit_of[q] for u in cone[h] for q in st.defs[u][1:] if q in unit_of and unit_of[q] != h}
            key[h] = max((key[d] for d in deps if d in key), default=0.0) + (0.02 + r.random() ** 2 if jitter else 1.0)
        pos = {v: i for i, v in enumerate(st.order)}
        # A unit's dependencies are heads of earlier units, so sorting by this key stays topological.
        inner = sorted((h for h in heads if cons[h]), key=lambda h: key[h])
        term = [h for h in heads if not cons[h]]
        return inner, term, cone, {h: sorted(cone[h], key=pos.get) for h in heads}

    def mass(self, st, V):
        g, lim, rng, cfg = self.gpu, self.lim, self.rng, self.cfg
        inner, term, cone, unit = self.units(st)
        dom = {v: len(c) for v, c in cone.items()}
        nprng = np.random.default_rng(rng.getrandbits(32))
        z, one = U64(lim), U64(1)
        opn = "+-*/"
        S, Sl = np.zeros(0, U64), []
        Dv, Da, Db, Do = np.zeros(0, U64), np.zeros(0, U64), np.zeros(0, U64), np.zeros(0, np.int64)
        g.clear()
        g.clear(True)
        off = lambda p, n: Q(p.value + 8 * n)

        def grow(new):
            """Append values to the basis and extend D1 and both tables incrementally."""
            nonlocal S, Sl, Dv, Da, Db, Do
            nv = np.array(new, dtype=U64)
            ns0, old = len(S), len(Dv)
            S = np.concatenate([S, nv])
            Sl = S.tolist()
            a, b = np.repeat(nv, len(S)), np.tile(S, len(nv))
            hi, lo = np.maximum(a, b), np.minimum(a, b)
            lo1 = np.maximum(lo, one)
            col = [(val[m], hi[m], lo[m], np.full(int(m.sum()), k)) for k, m, val in (
                (0, hi <= z - lo, hi + lo), (1, hi > lo, hi - lo), (2, (lo > 1) & (hi <= z // lo1), hi * lo), (3, (lo > 1) & (hi % lo1 == 0), hi // lo1))]
            v, hh, ll, oo = map(np.concatenate, zip(*col))
            v, k = np.unique(v, return_index=True)
            keep = ~np.isin(v, Dv) & ~np.isin(v, S)
            v, k = v[keep], k[keep]
            Dv, Da, Db, Do = (np.concatenate(c)[: Gpu.YCAP] for c in ((Dv, v), (Da, hh[k]), (Db, ll[k]), (Do, oo[k])))
            nd = len(Dv) - old
            g.put(off(g.s, ns0), nv)
            for t1 in (False, True):
                g.insert(off(g.s, ns0), len(nv), t1)
            if nd:
                g.put(off(g.d1, old), Dv[old:])
                for t1 in (False, True):
                    g.insert(off(g.d1, old), nd, t1)
                g.pairs(off(g.d1, old), nd, g.s, len(S), lim)
            g.pairs(g.d1, old, off(g.s, ns0), len(nv), lim)

        d1def = lambda q: (opn[int(Do[q])], int(Da[q]), int(Db[q]))

        def resolve(vals, X, tier1, maxw=2):
            """value -> list of def lists whose leaves are basis values or free hubs."""
            uv = np.unique(np.array(vals, dtype=U64))
            res, rest = {}, []
            inS = np.isin(uv, S)
            inX = np.isin(uv, X) if X is not None else np.zeros(len(uv), bool)
            order = np.argsort(Dv)
            pos = np.minimum(np.searchsorted(Dv[order], uv), len(Dv) - 1)
            isD = Dv[order][pos] == uv
            for i, v in enumerate(uv.tolist()):
                if inS[i] or inX[i]:
                    res[v] = [[]]
                elif isD[i]:
                    res[v] = [[(v, d1def(order[pos[i]]))]]
                else:
                    rest.append(v)
            if rest:
                arr = np.array(rest, dtype=U64)
                for base, isx in ((X, True), (None if tier1 else Dv, False)):
                    if base is None or not len(base):
                        continue
                    m = len(arr) * maxw
                    o = [np.zeros(m, np.int32) for _ in range(4)]
                    n = LIB.resolve_d2(PTR(arr), len(arr), PTR(S), len(S), PTR(base), len(base), C.c_uint64(lim), maxw, *[PTR(x) for x in o], m)
                    for q, b, c, d in zip(*[x[:n].tolist() for x in o]):
                        y = int(base[b])
                        res.setdefault(rest[q], []).append([(rest[q], mkdef(d, y, Sl[c]))] + ([] if isx else [(y, d1def(b))]))
            return res

        def thin(h, key, cap):
            if not len(h):
                return h
            p = nprng.permutation(len(h))
            kk = key[p]
            o = np.argsort(kk, kind="stable")
            kk = kk[o]
            start = np.concatenate([[0], np.nonzero(np.diff(kk))[0] + 1])
            rank = np.arange(len(kk)) - np.repeat(start, np.diff(np.concatenate([start, [len(kk)]])))
            return h[p[o[rank < cap]]]

        def scan(nodes, budget, cap, X=None):
            """Rebuilds of each node with at most `budget` new ops; free-hub leaves cost nothing here."""
            N = np.array(nodes, dtype=U64)
            Nl = N.tolist()
            nS, nD, nX = len(S), len(Dv), 0 if X is None else len(X)
            Xl = X.tolist() if nX else []
            jobs = {True: [], False: []}
            cidx = lambda h, m: m[h["i"]] if len(h) else h["i"]

            def one_step(ptr, n, t1, leaf, own=None):
                h, _ = g.back(N, None, lim, yptr=ptr, ny=n, t1=t1)
                for v, i, j, k, _ in thin(h, h["i"], cap).tolist():
                    d = [(Nl[i], mkdef(k, v, leaf(j)))]
                    if own:
                        d.append((leaf(j), own(j)))
                    jobs[t1].append((Nl[i], d, v))

            def two_step(U, first, ptr, n, t1, leaf, own=None):
                us, iu, ju, cu = U
                h, _ = g.back(us, None, lim, yptr=ptr, ny=n, t1=t1)
                for v, i, j, k, _ in thin(h, cidx(h, iu), cap).tolist():
                    t, u = Nl[iu[i]], int(us[i])
                    d = [(t, mkdef(int(cu[i]), u, first(ju[i]))), (u, mkdef(k, v, leaf(j)))]
                    if own:
                        d.append((leaf(j), own(j)))
                    jobs[t1].append((t, d, v))

            sl, dl, xl = (lambda j: Sl[j]), (lambda j: int(Dv[j])), (lambda j: Xl[j])
            for t1 in (True, False)[: 1 if budget < 2 else 2]:
                h, _ = g.back(N, None, lim, t1=t1)
                jobs[t1] += [(Nl[i], [], v) for v, i, *_ in h.tolist()]
            if budget >= 2:
                one_step(g.s, nS, True, sl)
                if nX:
                    one_step(g.x, nX, True, xl)
            if budget >= 3:
                U1 = inv_all(N, S, lim)
                one_step(g.s, nS, False, sl)
                one_step(g.d1, nD, True, dl, d1def)
                two_step(U1, sl, g.s, nS, True, sl)
                if nX:
                    one_step(g.x, nX, False, xl)
                    two_step(U1, sl, g.x, nX, True, xl)
                    self._xs(N, Nl, X, Xl, S, Sl, lim, True, jobs, thin, cap)
            if budget >= 4:
                one_step(g.d1, nD, False, dl, d1def)
                two_step(U1, sl, g.s, nS, False, sl)
                two_step(U1, sl, g.d1, nD, True, dl, d1def)
                if nX:
                    two_step(U1, sl, g.x, nX, False, xl)
                    self._xs(N, Nl, X, Xl, S, Sl, lim, False, jobs, thin, cap)
                for q, t in enumerate(Nl):
                    m = U1[1] == q
                    us, ju, cu = U1[0][m], U1[2][m], U1[3][m]
                    w3, i3, j3, c3 = inv_all(us, S, lim)
                    w3, i3, j3, c3 = (x[: Gpu.UCAP] for x in (w3, i3, j3, c3))
                    h, _ = g.back(w3, None, lim, yptr=g.s, ny=nS, t1=True)
                    for v, i, j, k, _ in thin(h, h["t"], cap).tolist():
                        a, u, w = i3[i], int(us[i3[i]]), int(w3[i])
                        jobs[True].append((t, [(t, mkdef(int(cu[a]), u, Sl[ju[a]])), (u, mkdef(int(c3[i]), w, Sl[j3[i]])), (w, mkdef(k, v, Sl[j]))], v))
            out = []
            for t1, L in jobs.items():
                if L:
                    res = resolve([j[2] for j in L], X, t1)
                    for t, d, v in L:
                        for w in res.get(v, ()):
                            e = d + w
                            if e and len(e) <= budget and len({q for q, _ in e}) == len(e):
                                out.append((t, e))
            return out

        # Phase 1: equal-cost rebuilds of every node, from a prefix that never contains its own unit.
        macros = []
        grow(self.starts)
        bs = max(4, len(inner) // cfg.blocks)

        def ties_for(nodes):
            for b in (1, 2, 3, 4):
                L = [v for v in nodes if min(dom[v] + (cfg.up if dom[v] > 1 else 0), 4) == b]
                if L:
                    macros.extend((d, t, (), 0) for t, d in scan(L, b, cfg.tie_cap if b > 1 else 8))
        for lo in range(0, len(inner), bs):
            blk = [u for h in inner[lo:lo + bs] for u in unit[h]]
            if len(Dv):
                ties_for(blk)
            grow(blk)
        ties_for([u for h in term for u in unit[h]])
        self.stats["d1"], self.stats["pool"] = len(Dv), len(S)
        tot = self.eval_macros(st, macros)
        self.raw_tie = min(tot, default=999)
        keep = [(m, t) for m, t in zip(macros, tot) if 0 <= t <= st.total + cfg.up]
        macros, tot = [m for m, _ in keep], [t for _, t in keep]
        self.stats["ties"] += len(macros)
        xorg = {}
        for mi, (d, root, _, _) in enumerate(macros):
            for w, _x in d:
                if w != root and w not in st.values:
                    xorg.setdefault(w, []).append(mi)
        unit_of = {u: h for h in term for u in unit[h]}
        # Phase 2: free hubs against each group of destroyed terminal targets. A group never sees its own units.
        want = [t for t in term if dom[t] >= 2]
        rng.shuffle(want)
        hub_t = defaultdict(set)
        ng = min(cfg.groups, max(1, len(want)))
        for gi in range(ng):
            grp = set(want[gi::ng])
            org = {}
            xs = []
            cost = dict(zip(range(len(macros)), tot))
            for x, L in xorg.items():
                L = [m for m in L if unit_of.get(macros[m][1]) not in grp]
                if L:
                    org[x] = min(L, key=lambda m: (cost[m], rng.random()))
                    xs.append(x)
            xs.sort(key=lambda x: (cost[org[x]] - st.total) * 0.5 + rng.random())
            tails = [u for h in term if h not in grp for u in unit[h]]
            X = np.array((tails + xs)[: cfg.xmax], dtype=U64)
            if not len(X):
                continue
            self.stats["x_total"] += len(X)
            g.clear(True)
            g.put(g.x, X)
            g.insert(g.s, len(S), True)
            g.insert(g.d1, len(Dv), True)
            g.insert(g.x, len(X), True)
            g.pairs(g.x, len(X), g.s, len(S), lim, t1=True)
            for b in (1, 2, 3, 4):
                L = [t for t in grp if min(dom[t] - 1, 4) == b]
                for i in range(0, len(L), 8):
                    for t, d in scan(L[i:i + 8], b, cfg.tie_cap * 4, X):
                        new = {q for q, _ in d}
                        leaves = {q for _, df in d for q in df[1:] if q in org and q not in new}
                        for x in leaves:
                            hub_t[x].add(t)
                        macros.append((d, t, [org[x] for x in leaves], 1))
                        self.stats["hub_hits"] += 1
        self.stats["hub_multi"] += sum(1 for x in hub_t.values() if len(x) > 1)
        return self.walk(st, macros, V)

    def _xs(self, N, Nl, X, Xl, S, Sl, lim, t1, jobs, thin, cap):
        """T = (x op s) op v for every free hub x."""
        h, _ = self.gpu.d2d2(len(X), len(S), N, lim, base=self.gpu.x, t1=t1)
        for v, i, j, k, ti in thin(h, h["t"], cap).tolist():
            t, y, s = Nl[ti], Xl[i], Sl[j]
            op, sw = FWD_DEF[k >> 4]
            x = eval_op(op, *((s, y) if sw else (y, s)), lim)
            jobs[t1].append((t, [(t, mkdef(k & 15, v, x)), (x, (op, s, y) if sw else (op, y, s))], v))

    def flatten(self, st, macros):
        idx = {v: i for i, v in enumerate(self.starts)}
        vals = list(self.starts)
        DN, DA, DB, DD, dmap = [], [], [], [], {}

        def node(v):
            i = idx.get(v)
            if i is None:
                i = idx[v] = len(vals)
                vals.append(v)
            return i

        def dref(v, df):
            i = dmap.get((v, df))
            if i is None:
                i = dmap[v, df] = len(DN)
                DN.append(node(v)); DA.append(node(df[1])); DB.append(node(df[2])); DD.append(df)
            return i

        first = {v: dref(v, st.defs[v]) for v in st.order}
        moff, mdef = [0], []
        for d, root, org, _hit in macros:
            for dd, rr in [(d, root)] + [(macros[m][0], macros[m][1]) for m in org]:
                for v, df in dd:
                    i = dref(v, df)
                    first.setdefault(v, i)
                    mdef.append(i | (1 << 31 if v == rr else 0))
            moff.append(len(mdef))
        init = np.full(len(vals), -1, np.int32)
        for v, i in first.items():
            init[idx[v]] = i
        assert (init[len(self.starts):] >= 0).all()
        a32 = lambda x: np.array(x, dtype=np.int32)
        return vals, idx, DD, a32(DN), a32(DA), a32(DB), init, a32([idx[t] for t in self.targets]), a32(moff), np.array(mdef, dtype=np.uint32)

    def eval_macros(self, st, macros):
        if not macros:
            return []
        vals, _, _, DN, DA, DB, init, tg, mo, md = self.flatten(st, macros)
        out = np.zeros(len(macros), np.int32)
        LIB.egx_eval(len(vals), len(self.starts), PTR(DN), PTR(DA), PTR(DB), PTR(init), PTR(tg), len(tg), len(macros), PTR(mo), PTR(md), PTR(out))
        return out.tolist()

    def walk(self, st, macros, V):
        cfg = self.cfg
        vals, idx, DD, DNa, DAa, DBa, init, tga, mo, md = self.flatten(st, macros)
        M, cap = len(vals), 64
        mh = np.array([m[3] for m in macros], dtype=np.uint8)
        keys = np.full(M, -1.0, np.float32)
        for i, v in enumerate(st.order):
            keys[idx[v]] = i
        ot, op, oc, oo = np.zeros(cap, np.int32), np.zeros(cap, np.int32), np.zeros((cap, M), np.int32), np.zeros((cap, M), np.int32)
        sts = np.zeros(8, np.int64)
        n = LIB.egx_walk(M, len(self.starts), PTR(DNa), PTR(DAa), PTR(DBa), PTR(init), PTR(tga), len(tga), PTR(keys), self.puz.registers,
                         len(macros), PTR(mo), PTR(md), PTR(mh), cfg.steps, cfg.slack, self.best.total, self.puz.registers + cfg.extra_regs, C.c_uint64(self.rng.getrandbits(63)), cfg.sched_iters * 8,
                         cfg.sched_iters // 3, C.c_double(cfg.up_prob), cap, PTR(ot), PTR(op), PTR(oc), PTR(oo), PTR(sts))
        if n < 0:
            raise RuntimeError("cyclic parent")
        self.fail_raw = min(self.fail_raw, int(sts[0]) or 999)
        for i, k in enumerate(("raw", "nsched", "nfail", "imp_raw", "imp_fail", "fpk", "acc", "evals")):
            if k not in ("raw", "fpk"):
                self.stats[k] += int(sts[i])
        out = []
        for s in range(n):
            order, defs = [], {}
            for x in oo[s]:
                if x < 0:
                    break
                order.append(vals[x])
                defs[vals[x]] = DD[oc[s][x]]
            out.append(State(defs, order, int(op[s])))
        return out, int(sts[0]), M, len(macros), int(sts[6])

    def program(self, st):
        ns = len(self.puz.starting_values)
        nodes = [DagNode(v, None, -1, -1) for v in self.puz.starting_values]
        pos = {}
        for i, v in enumerate(self.puz.starting_values):
            pos.setdefault(v, i)
        for v in st.order:
            op, a, b = st.defs[v]
            pos[v] = len(nodes)
            nodes.append(DagNode(v, op, pos[a], pos[b]))
        return emit_program(nodes, ns, list(range(ns, len(nodes))), self.puz.registers)

    def jac(self, a, b):
        x, y = a.values - self.tset, b.values - self.tset
        return len(x & y) / max(1, len(x | y))

    def absorb(self, new, V):
        win = False
        for s in sorted(new, key=lambda s: s.total):
            if s.total < self.best.total:
                prog = self.program(s)
                res = V.verify_program(self.puz, prog) if prog else None
                if res is None or not res.valid or res.length != s.total or res.peak_live_regs > self.puz.registers:
                    self.stats["verify_fail"] += 1
                    continue
                self.best, self.best_prog, win = s, prog, True
                s.vpeak = res.peak_live_regs
            if s.total > self.best.total + self.cfg.slack:
                continue
            inner = s.values - self.tset
            near, nj = None, 0.0
            for m in self.archive:
                mi = m.values - self.tset
                j = len(inner & mi) / max(1, len(inner | mi))
                if j > nj:
                    near, nj = m, j
            if nj >= 0.75:
                if s.total < near.total or (s.total == near.total and nj < 1 and self.rng.random() < 0.35):
                    self.archive[self.archive.index(near)] = s
                    self.stats["drift"] += 1
            else:
                self.archive.append(s)
                self.stats["novel"] += 1
        self.archive = [m for m in self.archive if m.total <= self.best.total + self.cfg.slack]
        if self.best not in self.archive:
            self.archive.append(self.best)
        self.archive.sort(key=lambda m: (m.total, self.rng.random()))
        del self.archive[16:]
        return win

    def run(self, seconds, V):
        t0 = time.monotonic()
        it = 0
        while time.monotonic() - t0 < seconds:
            it += 1
            st = min(self.rng.sample(self.archive, min(3, len(self.archive))), key=lambda m: m.total + 0.3 * m.visits)
            if self.walker is not None and self.age < self.cfg.patience:
                st = self.walker
            else:
                self.age = 0
            self.age += 1
            st.visits += 1
            if self.rng.random() >= self.cfg.cluster_p:
                t1 = time.monotonic()
                try:
                    new, raw, M, nmac, acc = self.mass(st, V)
                except (RuntimeError, TimeoutError) as e:
                    if "guard" not in str(e) and "hard cap" not in str(e):
                        raise
                    self.gpu.recover(e)
                    continue
                old = self.best.total
                win = self.absorb(new, V)
                self.stats["mass"] += 1
                if win:
                    self.walker, self.age = self.best, 0
                elif new:
                    self.walker = new[-1]
                wj = self.jac(self.walker or st, self.best)
                self.stats["min_jaccard"] = min(self.stats["min_jaccard"] or 1.0, wj)
                if self.cfg.verbose or win:
                    print(f"  {self.pid} it{it} mass base={st.total} |S|={int(self.stats['pool'])} ties={int(self.stats['ties'])} hubhits={int(self.stats['hub_hits'])} "
                          f"multi={int(self.stats['hub_multi'])} raw={raw} acc={acc} M={M} macros={nmac} arch={[m.total for m in self.archive]} "
                          f"walker={(self.walker or st).total}/{(self.walker or st).peak} J={wj:.2f} {time.monotonic()-t1:.1f}s" + (f"  WIN {old}->{self.best.total}" if win else ""), flush=True)
                continue
            k = self.rng.choice(self.cfg.ks)
            hub_vals, grp = [], None
            t1 = time.monotonic()
            try:
                if self.rng.random() < self.cfg.group_p and (grp := HG.ruin_hubs(self, st, self.cfg.kmax)):
                    tg, cone, desc, removed = grp
                    chains, rep = HG.plan(self, st, tg, cone, desc, inv_all, make_d1, LIB, PTR, C)
                    self.hub_chain = chains
                    hub_vals = [c[0][0] for c in chains]
                    self.stats["group_moves"] += 1
                    self.stats["group_removed_hubs"] += len(removed)
                    self.stats["group_coupled"] += rep.get("coupled", 0)
                    self.stats["group_hubs_added"] += len(chains)
                    self.last_rep = rep
                else:
                    tg, cone, desc = self.ruin(st, min(k, len(self.targets)))
                sols, ps = self.solve_targets(st, tg, cone, desc, t1 + self.cfg.cluster_s, hub_vals)
            except (RuntimeError, TimeoutError) as e:
                if "guard" not in str(e) and "hard cap" not in str(e):
                    raise
                self.gpu.recover(e)
                continue
            t2 = time.monotonic()
            new, mins, raw, M = self.extract(st, sols, ps, 0)
            self.hub_chain = []
            hv = set(hub_vals)
            used = [len(hv & s.values) for s in new]
            if hv:
                self.stats["hub_multi"] += sum(1 for u in used if u >= 2)
                self.stats["group_states_with_hub"] += sum(1 for u in used if u >= 1)
            old = self.best.total
            win = self.absorb(new, V)
            if new and grp and self.cfg.group_walk:
                self.walker = min(new, key=lambda s: (s.total - 0.5 * (len(hv & s.values) >= 2), self.rng.random()))
            t3 = time.monotonic()
            if self.cfg.verbose or win:
                print(f"  {self.pid} it{it} base={st.total} k={len(tg)} cone={len(cone)} |S|={len(ps)} sols={len(sols)} "
                      f"mins={[mins.get(t, 9) for t in tg]} raw={raw} feas={[s.total for s in new][:6]} M={M} "
                      f"hubs_used={sorted(used, reverse=True)[:4] if hv else '-'} grp={getattr(self, 'last_rep', {}) if grp else '-'} "
                      f"arch={len(self.archive)} gpu={t2-t1:.1f}s cpu={t3-t2:.1f}s" + (f"  WIN {old}->{self.best.total}" if win else ""), flush=True)
        self.stats["iters"] = it
        self.stats["wall"] = time.monotonic() - t0


def load_rows(path, ids):
    csv.field_size_limit(1 << 24)
    with open(path, newline="") as f:
        return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f) if r["id"] in ids}


def config(ap=None):
    ap = ap or argparse.ArgumentParser()
    ap.add_argument("--ks", type=lambda s: [int(x) for x in s.split(",")], default=[3, 4, 5, 6, 8])
    ap.add_argument("--cluster-s", type=float, default=5.0)
    ap.add_argument("--evals", type=float, default=6e5)
    ap.add_argument("--temp", type=float, default=0.45)
    ap.add_argument("--slack", type=int, default=4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--up", type=int, default=2)
    ap.add_argument("--extra-regs", type=int, default=4)
    ap.add_argument("--sched-iters", type=int, default=800)
    ap.add_argument("--hit-cap", type=int, default=3000)
    ap.add_argument("--hub-cap", type=int, default=6000)
    ap.add_argument("--per-target", type=int, default=400)
    ap.add_argument("--cluster-p", type=float, default=0.15, help="share of iterations using the deep 5-op cluster rebuild")
    ap.add_argument("--group-p", type=float, default=0.0, help="share of cluster iterations using the coupled hub-group move")
    ap.add_argument("--groups-take", type=int, default=4)
    ap.add_argument("--kmax", type=int, default=16)
    ap.add_argument("--group-walk", type=int, default=1)
    ap.add_argument("--tie-cap", type=int, default=40)
    ap.add_argument("--xmax", type=int, default=3000)
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--up-prob", type=float, default=0.12)
    ap.add_argument("--verbose", action="store_true")
    return ap


def main():
    ap = config()
    ap.add_argument("--isolated", action="store_true", help="fail if any other data file is opened")
    ap.add_argument("--init-csv", required=True)
    ap.add_argument("--puzzles", default=str(REPO / "data/puzzles.csv"))
    ap.add_argument("--ids", required=True)
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    cfg = ap.parse_args()
    wd = cfg.workdir.resolve()
    install_firewall(cfg.isolated, wd, (cfg.puzzles, cfg.init_csv))
    ids = cfg.ids.split(",")
    V = load_verifier()
    P = V.load_puzzles(cfg.puzzles)
    parents = load_rows(cfg.init_csv, set(ids))
    prior = wd / "wins.jsonl"
    if prior.exists():
        for line in prior.read_text().splitlines():
            r = json.loads(line)
            if r["id"] in parents and r["length"] < len(parents[r["id"]]):
                parents[r["id"]] = r["program"]
    gpu = Gpu()
    out = open(wd / f"{cfg.tag}.jsonl", "a")
    t0 = time.monotonic()
    try:
        for pid in ids:
            run = PuzzleRun(pid, P[pid], parents[pid], gpu, random.Random(f"{cfg.seed}:{pid}"), None, cfg)
            run.run(cfg.seconds, V)
            res = V.verify_program(P[pid], run.best_prog)
            assert res.valid and res.peak_live_regs <= P[pid].registers
            rec = {"id": pid, "parent": run.parent_len, "length": res.length, "delta": res.length - run.parent_len,
                   "peak": res.peak_live_regs, "raw_best": run.fail_raw, "archive": len(run.archive),
                   "stats": {k: round(v, 3) for k, v in run.stats.items()}, "seed": cfg.seed}
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n"); out.flush()
            if rec["delta"] < 0:
                with open(prior, "a") as f:
                    f.write(json.dumps({"id": pid, "length": res.length, "parent": run.parent_len, "peak": res.peak_live_regs, "program": run.best_prog,
                                        "seed": cfg.seed, "tag": cfg.tag}) + "\n")
    finally:
        gpu.close()
        t = dict(gpu.totals)
        t["wall_s"], t["restarts"] = time.monotonic() - t0, gpu.restarts
        t["wall_duty_pct"] = 100 * t.get("busy_s", 0) / t["wall_s"]
        rec = {"tag": cfg.tag, "gpu": {k: round(v, 3) for k, v in t.items()}, "opened": sorted(OPENED)}
        print(json.dumps(rec), flush=True)
        with open(wd / "telemetry.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
