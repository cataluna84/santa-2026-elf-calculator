"""Coupled hub-group move: remove a connected hub cluster, vote for shared hubs, score groups jointly.

d(T|V)  = fewest new ops for T from the survivors V (exact to 3, else 5)
gain(G) = sum_T [d(T|V) - d(T|V+G)] - cost(G|V)
Votes for H come from T = H op s and T = (H op s) op s' with s, s' in V, and from T = H op e with e one op from V.
Coupling: T = Ha op Hb for two hubs, and Hb = Ha op s (Hb costs one op once Ha exists).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

U64 = np.uint64
BIG = 9


def ruin_hubs(run, st, kmax):
    """Pick 8-14 connected reused values (each feeding >= 3 targets) and every value that only feeds their targets."""
    idx = {t: i for i, t in enumerate(run.targets)}
    reach = defaultdict(int)
    for v in reversed(st.order):
        if v in idx:
            reach[v] |= 1 << idx[v]
        for q in set(st.defs[v][1:]):
            reach[q] |= reach[v]
    rng = run.rng
    hubs = [v for v in st.order if v not in run.tset and 3 <= reach[v].bit_count() <= kmax]
    if not hubs:
        return None
    want = rng.randint(8, 14)
    seed = rng.choice(hubs)
    G, R = [seed], reach[seed]
    while len(G) < want:
        cand = [h for h in hubs if h not in G and reach[h] & R and (R | reach[h]).bit_count() <= kmax]
        if not cand:
            break
        # Prefer hubs whose targets are already destroyed, so the cluster stays tight.
        h = max(cand, key=lambda h: ((reach[h] & R).bit_count() - 0.5 * (reach[h] & ~R).bit_count() + rng.random() * 1.5))
        G.append(h)
        R |= reach[h]
    tg = [t for t in run.targets if R >> idx[t] & 1]
    cone = {v for v in st.order if reach[v] & ~R == 0}
    desc = set(tg)
    for v in st.order:
        if v not in desc and (st.defs[v][1] in desc or st.defs[v][2] in desc):
            desc.add(v)
    return tg, cone, desc, [h for h in G if h in cone]


def plan(run, st, tg, cone, desc, inv_all, make_d1, lib, PTR, C, beam=48, depth=4, top=700, deep3=150000):
    """Returns (hub chains to add to the pool, report). A chain is a list of (value, def) from survivors."""
    g, lim = run.gpu, run.lim
    pool = run.starts + [v for v in st.order if v not in cone and v not in desc]
    S = np.array(sorted(pool), dtype=U64)
    D1, di, dj, do = make_d1(S, lim)
    D1, di, dj, do = (x[: g.YCAP] for x in (D1, di, dj, do))
    g.build(S, D1, lim)
    Sl = S.tolist()
    T = np.array(tg, dtype=U64)
    k = len(tg)
    nprng = np.random.default_rng(run.rng.getrandbits(32))

    # d(T|V): 1 if one op from V, 2 if in the D2 table, 3 if one op from it, else 5.
    d0 = np.full(k, 5, np.int32)
    d0[np.isin(T, D1)] = 1
    h, _ = g.back(T, None, lim)
    for i in np.unique(h["i"]) if len(h) else []:
        d0[i] = min(d0[i], 2)
    h, _ = g.back(T, None, lim, yptr=g.s, ny=len(S))
    for i in np.unique(h["i"]) if len(h) else []:
        d0[i] = min(d0[i], 3)

    # Votes: (H, target, ops from H to target).
    Hs, ts, cs = [], [], []
    for ti, t in enumerate(tg):
        Tt = T[ti:ti + 1]
        u1 = inv_all(Tt, S, lim)[0]
        u2 = inv_all(u1, S, lim)[0]
        ud = inv_all(Tt, D1, lim)[0]
        for arr, c in ((u1, 1), (u2, 2), (ud, 2)):
            Hs.append(arr); ts.append(np.full(len(arr), ti, np.int32)); cs.append(np.full(len(arr), c, np.int8))
        # Depth-3 vote on the GPU: H in the two-op table with T = ((H op s) op s') op s''.
        if deep3:
            q = u2 if len(u2) <= deep3 else u2[np.sort(nprng.choice(len(u2), deep3, replace=False))]
            hh, _ = g.back(q, None, lim, yptr=g.s, ny=len(S))
            if len(hh):
                v3 = np.unique(hh["v"])
                Hs.append(v3); ts.append(np.full(len(v3), ti, np.int32)); cs.append(np.full(len(v3), 3, np.int8))
    H, t_, c_ = np.concatenate(Hs), np.concatenate(ts), np.concatenate(cs)
    ok = (H > 1) & ~np.isin(H, S) & ~np.isin(H, T)
    H, t_, c_ = H[ok], t_[ok], c_[ok]
    o = np.lexsort((c_, t_, H))
    H, t_, c_ = H[o], t_[o], c_[o]
    first = np.ones(len(H), bool)
    first[1:] = (H[1:] != H[:-1]) | (t_[1:] != t_[:-1])
    H, t_, c_ = H[first], t_[first], c_[first]
    uh, start, cnt = np.unique(H, return_index=True, return_counts=True)
    multi = cnt >= 2
    rep = {"votes": int(len(H)), "multi_voted": int(multi.sum()), "d0": d0.tolist()}
    if not multi.any():
        return [], rep
    keep = np.repeat(multi, cnt)
    H, t_, c_ = H[keep], t_[keep], c_[keep]
    uh, start, cnt = np.unique(H, return_index=True, return_counts=True)
    # GPU table lookup for the cost of building each hub from V (1: one op, 2: two ops; others dropped).
    ch = np.full(len(uh), BIG, np.int32)
    for lo in range(0, len(uh), g.UCAP):
        part = uh[lo:lo + g.UCAP]
        hh, _ = g.back(part, None, lim)
        if len(hh):
            ch[lo + np.unique(hh["i"])] = 2
    ch[np.isin(uh, D1)] = 1
    sav = np.maximum(0, d0[t_] - c_).astype(np.int32)
    gain = np.add.reduceat(sav, start) - np.minimum(ch, 3)
    order = np.argsort(-gain - (ch < BIG) * 0.5)[:top * 3]
    rep["best_single_gain"] = int(gain[order[0]])
    # Candidate set: cheapest-to-build high-gain hubs plus hubs voted by many targets.
    sel = [i for i in order if ch[i] < BIG][:top]
    X = uh[sel]
    cx = ch[sel]
    nX = len(X)
    CM = np.full((nX, k), BIG, np.int32)
    pos = {int(v): q for q, v in enumerate(X.tolist())}
    for q, i in enumerate(sel):
        a, b = start[i], start[i] + cnt[i]
        CM[q, t_[a:b]] = c_[a:b]
    # Coupling 1: T = Xa op Xb.
    pair = defaultdict(list)
    u, iu, ju, _ = inv_all(T, X, lim)
    m = np.isin(u, X)
    for t_i, a, ub in zip(iu[m].tolist(), ju[m].tolist(), u[m].tolist()):
        b = pos[int(ub)]
        if a != b:
            pair[min(a, b), max(a, b)].append(t_i)
    # Coupling 2: Xb one op from Xa with a survivor operand. Chained hubs may come from outside X.
    w, iw, jw, cw = inv_all(X, S, lim)   # X[iw] = w op S[jw]  =>  w is a parent of X[iw]
    m = np.isin(w, X)
    chain = defaultdict(set)
    for b, wa in zip(iw[m].tolist(), w[m].tolist()):
        a = pos[int(wa)]
        if a != b:
            chain[b].add(a)
    rep["pairs"], rep["chains"] = len(pair), sum(len(x) for x in chain.values())

    def score(G):
        cur = d0.copy()
        for a in G:
            np.minimum(cur, CM[a], out=cur)
        Gs = sorted(G)
        for i, a in enumerate(Gs):
            for b in Gs[i + 1:]:
                for t_i in pair.get((a, b), ()):
                    cur[t_i] = min(cur[t_i], 1)
        built = 0
        for a in G:
            built += 1 if chain[a] & set(G) else int(cx[a])
        return int(cur.sum()) + built

    base = int(d0.sum())
    states = {(): base}
    best_by_size = {}
    singles = np.argsort(np.maximum(0, d0[None, :] - CM).sum(1) - cx)[::-1][:200].tolist()
    frontier = [()]
    for _ in range(depth):
        nxt = {}
        for G in frontier:
            cand = set(singles[:120])
            for a in G:
                cand |= chain[a] | {b for b in range(nX) if a in chain[b]}
                cand |= {b for (x, y) in pair if a in (x, y) for b in (x, y)}
            for b in cand:
                if b in G:
                    continue
                G2 = tuple(sorted(G + (b,)))
                if G2 not in nxt:
                    nxt[G2] = score(G2)
        if not nxt:
            break
        frontier = sorted(nxt, key=nxt.get)[:beam]
        for G2 in frontier[:8]:
            best_by_size.setdefault(len(G2), []).append((nxt[G2], G2))
        states.update({G2: nxt[G2] for G2 in frontier})
    groups = sorted(((s, G) for G, s in states.items() if len(G) >= 2), key=lambda x: x[0])
    rep["base_est"], rep["best_group"] = base, (groups[0][0] if groups else None)
    rep["coupled"] = sum(1 for s, G in groups[:8] if any((a, b) in pair for a in G for b in G) or any(chain[a] & set(G) for a in G))

    # Chains for the hubs of the best few groups.
    D1o = np.argsort(D1)
    D1s = D1[D1o]

    def d1def(v):
        q = D1o[np.searchsorted(D1s, U64(v))]
        return ("+-*/"[int(do[q])], Sl[int(di[q])], Sl[int(dj[q])])

    def build(v):
        if cx[pos[v]] == 1:
            return [(v, d1def(v))]
        arr = np.array([v], dtype=U64)
        o = [np.zeros(4, np.int32) for _ in range(4)]
        n = lib.resolve_d2(PTR(arr), 1, PTR(S), len(S), PTR(D1), len(D1), C.c_uint64(lim), 4, *[PTR(x) for x in o], 4)
        if n <= 0:
            return None
        _, b, c, dcode = (x[0] for x in o)
        y = int(D1[b])
        from gpu_cone_hub_lns import mkdef
        return [(v, mkdef(int(dcode), y, Sl[c])), (y, d1def(y))]

    out, used = [], set()
    Xl = X.tolist()
    for s, G in groups[: max(1, run.cfg.groups_take)]:
        for a in G:
            v = int(Xl[a])
            if v in used:
                continue
            ch_ = None
            for p in chain[a] & set(G):
                # Hub a is one op from hub p: a = p op s.
                pv = int(Xl[p])
                for code in range(6):
                    for s_ in Sl:
                        from gpu_cone_hub_lns import mkdef, eval_op
                        op, a_, b_ = mkdef(code, pv, s_)
                        if eval_op(op, a_, b_, lim) == v:
                            ch_ = [(v, (op, a_, b_))]
                            break
                    if ch_:
                        break
                if ch_:
                    break
            ch_ = ch_ or build(v)
            if ch_:
                out.append(ch_)
                used.add(v)
    rep["hubs_added"] = len(out)
    return out, rep
