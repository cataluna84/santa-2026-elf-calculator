"""GPU check: a synthetic program with +6 ops of unshared chains must return to its original length."""
import random, time
import gpu_cone_hub_lns as G


def synth(seed, bits=44, nt=14, inner=26):
    rng = random.Random(seed)
    lim = 1 << (bits + 1)
    while True:
        starts = sorted(rng.sample(range(300, 2000), 4))
        vals, prog = list(starts), []
        tg = []
        while len(tg) < nt:
            a, b = rng.sample(range(len(vals)), 2)
            op = rng.choice("+-**")
            v = G.eval_op(op, vals[a], vals[b], lim)
            if v is None or v in vals or v < 3:
                continue
            prog.append((op, vals[a], vals[b], v))
            vals.append(v)
            if len(prog) > inner and v.bit_length() >= bits - 6:
                tg.append(v)
            if len(prog) > 200:
                break
        if len(tg) == nt:
            return starts, prog, tg, lim, rng


def corrupt(prog, tg, lim, rng, n=3):
    """Replace T = x+y by ((x+s)+y)-s for n targets with distinct s: +2 private ops each."""
    out, done, vals = [], 0, []
    have = {v for *_, v in prog}
    small = [v for *_, v in prog if v < 1 << 20]
    for op, a, b, v in prog:
        if v in tg and op in "+-" and done < n:
            s = small[(done * 7 + 3) % max(1, len(vals and small))]
            p = a + s
            q = p + b if op == "+" else p - b
            if p <= lim and 0 < q <= lim and p not in have and q not in have and s in vals:
                out += [("+", a, s, p), (op, p, b, q), ("-", q, s, v)]
                have |= {p, q}
                vals += [p, q, v]
                done += 1
                continue
        out.append((op, a, b, v))
        vals.append(v)
    return out, done


def main():
    seed = 0
    while True:
        starts, prog, tg, lim, rng = synth(seed)
        need, st, d = set(), list(tg), {v: (o, a, b) for o, a, b, v in prog}
        while st:
            v = st.pop()
            if v in need or v in starts:
                continue
            need.add(v); st += d[v][1:]
        prog = [p for p in prog if p[3] in need]
        bad, n = corrupt(prog, tg, lim, rng)
        if n == 3:
            break
        seed += 1
    regs = {v: i for i, v in enumerate(starts)}
    inst = []
    for op, a, b, v in bad:
        regs[v] = len(regs)
        inst.append([op, regs[a], regs[b], regs[v]])
    V = G.load_verifier()
    P = V.Puzzle("synthetic", tuple(starts), tuple(tg), lim, 48)
    cfg = G.config().parse_args(["--verbose", "--cluster-s", "2", "--evals", "2e5", "--ks", "4,6"])
    gpu = G.Gpu()
    try:
        t0 = time.monotonic()
        run = G.PuzzleRun("synthetic", P, inst, gpu, random.Random(5), None, cfg)
        assert run.best.total == len(prog) + 6, (run.best.total, len(prog))
        while run.best.total > len(prog) and time.monotonic() - t0 < 5:
            run.run(0.01, V)
        dt = time.monotonic() - t0
        r = V.verify_program(P, run.best_prog)
        print(f"seed={seed} original={len(prog)} corrupted={len(prog)+6} rebuilt={r.length} valid={r.valid} peak={r.peak_live_regs} time={dt:.2f}s")
        assert r.valid and r.length <= len(prog) and dt < 5
        print("PASS", gpu.d.stats())
    finally:
        gpu.close()


if __name__ == "__main__":
    main()
