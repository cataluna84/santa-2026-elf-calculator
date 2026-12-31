import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import resource
import time

from driver import BASE, CLOCK, Driver, Input, N

repo = BASE.parents[1]
sys.path.insert(0, str(repo))
from src.verifier import Puzzle, load_puzzles, serialize_program, verify_program

out, puzzles, parent, lineage = map(Path, sys.argv[1:5])
hard = float(sys.argv[5])
panel = '0993 0580 0992 0400 0442 0581 0748 0840'.split()
pins = {
    repo/'src/verifier.py': '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106',
    puzzles: 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
    parent: '6d14c6e08bb05d4e55b17a354ad843f35a86c3babd7b8c51b527b90ea3dc44d0',
    lineage: 'abf16c9590ac690744ef6f900b33a45d8c4df3d4bb10d4fd38465e38da2d252f'
}
GATE = {
    '0993': (4, '084fa4c319ef308bdbb5cf379909c5113569df33f340bb1bd3a2f4de7b115d2c'),
    '0580': (6, 'ee6dd5b4c5cb47b7a35e43212ef9818bc1c3cc64413ac6ad74650a1e876ae1e4'),
    '0992': (8, '7913dbae10b718feb6d8d40c744798cdfd1767ed42bb388fac93a509903695b1'),
    '0400': (3, 'a6755545fd36db9397a9ebce2ea16f4b602eb72c3d523d72046e810556808068'),
    '0442': (1, '46ebc685dca261e6553a8d350dd4aa4b394575902e0867c8fe0cf5c96528793c'),
    '0581': (2, '9cacf79c4e6029569b3f43ee58459681ae3b1bbdfa930a07ccdcaed1643f00da'),
    '0748': (2, 'b3e6b9b5dc4fbf0ff0442241562e20a118d93fced74648d3cc0682f89cedff50'),
    '0840': (6, '08d96801b3cc030e93ca933ac772d7f7492b280adb6b522f30f04c066fe66270'),
}
ops = '+--*//'
digest = lambda b: hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True, timeout=4).strip()


def check():
    assert __debug__ and os.nice(0) >= 15 and len(os.sched_getaffinity(0)) == 1
    assert all(os.environ[k] == '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
    assert git('merge-base', 'HEAD', 'aa62343f88931a3afb774a555b6b51c40c91f380') == 'aa62343f88931a3afb774a555b6b51c40c91f380'
    assert not git('diff', 'HEAD', '--name-only', '--', '.', ':(exclude)kaggle_ops/target_closure/')
    assert all(digest(p.read_bytes()) == h for p, h in pins.items())
    return {p.name: digest(p.read_bytes()) for p in BASE.iterdir() if p.is_file()}


def save(name, data):
    with (out/name).open('x') as f:
        json.dump(data, f, indent=2)


def read(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(row['id'] for row in rows)) == 1000
    return {row['id']: row for row in rows}


def number(op, a, b):
    if op == '/':
        assert a % b == 0
        return a//b
    return {'+': a+b, '-': a-b, '*': a*b}[op]


def stage(p, prog):
    vr = verify_program(p, prog)
    assert vr.valid and vr.length == len(prog) and p.registers == 48 and not vr.dead_non_target_ops
    assert p.value_limit < 1 << 63
    d = Input()
    d.lim, d.s = p.value_limit, len(p.starting_values)
    d.n = d.s+len(prog)
    assert 0 < d.s < d.n <= N
    regs = dict(enumerate(range(d.s)))
    vals = list(p.starting_values)
    for i, (op, a, b, dest) in enumerate(prog, d.s):
        d.a[i], d.b[i], d.op[i] = regs[a], regs[b], ops.index(op)
        vals.append(number(op, vals[regs[a]], vals[regs[b]]))
        regs[dest] = i
    assert len(set(vals)) == len(vals)
    for i, val in enumerate(vals):
        d.v[i] = val
        d.target[i] = int(val in p.targets)
    return d, vr


def computed(d, recipe):
    a, b, op = recipe//6//d.n, recipe//6%d.n, recipe%6
    if op in (2, 5):
        a, b = b, a
    return number(ops[op], d.v[a], d.v[b])


def audit(p, d, block, parent_sha):
    items, checked, sites = [], [], set()
    for pos in range(0, len(block), 4):
        records = block[pos:pos+4]
        a, b, old_a, old_b = records
        assert a.site not in sites
        sites.add(a.site)
        h = a.site//2
        deleted = (d.a[h], d.b[h])[a.site % 2]
        assert d.s <= deleted < h and not d.target[h] and not d.target[deleted]
        assert [i for i in range(d.s, d.n) if deleted in (d.a[i], d.b[i])] == [h]
        readers = {i for i in range(d.s, d.n) if h in (d.a[i], d.b[i])}
        assert len(readers) == a.readers >= 2
        first, later = a.edge//6//d.n, a.edge//6%d.n
        assert first in readers and later in readers and first < later
        assert first not in (d.a[later], d.b[later])
        j, k = a.gen//6//d.n, a.gen//6%d.n
        assert max(j, k) < h and deleted not in (j, k)
        z = computed(d, a.gen)
        assert 0 < z <= d.lim and z not in d.v[:d.n]
        left, right = z, d.v[first]
        if a.edge%6 in (2, 5):
            left, right = right, left
        assert number(ops[a.edge%6], left, right) == d.v[later]
        key = digest(f'{parent_sha}:{a.site}:{a.edge}:{a.gen}'.encode())
        row = dict(key=key, readers=a.readers, target_readers=sum(d.target[i] for i in readers))
        for x, y in ((a, b), (old_a, old_b)):
            assert (x.missing, x.blocked, x.optional, x.reached) == (y.missing, y.blocked, y.optional, y.reached)
        assert a.missing <= old_a.missing and a.blocked <= old_a.blocked and a.reached > old_a.reached
        for idx, proof in enumerate(records):
            assert (proof.site, proof.gen, proof.edge) == (a.site, a.gen, a.edge)
            assert proof.mode == idx//2 and proof.arm == idx%2
            assert (proof.zdepth < 0 if proof.mode else proof.zdepth >= 1)
            assert 0 <= proof.optional <= proof.blocked <= a.readers
            assert 0 <= proof.missing_raw <= proof.missing and 0 <= proof.blocked_raw <= proof.blocked
            assert proof.obligations == int(not proof.missing and (proof.arm or not proof.blocked))
            assert not proof.fit or proof.obligations
            label = ('A', 'B', 'old_A', 'old_B')[idx]
            row[label] = {k: getattr(proof, k) for k in
                          'reached maxlevel missing blocked optional missing_raw blocked_raw obligations size uses fit zdepth'.split()}
            if not proof.fit:
                continue
            assert proof.size <= d.n-d.s-2+proof.uses and not (proof.mode and proof.uses)
            live = dict(enumerate(p.starting_values))
            made = set(p.starting_values)
            program = []
            for op, u, v, dest in proof.steps[:proof.size]:
                assert 0 <= op < 6 and 0 <= dest < p.registers
                if op in (2, 5):
                    u, v = v, u
                outval = number(ops[op], live[u], live[v])
                assert outval not in made and outval not in (d.v[deleted], d.v[h])
                assert outval in d.v[:d.n] or (not proof.mode and outval == z)
                program.append([ops[op], u, v, dest])
                live[dest] = outval
                made.add(outval)
            assert set(p.targets) <= made and proof.uses == int(z in made)
            assert proof.arm or all(d.v[v] in made for v in readers)
            result = verify_program(p, program)
            assert result.valid and result.length == proof.size and result.peak_live_regs <= 48
            assert result.targets_total == result.targets_covered
            checked.append((program, dict(arm=label, key=key, length=result.length, uses_z=bool(proof.uses),
                                          peak=result.peak_live_regs, sha256=digest(serialize_program(program).encode()))))
        items.append(row)
    return items, checked


CASES = ('all_readers', 'target_only', 'missing_target', 'cycle', 'old_bypass')


def fixture(name):
    starts = [2, 3, 13, 35, 112]
    targets = [42, 28]
    if name == 'old_bypass':
        starts.append(7)
    if name in ('target_only', 'missing_target'):
        starts.append(764)
    n = len(starts)
    old = [['+', 1, 2, n], ['-', n, 0, n+1],
           ['*', n+1, 1, n+2], ['*', n+1, 0, n+3]]
    if name in ('target_only', 'missing_target', 'cycle'):
        old.append(['+', n+1, 2, n+4])
        if name == 'cycle':
            old.append(['+', n+4, 4, n+5])
            targets.append(139)
        else:
            old.append(['*', n+4, n+4, n+5])
            targets.append(729)
            if name == 'missing_target':
                targets.append(27)
    return Puzzle(name, tuple(starts), tuple(targets), 1000), old


def controls(dev):
    for name in CASES:
        p, prog = fixture(name)
        data, _ = stage(p, prog)
        prior, block = dev.trial(data)
        items, checked = audit(p, data, block, digest(serialize_program(prog).encode()))
        rec = dict(control=name, prior=prior, rows=items, proofs=[meta for _, meta in checked])
        save(name+'.json', rec)
        assert len(items) == 1 and computed(data, block[0].gen) == 70
        a, b, old_a, old_b = block
        if name == 'all_readers':
            assert a.fit and b.fit and a.size == b.size == 3 and b.uses and not old_b.obligations
        if name == 'target_only':
            assert b.fit and b.size == 4 and not a.obligations and a.optional == 1
            assert b.uses and not old_b.obligations
        if name == 'missing_target':
            assert not checked and b.missing == 1
        if name == 'cycle':
            assert not checked and b.missing == b.missing_raw == b.blocked == b.blocked_raw == 1
        if name == 'old_bypass':
            assert old_a.fit and old_b.fit and not old_b.uses and old_b.size == 2
        print('control passed', name, len(checked))


def host():
    r = resource.getrusage(resource.RUSAGE_SELF)
    sub = resource.getrusage(resource.RUSAGE_CHILDREN)
    save('host.json', dict(user_s=r.ru_utime, system_s=r.ru_stime, max_rss_KiB=r.ru_maxrss,
                           child_user_s=sub.ru_utime, child_system_s=sub.ru_stime,
                           child_max_rss_KiB=sub.ru_maxrss, nice=os.nice(0),
                           affinity_cpus=len(os.sched_getaffinity(0))))


def confirm(selected, rows, ps, credits):
    scratch = out/'scratch.csv'
    raw = parent.read_bytes().splitlines(keepends=True)
    assert len(raw) == 1001 and raw[0] == b'id,program\n'
    wc = 0
    with scratch.open('xb') as f:
        f.write(raw[0])
        for k, row in enumerate(rows, 1):
            if selected is not None and selected[0] == row:
                buf = io.StringIO(newline='')
                csv.writer(buf, lineterminator='\n').writerow([row, serialize_program(selected[1])])
                f.write(buf.getvalue().encode())
                wc += 1
            else:
                f.write(raw[k])
    assert wc == int(selected is not None)
    exact = read(scratch)
    assert list(exact) == list(rows) and set(exact) == set(ps) == set(credits)
    after = scratch.read_bytes().splitlines(keepends=True)
    assert len(after) == len(raw)
    saved = 0
    for k, row in enumerate(rows, 1):
        if after[k] != raw[k]:
            assert selected and selected[0] == row
            content = json.loads(exact[row]['program'])
            assert content == selected[1] and verify_program(ps[row], content).valid
            saved = len(json.loads(rows[row]['program']))-len(content)
            assert saved > 0
        else:
            assert exact[row] == rows[row]
    assert bool(saved) == bool(selected)
    st = CLOCK()
    replay = subprocess.run([sys.executable, '-B', '-m', 'src.verifier', '--puzzles', str(puzzles),
                             '--submission', str(scratch), '--json'], cwd=repo, capture_output=True,
                            text=True, check=True, timeout=8)
    res = json.loads(replay.stdout)
    assert res['valid'] and res['valid_count'] == res['expected_count'] == 1000
    assert res['error_count'] == 0 and res['total_score'] == 123592-saved
    assert res['total_targets'] == 26902 and res['peak_live_at_cap_count'] > 0
    assert check() == code
    data = dict(stats=res, command='python -B -m src.verifier --puzzles puzzles.csv --submission scratch.csv --json',
                elapsed=CLOCK()-st, original_rows=1000-wc, longer=0, saved=saved,
                winner=selected[0] if selected else None, peak=48, sha256=digest(scratch.read_bytes()))
    save('full.json', data)
    print(data)


def main():
    ps = load_puzzles(puzzles)
    rows, credits = read(parent), read(lineage)
    assert set(ps) == set(rows) == set(credits)
    selected = None
    pilot = []
    dev = Driver(out, hard)
    try:
        dev.setup()
        (out/'active').touch()
        wait = CLOCK()
        while not (out/'observed').exists():
            dev.beat()
            if CLOCK()-wait >= 5:
                raise RuntimeError('process allocation not visible')
            time.sleep(.1)
        controls(dev)
        dev.beat()
        save('control_pass.json', dict(passed=CASES, arithmetic=True, last_register=True))
        dev.stop = min(hard-45, CLOCK()+120)
        for k, key in enumerate(panel):
            dev.beat()
            started = CLOCK()
            i = 'scored_'+key
            p = ps[i]
            prog = json.loads(rows[i]['program'])
            parent_sha = digest(serialize_program(prog).encode())
            assert parent_sha == credits[i]['sha256'] and len(prog) == int(credits[i]['selected_length'])
            d, vr = stage(p, prog)
            prior, block = dev.trial(d, reference=GATE[key])
            items, checked = audit(p, d, block, parent_sha)
            dt = CLOCK()-started
            stats = dict(id=i, parent=parent_sha, parent_length=len(prog), peak=vr.peak_live_regs,
                         pilot=k<3, seconds=dt, prior=prior, rows=items, proofs=[meta for _, meta in checked])
            save(key+'.json', stats)
            print(i, 'requests', len(items), 'verified', len(checked), 'elapsed', dt)
            if checked:
                program, meta = min(checked, key=lambda pair: (len(pair[0]), pair[1]['arm']))
                selected = (i, program)
                save('winner.json', meta)
                break
            if k < 3:
                pilot.append(dt)
            if k == 2:
                projection = max(pilot)*(len(panel)-3)
                assert CLOCK()+projection+45 < hard
                dev.stop = min(hard-45, CLOCK()+2*projection+5)
                bounds = dict(pilot=pilot, projection=projection, deadline_in=dev.stop-CLOCK())
                save('pilot.json', bounds)
                print(bounds)
        dev.beat()
    finally:
        (out/'active').unlink(missing_ok=True)
        dev.close()
    assert CLOCK() < hard-20
    (out/'worker').touch()
    confirm(selected, rows, ps, credits)


if __name__ == '__main__':
    code = check()
    save('frozen.json', dict(sources=code, inputs={p.name: h for p, h in pins.items()},
                             panel=panel, commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current')))
    try:
        main()
    finally:
        host()
