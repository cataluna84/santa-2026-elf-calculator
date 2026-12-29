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
ops = '+--*//'
digest = lambda b: hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True, timeout=4).strip()


def check():
    assert __debug__ and os.nice(0) >= 15 and len(os.sched_getaffinity(0)) == 1
    assert all(os.environ[k] == '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
    assert git('merge-base', 'HEAD', 'aa62343f88931a3afb774a555b6b51c40c91f380') == 'aa62343f88931a3afb774a555b6b51c40c91f380'
    assert not git('diff', 'HEAD', '--name-only', '--', '.', ':(exclude)kaggle_ops/reader_handoff/')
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


def inspect_site(p, h, d):
    pivot, deleted = h.h, h.removed
    assert d.s <= deleted < pivot < h.first < h.later < d.n
    assert not d.target[deleted] and not d.target[pivot]
    assert h.kind in (0, 1) and h.size == d.n-d.s-1
    assert (h.z not in d.v[:d.n]) if h.kind else (h.z == d.v[pivot])
    parents = [(d.a[i], d.b[i]) for i in range(d.n)]
    readers = {i for i in range(d.s, d.n) if pivot in parents[i]}
    assert len(readers) == h.degree >= 2 and {h.first, h.later} <= readers
    assert h.first not in parents[h.later]
    assert [i for i in range(d.s, d.n) if deleted in parents[i]] == [pivot]
    values = list(d.v[:d.n])
    values[pivot] = h.z
    live = dict(enumerate(range(d.s)))
    program = []
    for i in range(d.s, d.n):
        if i == deleted:
            continue
        op, a, b, dest = h.steps[len(program)]
        assert 0 <= op < 6 and 0 <= dest < p.registers
        u, v = live[a], live[b]
        assert max(u, v) < i and deleted not in (u, v)
        if i in readers:
            assert pivot in (u, v)
        elif i != pivot:
            assert (u, v) == parents[i] and op == d.op[i]
        if i == h.later:
            assert (u, v) == (pivot, h.first) and op == h.orientation
        if op in (2, 5):
            a, b = b, a
        assert number(ops[op], values[live[a]], values[live[b]]) == values[i]
        live[dest] = i
        program.append([ops[op], a, b, dest])
    result = verify_program(p, program)
    assert result.valid and result.length == h.size and result.targets_covered == result.targets_total
    assert result.peak_live_regs <= 48
    return program, dict(arm=('pinned', 'fresh')[h.kind], length=result.length,
                         sha256=digest(serialize_program(program).encode()), peak=result.peak_live_regs,
                         readers=h.degree, removed=2, added=1)


CASES = ('positive', 'pinned', 'external', 'reverse', 'uncovered', 'existing',
         'double_read', 'double_parent', 'transient')


def fixture(name):
    starts = [2, 3, 13, 35, 112]
    targets = [42, 28]
    if name == 'pinned':
        starts.append(7)
    if name == 'double_parent':
        starts.append(5)
    n = len(starts)
    old = [['+', 1, 2, n], ['-', n, 0, n+1],
           ['*', n+1, 1, n+2], ['*', n+1, 0, n+3]]
    if name == 'double_read':
        old[3] = ['+', n+1, n+1, n+3]
    if name == 'double_parent':
        old[:2] = [['/', 3, 5, n], ['+', n, n, n+1]]
    if name == 'external':
        old.append(['+', n, 3, n+4])
        targets.append(51)
    if name == 'existing':
        old[3] = ['-', n+2, n+1, n+3]
    if name == 'reverse':
        old[2], old[3] = old[3], old[2]
    if name == 'uncovered':
        old.append(['+', n+1, 4, n+4])
        targets.append(126)
    if name == 'transient':
        targets.append(16)
        old[1][3] = n
        old[2][1] = old[3][1] = n
    return Puzzle(name, tuple(starts), tuple(targets), 1000), old


def controls(dev):
    for name in CASES:
        p, prog = fixture(name)
        d, _ = stage(p, prog)
        result, proofs = dev.trial(d)
        verified = [inspect_site(p, h, d)[1] for h in proofs]
        rec = dict(control=name, counts=result, proof=verified)
        save(name+'.json', rec)
        print(rec)
        if name in ('positive', 'double_read', 'double_parent', 'pinned'):
            assert result['sites'] == 1 and result['fit_b'] == 1
            assert result['fit_a'] == int(name == 'pinned')
            assert result['both_a'] == int(name == 'pinned')
            assert [h.z for h in proofs if h.kind == 1] == [70]
            assert all(h.size == 3 for h in proofs)
            if name == 'double_read':
                assert result['repeated_inputs'] == 1
            if name == 'double_parent':
                assert result['duplicate_predecessors'] == 1
        else:
            assert not verified and not result['both_a'] and not result['both_b']
            if name in ('external', 'transient'):
                assert result['sites'] == 0
                assert result['external_predecessors' if name == 'external' else 'target_predecessors'] == 1
            if name in ('reverse', 'uncovered'):
                assert result['build_b'] >= 1
            if name == 'existing':
                assert result['edges'] == 0 and result['existing_edges'] == 1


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
            result, proofs = dev.trial(d)
            checked = [inspect_site(p, h, d) for h in proofs]
            dt = CLOCK()-started
            stats = dict(id=i, parent=parent_sha, parent_length=len(prog), peak=vr.peak_live_regs,
                         pilot=k<3, seconds=dt, counts=result, proofs=[meta for _, meta in checked])
            save(key+'.json', stats)
            print(stats)
            if checked:
                program, meta = min(checked, key=lambda pair: (len(pair[0]), pair[1]['arm'] != 'pinned'))
                selected = (i, program)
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
