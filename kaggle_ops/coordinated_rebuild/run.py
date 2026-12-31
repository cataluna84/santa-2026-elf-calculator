import csv
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from driver import ARM, GEN, HEAD, N, S, Driver, Input
from verifier import Puzzle, serialize_program, verify_program

ARMS = ('greedy', 'coordinated')
FILES = ('manifest.json', 'predecessors.csv', 'puzzles.csv')
CLOCK = time.monotonic


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    data = (json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n').encode()
    with path.open('xb') as f:
        f.write(data)
    return digest(data)


def pack_files(pack, seal):
    assert tuple(sorted(f.name for f in pack.iterdir())) == FILES
    assert all(not (pack/f).is_symlink() and not (pack/f).stat().st_mode & 0o222 for f in FILES)
    contents = {f: (pack/f).read_bytes() for f in FILES}
    assert digest(contents['manifest.json']) == seal
    manifest = json.loads(contents['manifest.json'])
    assert set(manifest) == {'schema', 'count', 'files', 'parents'} and manifest['schema'] == 'precursors-v1'
    assert manifest['files'] == {f: digest(contents[f]) for f in FILES[1:]}
    return contents, manifest


def cases(pack, seal, phase):
    files, manifest = pack_files(pack, seal)
    count = 18 if phase == 'evaluation' else 36

    def rows(name, header):
        data = csv.DictReader(io.StringIO(files[name].decode()), strict=True)
        assert data.fieldnames == header.split()
        records = list(data)
        assert len(records) == count and all(None not in r and None not in r.values() for r in records)
        return records

    programs = rows('predecessors.csv', 'id program')
    puzzles = rows('puzzles.csv', 'id starting_values targets value_limit registers')
    keys = [p['id'] for p in puzzles]
    assert keys == sorted(set(keys)) == [p['id'] for p in programs]
    assert manifest['count'] == count and manifest['parents'] == [
        dict(id=p['id'], sha256=digest(p['program'].encode())) for p in programs]
    lo, hi = {'pilot': (0, 3), 'development': (3, 36), 'evaluation': (0, 18)}[phase]
    for i in range(lo, hi):
        p, raw = puzzles[i], programs[i]['program']
        assert raw == serialize_program(json.loads(raw))
        yield i, Puzzle(keys[i], tuple(json.loads(p['starting_values'])), tuple(json.loads(p['targets'])),
                        int(p['value_limit']), int(p['registers'])), raw


def encode(puzzle, program):
    proof = verify_program(puzzle, program)
    if not proof.valid or proof.peak_live_regs > puzzle.registers:
        raise ValueError('invalid parent', puzzle.id, proof.error_step)
    m = Input()
    starts, targets = puzzle.starting_values, puzzle.targets
    assert 0 < len(starts) <= puzzle.registers <= 48 and 0 < len(targets) <= N
    assert 0 < puzzle.value_limit < 1 << 64
    m.limit, m.regs = puzzle.value_limit, puzzle.registers
    m.ns, m.nt, m.length = len(starts), len(targets), proof.length
    m.start[:m.ns] = starts
    m.target[:m.nt] = targets
    for i, (op, a, b, d) in enumerate(json.loads(program)):
        m.raw[i][:] = ({'+': 0, '-': 1, '*': 3, '/': 4}[op], a, b, d)
    return m, proof


def decode(arm):
    program = []
    for op, a, b, d in arm.code[:arm.cost]:
        assert 0 <= op < 6
        if op in (2, 5):
            a, b = b, a
        program.append(['+--*//'[op], a, b, d])
    return serialize_program(program)


def fields(item, names):
    return {k: getattr(item, k) for k in names}


def check(arm, gen, puzzle, original):
    r = fields(arm, ARM)
    assert arm.scored == gen.emit_one+2*gen.emit_pair+3*(gen.emit_chain+gen.emit_fork)+gen.repairs
    assert arm.charged == gen.emit_one+3*gen.emit_pair+6*(gen.emit_chain+gen.emit_fork)+gen.repairs
    assert arm.scored == arm.duplicate+arm.unrooted+arm.no_demand+arm.progress
    assert arm.reached == arm.paid+arm.neutral+arm.debt <= arm.progress
    assert arm.joint_only <= arm.bundles <= arm.chosen <= 8
    assert arm.targets_after == arm.missing <= arm.targets_before
    assert arm.cost == arm.purchases+arm.retained and arm.purchases <= arm.restored+arm.added
    assert bool(arm.placements) == (not arm.missing and arm.cost < original)
    if arm.fit:
        program = decode(arm)
        replay = verify_program(puzzle, program)
        if not replay.valid:
            raise ValueError('invalid generated program', puzzle.id, replay.error_step)
        assert replay.length == arm.cost < original and replay.peak_live_regs == arm.peak <= 48
        assert replay.targets_covered == replay.targets_total == len(set(puzzle.targets))
        assert 1 <= arm.placements <= 3 and not arm.missing
        r.update(result='verified', sha256=digest(program.encode()), program=program,
                 bytes=replay.byte_length, savings=original-arm.cost)
    else:
        loss = 'coverage' if arm.missing else 'payment' if arm.cost >= original else 'placement'
        r.update(result=loss, savings=0)
    return r


def case(driver, puzzle, program):
    start = CLOCK()
    inp, proof = encode(puzzle, program)
    raw = driver.trial(inp)
    assert raw.repeated + raw.n - raw.s == inp.length and raw.math == 1
    sites = []
    totals = {arm: dict(scored=0, charged=0, actual=0, saved=0, verified=0) for arm in ARMS}
    for k in range(S):
        gen = raw.gen[k]
        if not gen.removed:
            continue
        assert gen.wanted in (4, 12, 24) and gen.removed == gen.repairs <= gen.wanted
        assert gen.rounds == 8 and gen.empty <= 8
        assert gen.one >= gen.emit_one and gen.pair >= gen.emit_pair
        assert gen.chain >= gen.emit_chain and gen.forked >= gen.emit_fork
        row = dict(site=k, gen=fields(gen, GEN), stream=f'{gen.fingerprint:016x}')
        for i, name in enumerate(ARMS):
            arm = raw.arm[2*k+i]
            r = check(arm, gen, puzzle, inp.length)
            if not i:
                assert not arm.bundles and arm.actual == arm.scored
            else:
                assert arm.actual == arm.charged
            assert arm.scored <= 128 and arm.charged <= 256
            totals[name]['saved'] = max(totals[name]['saved'], r['savings'])
            totals[name]['verified'] += arm.fit
            for key in ('scored', 'charged', 'actual'):
                totals[name][key] += r[key]
            row[name] = r
        assert row['greedy']['targets_before'] == row['coordinated']['targets_before']
        sites.append(row)
    assert len(sites) == raw.sites == sum(min(raw.shared, n) for n in (16, 10, 6))
    for k, cap in (('scored', 4096), ('charged', 8192)):
        assert totals['greedy'][k] == totals['coordinated'][k] <= cap
    evidence = dict(id=puzzle.id, parent=digest(program.encode()), length=proof.length, peak=proof.peak_live_regs,
                    targets=proof.targets_total, index=fields(raw, HEAD), sites=sites, totals=totals)
    return evidence, CLOCK()-start


def controls(driver):
    puzzle = Puzzle('shared', (3, 5, 7, 11), (52,), 100)
    plant = [['*', 0, 1, 4], ['+', 4, 2, 5], ['+', 4, 5, 6], ['+', 6, 4, 7]]
    reduction, elapsed = case(driver, puzzle, serialize_program(plant))
    assert not reduction['totals']['greedy']['saved']
    assert reduction['totals']['coordinated']['saved'] == 2
    assert any(r['coordinated']['fit'] and r['coordinated']['joint_only'] for r in reduction['sites'])
    tie = Puzzle('tie', (3, 7), (52,), 100)
    exact = serialize_program([['*', 1, 1, 2], ['+', 2, 0, 2]])
    probe, _ = encode(tie, exact)
    flags = driver.trial(probe, sentinel=True).control
    assert flags == 15
    checks = {}
    boundary = Puzzle('boundary', tuple(range(1, 49)), (1, 49), 49)
    hit = ['+', 47, 0, 47]
    alias = ['-', 47, 0, 47]
    cases_to_check = [
        ('start_transient_alias', boundary, [hit, alias], True),
        ('last_slot', boundary, [hit], True),
        ('outside', boundary, [['+', 47, 0, 48]], False),
        ('bool_index', boundary, [['+', 47, False, 47]], False),
        ('overflow', boundary, [['+', 47, 1, 47]], False),
        ('missing_target', tie, [['*', 1, 1, 2]], False),
        ('unpaid_operand', tie, [['+', 2, 0, 2]], False),
        ('inexact_division', tie, [['/', 1, 0, 2]], False),
        ('nonpositive', tie, [['-', 0, 0, 2]], False),
        ('instruction_cap', boundary, [hit, alias]*2048, True),
        ('instruction_excess', boundary, [hit, alias]*2048+[hit], False),
        ('byte_cap', boundary, serialize_program([hit]).ljust(131072), True),
        ('byte_excess', boundary, serialize_program([hit]).ljust(131073), False),
    ]
    for name, p, steps, valid in cases_to_check:
        raw = steps if isinstance(steps, str) else serialize_program(steps)
        result = verify_program(p, raw)
        if result.valid != valid:
            raise ValueError('failed control', name)
        checks[name] = result.valid
    return dict(plant=reduction, seconds=elapsed, device=flags, verifier=checks)


def run(out, pack, seal, phase, hard):
    assert __debug__ and sys.flags.isolated and len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 15
    driver = Driver(out, hard)
    files = {}
    timings = []
    active = out/'active'
    start = CLOCK()
    try:
        driver.setup()
        active.touch()
        until = CLOCK()+3
        while not (out/'observed').exists():
            driver.beat()
            if CLOCK() >= until:
                raise TimeoutError('no independent GPU memory sample')
            time.sleep(.08)
        if phase == 'pilot':
            control = controls(driver)
            files['controls.json'] = save(out/'controls.json', control)
            print('controls passed', round(CLOCK()-start, 6), flush=True)
        first = CLOCK()
        for i, puzzle, raw in cases(pack, seal, phase):
            driver.beat()
            print('start ordinal', i, flush=True)
            result, seconds = case(driver, puzzle, raw)
            name = f'case-{i:02}.json'
            files[name] = save(out/name, result)
            timings.append(seconds)
            print('sealed ordinal', i, 'seconds', round(seconds, 6), flush=True)
        duration = CLOCK()-first
        assert len(timings) == {'pilot': 3, 'development': 33, 'evaluation': 18}[phase]
        pack_files(pack, seal)
    finally:
        active.unlink(missing_ok=True)
        driver.close()
    files['launch.jsonl'] = digest((out/'launch.jsonl').read_bytes())
    assert all(digest((out/k).read_bytes()) == v for k, v in files.items())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save(out/'sealed.json', dict(files=files, phase=phase, manifest=seal, seconds=timings,
         startup=first-start, elapsed=duration, total=CLOCK()-start, user_s=usage.ru_utime,
         system_s=usage.ru_stime, rss_KiB=usage.ru_maxrss, busy=driver.busy, worst=driver.worst,
         requested_sleep=driver.rest, operations=driver.count, allocated=driver.allocated))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]))
