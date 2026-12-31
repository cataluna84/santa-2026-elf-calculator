import datetime
import json
import operator
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import (ARMS, CLOCK, SEEDS, canonical, digest, input_pack, keys, priority,
                    settings, source_hash, writer)
from driver import COUNTS, STEPS, Driver
from verifier import Puzzle, serialize_program, verify_program

LIMIT = 64*32*320


def fingerprint(item):
    return digest(canonical(item))


def consumers(puzzle, program):
    # Replay only after strict verification. Count actual branching producers
    # that feed first hits on separate targets (not just two reads in one op).
    regs = list(puzzle.starting_values)
    regs.extend([None]*(puzzle.registers-len(regs)))
    defined = [None]*puzzle.registers
    arcs = []
    seen = set(puzzle.starting_values)
    roots = {v: 1 << k for k, v in enumerate(puzzle.targets)}
    reaches = []
    uses = [set() for _ in program]
    ops = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.floordiv}
    for k, (op, i, j, d) in enumerate(program):
        value = ops[op](regs[i], regs[j])
        arcs.append((defined[i], defined[j]))
        reaches.append(roots.get(value, 0) if value not in seen else 0)
        seen.add(value)
        regs[d], defined[d] = value, k
    assert set(puzzle.targets) <= seen
    for k in reversed(range(len(program))):
        for src in arcs[k]:
            if src is not None and reaches[k]:
                reaches[src] |= reaches[k]
                uses[src].add(k)
    return [k for k, users in enumerate(uses)
            if len(users) > 1 and len({reaches[j] for j in users}) > 1
            and reaches[k].bit_count() > 1]


def placed(puzzle, tape, order, a):
    assert a.status == 1 and 0 <= a.length <= STEPS
    program = [['+-*/'[v & 3], (v >> 2) & 63, (v >> 8) & 63, (v >> 14) & 63]
               for v in a.code[:a.length]]
    cell = serialize_program(program)
    check = verify_program(puzzle, cell)
    if not check.valid:
        raise RuntimeError('invalid placement', puzzle.id, tape, order, check.error_step, check.error)
    assert check.length == a.length and check.targets_total == check.targets_covered
    assert check.peak_live_regs == a.peak <= puzzle.registers <= 48
    return dict(tape=tape, order=order, program=cell, length=check.length,
                peak=check.peak_live_regs, targets=check.targets_covered,
                shared_writes=consumers(puzzle, program), dead=check.dead_non_target_ops,
                program_sha256=digest(cell.encode()), verification=fingerprint(vars(check)))


def record(puzzle, seed, joint, output, history, tapes=8):
    counts = dict(zip(COUNTS, output.counters, strict=True))
    counts['unused'] = LIMIT-counts['slots'] if tapes == 8 else 0
    starts = set(puzzle.starting_values)
    counts['initial_lookups'] = 64*len(set(puzzle.targets)-starts)
    assert counts['reject'] <= counts['slots'] <= LIMIT
    assert counts['lookups'] <= 16*counts['slots']
    assert counts['reverse_writes'] <= 4*counts['choices']
    assert counts['settlement'] <= STEPS*tapes
    assert counts['final_probes'] <= 16*STEPS*tapes
    assert joint or not (counts['activated'] or counts['selected_reuse']
                         or counts['changed_without_credit'])
    returns, outcomes = [], []
    for i in range(tapes):
        raw, merged = output.answers[2*i:2*i+2]
        outcomes.append(dict(tape=i, raw=raw.status, merged=merged.status, writes=raw.length,
                             peak=raw.peak, origin_reuse=raw.cross))
        assert joint or not raw.cross
        if raw.status != 1:
            assert raw.status in (-1, -2, -3) and merged.status == 0
            continue
        returns.append(placed(puzzle, i, 'raw', raw))
        if merged.status == 1:
            assert merged.length <= raw.length
            returns.append(placed(puzzle, i, 'merged', merged))
        else:
            assert merged.status in (-4, -5)
    attempted = sum(t['raw'] != -1 for t in outcomes)
    result = dict(arm=ARMS[joint], seed=seed, counters=counts, history=digest(history),
                  decisions=output.decisions, output_sha256=digest(bytes(output)),
                  tapes=outcomes, returns=returns, complete=True, invalid=0,
                  attempts=counts['slots'], tapes_attempted=attempted,
                  placement_attempts=2*sum(t['raw'] == 1 for t in outcomes),
                  placements=len(returns), terminal='budget' if returns else 'exhaustion')
    result['digest'] = fingerprint(result)
    return result


def verifier_controls():
    p = Puzzle('alias', (15, 3), (5, 8, 24), 100, 2)
    check = verify_program(p, serialize_program([['/', 0, 1, 0], ['+', 0, 1, 0], ['*', 0, 1, 0]]))
    assert check.valid and check.peak_live_regs == 2 and check.targets_covered == 3
    basic = Puzzle('bad', (5, 2), (9,), 10, 3)
    maximum = Puzzle('overflow', ((1 << 64)-1, 2), (1,), (1 << 64)-1, 2)
    full = Puzzle('spill', tuple(range(100, 148)), (200,), 6000, 48)
    bad = [(basic, ['+', 2, 1, 2], 'undefined'), (basic, ['/', 0, 1, 0], 'exact'),
           (basic, ['-', 1, 1, 1], 'subtraction'), (basic, ['-', 1, 0, 1], 'subtraction'),
           (basic, ['*', 0, 0, 1], 'out of bounds'), (maximum, ['+', 0, 1, 1], 'out of bounds'),
           (maximum, ['*', 0, 1, 1], 'out of bounds'), (full, ['+', 0, 0, 48], 'register index')]
    for puzzle, inst, message in bad:
        result = verify_program(puzzle, serialize_program([inst]))
        assert not result.valid and result.error_step == 0 and message in result.error
    missing = verify_program(basic, '[]')
    assert not missing.valid and 'Uncovered targets' in missing.error
    return dict(alias_transient_hits=check.targets_covered, rejected=len(bad)+1)


def controls(d):
    tests = dict(verifier=verifier_controls())
    for puzzle, modes in (
        (Puzzle('shared', (2, 3, 5), (30, 8), 256, 48), ('boundary', 'plant', 'disjoint')),
        (Puzzle('width', tuple(range(100, 148)), (5928,), 6000, 48), ('width',)),
        (Puzzle('empty', (2, 2, 3), (2, 3), 12, 3), ('empty',)),
    ):
        tests[puzzle.id+'_index'] = d.index(puzzle)
        for mode in modes:
            results = []
            for joint in range(2):
                out, trace = d.trial(SEEDS[0], joint, mode)
                if mode == 'boundary':
                    assert out.control == 15
                    results.append(out.control)
                    continue
                trial = record(puzzle, SEEDS[0], joint, out, trace, 1)
                raw, merged = trial['returns']
                if mode == 'width':
                    assert out.control == 48 and out.answers[3].status == -5
                    assert raw['peak'] == merged['peak'] == 48
                    assert raw['length'] == merged['length'] == 47
                elif mode == 'empty':
                    assert out.control == 3 and raw['program'] == merged['program'] == '[]'
                else:
                    reuse = bool(joint and mode == 'plant')
                    assert out.control == 1+reuse
                    assert raw['length'] == merged['length'] == 4-reuse
                    assert bool(trial['tapes'][0]['origin_reuse']) == reuse
                    assert bool(raw['shared_writes']) == bool(merged['shared_writes']) == reuse
                results.append(trial)
            if mode == 'disjoint':
                assert results[0]['returns'] == results[1]['returns']
            tests[mode] = results
    return tests


def counts(d):
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), mono=CLOCK(),
                operations=d.operations, busy_s=d.busy, rest_s=d.rest, max_operation_s=d.worst,
                user_s=r.ru_utime, system_s=r.ru_stime, max_rss_KiB=r.ru_maxrss)


def measure(d, log, label, fn, *args):
    d.check()
    before = counts(d)
    value = fn(*args)
    after = counts(d)
    print(json.dumps(dict(label=label, before=before, after=after)), file=log)
    return value


def cases(d, log, puzzles, ordinals, evidence, indices):
    complete = 0
    actual = []

    def collect(seed, arm, repeat):
        label = [name, seed, ARMS[arm], repeat]
        output, trace = measure(d, log, label, d.trial, seed, arm)
        result = record(puzzle, seed, arm, output, trace)
        actual.append(label)
        evidence.write(trace)
        evidence.write(bytes(output))
        return result

    for ordinal in ordinals:
        puzzle = puzzles[ordinal]
        name = puzzle.id
        index = measure(d, log, [name, 'index'], d.index, puzzle, indices)
        trials, aa = [], []
        for j, seed in enumerate(SEEDS):
            first = (ordinal+j) % 2
            for arm in (first, 1-first):
                trials.append(collect(seed, arm, False))
        if ordinal == 0:
            repeated = measure(d, log, [name, 'aa_index'], d.index, puzzle, indices)
            assert repeated == index
            for arm in (0, 1):
                seed = SEEDS[0]
                aa.append(collect(seed, arm, True))
                assert aa[-1] == trials[arm]
        complete += any(t['returns'] for t in trials)
        entry = dict(id=name, ordinal=ordinal, index=index, trials=trials, aa=aa)
        if aa:
            entry['aa_index'] = repeated
            entry['aa_state_cleared'] = True
        writer(d.out/(name+'.json'), entry)
        print(json.dumps(dict(id=name, sealed=fingerprint(entry), timing=counts(d))))
    return complete, actual


def main():
    priority()
    assert len(os.sched_getaffinity(0)) == 1
    out, pack = map(Path, sys.argv[1:3])
    checksum, phase, hard = sys.argv[3:]
    assert phase in ('pilot', 'remaining') and (out/'guard').is_file()
    source = source_hash()
    fixed = settings()
    (out/'settings.json').write_bytes(fixed)
    puzzles = [Puzzle(*row) for row in input_pack(pack, checksum)]
    ordinals = range(3) if phase == 'pilot' else range(3, 24)
    d = Driver(out, float(hard))
    active = out/'active'
    with (out/'timing.jsonl').open('x', buffering=1) as log:
        try:
            d.setup()
            active.touch(exist_ok=False)
            start = CLOCK()
            while not (out/'observed').exists():
                d.check()
                if CLOCK()-start >= 3:
                    raise RuntimeError('no independent observation')
                time.sleep(.05)
            tests = measure(d, log, ['controls'], controls, d)
            writer(out/'controls.json', tests)
            print(json.dumps(dict(controls=fingerprint(tests), timing=counts(d))))
            with (out/'traces.bin').open('xb') as evidence, (out/'indices.bin').open('xb') as ids:
                completed, actual = cases(d, log, puzzles, ordinals, evidence, ids)
            assert actual == keys(phase)
            d.check()
        finally:
            active.unlink(missing_ok=True)
            d.close()
    assert source_hash() == source and digest((pack/'puzzles.csv').read_bytes()) == checksum
    files = ['case_%02d.json' % (i+1) for i in ordinals]
    files += ['controls.json', 'setup.jsonl', 'operations.jsonl', 'timing.jsonl',
              'settings.json', 'traces.bin', 'indices.bin']
    hashes = {path: digest((out/path).read_bytes()) for path in files}
    record = dict(phase=phase, source=source, runner=digest(Path(__file__).read_bytes()),
                  manifest=checksum, files=hashes, settings=digest(fixed), complete=True,
                  expected=keys(phase), actual=actual, completed_puzzles=completed,
                  trials=6*len(ordinals), duplicate_trials=2 if phase == 'pilot' else 0,
                  timing=counts(d), pilot_stop=phase == 'pilot' and not completed)
    writer(out/'sealed.json', record)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
