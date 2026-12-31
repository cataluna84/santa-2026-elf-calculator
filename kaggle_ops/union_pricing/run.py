import csv
import datetime
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds
import fixtures
from driver import Driver, Input
from policy import (ARMS, CLOCK, OPS, VERIFIER, VERIFIER_HASH, canonical, digest, frozen_hash, keys, pack_hash,
                    phases, priority, settings, source_hash, writer)


def verifier():
    assert digest(VERIFIER.read_bytes()) == VERIFIER_HASH
    spec = importlib.util.spec_from_file_location('pinned_verifier', VERIFIER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse(folder, phase, v):
    def load(name, header):
        raw = (folder/name).read_bytes()
        rows = raw.splitlines(keepends=True)
        fields = csv.reader([r.decode('utf-8') for r in rows])
        assert next(fields)==header.split(',')
        data = []
        line = fields.line_num
        for record in fields:
            assert len(record)==len(header.split(','))
            data.append((dict(zip(header.split(','), record)), b''.join(rows[line:fields.line_num])))
            line = fields.line_num
        return data

    data = load('puzzles.csv', 'id,starting_values,targets,value_limit,registers')
    parents = load('parents.csv', 'id,program')
    visits = phases(phase)
    section = range(1, 7) if visits[0]<6 else range(7, 31)
    ids = [f'case_{i:02}' for i in section]
    assert ids==[x['id'] for x, _ in data]==[x['id'] for x, _ in parents]
    selected = {}
    bindings = []
    for i in visits:
        j = i+1-section.start
        row, original = data[j]
        program = parents[j][0]['program']
        puzzle = v.Puzzle(ids[j], tuple(json.loads(row['starting_values'])),
                          tuple(json.loads(row['targets'])), int(row['value_limit']), int(row['registers']))
        assert all(type(x) is int and 1<=x<=puzzle.value_limit
                   for x in puzzle.starting_values+puzzle.targets)
        verified = v.verify_program(puzzle, program)
        assert verified.valid
        selected[ids[j]] = (puzzle, json.loads(program))
        bindings.append(dict(ordinal=i+1, id=ids[j], parent=digest(program.encode('utf-8')),
                             length=verified.length, constraints=original.decode('utf-8'),
                             row_sha256=digest(original)))
    return selected, bindings


def unsupported(puzzle, program):
    missing = len(set(puzzle.targets).difference(puzzle.starting_values))
    for reason, condition in (
        ('too_many_targets', missing>64), ('too_few_targets', missing<6),
        ('registers', puzzle.registers>48), ('value_limit', puzzle.value_limit>=1<<64),
        ('too_many_writes', len(program)>384)
    ):
        if condition:
            return reason
    return None


def marshal(puzzle, program):
    assert unsupported(puzzle, program) is None
    goals = list(dict.fromkeys(x for x in puzzle.targets if x not in puzzle.starting_values))
    row = Input()
    row.limit, row.regs = puzzle.value_limit, puzzle.registers
    row.ns, row.nt, row.n = len(puzzle.starting_values), len(goals), len(program)
    row.starts[:row.ns] = puzzle.starting_values
    row.targets[:row.nt] = goals
    for j, (op, a, b, d) in enumerate(program):
        row.code[j] = OPS.index(op)<<24 | a<<16 | b<<8 | d
    return row


def counters(d):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(mono=CLOCK(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                user=usage.ru_utime, system=usage.ru_stime, rss_KiB=usage.ru_maxrss,
                operations=d.operations, sync_s=d.busy, max_s=d.worst, rest_s=d.rest,
                sent=d.tx, received=d.rx)


def program_of(words):
    return [[OPS[w>>24], w>>16&255, w>>8&255, w&255] for w in words]


def prepare(d, row, seed, b):
    d.clear(1, 3)
    d.put(row)
    d.launch('trace')
    for i in range(0, row.n, 8):
        d.launch('trace', phase=1+i//8)
    d.launch('trace', row.n, 50)
    d.launch('trace', row.nt, 51)
    for stage in range(3):
        d.launch('groups', row.n, stage, seed, b)
    return d.read()


def catalog(d, row, seed, b):
    for stage, n in enumerate((row.n, row.ns+row.n, row.n, 1)):
        d.launch('bank', n, stage, seed, b)
    d.clear(2)
    d.launch('catalog', 256+5*256*256)


def search(d, row, seed, b):
    initial = prepare(d, row, seed, b)
    if not (initial[8] or initial[9]):
        assert list(initial[64:72])==[0xffffffff]*8
        return initial
    catalog(d, row, seed, b)
    d.launch('probe', 6*65536, 0, seed, b)
    d.launch('expand', 42, 0, seed, b)
    d.read()
    for level in range(1, 7):
        d.launch('intern', 168, level)
    d.launch('options', 48)
    d.launch('options', 48, 1)
    d.launch('halves', 1024)
    d.launch('price', 262144)
    report = d.read()
    assert report[31] == sum(report[32:37]) and report[32] == 1
    assert report[14] >= report[15] >= report[16]
    assert report[17] <= 6*65536 and report[18] <= 6*report[17]
    assert report[20] == sum(report[24:28])+sum(report[40:46])
    for offset in (64, 68):
        slots = list(report[offset:offset+4])
        assert slots == sorted(slots)
        valid = [k for k in slots if k != 0xffffffff]
        assert len(valid) == len(set(valid)) == min(report[36], 4)
    return report


def place(d, arm):
    for stage in range(3):
        for slot in range(4):
            d.launch('layout', 552 if stage!=2 else 1, 8*stage+2*slot+arm)
    d.read()
    for page in range(48):
        d.launch('emit', 4, page)
    return d.read()


def packet(d, row, puzzle, seed, arm, b, verify, raw):
    report = search(d, row, seed, b)
    state = d.get(1)
    raw.write(state)
    raw.write(report)
    common = dict(counters=list(report[:64]), rankings=list(report[64:72]),
                  state=digest(state), header=digest(report))
    chosen = ARMS.index(arm)
    slots = []
    final = place(d, chosen) if report[36] else report
    raw.write(final)
    for k in range(min(report[36], 4)):
        answer = final[80+400*k:480+400*k]
        status, size, peak, code, delta, signed, positives, retired, fresh, changed = answer[:10]
        key = report[64+4*chosen+k]
        assert key&262143 == code and (key>>18) == 4096-(delta if chosen else signed-4096)
        assert status in (1, 2) and 0<size<row.n and delta == row.n-size and 2<=changed<=6
        item = dict(code=code, status=status, size=size, delta=delta, solo=signed-4096, peak=peak,
                    retired=retired, shared_fresh=fresh, changed=changed, positive_solos=positives)
        if status == 1:
            result = program_of(answer[16:16+size])
            proof = verify(puzzle, result)
            assert proof.valid and proof.length == size and proof.peak_live_regs == peak <= row.regs
            item.update(program=result, genuine=not positives and bool(retired or fresh))
        slots.append(item)
    return dict(common=common, slots=slots, output=digest(final))


def calculate(d, puzzle, parent, seed, arm, verify, raw):
    reason = unsupported(puzzle, parent)
    if reason:
        return dict(eligible=False, reason=reason, packets=[])
    row = marshal(puzzle, parent)
    packets = [packet(d, row, puzzle, seed, arm, b, verify, raw) for b in range(2)]
    if packets[0]['common']['counters'][2]:
        reason = 'unrooted'
    return dict(eligible=reason is None, reason=reason, packets=packets)


def trials(d, phase, selected, verify):
    seen = {}
    common = {}
    actual = []
    joint_wins = []
    with ((d.out/'trials.jsonl').open('x', buffering=1) as log,
          (d.out/'evidence.bin').open('xb') as raw):
        for key in keys(phase):
            name, seed, arm, repeat = key
            puzzle, parent = selected[name]
            start = counters(d)
            print(json.dumps(dict(begin=key, status=start)), file=log)
            offset = raw.tell()
            record = calculate(d, puzzle, parent, seed, arm, verify, raw)
            signature = digest(canonical(record))
            bank = digest(canonical([p['common'] for p in record['packets']]))
            pair = (name, seed)
            assert common.setdefault(pair, bank) == bank
            trial = (*pair, arm)
            if repeat:
                assert seen[trial] == signature
            else:
                assert trial not in seen
                seen[trial] = signature
                if arm=='J' and any(s.get('genuine') for p in record['packets'] for s in p['slots']):
                    joint_wins.append(key)
            raw.flush()
            print(json.dumps(dict(end=key, record=record, digest=signature, common=bank, offset=offset,
                                  length=raw.tell()-offset, status=counters(d))), file=log)
            print(json.dumps(dict(key=key, record=signature, common=bank)))
            actual.append(key)
    return actual, joint_wins


def main():
    priority()
    dest, folder, phase, manifest, hard, signature, config = sys.argv[1:]
    if phase == 'probe':
        inherited = json.loads(os.environ['SANTA_ENCLOSURE'])
        bounds.bind(os.environ['SANTA_CHILD_HASH'], signature, inherited)
        bounds.check('worker')
    out = Path(dest)
    assert signature == source_hash() and config == digest(canonical(settings(phase)))
    assert config == digest((out/'settings.json').read_bytes())
    assert (out/'guard').is_file() and len(os.sched_getaffinity(0)) == 1
    v = verifier()
    names = ['settings.json', 'setup.jsonl', 'operations.jsonl']
    actual, wins = [], []
    if phase == 'probe':
        assert folder == manifest == '-'
    else:
        assert manifest == pack_hash(Path(folder))
        selected, bindings = parse(Path(folder), phase, v)
        writer(out/'selected.json', bindings)
        names.append('selected.json')
    d = Driver(out, float(hard), phase=='probe')
    try:
        d.setup()
        (out/'active').touch()
        waiting = CLOCK()
        while not (out/'observed').is_file():
            d.check()
            if CLOCK()-waiting >= 3:
                raise RuntimeError('no independent observation')
            time.sleep(.05)
        if phase == 'probe':
            with ((out/'controls.jsonl').open('x', buffering=1) as log,
                  (out/'controls.bin').open('xb') as raw):
                fixtures.controls(d, v, log, calculate, catalog, counters, program_of, marshal, raw)
            names += ['controls.jsonl', 'controls.bin']
        else:
            actual, wins = trials(d, phase, selected, v.verify_program)
            names += ['trials.jsonl', 'evidence.bin']
        assert actual == keys(phase)
        d.check()
    finally:
        (out/'active').unlink(missing_ok=True)
        d.close()
    assert source_hash()==signature
    if phase != 'probe':
        assert manifest == pack_hash(Path(folder))
    hashes = {n: frozen_hash(out/n) for n in names}
    d.check()
    seal = dict(complete=True, phase=phase, manifest=manifest, source=signature, settings=config,
                expected=keys(phase), actual=actual, joint_wins=wins, files=hashes, timing=counters(d))
    bounds.check('worker')
    writer(out/'sealed.json', seal)
    bounds.check('worker')
    print(json.dumps(seal))


if __name__ == '__main__':
    main()
