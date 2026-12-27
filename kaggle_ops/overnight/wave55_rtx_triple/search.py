import csv
import hashlib
import json
from pathlib import Path
import signal
import sys
from time import time

from device import Device
from index import controls
from compare import Match, control
from panel import inputs, HEAD, verify_program
from proof import fixed_schedule
from supervise import BASE, emit, BEGIN, UNTIL

PANEL = BASE / 'frozen.json'
assert hashlib.sha256(PANEL.read_bytes()).hexdigest() == \
       '780b5669f35da1b02b81f6ff362529358d8d9000b4a9da4d02094e65910ad2dd'


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.rename(path)


def case(gpu, graph, row, ix, selected):
    begin = time()
    emit('begin', ix=ix, pid=row['pid'], roots=row['writes'])
    assert graph.describe(row['writes']) == row
    targets = [i + graph.s - 1 for i in row['writes']]
    cone = sorted(graph.closure(targets))
    kept = sorted(v for i, v in enumerate(graph.v) if i not in cone)
    removed = [graph.v[i] for i in targets + sorted(set(cone) - set(targets))]
    assert len(kept) == row['kept']
    p = graph.p
    regs = list(p.starting_values) + [None] * (p.registers - graph.s)
    orig, base = [], []
    for i, (op, a, b, d) in enumerate(graph.orig, graph.s):
        if i in targets:
            orig.extend([regs[a], regs[b], {'+': 0, '-': 1, '*': 3, '/': 4}[op]])
        if i not in cone:
            base.append((op, regs[a], regs[b], graph.v[i]))
        regs[d] = graph.v[i]
    match = Match(gpu, kept, p.value_limit, removed, orig)
    for result in match.results:
        program = fixed_schedule(p, base, result['steps'])
        result['scheduled'] = program is not None
        if program is None:
            continue
        checked = verify_program(p, program)
        assert checked.valid and checked.peak_live_regs <= 48
        assert len(program) == len(graph.orig) - len(cone) + result['exact']
        result.update(length=len(program), peak=checked.peak_live_regs,
                      digest=hashlib.sha256(json.dumps(program).encode()).hexdigest())
        if len(program) < len(selected.get(p.id, graph.orig)):
            selected[p.id] = program
            save(gpu.out / 'best.json', selected)
    idx = match.index
    result = dict(ix=ix, **row, targets=removed[:3],
                  d1_new=idx.one-idx.n, d2_new=idx.total-idx.one, universe=idx.total, max_spin=idx.spin,
                  allocated=gpu.used, coverage=match.coverage, sides=match.sides, stats=match.measures,
                  examples=match.examples, witnesses=match.results, seconds=time()-begin)
    save(gpu.out / f'triple_{ix:03}.json', result)
    emit('finished', ix=ix, sides=match.sides, stats=match.measures, seconds=result['seconds'])
    return result


def deadline(gpu, absolute, duration):
    if time() + duration >= absolute:
        raise RuntimeError('Projected screen does not fit wall')
    gpu.deadline = time() + duration
    save(gpu.out / 'deadline', gpu.deadline)
    emit('timebox', remaining_s=duration, deadline=gpu.deadline)


def run(gpu):
    graph = inputs()
    panel = json.loads(PANEL.read_text())
    selected = {}
    absolute = gpu.deadline
    t = time()
    assert len(panel) == 12
    for i, row in enumerate(panel):
        case(gpu, graph[row['pid']], row, i, selected)
        if i == 0:
            pilot = time() - t
            projection = pilot * (len(panel) - 1)
            deadline(gpu, absolute, 2 * projection + 12)
            emit('pilot', discovery_wall_s=pilot, projected_remaining_s=projection)
    if not selected:
        (gpu.out / 'scratch.csv').write_bytes(HEAD.read_bytes())
    else:
        with HEAD.open(newline='') as f, (gpu.out / 'scratch.csv').open('x', newline='') as out:
            writer = csv.writer(out)
            for pid, program in csv.reader(f):
                if pid in selected:
                    program = json.dumps(selected[pid], separators=(',', ':'))
                writer.writerow([pid, program])


def main():
    out, limit = Path(sys.argv[1]), float(sys.argv[2])
    assert __debug__ and limit < UNTIL and limit < float(BEGIN.read_text()) + 1800
    assert out.parent == BASE and time()+60 < limit
    signal.setitimer(signal.ITIMER_REAL, limit-time())
    gpu = Device(out, limit)
    try:
        controls(gpu)
        control(gpu)
        if not out.name.startswith('control'):
            run(gpu)
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
