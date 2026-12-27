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
       '9ecdf1ed872b704194e2dc8e48c494aa04db3791661afc2f599ea5efbbb48e5b'


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.rename(path)


def case(gpu, graph, row, ix, selected):
    begin = time()
    emit('begin', ix=ix, pid=row['pid'], roots=[row['a'], row['b']])
    targets, cone = graph.cut(row)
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
        assert len(program) == len(graph.orig) - len(cone) + result['unique']
        result.update(length=len(program), peak=checked.peak_live_regs,
                      digest=hashlib.sha256(json.dumps(program).encode()).hexdigest())
        if len(program) < len(selected.get(p.id, graph.orig)):
            selected[p.id] = program
            save(gpu.out / 'best.json', selected)
    idx = match.index
    result = dict(ix=ix, **row, cone=[i - graph.s + 1 for i in cone], targets=removed[:2],
                  d1_new=idx.one-idx.n, d2_new=idx.total-idx.one, universe=idx.total, max_spin=idx.spin,
                  allocated=gpu.used, coverage=match.coverage, sides=match.sides, stats=match.measures,
                  witnesses=match.results, seconds=time()-begin)
    save(gpu.out / f'pair_{ix:03}.json', result)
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
    if gpu.out.name == 'screen03':
        return compact_reserve(gpu, graph, panel, selected)
    screen = []
    if gpu.out.name == 'screen02':
        previous = BASE / 'screen01'
        screen = [json.loads((previous / f'pair_{i:03}.json').read_text()) for i in range(12)]
        assert all(all(r[k] == v for k, v in panel[i].items()) and not r['witnesses']
                   for i, r in enumerate(screen))
        emit('resume', prior_cases=len(screen), first_dense=len(screen))
    first = len(screen)
    t = time()
    for i, row in enumerate(panel[first:24], first):
        screen.append(case(gpu, graph[row['pid']], row, i, selected))
        if i == first:
            pilot = time() - t
            remaining = (max(pilot, 1.432) if first else pilot) * (23 - first)
            deadline(gpu, absolute, remaining * 2 + 12)
            emit('pilot', wall_s=pilot, projected_remaining_s=remaining)
    exposed = sum(all(v['fresh'] for v in r['sides']) for r in screen)
    common = sum(r['stats']['common'] > 0 for r in screen)
    reserve = []
    if common:
        reserve = list(range(24, len(panel)))
    elif exposed >= 2 and any(r['stats']['min_independent'] is not None and
                              r['stats']['min_independent'] <= r['freed'] + 1 for r in screen):
        reserve = [i for i, r in enumerate(panel) if i >= 24 and max(r['bits']) <= 40 and r['freed'] >= 6]
    emit('gate', bilateral=exposed, common=common, reserve=reserve)
    if reserve:
        timed = sum(r['seconds'] for r in screen) if first else time() - t
        projection = timed / 24 * len(reserve)
        if projection > 120 and timed < 30:
            emit('stop', reason='insufficient pilot time for a long reserve')
        else:
            deadline(gpu, absolute, 2 * projection + 12)
            for i in reserve:
                row = panel[i]
                case(gpu, graph[row['pid']], row, i, selected)
    write_scratch(gpu, selected)


def compact_reserve(gpu, graph, panel, selected):
    absolute = gpu.deadline
    first = [json.loads((BASE / ('screen01' if i < 12 else 'screen02') /
                         f'pair_{i:03}.json').read_text()) for i in range(24)]
    assert all(all(r[k] == v for k, v in panel[i].items()) and not r['witnesses']
               for i, r in enumerate(first))
    exposed = sum(all(s['fresh'] for s in r['sides']) for r in first)
    common = sum(r['stats']['common'] > 0 for r in first)
    assert exposed == 10 and common == 4
    reserve = [i for i, r in enumerate(panel) if i >= 24 and max(r['bits']) <= 40 and r['freed'] >= 6]
    assert len(reserve) == 17 and all(panel[i]['joint'] > 0 for i in reserve)
    projection = max(r['seconds'] for r in first) * len(reserve)
    assert projection < 120
    deadline(gpu, absolute, 2 * projection + 12)
    emit('compact_gate', bilateral=exposed, common=common, reserve=reserve, projected_s=projection)
    for i in reserve:
        row = panel[i]
        case(gpu, graph[row['pid']], row, i, selected)
    write_scratch(gpu, selected)


def write_scratch(gpu, selected):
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
    assert __debug__ and limit < UNTIL and limit < float(BEGIN.read_text()) + 2700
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
