import csv
import json
from pathlib import Path
import signal
import sys
from time import time

from device import Device
from closure import Closure, controls
from lineages import variants, HEAD, sha, verify_program
from schedule import fixed_schedule
from supervise import BASE, emit, BEGIN, UNTIL

PANEL = BASE / 'frozen.json'
assert sha(PANEL.read_text()) == 'aea7adaa5f25c3a6725e51781e854cf478546b8aedd490b1d2f1aab6f347aa0b'


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    tmp.rename(path)


def case(gpu, arm, selected):
    begin = time()
    emit('arm_begin', arm=arm.name)
    p = arm.p
    gpu_data = Closure(gpu, arm.pool, p.starting_values, arm.helpers, arm.fresh, p.value_limit)
    assert all(v in arm.targets or v in arm.helpers for v in arm.values)
    uncut = gpu_data.proof(0, arm.targets)
    deleted = []
    for i, h in enumerate(arm.helpers, 1):
        assert not gpu_data.depth(i, h)
        missing = sorted(v for v in arm.targets if not gpu_data.depth(i, v))
        readers = sorted(arm.children[h])
        direct = [v for v in readers if not gpu_data.depth(i, v)]
        item = dict(helper=h, readers=readers, reader_blocked=direct, missing=missing,
                    raw_blocked=[v for v in direct if not gpu_data.raw(i, v)],
                    new_direct=[v for v in readers if gpu_data.new(i, v)])
        if not missing:
            steps = gpu_data.proof(i, arm.targets)
            assert len(steps) < len(arm.prog)
            program = fixed_schedule(p, [], steps)
            item.update(writes=len(steps), scheduled=program is not None, proof=steps)
            if program is not None:
                checked = verify_program(p, program)
                assert checked.valid and checked.peak_live_regs <= 48
                item.update(peak=checked.peak_live_regs, digest=sha(json.dumps(program)))
                if len(program) < len(selected.get(p.id, arm.prog)):
                    selected[p.id] = program
                    save(gpu.out / 'best.json', selected)
        deleted.append(item)
    record = dict(name=arm.name, no_delete_writes=len(uncut), raw_edges=sum(gpu_data.edges),
                  peak_incoming=max(gpu_data.edges), allocated=gpu_data.allocated,
                  words=gpu_data.words, deletions=deleted, elapsed=time()-begin)
    save(gpu.out / f'{arm.name}.json', record)
    emit('arm_end', arm=arm.name, cases=len(deleted), feasible=sum(not d['missing'] for d in deleted),
         no_delete=len(uncut), edges=sum(gpu_data.edges), elapsed=time()-begin)


def run(gpu):
    arms = variants()
    assert [a.meta for a in arms] == json.loads(PANEL.read_text())
    selected = {}
    start = time()
    for i, arm in enumerate(arms):
        case(gpu, arm, selected)
        if i == 0:
            pilot = time() - start
            projection = pilot * sum((len(a.pool) / len(arm.pool))**3 for a in arms[1:])
            cap = 2 * projection + 8
            assert time()+cap < gpu.deadline
            gpu.deadline = time()+cap
            save(gpu.out / 'deadline', gpu.deadline)
            emit('pilot', seconds=pilot, remaining_s=projection, timeout_s=cap)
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
        if not out.name.startswith('control'):
            run(gpu)
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
