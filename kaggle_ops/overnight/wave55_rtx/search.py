import csv
import hashlib
import json
from pathlib import Path
import signal
import sys
from time import time

from device import Device, U
from index import Index, controls
from supervise import BASE, emit, BEGIN, UNTIL
import proof


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.rename(path)


def run(gpu, cases):
    selected = {}
    for case_no, cut in enumerate(cases):
        enter = time()
        n = len(cut.calls)
        idx = Index(gpu, cut.k, cut.p.value_limit, cut.queries)
        built = time()
        meta = dict(label=cut.label, target=cut.target, cone=cut.cone,
                    limit=cut.p.value_limit, kept=len(cut.k),
                    k_sha256=hashlib.sha256(json.dumps(cut.k).encode()).hexdigest(),
                    d1_new=idx.one - idx.n, d2_new=idx.total - idx.one,
                    universe=idx.total, max_spin=idx.spin, allocation=gpu.used,
                    build_s=built - enter, queries=n, distinct=len(set(cut.queries)))
        emit('index', **meta)
        first = 0
        if case_no == 0:
            first = 48
            idx.scan(0, first)
            while time() - enter < 30 and first < n:
                seconds = time() - built
                if seconds * 1076 / first < 110:
                    break
                more = min(n, first + 8)
                idx.scan(first, more)
                first = more
            sample = time() - built
            projection = (1076 - first) * sample / first + 2 * (built - enter)
            allowance = 2 * projection + 12
            if time() + allowance >= gpu.deadline:
                raise RuntimeError('Projection does not fit')
            gpu.deadline = time() + allowance
            save(gpu.out / 'deadline', gpu.deadline)
            emit('pilot', sampled=first, seconds=sample, build_s=built - enter,
                 projected_remaining_s=projection, remaining_timeout_s=allowance)
        checkpoint = gpu.out / f'{cut.label}.json'
        for start in range(first, n, 32):
            covered = idx.scan(start, min(n, start + 32))
            save(checkpoint, dict(**meta, calls=cut.calls, coverage=covered))
        covered = gpu.read(idx.coverage, U, n)
        assert covered == [idx.total] * n
        scan_s = time() - built
        results = []
        for hit in idx.witnesses():
            result, program = cut.check(hit)
            results.append(result)
            if program is not None and len(program) < len(selected.get(cut.p.id, cut.original)):
                selected[cut.p.id] = program
                save(gpu.out / 'best.json', selected)
        summary = dict(scan_s=scan_s, hits=len(results), scheduled=sum(v['scheduled'] for v in results),
                       attempts=n * idx.total)
        save(checkpoint, dict(**meta, **summary, calls=cut.calls, coverage=covered, certificates=results))
        emit('complete', label=cut.label, **summary)
        gpu.report('safety')
    if not selected:
        (gpu.out / 'scratch.csv').write_bytes(proof.FROZEN.read_bytes())
    else:
        with proof.FROZEN.open(newline='') as f, (gpu.out / 'scratch.csv').open('x', newline='') as out:
            writer = csv.writer(out)
            for pid, program in csv.reader(f):
                if pid in selected:
                    program = json.dumps(selected[pid], separators=(',', ':'))
                writer.writerow([pid, program])


def main():
    out, deadline = Path(sys.argv[1]), float(sys.argv[2])
    assert __debug__ and deadline < UNTIL and deadline <= float(BEGIN.read_text()) + 3600
    assert out.parent == BASE and time() + 60 < deadline
    signal.setitimer(signal.ITIMER_REAL, deadline - time())
    proof.controls()
    cases = proof.cases()
    gpu = Device(out, deadline)
    try:
        controls(gpu)
        if not out.name.startswith('control'):
            run(gpu, cases)
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
