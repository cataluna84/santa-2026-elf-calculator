"""Check recorded GPU intervals against frozen launch and query counts, without CUDA."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'screen01'


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def events(rows, name):
    return [r for r in rows if r['event'] == name]


def one(rows, name):
    item, = events(rows, name)
    return item


def audit():
    probe, main = (lines(ROOT / name) for name in ('control01.log', 'screen01.log'))
    samples = events(probe + main, 'telemetry')
    assert all(not (r['pause'] or r['stop']) for r in samples)
    for lane in (probe, main):
        assert one(lane, 'stopped')['code'] == 0
        assert one(lane, 'controls_passed')['kernels'] == 14
    batches = lines(BASE / 'kernel.jsonl')
    assert len(batches) == one(main, 'released')['kernels']
    started, done = events(main, 'index'), events(main, 'complete')
    assert len(started) == len(done) == 3
    total = 0
    for start, end, label, n in zip(started, done,
                                    ['scored_0106_182', 'scored_0826_65', 'scored_0826_173'],
                                    [380, 356, 340]):
        state = json.loads((BASE / f'{label}.json').read_text())
        assert start['label'] == end['label'] == state['label'] == label
        assert state['queries'] == len(state['calls']) == n
        assert len(set(v for v, _, _ in state['calls'])) == n
        assert state['hits'] == end['hits'] == len(state['certificates']) == 0
        assert state['universe'] == state['kept'] + state['d1_new'] + state['d2_new']
        counts = [0] * n
        for ts, stage, base, width, row, rows, seconds, idle in batches:
            assert seconds < 0.080 and idle >= seconds * 4.99
            if stage != 3 or ts < start['t'] - 0.0001 or ts > end['t'] + 0.0001:
                continue
            for q in range(row, row + rows):
                assert counts[q] == base
                counts[q] += width
        assert counts == state['coverage'] == [state['universe']] * n
        assert sum(counts) == end['attempts']
        total += sum(counts)
        print(label, n, state['universe'], sum(counts), 'intervals OK')
    v = json.loads((BASE / 'verified.json').read_text())
    assert v['valid'] and v['error_count'] == 0 and v['total_score'] == 123757
    assert v['valid_count'] == 1000 and v['peak_live_at_cap_count'] == 53
    if (BASE / 'scratch.csv').exists():
        assert hashlib.sha256((BASE / 'scratch.csv').read_bytes()).hexdigest() == \
            '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'
    print('total lanes', total, 'samples', len(samples), 'peak C', max(t['temp'] for t in samples),
          'peak W', max(t['power'] for t in samples), 'min free MiB', min(t['free'] for t in samples))


if __name__ == '__main__':
    audit()
