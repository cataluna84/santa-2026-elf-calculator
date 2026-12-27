"""Offline verification of E-03 launch records. Does not invoke a GPU."""
from pathlib import Path
import csv
import hashlib
import json

base = Path(__file__).resolve().parent
plan = base / 'frozen.json'
assert hashlib.sha256(plan.read_bytes()).hexdigest() == '9ecdf1ed872b704194e2dc8e48c494aa04db3791661afc2f599ea5efbbb48e5b'
panel = json.loads(plan.read_text())
cases, health, expenses = {}, [], []
for run in ['control01', 'screen01', 'screen02', 'screen03']:
    logs = [json.loads(l) for l in (base / (run + '.log')).read_text().splitlines() if l.startswith('{')]
    batches = [json.loads(l) for l in (base / run / 'kernel.jsonl').read_text().splitlines()]
    health.extend(r for r in logs if r['event'] == 'telemetry')
    final, = [r for r in logs if r['event'] == 'stopped']
    assert final['code'] == int(run == 'screen01')
    expenses.append(final['seconds'])
    release, = [r for r in logs if r['event'] == 'released']
    assert len(batches) == release['kernels']
    assert all(r[6] < .080 and r[7] >= 4.99 * r[6] for r in batches)
    assert all(any(r['event'] == name for r in logs)
               for name in ('controls_passed', 'joint_controls_passed'))
    begin = {r['ix']: r['t'] for r in logs if r['event'] == 'begin'}
    for path in sorted((base / run).glob('pair_*.json')):
        record = json.loads(path.read_text())
        ix = record['ix']
        assert ix not in cases
        assert all(record[k] == v for k, v in panel[ix].items())
        cases[ix] = record
        end, = [r['t'] for r in logs if r['event'] == 'finished' and r['ix'] == ix]
        progress = [0, 0, 0, 0]
        for ts, stage, start, width, row, height, takes, idle in batches:
            if ts < begin[ix] - 0.0001 or ts > end + 0.0001 or stage < 3:
                continue
            indices = range(row, row + height) if stage == 3 else [stage - 2]
            for index in indices:
                assert progress[index] == start, (run, ix, stage, start, progress)
                progress[index] += width
        left, right = record['sides']
        product = left['fresh'] * right['fresh']
        assert progress == [record['universe']] * 2 + [left['raw'] + right['raw'], product]
        assert record['coverage'] == progress[:2]
        for side in (left, right):
            assert sum(v for k, v in side.items() if k != 'raw') == side['raw']
        s = record['stats']
        assert s['products'] == s['disjoint'] + s['any_overlap'] == product
        assert s['common'] + s['no_common'] == product
        assert s['all_strict'] == s['common_strict'] == s['independent_strict'] == len(record['witnesses']) == 0
        assert s['min_common'] is None or s['min_common'] > record['freed']
        assert s['min_no_common_exact'] is None or s['min_no_common_exact'] >= record['freed']
assert sorted(cases) == list(range(24)) + [i for i, r in enumerate(panel)
                                           if i >= 24 and max(r['bits']) <= 40 and r['freed'] >= 6]
assert not any(r['pause'] or r['stop'] for r in health)
print(len(cases), 'cases covered exactly,', len(health), 'telemetry readings,',
      round(sum(expenses), 3), 'seconds of host job time')
print('signed joins', sum(sum(r['coverage']) for r in cases.values()),
      'products', sum(r['stats']['products'] for r in cases.values()),
      'fresh common', sum(r['stats']['common'] for r in cases.values()))
with (base / 'pairs.csv').open('w', newline='') as f:
    w = csv.writer(f)
    columns = ('products', 'disjoint', 'common', 'min_independent', 'min_disjoint',
               'min_isolated', 'min_common', 'min_no_common_exact', 'all_strict')
    w.writerow(['ix', 'pid', 'a', 'b', 'joint', 'freed', 'raw_a', 'raw_b', 'fresh_a', 'fresh_b', *columns])
    for ix, r in cases.items():
        w.writerow([ix, r['pid'], r['a'], r['b'], r['joint'], r['freed'],
                    *[v[c] for c in ('raw', 'fresh') for v in r['sides']], *[r['stats'][k] for k in columns]])
verified = json.loads((base / 'screen03/verified.json').read_text())
assert verified['valid_count'] == verified['expected_count'] == 1000
assert verified['error_count'] == 0 and verified['peak_live_at_cap_count'] == 53
assert verified['total_score'] == 123757
scratch = base / 'screen03/scratch.csv'
if scratch.exists():
    assert hashlib.sha256(scratch.read_bytes()).hexdigest() == '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'
