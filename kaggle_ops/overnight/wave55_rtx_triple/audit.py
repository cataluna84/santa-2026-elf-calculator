"""Offline interval verification; replay only GPU-selected representative proofs."""
import csv
import hashlib
import json
from pathlib import Path
from math import prod

BASE = Path(__file__).resolve().parent
OUT = BASE / 'screen01'


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def confirm():
    logs = records(BASE / 'screen01.log')
    batches = records(OUT / 'kernel.jsonl')
    plan = json.loads((BASE / 'frozen.json').read_text())
    assert len(plan) == 12 and plan[0]['pid'] == 'scored_0936' and plan[0]['writes'] == [119, 133, 135]
    for name in ('screen01', 'control01'):
        events = records(BASE / (name + '.log'))
        assert any(e['event'] == 'triple_only' and e['verified'] for e in events)
        assert any(e['event'] == 'external_reader' and e['invalid_deletion_rejected'] for e in events)
        assert all(not e['pause'] and not e['stop'] for e in events if e['event'] == 'telemetry')
        assert any(e['event'] == 'stopped' and not e['code'] for e in events)
    output = []
    for i, frozen in enumerate(plan):
        r = json.loads((OUT / f'triple_{i:03}.json').read_text())
        assert all(r[k] == v for k, v in frozen.items())
        start, = [x['t'] for x in logs if x['event'] == 'begin' and x['ix'] == i]
        end, = [x['t'] for x in logs if x['event'] == 'finished' and x['ix'] == i]
        count = [0] * 5
        for ts, stage, base, width, row, rows, wall, sleep in batches:
            assert wall < .08 and sleep >= 4.99 * wall
            if not start - .0001 <= ts <= end + .0001 or stage not in (3, 4, 5):
                continue
            for z in (range(row, row + rows) if stage == 3 else [stage - 1]):
                assert count[z] == base
                count[z] += width
        stats = r['stats']
        assert count[:3] == r['coverage'] == [r['universe']] * 3
        assert count[3] == sum(s['raw'] for s in r['sides'])
        assert count[4] == stats['products'] == prod(s['allowed'] for s in r['sides'])
        assert stats['fresh_all'] == prod(s['fresh'] for s in r['sides'])
        assert stats['independent_strict'] == stats['pair_strict'] == stats['exact_strict'] == 0
        assert stats['extra_without_3way'] + stats['shared_by_all'] == stats['beyond_pair']
        assert stats['min_exact'] is None or stats['min_exact'] >= r['freed']
        output.append(r)
    verdict = json.loads((OUT / 'verified.json').read_text())
    assert verdict['valid'] and verdict['valid_count'] == 1000 and verdict['total_score'] == 123757
    assert verdict['peak_live_at_cap_count'] == 53
    if (OUT / 'scratch.csv').exists():
        assert hashlib.sha256((OUT/'scratch.csv').read_bytes()).hexdigest() == \
            '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'
    print(sum(sum(r['coverage']) for r in output), 'query-value lanes,',
          sum(r['stats']['products'] for r in output), 'triple products')
    return output


def replay(rows):
    from panel import inputs, verify_program
    from proof import fixed_schedule
    from index import equation

    graphs = inputs()
    output = []
    for r in rows:
        g = graphs[r['pid']]
        assert g.describe(r['writes']) == {k: r[k] for k in g.describe(r['writes'])}
        deleted = {g.s + w - 1 for w in r['cone']}
        old = {g.v[i] for i in deleted}
        k = set(g.v) - old
        regs = list(g.p.starting_values) + [None] * (g.p.registers - g.s)
        base = []
        for i, (op, a, b, d) in enumerate(g.orig, g.s):
            if i not in deleted:
                base.append((op, regs[a], regs[b], g.v[i]))
            regs[d] = g.v[i]
        for label, sample in r['examples'].items():
            seen = set(k)
            for op, a, b, x in sample['steps']:
                assert a in seen and b in seen and x not in seen
                assert equation({'+':0, '-':1, '*':3, '/':4}[op], a, b, g.p.value_limit)[-1] == x
                seen.add(x)
            assert set(r['targets']) <= seen
            assert len(seen - k) == sample['exact'] == r['stats'][label]
            program = fixed_schedule(g.p, base, sample['steps'])
            detail = dict(ix=r['ix'], label=label, new_helpers=len(seen - set(g.v)),
                          cost=sample['exact'], freed=r['freed'], scheduled=program is not None)
            if program is not None:
                verdict = verify_program(g.p, program)
                assert verdict.valid and verdict.length == len(g.orig) - r['freed'] + sample['exact']
                detail.update(peak=verdict.peak_live_regs, length=verdict.length,
                              sha256=hashlib.sha256(json.dumps(program).encode()).hexdigest())
            output.append(detail)
    with (BASE / 'replay.json').open('x') as out:
        json.dump(output, out, indent=1)
    print([(r['ix'], r['label'], r['new_helpers'], r.get('length'), r.get('peak')) for r in output])


if __name__ == '__main__':
    rows = confirm()
    if (OUT / 'scratch.csv').exists() and not (BASE / 'replay.json').exists():
        replay(rows)
