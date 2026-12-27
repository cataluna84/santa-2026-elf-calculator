"""Summarize recorded device closures without testing any new arithmetic."""
import csv
from collections import Counter
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / 'screen01'


def file(path):
    return json.loads(path.read_text())


def csvfile(name, rows):
    with (BASE / name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check():
    logs = [json.loads(l) for l in (BASE / 'screen01.log').read_text().splitlines()]
    calls = [json.loads(l) for l in (OUT / 'kernel.jsonl').read_text().splitlines()]
    health = [r for r in logs if r['event'] == 'telemetry']
    assert not any(r['pause'] or r['stop'] for r in health)
    frozen = file(BASE/'frozen.json')
    assert len(frozen) == 15
    for arm in frozen:
        name = f"{arm['pid']}_{arm['variant']}"
        start, = [r['t'] for r in logs if r.get('arm') == name and r['event'] == 'arm_begin']
        end, = [r['t'] for r in logs if r.get('arm') == name and r['event'] == 'arm_end']
        total, rounds = 0, 0
        for t, stage, offset, width, _, height, wall, idle in calls:
            if not start - .0001 <= t <= end + .0001:
                continue
            assert wall < .08 and idle >= 4.99 * wall
            if not stage:
                assert offset == total
                total += width
            else:
                assert offset == rounds and width == 256
                rounds += height
        assert total == arm['pool']**2 and rounds == arm['helpers'] + 1
    verdict = file(OUT/'verified.json')
    assert verdict['valid_count'] == 1000 and verdict['valid'] and verdict['peak_live_at_cap_count'] == 53
    assert verdict['total_score'] == 123757
    print('arm-level coverage', len(frozen), sum(x['helpers'] for x in frozen))


def summary():
    from lineages import variants
    parents = variants()
    assert [arm.meta for arm in parents] == file(BASE/'frozen.json')
    armrows, detailed, comparisons, shared = [], [], [], []
    heads = {}
    for arm in parents:
        r = file(OUT/f'{arm.name}.json')
        n = len(arm.pool)
        assert len(r['words']) == n*(len(arm.helpers)+1)
        assert r['no_delete_writes'] == len(arm.prog)
        items = r['deletions']
        assert [d['helper'] for d in items] == arm.helpers
        totals = Counter()
        observed = {}
        for row, d in enumerate(items, 1):
            codes = r['words'][n*row:n*(row+1)]
            blocked = set(d['reader_blocked'])
            absent = set(d['raw_blocked'])
            missing = set(d['missing'])
            x = d['helper']
            assert not (codes[arm.index[x]] & 511)
            assert missing == {v for v in arm.targets if not codes[arm.index[v]] & 511}
            assert blocked == {v for v in arm.children[x] if not codes[arm.index[v]] & 511}
            assert absent == {v for v in blocked if not (codes[arm.index[v]] >> 9) & 2047}
            assert set(d['new_direct']) == {v for v in arm.children[x] if codes[arm.index[v]] >> 20}
            detail = dict(tests=1, all_raw=int(not absent), all_readers=int(not blocked),
                          all_targets=int(not missing), one_missing=int(len(missing) == 1),
                          reader_slots=len(d['readers']), zero_raw=len(absent),
                          blocked_despite_raw=len(blocked - absent),
                          reader_reached=len(d['readers'])-len(blocked),
                          direct_fresh=len(d['new_direct']), target_losses=len(missing))
            totals.update(detail)
            detailed.append(dict(arm=arm.name, write=arm.values.index(x)+1, **detail))
            observed[x] = (codes, d)
        armrows.append(dict(arm=arm.name, **dict(totals)))
        if arm.variant == 'head':
            heads[arm.p.id] = arm, observed
            continue
        original, baseline = heads[arm.p.id]
        outside = set(original.values)
        if arm.variant.startswith('triple'):
            proof = file(BASE.parent / 'wave55_rtx_triple' / 'screen01' /
                         f"triple_{int(arm.variant[-1]):03}.json")
            outside -= {original.values[j-1] for j in proof['cone']}
        contrast = Counter()
        for x, (codes, after) in observed.items():
            if x not in baseline:
                continue
            _, before = baseline[x]
            old_readers, lost = set(before['readers']), set(before['reader_blocked'])
            covered = old_readers & arm.index.keys()
            reachable = {v for v in covered if codes[arm.index[v]] & 511}
            restored = lost & reachable
            first_hop = {v for v in restored if codes[arm.index[v]] >> 20}
            fewer = set(before['missing']) - set(after['missing'])
            extra = set(after['missing']) - set(before['missing'])
            same = original.parents[x] == arm.parents[x]
            delta = dict(shared=1, outside=int(x in outside), unchanged_parent=int(same),
                         old_reader_slots=len(old_readers), old_reader_absent=len(old_readers-covered),
                         common_readers=len(covered), blocked_in_head=len(covered & lost),
                         restored=len(restored), restored_new_direct=len(first_hop),
                         restored_all=int(old_readers == reachable and bool(lost)),
                         old_missing_some=int(bool(old_readers-covered)),
                         old_full_new_pool=int(old_readers == reachable),
                         same_readers=int(old_readers == set(after['readers'])),
                         restores_any_target=int(bool(fewer)), loses_any_target=int(bool(extra)),
                         targets_back=len(fewer), target_losses=len(extra),
                         newly_all_targets=int(bool(before['missing']) and not after['missing']))
            contrast.update(delta)
            shared.append(dict(alternative=arm.name, head_write=original.values.index(x)+1,
                               alt_write=arm.values.index(x)+1, **delta))
        comparisons.append(dict(alternative=arm.name, **dict(contrast)))
    csvfile('arms.csv', armrows)
    csvfile('helpers.csv', detailed)
    csvfile('comparison.csv', comparisons)
    csvfile('shared.csv', shared)
    for rows in (armrows, comparisons):
        print(dict(sum((Counter({k: v for k, v in row.items() if isinstance(v, int)}) for row in rows), Counter())))
    for r in comparisons:
        print(r['alternative'], *(r[k] for k in ('shared', 'outside', 'common_readers', 'restored',
              'restored_new_direct', 'restored_all', 'targets_back', 'target_losses', 'newly_all_targets')))


if __name__ == '__main__':
    check()
    if (OUT / 'scratch.csv').exists() and not (BASE / 'arms.csv').exists():
        summary()
