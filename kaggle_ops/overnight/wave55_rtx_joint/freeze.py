from collections import Counter
import hashlib
import json

from panel import BASE, inputs


def choose(graphs):
    # Preselect using structure, not any experiment output. No arithmetic pool
    # is built or searched by the selector.
    catalog = [row for graph in graphs.values() if graph.distinct for row in graph.summary()]
    joint = [r for r in catalog if r['joint']]
    priority = sorted(graphs, key=lambda pid: (graphs[pid].p.value_limit.bit_length(),
                                               -graphs[pid].length, pid))
    low = [pid for pid in priority if graphs[pid].p.value_limit.bit_length() <= 48]
    diverse = low + [p for p in ('scored_0964', 'scored_0269', 'scored_0826',
                                 'scored_0255', 'scored_0993', 'scored_0106') if p not in low]
    rows = []

    def rank(row):
        return (max(row['bits']), -row['freed'], -row['joint'], row['a'], row['b'])

    def take(pid, category):
        pool = [r for r in (joint if category != 'compact' else catalog)
                if r['pid'] == pid and r['freed'] >= 5 and r not in rows]
        if not pool:
            return
        if category == 'deep':
            candidate = min(pool, key=lambda r: (-r['freed'], -r['joint'], rank(r)))
        elif category == 'compact':
            candidate = min(pool, key=lambda r: (max(r['bits']), sum(r['bits']), rank(r)))
        else:
            candidate = min(pool, key=lambda r: (r['freed'] < 7, rank(r)))
        rows.append(candidate)

    for pid in diverse:
        take(pid, 'deep' if graphs[pid].p.value_limit.bit_length() > 54 else 'balanced')
    for pid in priority:
        if pid not in diverse and len(rows) < 18:
            take(pid, 'balanced')
    compact = sorted(graphs, key=lambda pid: (min(max(r['bits']) for r in catalog
                                                 if r['pid'] == pid and r['freed'] >= 5), pid))
    for pid in compact:
        if len(rows) < 24:
            take(pid, 'compact')
    rows.sort(key=lambda row: -row['kept'])
    assert len(rows) == 24
    # Freeze reserve order separately to prevent selecting on match outcomes.
    for category in ('compact', 'balanced', 'deep'):
        for pid in priority:
            take(pid, category)
    for item in sorted(joint, key=rank):
        if item not in rows and item['freed'] >= 6 and len(rows) < 256:
            rows.append(item)
    for item in rows:
        graphs[item['pid']].cut(item)
    assert len(rows) <= 256
    print('eligible', len(catalog), 'joint', len(joint), 'selected', len(rows))
    return rows


if __name__ == '__main__':
    items = choose(inputs())
    path = BASE / 'frozen.json'
    with path.open('x') as f:
        f.write(json.dumps(items, indent=1) + '\n')
    print('digest', hashlib.sha256(path.read_bytes()).hexdigest())
    for r in items[:24]:
        print(r['pid'], r['a'], r['b'], r['bits'], r['kept'], r['freed'], r['joint'])
    print(Counter(r['pid'] for r in items[:24]))
