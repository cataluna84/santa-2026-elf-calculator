"""Match by target widths and joint structural release only, before device use."""
from hashlib import sha256
from itertools import combinations
import json

from panel import BASE, inputs, external_control

external_control()
graphs = inputs()
discovery = graphs['scored_0936'].describe([119, 133, 135])
print('primary', discovery)
catalog = []
for pid, graph in graphs.items():
    if not graph.distinct:
        continue
    # Require two pair links or at least one true triple-only dependency.
    links = {key for key in graph.freed if len(key) == 2 and all(x in graph.leaves for x in key)}
    connected = {tuple(sorted(set(a + b))) for a, b in combinations(links, 2) if set(a) & set(b)}
    connected.update(key for key in graph.freed if len(key) == 3 and all(x in graph.leaves for x in key))
    for triple in sorted(connected):
        row = graph.describe([i-graph.s+1 for i in triple])
        if row == discovery:
            continue
        distance = max(abs(a-b) for a, b in zip(sorted(row['bits']), sorted(discovery['bits'])))
        release = abs(row['freed'] - discovery['freed'])
        if distance <= 4 and release <= 3:
            catalog.append((release + distance, release, distance, row))
catalog.sort(key=lambda item: (*item[:3], item[3]['pid'], item[3]['writes']))
print('eligible matched', len(catalog))
items = [discovery]
for quota in range(1, 12):
    for *_, row in catalog:
        if len(items) < 12 and row not in items and sum(i['pid'] == row['pid'] for i in items) < quota:
            items.append(row)
assert len(items) > 1
for row in items[1:]:
    print(row['pid'], row['writes'], row['bits'], row['freed'], row['pair'], row['triple'], row['kept'])
path = BASE / 'frozen.json'
with path.open('x') as f:
    json.dump(items, f, indent=1)
    f.write('\n')
print(sha256(path.read_bytes()).hexdigest())
