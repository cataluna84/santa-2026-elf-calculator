"""Independently check only the remote worker's recorded dead-end examples."""
from inputs import HERE,packet,check,write
import json
import signal

signal.alarm(10)
check()
report=json.loads((HERE/'outputs/evidence.json').read_text())['actual']
graph={i:{18 if a==139 else a for a in parents} for i,parents in enumerate(packet()['parents'],1) if i!=139}
from_mask=lambda mask:{106+j for j in range(24) if (mask>>j)&1}
proof=[]
for level in report['levels']:
    if not level['dead']:
        continue
    done=from_mask(level['example'])
    ready=from_mask(level['options'])
    assert len(done)==level['k']
    have={-1,-2}|set(range(1,106))|done
    assert all(graph[v]<=have for v in done)
    remaining=graph.keys()-have
    assert ready=={n for n in remaining if n<=129 and graph[n]<=have}
    live=set.union(*(graph[v] for v in remaining))&have
    assert len(live)==level['live']==48
    obstruction={}
    for i in sorted(ready):
        later={v:sorted(k for k in remaining if k!=i and v in graph[k]) for v in graph[i]}
        assert all(later.values())
        obstruction[i]=later
    proof.append(dict(k=level['k'],completed=sorted(done),live=len(live),ready=sorted(ready),
                      also_read_by=obstruction))
assert len(proof)==sum(bool(r['dead']) for r in report['levels'])
write(HERE/'frontier.json',proof)
print(json.dumps(proof))
