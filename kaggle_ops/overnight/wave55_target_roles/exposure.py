"""Metadata on immutable recorded paths. No alternate recipes are generated."""
from collections import Counter, defaultdict
from hashlib import sha256
import os
import signal
from roles import (DATA, DIGESTS, GAPS, HEAD, WARM, Graph, archive,
                   load_puzzles, programs, rows, write)


def closed(g):
    support, by_targets = defaultdict(set), defaultdict(set)
    for v in reversed(g.nodes):
        if v in g.required:
            support[v].add(v)
        by_targets[frozenset(support[v])].add(v)
        for a in g.nodes[v][1:]:
            support[a].update(support[v])
    return support, by_targets


def sides(g, path):
    answer = []
    for a, v in zip(path, path[1:]):
        op,l,r = g.nodes[v]
        if a == l == r:
            return []
        assert a == l or a == r
        answer.append((op, a==l, r if a==l else l))
    return answer


def simple(ops):
    return bool(ops) and all(op=='+' or (op=='-' and left) for op,left,v in ops)


def boundary(g, group):
    # Reverse walk through the actual consumers, never a hypothetical formula.
    pending = list(group)
    nodes = set(group)
    while pending:
        item = pending.pop()
        for parent in g.nodes[item][1:]:
            if parent in g.nodes and parent not in nodes and parent not in g.required and g.out[parent] <= nodes:
                nodes.add(parent)
                pending.append(parent)
    external = {v for v in nodes if g.out[v] - nodes}
    return nodes, external


def exposure(g):
    profiles = []
    support, groups = closed(g)
    for (a,b), path in sorted(g.edges.items(), key=lambda kv:(g.w[kv[0][0]], g.w[kv[0][1]])):
        # Old dependency is isolated only when its interior and source have
        # a single original reader and the latter target is not needed again.
        if g.out[b] or not all(len(g.out[t]) == 1 for t in path[:-1]):
            continue
        ops = sides(g,path)
        if not simple(ops):
            continue
        assert support[a] == {a,b}
        span = {a,b}
        cone, ext = boundary(g,span)
        assert not ext and cone == groups[frozenset(span)] | groups[frozenset({b})]
        side = {v for _,_,v in ops}
        if len(side) != len(ops) or side & set(path):
            continue
        crossing = {t for touched in groups if len(touched) == 3 and touched >= span
                    for t in touched - span if not g.out[t] and groups[touched]}
        profiles.append(dict(pid=g.pid, old_source=g.w[a], old_sink=g.w[b], hops=len(path)-1,
                             signs=''.join(op for op,_,_ in ops), freed_pair=len(cone),
                             internal_sides=len(side & cone), companion_count=len(crossing),
                             companion_writes=' '.join(str(i) for i in sorted(g.w[t] for t in crossing))))
    return profiles


def reversal(a,b,w):
    result = []
    for (later, earlier), new_path in b.edges.items():
        if (earlier,later) not in a.links:
            continue
        old_path = a.edges[earlier,later]
        p,q = sides(a,old_path),sides(b,new_path)
        exact = (simple(p) and simple(q) and
                 sorted(({'-':'+','+':'-'}[op],v) for op,_,v in p) == sorted((op,v) for op,_,v in q))
        oldpair,ext = boundary(a,{earlier,later})
        changed = {t for t in a.required if a.nodes[t]!=b.nodes[t]}
        oldscope,e1 = boundary(a,changed)
        newscope,e2 = boundary(b,changed)
        inpath = [v for _,_,v in p]
        result.append(dict(pid=a.pid, isolated=w['isolated'], old_source=a.w[earlier],
                           old_sink=a.w[later], old_hops=len(p), new_hops=len(q),
                           ordered_side_identity=int(exact and inpath==[v for _,_,v in q]),
                           same_signed_offsets=int(exact), old_pair_closed=int(not ext),
                           old_pair_region=len(oldpair), side_terms_in_old_pair=len(set(inpath)&oldpair),
                           old_full_region=len(oldscope), new_full_region=len(newscope),
                           changed_targets=len(changed), old_scope_external=len(e1), new_scope_external=len(e2)))
        if a.pid == 'scored_0209':
            assert tuple(a.w[x] for x in old_path) == (219,224,225)
            assert tuple(b.w[x] for x in new_path) == (220,223,224)
            assert exact and [a.w[x] for x in inpath] == [223,46] and [b.w[x] for x in inpath]==[198,57]
            assert len(changed)==3 and not e1 and not e2
            assert a.sets-oldscope == b.sets-newscope
            assert all(a.nodes[v]==b.nodes[v] for v in a.sets-oldscope)
            assert (len(oldscope),len(newscope)) == (18,17)
            assert len(a.sets-b.sets)==13 and len(b.sets-a.sets)==12
            print('0209 matched profile', [r for r in exposure(a) if r['old_source']==219])
    return result


if __name__ == '__main__':
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    signal.alarm(15)
    for path,digest in DIGESTS.items():
        assert sha256(path.read_bytes()).hexdigest()==digest
    ps = load_puzzles(DATA)
    turns = []
    for w in rows(WARM):
        if int(w['old_repeats'])+int(w['new_repeats']):
            continue
        a,b=archive(w,ps)
        turns.extend(reversal(a,b,w))
    records = []
    for entry in rows(GAPS):
        if entry['group']=='slack':
            pid=entry['puzzle_id']
            g=Graph(ps[pid], programs(HEAD)[pid])
            assert not g.dup and not g.dead
            records.extend(exposure(g))
    write('reversals.csv',turns)
    write('signed_paths.csv',records)
    print('reversals',len(turns),'same offsets',sum(r['same_signed_offsets'] for r in turns))
    print('hops', Counter(r['hops'] for r in records))
    for n in (1,2,3):
        q=[r for r in records if r['hops']==n]
        print(n,len(q),len({r['pid'] for r in q}),sum(bool(r['internal_sides']) for r in q),
              sum(bool(r['companion_count']) for r in q))
