"""Costs and shape of recorded dependency cuts only, without solving."""
from exposure import boundary, exposure, sides
from roles import (DATA, DIGESTS, GAPS, HEAD, WARM, Graph, archive, load_puzzles,
                   os, programs, rows, sha256, signal, write)


def inside(g, scope, v):
    if v not in scope:
        return set()
    _, x, y = g.nodes[v]
    return {v} | inside(g, scope, x) | inside(g, scope, y)


def describe(g, source, dependent, third):
    scope, external = boundary(g, {source, dependent, third})
    assert not external
    side, = [v for _, _, v in sides(g, g.edges[source, dependent]) if v in scope]
    roots = [source, third, side]
    parts = [inside(g, scope, x) for x in roots]
    paid = set(g.edges[source, dependent][1:])
    assert not paid & set.union(*parts) and len(paid) == 2
    assert set.union(*parts) | paid == scope
    return scope, roots, parts


def sizes(g, part, root):
    op, x, y = g.nodes[root]
    if x in part and y in part:
        return None
    branch = x if x in part else y
    _, a, b = g.nodes[branch]
    return op, sorted((len(inside(g, part, a)), len(inside(g, part, b))))


if __name__ == '__main__':
    assert __debug__ and len(os.sched_getaffinity(0)) == 1 and os.getpriority(os.PRIO_PROCESS, 0) >= 12
    signal.alarm(15)
    for path, digest in DIGESTS.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
    ps = load_puzzles(DATA)
    witness, = [row for row in rows(WARM) if row['pid'] == 'scored_0209']
    old, new = archive(witness, ps)
    cases = [old] + [Graph(ps[e['puzzle_id']], programs(HEAD)[e['puzzle_id']])
                     for e in rows(GAPS) if e['group'] == 'slack']
    records = []
    for g in cases:
        idx = {i: v for v, i in g.w.items()}
        for p in exposure(g):
            if p['signs'] != '-+' or p['internal_sides'] != 1:
                continue
            a, b = idx[p['old_source']], idx[p['old_sink']]
            for label in p['companion_writes'].split():
                c = idx[int(label)]
                scope, roots, parts = describe(g, a, b, c)
                pair, extra = boundary(g, {a, b})
                companion, extra2 = boundary(g, {c})
                assert not extra and not extra2 and g.out[b] == set()
                if g is old and label == '217':
                    after, roots2, parts2 = describe(new, b, a, c)
                    assert g.sets - scope == new.sets - after
                    assert roots[2] == roots2[2] and [len(s) for s in parts2] == [6, 6, 3]
                    assert sum(map(len, parts2)) + 2 == len(after) == 17
                    shape = [sizes(new, d, v) for d, v in zip(parts2, roots2)]
                    assert shape[:2] == [('-', [2, 2]), ('+', [2, 2])]
                    print('0209 new root costs, before two reverse writes:', [len(s) for s in parts2], shape)
                records.append(dict(sample='historical' if g is old else 'head', pid=g.pid,
                                    source=g.w[a], sink=g.w[b], third=g.w[c],
                                    side=g.w[roots[2]], side_position=[v for _, _, v in sides(g, g.edges[a,b])].index(roots[2])+1,
                                    pair_cost=len(pair), third_exclusive=len(companion),
                                    shared=len(scope - pair - companion), external=0, cost=len(scope),
                                    strict_budget_before_final_two=len(scope)-3))
    assert len(records) == 5
    write('cuts.csv', records)
    print(records)
