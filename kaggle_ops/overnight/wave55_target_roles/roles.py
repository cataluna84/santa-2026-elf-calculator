"""Recorded SSA dependencies only: no candidate generation or optimization."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE.parent
sys.path.insert(0, str(ROOT))
from src.verifier import load_puzzles, verify_program

WARM = RUNS / 'wave55_diagnosis/warm.csv'
GAPS = RUNS / 'wave48_cpu_tw9_public_head100/cohort.csv'
HEAD = ROOT / 'submissions/frontier_merged_head_20261226.csv'
DATA = ROOT / 'data/puzzles.csv'
DIGESTS = {WARM: '210e6af84461f75d32ad612a23dbc270eb70bfa909d191dd526dfc6c510126cc',
           GAPS: '810466bca8aa0c52dbaeea24868328ab3ef63de414bf2fa634bdf06374b46ef2',
           HEAD: '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
           DATA: 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
           ROOT/'src/verifier.py': '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'}


@lru_cache
def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


@lru_cache
def programs(path):
    data = {r['id']: r['program'] for r in rows(path)}
    assert len(data) == len(rows(path))
    return data


def write(name, data):
    if not data:
        return
    with (HERE/name).open('x', newline='') as f:
        out = csv.DictWriter(f, fieldnames=data[0].keys())
        out.writeheader()
        out.writerows(data)


class Graph:
    def __init__(self, puzzle, text):
        prog = json.loads(text)
        check = verify_program(puzzle, prog, program_json=text)
        assert check.valid and check.peak_live_regs <= 48
        self.digest = sha256(json.dumps(prog, separators=(',', ':')).encode()).hexdigest()
        self.ops = check.length
        self.peak = check.peak_live_regs
        self.pid = puzzle.id
        self.start = set(puzzle.starting_values)
        self.required = set(puzzle.targets) - self.start
        self.nodes = {}
        self.w = {}
        self.out = defaultdict(set)
        self.front = {v: {} for v in self.start}
        self.ancestors = {v: set() for v in self.start}
        self.edges = {}
        self.direct = set()
        self.uses = defaultdict(set)
        reg = list(puzzle.starting_values) + [None] * (puzzle.registers-len(puzzle.starting_values))
        for pos, (op, a, b, dest) in enumerate(prog, 1):
            x, y = reg[a], reg[b]
            val = {'+': x+y, '-': x-y, '*': x*y, '/': x//y}[op]
            reg[dest] = val
            if val in self.nodes or val in self.start:
                continue
            if op in '+*' and x > y:
                x, y = y, x
            self.nodes[val] = op, x, y
            self.w[val] = pos
            self.out[x].add(val)
            self.out[y].add(val)
            incoming = {}
            self.ancestors[val] = self.ancestors[x] | self.ancestors[y] | ({x, y} & self.required)
            for parent in {x, y}:
                for t, path in self.front[parent].items():
                    new_path = path + (val,)
                    if t not in incoming or (len(new_path), new_path) < (len(incoming[t]), incoming[t]):
                        incoming[t] = new_path
            if val in self.required:
                for t, path in incoming.items():
                    self.edges[t, val] = path
                    if len(path) == 2:
                        self.direct.add((t, val))
                self.front[val] = {val: (val,)}
            else:
                self.front[val] = incoming
        self.dup = self.ops - len(self.nodes)
        assert self.required.issubset(self.nodes)
        for v in reversed(self.nodes):
            if v in self.required:
                self.uses[v] = {v}
            for u in self.nodes[v][1:]:
                self.uses[u].update(self.uses[v])
        self.nonleaf = {v for v in self.required if self.out[v]}
        self.paid = {a for a,b in self.edges}
        self.dead = [v for v in self.nodes if not self.uses[v]]
        self.links = {(a,b) for b in self.required for a in self.ancestors[b]}
        assert self.edges.keys() <= self.links
        self.sets = set(self.nodes)

    def shape(self):
        return dict(pid=self.pid, ops=self.ops, peak=self.peak, repeats=self.dup,
                    required=len(self.required), nonleaf=len(self.nonleaf), paid=len(self.paid),
                    direct=len(self.direct), edges=len(self.edges), transitive=len(self.links),
                    fanout=sum(len(self.out[v]) > 1 for v in self.paid),
                    leaf_sinks=sum(b not in self.nonleaf for a,b in self.edges),
                    short=sum(len(path)<=4 for path in self.edges.values()),
                    two_users=sum(n>=2 for n in Counter(a for a,b in self.edges).values()),
                    dead=len(self.dead), digest=self.digest)

    def cone(self, chosen):
        return {v for v in self.nodes if self.uses[v] and self.uses[v] <= chosen}


def edge_changes(prev, now, row, details):
    old, new = set(prev.edges), set(now.edges)
    changed = {v for v in prev.sets & now.sets if prev.nodes[v] != now.nodes[v]}
    changed_t = changed & prev.required
    changed_src = changed_t & now.paid
    fresh = now.sets - prev.sets
    removed = prev.sets - now.sets
    exposed = prev.nonleaf & changed_t
    touched = set().union(*(prev.uses[v] for v in changed | removed))
    assert len(changed_t) == int(row['terminal_changes']) and len(exposed) == int(row['changed_nonleaf_targets'])
    assert len(removed) == int(row['removed']) and len(fresh) == int(row['added'])
    assert len(touched) == int(row['affected_first_targets'])
    switched = 0
    for target in prev.required:
        left = {x for x,y in old if y == target}
        right = {x for x,y in new if y == target}
        switched += int(bool(left - right) and bool(right - left))
    for source, dest in sorted(old|new, key=lambda edge: (prev.w[edge[0]], prev.w[edge[1]])):
        edge = source, dest
        left, right = prev.edges.get(edge, ()), now.edges.get(edge, ())
        if not (left != right or source in changed_t or dest in changed_t):
            continue
        details.append(dict(pid=prev.pid, isolated=row['isolated'],
                            old_source=prev.w[source], old_sink=prev.w[dest],
                            new_source=now.w[source], new_sink=now.w[dest],
                            old_path=' '.join(str(prev.w[v]) for v in left),
                            new_path=' '.join(str(now.w[v]) for v in right),
                            old_hops=max(len(left)-1,0), new_hops=max(len(right)-1,0),
                            introduced=int(bool(right) and edge not in prev.links),
                            reversed=int(bool(right) and (dest,source) in prev.links),
                            already_ancestor=int(edge in prev.links),
                            source_rebuilt=int(source in changed_t), sink_rebuilt=int(dest in changed_t),
                            internal_new=len(set(right[1:-1]) & fresh),
                            internal_removed=len(set(left[1:-1]) & removed),
                            source_was_leaf=int(source not in prev.nonleaf)))
    union_new = new-prev.links
    reduced = old-now.links
    return dict(pid=prev.pid, wave=row['wave'], isolated=row['isolated'], before=prev.ops, after=now.ops,
                saving=prev.ops-now.ops, removed=len(removed), added=len(fresh),
                changed_target=len(changed_t), touched=len(touched), old_nonleaf_changed=len(exposed),
                new_nonleaf_changed=len(changed_src), old_paid=len(prev.paid), new_paid=len(now.paid),
                old_edges=len(old), new_edges=len(new), edge_gains=len(new-old), edge_losses=len(old-new),
                added_relation=len(union_new), lost_relation=len(reduced), swapped_predecessors=switched,
                reversed=sum((b,a) in prev.links for a,b in new), direct_gain=len(now.direct-prev.direct),
                gained_paid=len(now.paid-prev.paid), lost_paid=len(prev.paid-now.paid),
                new_from_leaf=sum(a not in prev.nonleaf for a,b in union_new),
                novel_rebuilt=sum(a in changed_t for a,b in union_new),
                paid_changed_and_kept=len(prev.paid & changed_src),
                rerouted=sum(prev.edges[e]!=now.edges[e] for e in old & new),
                old_digest=prev.digest, new_digest=now.digest)


def archive(w, ps):
    pid = w['pid']
    path = ROOT / w['trace']
    base = path.parent.parent
    n = {40:103, 41:100}[int(w['wave'])]
    x = Graph(ps[pid], programs(base / f'init_head_{n}.csv')[pid])
    y = Graph(ps[pid], programs(base / f'lns_final_{n}.csv')[pid])
    trace, = [r for r in json.loads(path.read_text())['puzzles'] if r['id']==pid]
    assert trace['valid'] and not trace.get('error')
    assert (x.ops, y.ops) == (trace['init_ops'], trace['final_ops'])
    assert (x.digest, y.digest) == (w['old_digest'],w['new_digest'])
    assert (x.dup, y.dup) == (int(w['old_repeats']), int(w['new_repeats']))
    assert int(w['isolated']) == int(trace['lns_strict_wins']==1 and not trace['post_warm_wins']
                                    and not trace['lns_lateral_hops'] and not trace['lns_peak_wins'])
    return x,y


def main():
    assert __debug__ and len(os.sched_getaffinity(0)) == 1 and os.getpriority(os.PRIO_PROCESS, 0)>=12
    signal.alarm(15)
    for path,digest in DIGESTS.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
    ps = load_puzzles(DATA)
    data, details, exposure = [], [], []
    for w in rows(WARM):
        x, y = archive(w, ps)
        if not (x.dup or y.dup):
            data.append(edge_changes(x,y,w,details))
    assert len(data)==43 and len(rows(WARM))==54
    for entry in rows(GAPS):
        if entry['group'] != 'slack':
            continue
        pid = entry['puzzle_id']
        graph = Graph(ps[pid], programs(HEAD)[pid])
        assert graph.ops == int(entry['head_ops']) and graph.peak == int(entry['head_peak'])
        exposure.append(dict(**graph.shape(), slack=int(entry['slack_ops'])))
    assert len(exposure)==42 and sum(r['slack'] for r in exposure)==58
    write('transitions.csv', data)
    write('edges.csv', details)
    write('gaps.csv', exposure)
    for group in (data,[r for r in data if r['isolated']=='1']):
        print(len(group),{k:sum(bool(r[k]) for r in group) for k in list(data[0])[9:-2]})
    print('gaps', {k:(sum(r[k] for r in exposure),sum(bool(r[k]) for r in exposure))
                   for k in list(exposure[0])[3:-2]})


if __name__ == '__main__':
    main()
