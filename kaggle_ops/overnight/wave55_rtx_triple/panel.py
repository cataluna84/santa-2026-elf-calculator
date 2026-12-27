"""Metadata-only panel, never builds candidate values or tests arithmetic."""
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT / 'kaggle_ops/wave49_panel'))
sys.path.insert(0, str(ROOT))
COHORT = ROOT / 'runs/wave48_cpu_tw9_public_head100/cohort.csv'
PUZZLES = ROOT / 'data/puzzles.csv'
HEAD = ROOT / 'submissions/frontier_merged_head_20261226.csv'
INPUTS = {PUZZLES: 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
          HEAD: '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
          ROOT / 'src/verifier.py': '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106',
          ROOT / 'kaggle_ops/wave49_panel/frozen_graph.py': 'bb611def4792dbc9951d697ab070d74892f0f4ca9be75e138f522ab6e10aabb9',
          COHORT: '810466bca8aa0c52dbaeea24868328ab3ef63de414bf2fa634bdf06374b46ef2'}
for path, digest in INPUTS.items():
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
from frozen_graph import graph
from src.verifier import verify_program, load_puzzles


class Graph:
    def __init__(self, p, prog):
        v, s, parents, children, targets = graph(p, prog)
        result = verify_program(p, prog)
        assert result.valid
        self.orig, self.p, self.v, self.s = prog, p, v, s
        self.length = len(v) - s
        self.distinct = len(set(v)) == len(v)
        self.leaves = sorted(x for x in targets if not children[x])
        self.parents, self.children, self.targets = parents, children, targets
        self.freed = defaultdict(list)
        # A kept target (even if transient) blocks reclamation of all its parents.
        users = [set() for _ in v]
        for i in range(len(v) - 1, s - 1, -1):
            if i in targets:
                users[i].add(i)
            if not users[i]:
                users[i].add(-1)
            if 1 <= len(users[i]) <= 3:
                self.freed[tuple(sorted(users[i]))].append(i)
            for a in parents[i]:
                users[a].update(users[i])

    def valid(self, selection, deleted):
        return (all(i in self.leaves for i in selection) and set(selection) <= deleted and
                all(i >= self.s and self.children[i] <= deleted for i in deleted) and
                not (deleted - set(selection)) & self.targets)

    def closure(self, selected):
        cone, stack = set(selected), list(selected)
        assert all(x in self.leaves for x in selected)
        while stack:
            for i in self.parents[stack.pop()]:
                if i >= self.s and i not in self.targets and self.children[i] <= cone and i not in cone:
                    cone.add(i)
                    stack.append(i)
        assert self.valid(selected, cone)
        predicted = set()
        for size in range(1, len(selected) + 1):
            for key in combinations(sorted(selected), size):
                predicted.update(self.freed.get(key, ()))
        assert cone == predicted
        return cone

    def describe(self, writes):
        nodes = sorted(w + self.s - 1 for w in writes)
        assert len(nodes) == len(set(nodes)) == 3
        cone = self.closure(nodes)
        solo = [len(self.closure([i])) for i in nodes]
        pair = [len(self.closure([a, b])) - solo[nodes.index(a)] - solo[nodes.index(b)]
                for a, b in combinations(nodes, 2)]
        triple = len(cone) - sum(solo) - sum(pair)
        assert triple >= 0
        return dict(pid=self.p.id, writes=sorted(writes), bits=[self.v[i].bit_length() for i in nodes],
                    solo=solo, pair=pair, triple=triple, freed=len(cone), kept=len(self.v)-len(cone),
                    cone=sorted(i-self.s+1 for i in cone), cap_bits=self.p.value_limit.bit_length())


def external_control():
    test = Graph.__new__(Graph)
    test.s = 1
    test.targets = {2, 3, 4, 5}
    test.leaves = [2, 3, 4, 5]
    test.parents = [(), (0,), (1,), (1,), (1,), (1,)]
    test.children = [{1}, {2, 3, 4, 5}, set(), set(), set(), set()]
    test.freed = {(i,): [i] for i in test.leaves}
    assert test.closure([2, 3, 4]) == {2, 3, 4}
    assert not test.valid([2, 3, 4], {1, 2, 3, 4})

def inputs():
    with COHORT.open() as f:
        ids = {r['puzzle_id']: int(r['slack_ops']) for r in csv.DictReader(f) if r['group'] == 'slack'}
    assert len(ids) == 42 and sum(ids.values()) == 58
    puzzles = load_puzzles(PUZZLES)
    with HEAD.open() as f:
        return {r['id']: Graph(puzzles[r['id']], json.loads(r['program']))
                for r in csv.DictReader(f) if r['id'] in ids}
