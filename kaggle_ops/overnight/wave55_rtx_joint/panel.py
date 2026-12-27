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
            if 1 <= len(users[i]) <= 2:
                self.freed[tuple(sorted(users[i]))].append(i)
            for a in parents[i]:
                users[a].update(users[i])

    def summary(self):
        for a, b in combinations(self.leaves, 2):
            na = len(self.freed[a,])
            nb = len(self.freed[b,])
            joint = len(self.freed.get((a, b), ()))
            released = na + nb + joint
            if released < 4:
                continue
            yield dict(pid=self.p.id, a=a - self.s + 1, b=b - self.s + 1,
                       private=[na, nb], joint=joint, freed=released,
                       kept=len(self.v) - released, cap_bits=self.p.value_limit.bit_length(),
                       bits=[self.v[a].bit_length(), self.v[b].bit_length()])

    def cut(self, item):
        a, b = [self.s + item[x] - 1 for x in ('a', 'b')]
        cone, stack = {a, b}, [a, b]
        assert self.distinct and all(x in self.leaves for x in stack)
        while stack:
            for i in self.parents[stack.pop()]:
                if i >= self.s and i not in self.targets and self.children[i] <= cone:
                    cone.add(i)
                    stack.append(i)
        assert set(self.freed[a,] + self.freed[b,] + self.freed[a, b]) == cone
        assert len(cone) == item['freed'] and all(self.children[i] <= cone for i in cone)
        assert not ((cone - {a, b}) & self.targets)
        return [a, b], sorted(cone)


def inputs():
    with COHORT.open() as f:
        ids = {r['puzzle_id']: int(r['slack_ops']) for r in csv.DictReader(f) if r['group'] == 'slack'}
    assert len(ids) == 42 and sum(ids.values()) == 58
    puzzles = load_puzzles(PUZZLES)
    with HEAD.open() as f:
        return {r['id']: Graph(puzzles[r['id']], json.loads(r['program']))
                for r in csv.DictReader(f) if r['id'] in ids}


if __name__ == '__main__':
    for pid, g in inputs().items():
        eligible = list(g.summary())
        if not g.distinct or not eligible:
            print(pid, 'distinct=', g.distinct, len(eligible))
            continue
        print(pid, len(eligible), g.p.value_limit.bit_length(), min(min(e['bits']) for e in eligible),
              max(e['freed'] for e in eligible), sum(e['joint'] > 0 for e in eligible),
              max(e['joint'] for e in eligible))
