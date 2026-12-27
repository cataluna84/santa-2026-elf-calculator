import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from supervise import BASE, emit
from index import equation

ROOT = BASE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle_ops/wave49_panel')]
PUZZLES = ROOT / 'data/puzzles.csv'
FROZEN = ROOT / 'submissions/frontier_merged_head_20261226.csv'
FILES = {PUZZLES: 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
         FROZEN: '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
         ROOT / 'src/verifier.py': '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106',
         ROOT / 'kaggle_ops/wave49_panel/frozen_graph.py': 'bb611def4792dbc9951d697ab070d74892f0f4ca9be75e138f522ab6e10aabb9'}
for path, digest in FILES.items():
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
from frozen_graph import graph
from src.verifier import verify_program, load_puzzles

PANEL = [('scored_0106', 182, 197, 380), ('scored_0826', 65, 182, 356),
         ('scored_0826', 173, 182, 340)]


def shifts(t, k, limit):
    for g in k:
        if t > g:
            yield t - g, g, 0
        if t + g <= limit:
            yield t + g, g, 1
        if g > t:
            yield g - t, g, 2


def normalize(k, steps):
    have = set(k)
    unique = []
    for step in steps:
        op, a, b, x = step
        assert a in have and b in have
        if x not in have:
            have.add(x)
            unique.append(step)
    return unique


def controls():
    assert list(shifts(5, [2, 7], 11)) == [(3, 2, 0), (7, 2, 1), (2, 7, 2)]
    for x, g, op in shifts(5, [2, 7], 11):
        assert equation(op, x, g, 11)[3] == 5
    a = ('+', 3, 3, 6)
    example = [a, ('*', 6, 6, 36), a, ('+', 6, 6, 12), ('+', 36, 12, 48)]
    assert len(normalize([3], example)) == 4
    emit('signed_shifts_and_shared_helper', passed=True)


def fixed_schedule(puzzle, base, steps):
    rows = base + steps
    used = Counter(x for _, a, b, _ in rows for x in (a, b))
    live = {x: i for i, x in enumerate(puzzle.starting_values) if used[x]}
    free = set(range(puzzle.registers)) - set(live.values())
    program = []
    for op, a, b, x in rows:
        left, right = live[a], live[b]
        for v in (a, b):
            used[v] -= 1
            if used[v] == 0:
                free.add(live.pop(v))
        if not free:
            return None
        dest = min(free)
        program.append([op, left, right, dest])
        if used[x]:
            live[x] = dest
            free.remove(dest)
    return program


class Cut:
    def __init__(self, puzzle, original, write, kept, count):
        self.p, self.original = puzzle, original
        self.label = f'{puzzle.id}_{write}'
        checked = verify_program(puzzle, original)
        assert checked.valid and checked.peak_live_regs <= 48
        v, starts, parents, children, targets = graph(puzzle, original)
        assert len(v) == len(set(v))
        node = starts + write - 1
        assert node in targets and not children[node]
        cone = {node}
        stack = [node]
        while stack:
            for a in parents[stack.pop()]:
                if a >= starts and a not in targets and children[a] <= cone:
                    cone.add(a)
                    stack.append(a)
        self.cone = sorted(a - starts + 1 for a in cone)
        self.k = sorted(x for i, x in enumerate(v) if i not in cone)
        self.target = v[node]
        self.calls = list(shifts(self.target, self.k, puzzle.value_limit))
        self.queries = [x for x, _, _ in self.calls]
        assert len(self.k) == kept and len(cone) == 7 and len(self.calls) == count
        regs = list(puzzle.starting_values) + [None] * (puzzle.registers - starts)
        self.base = []
        for i, (op, a, b, d) in enumerate(original, starts):
            if i not in cone:
                self.base.append((op, regs[a], regs[b], v[i]))
            regs[d] = v[i]
        emit('frozen', label=self.label, length=len(original), peak=checked.peak_live_regs,
             target=self.target, removed=self.cone, k=len(self.k), queries=len(self.calls))

    def check(self, record):
        q, a, b, op, recipe = record
        x, g, sign = self.calls[q]
        final = equation(sign, x, g, self.p.value_limit)
        assert final[-1] == self.target
        unique = normalize(self.k, recipe + [final])
        assert 1 <= len(unique) <= 6
        result = dict(q=q, a=a, b=b, op=op, recipe=recipe, final=final,
                      writes=len(unique), steps=unique, scheduled=False)
        program = fixed_schedule(self.p, self.base, unique)
        if program is not None:
            proof = verify_program(self.p, program)
            assert proof.valid and proof.peak_live_regs <= 48
            assert len(program) == len(self.original) - 7 + len(unique)
            result.update(scheduled=True, length=len(program), peak=proof.peak_live_regs)
        return result, program


def cases():
    puzzles = load_puzzles(PUZZLES)
    with FROZEN.open(newline='') as f:
        data = {row['id']: row['program'] for row in csv.DictReader(f)}
    return [Cut(puzzles[pid], json.loads(data[pid]), *params) for pid, *params in PANEL]
