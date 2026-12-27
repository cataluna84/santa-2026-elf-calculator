from collections import Counter
import csv
import hashlib
import json
import sys
from supervise import BASE, emit
from index import equation

ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT/'data/puzzles.csv'
HEAD = ROOT/'submissions/frontier_merged_head_20261226.csv'
ARCHIVE = ROOT/'runs/wave41_regbeam_v6_3_lns_finale100/init_head_100.csv'
EXPECTED = {DATA:'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
            HEAD:'69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
            ARCHIVE:'ca53f1cccbdbe7f0325ebb4a07fb33f443045b6c9b8c336acb9d290dc424a18f',
            ROOT/'src/verifier.py':'2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'}
HIST = ('scored_0209',219,225,217,15)
PANEL = [('scored_0165',147,196,132,11), ('scored_0165',147,196,211,13), ('scored_0936',127,135,126,4)]


def pin(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED[path]


pin(ROOT/'src/verifier.py')
pin(DATA)
from src.verifier import load_puzzles, verify_program, Puzzle


def digest(prog):
    return hashlib.sha256(json.dumps(prog, separators=(',', ':')).encode()).hexdigest()


class Cut:
    def __init__(self, spec):
        pid, a, b, c, self.budget = spec
        assert spec == HIST or spec in PANEL
        path = ARCHIVE if spec == HIST else HEAD
        pin(path)
        self.name = f'{pid}_{c}'
        with path.open(newline='') as f:
            self.program, = [json.loads(r['program']) for r in csv.DictReader(f) if r['id']==pid]
        if spec == HIST:
            assert digest(self.program) == 'd55b63d2a25d919ad9d7e9a74c9b1fca4c50b2c5d6f92f696e400c2e29af7460'
        self.p = p = load_puzzles(DATA)[pid]
        check = verify_program(p, self.program)
        assert check.valid and check.peak_live_regs <= 48
        self.cap = p.value_limit
        starts = set(p.starting_values)
        regs = list(p.starting_values) + [None] * (p.registers-len(p.starting_values))
        self.nodes = nodes = {}
        self.external = children = {}
        for op, i, j, d in self.program:
            x,y = regs[i],regs[j]
            step = equation({'+':0,'-':1,'*':3,'/':4}[op], x, y, self.cap)
            z = regs[d] = step[3]
            assert z not in starts and z not in nodes
            nodes[z] = step
            children[z] = set()
            for u in (x,y):
                if u in nodes:
                    children[u].add(z)
        A,B,C = [list(nodes)[i-1] for i in (a,b,c)]
        targets = set(p.targets)-starts
        assert {A,B,C} <= targets and not children[B] and not children[C]
        mid, = children[A]
        assert mid not in targets and children[mid] == {B}
        op, x, u, _ = nodes[mid]
        assert op == '-' and x == A and nodes[B][0] == '+' and u != A
        v, = set(nodes[B][1:3]) - {mid}
        cut = {A,B,C}
        for z in reversed(nodes):
            if z not in targets and children[z] and children[z] <= cut:
                cut.add(z)
        assert len(cut) == self.budget+3 and all(children[z] <= cut for z in cut)
        self.removed = [i for i,z in enumerate(nodes,1) if z in cut]
        side, = {u,v} & cut
        self.roots = [A,B,C,side]
        self.offsets = [u,v]
        self.k = sorted(starts | (nodes.keys() - cut))
        self.base = [row for z,row in nodes.items() if z not in cut]
        self.old = []
        for z in self.roots:
            need = {z}
            for x in reversed(nodes):
                if x in need:
                    need.update(cut & set(nodes[x][1:3]))
            # B's old recipe depends on A, so it cannot be an independent seed.
            self.old.append([] if z == B else [row for x,row in nodes.items() if x in need])
        for i,part in enumerate(self.old):
            assert len(part) <= 12
            if part:
                assert set(self.roots) & {s[3] for s in part} == {self.roots[i]}
        assert {s[3] for part in self.old for s in part} | {mid,B} == cut
        emit('input', name=self.name, digest=digest(self.program), peak=check.peak_live_regs,
             k=len(self.k), removed=self.removed, seed_sizes=list(map(len,self.old)),
             strict=self.budget, limit=self.cap, origin=path.name)


def merge(k, parts):
    have = set(k)
    out = []
    for part in parts:
        for op,a,b,z in part:
            assert a in have and b in have
            if z not in have:
                out.append((op,a,b,z))
                have.add(z)
    return out


def earliest(p, base, steps):
    # Preserve incumbent order; emit each device step as soon as its inputs exist.
    order = {v:0 for v in p.starting_values}
    slots = [[] for _ in range(len(base)+1)]
    for i, (_,_,_,x) in enumerate(base,1):
        order[x] = i
    for step in steps:
        _, x, y, z = step
        order[z] = max(order[x], order[y])
        slots[order[z]].append(step)
    stream = list(slots[0])
    for row, ready in zip(base, slots[1:]):
        stream.append(row)
        stream.extend(ready)
    return stream


def schedule(p,base,steps):
    return fixed_schedule(p,earliest(p,base,steps),[])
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
