"""Replay only specified, separately verified equal-cost parents."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
CLOUD = ROOT / 'runs/wave55_cloud'
TRIPLE = ROOT / 'runs/wave55_rtx_triple'
sys.path.insert(0, str(ROOT))
PUZZLES = ROOT / 'data/puzzles.csv'
HEAD = ROOT / 'submissions/frontier_merged_head_20261226.csv'
DIGESTS = {
    PUZZLES: 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
    HEAD: '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
    ROOT / 'src/verifier.py': '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106',
    CLOUD / 'eligible.json': 'e71e6a4ab388d6b07eb377d774de5a85ffeb0ea5b319c1bc7238000c59c7c2ba',
    CLOUD / 'siblings.csv': '53cd5bb1a8bddc7db4c1086f36198c6dc7d7237550dd43466d1483ba3b9b740b',
    TRIPLE / 'screen01/triple_000.json': '2890059960a9523b765dbff9c8318e6017fa6239fea8e3d1ce51fbe5d0dbcc97',
    TRIPLE / 'screen01/triple_006.json': '6c1eece64441797c40aa44b2682746506285b66a2f5418a4e4c3a77046982e6a',
    TRIPLE / 'replay.json': 'f98fb960b37b89a1ea19f94a3dda451183579da7d730e120d0f054ac398647f4'
}
for file, digest in DIGESTS.items():
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
from src.verifier import load_puzzles, verify_program
from schedule import fixed_schedule


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Arm:
    def __init__(self, p, text, variant, origin, reference=None):
        self.p, self.variant = p, variant
        self.prog = json.loads(text)
        self.name = f'{p.id}_{variant}'
        check = verify_program(p, self.prog)
        assert check.valid and check.peak_live_regs <= 48
        regs = list(p.starting_values) + [None] * (p.registers - len(p.starting_values))
        self.values = []
        self.parents = {}
        self.children = defaultdict(set)
        self.rows = []
        for op, i, j, dest in self.prog:
            a, b = regs[i], regs[j]
            value = {'+': a+b, '-': a-b, '*': a*b, '/': a//b}[op]
            self.values.append(value)
            self.parents[value] = (a, b)
            self.children[a].add(value)
            self.children[b].add(value)
            self.rows.append((op, a, b, value))
            regs[dest] = value
        self.pool = sorted([*p.starting_values, *self.values])
        assert len(self.pool) == len(set(self.pool)) <= 256
        self.index = {v: i for i, v in enumerate(self.pool)}
        self.targets = set(p.targets)
        self.helpers = [x for x in self.values if x not in self.targets]
        self.fresh = set() if reference is None else set(self.pool) - set(reference.pool)
        if reference:
            assert self.fresh and len(self.prog) == len(reference.prog)
        self.meta = dict(pid=p.id, variant=variant, source=origin, length=check.length,
                         peak=check.peak_live_regs, digest=sha(text), fresh=sorted(self.fresh),
                         pool=len(self.pool), helpers=len(self.helpers), targets=len(self.targets))


def variants():
    with HEAD.open(newline='') as f:
        winners = {r['id']: r['program'] for r in csv.DictReader(f)}
    with (CLOUD / 'siblings.csv').open(newline='') as f:
        siblings = {r['id']: r['program'] for r in csv.DictReader(f)}
    puzzles = load_puzzles(PUZZLES)
    p = puzzles['scored_0936']
    head = Arm(p, winners[p.id], 'head', 'frozen')
    arms = [head]
    for number in (0, 6):
        proof = json.loads((TRIPLE / f'screen01/triple_{number:03}.json').read_text())
        assert proof['pid'] == p.id and proof['stats']['min_exact'] == proof['freed']
        kept = [r for j, r in enumerate(head.rows, 1) if j not in proof['cone']]
        prog = fixed_schedule(p, kept, proof['examples']['min_exact']['steps'])
        text = json.dumps(prog)
        replay, = [r for r in json.loads((TRIPLE/'replay.json').read_text())
                   if r['ix'] == number and r['label'] == 'min_exact']
        assert sha(text) == replay['sha256']
        arms.append(Arm(p, text, f'triple{number}', dict(writes=proof['writes'], origin='E-04'), head))
    eligible = json.loads((CLOUD / 'eligible.json').read_text())
    filtered = [r for r in eligible if r['slack'] and r['id'] != p.id and r['ops'] < 248]
    for row in sorted(filtered, key=lambda r: (-r['sib_only'], -r['terminals'], r['id']))[:6]:
        pid = row['id']
        original = Arm(puzzles[pid], winners[pid], 'head', row['head_origin'])
        alt = Arm(puzzles[pid], siblings[pid], 'sibling', row['sibling'], original)
        assert original.meta['digest'] == row['head_sha'] and alt.meta['digest'] == row['sib_sha']
        assert row['ops'] == len(original.prog) and row['sib_only'] == len(alt.fresh)
        arms += [original, alt]
    assert len(arms) == 15
    return arms


if __name__ == '__main__':
    arms = variants()
    panel = [arm.meta for arm in arms]
    with (BASE / 'frozen.json').open('x') as f:
        json.dump(panel, f, indent=1)
    for arm in arms:
        print(arm.name, len(arm.prog), len(arm.helpers), len(arm.fresh), arm.meta['peak'])
    print(sha((BASE / 'frozen.json').read_text()))
