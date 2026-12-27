from ctypes import byref
from itertools import combinations
from math import prod
from time import time
from device import PTR, Q, U
from index import Index, equation
from proof import normalize, fixed_schedule
from supervise import emit
from panel import external_control
from src.verifier import Puzzle, verify_program

COLUMNS = ['direct', 'terminal_input', 'old_last_op', 'other_old_inputs', 'fresh', 'raw']
MEASURES = ['products', 'independent_strict', 'pair_strict', 'exact_strict', 'beyond_pair',
            'only_triple_strict', 'shared_by_all', 'extra_without_3way', 'fresh_all',
            'fresh_only_triple_strict', 'ties', 'min_independent', 'min_pair', 'min_exact',
            'min_fresh', 'min_beyond_pair', 'min_shared_by_all', 'min_pair_fresh', 'min_independent_fresh']


class Match:
    def __init__(self, gpu, k, cap, removed, original, toy=False):
        assert len(removed) >= 3 and len(set(removed)) == len(removed) and not set(k) & set(removed)
        self.cap = cap
        self.removed = removed
        self.index = idx = Index(gpu, k, cap, removed[:3], toy)
        self.g = gpu
        self.coverage = idx.scan(0, 3)
        hits = idx.verify_stats()
        self.fn = PTR()
        gpu.call('cuModuleGetFunction', byref(self.fn), gpu.module, b'compare')
        old = gpu.alloc((len(removed) + 9) * 8)
        assert len(original) == 9
        gpu.put(old, Q, removed + original)
        desc = gpu.alloc(3 * 131072 * 16)
        tickets = gpu.alloc(3 * 131072 * 8)
        self.score = gpu.alloc(44 * 4)
        self.winners = gpu.alloc(1025 * 16)
        gpu.put(self.score, U, [0] * 32 + [99] * 8 + [0xffffffff] * 4)
        self.ptrs = (idx.values, idx.parents, old, idx.results, desc, tickets,
                     self.score, self.winners)
        self.args = [idx.n, idx.one, len(removed), 0]
        self.launch(4, hits)
        counts = gpu.read(self.score, U, 21)
        self.sides = [dict(zip(COLUMNS, counts[s:s+6])) for s in (0, 6, 12)]
        assert sum(r['raw'] for r in self.sides) == hits
        for r, allowed in zip(self.sides, counts[18:]):
            assert sum(r[c] for c in COLUMNS[:-1]) == r['raw']
            assert r['fresh'] + r['old_last_op'] + r['other_old_inputs'] == allowed
            r['allowed'] = allowed
        n = prod(counts[18:])
        emit('product', terms=counts[18:], combinations=n)
        if n > 1 << 26:
            raise RuntimeError('Product cap exceeded')
        stripe = 1 << 21
        for base in range(0, n, stripe):
            start = time()
            end = min(n, base + stripe)
            self.launch(5, end - base, base)
            assert gpu.read(self.score + 84, U, 1)[0] == end
            if gpu.read(self.score + 96, U, 1)[0] > 1024:
                raise RuntimeError('Strict output cap exceeded')
            if n > stripe and base == 0:
                remaining = (time() - start) * (n-end) / stripe
                if time() + 2 * remaining + 5 >= gpu.deadline:
                    raise RuntimeError('Dense product cannot fit')
        counts = gpu.read(self.score, U, 44)
        self.measures = d = dict(zip(MEASURES, [None if i >= 32 and x == 99 else x
                                                 for i, x in enumerate(counts[:40]) if i >= 21]))
        assert d['products'] == n and d['fresh_all'] == prod(r['fresh'] for r in self.sides)
        assert d['independent_strict'] <= d['pair_strict'] <= d['exact_strict']
        assert d['only_triple_strict'] == d['exact_strict'] - d['pair_strict']
        assert d['shared_by_all'] + d['extra_without_3way'] == d['beyond_pair']
        words = gpu.read(self.winners, U, 4 * d['exact_strict'])
        self.results = [self.replay(a, b, c, stamp) for a, b, c, stamp in zip(*[iter(words)]*4)]
        assert all(r['exact'] < len(removed) for r in self.results)
        self.examples = {}
        for label, i in [('min_exact', 40), ('min_beyond_pair', 42)]:
            if counts[i] == 0xffffffff:
                assert d[label] is None
                continue
            assert counts[i] < n and counts[i+1] == d[label]
            self.launch(6, 1, counts[i])
            sample = self.replay(*gpu.read(self.winners + 16 * 1024, U, 4))
            assert sample['exact'] == d[label]
            if label == 'min_beyond_pair':
                assert sample['exact'] < sample['pair']
            self.examples[label] = sample

    def launch(self, stage, n, base=0):
        tile = 65536
        start = 0
        while start < n:
            width = min(n-start, tile)
            took = self.g.launch(self.ptrs, self.args, stage, base+start, width, fn=self.fn)
            start += width
            if took < 0.005:
                tile = min(1 << 18, tile * 2)
            elif took > 0.015:
                tile = max(65536, tile // 2)

    def certificate(self, rowid, side):
        idx = self.index
        q, i, j, op = self.g.read(idx.results + rowid * 16, U, 4)
        assert q == side and op < 6
        a, s = idx.provenance(i)
        b, t = idx.provenance(j)
        last = equation(op, a, b, self.cap)
        assert last[-1] == self.removed[q]
        steps = normalize(idx.k, s + t + [last])
        assert not {v for _, _, _, v in steps[:-1]} & set(self.removed[:3])
        return steps

    def replay(self, a, b, c, stamp):
        parts = [self.certificate(i, j) for j, i in enumerate((a, b, c))]
        used = [{v for _, _, _, v in steps} for steps in parts]
        independent = sum(map(len, used))
        overlaps = [len(x & y) for x, y in combinations(used, 2)]
        pair = independent - max(overlaps)
        steps = normalize(self.index.k, sum(parts, []))
        exact = len(steps)
        triple = set.intersection(*used)
        assert stamp == independent + (pair << 8) + (exact << 16) + (len(triple) << 24)
        return dict(recipes=parts, independent=independent, pair=pair, exact=exact,
                    pair_overlaps=overlaps, common=sorted(triple), steps=steps)


def control(g):
    external_control()
    emit('external_reader', invalid_deletion_rejected=True)
    header = [3, 3, 0] * 3
    pos = Match(g, [3], 3000, [117, 84, 243, 4, 12, 2, 27, 18], header, True)
    d = pos.measures
    assert (d['min_independent'], d['min_pair'], d['min_exact']) == (11, 9, 7)
    assert d['only_triple_strict'] and not d['pair_strict'] and d['shared_by_all']
    p = Puzzle('control', (3,), (117, 84, 243), 3000, 4)
    for record in pos.results:
        check = verify_program(p, fixed_schedule(p, [], record['steps']))
        assert check.valid and check.length == 7
    emit('triple_only', measures=d, certificates=pos.results, verified=True)
    negative = Match(g, [3], 3000, [117, 84, 114], header, True)
    assert negative.sides[-1]['allowed'] == 0 and not negative.measures['products']
    emit('negative', sides=negative.sides)
    g.reset()
    g.report('triple_controls_passed')
