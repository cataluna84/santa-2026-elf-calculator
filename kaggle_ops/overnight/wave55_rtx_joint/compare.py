from ctypes import byref
from time import time
from device import PTR, Q, U
from index import Index, equation
from proof import normalize
from supervise import emit

COLUMNS = ['direct', 'terminal_input', 'old_last_op', 'other_old_inputs', 'fresh', 'raw']
MEASURES = ['products', 'common', 'common_strict', 'isolated_strict', 'independent_strict',
            'disjoint_strict', 'needs_incidental', 'no_common', 'no_common_strict',
            'disjoint', 'all_strict', 'any_overlap', 'min_independent', 'min_isolated',
            'min_common', 'min_disjoint', 'min_no_common_independent', 'min_no_common_exact',
            'common_with_extra', 'reserved']


class Match:
    def __init__(self, gpu, k, cap, removed, original, toy=False):
        assert len(removed) >= 2 and len(set(removed)) == len(removed) and not set(k) & set(removed)
        self.cap = cap
        self.removed = removed
        self.index = idx = Index(gpu, k, cap, removed[:2], toy)
        self.g = gpu
        self.coverage = idx.scan(0, 2)
        hits = idx.verify_stats()
        self.fn = PTR()
        gpu.call('cuModuleGetFunction', byref(self.fn), gpu.module, b'compare')
        old = gpu.alloc((len(removed) + 6) * 8)
        gpu.put(old, Q, removed + original)
        desc = gpu.alloc(2 * 131072 * 16)
        tickets = gpu.alloc(2 * 131072 * 8)
        self.score = gpu.alloc(32 * 4)
        self.winners = gpu.alloc(1024 * 16)
        gpu.put(self.score, U, [0] * 24 + [99] * 6 + [0] * 2)
        self.ptrs = (idx.values, idx.parents, old, idx.results, desc, tickets,
                     self.score, self.winners)
        self.launch(4, hits, 0)
        counts = gpu.read(self.score, U, 12)
        self.sides = [dict(zip(COLUMNS, counts[s:s+6])) for s in (0, 6)]
        assert counts[5] + counts[11] == hits
        assert all(sum(v[c] for c in COLUMNS[:-1]) == v['raw'] for v in self.sides)
        pairs = counts[4] * counts[10]
        if gpu.out.name == 'screen01' and pairs > 16_777_216:
            raise RuntimeError(f'Incomplete pair product: {pairs} > safety bound')
        assert pairs < 1 << 32
        # Stream one bounded stripe at a time. Check the cumulative device
        # count and strict output space at every boundary; partials cannot score.
        stripe = 1 << 22
        for base in range(0, pairs, stripe):
            begin = time()
            end = min(pairs, base + stripe)
            self.launch(5, end - base, counts[10], base)
            assert gpu.read(self.score + 48, U, 1)[0] == end
            if gpu.read(self.score + 88, U, 1)[0] > 1024:
                raise RuntimeError('Strict witness buffer exceeded in product stripe')
            if pairs > stripe and base == 0:
                estimated = (time() - begin) * (pairs - end) / stripe
                emit('product_pilot', first=end, pairs=pairs, seconds=time()-begin, remaining_s=estimated)
                if time() + 2 * estimated + 5 >= gpu.deadline:
                    raise RuntimeError('Dense product does not fit watchdog')
        totals = gpu.read(self.score + 48, U, 20)
        self.measures = d = dict(zip(MEASURES, [None if i in range(12, 18) and x == 99 else x
                                                 for i, x in enumerate(totals)]))
        assert d['products'] == pairs == d['common'] + d['no_common']
        assert pairs == d['disjoint'] + d['any_overlap']
        assert d['common_strict'] + d['no_common_strict'] == d['all_strict']
        assert d['isolated_strict'] <= d['common_strict'] <= d['common']
        if d['all_strict'] > 1024:
            raise RuntimeError('Incomplete strict witnesses')
        self.results = self.replay()

    def launch(self, stage, n, right, base=0):
        args = [self.index.n, self.index.one, len(self.removed), right]
        tile = 65536
        start = 0
        while start < n:
            width = min(n - start, tile)
            took = self.g.launch(self.ptrs, args, stage, base + start, width, fn=self.fn)
            start += width
            if took < 0.005:
                tile = min(1 << 19, tile * 2)
            elif took > 0.015:
                tile = max(65536, tile // 2)

    def certificate(self, rowid, side):
        idx = self.index
        q, i, j, op = self.g.read(idx.results + rowid * 16, U, 4)
        assert q == side and op < 6
        a, s = idx.provenance(i)
        b, t = idx.provenance(j)
        final = equation(op, a, b, self.cap)
        assert final[-1] == self.removed[q]
        steps = normalize(idx.k, s + t + [final])
        assert not {v for _, _, _, v in steps[:-1]} & set(self.removed[:2])
        fresh = {a: len(s), b: len(t)}
        fresh = {v: fee for v, fee in fresh.items() if fee and v not in self.removed}
        assert fresh
        return steps, fresh

    def replay(self):
        records = []
        words = self.g.read(self.winners, U, 4 * self.measures['all_strict'])
        for ia, ib, stamp, exact in zip(*[iter(words)] * 4):
            left, a = self.certificate(ia, 0)
            right, b = self.certificate(ib, 1)
            duplicate = len(left) + len(right)
            common = a.keys() & b.keys()
            fee = max((a[x] for x in common), default=0)
            steps = normalize(self.index.k, left + right)
            assert exact == len(steps) < len(self.removed)
            assert stamp == (fee << 8) + duplicate
            records.append(dict(left=left, right=right, independent=duplicate, common=sorted(common),
                                isolated=duplicate-fee, unique=exact, steps=steps))
        assert sum(bool(r['common']) for r in records) == self.measures['common_strict']
        return records


def control(g):
    header = [3, 3, 0] * 2
    positive = Match(g, [3], 3000, [117, 84, 6, 9, 12, 18, 27], header, True)
    assert len(positive.results) == 1
    example, = positive.results
    assert example['common'] == [81] and example['independent'] == 8
    assert example['isolated'] == example['unique'] == 6
    assert positive.measures['isolated_strict'] == 1 and positive.measures['independent_strict'] == 0
    emit('positive', measures=positive.measures, result=example)
    stale = Match(g, [3], 3000, [117, 84, 6, 9, 36, 81], [81, 36, 0, 3, 81, 0], True)
    assert all(r['old_last_op'] == 1 and not r['fresh'] for r in stale.sides)
    emit('stale', sides=stale.sides)
    negative = Match(g, [3], 3000, [117, 114], header, True)
    assert negative.sides[1]['raw'] == 0 and not negative.results
    emit('negative', sides=negative.sides)
    extra = Match(g, [3], 3000, [117, 45, 6, 9, 12, 18, 27], header, True)
    assert extra.measures['needs_incidental'] and extra.measures['common_with_extra']
    emit('incidental', measures=extra.measures)
    g.reset()
    g.report('joint_controls_passed')
