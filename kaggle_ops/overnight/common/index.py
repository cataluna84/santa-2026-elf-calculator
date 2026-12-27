from time import time
from device import U, Q
from supervise import emit


def equation(code, a, b, cap):
    if code in (2, 5):
        a, b = b, a
    op = '+--*//'[code]
    if op == '/':
        assert a % b == 0
    v = {'+': a + b, '-': a - b, '*': a * b, '/': a // b}[op]
    assert 1 <= v <= cap, (code, a, b, v)
    return op, a, b, v


class Index:
    def __init__(self, gpu, k, cap, queries, control=False, make=None):
        self.g = gpu
        self.k, self.cap, self.q = k, cap, queries
        n = len(k)
        self.n = n
        assert sorted(set(k)) == k and 1 <= n < 512 and cap < 2**62
        assert all(0 < x <= cap for x in k + queries)
        size, dense = (32, 32) if control else (1 << 26, 1 << 25)
        self.args = [size - 1, dense, 198, n]
        gpu.reset()
        self.values = gpu.alloc(dense * 8)
        self.parents = gpu.alloc(dense * 4)
        keys = gpu.alloc(size * 8)
        refs = gpu.alloc(size * 4)
        self.stats = gpu.alloc(20)
        qs = gpu.alloc(8 * len(queries))
        self.coverage = gpu.alloc(4 * len(queries))
        self.results = gpu.alloc(16 * 4096)
        self.ptrs = (self.values, self.parents, keys, refs, self.stats, qs,
                     self.coverage, self.results, cap)
        gpu.zero(keys, size * 8)
        gpu.zero(self.coverage, len(queries) * 4)
        gpu.put(self.stats, U, [n, 0, 0, 0, 0])
        gpu.put(qs, Q, queries)
        gpu.put(self.values, Q, k)
        self.ptrs += (0,0,0,0) if make is None else make(self, qs)
        self.width = 1 << 16
        self.expand(0, n)
        self.expand(1, n * n)
        self.one = self.count
        assert self.one < (1 << 20)
        self.expand(2, (self.one - n) * (n + 1))
        self.total = self.count
        self.width = 1 << 16
        self.known = {i: (v, []) for i, v in enumerate(k)}

    def verify_stats(self):
        self.count, failed, full, self.spin, hits = self.g.read(self.stats, U, 5)
        if failed or full or hits >= 4096:
            raise RuntimeError(f'Incomplete device index: failed={failed} full={full} hits={hits}')
        return hits

    def batch(self, stage, start, length, row=0, rows=1):
        t = self.g.launch(self.ptrs, self.args, stage, start, length, row, rows)
        if t >= 0.020:
            self.width = max(self.width // 2, 1 << 15)
        elif t < 0.005 and length * rows >= self.width // 2:
            self.width = min(self.width * 2, 1 << 22)

    def expand(self, stage, size):
        offset = 0
        while offset < size:
            length = min(self.width, size - offset)
            self.batch(stage, offset, length)
            offset += length
            self.verify_stats()

    def scan(self, first, end):
        row = first
        while row < end:
            rows = min(end - row, 4 if self.width >= (1 << 20) else 1)
            start = 0
            while start < self.total:
                length = min(self.total - start, self.width // rows)
                self.batch(3, start, length, row, rows)
                start += length
            row += rows
            hits = self.verify_stats()
            checked = self.g.read(self.coverage + first * 4, U, row - first)
            assert checked == [self.total] * (row - first)
            if self.n > 1 and row % 128 == 0:
                emit('row', through=row, planned=len(self.q), count=self.total, hits=hits)
        return self.g.read(self.coverage, U, len(self.q))

    def provenance(self, i):
        if i not in self.known:
            assert self.n <= i < self.total
            v = self.g.read(self.values + 8 * i, Q, 1)[0]
            code = self.g.read(self.parents + 4 * i, U, 1)[0]
            x, y, op = code >> 12, (code >> 3) & 511, code & 7
            assert x < self.one and y <= self.n and x < i
            a, steps = self.provenance(x)
            b = a if y == self.n else self.k[y]
            step = equation(op, a, b, self.cap)
            assert step[-1] == v
            self.known[i] = (v, steps + [step])
        return self.known[i]

    def witnesses(self):
        raw = self.g.read(self.results, U, 4 * self.verify_stats())
        for q, i, j, op in zip(*[iter(raw)] * 4):
            a, s = self.provenance(i)
            b, t = self.provenance(j)
            if op == 6:
                assert i == j and a == self.q[q]
                steps = s
            else:
                join = equation(op, a, b, self.cap)
                assert join[-1] == self.q[q]
                steps = s + t + [join]
            yield q, a, b, op, steps


def controls(gpu):
    qs = [117, 45, 2916, 27, 114, 117]
    toy = Index(gpu, [3], 3000, qs, True)
    universe = sorted(gpu.read(toy.values, Q, toy.total))
    assert universe == [1, 2, 3, 4, 6, 9, 12, 18, 27, 36, 81], universe
    assert toy.one == 4
    seen = toy.scan(0, len(qs))
    out = sorted((q, a, b, op) for q, a, b, op, _ in toy.witnesses())
    required = {(0, 36, 81, 0), (1, 36, 81, 2), (2, 36, 81, 3), (3, 3, 81, 5),
                (3, 27, 27, 6), (5, 36, 81, 0)}
    assert required.issubset(out) and not any(q == 4 for q, *_ in out), out
    emit('small', queries=qs, universe=universe, hits=out, coverage=seen)
    # a and 2a have the same folded hash. Squaring a wraps to 2a - 1
    # in uint64; this must not pollute D1 or the completed index.
    a = (1 << 32) + 1
    high = Index(gpu, [a], 10**18, [3 * a, 2 * a - 1], True)
    universe = sorted(gpu.read(high.values, Q, high.total))
    assert universe == [1, 2, a - 1, a, a + 1, 2 * a, 3 * a, 4 * a], universe
    assert high.one == 3 and high.spin >= 1
    seen = high.scan(0, 2)
    out = sorted((q, x, y, op) for q, x, y, op, _ in high.witnesses())
    assert (0, a, 2 * a, 0) in out and (1, 2 * a - 1, 2 * a - 1, 6) not in out
    emit('collision', queries=high.q, universe=universe, hits=out, coverage=seen, max_spin=high.spin)
    gpu.reset()
    gpu.report('controls_passed')
