from device import U, Q
from supervise import emit


class Closure:
    def __init__(self, gpu, values, starts, helpers, fresh, cap):
        assert len(values) <= 256 and values == sorted(set(values))
        assert 0 < min(values) and max(values) <= cap < 2**62
        assert not set(starts) & set(helpers)
        self.g = gpu
        self.values = values
        self.ids = {v: i for i, v in enumerate(values)}
        self.removed = [None] + helpers
        self.starts = set(starts)
        self.cap = cap
        gpu.reset()
        n, rows = len(values), len(self.removed)
        stride = n * 4
        vals = gpu.alloc(8*n)
        tags = gpu.alloc(4*n)
        skips = gpu.alloc(4*rows)
        edges = gpu.alloc(4*stride*n)
        lengths = gpu.alloc(4*n)
        results = gpu.alloc(4*rows*n)
        self.paths = gpu.alloc(4*rows*n)
        stat = gpu.alloc(12)
        gpu.put(vals, Q, values)
        gpu.put(tags, U, [int(x in self.starts) + 2 * int(x in fresh) for x in values])
        gpu.put(skips, U, [n] + [self.ids[v] for v in helpers])
        gpu.zero(lengths, 4*n)
        gpu.zero(stat, 12)
        ptrs = [vals, tags, skips, edges, lengths, results, self.paths, stat, cap]
        args = [n, stride]
        gpu.launch(ptrs, args, 0, 0, n*n)
        assert gpu.read(stat, U, 3) == [n*n, 0, 0]
        self.edges = gpu.read(lengths, U, n)
        assert max(self.edges) <= stride
        step = 1
        k = 0
        while k < rows:
            amount = min(rows - k, step)
            wall = gpu.launch(ptrs, args, 1, k, 256, rows=amount)
            if wall < 0.005:
                step = min(32, 2 * step)
            elif wall > 0.015:
                step = max(1, step // 2)
            k += amount
        assert gpu.read(stat, U, 3) == [n*n, 0, rows*n]
        self.words = gpu.read(results, U, n*rows)
        assert all(self.depth(0, val) for val in values)
        self.width = n
        self.allocated = gpu.used

    def code(self, row, value):
        return self.words[row * len(self.values) + self.ids[value]]

    def depth(self, row, value):
        return self.code(row, value) & 511

    def raw(self, row, value):
        return (self.code(row, value) >> 9) & 2047

    def new(self, row, value):
        return self.code(row, value) >> 20

    def proof(self, row, outputs):
        # Verify the device's particular acyclic witness, not a search for an order.
        n = len(self.values)
        tape = self.g.read(self.paths + row * n * 4, U, n)
        needed = set(outputs)
        steps = []
        ordered = sorted(self.values, key=lambda x: -self.depth(row, x))
        for v in ordered:
            if v not in needed or v in self.starts:
                continue
            assert v != self.removed[row]
            code = tape[self.ids[v]]
            assert code < (4 << 16)
            x, y = self.values[code & 255], self.values[(code >> 8) & 255]
            assert x >= y and v not in (x, y)
            op = '+-*/'[code >> 16]
            assert op != '/' or x % y == 0
            assert 0 < v == {'+': x+y, '-': x-y, '*': x*y, '/': x//y}[op] <= self.cap
            assert min(self.depth(row, x), self.depth(row, y)) > 0
            assert self.depth(row, v) == 1 + max(self.depth(row, x), self.depth(row, y))
            needed.update([x, y])
            steps.append([op, x, y, v])
        assert self.removed[row] not in needed and len(needed - self.starts) == len(steps)
        return steps[::-1]


def controls(gpu):
    # Without 1, 3 <- 5 - 2 and 5 <- 3 + 2 support only each other.
    trapped = Closure(gpu, [1, 2, 3, 4, 5], [2, 4], [1], set(), 6)
    assert all(trapped.raw(1, v) and not trapped.depth(1, v) for v in (3, 5))
    emit('cycle', raw=[trapped.raw(1, v) for v in (3, 5)], reached=0)
    outside = Closure(gpu, [1, 2, 3, 6, 7], [2, 6], [1], set(), 8)
    assert outside.depth(1, 3) and not outside.depth(1, 7)
    assert outside.proof(1, {3}) == [['/', 6, 2, 3]]
    emit('external', target3=True, target7=False)
    repaired = Closure(gpu, [1, 2, 3, 4, 6, 7], [2, 6], [1, 4], {4}, 8)
    assert repaired.depth(1, 7) and repaired.new(1, 7)
    steps = repaired.proof(1, {3, 7})
    assert len(steps) == 3 and any(v == 7 and op == '+' for op, x, y, v in steps)
    assert repaired.proof(1, {3}) == [['/', 6, 2, 3]]
    emit('positive', steps=steps, earliest_new=repaired.new(1, 7))
    # A square overflows to 2a-1, which is a legal retained number but must
    # have no incoming edge besides those present independently of the square.
    a = (1 << 32) + 1
    overflow = Closure(gpu, [1, a, 2*a-1, 2*a], [1, a], [2*a], set(), 10**18)
    assert not overflow.depth(1, 2*a-1) and not overflow.raw(1, 2*a-1)
    assert overflow.depth(0, 2*a-1)
    emit('overflow', recovered_without_double=False)
    gpu.reset()
    gpu.report('controls_passed')
