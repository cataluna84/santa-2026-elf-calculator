"""One-pass arithmetic comparison. No register allocation, cleanup or scoring."""
from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def evaluate(a, op, b, limit):
    require(1 <= a <= limit and 1 <= b <= limit, "operand bounds")
    if op == '+':
        value = a + b
    elif op == '-':
        value = a - b
    elif op == '*':
        value = a * b
    else:
        require(op == '/' and a % b == 0, "inexact quotient")
        value = a // b
    require(1 <= value <= limit, "result bounds")
    return value


class Graph:
    def __init__(self, puzzle, prog):
        self.p = puzzle
        self.v = list(dict.fromkeys(puzzle.starting_values))
        self.n = len(self.v)
        reg = [self.v.index(x) for x in puzzle.starting_values]
        reg += [None] * (puzzle.registers - len(reg))
        self.children = [set() for _ in self.v]
        self.original = [None] * self.n
        for op, a, b, d in prog:
            x, y = reg[a], reg[b]
            i = len(self.v)
            self.v.append(evaluate(self.v[x], op, self.v[y], puzzle.value_limit))
            self.original.append((x, op, y))
            for src in (x, y):
                self.children[src].add(i)
            self.children.append(set())
            reg[d] = i
        self.values = set(self.v)
        require(set(puzzle.targets) <= self.values, "missing target")
        self.desc = [1 << i for i in range(len(self.v))]
        for i in reversed(range(self.n, len(self.v))):
            x, _, y = self.original[i]
            self.desc[x] |= self.desc[i]
            self.desc[y] |= self.desc[i]

    def windows(self):
        counts = Counter(self.v)
        private, hubs = [], []
        targets = set(self.p.targets)
        for i in range(self.n, len(self.v)):
            c = sorted(self.children[i])
            if len(c) not in (1, 2) or self.v[i] in targets or counts[self.v[i]] != 1:
                continue
            if any(counts[self.v[j]] != 1 or self.v[j].bit_length() > 32 for j in c):
                continue
            if len(c) == 2 and self.desc[c[0]] & (1 << c[1]):
                continue
            (private if len(c) == 1 else hubs).append((i, *c))

        def independent(x, y):
            # Every reader is a descendant of its group's helper.
            return not (any(self.desc[x[0]] & (1 << j) for j in y)
                        or any(self.desc[y[0]] & (1 << j) for j in x))

        for hub in hubs:
            others = [p for p in private if independent(hub, p)]
            for a, b in combinations(others, 2):
                if independent(a, b):
                    yield (hub[0], a[0], b[0]), (hub[1], hub[2], a[1], b[1])

    def kept(self, old):
        blocked = self.desc[old[0]] | self.desc[old[1]] | self.desc[old[2]]
        return {v for i, v in enumerate(self.v) if not blocked & (1 << i)}

    def shadow(self, old, readers, kept, helpers, recipes):
        # Replay by instruction identity. A later duplicate must not silently
        # substitute for a removed dependency on a downstream edge.
        checked = set(kept)
        for z, recipe in helpers.items():
            a, op, b = recipe
            require(a in kept and b in kept and evaluate(*recipe, self.p.value_limit) == z,
                    "bad helper")
            checked.add(z)
        require(len(helpers) < 3 and set(recipes) == set(readers), "repair cost")
        for i in readers:
            a, op, b = recipes[i]
            u, original_op, v = self.original[i]
            same = u == v and (a, op, b) == (self.v[u], original_op, self.v[v])
            require(a in checked and b in checked and (a in kept or b in kept or same)
                    and evaluate(a, op, b, self.p.value_limit) == self.v[i], "reader")
        live = set(range(self.n))
        for i in range(self.n, len(self.v)):
            if i in old:
                continue
            if i not in recipes:
                x, op, y = self.original[i]
                require(x in live and y in live and
                        evaluate(self.v[x], op, self.v[y], self.p.value_limit) == self.v[i],
                        "unrepaired outside edge")
            live.add(i)
        require(set(self.p.targets) <= {self.v[i] for i in live}, "lost transient target")


def producers(values, limit):
    # Index every recipe, not only the first: eligibility changes with the cut.
    out = defaultdict(list)
    for a, b in combinations_with_replacement(sorted(values), 2):
        if a + b <= limit:
            out[a+b].append((a, '+', b))
        if b > a:
            out[b-a].append((b, '-', a))
        if a * b <= limit:
            out[a*b].append((a, '*', b))
        if b % a == 0:
            out[b//a].append((b, '/', a))
    return out


def inverse(target, anchors, limit):
    # Python integers remain exact even when target*anchor exceeds uint64.
    for a in sorted(anchors):
        if target > a:
            yield target-a, a, '+', False
        if target + a <= limit:
            yield target+a, a, '-', False
        if a > target:
            yield a-target, a, '-', True
        if target % a == 0:
            yield target//a, a, '*', False
        if target * a <= limit:
            yield target*a, a, '/', False
        if a % target == 0:
            yield a//target, a, '/', True


def compatible(index, value, k):
    return next((r for r in index.get(value, ()) if r[0] in k and r[2] in k), None)


def choices(g, rows, k, old):
    allowed = {g.v[i] for i in old}
    by_value = {}
    for z, a, op, reverse in rows:
        if a in k and (z not in g.values or z in allowed):
            by_value[z] = (a, op, z) if reverse else (z, op, a)
    return by_value


def control(old_values, direct, options):
    # Reader recipes take two K operands or one helper and one K operand.
    # OR-ing coverage is exact because every helper is independently built from K.
    if direct == 15:
        return ()
    olds = [z for z in old_values if z in options]
    for z, mask in options.items():
        if mask | direct == 15:
            return (z,)
    for a in olds:
        for z, mask in options.items():
            if a != z and mask | options[a] | direct == 15:
                return (a, z)
    return None


def classify(g, window, idx, inverses):
    old, rd = window
    k = g.kept(old)
    old_values = [g.v[i] for i in old]
    raw = [choices(g, inverses[i], k, old) for i in rd]
    masks, built, direct = {}, {}, {}
    for j, i in enumerate(rd):
        u, op, v = g.original[i]
        # Keeping an old helper also retains a self-read such as h*h at no extra cost.
        if u == v and u in old:
            raw[j][g.v[u]] = (g.v[u], op, g.v[u])
        recipe = compatible(idx, g.v[i], k)
        if recipe:
            direct[i] = recipe
        for z in raw[j]:
            if z not in built:
                built[z] = compatible(idx, z, k)
            if built[z]:
                masks[z] = masks.get(z, 0) | (1 << j)
    require(all(built.get(z) for z in old_values), "old helper not reconstructible")
    direct_mask = sum(1 << j for j, i in enumerate(rd) if i in direct)
    ctrl = control(old_values, direct_mask, masks)
    if ctrl is not None:
        repaired = dict(direct)
        for j, i in enumerate(rd):
            if i not in repaired:
                repaired[i] = next(raw[j][z] for z in ctrl if z in raw[j])
        g.shadow(old, rd, k, {z: built[z] for z in ctrl}, repaired)

    halves = {}
    for u in (0, 1):
        for a in (2, 3):
            joint = (raw[u].keys() & raw[a].keys()) - g.values
            halves[u, a] = (len(joint), sorted(z for z in joint if built[z]))
    return ctrl, halves, k, built, raw


def screen(g, windows, ranked, on_row):
    idx = producers(g.values, g.p.value_limit)
    inv = {i: list(inverse(g.v[i], g.values, g.p.value_limit))
           for i in sorted({i for _, rd in windows for i in rd})}
    novel_halves = set()
    pool = None
    for old, rd in windows:
        ctrl, halves, k, built, raw = classify(g, (old, rd), idx, inv)
        w = lambda i: i - g.n + 1
        for orient, (a, b) in enumerate(((2, 3), (3, 2))):
            lraw, left = halves[0, a]
            rraw, right = halves[1, b]
            for j, t, vals in ((0, a, left), (1, b, right)):
                for z in vals:
                    novel_halves.add((w(old[0]), w(old[t-1]), w(rd[j]), w(rd[t]), z))
            pairs = []
            for x in left:
                for y in right:
                    if x == y:
                        continue
                    helpers = {x: built[x], y: built[y]}
                    uses = {rd[j]: raw[j][z] for j, z in ((0,x),(a,x),(1,y),(b,y))}
                    g.shadow(old, rd, k, helpers, uses)
                    if pool is None:
                        pool = ranked()
                    pairs.append(dict(x=[x, *built[x]], y=[y, *built[y]],
                                      recipes=[[w(i), *uses[i], g.v[i]] for i in rd],
                                      pool_members=[x in pool, y in pool]))
            row = dict(writes=list(map(w, old+rd)), orientation=orient,
                       kept=len(k), inverse=[lraw,rraw], halves=[len(left), len(right)],
                       common=len(set(left) & set(right)),
                       control=None if ctrl is None else [len(ctrl), sum(z not in g.values for z in ctrl)],
                       pairs=pairs)
            require(len(pairs) == len(left)*len(right)-row['common'], "join count")
            on_row(row)
    return novel_halves
