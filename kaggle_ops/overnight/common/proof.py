from supervise import emit
from index import equation
from collections import Counter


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
