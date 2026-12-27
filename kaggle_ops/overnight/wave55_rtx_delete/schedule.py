from collections import Counter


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
