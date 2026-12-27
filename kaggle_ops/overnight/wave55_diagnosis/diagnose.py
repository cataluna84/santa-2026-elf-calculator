"""Structural comparison only. No synthesis, solver or downloaded Python imports."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
from hashlib import sha256
import json
import os
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE.parent
W47 = RUNS / 'wave47_public_frontier_merge'
HEAD = ROOT / 'submissions/frontier_merged_head_20261226.csv'
DATA = ROOT / 'data/puzzles.csv'
sys.path.insert(0, str(ROOT))
from src.verifier import verify_program, load_puzzles

csv.field_size_limit(2**24)


def digest(raw):
    return sha256(raw.encode()).hexdigest()


def canonical(data):
    return json.dumps(data, separators=(',', ':'))


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def table(path):
    output = {}
    for row in rows(path):
        assert row['id'] not in output
        output[row['id']] = row['program']
    return output


def dump(path, data):
    with (HERE / path).open('x', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def normalize(op, a, b):
    if op in '+*' and a > b:
        a, b = b, a
    return op, a, b


class Graph:
    def __init__(self, puzzle, raw):
        prog = json.loads(raw)
        check = verify_program(puzzle, prog, program_json=raw)
        if not check.valid or check.peak_live_regs > 48:
            raise ValueError(check.error)
        self.length = check.length
        self.peak = check.peak_live_regs
        self.prog_hash = digest(canonical(prog))
        self.targets = set(puzzle.targets) - set(puzzle.starting_values)
        self.parents = {}
        self.readers = defaultdict(set)
        self.write = {}
        self.users = defaultdict(set)
        self.by_write = []
        starts = set(puzzle.starting_values)
        regs = list(puzzle.starting_values) + [None] * (puzzle.registers - len(puzzle.starting_values))
        for i, (op, l, r, out) in enumerate(prog, 1):
            a, b = regs[l], regs[r]
            v = {'+': a+b, '-': a-b, '*': a*b, '/': a//b}[op]
            regs[out] = v
            if v in starts or v in self.parents:
                continue
            recipe = normalize(op, a, b)
            self.parents[v] = recipe
            self.write[v] = i
            self.by_write.append(v)
            self.readers[a].add(v)
            self.readers[b].add(v)
        self.pool = set(self.parents)
        self.repeats = self.length - len(self.pool)
        self.pool_hash = digest(canonical(sorted(self.pool)))
        self.formula_hash = digest(canonical(sorted(self.parents.items())))
        assert self.targets <= self.pool
        for x in reversed(self.by_write):
            if x in self.targets:
                self.users[x] = {x}
            for a in self.parents[x][1:]:
                self.users[a].update(self.users[x])


def components(nodes, adj):
    left = set(nodes)
    parts = []
    while left:
        stack = [left.pop()]
        part = set()
        while stack:
            v = stack.pop()
            part.add(v)
            unseen = adj[v] & left
            left -= unseen
            stack.extend(unseen)
        parts.append(part)
    return parts


def compare(old, new):
    removed, added = old.pool - new.pool, new.pool - old.pool
    common = old.pool & new.pool
    changed = {x for x in common if old.parents[x] != new.parents[x]}
    assert not (removed | added) & old.targets and new.targets == old.targets
    altered = changed | removed | added
    terminal = changed & old.targets
    internal = changed - terminal
    touch = set().union(*(old.users[x] for x in removed | changed))
    adj = defaultdict(set)
    operands = []
    for graph, diff in ((old, removed | changed), (new, added | changed)):
        outside = set()
        for node in diff:
            for arg in graph.parents[node][1:]:
                if arg in altered:
                    adj[node].add(arg)
                    adj[arg].add(node)
                else:
                    outside.add(arg)
        operands.append(outside)
    outputs = {x for x in changed if (old.readers[x] | new.readers[x]) - altered}
    parts = components(altered, adj)
    sizes = list(map(len, parts))
    # A net-reducing component can still depend on other edits via unchanged values.
    # These are descriptive counts, not separately replayed transformations.
    saving = [part for part in parts if len(part & removed) > len(part & added)]
    def local(part):
        t = set().union(*(old.users[x] for x in part & (removed | changed)))
        return len(t) <= 3 and not any(old.readers[v] for v in t)
    def export(part):
        return bool(part & outputs & internal)
    protected = {v for v in touch if old.readers[v]}
    dup = old.repeats + new.repeats
    assert old.length-new.length == len(removed)-len(added)+old.repeats-new.repeats
    return dict(old_ops=old.length, new_ops=new.length, delta=old.length-new.length,
                old_peak=old.peak, new_peak=new.peak, old_repeats=old.repeats,
                new_repeats=new.repeats, distinct=int(bool(removed | added)),
                removed=len(removed), added=len(added), distance=len(removed)+len(added),
                terminal_changes=len(terminal), internal_changes=len(internal),
                reducing_components=len(saving), reducing_export=sum(export(c) for c in saving),
                reducing_leaf_compatible=sum(local(c) for c in saving),
                reducing_multireader=sum(any(len(old.readers[x])>1 for x in c & removed) for c in saving),
                reducing_with_new=sum(bool(c&added) for c in saving),
                terminal_op_changes=sum(old.parents[x][0]!=new.parents[x][0] for x in terminal),
                affected_first_targets=len(touch), protected_first_targets=len(protected),
                changed_nonleaf_targets=sum(bool(old.readers[x]) for x in terminal),
                changed_sites=len(altered), components=len(sizes), largest=max(sizes, default=0),
                input_old=len(operands[0]), input_new=len(operands[1]),
                inputs_shared=len(operands[0]&operands[1]), unchanged_consumers_at=len(outputs),
                internal_exports=len(outputs & internal),
                removed_shared=sum(len(old.readers[x])>1 for x in removed),
                added_shared=sum(len(new.readers[x])>1 for x in added),
                export_readers=len(set().union(*(old.readers[x] - altered for x in outputs))),
                touched_over_three=int(len(touch)>3), protected=int(bool(protected)),
                leaf_route_excluded=int(not dup and (len(touch)>3 or bool(protected))),
                removed_writes=' '.join(map(str, sorted(old.write[x] for x in removed))),
                added_writes=' '.join(map(str, sorted(new.write[x] for x in added))),
                changed_old_writes=' '.join(map(str, sorted(old.write[x] for x in changed))),
                changed_new_writes=' '.join(map(str, sorted(new.write[x] for x in changed))),
                old_digest=old.prog_hash, new_digest=new.prog_hash, old_values=old.pool_hash,
                new_values=new.pool_hash, old_recipes=old.formula_hash, new_recipes=new.formula_hash)


def key(row):
    return (row['distance'], row['terminal_changes'] + row['internal_changes'],
            row['terminal_changes'], row['old_digest'])


def closest(data, group):
    selected = {}
    for row in data:
        if not row['distinct']:
            continue
        label = tuple(row[k] for k in group)
        if label not in selected or key(row) < key(selected[label]):
            selected[label] = row
    return sorted(selected.values(), key=key)


def public():
    manifest = json.loads((W47/'scan_out/scan_report.json').read_text())
    known = {r['ref']: r for r in manifest['sources'] if r['license']}
    for path in sorted(W47.glob('*/**/submission*.csv')):
        ref = path.parent.name.replace('__', '/', 1)
        if ref in known and path.parent.parent.name in ('datasets', 'kernels'):
            yield path, known[ref]['license']
    yield ROOT / 'submissions/cleanroom_wave8_current.csv', 'prior own snapshot'


def portfolio(puzzles):
    winners = table(HEAD)
    assert len(winners) == len(puzzles) == 1000
    lengths = {pid: text.count('[')-1 for pid, text in winners.items()}
    assert sum(lengths.values()) == 123757
    for pid,raw in winners.items():
        v = verify_program(puzzles[pid], raw)
        assert v.valid and v.length == lengths[pid] and v.peak_live_regs <= 48
    verified = {}
    cases, sources, seen = [], [], {}
    for i, (path, license) in enumerate(public()):
        report = dict(src=i, path=path.relative_to(ROOT).as_posix(), license=license, rows=0,
                      near=0, duplicates=0, unique=0, invalid=0, skipped_header=0)
        sources.append(report)
        with path.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not {'id', 'program'} <= set(reader.fieldnames):
                report['skipped_header'] = 1
                continue
            for row in reader:
                pid, text = row['id'], row['program']
                if pid not in puzzles or not text:
                    continue
                report['rows'] += 1
                # Valid puzzle JSON has one inner array per instruction.
                if text.count('[')-1 - lengths[pid] not in (1, 2):
                    continue
                report['near'] += 1
                pair = (pid, digest(canonical(json.loads(text))))
                if pair in seen:
                    seen[pair]['appearances'] += 1
                    report['duplicates'] += 1
                    continue
                if pid not in verified:
                    verified[pid] = Graph(puzzles[pid], winners[pid])
                try:
                    g = Graph(puzzles[pid], text)
                except ValueError:
                    report['invalid'] += 1
                    continue
                result = compare(g, verified[pid])
                assert result['delta'] in (1, 2)
                record = dict(pid=pid, src=i, appearances=1, **result)
                cases.append(record)
                seen[pair] = record
                report['unique'] += 1
                if len(cases) % 16 == 0:
                    time.sleep(.030)
        time.sleep(.025)
    graphs = closest(cases, ['pid', 'old_values'])
    chosen = closest(graphs, ['pid'])
    per_gap = closest(graphs, ['pid', 'delta'])
    for filename, records in [('sources', sources), ('portfolio', cases),
                              ('nearest', chosen), ('by_gap', per_gap)]:
        dump(filename+'.csv', records)
    print('sources', len(sources), {k:sum(s[k] for s in sources) for k in sources[0] if k not in ('src','path','license')})
    print('programs/graphs/nearest/near by gap', len(cases), len(graphs), len(chosen), len(per_gap))
    return chosen


def archived(puzzles):
    matched = []
    frozen = table(HEAD)
    for wave, folder, n in [(40,'wave40_regbeam_v6_2_lns_harvest103',103),
                            (41,'wave41_regbeam_v6_3_lns_finale100',100)]:
        base = RUNS / folder
        before = table(base/f'init_head_{n}.csv')
        final = table(base/f'lns_final_{n}.csv')
        assert len(before) == len(final) == n
        stats = {}
        for shard in range(2):
            for gpu in range(2):
                name = f'lns_shard{shard}'
                folder = base / f'shard{shard}'
                trace = folder / f'{name}_stats_gpu{gpu}.json'
                programs = table(folder / f'{name}_gpu{gpu}.csv')
                for r in json.loads(trace.read_text())['puzzles']:
                    pid = r['id']
                    assert r['valid'] and pid not in stats and not r.get('error')
                    assert json.loads(programs[pid]) == json.loads(final[pid])
                    stats[pid] = (r, trace.relative_to(ROOT).as_posix())
        assert set(stats)==set(before)==set(final)
        for pid, (s, origin) in stats.items():
            if s['init_ops']-s['final_ops'] not in (1, 2):
                continue
            x, y = Graph(puzzles[pid], before[pid]), Graph(puzzles[pid], final[pid])
            assert (x.length, y.length) == (s['init_ops'], s['final_ops'])
            ref = Graph(puzzles[pid],frozen[pid])
            assert x.peak == s['init_pk'] and y.peak == s['final_pk']
            by_name = {k:r['ops_saved'] for k,r in s['neighborhoods'].items() if r['ops_saved']}
            matched.append(dict(pid=pid, wave=wave, trace=origin,
                                closer_to_frozen=y.length-ref.length, frozen_ops=ref.length,
                                frozen_program_match=int(y.prog_hash==ref.prog_hash),
                                frozen_pool_match=int(y.pool==ref.pool),
                                saved_by=';'.join(f'{k}:{v}' for k,v in sorted(by_name.items())),
                                isolated=int(s['lns_strict_wins']==1 and not s['post_warm_wins']
                                             and not s['lns_lateral_hops'] and not s['lns_peak_wins']),
                                strict_lns=s['lns_strict_wins'], warm=s['post_warm_wins'],
                                lateral=s['lns_lateral_hops'], peak_wins=s['lns_peak_wins'], **compare(x,y)))
        time.sleep(.05)
    dump('warm.csv', matched)
    print('warm', Counter((r['wave'],r['delta']) for r in matched))
    return matched


if __name__ == '__main__':
    assert __debug__ and os.getpriority(os.PRIO_PROCESS, 0)>=12 and len(os.sched_getaffinity(0))==1
    start=time.monotonic()
    assert time.time()+90 < int(os.environ['SANTA_DEADLINE'])
    signal.alarm(70)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        assert os.environ[k]=='1'
    for path, expected in [(DATA, 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'),
                           (HEAD, '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'),
                           (ROOT/'src/verifier.py', '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106')]:
        assert sha256(path.read_bytes()).hexdigest() == expected
    puzzles = load_puzzles(DATA)
    archived(puzzles)
    portfolio(puzzles)
    print('elapsed_s',round(time.monotonic()-start,3),'cpu_s',round(time.process_time(),3))
