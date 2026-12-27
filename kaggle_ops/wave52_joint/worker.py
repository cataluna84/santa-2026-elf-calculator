"""Remote-only CPU worker. The two modes run as separate interpreter processes."""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
from time import perf_counter, process_time

from contract import HEAD, PANEL, PUZZLES, SCORER
from joint import Graph, require, screen
from src.verifier import load_puzzles, verify_program

OUT = Path(os.environ['SANTA_OUTPUT_DIR'])
PUZ = Path(os.environ['SANTA_PUZZLES_CSV'])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, x):
    tmp = OUT/(name+'.part')
    tmp.write_text(json.dumps(x, separators=(',',':')))
    tmp.replace(OUT/name)


def load():
    require(digest(PUZ) == PUZZLES and digest('src/verifier.py') == SCORER, 'frozen input')
    require(digest('head.csv') == Path('panel.sha256').read_text().strip(), 'panel digest')
    puzzles = load_puzzles(PUZ)
    with open('head.csv') as f:
        rows = list(csv.DictReader(f))
    require([r['id'] for r in rows] == list(PANEL), 'ordered panel')
    for row in rows:
        pid = row['id']
        prog = json.loads(row['program'])
        p = puzzles[pid]
        require(len(prog) == PANEL[pid][1] and verify_program(p,prog).valid, 'invalid start')
        yield pid, p, prog


def preflight():
    from checks import fixtures
    start = process_time()
    wall = perf_counter()
    cases = list(load())
    fixtures(Graph(cases[0][1],cases[0][2]))
    counts = {}
    for pid, p, prog in cases:
        windows = list(Graph(p,prog).windows())
        counts[pid] = len(windows)
        require(len(set(windows)) == len(windows) == PANEL[pid][0], 'unique windows '+pid)
    require(sum(counts.values()) == 1377, 'windows')
    check = dict(cpu=process_time()-start,wall=perf_counter()-wall,counts=counts,
                 core=sorted(os.sched_getaffinity(0)),panel=digest('head.csv'),head=HEAD)
    print("PASS panel",check)
    dump('checks.json',check)


def ranked(p,prog):
    from rank_only import discover_bridge_nodes, extract_program_lineage
    from collections import Counter
    li = extract_program_lineage(p,prog)
    fan = Counter()
    for x,y,op in li.recipes.values():
        if op != 'UNIT1':
            fan.update({x,y})
    # The existing single-lineage pool also includes the optional unit value.
    values = li.values | {1}
    bridges = discover_bridge_nodes(p, sorted(values), Counter(li.values), val_hub_fanout=fan)
    return values | set(bridges)


def alarm(sig, frame):
    raise TimeoutError('screen budget')


def run():
    checks = json.loads((OUT/'checks.json').read_text())
    require(checks['panel'] == digest('head.csv') and checks['core'] == sorted(os.sched_getaffinity(0)),
            'preflight mismatch')
    cases = list(load())
    signal.signal(signal.SIGPROF, alarm)
    signal.signal(signal.SIGALRM, alarm)
    results = dict(stop='incomplete',cases=[],core=checks['core'])
    done = results['cases']
    dump('results.json', results)
    deadline = None
    for index,(pid,p,prog) in enumerate(cases):
        expected = PANEL[pid][0]
        rows = []
        case = dict(id=pid,expected=expected,status='started')
        done.append(case)
        ts,tw = process_time(),perf_counter()
        try:
            signal.setitimer(signal.ITIMER_PROF,29.6)
            timeout = 29.8 if deadline is None else min(29.8,deadline-tw)
            require(timeout > 0, 'remaining wall budget')
            signal.setitimer(signal.ITIMER_REAL,timeout)
            graph = Graph(p,prog)
            windows = list(graph.windows())
            require(len(set(windows)) == len(windows) == expected, 'coverage drift')
            halves = screen(graph,windows,lambda: ranked(p,prog),rows.append)
            require(len(rows)==2*expected, 'orientation count')
            case.update(unique_half_values=len(halves),status='complete',
                        overlaps_0170=sum(t[:4] == (30,22,32,23) for t in halves) if index==0 else None)
        finally:
            signal.setitimer(signal.ITIMER_PROF,0)
            signal.setitimer(signal.ITIMER_REAL,0)
            case.update(cpu=process_time()-ts,wall=perf_counter()-tw,orientations=len(rows),
                        child_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            dump(pid+'.json',rows)
            dump('results.json',results)
            print(case)
        require(case['cpu'] < 30 and sum(r['cpu'] for r in done) < 240, 'cpu')
        if index == 1:
            # Forecast at the slower measured rate; allow fixed startup and ranking time.
            unit = max(max(r['cpu'],r['wall'])/r['expected'] for r in done)
            forecast = [max(1.0, unit*PANEL[v][0]+0.25) for v,_,_ in cases[2:]]
            hard = min(178.0,2*sum(forecast))
            results.update(remaining_estimate=forecast,remaining_hard_wall=hard)
            dump('results.json',results)
            require(max(forecast)*1.25 < 29.6 and sum(forecast)*1.25 < hard, 'pilot fit')
            print('PILOT PASS',forecast,hard)
            deadline = perf_counter()+hard
    require(sum(r['orientations'] for r in done)==2754, 'final coverage')
    results['stop']='complete'
    dump('results.json',results)
    print('COMPLETE 1377 windows 2754 orientations')


if __name__ == '__main__':
    require(os.environ['SANTA_THREADS']=='1','single core')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    require(len(os.sched_getaffinity(0))==1,'affinity')
    {'checks':preflight, 'run':run}[sys.argv[1]]()
