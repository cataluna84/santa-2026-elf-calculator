"""Serial, fail-closed comparison on the private worker; no rerun path."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

from frozen_graph import collect, graph
from src.verifier import load_puzzles, verify_program

OUT = Path('/kaggle/working')
PUZZLES = Path(os.environ['SANTA_PUZZLES_CSV'])
VERIFIER_HASH = '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'
PUZZLE_HASH = 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
PANEL_HASH = 'ad9dc34e2f5d995f10ac284d4bbe1c2ca44483952a3aa9f3733c8cab787cb7a2'


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2))


def inventory(p, prog):
    values, starts, _, children, _ = graph(p, prog)
    cuts, repeats = collect(p.id, p, prog)
    check(not repeats, 'ambiguous repeated value')
    out = {}
    for c in cuts:
        node = starts + c['root_write'] - 1
        blocked = {node} | {starts+int(x)-1 for x in c['helpers'].split()}
        stack = [node]
        while stack:
            for child in children[stack.pop()]:
                if child not in blocked:
                    blocked.add(child)
                    stack.append(child)
        kept = {x for j,x in enumerate(values) if j not in blocked}
        check(len(kept) == c['kept'], 'kept set mismatch')
        out[c['move'],values[node]] = dict(c, inputs=kept)
    return out


def validate_panel(row, p, head):
    valid = verify_program(p,head)
    check(valid.valid and valid.length == int(row['ops']) and valid.peak_live_regs == int(row['peak']),
          'reference length/peak mismatch')
    cuts = inventory(p,head)
    for move in ('S','H'):
        for budget in (4,5):
            group = [c for (m,_),c in cuts.items() if m==move and c['budget']>=budget]
            check(len(group)==int(row[f'{move}{budget}']), 'reference root mismatch')
            if move=='S':
                check(sum(c['queries'] for c in group)==int(row[f'S{budget}_queries']), 'reference query mismatch')
    return cuts


def audit(p, trace, frozen, aggregate):
    lines = trace.read_text().splitlines()
    check(len(lines)>=4 and lines[1]=='BEGIN H' and lines[-1]=='END', 'bad trace boundaries')
    start = json.loads(lines[0])
    check(verify_program(p,start).valid, 'invalid compacted program')
    post = inventory(p,start)
    # C++ stable-sorts each sweep by freed writes, breaking ties by post-compaction ID.
    ordered = {m:sorted((k for k in post if k[0]==m),
                         key=lambda k:(post[k]['freed'],post[k]['root_write'])) for m in 'HS'}
    observed, records = {}, []
    branch = None
    changed = False
    expired = False
    cursor = 0
    for line in lines[1:-1]:
        check(not changed, 'visited changed graph')
        if line.startswith('BEGIN '):
            check((branch is None and line=='BEGIN H') or
                  (branch=='H' and line=='BEGIN S' and (expired or cursor==len(ordered['H']))),
                  'truncated or duplicate sweep')
            branch = line[-1]
            cursor, expired = 0, False
            continue
        if line=='TIME':
            check(not expired and cursor<len(ordered[branch]), 'invalid deadline')
            expired = True
            continue
        fields = line.split()
        check(len(fields)==12 and fields[0]==branch and not expired, 'malformed trace')
        i,freed,k,q,deep,hits,witnesses,accepted,partial,rejects = map(int,fields[1:-1])
        seconds = float(fields[-1])
        key = ordered[branch][cursor]
        cursor += 1
        c = post[key]
        check(key not in observed and (i,freed,k)==(c['root_write'],c['freed'],c['kept']),
              'root mismatch')
        check(0<=deep<=q<=c['queries'] and 0<=accepted<=witnesses<=hits<=q
              and accepted in (0,1) and partial in (0,1) and 0<=rejects<=witnesses
              and math.isfinite(seconds) and seconds>=0, 'invalid probe count')
        if c['budget']<4:
            check(not deep, 'unexpected deep tier')
        if not partial:
            check(q==c['queries'], 'missing shallow probes')
            if c['budget']>=4 and not accepted:
                check(deep+hits>=q, 'missing deep probes')
        changed = bool(accepted)
        rec = dict(move=branch,post_write=i,budget=c['budget'],kept=k,expected=c['queries'],
                   queries=q,deep_queries=deep,hits=hits,witnesses=witnesses,accepted=accepted,
                   partial=partial,rejects=rejects,seconds=seconds)
        observed[key] = rec
        records.append(rec)
    check(changed or (branch=='S' and (expired or cursor==len(ordered['S']))), 'incomplete trace')
    for move,name in [('S','shifted_deep'),('H','hub_rebuild')]:
        m = aggregate[name]
        history = [r for r in records if r['move']==move]
        check(len(history)<=m['tries'] and not m['lateral'], 'unexpected aggregate')
        for a,b in [('queries','queries'),('deep_queries','deep_queries'),('hits','hits'),
                    ('partial','partial'),('accepted','accepts'),('rejects','peak49_52_rejects')]:
            check(sum(r[a] for r in history)<=m[b], 'aggregate mismatch')

    result = []
    for key,c in frozen.items():
        if c['budget']<4:
            continue
        post_cut = post.get(key)
        r = observed.get(key)
        if not post_cut:
            status = 'lost_root'
        elif c['budget']!=post_cut['budget'] or c['inputs']!=post_cut['inputs']:
            status = 'changed_cut'
        elif not r:
            status = 'not_visited'
        elif r['witnesses']:
            status = 'witness'
        elif r['partial']:
            status = 'partial'
        else:
            status = 'complete'
        result.append(dict(move=key[0],original_write=c['root_write'],budget=c['budget'],
                           expected=c['queries'],status=status,
                           post_write=post_cut['root_write'] if post_cut else None,
                           deep_queries=r['deep_queries'] if r else 0))
    return dict(initial_ops=len(start),initial=records,coverage=result)


def command(arm,pid,folder,puzzles,head,seed_only=False):
    cmd = [f'cpp/panel_{arm}/triwalk_{arm}', '--puzzles', str(puzzles), '--ids',pid,
           '--init',str(head),'--threads','1','--islands','1','--no-cold-island','--no-multi-island',
           '--seconds-per-puzzle','60','--seed','490191','--out-dir',str(folder),
           '--out-csv',str(folder/'answer.csv')]
    if seed_only:
        cmd += ['--seed-only']
    elif arm=='v11':
        cmd += ['--shifted-deep','--hub-rebuild']
    return cmd


def flags_off():
    paths = []
    pid = 'case_0001'
    pfile, hfile = Path('synthetic.csv'),Path('synthetic_head.csv')
    with pfile.open('w') as f:
        w = csv.writer(f)
        w.writerow(['id','starting_values','targets','value_limit','registers'])
        w.writerow([pid,'[2,3]','[11]',100,48])
    with hfile.open('w') as f:
        w = csv.writer(f)
        w.writerow(['id','program'])
        w.writerow([pid,'[["*",1,1,2],["+",2,0,2]]'])
    for arm in ('v9','v11'):
        folder = Path('off_'+arm)
        subprocess.run(command(arm,pid,folder,pfile,hfile,True),check=True,timeout=10)
        check('rebuilds' not in json.loads((folder/'summary.json').read_text()),'off-path change')
        paths.append(folder/'answer.csv')
        answer, = rows(paths[-1])
        check(answer['id']==pid and verify_program(load_puzzles(pfile)[pid],json.loads(answer['program'])).valid,
              'flags-off verification failed')
    check(paths[0].read_bytes()==paths[1].read_bytes(),'flags-off CSV mismatch')
    print('FLAGS_OFF_CSV_IDENTICAL synthetic seed-only',flush=True)


def run_arm(arm, row, p, frozen):
    pid = p.id
    label = pid+'_'+arm
    folder = Path(label)
    trace = folder.with_suffix('.trace')
    cmd = command(arm,pid,folder,PUZZLES,'panel_head.csv')
    env = dict(os.environ, PANEL_WARM='1', OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1')
    if arm=='v11':
        env['PANEL_TRACE']=str(trace)
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (OUT/(label+'.log')).open('w') as f:
        proc = subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=115)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.monotonic()-start
    cpu = after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
    log = (OUT/(label+'.log')).read_text()
    check(proc.returncode==0 and 'PANEL_FALLBACK' not in log and
          f"PANEL_WARM {pid} 1 {row['ops']}" in log and
          'sec/puzzle=60 threads=1 (outer=1, islands=1) seed=490191' in log and
          'init_loaded=13 pool_loaded=0' in log and 'Valid: 1/1' in log,'invalid execution: '+label)
    answer, = rows(folder/'answer.csv')
    result = json.loads((folder/(pid+'.json')).read_text())
    info = json.loads((folder/'summary.json').read_text())
    prog = json.loads(answer['program'])
    ver = verify_program(p,prog,program_json=answer['program'])
    check(answer['id']==result['id']==pid and ver.valid and ver.peak_live_regs<=48 and
          result['program']==prog and len(prog)==info['total_best_ops']==result['length']<=int(row['ops']) and
          info['total_init_ops']==result['init_length']==int(row['ops']) and info['puzzles']==info['valid']==1
          and info['total_moves']==result['moves']>0 and 55<=result['elapsed_sec']<=wall+0.1,
          'invalid result: '+label)
    data = dict(id=pid,arm=arm,head=int(row['ops']),ops=len(prog),peak=ver.peak_live_regs,
                seconds=result['elapsed_sec'],wall=wall,cpu=cpu,child_max_kib=after.ru_maxrss,
                moves=result['moves'],verified=True,returncode=proc.returncode,command=cmd)
    if arm=='v11':
        moves, = info['rebuilds']
        check(moves['id']==pid and moves['used_init']==1, 'mismatched init')
        data.update(audit(p,trace,frozen,moves),counters=moves)
    else:
        check('rebuilds' not in info,'unexpected v9 trace')
    (OUT/(label+'.csv')).write_bytes((folder/'answer.csv').read_bytes())
    save(label+'.json',data)
    print(label, data['ops'], 'ops',round(wall,2),'s',flush=True)
    return data


def coverage(cases,tier=4):
    return {m:sum(r['move']==m and r['budget']>=tier and r['status'] in ('complete','witness')
                  for case in cases for r in case['v11']['coverage']) for m in 'SH'}


def main():
    check(OUT.is_dir() and digest(PUZZLES)==PUZZLE_HASH and digest('src/verifier.py')==VERIFIER_HASH
          and digest('panel.csv')==PANEL_HASH, 'frozen inputs changed')
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    check(len(os.sched_getaffinity(0))==1,'affinity failure')
    roster=rows('panel.csv')
    puzzles=load_puzzles(PUZZLES)
    heads=rows('panel_head.csv')
    head={r['id']:json.loads(r['program']) for r in heads}
    check(len(heads)==len(head)==len(roster)==13,'invalid head size')
    cuts={}
    for row in roster:
        pid=row['puzzle_id']
        cuts[pid]=validate_panel(row,puzzles[pid],head[pid])
    flags_off()
    unit = subprocess.run(['make','-C','cpp/panel_v11','test'],capture_output=True,text=True,timeout=160)
    (OUT/'tests.log').write_text(unit.stdout+unit.stderr)
    check(unit.returncode==0 and '0 failed.' in unit.stdout and '[SKIP]' not in unit.stdout,'unit gate failed')
    print('UNIT_GATE',unit.stdout.splitlines()[-2:],flush=True)
    state=dict(cases=[],gate=None,stop=None,core=list(os.sched_getaffinity(0)))
    for row in roster:
        pid=row['puzzle_id']
        case=dict(id=pid,stage=row['stage'],order=row['order'])
        for arm in row['order'].split('/'):
            case[arm]=run_arm(arm,row,puzzles[pid],cuts[pid])
        state['cases'].append(case)
        if len(state['cases'])==3:
            gate=coverage(state['cases'])
            state['gate']=gate
            print('GATE',gate,flush=True)
            if gate['S']<3 or gate['H']<2:
                state['stop']='initial_coverage'
        save('screen.json',state)
        if state['stop']:
            return
    state['small']=coverage(state['cases'][:11])
    state['five']=coverage(state['cases'][11:],5)
    state['stop']='panel_complete'
    save('screen.json',state)


if __name__=='__main__':
    main()
