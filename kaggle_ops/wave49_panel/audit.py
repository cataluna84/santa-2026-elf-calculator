"""Read-only scoring and evidence packaging, no compilation, search or ingestion."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
from zipfile import ZipFile, ZIP_DEFLATED

from launch import HERE, ROOT, RUN, SCORER, checked, previous
from src.verifier import verify_submission_csv

OUT = RUN/'outputs'
PUZZLES = ROOT/'data/puzzles.csv'
RESULTS = RUN/'audit'


def require(ok,why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_text())


def programs(path):
    with path.open() as f:
        return {r['id']:r['program'] for r in csv.DictReader(f)}


def save_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def full(arm,source,updates):
    path=RUN/f'{arm}_verified_full.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','program'])
        for pid,prog in source.items():
            w.writerow([pid,updates.get(pid,prog)])
    report=verify_submission_csv(path,PUZZLES)
    require(report.valid and report.valid_count==1000,'invalid full file')
    return dict(total=report.total_score,valid=report.valid_count,changed=sorted(updates),
                peak48=report.peak_live_at_cap_count)


def coverage(cases,tier):
    return {m:sum(r['move']==m and r['budget']>=tier and r['status'] in ('complete','witness')
                  for case in cases for r in case['v11']['coverage']) for m in 'SH'}


def verify_raw(case,arm,row):
    pid=case['id']
    record=case[arm]
    label=pid+'_'+arm
    raw=OUT/(label+'.csv')
    require(record==load(OUT/(label+'.json')),label+' inconsistent records')
    verify=verify_submission_csv(raw,PUZZLES,require_all_ids=False)
    require(verify.valid and set(verify.per_puzzle)=={pid},label+' invalid row')
    p=verify.per_puzzle[pid]
    require((p.length,p.peak_live_regs)==(record['ops'],record['peak']) and p.peak_live_regs<=48
            and p.length<=record['head']==int(row['ops']),label+' verifier discrepancy')
    log=(OUT/(label+'.log')).read_text()
    require(f"PANEL_WARM {pid} 1 {row['ops']}" in log and 'PANEL_FALLBACK' not in log
            and 'Valid: 1/1' in log and record['returncode']==0,label+' non-completion')
    cmd=record['command']
    for flag,val in [('--init','panel_head.csv'),('--ids',pid),('--threads','1'),('--islands','1'),
                     ('--seconds-per-puzzle','60'),('--seed','490191')]:
        require(cmd.count(flag)==1 and cmd[cmd.index(flag)+1]==val,label+' bad '+flag)
    require('--no-cold-island' in cmd and '--no-multi-island' in cmd and
            '--hub-rebuild-lateral' not in cmd and '--pool-csvs' not in cmd and
            all((flag in cmd)==(arm=='v11') for flag in ('--shifted-deep','--hub-rebuild')),label+' flags')
    return programs(raw)[pid]


def summarize(cases):
    diffs=[x['v9']['ops']-x['v11']['ops'] for x in cases]
    arms={}
    for a in ('v9','v11'):
        arms[a]=dict(ops=sum(c[a]['ops'] for c in cases),
                     wins=sum(c[a]['ops']<c[a]['head'] for c in cases),
                     cpu=sum(c[a]['cpu'] for c in cases),
                     wall=sum(c[a]['wall'] for c in cases),
                     max_child_kib=max(c[a]['child_max_kib'] for c in cases))
    return dict(n=len(cases),head=sum(c['v9']['head'] for c in cases),**arms,
                net_vs_v9=sum(diffs),mean=statistics.mean(diffs),median=statistics.median(diffs),
                min=min(diffs),max=max(diffs),wins=sum(d>0 for d in diffs),ties=diffs.count(0),
                losses=sum(d<0 for d in diffs),v11_only=sum(c['v11']['ops']<c['v9']['ops']==c['v9']['head']
                                                        for c in cases))


def main():
    RESULTS.mkdir(exist_ok=True)
    manifest=load(RUN/'manifest.json')
    for name,src in (('overlay.py',HERE/'overlay.py'),('screen_worker.py',HERE/'worker.py'),
                     ('panel.csv',RUN/'panel.csv'),('panel_head.csv',RUN/'panel_head.csv')):
        checked(src,manifest['hashes'][name])
    checked(ROOT/'src/verifier.py',SCORER)
    baseline=checked(previous.HEAD,previous.DIGEST)
    report=verify_submission_csv(baseline,PUZZLES)
    require(report.valid and report.valid_count==1000 and report.total_score==123757,'head')
    source=programs(baseline)
    require(all(source[i]==p for i,p in programs(RUN/'panel_head.csv').items()),'head mismatch')
    summary=load(OUT/'shard_00_summary.json')
    require(summary['status']=='ok' and summary['gpu_count']==0 and
            'FLAGS_OFF_CSV_IDENTICAL' in summary['run']['stdout_tail'],'preflight')
    screen=load(OUT/'screen.json')
    with (RUN/'panel.csv').open() as f:
        panel=list(csv.DictReader(f))
    cases=screen['cases']
    require(len(cases) in (3,13) and len(screen['core'])==1,'screen size')
    require(len(list(OUT.glob('*.csv')))==len(cases)*2,'missing/extra raw answers')
    updates={'v9':{},'v11':{},'union':{}}
    pairs=[]
    trace=[]
    for row,c in zip(panel,cases):
        pid=row['puzzle_id']
        require(c['id']==pid and c['order']==row['order'] and c['stage']==row['stage'],'pair order')
        for arm in ('v9','v11'):
            prog=verify_raw(c,arm,row)
            if c[arm]['ops']<int(row['ops']):
                updates[arm][pid]=prog
                if pid not in updates['union'] or len(json.loads(updates['union'][pid]))>c[arm]['ops']:
                    updates['union'][pid]=prog
        roots=c['v11']['coverage']
        require(len(roots)==len({r['original_write'] for r in roots}),'duplicate frozen root')
        for m in 'SH':
            for t in (4,5):
                elig=[r for r in roots if r['move']==m and r['budget']>=t]
                require(len(elig)==int(row[f'{m}{t}']),'denominator')
                if m=='S':
                    require(sum(r['expected'] for r in elig)==int(row[f'S{t}_queries']),'anchors')
        trace.extend(dict(id=pid,**r) for r in roots)
        pairs.append(dict(id=pid,group=row['group'],stage=row['stage'],order=row['order'],
                          head=int(row['ops']),v9=c['v9']['ops'],v11=c['v11']['ops'],
                          peak9=c['v9']['peak'],peak11=c['v11']['peak'],
                          cpu9=round(c['v9']['cpu'],3),cpu11=round(c['v11']['cpu'],3),
                          S_done=coverage([c],4)['S'],S=row['S4'],H_done=coverage([c],4)['H'],H=row['H4'],
                          S5_done=coverage([c],5)['S'],S5=row['S5'],H5_done=coverage([c],5)['H'],H5=row['H5']))
    check=coverage(cases[:3],4)
    passed=check['S']>=3 and check['H']>=2
    require(check==screen['gate'] and passed==(len(cases)==13),'gate misuse')
    small=coverage(cases[:11],4) if passed else None
    five=coverage(cases[11:],5) if passed else None
    enough=passed and small['S']>=9 and small['H']>=4 and five['S']>=2 and five['H']>=1
    metric=summarize(cases)
    full_scores={k:full(k,source,v) for k,v in updates.items()}
    for a in ('v9','v11'):
        require(full_scores[a]['total']==123757-metric['head']+metric[a]['ops'],'full score mismatch')
    status=dict(gate=check,small=small,five=five,coverage_ok=enough,
                consider_confirmation=enough and metric['net_vs_v9']>0 and metric['v11_only']>=2,
                full=full_scores,matched=metric,
                subsets={g:summarize([c for c,r in zip(cases,panel) if r['group']==g])
                         for g in ('slack','control')},
                statuses=Counter(r['status'] for r in trace),requested_seconds=120*len(cases),
                build=summary['build']['elapsed_sec'],run=summary['run']['elapsed_sec'])
    save_csv(RESULTS/'pairs.csv',pairs)
    save_csv(RESULTS/'coverage.csv',trace)
    (RESULTS/'summary.json').write_text(json.dumps(status,indent=2))
    for phase in ('build','run'):
        b=summary[phase]
        (RESULTS/(phase+'.log')).write_text(b['stdout_tail']+b['stderr_tail'])
    print(json.dumps(status,indent=2))
    with ZipFile(RUN/'wave50_cpu_panel.zip','w',ZIP_DEFLATED) as z:
        for src in (HERE/'overlay.py', HERE/'worker.py', HERE/'launch.py', HERE/'audit.py',
                    ROOT/'kaggle_ops/run_wave49_triwalk_v11.py'):
            z.write(src,src.relative_to(ROOT))
        for src in (RUN/'manifest.json',RUN/'panel.csv',RUN/'frozen_graph.py',OUT/'screen.json',
                    OUT/'tests.log',*sorted(OUT.glob('scored_*.log')),*sorted(RESULTS.iterdir())):
            z.write(src,'evidence/'+src.name)


if __name__=='__main__':
    main()
