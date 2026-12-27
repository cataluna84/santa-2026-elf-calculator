"""Read-only validation of saved arithmetic telemetry. No worker or solver imports."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from contract import HEAD, PANEL, PUZZLES, SCORER, BRIDGE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT/'runs/wave52_joint'
OUT = RUN/'outputs'
AUDIT = RUN/'audit'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(file):
    return json.loads((OUT/file).read_text())


def summarize(pid, case):
    data = load(pid+'.json')
    n = PANEL[pid][0]
    require(len(data) == n*2 == case['orientations'] and case['expected']==n, 'coverage '+pid)
    require(case['status']=='complete' and 0 < case['cpu'] < 30 and case['wall'] > 0,'time '+pid)
    seen = set()
    inv = halves = co = pairs = ctrl = ctrl_new = excl = prior = ctrl_zero = 0
    anchors = joint_windows = matches = same = inv_count = n_halves = excl_windows = 0
    for i in range(0,len(data),2):
        l,r = data[i:i+2]
        key = tuple(l['writes'])
        require(len(set(key))==7 and min(key)>0 and max(key)<=PANEL[pid][1]
                and key[1]<key[2] and key[3]<key[4] and key not in seen,'bad window '+pid)
        seen.add(key)
        require((l['orientation'],r['orientation'])==(0,1) and l['writes']==r['writes']
                and l['kept']==r['kept'] and l['control']==r['control'],'mismatched cuts')
        if l['control'] is not None:
            num,new = l['control']
            require(0<=new<=min(1,num) and num<3, 'control')
            ctrl += 1
            ctrl_new += new
            ctrl_zero += num==0
        if l['pairs'] or r['pairs']:
            joint_windows += 1
            excl_windows += l['control'] is None
        anchors += bool(any(l['halves']) or any(r['halves']))
        for x in (l,r):
            require(len(x['halves'])==len(x['inverse'])==2,'bad side')
            require(all(0<=a<=b for a,b in zip(x['halves'],x['inverse'])),'missing inverse')
            a,b = x['halves']
            require(0<=x['common']<=min(a,b) and len(x['pairs'])==a*b-x['common'],'bad join')
            inv += sum(v>0 for v in x['inverse'])
            inv_count += sum(x['inverse'])
            halves += sum(v>0 for v in x['halves'])
            n_halves += a+b
            co += a*b>0
            same += x['common']
            matches += bool(x['pairs'])
            require(len(set((z['x'][0],z['y'][0]) for z in x['pairs']))==len(x['pairs']),'duplicate')
            for p in x['pairs']:
                require(p['x'][0]!=p['y'][0] and [rec[0] for rec in p['recipes']]==list(key[3:]),
                        'pair witness')
                require(len(p['pool_members'])==2 and all(type(v) is bool for v in p['pool_members']),
                        'missing pool status')
                pairs += 1
                if x['control'] is None:
                    excl += 1
                    prior += all(p['pool_members'])
    require(len(seen)==n and case['unique_half_values']<=n_halves,'window count')
    return dict(id=pid,windows=n,orientations=2*n,inverse_sides=inv,inverse_values=inv_count,
                built_sides=halves,built_values=n_halves,distinct_half_keys=case['unique_half_values'],
                windows_with_half=anchors,both_sides=co,same_value_excluded=same,
                joint_orientations=matches,joint_windows=joint_windows,joint_pairs=pairs,
                ctrl_windows=ctrl,ctrl_with_one_new=ctrl_new,ctrl_direct=ctrl_zero,
                exclusive_windows=excl_windows,exclusive_pairs=excl,exclusive_in_pool=prior,
                cpu=case['cpu'],wall=case['wall'])


def audit():
    AUDIT.mkdir(exist_ok=True)
    m=json.loads((RUN/'manifest.json').read_text())
    for p,h in [('src/verifier.py',SCORER),('src/cpsat_recomb.py',BRIDGE),('data/puzzles.csv',PUZZLES),
                ('submissions/frontier_merged_head_20261226.csv',HEAD)]:
        require(digest(ROOT/p)==h,'pin: '+p)
    for name,h in m['hashes'].items():
        p = ROOT/name if name.startswith('src/') else (HERE/name if (HERE/name).exists() else RUN/name)
        require(digest(p)==h,'packaged digest '+name)
    server=m['server']
    require(m['dataset_private'] and server['is_private'] and server['current_version_number']==m['version']
            and not any(server['enable_'+k] for k in ['internet','tpu','gpu']), 'privacy')
    sh=load('shard_00_summary.json')
    require(sh['status']=='ok' and sh['gpu_count']==0 and sh['mode']=='cpu' and sh['threads']==1
            and sh['bundle_info']['tar_sha256']==m['tar'] and sh['puzzle_count']==8,'worker')
    for k in ('build','run'):
        rec = sh[k]
        require(rec['returncode']==0,'failed '+k)
        (AUDIT/(k+'.log')).write_text(rec['stdout_tail']+'\n'+rec['stderr_tail'])
    check=load('checks.json')
    require(check['panel']==m['hashes']['head.csv'] and check['head']==HEAD and
            check['counts']=={p:n for p,(n,ops) in PANEL.items()} and
            sh['build']['stdout_tail'].count('PASS ')==5,'gates')
    res=load('results.json')
    require(res['core']==check['core'] and len(check['core'])==1 and res['stop']=='complete'
            and [c['id'] for c in res['cases']]==list(PANEL),'case order')
    require(len(res['remaining_estimate'])==6 and max(res['remaining_estimate'])*1.25<29.6
            and sum(res['remaining_estimate'])*1.25<res['remaining_hard_wall'],'pilot fit')
    out=[summarize(c['id'],c) for c in res['cases']]
    totals={k:sum(r[k] for r in out) for k in out[0] if k!='id'}
    require(totals['windows']==1377 and totals['orientations']==2754 and totals['cpu']<240,'coverage')
    with (AUDIT/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    summary=dict(totals=totals,baseline=123757,valid_reference=1000,
                 preflight_seconds=sh['build']['elapsed_sec'],run_seconds=sh['run']['elapsed_sec'],
                 worker_seconds=sh['total_sec'])
    (AUDIT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


def package():
    with ZipFile(RUN/'wave52_joint_substitution.zip','w',ZIP_DEFLATED) as z:
        for p in [*sorted(HERE.glob('*.py')),ROOT/'kaggle_ops/wave49_panel/launch.py',
                  ROOT/'kaggle_ops/run_wave49_triwalk_v11.py',ROOT/'kaggle_ops/worker_template.py',
                  ROOT/'kaggle_ops/package_dataset.py']:
            z.write(p,p.relative_to(ROOT))
        for p in [RUN/'manifest.json',RUN/'rank_only.py',OUT/'checks.json',OUT/'results.json',
                  *[OUT/(pid+'.json') for pid in PANEL],
                  *[AUDIT/name for name in ('summary.json','cases.csv','build.log','run.log')]]:
            z.write(p,'evidence/'+p.name)


if __name__=='__main__':
    audit()
    package()
