"""Summarize historical endpoint differences only. No solver or graph enumeration."""
import csv,json,os,signal,statistics,time
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parent
assert len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
assert time.time()+60<int(os.environ['SANTA_DEADLINE'])
signal.alarm(30)
def records(name):
    with (base/(name+'.csv')).open() as f:
        return [{k:int(v) if v.lstrip('-').isdigit() else v for k,v in row.items()} for row in csv.DictReader(f)]
warm=records('warm')
near=records('nearest')
port=records('portfolio')
assert len(warm)==54 and len(near)==633 and len(port)==1249
assert all(r['delta'] in (1,2) for r in port+warm)
def summarize(rows):
    c=Counter()
    def add(r):
        c['total']+=1
        c['one']+=r['delta']==1
        c['repeats']+=bool(r['old_repeats'] or r['new_repeats'])
        c['fresh']+=r['added']>0
        c['removed_shared']+=r['removed_shared']>0
        c['added_shared']+=r['added_shared']>0
        c['export']+=r['internal_exports']>0
        c['over_three_targets']+=r['affected_first_targets']>3
        c['over_three_recipes']+=r['terminal_changes']>3
        c['nonleaf']+=r['protected']
        c['leaf_route_excluded']+=r['leaf_route_excluded']
        c['single_deletion']+=r['removed']==1 and not r['added']
        c['one_component']+=r['components']==1
        c['reducing_uses_fresh']+=r['reducing_with_new']>0
        c['reducing_exports']+=r['reducing_export']>0
        c['reducing_multireader']+=r['reducing_multireader']>0
        c['no_leaf_reducing']+=r['reducing_leaf_compatible']==0 and r['reducing_components']>0
        c['internal_only']+=r['terminal_changes']==0
        c['other_frozen']+=r.get('closer_to_frozen',0)>0
        c['same_pool_frozen']+=r.get('frozen_pool_match',0)
    for r in rows:
        add(r)
    for k in ['removed','added','terminal_changes','internal_changes','affected_first_targets','components','largest','distance']:
        vals=[r[k] for r in rows]
        if vals:
            c[k]=[min(vals),statistics.median(vals),round(statistics.mean(vals),2),max(vals)]
    return dict(c)
groups={'warm':warm,'single_logged_win':[r for r in warm if r['isolated']],
        'near':near,'near_one':[r for r in near if r['delta']==1],
        'near_two':[r for r in near if r['delta']==2],
        'near_distance_le9':[r for r in near if r['distance']<=9],
        'warm_no_duplicate':[r for r in warm if not (r['old_repeats'] or r['new_repeats'])],
        'near_no_duplicate':[r for r in near if not (r['old_repeats'] or r['new_repeats'])]}
res={k:summarize(v) for k,v in groups.items()}
res['sources']={k:sum(s[k] for s in records('sources')) for k in ['rows','near','duplicates','unique','invalid','skipped_header']}
res['warm_unique']=len(set(r['pid'] for r in warm))
res['warm_waves']=dict(Counter(r['wave'] for r in warm))
res['warm_attribution']=dict(Counter(r['saved_by'] for r in groups['single_logged_win']))
(base/'counts.json').write_text(json.dumps(res,indent=2)+'\n')
for k in ['warm','single_logged_win','near','near_one','near_two','near_distance_le9','warm_unique','warm_attribution']:
    print(k,res[k])
for rows in [groups['single_logged_win'],warm,near]:
    for r in sorted([r for r in rows if r['reducing_export'] and not (r['old_repeats'] or r['new_repeats'])],key=lambda r:r['distance'])[:4]:
        print(*[r.get(k,'-') for k in 'pid wave old_ops new_ops removed added terminal_changes internal_changes affected_first_targets internal_exports components reducing_components reducing_leaf_compatible saved_by'.split()])
