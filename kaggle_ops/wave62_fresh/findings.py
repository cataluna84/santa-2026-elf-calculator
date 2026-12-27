"""Summarize verified pair movements separately from full-file scoring."""
import csv,json,statistics
from collections import Counter
from datetime import datetime,timezone
from panel import HERE,ROOT,check,sha,read,write,dump,table
from audit import MANIFEST


def records(file):
    def norm(x):
        try:return int(x)
        except ValueError:
            try:return float(x)
            except ValueError:return x
    with (HERE/file).open(newline='') as f:
        return [{k:norm(v) for k,v in row.items()} for row in csv.DictReader(f)]


def distribution(vs):
    return [round(x,5) for x in [min(vs),statistics.median(vs),statistics.mean(vs),max(vs)]]


def paired(data):
    d=[p['b_minus_a'] for p in data]
    ea=[p['b_end']-p['ref'] for p in data]
    return dict(n=len(d),shorter=sum(x<0 for x in d),equal=d.count(0),longer=sum(x>0 for x in d),
                diff=distribution(d),b_deficit=distribution([p['b_vs_ref'] for p in data]),
                a_strict=sum(p['a_strict'] for p in data),b_strict=sum(p['b_strict'] for p in data),
                b_init_equal=sum(p['b_init']==p['ref'] for p in data),
                b_equal=sum(p['b_vs_ref']==0 for p in data),b_near=sum(p['b_near'] for p in data),
                b_recovered=sum(p['b_recovered'] for p in data),b_cost=sum(p['archive']-p['ref'] for p in data),
                b_left=sum(p['b_vs_ref'] for p in data),
                init_recovery=sum(p['archive']-p['b_init'] for p in data),
                b_endpoint_gap=distribution(ea),b_end_near=sum(x<=1 for x in ea),
                b_final_equals_a_init=sum(p['b_final_equals_a_init'] for p in data))


def details(arms):
    return dict(n=len(arms),cost=distribution([r['cost'] for r in arms]),
                cycles=distribution([r['iterations']/360 for r in arms]),
                iters=distribution([r['iterations'] for r in arms]),
                elapsed_ms=distribution([r['engine_ms'] for r in arms]),
                minimum_cycles=sum(r['iterations']>=360 for r in arms),
                adoption=sum(r['adopted'] for r in arms),failed_compact=sum(not r['compact_feasible'] for r in arms),
                quench=sum(r['quenched'] for r in arms),
                init_shorter=sum(r['init']<r['raw'] for r in arms),
                walk_shorter=sum(r['observed']<r['init'] for r in arms),
                shortening=sum(r['observed']<r['raw'] for r in arms),
                same_best_pool=sum(r['best_pool']==r['init_pool'] for r in arms),
                same_best_graph=sum(r['best_graph']==r['init_graph'] for r in arms),
                new_endpoint_pool=sum(r['end_pool_changed'] for r in arms),
                new_endpoint_graph=sum(r['end_graph_changed'] for r in arms),
                endpoint_above=sum(r['end']>r['best'] for r in arms),
                endpoint_below=sum(r['end']<r['best'] for r in arms),
                end_minus_best=distribution([r['end']-r['best'] for r in arms]),
                end_minus_ref=distribution([r['end']-r['reference'] for r in arms]),
                endpoint_unequal_internal=sum(r['internal_discrepancy']!=0 for r in arms),
                maximum_peak=max(max(r[k+'_peak'] for k in ['init','best','end']) for r in arms),
                slots=Counter(r['slot'] for r in arms),
                counts={item:sum(r[item] for r in arms) for item in ('moves','kicks','kick_accepts','neutral','cone','lateral','hub')})


def summary():
    check()
    assert sha(HERE/'manifest.json')==MANIFEST
    m=read(HERE/'manifest.json'); j=read(HERE/'audit.json')
    s=read(HERE/'score_union.json'); ref=read(HERE/'baseline.json')
    assert s['expected_count']==1000==s['valid_count'] and s['valid'] and s['error_count']==0
    assert s['total_score']==j['alternatives']['union']['expected_sum']<=ref['total_score']==123687
    assert s['peak_live_at_cap_count']>0 and j['alternatives']['union']['regressed']==0
    assert sha(HERE/'scratch_union.csv')==j['alternatives']['union']['sha']
    p=records('pairs.csv')
    screening=[r for r in records('attempts.csv') if r['phase']!='aa']
    assert len(screening)==72 and len(p)==36
    item=[]
    for k in [r['id'] for r in m['panel']]:
        subset=sorted((q for q in p if q['id']==k),key=lambda q:q['seed'])
        assert len(subset)==3 and [q['seed'] for q in subset]==m['seeds']
        a=[q['a_vs_ref'] for q in subset]; b=[q['b_vs_ref'] for q in subset]
        r=subset[0]; starts=r['archive']-r['ref']
        item.append(dict(id=k,reference=r['ref'],archive=r['archive'],debt=starts,post_init_min=min(x['b_init'] for x in subset),
                     A_min=min(a),A_med=statistics.median(a),A_max=max(a),
                     B_min=min(b),B_med=statistics.median(b),B_max=max(b),
                     B_1=b[0],B_2=b[1],B_3=b[2],B_near=sum(x<=1 for x in b),
                     A_strict=int(min(a)<0),B_strict=int(min(b)<0),
                     B_exclusive=int(min(b)<0<=min(a)),best_gap=min(b)-min(a),
                     saved=max(0,-min(a+b))))
    assert sum(v['saved'] for v in item)==ref['total_score']-s['total_score']
    dump(HERE/'items.csv',item)
    strata={'short':[x for x in p if x['ref']<100],'long':[x for x in p if x['ref']>=100]}
    for r in m['panel']:
        strata[r['cohort']]=[x for x in p if x['id'] in {v['id'] for v in m['panel'] if v['cohort']==r['cohort']}]
    stats=dict(all=paired(p),seeds={seed:paired([q for q in p if q['seed']==seed]) for seed in m['seeds']},
               groups={k:paired(v) for k,v in strata.items()},
               arms={a:details([r for r in screening if r['arm']==a]) for a in 'AB'},
               by_id={k:sum(r[k] for r in item) for k in ('A_strict','B_strict','B_exclusive','saved')},
               near_ids=sum(r['B_min']<=1 for r in item),
               both_private=sum(x['private_A']>0 and x['private_B']>0 for x in p),
               raw_overlap=distribution([x['overlap'] for x in p]),
               initial_overlap=distribution([x['post_overlap'] for x in p]),
               gap_best_ids=distribution([r['best_gap'] for r in item]),
               utc={k:datetime.fromtimestamp(v,timezone.utc).strftime('%H:%M:%S.%f')[:12] for k,v in j['timing'].items() if v>1e9})
    write(HERE/'findings.json',stats)
    print('Verified score',s['total_score'],stats['by_id'],'B near IDs',stats['near_ids'])


if __name__=='__main__':
    summary()
