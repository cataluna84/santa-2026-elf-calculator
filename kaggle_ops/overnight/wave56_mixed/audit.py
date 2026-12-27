import csv, math, json
from stage import HERE,ROOT,read,write,sha,check,table,HEAD,DATA,HASH,load_puzzles,inputs
from verify56 import graph
from parents import dump

out=HERE/'outputs'


def numbers(f):
    with f.open(newline='') as s:
        return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(s)]


def verify_counts(x,h,b,p):
    k=x['id']
    stats,=numbers(out/(k+'_counts.csv'))
    bins=numbers(out/(k+'_strata.csv'))
    a=stats
    assert a['head']==x['ops'] and a['changes']==x['changes'] and a['terminal_changes']==x['terminals']
    assert a['private_each']==x['head_only'] and a['shared_nonstart']==len(h.keys()&b.keys())
    new={i for i in h.keys()&b.keys() if h[i]!=b[i]}
    readers=[{v for rule in g.values() for v in rule[1:]} for g in (h,b)]
    r,t=readers
    for name,vs in [('h',r),('s',t),('both',r&t),('either',r|t),('internal',(r&t)-set(p.targets))]:
        assert len(new&vs)==a['diff_read_'+name]
    bits=x['changes']
    assert a['possible']==1<<bits
    if bits==17:
        assert a['masks']==1<<17
    else:
        near=2*sum(math.comb(bits,i) for i in range(5))
        assert near<=a['masks']<=near+131072
    assert a['masks']==sum(a[v] for v in ('cycles','duplicate','unmixed','mixed'))
    assert a['mixed']>0 and bins
    for field in bins[0].keys()-{'excess','max_release'}:
        assert a[field]==sum(b[field] for b in bins)
    for row in bins:
        assert row['mixed']>0 and row['internal']>=row.get('cost_pass',0)>=row.get('lineage_pass',0)
        assert (row['max_release']>=row['excess']+3)==bool(row.get('cost_pass',0))
        assert row.get('short_controls',0)==(row['mixed'] if row['excess']<0 else 0)
    assert a['cost_pass']==a['lineage_pass']+sum(a[n] for n in ('missing_both','missing_a','missing_b'))
    assert a['lineage_pass']==a['jobs']+a['cap_skip'] and a['jobs']==a['jobs_tested']
    assert a['has_fresh']<=a['jobs']<=a['pairs'] and a['fresh']>=a['has_fresh']
    assert a['arithmetic_hits']==a['two']+a['three']==a['bridge_scheduled']+a['direct_cap']
    assert a['controls_selected']==a['donor_scheduled']==min(96,a['short_controls'])
    for arm,best in [('donor','best_h'),('bridge','best_b')]:
        assert a[arm+'_scheduled']==a[arm+'_valid']+a[arm+'_fail']
        assert bool(a[arm+'_valid'])==(a[best]<a['head'])
        assert (out/(k+'_'+arm+'.raw')).exists()==bool(a[arm+'_valid'])
    return dict(id=k,**a,min_excess=min(b['excess'] for b in bins),max_excess=max(b['excess'] for b in bins),
                max_release=max(b['max_release'] for b in bins),min_deficit=min(b['excess']+3-b['max_release'] for b in bins))


def main():
    assert __debug__
    check()
    d=read(HERE/'panel.json')
    assert all(sha((ROOT if '/' in k else HERE)/k)==v for k,v in d['files'].items())
    puzzles=load_puzzles(DATA)
    pairs=inputs(puzzles,d['panel'],HERE/'warm.csv')
    pilot=read(out/'pilot.json')
    queued=pilot['expiry']-3600
    assert pilot['status']=='complete' and pilot['parents']==6 and queued<=pilot['start']<pilot['expiry']
    report=read(next(out.glob('shard_*_summary.json')))
    assert report['mode']=='cpu' and report['threads']==1 and not report['gpu_count'] and report['puzzle_count']==3
    assert report['status']=='ok' and not report['run']['timed_out'] and report['run']['returncode']==0
    assert 0<pilot['elapsed']<=report['total_sec']<1080
    for f in report['produced_files']:
        assert sha(out/f['rel_path'])==f['sha256']
    trace=(out/'trace.log').read_text().splitlines()
    assert trace[0]=='positive=8:7 protected=8:8' and trace[-1].startswith('complete seconds=')
    result=[verify_counts(x,*pairs[x['id']],puzzles[x['id']]) for x in d['panel']]
    assert sum(a['masks'] for a in result)==int(trace[1].split()[1].split('=')[1])
    assert len({a['id'] for a in result})==3
    fields=set.union(*(set(a) for a in result))
    dump(HERE/'checked.csv',[{k:a.get(k,0) for k in sorted(fields)} for a in result])
    assert set(pilot['candidates'])=={f.name for f in out.glob('*.raw')}
    for a in result:
        print(a)
    print('elapsed',report['total_sec'],'queue',pilot['start']-queued,'build',pilot['build_sec'])


if __name__=='__main__':
    main()
