"""Read remote stdout as data only; no synthesis and no rerolls."""
import csv,json,statistics
from collections import Counter, defaultdict
from pathlib import Path
from panel import HERE,ROOT,HEAD,DATA,OLD,check,inspect,load_puzzles,sha,read,write,digest,table,dump
from src.verifier import Puzzle

OUT=HERE/'outputs'
MANIFEST='d8a393c66906fcc49c76c9236c583d20b1792c94ce7abd60e12af6cc8ad7d390'
PILOT=['scored_0292','scored_0992']
TOY={'plant':3,'minimal':2}
SOURCE=Path(__file__).resolve().parent


def frozen():
    check()
    assert sha(HERE/'manifest.json')==MANIFEST
    m=read(HERE/'manifest.json')
    assert sha(HERE/'warm.csv')==m['warm'] and sha(HERE/'selection.csv')==m['selection']
    assert m['seeds']==[620001,620002,620003] and m['aa_seed']==620000
    p=read(HERE/'provenance.json')
    assert all(sha(SOURCE/k)==v for k,v in p['sources'].items())
    assert all(sha(ROOT/k)==v for k,v in m['metadata'].items())
    assert all(sha(ROOT/'submissions'/k)==v for k,v in m['snapshots'].items())
    assert sha(ROOT/'cpp/triwalk_v11/engine.hpp')==p['engine_before']
    ids={x['id'] for x in m['panel']}
    assert len(ids)==12 and len(set(m['holdout']))==12
    assert len(ids|set(m['holdout'])|set(m['controls']))==26
    selection=table(HERE/'selection.csv')
    assert {k for k,v in selection.items() if v['role']=='screen'}==ids
    assert {k for k,v in selection.items() if v['role']=='reserved'}==set(m['holdout'])
    assert all(digest(m['salt']+k)==v['sort'] for k,v in selection.items())
    h=table(HEAD); ps=load_puzzles(DATA); warm=table(HERE/'warm.csv')
    assert len(h)==len(selection)==len(ps)==1000 and list(h)==list(ps)
    assert set(warm)==ids|set(m['controls'])
    pool={}
    for r in m['panel']:
        k=r['id']
        assert h[k]['program']==warm[k]['A'] and table(ROOT/'submissions'/r['archive'])[k]['program']==warm[k]['B']
        for arm in 'AB':
            v,values=inspect(ps[k],warm[k][arm])
            assert v==r[arm]
            pool[k,arm]=values
        x,y=pool[k,'A'],pool[k,'B']
        assert x-y and y-x and len(x&y)/len(x|y)==r['overlap']
        assert 11*r['A']['ops']<=10*r['B']['ops']<=13*r['A']['ops']
    for k,r in m['controls'].items():
        assert table(OLD)[k]['program']==warm[k]['A'] and h[k]['program']==warm[k]['B']
        for arm in 'AB':
            assert r[arm]==inspect(ps[k],warm[k][arm])[0]
    return m,ps,h,pool,p


def timestamps(j,s):
    assert j['expiry']-3600 <= j['start'] < j['expiry']
    assert j['elapsed']<=s['total_sec']<=2400 and j['elapsed']<j['stop_s']<=2310
    assert s['bundle_info']['tar_sha256']==read(HERE/'provenance.json')['bundle']
    return dict(start=j['start'], end=j['utc'], total_worker=s['total_sec'],
                elapsed=j['elapsed'], build=j['build_s'])


def parse(p,stdout,walk):
    stats,*programs=stdout.splitlines()
    assert len(programs)==(2 if walk else 1)
    attrs={k:int(v) for k,v in (kv.split('=') for kv in stats.split())}
    return attrs,programs,[inspect(p,raw) for raw in programs]


def toy(j,raw):
    assert j['controls']=={'scored_0459':[78,77],'scored_0078':[98,96],
                            'plant':[3,2,2],'minimal':[2,2,2]}
    p=Puzzle(id='toy',starting_values=(2,3),targets=(5,6),value_limit=100,registers=48)
    for case in TOY:
        for suffix in ('','_walk'):
            stats,_,rows=parse(p,raw[case+suffix],bool(suffix))
            assert rows[0][0]['ops']==2
            if suffix:assert stats['iterations']>0
    return {case+t for case in TOY for t in ['','_walk']}


def verify():
    m,ps,h,pool,p=frozen()
    panel={r['id']:r for r in m['panel']}
    j=read(OUT/'pilot.json'); raw=read(OUT/'private.json'); s=read(OUT/'shard_00_summary.json')
    assert j['status']=='complete' and s['status']=='ok' and not s['run']['timed_out'] and s['run']['returncode']==0
    assert j['cores']==s['logical_cores'] and j['cores']>=4 and s['threads']==4 and s['gpu_count']==0
    assert s['mode']=='cpu' and s['puzzle_count']==12 and s['batch_id']==HERE.name
    output_hashes={f['rel_path']:f['sha256'] for f in s['produced_files']}
    for n in ('pilot.json','private.json','build.log'):
        assert output_hashes[n]==sha(OUT/n)
    timing=timestamps(j,s)
    toy_tags=toy(j,raw)
    expected={f'{k}_{n}_{a}':(k,seed,a) for k in panel for n,seed in enumerate(m['seeds']) for a in 'AB'}
    aa={f'{k}_aa_{t}':(k,m['aa_seed'],'A') for k in PILOT for t in ('left','right')}
    all_tags={**aa,**expected}
    assert set(raw)==toy_tags|set(all_tags)|{tag+'_init' for tag in all_tags}
    assert len(j['rounds'])==19 and len(j['initializations'])==len(all_tags)==76
    assert [r['number'] for r in j['rounds']]==list(range(-1,18))
    assert [r['phase'] for r in j['rounds']]==['aa','pilot']+['screen']*17
    assert set(j['rounds'][0]['tags'])==set(aa)
    assert set(j['rounds'][1]['tags'])=={k+'_0_'+a for k in PILOT for a in 'AB'}
    assert j['projected_remaining']==17*max(j['pilot_s'],j['aa_s'])
    assert j['stop_s']<=2310 and j['rounds'][1]['start']+j['pilot_s']+1.2*j['projected_remaining']+90<j['stop_s']
    timing.update(aa=j['aa_s'],pilot=j['pilot_s'],projected=j['projected_remaining'],
                  decision_stop=j['stop_s'],first_start=j['rounds'][0]['start'],
                  screen_start=j['rounds'][1]['start'],rounds=sum(b['seconds'] for b in j['rounds']),
                  solve_core=0.,aa_core=0.,init=sum(x['cost'] for x in j['initializations']))
    init={x['tag']:x for x in j['initializations']}
    assert set(init)==set(all_tags)
    rows={}; values={}; wins=[]; scratch=defaultdict(dict)
    for b in j['rounds']:
        times=[]
        assert b['tags']==[x['tag'] for x in b['observed']] and len(b['tags'])==4
        assert len({all_tags[tag][0] for tag in b['tags']})==2
        for slot,x in enumerate(b['observed']):
            tag=x['tag']
            k,seed,a=all_tags[tag]
            u=init[tag]; ref=panel[k]['A']['ops']
            assert tag not in rows and slot==x['slot']
            for y in (u,x):
                assert (y['id'],y['seed'],y['arm'])==(k,seed,a) and y['rc']==0
            assert u['raw']==panel[k][a]
            ist,ip,ir=parse(ps[k],raw[tag+'_init'],False)
            st,wp,wr=parse(ps[k],raw[tag],True)
            assert ist==u['stats'] and st==x['stats']
            assert st['iterations']>0 and st['engine_ms']>=57000 and 57<=x['cost']<78
            assert ir[0][0]==u['compact'] and wr[0][0]==x['best'] and wr[1][0]==x['endpoint']
            assert x['best']['ops']<=u['compact']['ops']<=u['raw']['ops']
            if not (ist['adopted'] or ist['quenched']):
                assert json.loads(ip[0])==json.loads(table(HERE/'warm.csv')[k][a])
            start=x['start']; stop=start+x['cost']
            assert b['start']<=start<stop<=b['start']+b['seconds']
            times.append((start,stop))
            timing['aa_core' if tag in aa else 'solve_core']+=x['cost']
            row=dict(tag=tag,id=k,family=panel[k]['family'],seed=seed,arm=a,phase=b['phase'],batch=b['number'],slot=slot,
                     reference=ref,raw=u['raw']['ops'],init=u['compact']['ops'],best=x['best']['ops'],end=x['endpoint']['ops'],
                     init_s=u['cost'],start=start,cost=x['cost'],**ist,**st)
            states={'init':ir[0],'best':wr[0],'end':wr[1]}
            for name,(data,vs) in states.items():
                values[tag,name]=vs
                for fld in ['peak','sha','pool','graph']:row[name+'_'+fld]=data[fld]
            best=min(row[q] for q in states)
            row.update(observed=best,delta=best-ref,strict=int(best<ref),near=int(best<=ref+1),
                       endpoint_delta=row['end']-ref,internal_discrepancy=row['end']-st['graph_end_ops'],
                       end_graph_changed=int(row['init_graph']!=row['end_graph']),
                       end_pool_changed=int(row['init_pool']!=row['end_pool']))
            rows[tag]=row
            if best<ref:
                which='best' if row['best']==best else 'end'
                wins.append(dict(tag=tag,which=which,reference=ref,ops=best,sha=row[which+'_sha']))
                for label in (['AA'] if tag in aa else [a,'union']):
                    if best<scratch[label].get(k,(ref,))[0]:
                        scratch[label][k]=(best,wp[0 if which=='best' else 1],tag)
        overlap=min(t[1] for t in times)-max(t[0] for t in times)
        assert overlap>56
        timing['min_overlap']=min(overlap,timing.get('min_overlap',overlap))
    assert set(rows)==set(all_tags)
    pairs=[]; distinct=set(panel)
    for k,r in panel.items():
        for n,seed in enumerate(m['seeds']):
            a,b=[rows[f'{k}_{n}_{arm}'] for arm in 'AB']
            assert a['batch']==b['batch']
            x,y=[values[t['tag'],'init'] for t in (a,b)]
            exposure=x!=y and a['init_graph']!=b['init_graph']
            if not exposure:distinct.discard(k)
            pair=dict(id=k,seed=seed,batch=a['batch'],exposed=int(exposure),private_A=len(x-y),private_B=len(y-x),
                     overlap=r['overlap'],post_overlap=len(x&y)/len(x|y) if x|y else 1.,
                     ref=a['reference'],archive=b['raw'],a_init=a['init'],b_init=b['init'],
                     a_best=a['best'],b_best=b['best'],a_end=a['end'],b_end=b['end'],
                     a_vs_ref=a['delta'],b_vs_ref=b['delta'],b_minus_a=b['observed']-a['observed'],
                     b_near=b['near'],b_strict=b['strict'],a_strict=a['strict'],
                     b_recovered=b['raw']-b['observed'],a_cost=a['cost'],b_cost=b['cost'],
                     b_final_equals_a_init=int(b['end_graph']==a['init_graph']))
            pairs.append(pair)
    assert len(distinct)>=9 and sorted(distinct)==j['exposed']
    aa_diagnostics={}
    for k in PILOT:
        l,r=[rows[f'{k}_aa_{z}'] for z in ('left','right')]
        assert j['aa_init_match'][k]==(l['init_sha']==r['init_sha'])
        aa_diagnostics[k]={key:[l[key],r[key]] for key in ['init','best','end','iterations','cost']}
        aa_diagnostics[k].update(same_init=j['aa_init_match'][k],same_best=l['best_sha']==r['best_sha'],
                                 same_end=l['end_sha']==r['end_sha'])
    dump(HERE/'attempts.csv',list(rows.values()))
    dump(HERE/'pairs.csv',pairs)
    alternatives={}
    for label in ('union','A','B','AA'):
        gains=scratch[label]
        if label!='union' and not gains:continue
        data={k:dict(id=k,program=gains[k][1]) if k in gains else r for k,r in h.items()}
        file=HERE/('scratch_'+label+'.csv')
        assert not file.exists()
        dump(file,list(data.values()))
        actual=table(file)
        assert actual==data and list(actual)==list(h)
        changed={k for k in h if actual[k]!=h[k]}
        assert set(gains)==changed and all(inspect(ps[k],actual[k]['program'])[0]['ops']<panel[k]['A']['ops'] for k in gains)
        alternatives[label]=dict(changes={k:dict(tag=z[2],ops=z[0]) for k,z in gains.items()},
                                file=file.name,sha=sha(file),regressed=0,expected_sum=sum(len(json.loads(r['program'])) for r in actual.values()))
    write(HERE/'audit.json',dict(timing=timing,aa=aa_diagnostics,controls=j['controls'],exposed=sorted(distinct),
          private_returns=len(raw),observed_calls=len(rows),pairs=len(pairs),failures=[],
          strict=wins,alternatives=alternatives,hashes=output_hashes))
    print('verified',len(raw),'child returns;',len(rows),'walks;',len(pairs),'pairs;',len(distinct),'distinct IDs')
    print('strict',wins,'scratch',alternatives)
    print('timing',timing)


if __name__=='__main__':
    verify()
