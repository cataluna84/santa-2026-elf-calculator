"""Recompute the paired diagnostic from the sanitized CSV and JSON evidence alone."""
import csv
from collections import Counter, defaultdict
from itertools import zip_longest
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[2]/'runs/wave54_regbeam_rank_only'
OUT = RUN/'outputs'


def read(path):
    return json.loads(path.read_text())


def write_csv(name,rows):
    with (RUN/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def trace(tag,name):
    with (OUT/(tag+'.json.'+name+'.csv')).open() as f:
        return [{k:v if k=='nb' else float(v) if k=='est' else int(v)
                 for k,v in r.items()} for r in csv.DictReader(f)]


def visited_key(r):
    return tuple(r[k] for k in ('dag','pool','n','ops','peak','best','est'))


def validate(visits,ends,r,arm):
    by_layer = defaultdict(set)
    attempts = Counter()
    for v in visits:
        if v['layer']==0:
            attempts[v['nb']]+=1
        code = 0
        if v['best']>0:
            if v['ops']+v['n']>v['best']+4:
                code = 1
            elif v['layer'] and v['ops']+v['est']>v['best']+8+max(0,v['n']-4):
                code = 2
        assert v['decision']==code and v['skipped']==(code==1 or (code==2 and arm==0))
        active = by_layer[v['iteration'],v['layer']]
        assert len(active)<v['width'] and v['duplicate']==(not v['skipped'] and v['pool'] in active)
        if v['admitted']:
            active.add(v['pool'])
        assert v['admitted']+v['skipped']+v['duplicate']==1
        assert v['expanded']<=v['admitted'] and (arm or not v['inherited'])
        assert v['considered']==sum(v[k] for k in ('op_block','branch_dup','invalid','peak_block','evaluated'))
        assert v['children']+v['post_block']<=v['evaluated']+v['rescue']-v['rescue_invalid']-v['rescue_peak']
    assert sum(attempts.values())==r['lns_iters'] and visits
    assert all(attempts[nb]==info['attempts'] for nb,info in r['neighborhoods'].items())
    for e in ends:
        assert 0<=e['status']<=5 and (arm or not e['via'])
        assert (e['dce']>=0)==(e['status']>=3)
        assert (e['scheduled']>=0)==(e['final_ops']>=0)==(e['status']==5)
        if e['status']==5:
            assert e['final_ops']<=e['scheduled']


def short(e,key):
    return 0<=e[key]<e['best']


def counts(vs,es):
    eligible = [v for v in vs if v['best']>0 and v['layer']>0 and v['decision']!=1]
    exposed = [v for v in vs if v['decision']==2]
    admitted = [v for v in exposed if v['admitted']]
    expanded = [v for v in admitted if v['expanded']]
    c = dict(roots=sum(v['layer']==0 for v in vs),scanned=len(vs),
             count_loss=sum(v['decision']==1 for v in vs),eligible=len(eligible),
             exposed=len(exposed),vetoed=sum(v['skipped'] for v in exposed),
             would_dup=sum(v['duplicate'] for v in exposed),would_admit=len(admitted),would_expand=len(expanded),
             would_children=sum(v['children'] for v in expanded),
             would_dead=sum(not v['children'] for v in expanded),
             inherited_count=sum(v['inherited'] and v['decision']==1 for v in vs),
             inherited_dup=sum(v['inherited'] and v['duplicate'] for v in vs))
    for key,rows in [('eligible',eligible),('exposed',exposed),('would_admit',admitted),('would_expand',expanded)]:
        c['unique_'+key]=len({(v['dag'],v['pool']) for v in rows})
    for key in ('admitted','duplicate','expanded','unvisited','children','considered','op_block',
                'branch_dup','invalid','peak_block','evaluated','post_block','rescue','rescue_invalid','rescue_peak'):
        c[key]=sum(v[key] for v in vs)
    assert c['roots']+c['children']==c['scanned']+c['unvisited']+len(es)
    assert c['would_admit']+c['would_dup']+c['vetoed']==c['exposed']
    c['no_candidate']=sum(v['expanded'] and not v['considered'] for v in vs)
    c['stopped']=sum(v['expanded'] and not v['children'] for v in vs)
    c['eval_left']=c['evaluated']+c['rescue']-c['rescue_invalid']-c['rescue_peak']-c['children']-c['post_block']
    for prefix,rows in [('',es),('via_',[e for e in es if e['via']])]:
        c[prefix+'complete']=len(rows)
        c[prefix+'unique']=len({e['graph'] for e in rows})
        c[prefix+'complete_iters']=len({e['iteration'] for e in rows})
        for i,k in enumerate(('cap','dup_final','eval_timeout','dce_cost','sched_failed','valid')):
            c[prefix+k]=sum(e['status']==i for e in rows)
        c[prefix+'remat_attempts']=sum(e['remat'] for e in rows)
        c[prefix+'remat_valid']=sum(e['remat'] and e['status']==5 for e in rows)
        c[prefix+'remat_added']=sum(e['remat_added'] for e in rows)
        for stage in ('raw','dce','scheduled','final_ops'):
            wins=[e for e in rows if short(e,stage)]
            c[prefix+'short_'+stage]=len(wins)
            c[prefix+'unique_short_'+stage]=len({e['graph'] for e in wins})
        c[prefix+'short_not_eval']=sum(short(e,'raw') and e['status']<3 for e in rows)
        c[prefix+'short_sched_fail']=sum(short(e,'dce') and e['status']==4 for e in rows)
        c[prefix+'short_lost']=sum(short(e,'dce') and e['status']==5 and not short(e,'scheduled') for e in rows)
        c[prefix+'short_lost_remat']=sum(short(e,'dce') and e['status']==5 and e['remat'] and not short(e,'scheduled') for e in rows)
    return c


def first_loss(vs,es):
    if not es:
        last = [v for v in vs if v['layer']==vs[-1]['layer']]
        if not any(v['admitted'] for v in last):
            return 'estimate' if any(v['decision']==2 for v in last) else 'count'
        if not any(v['considered'] for v in last):
            return 'no_candidate'
        if all(v['op_block']==v['considered'] for v in last) and not any(v['rescue'] for v in last):
            return 'op_cap'
        return 'branches_stopped'
    if any(short(e,'final_ops') for e in es):
        return 'strict'
    if any(short(e,'dce') for e in es):
        return 'schedule_length' if any(short(e,'dce') and e['status']==5 for e in es) else 'schedule_failure'
    if any(short(e,'raw') for e in es):
        return 'short_unevaluated'
    return 'no_short'


def compare(p,a,b):
    keys = ('iteration','nb','layer','width','dag','pool','n','ops','peak','best','est','decision',
            'skipped','duplicate','admitted','expanded','considered','evaluated','children','unvisited')
    pairs = 0
    for j,(x,y) in enumerate(zip_longest(a,b)):
        diff = ['end'] if x is None or y is None else [k for k in keys if x[k]!=y[k]]
        if diff:
            break
        pairs+=1
    else:
        x=y=None
        diff=['identical']
    first = dict(id=p,equal_rows=pairs,first_diff=';'.join(diff))
    for arm,item,rows in [(0,x,a),(1,y,b)]:
        if item:
            first.update({k+str(arm):item[k] for k in keys})
        veto=next((r for r in rows if r['decision']==2),None)
        if veto:
            first.update({'first_veto_'+k+str(arm):veto[k] for k in keys})
    def states(rows):
        return {visited_key(v) for v in rows if v['decision']==2}
    common=states(a)&states(b)
    first['shared_exposed_states']=len(common)
    first['shared_expanded_states']=len({visited_key(v) for v in b if v['expanded']} & common)
    return first


def match_witnesses(p,arms):
    # Wave 53 wrote the two components separately; combine exactly as in the production deduper.
    def pool_id(row):
        mask=(1<<64)-1
        x=(int(row['K_hash'])+0x9e3779b97f4a7c15)&mask
        x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
        x=((x^(x>>27))*0x94d049bb133111eb)&mask
        return int(row['T_hash'])^x^(x>>31)
    with (RUN/'audit_reference.csv').open() as f:
        refs=list(csv.DictReader(f))
    seen=set()
    for r in refs:
        if r['id']!=p:
            continue
        key=(pool_id(r),int(r['ops']),int(r['remaining']),int(r['incumbent']))
        if key in seen:
            continue
        seen.add(key)
        row=dict(id=p,cut=r['pct'],layer=r['k'],pool=key[0],ops=key[1],n=key[2])
        for arm,states in enumerate(arms):
            same=[v for v in states if (v['pool'],v['ops'],v['n'],v['best'])==key]
            row['matched'+str(arm)]=len(same)
            row['exposed'+str(arm)]=sum(v['decision']==2 for v in same)
            row['expanded'+str(arm)]=sum(v['expanded'] for v in same)
        yield row


def main():
    d=read(RUN/'panel.json')
    job=read(OUT/'pilot.json')
    summary=[]
    losses=[]
    divergence=[]
    witnesses=[]
    for i,x in enumerate(d['panel']):
        p=x['id']
        both=[]
        for arm in [0,1]:
            tag=p+'_'+str(arm)
            vs=trace(tag,'visits')
            es=trace(tag,'finish')
            both.append(vs)
            r,=read(OUT/(tag+'.json'))['puzzles']
            assert [len(vs),len(es)]==job['rounds'][i]['timing'][tag]['trace']
            validate(vs,es,r,arm)
            meta=dict(id=p,group=x['group'],arm=arm)
            for scope in ['all','macro','other']:
                use=lambda row:scope=='all' or ((row['nb']=='macro_suffix')==(scope=='macro'))
                summary.append(dict(**meta,scope=scope,**counts(list(filter(use,vs)),list(filter(use,es)))))
            vi,ei=defaultdict(list),defaultdict(list)
            for v in vs:
                vi[v['iteration']].append(v)
            for e in es:
                ei[e['iteration']].append(e)
            for it in range(1,r['lns_iters']+1):
                v,e=vi[it],ei[it]
                c=counts(v,e)
                losses.append(dict(**meta,iteration=it,nb=v[0]['nb'],missing=v[0]['n'],last_layer=v[-1]['layer'],
                                   loss=first_loss(v,e),**c))
        divergence.append(compare(p,*both))
        witnesses.extend(match_witnesses(p,both))
    assert len(witnesses)==18
    write_csv('witnesses.csv',witnesses)
    write_csv('telemetry.csv',summary)
    write_csv('iterations.csv',losses)
    write_csv('divergence.csv',divergence)
    for arm in [0,1]:
        for scope in ['all','macro','other']:
            totals=Counter()
            for row in summary:
                if row['arm']==arm and row['scope']==scope:
                    totals.update({k:v for k,v in row.items() if k!='arm' and isinstance(v,int)})
            print(arm,scope,dict(totals))
        print(arm,'outcomes',Counter(r['loss'] for r in losses if r['arm']==arm))


if __name__=='__main__':
    main()
