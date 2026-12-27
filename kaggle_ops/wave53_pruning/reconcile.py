"""Reconcile only downloaded timing, prefix and state logs; no search."""
from collections import Counter
import csv
import json

from launch import HERE, ROOT, RUN, PANEL, sha, check

OUT=RUN/'outputs'
REPORT=RUN/'summary'


def must(condition,reason):
    if not condition:
        raise ValueError(reason)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def dump_csv(name,rows):
    with (REPORT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(path):
    return json.loads(path.read_text())


def ledger():
    check()
    REPORT.mkdir(exist_ok=True)
    manifest=load(RUN/'manifest.json')
    cfg=load(RUN/'frozen.json')
    for name,h in manifest['hashes'].items():
        choices=(HERE/name,RUN/name,ROOT/name)
        must(any(p.is_file() and sha(p)==h for p in choices),'changed '+name)
    sh=load(OUT/'shard_00_summary.json')
    must(sh['status']=='ok' and sh['mode']=='cpu' and sh['threads']==1 and not sh['gpu_count']
         and sh['bundle_info']['tar_sha256']==manifest['tar'],'bundle')
    for name in ('build','run'):
        d=sh[name]
        must(d['returncode']==0 and not d['timed_out'],'process')
        (REPORT/(name+'.log')).write_text(d['stdout_tail']+'\n'+d['stderr_tail'])
    must('PASS earlier bound' in sh['build']['stdout_tail'] and
         sh['build']['stdout_tail'].count('VERIFIED ')==4 and
         sh['run']['stdout_tail'].count('PASS scored_')==4,'checks')
    pre=load(OUT/'preflight.json')
    a=load(OUT/'audit.json')
    must(len(a['core'])==1 and a['core']==pre['core'] and a['stop']=='complete' and
         [r['id'] for r in a['cases']]==PANEL and a['projection']*1.25<a['timeout'] and
         all(0<q['cpu']<15 and q['rc']==0 for q in a['cases']),'timing')
    cases={q['id']:q for q in cfg['panel']}
    combined=[]
    per_cut=[]
    stats=Counter()
    physical={}
    gates={}
    for pid in PANEL:
        case=cases[pid]
        cuts=read_csv(OUT/(pid+'_cuts.csv'))
        rows=read_csv(OUT/(pid+'_layers.csv'))
        must([r['pct'] for r in cuts]==['35','50','65'] and all(r['id']==pid for r in rows+cuts),
             'cut labels')
        observed=0
        for cut in cuts:
            pct=cut['pct']
            subset=[r for r in rows if r['pct']==pct]
            observed+=len(subset)
            m=int(cut['M'])
            best=case['ops']
            must(int(cut['incumbent'])==best and int(cut['peak'])==case['peak']
                 and int(cut['ripped'])<=22 and int(cut['cut_ops'])==int(best*int(pct)/100+0.5),
                 'cut parameters')
            if cut['eligible']=='0':
                must(not subset,'filtered')
                stats['filtered']+=1
                per_cut.append(dict(cut,interior=0,first=-1,first_prior=-1,above_cap=-1,hard=0,raw=0,
                                    downstream=0,unique_decisions=0))
                continue
            must(3<=m<=22 and int(cut['kept'])+int(cut['freed'])==best and
                 int(cut['cut_ops'])-int(cut['removed_before_cut'])+int(cut['kept_after_cut'])==int(cut['kept'])
                 and [int(r['k']) for r in subset]==list(range(m+1)),'coverage')
            stats['eligible']+=1
            stats['unique_roots']+=cut['root_alias']=='-'
            first=prior=over=-1
            nrej=raw=downstream=decisions=0
            for k,r in enumerate(subset):
                op,n,budget=int(r['ops']),int(r['remaining']),int(r['incumbent'])
                estimate=float(r['estimate'])
                threshold=best+8+max(0,n-4)
                gate=int(r['gate'])
                bypass=int(r['bypass'])
                key=(pid,r['K_hash'],r['T_hash'],op,n)
                mark=pct+':'+str(k)
                r['same_pool_layer']=physical.setdefault(key,mark)
                exp=physical.setdefault(('k',k)+key,mark)
                must(r['duplicate']==('-' if exp==mark else exp),'alias')
                must(int(r['M'])==m and n==m-k and op+int(r['continuation'])==best==int(r['finish'])
                     and budget==best and int(r['ops_plus_n'])==op+n and int(r['limit4'])==best+4
                     and float(r['threshold'])==threshold and abs(float(r['margin'])-(op+estimate-threshold))<1e-9,
                     'cost')
                if k:
                    must(int(r['chain'])==op-int(subset[k-1]['ops']) and int(r['chain'])>0 and
                         int(r['post'])==op+n==int(r['quick']) and int(r['original_remaining'])==n,'step cost')
                    if int(r['chain'])>int(r['nominal_cap']) and over<0:
                        over=k
                else:
                    must(op==int(cut['kept']),'root cost')
                earlier=int(op+n>best+4)
                reference=earlier or (2 if k>0 and op+estimate>threshold else 0)
                must((gate,bypass)==((-1,-1) if k==m else (reference,earlier)),'gate parity')
                if (r['entry']!='none' or gate==1) and prior<0:
                    prior=k
                if gate==2 and prior<0 and first<0:
                    first=k
                must((prior,first,over)==tuple(int(r[x]) for x in ('earlier_path','first_estimate','over_dynamic_path')),
                     'first rejection')
                r['decision']='initial' if k==0 else 'terminal'
                r['first_state']='-'
                if 0<k<m:
                    stats['interior']+=1
                    stats['fast_checked']+=int(r['fast_peak'])!=0
                    stats['earlier_count_gate']+=gate==1
                    orig=int(r['original_write'])
                    raw_gate=1 if orig+n>best+4 else 2 if orig+float(r['original_est'])>threshold else 0
                    must(raw_gate==int(r['original_gate']),'raw gate')
                    raw+=raw_gate==2
                    stats['literal_hits']+=raw_gate==2
                    stats['over_cap_path']+=over>=0
                    stats['literal_prior']+=raw_gate==1
                    stats['same_cost']+=orig==op
                    stats['same_raw_gate']+=raw_gate==gate
                    stats['gate2_all']+=gate==2
                    if prior>=0:
                        r['decision']='excluded'
                        stats['excluded']+=1
                    else:
                        r['first_state']=gates.setdefault(key,mark)
                        decisions+=r['first_state']==mark
                        stats['unique_hits']+=gate==2 and r['first_state']==mark
                        stats['nominal_interior']+=over<0
                        stats['nominal_hits']+=over<0 and gate==2
                        stats['nominal_firsts']+=over<0 and k==first
                        nrej+=gate==2
                        if first==k:
                            r['decision']='first'
                        elif first>=0:
                            r['decision']='later_hit' if gate==2 else 'later_pass'
                            downstream+=gate==2
                        else:
                            r['decision']='pass'
                stats[r['decision']]+=1
                combined.append(r)
            per_cut.append(dict(cut,interior=m-1,first=first,first_prior=prior,above_cap=over,
                                hard=nrej,raw=raw,downstream=downstream,unique_decisions=decisions))
        must(observed==len(rows),'unmapped rows')
    must(len(per_cut)==12,'requested instances')
    stats['unique_decisions']=len(gates)
    summary=dict(counts=stats,cpu=sum(r['cpu'] for r in a['cases']),wall=sum(r['wall'] for r in a['cases']),
                 wrapper=sh['total_sec'],preflight=sh['build']['elapsed_sec'],run=sh['run']['elapsed_sec'])
    dump_csv('cuts.csv',per_cut)
    dump_csv('prefixes.csv',combined)
    (REPORT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    ledger()
