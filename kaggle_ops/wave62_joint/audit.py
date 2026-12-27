"""Single-core read-only evidence verification, plus strict-only private scratch files."""
from collections import Counter
import csv
from datetime import datetime,timezone
import json
import hashlib
from pathlib import Path
import sys
import subprocess

from fixtures import ROOT, load, paths, provenance, sha, write

sys.path.insert(0, str(ROOT))
from src.verifier import load_puzzles,verify_program,verify_submission_csv

ARMS=('fixed','window','joint')


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()


def lines(name):
    return [json.loads(s) for s in (RAW/name).read_text().splitlines()]


def check_ledger():
    ledger=load(RAW/'ledger.json')
    assert ledger['source']==provenance(INPUTS)
    assert ledger['status']=='finished' and ledger['cpu_count']==4
    assert 0<ledger['elapsed_s']<600 and 0<ledger['stop']-ledger['utc']<600
    return dict(start=utc(ledger['utc']),end=utc(ledger['stop']),
                active_s=ledger['elapsed_s'],build_s=ledger['build_s'],
                allocated_core_s=ledger['elapsed_s']*4)


def pinned_rows():
    with LIVE.open(newline='') as f:
        records=list(csv.DictReader(f))
    rows={r['id']:json.loads(r['program']) for r in records}
    assert len(rows)==len(records)==1000 and sum(map(len,rows.values()))==123687
    return rows


def replay_full(arm,best):
    lines=LIVE.read_bytes().splitlines(keepends=True)
    assert len(lines)==1001 and lines[0].rstrip()==b'id,program'
    changed=[]
    for pid,win in sorted(best.items()):
        index,=[i for i,line in enumerate(lines) if line.startswith((pid+',').encode())]
        original=lines[index]
        end=original[len(original.rstrip(b'\r\n')):]
        prog=json.dumps(win['program'],separators=(',',':')).replace('"','""')
        lines[index]=(pid+',"'+prog+'"').encode()+end
        changed.append(index)
    scratch=RAW/(arm+'.private.csv')
    with scratch.open('xb') as f:
        f.write(b''.join(lines))
    assert sorted(changed)==[i for i,(a,b) in enumerate(zip(LIVE.read_bytes().splitlines(True),
                              scratch.read_bytes().splitlines(True),strict=True)) if a!=b]
    full=verify_submission_csv(scratch,DATA,require_all_ids=True,compute_diagnostics=True)
    proc=subprocess.run([sys.executable,'-Bu','-m','src.verifier','--puzzles',str(DATA),'--submission',str(scratch),'--json'],
                        cwd=ROOT,capture_output=True,text=True,timeout=18,check=True)
    assert json.loads(proc.stdout)==full.to_summary_dict()
    assert full.valid and not full.errors and full.valid_count==full.expected_count==1000
    peak=max(v.peak_live_regs for v in full.per_puzzle.values())
    assert peak<=48
    base=pinned_rows()
    delta={k:len(base[k])-v.length for k,v in full.per_puzzle.items()}
    assert {k for k,v in delta.items() if v}==set(best) and min(delta.values())==0
    assert full.total_score==123687-sum(delta.values())<123687
    return dict(peak=peak,sha=sha(scratch),**full.to_summary_dict(),
                strict={k:delta[k] for k in best},regressed=0)


def main():
    timer=check_ledger()
    ref=pinned_rows()
    puzzles=load_puzzles(DATA)
    panel=load(RAW/'panel.json')
    items=panel['panel']
    el=load(RAW/'eligibility.json')
    assert panel['screened']==len(el)==len(set(x['id'] for x in el))==997
    assert len(items)==len(set(i['id'] for i in items))==min(24,panel['total_eligible'])
    assert panel['total_eligible']==sum(i['count']>0 for i in el)
    assert all(1<=len(item['windows'])==item['count']<=32 for item in items)
    assert set(i['id'] for i in el)==set(ref)-{'scored_0051','scored_0098','scored_0105'}
    assert {r['id'] for r in items if r['priority']}=={pid for pid,n in panel['priority'].items() if n}
    for item in items:
        pid=item['id']
        assert item['source']==digest(ref[pid]) and item['length']==len(ref[pid])
        base=verify_program(puzzles[pid],ref[pid])
        assert base.valid and base.peak_live_regs==item['peak']
    manifest={(i['id'],j):h for i in items for j,h in enumerate(i['windows'])}
    evidence=load(RAW/'evidence.json')
    assert evidence['panel']==digest(panel)
    fixtures=load(RAW/'fixtures.json')
    assert fixtures['negative_loss']=='not_one_direction' and fixtures['negative']['nullity']==0
    positive=fixtures['positive']
    assert positive['nullity']==1 and positive['arms']['joint']['counts']['valid']>=1
    assert not positive['arms']['fixed']['counts'].get('valid')
    assert {i:e['length'] for i,e in fixtures['history'].items()}=={'scored_0098':172,'scored_0105':135}
    rows=lines('regions.jsonl')
    assert evidence['expected']==len(manifest) and evidence['finished']==len(rows)
    assert Counter(r['first'] for r in rows)==evidence['first']
    counters={arm:Counter() for arm in ARMS}
    expected=Counter()
    by_id={i['id']:dict(id=i['id'],original=i['length'],peak=i['peak'],stratum=i['stratum'],
           family=i['family'],priority=i['priority'],planned=i['count'],covered=0,first=Counter(),
           best={arm:i['length'] for arm in ARMS},compared=0) for i in items}
    for r in rows:
        pid=r['id']
        assert r['ports']==manifest.pop((pid,r['window']))
        b=by_id[pid]
        b['covered']+=1
        b['first'][r['first']]+=1
        if 'arms' not in r:
            continue
        b['compared']+=1
        assert set(r['arms'])==set(ARMS) and r['nullity']==1
        assert 3<=sum(k!=0 for k in r['direction'])<=len(r['ports'])<=5 and len(r['exits'])>=2
        for arm,obj in r['arms'].items():
            counts=Counter(obj['counts'])
            assert counts['tuples']==counts['bounds']+counts['ties_or_worse']+counts['strict']
            assert counts['scheduled_graphs']==len(obj['attempts'])==counts['valid']+counts['no_slots']
            assert counts['scheduled_graphs']<=counts['strict']
            counters[arm].update(counts)
            counters[arm]['timeout']+=obj['first']=='timed_out'
            for a in obj['attempts']:
                assert a['writes']<len(ref[pid])
                if a['valid']:
                    assert a['peak']<=48
                    expected[(pid,r['window'],arm,a['graph'],a['recipe'],a['step_hash'],a['writes'],a['peak'])]+=1
    assert all(counters[a]==Counter(evidence['arms'][a]) for a in ARMS)
    complete=evidence['status'] not in ('projection','deadline','incomplete_comparison')
    assert not complete or not manifest
    best={a:{} for a in (*ARMS,'combined')}
    for w in lines('wins.private.jsonl'):
        pid,arm=w['id'],w['arm']
        key=(pid,w['window'],arm,w['graph'],digest(w['program']),digest(w['step']),len(w['program']),w['peak'])
        assert expected[key]>0
        expected[key]-=1
        valid=verify_program(puzzles[pid],w['program'])
        assert valid.valid and valid.length<len(ref[pid]) and valid.peak_live_regs==w['peak']<=48
        if arm=='joint':
            assert w['step']!=0
        else:
            assert w['step']==0
        by_id[pid]['best'][arm]=min(by_id[pid]['best'][arm],valid.length)
        for label in (arm,'combined'):
            if pid not in best[label] or valid.length<len(best[label][pid]['program']):
                best[label][pid]=w
    assert not +expected
    scratch={a:replay_full(a,wins) for a,wins in best.items() if wins}
    out=dict(timing=timer,status=evidence['status'],complete=complete,remaining=len(manifest),
             compared=sum(x['compared'] for x in by_id.values()),eligible=panel['total_eligible'],
             strata=Counter(r['stratum'] for r in items),priority=panel['priority'],
             first=evidence['first'],arms=counters,scratch=scratch,
             fixture_windows={k:v['windows'] for k,v in fixtures['history'].items()})
    write(RAW/'checked.json',out)
    write(RAW/'per-id.json',list(by_id.values()))
    print(json.dumps(out))


if __name__=='__main__':
    INPUTS,RAW=paths()
    DATA=INPUTS/'puzzles.csv'
    LIVE=INPUTS/'reference.csv'
    main()
