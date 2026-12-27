"""Fixed-input, fail-closed replay and per-ID selection. No API calls or solver."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'runs/portfolio_replay'
sys.path.insert(0,str(ROOT))
from src.verifier import verify_submission_csv

OLD='goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-757'
PUBLIC='ozertuu/santa-2026-sota-portfolio-programs'
DS_URL='https://www.kaggle.com/datasets/'+PUBLIC+'/versions/335'
CANDIDATE=HERE/'candidate_123687.csv'
FILE={
    'puzzles':'data/puzzles.csv',
    'sample':'data/sample_submission.csv',
    'scorer':'src/verifier.py',
    'init':'src/__init__.py',
    'head':'submissions/frontier_merged_head_20261226.csv',
    'clean':'submissions/cleanroom_wave8_current.csv',
    'old':'runs/wave47_public_frontier_merge/kernels/'+OLD.replace('/','__')+'/submission.csv',
    'parents':'runs/wave47_public_frontier_merge/scan_out/attribution.csv',
    'archive':'runs/ref_public/wave58_ozertuu/v335/santa-2026-sota-portfolio-programs.zip',
    'new':'runs/ref_public/wave58_ozertuu/v113/submission.csv',
}
FILE={k:ROOT/v for k,v in FILE.items()}
PIN={
    'puzzles':'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
    'sample':'5b9d3ba58b58c6b3c158ba2e7cc98ae66994a0f21168c95e65297214e274ab5d',
    'scorer':'2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106',
    'init':'b9f16af749f9aaea3d7ef30f3678f26eb959485864ccc761b2d0e85c3fb8da1b',
    'head':'69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
    'clean':'6aa1b6fd908911f82ba5a43d1ccd84b605af59ceeb8af45d95fd2f89fbb59149',
    'old':'8d324878e3add17c1540bcbbbcc9750b8a1e2116f10021dfac6652f5c3d22f36',
    'parents':'eaf0175477161c76ee815aebff121337cb689391edda46b90b58a20850155b82',
    'archive':'ff6b0f2ff195cd0446b79436d6ea901c1f6adb07a2dd8f41a04defccc3333fc9',
    'new':'454f28564fb38a2ed1a255ce27737f1567b0537ff931bc5e02f86255b74d946c',
}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def table(path,key='id'):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    out={r[key]:r for r in rows}
    assert len(rows)==len(out)==1000
    return out


def verified(f):
    s=verify_submission_csv(f,FILE['puzzles'])
    assert s.valid and s.expected_count==s.valid_count==1000 and not s.errors
    assert all(r.valid and r.peak_live_regs<=48 and r.max_reg_index<48 for r in s.per_puzzle.values())
    return s


def main():
    if not __debug__:
        raise ValueError('Requires assertions')
    assert {k:sha(v) for k,v in FILE.items()}==PIN
    assert sha(ROOT/'submissions/head_current.csv')==PIN['head']
    with ZipFile(FILE['archive']) as z:
        assert sorted(z.namelist())==['best_programs.csv','credits.json']
        b=z.read('credits.json')
        assert sha256(b).hexdigest()=='170a318e592615d8e9456410bf4511d46ceaed972ec66ef5503a89bd7a8e035c'
        assert z.read('best_programs.csv')==FILE['new'].read_bytes()
    credits=json.loads(b)['sources']
    assert len(credits)==135 and all(s['license']=='Apache 2.0 / Kaggle Public' for s in credits.values())
    ids=list(table(FILE['sample']))
    assert ids==list(table(FILE['puzzles']))
    attr=table(FILE['parents'],'puzzle_id')
    assert set(attr)==set(ids)
    files={k:table(FILE[k]) for k in ('head','clean','old','new')}
    assert all(list(t)==ids for t in files.values())
    checks={k:verified(FILE[k]) for k in files}
    assert {k:v.total_score for k,v in checks.items()}==dict(head=123757,clean=135665,old=123757,new=123687)
    output=[];audit=[]
    for pid in ids:
        cells={k:t[pid]['program'] for k,t in files.items()}
        programs={k:json.loads(v) for k,v in cells.items()}
        prev='clean' if len(programs['clean'])<=len(programs['old']) else 'old'
        original=attr[pid]
        assert programs['head']==programs[prev]
        assert int(original['chosen_length'])==len(programs['head'])
        assert (original['origin'],original['source_ref'])==(('ours','-') if prev=='clean' else ('public',OLD))
        benefit=len(programs['head'])-len(programs['new'])
        winner='new' if benefit>0 else prev
        cell=cells['new' if benefit>0 else 'head']
        inherited=sorted(k for k,v in credits.items() if pid in v['puzzles_improved']) if benefit>0 else []
        if benefit>0:
            assert inherited
        source,license_name={'new':(DS_URL,'Apache 2.0'),'old':('https://www.kaggle.com/code/'+OLD,original['license']),
                             'clean':('submissions/cleanroom_wave8_current.csv','own')}[winner]
        output.append(dict(id=pid,program=cell))
        audit.append(dict(id=pid,head_length=len(programs['head']),public_length=len(programs['new']),
                          selected_length=len(programs[winner]),saved=max(benefit,0),parent=winner,
                          source=source,author={'clean':'own','old':'goodpjw2008','new':'ozertuu'}[winner],
                          license=license_name,public_tie=int(not benefit),same_as_public=int(programs[winner]==programs['new']),
                          live_peak=checks[winner].per_puzzle[pid].peak_live_regs,sha256=sha256(cell.encode()).hexdigest(),
                          historical_credit_keys=';'.join(inherited)))
    assert sum(r['selected_length'] for r in audit)<=123687
    HERE.mkdir(parents=True, exist_ok=False)
    dump(CANDIDATE,output)
    selected=verified(CANDIDATE)
    assert list(table(CANDIDATE))==ids and selected.total_score==sum(r['selected_length'] for r in audit)
    dump(HERE/'lineage.csv',audit)
    used={key for r in audit for key in r['historical_credit_keys'].split(';') if key}
    dump(HERE/'historical_credits.csv',[{k:credits[key][k] for k in ['key','owner','ref','license','kind','last_used_utc']} for key in sorted(used)])
    checks['candidate']=selected
    result=dict(inputs=PIN,candidate=sha(CANDIDATE),candidate_bytes=CANDIDATE.stat().st_size,
                historical_credits=len(used),parents=Counter(r['parent'] for r in audit),
                head_vs_public=Counter(str(r['head_length']-r['public_length']) for r in audit),
                differs_from_public=sum(1-r['same_as_public'] for r in audit),
                metrics={k:{**v.to_summary_dict(),'peak':max(i.peak_live_regs for i in v.per_puzzle.values())} for k,v in checks.items()})
    (HERE/'merge.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('inputs','metrics')},result['metrics']['candidate'])


if __name__=='__main__':
    main()
