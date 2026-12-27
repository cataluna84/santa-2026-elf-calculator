import hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'wave55_cloud'
sys.path.insert(0,str(PRIOR))
from parents import ROOT,DATA,HASH,HEAD,PH,check,read,write,table,dump,load_puzzles,sha
from verify56 import inputs
from kaggle_ops.package_dataset import build_staged_dataset

IDS=['scored_0016','scored_0207','scored_0964']


def stage(username: str):
    check()
    if (HERE / "panel.json").exists():
        raise FileExistsError(HERE / "panel.json")
    d=read(PRIOR/'panel.json')
    digest = hashlib.sha256(json.dumps(d['panel'], sort_keys=True).encode()).hexdigest()
    assert digest == '2862579ad7e2db706e13333dfc7b4c3e575232f49cf4a916005c8d47f84959c7'
    assert sha(PRIOR/'warm.csv')==d['files']['warm.csv'] and d['head']==HASH and d['puzzles']==PH
    rows=table(PRIOR/'warm.csv')
    head=table(HEAD)
    panel=[]
    for k in IDS:
        x=next(r.copy() for r in d['panel'] if r['id']==k)
        x.pop('gpu')
        x.pop('seed')
        assert rows[k]['head']==head[k]['program']
        a=x['sibling']
        assert rows[k]['sib']==table(ROOT/a.get('file',a['source_ref']))[k]['program']
        panel.append(x)
    dump(HERE/'warm.csv',[rows[k] for k in IDS])
    inputs(load_puzzles(DATA),panel,HERE/'warm.csv')
    inc=['cpp/scheduler/reg_sched.hpp','src/verifier.py','src/__init__.py']
    extras=['mix.cpp','worker.py','verify56.py','warm.csv']
    files={n:sha(ROOT/n) for n in inc}
    assert all(v==d['files'][k] for k,v in files.items())
    files.update({n:sha(HERE/n) for n in extras})
    write(HERE/'panel.json',dict(head=HASH,puzzles=PH,files=files,panel=panel))
    return build_staged_dataset(
        slug=HERE.name.replace('_', '-'), title=HERE.name.replace('_', ' '),
        username=username, includes=inc, extra_files=[(HERE/n,n) for n in extras+['panel.json']],
        stage_dir=HERE/'dataset', workspace_root=ROOT,
    )
