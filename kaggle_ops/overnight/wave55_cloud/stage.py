from parents import HERE,ROOT,HEAD,DATA,HASH,PH,check,table,dump,read,write,load_puzzles,sha
from validate import inputs
from kaggle_ops.package_dataset import build_staged_dataset


def stage(username: str):
    check()
    if (HERE / "panel.json").exists():
        raise FileExistsError(HERE / "panel.json")
    panel=read(HERE/'eligible.json')[:12]
    ids=[r['id'] for r in panel]
    assert ids==['scored_'+v for v in '0964 0016 0766 0207 0110 0840 0965 0906 0442 0400 0859 0448'.split()]
    for i,r in enumerate(panel):
        r.update(gpu=i%2,seed=550701+1009*i)
    head=table(HEAD)
    sib=table(HERE/'siblings.csv')
    dump(HERE/'warm.csv',[dict(id=p,head=head[p]['program'],sib=sib[p]['program']) for p in ids])
    inputs(load_puzzles(DATA),panel,HERE/'warm.csv')
    extras=['join.hpp','join.cu','walk.cpp','worker.py','validate.py','warm.csv']
    inc=['cpp/scheduler/reg_sched.hpp','src/verifier.py','src/__init__.py']
    files={**{n:sha(HERE/n) for n in extras},**{n:sha(ROOT/n) for n in inc}}
    write(HERE/'panel.json',dict(head=HASH,puzzles=PH,files=files,panel=panel,seconds=120))
    return build_staged_dataset(
        slug=HERE.name.replace('_', '-'), title=HERE.name.replace('_', ' '),
        username=username, includes=inc, extra_files=[(HERE/n,n) for n in extras+['panel.json']],
        stage_dir=HERE/'dataset', workspace_root=ROOT,
    )
