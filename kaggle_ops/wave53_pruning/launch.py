"""Stage the Wave 53 CPU audit. No local solver imports."""
import csv
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from kaggle_ops.run_wave51_regbeam_v6_4_merged24 import HEAD, HASH
from kaggle_ops.common import COMPETITION_SLUG
from kaggle_ops.package_dataset import build_staged_dataset
from kaggle_ops.worker_template import render_worker_script

RUN = ROOT/'runs/wave53_pruning'
SCRIPTS = ['worker.py','audit.cpp']
PANEL = ['scored_'+x for x in ('0170','0106','0400','0442')]
WAVE51 = ROOT/'runs/wave51_regbeam_v6_4_merged24/panel.json'
PIN = '7c4ebff38156c5e4a8984e9bddaeeb3fccf49e248296f37684068ebc40884ec7'
SRC = 'cuda/regbeam_v6_4_gpu/regbeam_solver.cpp'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Source or input drift: {path}')
    return path


def check():
    cfg=json.loads(checked(WAVE51,PIN).read_text())
    checked(HEAD,cfg['baseline_sha'])
    checked(ROOT/'data/puzzles.csv',cfg['puzzles_sha'])
    for file,digest in cfg['sources'].items():
        checked(ROOT/file,digest)
    return cfg


def stage(username: str):
    dataset = f'{username}/wave53-pruning'
    cfg=check()
    RUN.mkdir(exist_ok=False)
    with HEAD.open() as f:
        rows={r['id']:r['program'] for r in csv.DictReader(f) if r['id'] in PANEL}
    with (RUN/'head.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['id','program'])
        for pid in PANEL:
            out.writerow([pid,rows[pid]])
    cfg['panel']=[next(x for x in cfg['panel'] if x['id']==pid) for pid in PANEL]
    cfg['head_sha']=sha(RUN/'head.csv')
    cfg['sources']={n:h for n,h in cfg['sources'].items()
                    if not n.endswith(('.cu','Makefile','/main.cpp','/test_regbeam_v6_4_gpu.cpp'))}
    (RUN/'frozen.json').write_text(json.dumps(cfg,indent=2))
    src=(ROOT/SRC).read_text().splitlines(keepends=True)
    gate=''.join(src[7582:7589])
    if gate.count('continue;')!=2 or gate.count('if (k >= 1')!=1:
        raise ValueError('gate mismatch')
    gate=gate.replace('continue;', 'return 1;',1).replace('continue;', 'return 2;',1)
    gate=gate.replace('if (k >= 1','if (enabled && k >= 1')
    (RUN/'gates.inc').write_text(src[8250]+
        'int gate(const DagBeamState& st, int k, int cur_best_ops, bool enabled) {\n'
        +gate+'    return 0;\n}\n')
    extras=[(HERE/n,n) for n in SCRIPTS]+[(RUN/n,n) for n in ('gates.inc','head.csv','frozen.json')]
    info=build_staged_dataset(slug=dataset.split('/')[1],username=dataset.split('/')[0],
        title='Santa 2026 Wave53 Pruning Audit',includes=list(cfg['sources']),
        extra_files=extras,stage_dir=RUN/'dataset')
    bundle=json.loads((Path(info['stage_dir'])/'bundle_manifest.json').read_text())
    hashes={x['path']:x['sha256'] for x in bundle['files']}
    if hashes != {**cfg['sources'], **{n:sha(path) for path,n in extras}}:
        raise ValueError('bundle mismatch')
    kernel=RUN/'kernel'
    kernel.mkdir()
    cfg=dict(batch_id='wave53_pruning',shard_index=0,num_shards=1,puzzle_ids=PANEL,split='scored',
             mode='cpu',threads=1,time_budget_sec=68,build_timeout_sec=165,
             competition_slug=COMPETITION_SLUG,dataset_ref=dataset,
             build_cmd='python -B -u worker.py build',run_cmd='python -B -u worker.py run')
    (kernel/'worker.py').write_text(render_worker_script(cfg))
    record = dict(head=HASH, pin=PIN, hashes=hashes, tar=bundle['bundle_tar_sha256'],
                  kernel=sha(kernel/'worker.py'))
    (RUN/'manifest.json').write_text(json.dumps(record,indent=2))
    return record
