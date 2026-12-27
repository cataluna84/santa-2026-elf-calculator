"""Stage the Wave 52 feasibility screen without launching a job."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from contract import BRIDGE, HEAD, PANEL, PUZZLES, SCORER

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from kaggle_ops import run_wave49_triwalk_v11 as remote
from kaggle_ops.common import COMPETITION_SLUG, enforce_private_kernel_metadata, slugify_title_from_slug
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script
from kaggle_ops.wave49_panel import launch as prior

RUN = ROOT/'runs/wave52_joint'
DATASET = remote.OWNER + '/' + remote.dataset('wave52-joint-screen')
SCRIPTS = ['joint.py','worker.py','checks.py','contract.py']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    for file,digest in [(remote.HEAD,HEAD),(ROOT/'data/puzzles.csv',PUZZLES),
                        (ROOT/'src/verifier.py',SCORER),(ROOT/'src/cpsat_recomb.py',BRIDGE)]:
        prior.checked(file,digest)


def stage():
    check()
    RUN.mkdir(exist_ok=False)
    with remote.HEAD.open() as f:
        rows = {r['id']:r['program'] for r in csv.DictReader(f) if r['id'] in PANEL}
    with (RUN/'head.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['id','program'])
        for pid in PANEL:
            out.writerow([pid,rows[pid]])
    (RUN/'panel.sha256').write_text(sha(RUN/'head.csv'))
    # Import only the pinned lineage parser and ranker, not OR-Tools or scheduling.
    source = (ROOT/'src/cpsat_recomb.py').read_text().splitlines(keepends=True)
    text = ('from __future__ import annotations\nfrom collections import defaultdict\n'
            'from dataclasses import dataclass\nfrom src.verifier import verify_program\n'
            + ''.join(source[49:60]+source[113:168]+source[174:345]))
    (RUN/'rank_only.py').write_text(text)
    extras = [(HERE/name,name) for name in SCRIPTS]
    extras += [(RUN/name,name) for name in ('head.csv','panel.sha256','rank_only.py')]
    info = build_staged_dataset(slug=DATASET.split('/')[1],username=DATASET.split('/')[0],
        title='Santa 2026 Wave52 Joint Screen',includes=['src/verifier.py'],
        extra_files=extras,stage_dir=RUN/'dataset')
    bundle = json.loads((Path(info['stage_dir'])/'bundle_manifest.json').read_text())
    hashes = {x['path']:x['sha256'] for x in bundle['files']}
    if hashes != {'src/verifier.py':SCORER, **{name:sha(path) for path,name in extras}}:
        raise ValueError('bundle changed')
    kernel=RUN/'kernel'
    kernel.mkdir()
    cfg=dict(batch_id='wave52_joint',shard_index=0,num_shards=1,puzzle_ids=list(PANEL),split='scored',
             mode='cpu',threads=1,time_budget_sec=258,build_timeout_sec=50,
             competition_slug=COMPETITION_SLUG,dataset_ref=DATASET,
             build_cmd='python -B -u worker.py checks',run_cmd='python -B -u worker.py run')
    (kernel/'worker.py').write_text(render_worker_script(cfg))
    meta=dict(id=remote.WORKER,title=slugify_title_from_slug(remote.WORKER.split('/')[1]),
              code_file='worker.py',language='python',kernel_type='script',is_private=True,
              enable_gpu=False,enable_tpu=False,enable_internet=False,
              competition_sources=[COMPETITION_SLUG],dataset_sources=[DATASET],
              kernel_sources=[],model_sources=[])
    enforce_private_kernel_metadata(meta)
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta))
    record = dict(head=HEAD,puzzles=PUZZLES,bridge=BRIDGE,hashes=hashes,
                  tar=bundle['bundle_tar_sha256'],kernel=sha(kernel/'worker.py'),
                  metadata=sha(kernel/'kernel-metadata.json'))
    (RUN/'staged.json').write_text(json.dumps(record,indent=2))
    print(record)


if __name__ == '__main__':
    stage()
