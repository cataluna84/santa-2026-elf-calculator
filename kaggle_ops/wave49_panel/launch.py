"""Wave 50: one CPU-only private build, unit gate and conditional paired screen."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from kaggle_ops import run_wave49_triwalk_v11 as previous
from kaggle_ops.common import (
    COMPETITION_SLUG, enforce_private_kernel_metadata,  slugify_title_from_slug,
)
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script

HERE = Path(__file__).resolve().parent
RUN = ROOT/'runs/wave50_cpu_panel'
DATASET = previous.OWNER + '/' + previous.dataset('wave50-cpu-screen')
WORKER = previous.WORKER
PANEL_HASH = 'ad9dc34e2f5d995f10ac284d4bbe1c2ca44483952a3aa9f3733c8cab787cb7a2'
SCORER = '2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106'


def checked(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise RuntimeError(f'Frozen file changed: {path.name}')
    return path


def stage():
    checked(previous.HEAD, previous.DIGEST)
    checked(RUN/'panel.csv', PANEL_HASH)
    (RUN/'frozen_graph.py').write_bytes((HERE/'frozen_graph.py').read_bytes())
    files = json.loads((previous.RUN/'gate/verified.json').read_text())['files']
    with (RUN/'panel.csv').open() as f:
        ids=[r['puzzle_id'] for r in csv.DictReader(f)]
    # The v11 tests expect the same five historical rows as the original build.
    previous.RUN = RUN
    extra=[
        (previous.fixture(previous.HEAD, ids, 'panel_head.csv')[0],'panel_head.csv'),
        previous.fixture(ROOT/'runs/constructor/baseline_v1.csv',
                         ['scored_0255','scored_0361','scored_0702'],'baseline.csv'),
        previous.fixture(ROOT/'submissions/cleanroom_wave5_current.csv',['scored_0661'],'w5.csv'),
        previous.fixture(ROOT/'submissions/cleanroom_wave7_current.csv',['scored_0661'],'w7.csv'),
        (RUN/'panel.csv','panel.csv'),(RUN/'frozen_graph.py','frozen_graph.py'),
        (HERE/'worker.py','screen_worker.py'),(HERE/'overlay.py','overlay.py'),
    ]
    pinned={p:h for p,h in files.items() if p.startswith('cpp/')}
    pinned['src/verifier.py']=SCORER
    for path,digest in pinned.items():
        checked(ROOT/path,digest)
    stage_info=build_staged_dataset(slug=DATASET.split('/')[1],username=DATASET.split('/')[0],
                                   title='Santa 2026 Wave50 CPU Screen',includes=list(pinned),extra_files=extra)
    stage_dir=Path(stage_info['stage_dir'])
    hashes={r['path']:r['sha256'] for r in json.loads((stage_dir/'bundle_manifest.json').read_text())['files']}
    if not pinned.items()<=hashes.items():
        raise RuntimeError('Unexpected packaged solver or scorer')
    return stage_dir,ids,hashes
if __name__ == '__main__':
    RUN.mkdir(parents=True, exist_ok=True)
    stage_dir,ids,hashes=stage()
    build=('python overlay.py && ln -s {puzzles_csv} fixtures/puzzles.csv && '
           'ln -s {practice_csv} fixtures/practice_puzzles.csv && '
           'make -C cpp/panel_v11 -j2 all && make -C cpp/panel_v9 triwalk_v9')
    cfg=dict(batch_id='wave50_cpu_panel',shard_index=0,num_shards=1,puzzle_ids=ids,split='scored',
             mode='cpu',threads=1,time_budget_sec=3150,build_timeout_sec=320,
             competition_slug=COMPETITION_SLUG,dataset_ref=DATASET,
             build_cmd=build,run_cmd='python -u screen_worker.py')
    kernel=RUN/'kernel'
    kernel.mkdir(exist_ok=True)
    (kernel/'worker.py').write_text(render_worker_script(cfg))
    meta=dict(id=WORKER,title=slugify_title_from_slug(WORKER.split('/')[1]),
              code_file='worker.py',language='python',kernel_type='script',is_private=True,
              enable_gpu=False,enable_tpu=False,enable_internet=False,
              competition_sources=[COMPETITION_SLUG],dataset_sources=[DATASET],
              kernel_sources=[],model_sources=[])
    enforce_private_kernel_metadata(meta)
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta))
    (RUN/'manifest.json').write_text(json.dumps(dict(hashes=hashes),indent=2))
