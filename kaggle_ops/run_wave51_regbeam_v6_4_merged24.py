#!/usr/bin/env python3
"""Offline wave51 regbeam v6 4 merged24 recipe. See the RegBeam preparation report for prerequisites."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaggle_ops.package_dataset import build_staged_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import verify_submission_csv

BATCH = 'wave51_regbeam_v6_4_merged24'
RUN = ROOT/'runs'/BATCH
HERE = ROOT/'kaggle_ops'/BATCH
HEAD = ROOT/'submissions/frontier_merged_head_20261226.csv'
PUZZLES = ROOT/'data/puzzles.csv'
HASH = '69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080'
PUZZLE_HASH = 'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
ROSTER = {
    'ind50': '0840 0748 0207 0400 0905 0859 0333 0952',
    'mix50': '0442 0964 0497 0482 0090 0441 0110',
    'mix60': '0993 0580 0106 0170',
    'ind60': '0992 0581 0269',
    'ind_36_45': '0576 0797',
}
FLAGS = ('--lns-mode hybrid --enable-overshoot-qr --enable-anchor-shift '
         '--lns-time-sec 150 --lns-iter-sec 10 --lns-warm-sec 22 --bloom-mb 4096 '
         '--beam-width 32768 --expand-width 16384 --range-radius 128 --alpha 0.45').split()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    (RUN/name).write_text(json.dumps(obj, indent=2)+'\n')


def indexed(path, key):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    idx = {r[key]: r for r in rows}
    require(len(rows)==len(idx), f'Duplicate IDs in {path.name}')
    return idx


def stage(username: str, manifest_path: Path):
    dataset = f"{username}/{BATCH.replace('_', '-')}"
    require(not (RUN/'push.lock').exists(), 'Already attempted')
    RUN.mkdir(parents=True, exist_ok=True)
    require(sha(HEAD)==HASH and sha(PUZZLES)==PUZZLE_HASH, 'Frozen inputs changed')
    baseline = verify_submission_csv(HEAD, PUZZLES, require_all_ids=True, compute_diagnostics=True)
    require(baseline.valid and baseline.valid_count==1000 and baseline.total_score==123757, 'Baseline')
    cohort = indexed(ROOT/'runs/wave48_cpu_tw9_public_head100/cohort.csv','puzzle_id')
    starts = indexed(ROOT/'runs/wave48_cpu_tw9_public_head100/cohort_head.csv','id')
    known = indexed(ROOT/'runs/wave47_public_frontier_merge/scan_out/known_slack.csv','puzzle_id')
    head = indexed(HEAD,'id')
    eligible = {p:r for p,r in cohort.items() if r['group']=='slack'}
    require(set(eligible)==set(known) and len(known)==42, 'Slack panel changed')
    selection = []
    for st,suffixes in ROSTER.items():
        expect = ['scored_'+s for s in suffixes.split()]
        ids = sorted((p for p in eligible if eligible[p]['stratum']==st),
                     key=lambda p:(-int(known[p]['slack']), -int(known[p]['merged_length']),p))
        require(ids[:len(expect)]==expect, f'Roster mismatch: {st}')
        selection.extend(expect)
    gaps = {p for p,r in eligible.items() if r['stratum'].startswith(('mix','ind')) and int(known[p]['slack'])>=2}
    require(gaps.issubset(selection) and len(set(selection))==24, 'Coverage')
    panel = []
    for i,p in enumerate(selection):
        v = baseline.per_puzzle[p]
        require(v.length==int(known[p]['merged_length'])==int(cohort[p]['head_ops']), p)
        require(starts[p]==head[p] and int(known[p]['slack'])==int(cohort[p]['slack_ops']), p)
        panel.append(dict(id=p, stratum=cohort[p]['stratum'], slack=int(known[p]['slack']),
                          gpu=i%2, seed=450100+1009*(i//2), ops=v.length, peak=v.peak_live_regs,
                          program_hash=sha256(head[p]['program'].encode()).hexdigest()))
    require(sum(r['slack'] for r in panel)==40, 'Slack total')
    with (RUN/'starts.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=['id','program'])
        w.writeheader()
        w.writerows(head[p] for p in selection)
    init = verify_submission_csv(RUN/'starts.csv', PUZZLES, require_all_ids=False, compute_diagnostics=True)
    require(init.valid and init.valid_count==24 and init.total_score==sum(r['ops'] for r in panel), 'Starts')
    prior = json.loads(manifest_path.read_text())
    sources = {r['path']:r['sha256'] for r in prior['files']
               if r['path'].startswith(('cuda/regbeam_v6_4_gpu/', 'src/', 'cpp/'))}
    require(len(sources)==14 and all(sha(ROOT/name)==h for name,h in sources.items()), 'Source drift')
    info = dict(panel=panel, flags=FLAGS, starts_sha=sha(RUN/'starts.csv'), puzzles_sha=PUZZLE_HASH,
                sources=sources, baseline_sha=HASH, baseline=baseline.to_summary_dict())
    save('panel.json', info)
    (RUN/'worker.py').write_bytes((HERE/'worker.py').read_bytes())
    ds = build_staged_dataset(slug=dataset.split('/')[1],title='Santa 2026 Wave51 RegBeam v6 4 Merged24',
                              username=username,includes=list(sources),
                              extra_files=[(RUN/n,'runners/'+n) for n in ['starts.csv','panel.json','worker.py']],
                              stage_dir=RUN/'dataset', workspace_root=ROOT)
    config = dict(batch_id=BATCH,shard_index=0,num_shards=1,split='scored',mode='gpu',
                  threads=4,time_budget_sec=2220,competition_slug='santa-2026',dataset_ref=dataset,
                  puzzle_ids=selection,build_cmd='',run_cmd='python3 {work_dir}/runners/worker.py')
    worker = render_worker_script(config)
    require(worker.count('    t0 = time.perf_counter()\n    cfg = WORKER_CONFIG')==1,'Wrapper changed')
    worker = worker.replace('    cfg = WORKER_CONFIG',
                            '    signal.alarm(2250)\n    cfg = WORKER_CONFIG')
    worker = worker.replace('    run_result = run_shell(run_cmd, cwd=work_dir, timeout_sec=int(cfg["time_budget_sec"]), env=env)',
                            '    limit = min(2220, int(2220 - (time.perf_counter() - t0)))\n'
                            '    if limit < 2050: raise RuntimeError("Startup too slow")\n'
                            '    run_result = run_shell(run_cmd, cwd=work_dir, timeout_sec=limit, env=env)')
    require('timeout_sec=limit' in worker and 'signal.alarm(2250)' in worker,'Deadline missing')
    kdir = RUN/'kernel'
    kdir.mkdir(exist_ok=True)
    (kdir/'run.py').write_text(worker)
    return ds
