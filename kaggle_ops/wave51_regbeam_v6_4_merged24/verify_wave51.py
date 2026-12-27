"""Offline replay of downloaded Wave 51 outputs. Never writes to submissions or store."""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[2]/'runs/wave51_regbeam_v6_4_merged24'
sys.path.insert(0, str(RUN.parents[1]))
from kaggle_ops.run_wave51_regbeam_v6_4_merged24 import (
    HEAD, PUZZLES, HASH, PUZZLE_HASH, FLAGS, ROSTER, ROOT, indexed, require, sha,
)
from src.verifier import verify_program, verify_submission_csv, load_puzzles


def load(path):
    return json.loads(path.read_text())


def main():
    d = load(RUN/'panel.json')
    require(sha(HEAD)==d['baseline_sha']==HASH and sha(PUZZLES)==PUZZLE_HASH, 'Baseline drift')
    require(sha(RUN/'starts.csv')==d['starts_sha'] and d['flags']==FLAGS, 'Panel drift')
    require(all(sha(ROOT/n)==s for n,s in d['sources'].items()), 'Code drift')
    base = verify_submission_csv(HEAD,PUZZLES,require_all_ids=True,compute_diagnostics=True)
    require(base.valid and base.valid_count==1000 and base.total_score==123757,'Baseline failed')
    head = indexed(HEAD,'id')
    starts = indexed(RUN/'starts.csv','id')
    ids = ['scored_'+p for st in ROSTER.values() for p in st.split()]
    require(ids==list(starts)==[x['id'] for x in d['panel']], 'Wrong panel')
    require(sum(x['slack'] for x in d['panel'])==40, 'Slack')
    require(all(starts[p]==head[p] for p in ids), 'Wrong initial program')
    puzzles = load_puzzles(PUZZLES)
    out = RUN/'outputs'
    wrap = load(out/'shard_00_summary.json')
    job = load(out/'pilot.json')
    sent = load(RUN/'dataset/bundle_manifest.json')
    require(wrap['bundle_info']['tar_sha256']==sent['bundle_tar_sha256'],'Wrong input bundle')
    for f in wrap['produced_files']:
        require(sha(out/f['rel_path'])==f['sha256'], 'Output checksum '+f['rel_path'])
    require({f.stem for f in out.glob('*.csv')}.issubset(ids),'Unexpected output IDs')
    require(wrap['gpu_count']==2 and len(job['devices'])==2 and
            all('T4' in dev[1] for dev in job['devices']), 'Hardware')
    rows = []
    replacements = {}
    telemetry = Counter()
    for i,x in enumerate(d['panel']):
        p = x['id']
        v0 = base.per_puzzle[p]
        require((v0.length,v0.peak_live_regs)==(x['ops'],x['peak']) and
                sha256(starts[p]['program'].encode()).hexdigest()==x['program_hash'],p+' head')
        require((x['gpu'],x['seed'])==(i%2,450100+1009*(i//2)), p+' placement')
        case = {k:x[k] for k in ('id','gpu','seed','stratum','slack','ops','peak')}
        case.update(status='missing',valid=False,warm_searched=False,saved=0)
        rows.append(case)
        raw = out/(p+'.csv')
        if not raw.is_file():
            continue
        buf = indexed(raw,'id')
        require(list(buf)==[p],p+' CSV ID')
        prog = buf[p]['program']
        v = verify_program(puzzles[p],prog,program_json=prog,compute_diagnostics=True)
        case.update(valid=v.valid,raw_ops=v.length,raw_peak=v.peak_live_regs,raw_sha256=sha(raw),
                    status='invalid' if not v.valid else 'unconfirmed')
        if not (out/(p+'.json')).is_file() or not v.valid:
            continue
        stats = load(out/(p+'.json'))
        r, = stats['puzzles']
        log = (out/(p+'.log')).read_text()
        require(r['id']==p and r['valid'] and not r['error'] and stats['mode']=='gpu_lns_v6', p+' stats')
        require((r['init_ops'],r['init_pk'])==(x['ops'],x['peak']) and
                (r['final_ops'],r['final_pk'])==(v.length,v.peak_live_regs),p+' measurement')
        require(f"--ids {p} --lns-init /tmp/santa_work/runners/starts.csv " in log and
                f"--seed {x['seed']} --gpu {x['gpu']} " in log and ' '.join(FLAGS) in log and
                f"GPU={x['gpu']} mode=GPU_LNS_V6" in log and '[DONE LNS GPU' in log and
                'lns_mode=hybrid overshoot_qr=1 anchor_shift=1' in log, p+' flags')
        eng = r['engine']
        case.update(wall_s=r['wall_sec'],iterations=r['lns_iters'],
                    beam_calls=eng['beam_calls'],stream_calls=eng['stream_calls'],
                    qr_chains=eng['overshoot_qr_chains'],anchor_chains=eng['anchor_shift_chains'],
                    qr_selected=r['overshoot_qr_selected_wins'],anchor_selected=r['anchor_shift_selected_wins'],
                    attempts=sum(n['attempts'] for n in r['neighborhoods'].values()))
        case['warm_searched'] = (case['iterations']>0 and case['beam_calls']+case['stream_calls']>0
                                  and case['attempts']>0 and p in job['completed'])
        if not case['warm_searched']:
            continue
        telemetry.update({k:case[k] for k in ('iterations','attempts','beam_calls','stream_calls',
                                              'qr_chains','anchor_chains','qr_selected','anchor_selected')})
        case['status'] = ('shorter' if v.length<v0.length else 'longer' if v.length>v0.length else
                          'equal_lower_peak' if v.peak_live_regs<v0.peak_live_regs else 'equal')
        if v.length<v0.length:
            case['saved'] = v0.length-v.length
            replacements[p] = buf[p]
    with (RUN/'cases.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    scratch = RUN/'scratch_verified.csv'
    with scratch.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['id','program'],lineterminator='\n')
        writer.writeheader()
        writer.writerows(replacements.get(p,r) for p,r in head.items())
    replay = verify_submission_csv(scratch,PUZZLES,require_all_ids=True,compute_diagnostics=True)
    saved = sum(r['saved'] for r in rows)
    check = indexed(scratch,'id')
    require(list(check)==list(head) and {p for p in head if check[p]!=head[p]}==set(replacements),'Merge drift')
    require(replay.valid and replay.valid_count==1000 and replay.total_score==123757-saved, 'Score failed')
    result = dict(baseline_sha=HASH,verifier_sha=d['sources']['src/verifier.py'],
                  input_bundle=sent['bundle_tar_sha256'],scratch_sha=sha(scratch),
                  panel_start=sum(x['ops'] for x in rows), panel_saved=saved,slack=40,
                  shorter=list(replacements),outside_panel_unchanged=len(head)-len(ids),
                  completed=len(job['completed']),verified_raw=sum(x['valid'] for x in rows),
                  warm_searched=sum(x['warm_searched'] for x in rows),status_counts=dict(Counter(x['status'] for x in rows)),
                  telemetry=telemetry,wrapper_sec=wrap['total_sec'],wrapper_status=wrap['status'],
                  baseline=base.to_summary_dict(),merged=replay.to_summary_dict())
    (RUN/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
