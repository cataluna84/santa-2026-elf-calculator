
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

START = time.monotonic()
ROOT = Path(os.environ['SANTA_WORK_DIR'])
OUT = Path(os.environ['SANTA_OUTPUT_DIR'])
SRC = ROOT/'cuda/regbeam_v6_4_gpu'
CSV = Path(os.environ['SANTA_PUZZLES_CSV'])
INIT = ROOT/'runners/starts.csv'
report = dict(completed=[],status='started')
os.environ['OMP_NUM_THREADS']='2'


def ensure(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def checkpoint():
    report['elapsed_s'] = round(time.monotonic()-START,3)
    (OUT/'pilot.json').write_text(json.dumps(report,indent=2))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def programs(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    result = {r['id']:r['program'] for r in rows}
    ensure(len(result)==len(rows),'Duplicate ID')
    return result


def main():
    d = json.loads((ROOT/'runners/panel.json').read_text())
    panel = d['panel']
    ensure(digest(CSV)==d['puzzles_sha'] and digest(INIT)==d['starts_sha'],'Input checksum')
    ensure(all(digest(ROOT/n)==h for n,h in d['sources'].items()),'Source checksum')
    sys.path.insert(0,str(ROOT))
    from src.verifier import load_puzzles,verify_program
    puzzles = load_puzzles(CSV)
    init = programs(INIT)
    ensure(len(init)==24 and list(init)==[x['id'] for x in panel] and len(puzzles)==1000,'Roster')
    for x in panel:
        p = x['id']
        v = verify_program(puzzles[p],init[p],program_json=init[p],compute_diagnostics=True)
        ensure(sha256(init[p].encode()).hexdigest()==x['program_hash'] and v.valid and
               (v.length,v.peak_live_regs)==(x['ops'],x['peak']),p+' initial program')
    report['starts_verified']=len(init)
    smi = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free',
                                   '--format=csv,noheader,nounits'],text=True,timeout=15)
    devices = [[x.strip() for x in row] for row in csv.reader(smi.splitlines())]
    report['devices']=devices
    ensure(len(devices)==2 and all(idx==str(i) and name in ('Tesla T4','NVIDIA Tesla T4','NVIDIA T4')
                                   and int(free)>=10000 for i,(idx,name,free) in enumerate(devices)), 'Not two free T4s')
    checkpoint()
    t0 = time.monotonic()
    with (OUT/'build.log').open('w') as f:
        subprocess.run(['make','-j4','regbeam_v6_4_gpu'],cwd=SRC,stdout=f,stderr=subprocess.STDOUT,
                       timeout=175,check=True)
    report['build_sec']=round(time.monotonic()-t0,3)
    checkpoint()
    for k in range(0,24,2):
        pair = panel[k:k+2]
        ensure(time.monotonic()-START+177 < 2160,'Insufficient budget for next pair')
        until = time.monotonic()+175
        running = {}
        try:
            for x in pair:
                p = x['id']
                cmd = [str(SRC/'regbeam_v6_4_gpu'),'--puzzles',str(CSV),'--ids',p,'--lns-init',str(INIT),
                       *d['flags'],'--seed',str(x['seed']),'--gpu',str(x['gpu']),
                       '--out-csv',str(OUT/(p+'.csv')),'--stats-json',str(OUT/(p+'.json'))]
                with (OUT/(p+'.log')).open('w') as f:
                    print('$',' '.join(cmd),file=f,flush=True)
                    running[p] = subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT)
            while running:
                ensure(time.monotonic()<until,'Timeout: '+','.join(running))
                for x in pair:
                    p = x['id']
                    if p not in running or running[p].poll() is None:
                        continue
                    ensure(running.pop(p).returncode==0,p+' solver exit')
                    raw = programs(OUT/(p+'.csv'))
                    ensure(list(raw)==[p],p+' output IDs')
                    v = verify_program(puzzles[p],raw[p],program_json=raw[p],compute_diagnostics=True)
                    stats = json.loads((OUT/(p+'.json')).read_text())
                    r, = stats['puzzles']
                    ensure(stats['mode']=='gpu_lns_v6' and r['id']==p and r['lns_mode']=='hybrid'
                           and r['valid'] and not r['error'] and v.valid,p+' validation')
                    ensure((r['init_ops'],r['init_pk'])==(x['ops'],x['peak']) and
                           (v.length,v.peak_live_regs)==(r['final_ops'],r['final_pk']),p+' measurements')
                    ensure(r['lns_iters']>0 and r['engine']['beam_calls']+r['engine']['stream_calls']>0,p+' no search')
                    report['completed'].append(p)
                    print(p,x['ops'],v.length,r['lns_iters'],r['wall_sec'],flush=True)
                    checkpoint()
                if running:
                    time.sleep(0.25)
        finally:
            for proc in running.values():
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)
    report['status']='complete'


try:
    main()
except Exception as exc:
    report.update(status='failed',reason=str(exc)[:500])
    raise
finally:
    checkpoint()
