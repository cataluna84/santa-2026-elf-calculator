import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

START = float(os.environ['W54_START'])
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


def trace(path, arm, sample=False):
    with Path(str(path)+'.visits.csv').open() as f:
        visits = list(csv.DictReader(f))
    with Path(str(path)+'.finish.csv').open() as f:
        ends = list(csv.DictReader(f))
    ensure(visits, 'No gate trace')
    for v in visits:
        k,best,n,ops = (int(v[t]) for t in ('layer','best','n','ops'))
        decision = 0
        if best>0:
            if ops+n>best+4:
                decision = 1
            elif k>=1 and ops+float(v['est'])>best+8+max(0,n-4):
                decision = 2
        ensure(decision==int(v['decision']) and int(v['skipped'])==(decision==1 or (decision==2 and not arm))
               and sum(int(v[t]) for t in ('admitted','skipped','duplicate'))==1
               and int(v['expanded'])<=int(v['admitted']) and (arm or v['inherited']=='0'), 'Gate parity')
    for e in ends:
        ensure(int(e['status']) in range(6) and (int(e['final_ops'])>0)==(e['status']=='5')
               and (arm or e['via']=='0'), 'Completion parity')
    if sample:
        ensure([int(v['decision']) for v in visits]==[2,1,0] and [int(v['expanded']) for v in visits]==[arm,0,1]
               and len(ends)==1 and ends[0]['final_ops']=='198' and int(ends[0]['via'])==arm,'Trace sentinel')
    return len(visits),len(ends)


def command(x,arm,flags):
    tag = x['id']+'_'+str(arm)
    return [str(SRC/'regbeam_v6_4_gpu'),'--puzzles',str(CSV),'--ids',x['id'],'--lns-init',str(INIT),
            *flags,'--seed',str(x['seed']),'--gpu',str(x['gpu']^arm),'--rank-only',str(arm),
            '--out-csv',str(OUT/(tag+'.csv')),'--stats-json',str(OUT/(tag+'.json'))]


def normalized(cmd):
    c = cmd.copy()
    for k in ['--gpu','--rank-only','--out-csv','--stats-json']:
        c[c.index(k)+1] = '_'
    return c


def main():
    d = json.loads((ROOT/'runners/panel.json').read_text())
    panel = d['panel']
    ensure(digest(CSV)==d['puzzles_sha'] and digest(INIT)==d['starts_sha'],'Input checksum')
    ensure(all(digest(ROOT/n)==h for n,h in d['sources'].items()),'Source checksum')
    sys.path.insert(0,str(ROOT))
    from src.verifier import load_puzzles,verify_program
    puzzles = load_puzzles(CSV)
    init = programs(INIT)
    ensure(len(init)==8 and list(init)==[x['id'] for x in panel] and len(puzzles)==1000,'Roster')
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
    report['binary_sha'] = digest(SRC/'regbeam_v6_4_gpu')
    report['tests'] = []
    report['plans'] = []
    for x in panel:
        pair = [command(x,a,d['flags']) for a in range(2)]
        ensure(normalized(pair[0])==normalized(pair[1]),'Flag parity')
        report['plans'].append(pair)
    for arm in range(2):
        cmd = report['plans'][0][arm].copy()
        stub = OUT/('test_'+str(arm))
        cmd[cmd.index('--stats-json')+1] = str(stub)
        res = subprocess.check_output(cmd+['--gate-test'],cwd=SRC,text=True,timeout=10).strip()
        ensure(res==f'sentinels=432 rank_only={arm} witness_skipped={1-arm}', 'Boundary test')
        report['tests'].append([res,trace(stub,arm,True)])
        checkpoint()
    report['rounds'] = []
    cost = 165
    for i,x in enumerate(panel):
        p = x['id']
        t0 = time.monotonic()
        row = dict(id=p,start=t0-START,projected=t0-START+(8-i)*cost+30,timing={})
        report['rounds'].append(row)
        checkpoint()
        ensure(row['projected']<=1460,'Remaining panel would not fit')
        until = min(START+1460,t0+182)
        running = {}
        try:
            for arm in range(2):
                tag = p+'_'+str(arm)
                cmd = report['plans'][i][arm]
                with (OUT/(tag+'.log')).open('w') as f:
                    print('$',' '.join(cmd),file=f,flush=True)
                    row['timing'][tag] = dict(start=time.monotonic()-START)
                    running[tag] = subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT)
            while running:
                ensure(time.monotonic()<until,'Timeout: '+','.join(running))
                for tag in list(running):
                    if running[tag].poll() is None:
                        continue
                    row['timing'][tag]['end'] = time.monotonic()-START
                    ensure(running.pop(tag).returncode==0,tag+' solver exit')
                if running:
                    time.sleep(0.1)
            for arm in range(2):
                tag = p+'_'+str(arm)
                log = (OUT/(tag+'.log')).read_text()
                ensure(f"rank_only={arm} seed={x['seed']}\n" in log and
                       f"GPU={x['gpu']^arm} mode=GPU_LNS_V6 bloom_mb=4096" in log and
                       'lns_time_sec=150 iter_sec=10 warm_sec=22' in log and
                       'lns_mode=hybrid overshoot_qr=1 anchor_shift=1' in log,tag+' mode')
                raw = programs(OUT/(tag+'.csv'))
                ensure(list(raw)==[p],tag+' output IDs')
                v = verify_program(puzzles[p],raw[p],program_json=raw[p],compute_diagnostics=True)
                stats = json.loads((OUT/(tag+'.json')).read_text())
                r, = stats['puzzles']
                ensure(stats['mode']=='gpu_lns_v6' and r['id']==p and r['lns_mode']=='hybrid'
                       and r['valid'] and not r['error'] and v.valid and v.peak_live_regs<=48,tag+' validation')
                ensure((r['init_ops'],r['init_pk'])==(x['ops'],x['peak']) and
                       (v.length,v.peak_live_regs)==(r['final_ops'],r['final_pk']),tag+' measurements')
                ensure(r['lns_iters']>0 and r['engine']['beam_calls']+r['engine']['stream_calls']>0,tag+' no search')
                row['timing'][tag]['trace'] = trace(OUT/(tag+'.json'),arm)
                report['completed'].append(tag)
                print(tag,x['ops'],v.length,r['lns_iters'],r['wall_sec'],flush=True)
        finally:
            for proc in running.values():
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)
            row['elapsed'] = time.monotonic()-t0
            checkpoint()
        cost = max(cost,row['elapsed']+5)
        row['projected_end_with_margin'] = time.monotonic()-START+(7-i)*cost+30
        checkpoint()
    report['status']='complete'


try:
    main()
except Exception as exc:
    report.update(status='failed',reason=str(exc)[:500])
    raise
finally:
    checkpoint()
