"""Replay the no-proposal outcome only if both arms completed with real exposure."""
from audit import HERE,HEAD,HASH,table,sha,check,out,read,write,dump
from stage import IDS,DATA,ROOT
import subprocess,sys,json

check()
stats=table(HERE/'checked.csv')
assert sorted(stats)==IDS and not read(out/'pilot.json')['candidates'] and not list(out.glob('*.raw'))
for pid,r in stats.items():
    assert int(r['mixed'])>0 and int(r['jobs_tested'])>0 and int(r['has_fresh'])>0
    assert int(r['short_controls'])==int(r['arithmetic_hits'])==0
    assert int(r['best_h'])==int(r['best_b'])==int(r['head'])
head=table(HEAD)
assert len(head)==1000 and sum(int(r['head']) for r in stats.values())==513
for arm in ('donor','bridge','union'):
    f=HERE/(arm+'.csv')
    dump(f,list(head.values()))
    assert sha(f)==HASH and f.read_bytes()==HEAD.read_bytes()
    raw=subprocess.check_output([sys.executable,'-B','-m','src.verifier','--puzzles',str(DATA),'--submission',str(f),'--json'],cwd=ROOT,text=True,timeout=35)
    result=json.loads(raw)
    assert result['valid'] and result['total_score']==123757 and result['valid_count']==result['expected_count']==1000
    assert result['error_count']==0 and result['peak_live_at_cap_count']==53
    write(HERE/(arm+'_verify.json'),dict(sha256=sha(f),**result))
    print(arm,sha(f),result['total_score'],result['valid_count'],result['peak_live_at_cap_count'])
