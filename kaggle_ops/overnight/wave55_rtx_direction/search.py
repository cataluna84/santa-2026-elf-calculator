import csv
import json
from pathlib import Path
import signal
import sys
from time import time
from device import Device
from index import controls
from engine import controls7, Match, save
from proof import Cut, HIST, PANEL, HEAD, digest
from supervise import BASE, BEGIN, WALL, emit


def write_scratch(out, label, best):
    path = out / (label+'.csv')
    if not best:
        with path.open('xb') as f:
            f.write(HEAD.read_bytes())
    else:
        with HEAD.open(newline='') as src, path.open('x',newline='') as dest:
            writer = csv.writer(dest)
            for pid, text in csv.reader(src):
                if pid in best:
                    text = json.dumps(best[pid],separators=(',',':'))
                writer.writerow((pid,text))
    emit('scratch', label=label, changed=sorted(best))


def case(gpu, spec, pilot, remaining, absolute):
    c = Cut(spec)
    start = time()
    m = Match(gpu,c)
    build = time()-start
    n = m.count
    after = time()
    row = 0
    if pilot:
        while row < n and time()-after < 31:
            through = min(n,row+16)
            m.idx.scan(row,through)
            row = through
        elapsed = time()-after
        estimate = (n-row)*elapsed/row + remaining*(build+n*elapsed/row)
        allowance = 2*estimate + 12*(remaining+1)
        if time()+allowance >= absolute:
            raise RuntimeError('Projected launch exceeds guard')
        gpu.deadline = time()+allowance
        save(gpu.out/'deadline', gpu.deadline)
        emit('pilot', build=build, rows=row, total=n, seconds=elapsed,
             projected_remaining=estimate, allowance=allowance, deadline=gpu.deadline)
    for first in range(row,n,64):
        through = min(n,first+64)
        m.idx.scan(first,through)
        emit('scan', name=c.name, through=through, total=n, seconds=time()-after)
    summary = m.summary()
    emit('verified_coverage', name=c.name, hits=summary['hits'], retained=m.n, rows=n)
    found = {}
    for side,label in enumerate(('forward','reverse')):
        r,best = m.direction(side)
        summary[label] = r
        emit('direction', name=c.name, label=label, **r)
        if best is not None:
            save(gpu.out/(c.name+'_'+label+'_private.json'), best)
            found[label] = best['program']
    summary.update(name=c.name, budget=c.budget, input_digest=digest(c.program), removed=c.removed,
                   seconds=time()-start, build=build)
    save(gpu.out/(c.name+'.json'),summary)
    gpu.report('case_complete')
    return found


def main():
    out, absolute = Path(sys.argv[1]), float(sys.argv[2])
    assert __debug__ and absolute <= float(BEGIN.read_text()) + WALL - 20
    assert out.parent == BASE and time()+60 < absolute
    signal.setitimer(signal.ITIMER_REAL, absolute-time())
    if out.name != 'control2':
        assert (BASE/'control2/pass').is_file()
    if out.name == 'screen':
        assert json.loads((BASE/'gate/replay.json').read_text())['passed'] is True
    gpu = Device(out,absolute)
    try:
        if out.name == 'control2':
            controls(gpu)
            controls7(gpu)
            (out/'pass').touch()
        elif out.name == 'gate':
            found = case(gpu,HIST,True,0,absolute)
            emit('historical_result', reverse_scheduled='reverse' in found)
        else:
            assert out.name == 'screen'
            chosen = {k:{} for k in ('forward','reverse','scratch')}
            for i,spec in enumerate(PANEL):
                found = case(gpu,spec,i==0,len(PANEL)-1-i,absolute)
                pid = spec[0]
                for label,prog in found.items():
                    for dst in (chosen[label],chosen['scratch']):
                        if pid not in dst or len(prog) < len(dst[pid]):
                            dst[pid] = prog
            for key,value in chosen.items():
                write_scratch(out,key,value)
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
