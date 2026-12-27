"""One GPU placement trajectory per canonical DAG; CPU verifies returned moves only."""
from collections import Counter
from time import time
from device import U,Q
from engine import fn,save
from proof import earliest,fixed_schedule,verify_program,digest,Puzzle
from supervise import emit


def metrics(p,stream):
    pending=Counter(x for _,a,b,z in stream for x in (a,b))
    live={x for x in p.starting_values if pending[x]}
    demand=[]
    for op,a,b,z in stream:
        assert a in live and b in live and z not in live
        for k in (a,b):
            pending[k]-=1
            if pending[k]==0:
                live.remove(k)
        demand.append(len(live)+1)
        if pending[z]:
            live.add(z)
    assert not live
    return [max(demand),sum(max(0,x-p.registers) for x in demand),
            sum(x+16*max(0,x+3-p.registers) for x in demand)]


def assess(p,order):
    m=metrics(p,order)
    program=fixed_schedule(p,order,[])
    assert (program is not None)==(m[0]<=p.registers)
    data=dict(metrics=m,valid=program is not None)
    if program is not None:
        r=verify_program(p,program)
        assert r.valid and r.peak_live_regs<=p.registers and r.length==len(order)
        data.update(peak=r.peak_live_regs,program_hash=digest(program))
    return data


class Placement:
    def __init__(self,g):
        g.reset()
        self.g=g
        self.entry=fn(g,'relocate')
        self.deps=g.alloc(1024)
        self.orders=g.alloc(1024)
        self.best=g.alloc(8)
        self.tile=2048

    def compare(self,p,rows):
        n=len(rows)
        assert 0<n<255 and len(p.starting_values)+n<=256
        keys=[r[3] for r in rows]+list(p.starting_values)
        assert len(set(keys))==len(keys)
        ids={v:i for i,v in enumerate(keys)}
        deps=[ids[a]+256*ids[b] for _,a,b,z in rows]
        nstarts=len(set(p.starting_values)&{t for _,a,b,z in rows for t in (a,b)})
        self.g.put(self.deps,U,deps)
        original=assess(p,rows)
        result=dict(control=original,moves=[],calls=0,scans=0,stop='already fits')
        order=list(range(n))
        m=original['metrics']
        for _ in range(24):
            if m[0]<=p.registers:
                break
            self.g.put(self.orders,U,order)
            self.g.put(self.best,Q,[(1<<64)-1])
            offset=0
            while offset<n*n:
                size=min(self.tile,n*n-offset)
                took=self.g.launch([self.deps,self.orders,self.best],[n,p.registers,nstarts],
                                   8,offset,size,fn=self.entry)
                offset+=size
                result['calls']+=1
                if took>.016:
                    self.tile=max(1024,self.tile//2)
                elif took<.005 and size>=self.tile//2:
                    self.tile=min(self.tile*2,65536)
            result['scans']+=1
            rank=self.g.read(self.best,Q,1)[0]
            assert rank<2**64-1
            fields=[rank>>56,(rank>>40)&65535,(rank>>16)&0xffffff]
            k=rank&65535
            if not k:
                assert fields==m
                result['stop']='stationary'
                break
            src,dst=divmod(k-1,n)
            assert 0<=src<n and 0<=dst<n and src!=dst and fields<m
            order.insert(dst,order.pop(src))
            m=metrics(p,[rows[j] for j in order])
            assert fields==m
            result['moves'].append([src,dst,m])
            result['stop']='fits' if m[0]<=p.registers else 'move cap'
        result['treatment']=assess(p,[rows[j] for j in order])
        assert sorted(order)==list(range(n))
        return result


def fixture(g):
    # The target 1 has no readers. Its destination still costs a register.
    rows=[('+',2,2,4),('/',2,2,1),('+',2,4,6)]
    test=Placement(g)
    for cap in (2,1):
        p=Puzzle('toy',(2,),(1,6),100,cap)
        pair=test.compare(p,rows)
        emit('placement_fixture',cap=cap,pair=pair)
        assert not pair['control']['valid'] and pair['control']['metrics'][0]==3
        assert pair['treatment']['valid']==(cap==2)
        assert pair['treatment']['metrics'][0]==2
    g.reset()
