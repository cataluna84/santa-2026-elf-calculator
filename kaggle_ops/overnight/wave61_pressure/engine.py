from collections import Counter
from ctypes import byref
import hashlib
import json
from math import prod
from time import time
from device import PTR, Q, U
from index import Index, equation
from proof import digest, merge, schedule, Puzzle, verify_program
from supervise import emit


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.replace(path)


def graph_digest(rows):
    return digest(sorted((op,min(a,b),max(a,b),z) if op in ('+','*') else (op,a,b,z)
                         for op,a,b,z in rows))


def fn(g, name):
    f = PTR()
    g.call('cuModuleGetFunction', byref(f), g.module, name.encode())
    return f


class Match:
    def __init__(self, gpu, cut, toy=False):
        self.c = cut
        self.g = gpu
        self.toy = toy
        self.cache = {}
        n = len(cut.k)
        self.bound = 4*(3*n+1)
        self.idx = idx = Index(gpu, cut.k, cut.cap, [1]*self.bound, toy, self.prepare)
        gpu.put(self.stats+128, U, [idx.one])
        self.count = len(idx.q)
        emit('indexed', name=cut.name, n=n, d1=idx.one-n, d2=idx.total-idx.one,
             total=idx.total, queries=self.count, eligible=self.reverse,
             spin=idx.spin, memory=gpu.used, query_counts=dict(Counter(r[0] for r in self.info)))

    def prepare(self, idx, qs):
        g, c = self.g, self.c
        self.roots = g.alloc(64)
        self.plans = g.alloc(1024*128)
        self.stats = g.alloc(33*4)
        self.info_buf = g.alloc(16*self.bound)
        g.put(self.roots, Q, c.roots + c.offsets + [0,0])
        g.put(self.stats, U, [int(bool(x)) for x in c.old]+[0]*29)
        for r, part in enumerate(c.old):
            if part:
                assert 1 <= len(part) <= 12
                ptr = self.plans + 256*r*128
                g.put(ptr, U, [len(part),0,0,0,0,1])
                g.put(ptr+24, Q, [s[-1] for s in part])
        g.launch([self.roots, idx.values, qs, self.info_buf, self.stats, c.cap],
                 [idx.n], 4, 0, 1, fn=fn(g,'prepare'))
        nq, self.reverse = g.read(self.stats+16, U, 2)
        assert 4 <= nq <= self.bound and self.reverse in (0,1)
        idx.q = g.read(qs, Q, nq)
        self.info = list(zip(*[iter(g.read(self.info_buf,U,nq*4))]*4))
        self.midpoints = g.read(self.roots+48,Q,2)
        for i,(root,j,sign,pos) in enumerate(self.info):
            assert i == pos and root < 4 and j < idx.n and sign in (0,1,2,6)
            x = idx.q[i]
            assert 0 < x <= idx.cap and x not in idx.k
            assert (x if sign==6 else equation(sign, x, idx.k[j], idx.cap)[-1]) == c.roots[root]
        assert len(set(self.info[i][:3] for i in range(nq))) == nq
        assert [r for r,j,s,i in self.info if s==6] == [0,1,2,3]
        return self.roots, self.stats, self.info_buf, self.plans

    def summary(self):
        idx = self.idx
        g, c = self.g, self.c
        coverage = g.read(idx.coverage, U, self.count)
        assert coverage == [idx.total]*self.count
        h = g.read(self.stats,U,33)
        self.n = h[:4]
        groups = [h[8+r*6:14+r*6] for r in range(4)]
        assert h[6] == sum(h[8:32])+h[7] and h[6] < 2**31
        assert all(self.n[r]==int(bool(c.old[r]))+sum(min(v,32) for v in costs)
                   for r,costs in enumerate(groups))
        return dict(index=idx.total, n=idx.n, max_spin=idx.spin, rows=self.count, covered=coverage,
                    query_roots=[r for r,j,s,i in self.info], hits=h[6], excluded=h[7],
                    accepted_costs=groups, retained=self.n, independent_seed=list(map(len,c.old)),
                    reverse=self.reverse, allocation=g.used,
                    kept_digest=hashlib.sha256(json.dumps(idx.k).encode()).hexdigest())

    def replay(self, ticket):
        if ticket in self.cache:
            return self.cache[ticket]
        g,c,idx = self.g,self.c,self.idx
        root = ticket//256
        assert 0 <= root < 4 and ticket%256 < self.n[root]
        ptr = self.plans + ticket*128
        cost,row,i,j,op,old = g.read(ptr,U,6)
        assert 1 <= cost <= 12
        support = g.read(ptr+24, Q, cost)
        if old:
            assert ticket%256 == 0
            steps = c.old[root]
        else:
            r,a,sign,_ = self.info[row]
            assert root == r and op<=6
            left, steps = idx.provenance(i)
            if op == 6:
                assert i == j and idx.q[row] == left
            else:
                right, extra = idx.provenance(j)
                join = equation(op,left,right,c.cap)
                assert join[-1] == idx.q[row]
                steps = steps + extra + [join]
            if sign != 6:
                steps = steps + [equation(sign,idx.q[row],c.k[a],c.cap)]
            steps = merge(c.k,[steps])
        assert steps[-1][-1] == c.roots[root]
        assert len(steps)==cost and set(support)=={s[3] for s in steps}
        assert not set(support).intersection(self.midpoints)
        assert set(support).intersection(c.roots)=={c.roots[root]}
        self.cache[ticket] = steps
        return steps

    def direction(self, side, target):
        g,c = self.g,self.c
        num = prod(self.n[r] for r in (side,2,3))
        result = dict(side=side, valid=bool(not side or self.reverse), combinations=num,
                      processed=0, strict=0, exported=0, stripes=[])
        if not num or not result['valid']:
            return result
        assert num <= 193**3
        totals = g.alloc(41*4)
        tickets = g.alloc(32768*16)
        g.put(totals,U,[0]*41)
        cross = fn(g,'cross')
        u,v = c.offsets
        first = equation(0 if side else 1,c.roots[side],u,c.cap)
        assert first[3]==self.midpoints[side]
        final = equation(1 if side else 0,first[3],v,c.cap)
        assert final[3]==c.roots[1-side]
        counts = [0]*40
        for start in range(0,num,32768):
            size = min(num-start,32768)
            g.put(totals+160,U,[0])
            g.launch([self.plans,self.stats,totals,tickets],[],side,start,size,c.budget,fn=cross)
            raw = g.read(totals,U,41)
            h,n = raw[:40],raw[-1]
            assert sum(h)==start+size and not any(h[:3])
            assert n==sum(h[:c.budget+1])-sum(counts[:c.budget+1]) and n<=size
            stripe=Counter()
            seen=set()
            if n:
                data = g.read(tickets,U,n*4)
                for ia,ic,iside,price in zip(*[iter(data)]*4):
                    ticket=[ia,ic,iside]
                    assert (ia//256,ic//256,iside//256)==(side,2,3)
                    ix=((ia%256)*self.n[2]+ic%256)*self.n[3]+iside%256
                    assert start<=ix<start+size and ix not in seen
                    seen.add(ix)
                    parts = [self.replay(i) for i in ticket]
                    unique = merge(c.k,parts+[[first,final]])
                    assert len(unique)==price+2 and price<=c.budget
                    rows = c.base+unique
                    assert len(set(r[3] for r in rows))==len(rows)
                    record=dict(side=side,ticket=ticket,ordinal=ix,cost=price,
                                parts=parts,steps=unique,dag=graph_digest(rows),ordered=digest(sorted(rows)))
                    target.write(json.dumps(record,separators=(',',':'))+'\n')
                    stripe[price]+=1
            assert all(stripe[i]==h[i]-counts[i] for i in range(c.budget+1))
            target.flush()
            result['stripes'].append([start,size,n])
            result['exported']+=n
            counts=h
        result.update(processed=num,costs={k:v for k,v in enumerate(counts) if v},
                      strict=sum(counts[:c.budget+1]),ties=counts[c.budget+1])
        assert result['exported']==result['strict']
        return result


class Tiny:
    k = [3]
    base = []
    old = [[],[],[],[]]
    budget = 7
    name = 'tiny'

    def __init__(self, limit):
        self.roots = [117 if limit==120 else 51,84,12,36]
        self.offsets = [36,3] if limit==120 else [3,36]
        self.cap = limit
        self.p = Puzzle('toy',(3,),tuple(self.roots[:3]),limit,8)


def controls10(g):
    from io import StringIO
    for limit in (120,87,86):
        m = Match(g,Tiny(limit),True)
        m.idx.scan(0,m.count)
        s = m.summary()
        target = StringIO()
        result = m.direction(1,target)
        observed = [json.loads(row) for row in target.getvalue().splitlines()]
        assert len(observed)==result['strict']==result['exported']
        if limit==120:
            assert m.midpoints==[81,120] and m.n[1]==0 and not observed
        elif limit==87:
            assert result['valid'] and result['processed']==756 and len(observed)==290
            assert min(t['cost'] for t in observed)==6
        else:
            assert not result['valid'] and not observed
        emit('ticket_control',limit=limit,counts=s['retained'],result=result)
    g.reset()
    g.report('export_controls_passed')
