"""Worker-only affine screen. All graph identities are values until the final physical allocation."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product, islice, combinations_with_replacement
import hashlib
import json
from math import lcm, gcd
import subprocess
from time import monotonic
from src.verifier import Puzzle,verify_program


def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def value(op,a,b,limit):
    if op=='+': z=a+b
    elif op=='-': z=a-b
    elif op=='*': z=a*b
    else:
        assert op=='/' and b>0 and a%b==0
        z=a//b
    assert 0<z<=limit
    return z


class Graph:
    def __init__(self,p,program):
        check=verify_program(p,program)
        assert check.valid
        self.p=p
        self.program=program
        self.peak=check.peak_live_regs
        self.start=set(p.starting_values)
        self.goal=set(p.targets)-self.start
        registers=list(p.starting_values)+[None]*(p.registers-len(p.starting_values))
        self.ops={}
        self.uses=defaultdict(set)
        self.parents={s:set() for s in self.start}
        self.index={}
        for i,(op,x,y,d) in enumerate(program,1):
            a,b=registers[x],registers[y]
            z=registers[d]=value(op,a,b,p.value_limit)
            assert z not in self.ops and z not in self.start
            self.ops[z]=(op,a,b)
            self.index[z]=i
            self.parents[z]={a,b}|self.parents[a]|self.parents[b]
            for v in (a,b):
                self.uses[v].add(z)
        self.helpers=self.ops.keys()-self.goal
        self.outputs={}
        self.private={}
        for z in self.ops:
            self.private[z]=1+sum(self.private[t] for t in set(self.ops[z][1:]) if t in self.helpers and len(self.uses[t])==1)
        for z in reversed(self.ops):
            # Multiplication by a fixed value is affine. A divisor or product of
            # two changed values is a boundary, not an approximated operation.
            if z in self.goal or any(self.ops[t][0]=='/' for t in self.uses[z]):
                self.outputs[z]=frozenset([z])
            else:
                self.outputs[z]=frozenset().union(*(self.outputs[t] for t in self.uses[z]))
        self.single=defaultdict(list)
        for z in self.ops:
            if z in self.helpers and len(self.outputs[z])==1 and z not in self.outputs[z]:
                self.single[next(iter(self.outputs[z]))].append(z)
        self.anchors=[v for v in self.ops if v in self.helpers and len(self.uses[v])>1
                      and 2<=len(self.outputs[v])<=4 and all(self.single[t] for t in self.outputs[v])]
        self.anchors.sort(key=lambda z:(len(self.outputs[z]),-self.private[z],-self.index[z]))

    def windows(self):
        def proposals(h):
            outputs=sorted(self.outputs[h],key=self.index.get)
            lists=[]
            for t in outputs:
                partners=[v for v in self.single[t] if h not in self.parents[v] and v not in self.parents[h]]
                partners.sort(key=lambda z:(-self.private[z],-self.index[z]))
                if not partners:
                    return
                lists.append(partners[:6])
            for choices in product(*lists):
                group=(h,*choices)
                if all(not (self.parents[z]&set(group)) for z in group):
                    yield group
        active=[proposals(h) for h in self.anchors]
        found=[]
        while active and len(found)<32:
            keep=[]
            for gen in active:
                h=next(gen,None)
                if h:
                    keep.append(gen)
                    found.append(h)
                    if len(found)==32:
                        break
            active=keep
        return found


def direction(rows,n):
    matrix=[list(map(Fraction,row)) for row in rows]
    pivots=[]
    for j in range(n):
        k=len(pivots)
        i=next((a for a in range(k,len(matrix)) if matrix[a][j]),None)
        if i is None:
            continue
        matrix[i],matrix[k]=matrix[k],matrix[i]
        denom=matrix[k][j]
        matrix[k]=[a/denom for a in matrix[k]]
        for t,r in enumerate(matrix):
            if t!=k and r[j]:
                matrix[t]=[a-r[j]*b for a,b in zip(r,matrix[k])]
        pivots.append(j)
    if len(pivots)!=n-1:
        return len(pivots),None
    free,=set(range(n))-set(pivots)
    vector=[Fraction(1) for _ in range(n)]
    for i,j in enumerate(pivots):
        vector[j]=-matrix[i][free]
    scale=lcm(*(v.denominator for v in vector))
    values=[int(v*scale) for v in vector]
    factor=gcd(*values)
    d=tuple(k//factor for k in values)
    assert all(sum(x*y for x,y in zip(d,r))==0 for r in rows)
    return n-1,d


def region(g,H):
    n=len(H)
    assert 3<=n<=5 and all(v in g.helpers and set(H).isdisjoint(g.parents[v]) for v in H)
    assert any(len(g.uses[v])>=2 for v in H)
    coeff={v:tuple(int(x==v) for x in H) for v in H}
    zero=(0,)*n
    fixed=set()
    for z,(op,a,b) in g.ops.items():
        if z in H:
            continue
        x,y=a in coeff and a not in g.goal,b in coeff and b not in g.goal
        if not x and not y:
            continue
        if op=='/' or (op=='*' and x and y):
            fixed.update(v for v in (a,b) if v in coeff)
            continue
        u=coeff[a] if x else zero
        v=coeff[b] if y else zero
        if op=='*':
            coeff[z]=tuple(i*b+j*a for i,j in zip(u,v))
        else:
            coeff[z]=tuple(i+j if op=='+' else i-j for i,j in zip(u,v))
    for z in coeff:
        if z in g.goal or g.uses[z]-coeff.keys():
            fixed.add(z)
    exits=[v for v in g.ops if v in fixed]
    info=dict(ports=[g.index[z] for z in H],exits=[g.index[z] for z in exits])
    if len(exits)<2:
        return info,'too_few_exits',None
    rank,d=direction([coeff[z] for z in exits],n)
    info.update(rank=rank,nullity=n-rank)
    if d is None:
        return info,'not_one_direction',None
    if sum(x!=0 for x in d)<3:
        return info,'too_few_moving',None
    if not any(k and len(g.uses[h])>=2 for k,h in zip(d,H)):
        return info,'no_moving_shared',None
    drop=set(coeff)
    for z in reversed(g.ops):
        if z in g.helpers and g.uses[z] and g.uses[z]<=drop and z not in drop:
            if any(z in g.parents[h] for h in H) and not any(z in g.ops[t][1:] for t in set(coeff)-set(H)):
                drop.add(z)
    assert {v for v in drop if v in g.goal or g.uses[v]-drop}==fixed
    safe=set(g.start)
    for z,(_,a,b) in g.ops.items():
        if z not in drop and a in safe and b in safe:
            safe.add(z)
    middle=[z for z in g.ops if z in coeff and z not in H]
    required={v for z in middle for v in g.ops[z][1:] if v not in coeff}
    if not required<=safe:
        return info,'dependent_external',None
    assert all(z not in safe for z in drop)
    info.update(direction=list(d),freed=len(drop),through=len(middle),safe=len(safe),
                boundary=digest([sorted(safe),exits,len(drop)-1]))
    return info,None,(d,drop,safe,middle,exits)


def singles(a,b,L):
    if a+b<=L: yield '+',a,b,a+b
    if a*b<=L: yield '*',a,b,a*b
    if b>a: yield '-',b,a,b-a
    if b%a==0: yield '/',b,a,b//a


def menu(safe,L):
    out={z:None for z in safe}
    for a,b in combinations_with_replacement(sorted(safe),2):
        for op,x,y,z in singles(a,b,L):
            out.setdefault(z,(op,x,y))
    return out


def choices(H,d,m):
    i=max(range(len(H)),key=lambda i:abs(d[i]))
    order=sorted((j for j in range(len(H)) if i!=j),key=lambda j:-abs(d[j]))
    for z in m:
        step,rem=divmod(z-H[i],d[i])
        if not rem and step and all(H[j]+d[j]*step in m for j in order):
            yield step,tuple(a+b*step for a,b in zip(H,d))


def substitute(g,H,region,m,ports):
    d,drop,safe,middle,exits=region
    changed=dict(zip(H,ports))
    new={}
    for z in ports:
        if m[z] is not None:
            new[z]=m[z]
    for z in middle:
        op,a,b=g.ops[z]
        x,y=changed.get(a,a),changed.get(b,b)
        w=x+y if op=='+' else x-y if op=='-' else x*y
        if not 0<w<=g.p.value_limit:
            return 'bounds',None
        changed[z]=w
        if w not in safe:
            new.setdefault(w,(op,x,y))
    assert all(changed[z]==z for z in exits)
    assert all(changed[z]==z for z in drop if z in g.goal or g.uses[z]-drop)
    return None,new


def direct(safe,z,L):
    if z==1:
        a=min(safe)
        return '/',a,a
    for b in sorted(safe):
        if z-b in safe: return '+',z-b,b
        if z+b in safe: return '-',z+b,b
        if z%b==0 and z//b in safe: return '*',z//b,b
        if z*b in safe: return '/',z*b,b
    raise AssertionError('nonconstructive existing rewriter answer')


def existing(g,region,limit_seconds):
    d,drop,safe,middle,exits=region
    # Match the existing pass's compact active base, retaining every safe
    # value in its full membership set and every boundary input in the base.
    required=sorted({v for z in drop for v in g.ops[z][1:] if v in safe})
    def score(v):
        pr=len(g.outputs.get(v,()))+(30 if v<=64 else 15 if v<=512 else 0)
        for z in exits:
            pr+=40*(v>=2 and z%v==0)+30*(v>z and v%z==0)+35*(0<abs(z-v)<=256)
        return -pr,v
    base=required+sorted(safe-set(required),key=score)[:max(0,34-len(required))]
    line=[g.p.value_limit,len(drop)-1,len(safe),len(exits),len(base),*sorted(safe),*exits,*base]
    result=subprocess.run(['./window'],input=' '.join(map(str,line))+'\n',
                         text=True,capture_output=True,timeout=limit_seconds,check=True)
    values=list(map(int,result.stdout.split()))
    if values==[-1]:
        return None
    new={}
    have=set(safe)
    assert values[0]==len(values)-1<=len(drop)-1
    for z in values[1:]:
        if z not in have:
            new[z]=direct(have,z,g.p.value_limit)
            have.add(z)
    assert set(exits)<=have
    return new
