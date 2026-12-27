from bisect import bisect_right
CAP=96000000
def graph(p, prog):
    values=list(dict.fromkeys(p.starting_values))
    starts=len(values)
    regs=[values.index(v) for v in p.starting_values]+[-1]*(p.registers-len(p.starting_values))
    parents=[() for _ in values]
    children=[set() for _ in values]
    covered=set(values)
    targets=set(p.targets)
    protected=set()
    for op,i,j,d in prog:
        a,b=regs[i],regs[j]
        x,y=values[a],values[b]
        value={'+':x+y,'-':x-y,'*':x*y,'/':x//y}[op]
        u=len(values)
        parents.append((a,b) if a!=b else (a,))
        children[a].add(u)
        children[b].add(u)
        children.append(set())
        if value in targets and value not in covered:
            protected.add(u)
            covered.add(value)
        regs[d]=u
        values.append(value)
    assert targets<=covered
    return values,starts,parents,children,protected

def cap_bound(k,limit):
    # Distinct D1 outputs <= number of legal unordered operand operations.
    # Count all sums, positive differences and products by sorted cutoffs.
    # Self-division has one distinct result. Count legal unequal divisions
    # directly. Never build a D1 or D2 value table.
    n=len(k)
    pairs=n*(n-1)//2
    add_mul=sum(max(0,bisect_right(k,limit-a)-i)+max(0,bisect_right(k,limit//a)-i)
                for i,a in enumerate(k))
    upper=add_mul+pairs+1+sum(b%a==0 for i,a in enumerate(k) for b in k[i+1:])
    return upper*(4*n+2)

def collect(pid,p,prog):
    v,starts,parents,children,protected=graph(p,prog)
    roots=[]
    for i in range(starts,len(v)):
        if i in protected and not children[i]:
            move='S'
        elif len(children[i])>=2:
            move='H'
        else:
            continue
        cone={i}
        stack=[i]
        while stack:
            for parent in parents[stack.pop()]:
                if parent>=starts and parent not in protected and children[parent]<=cone:
                    cone.add(parent)
                    stack.append(parent)
        if len(cone)<(4 if move=='S' else 2): continue
        descendants=set()
        stack=[i]
        while stack:
            for child in children[stack.pop()]:
                if child not in descendants:
                    descendants.add(child)
                    stack.append(child)
        assert cone.isdisjoint(descendants)
        assert not ((cone-{i})&protected)
        k=sorted({x for j,x in enumerate(v) if j not in descendants and j not in cone})
        if v[i] in k: continue
        budget=len(cone)-(2 if move=='S' else 1)
        deep=budget>=4
        bound=cap_bound(k,p.value_limit) if deep else 0
        queries=len(k)+bisect_right(k,p.value_limit-v[i]) if move=='S' else 1
        roots.append(dict(puzzle_id=pid,move=move,root_write=i-starts+1,freed=len(cone),
                          budget=budget,descendants=len(descendants),kept=len(k),queries=queries,
                          raw_upper=bound,cap_proven=int(deep and 0<bound<=CAP),
                          helpers=' '.join(str(a-starts+1) for a in sorted(cone-{i}))))
    return roots,len(v)-len(set(v))
