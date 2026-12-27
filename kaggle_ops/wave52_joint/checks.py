"""Remote-only fixture checks without any donor lineage in the execution bundle."""
from dataclasses import replace
from hashlib import sha256

from joint import Graph, compatible, control, evaluate, inverse, producers, require, screen
from src.verifier import Puzzle, verify_program


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("negative check failed")


def fixtures(real):
    starts = (100003, 190663, 239699, 381817, 547079, 803171)
    a,b,c,d,e,f = starts
    p = Puzzle("synth", starts, (a+b+c, a+b+d, a+e+c, b+f+d), 2**60)
    prog = [['+',0,1,6], ['+',0,4,7], ['+',1,5,8],
            ['+',6,2,9], ['+',6,3,10], ['+',7,2,11], ['+',8,3,12]]
    require(verify_program(p,prog).valid, "synthetic original")
    g = Graph(p,prog)
    wins = list(g.windows())
    require(len(wins) == 1, "single fixture window")
    result = []
    screen(g,wins,set,result.append)
    expected = (a+c, b+d)
    require(len(result) == 2 and all(r['control'] is None for r in result)
            and any((z['x'][0],z['y'][0]) == expected for z in result[0]['pairs']),
            "missing strict 7 to 6")
    require(control([],15,{}) == () and control([1],0,{1:3,2:12}) == (1,2)
            and control([1,2],0,{1:3,2:12}) == (1,2)
            and control([1],0,{2:3,3:12}) is None, "control rules")
    print("PASS synthetic strict 7->6, no one-new repair, direct/retained controls")
    outside = Graph(p, prog + [['+',6,4,13]])
    require(not list(outside.windows()), "missed outside reader")
    old,rd = wins[0]
    k = g.kept(old)
    helpers = {a+c:(a,'+',c),b+d:(b,'+',d)}
    recipes = dict(zip(rd,[(a+c,'+',b),(b+d,'+',a),(a+c,'+',e),(b+d,'+',f)]))
    rejects(lambda: outside.shadow(old,rd,outside.kept(old),helpers,recipes))
    transient = Graph(replace(p,targets=(*p.targets,a+b)), prog + [['+',0,2,6]])
    require(not list(transient.windows()), "removed transient target")
    nested = Graph(replace(p, targets=()), prog[:5] + [['+',9,2,13],['+',13,5,14],['+',8,3,15]])
    require(not list(nested.windows()), "dependent groups")
    require(set(g.v[i] for i in old+rd).isdisjoint(k), "descendant pool")
    print("PASS outside reader, transient target, ancestor and descendant exclusions")
    lim = 2**60
    rejects(lambda: evaluate(1,'-',2,lim))
    rejects(lambda: evaluate(lim,'+',1,lim))
    rejects(lambda: evaluate(lim,'*',lim,lim))
    rejects(lambda: evaluate(15,'/',4,lim))
    require(evaluate(lim,'/',2,lim)==2**59, "exact division")
    for t in range(1,22):
        for anchor in range(1,22):
            found = set(inverse(t,[anchor],21))
            wanted = set()
            for z in range(1,22):
                for op,rev in [('+',False),('*',False),('-',False),('-',True),('/',False),('/',True)]:
                    x,y = (anchor,z) if rev else (z,anchor)
                    if op == '/' and x % y:
                        continue
                    if {'+':x+y, '*':x*y, '-':x-y, '/':x//y}[op] == t:
                        wanted.add((z,anchor,op,rev))
            require(found == wanted, "inverse directions")
    print("PASS exact inverse domain 1..21 and 60-bit edge checks")
    # Recovery is checked against the hash of the observed write, never supplied
    # to enumeration. Use only four known original anchors here, no search panel.
    val = lambda n: real.v[real.n+n-1]
    k = {val(i) for i in (11,5,21,29)}
    fwd = producers(k, real.p.value_limit)
    sides = [{z for z, *_ in inverse(val(n),k,real.p.value_limit)
              if z not in real.values and compatible(fwd,z,k)} for n in (32,23)]
    require(any(sha256(str(z).encode()).hexdigest() ==
                'fde3f2e7127f6810eb4160bf7bb0563240d78c9d75a9a590b6d6244748a7f4ff'
                for z in sides[0] & sides[1]), "neutral half")
    print("PASS observed 0170 half: H30 A22, readers 32 and 23, digest matched")
