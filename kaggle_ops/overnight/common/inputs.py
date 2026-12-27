"""Local read-only replay and data checks; no placement routine."""
import csv
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/'data/puzzles.csv'
FROZEN = ROOT/'submissions/frontier_merged_head_20261226.csv'
OTHER = ROOT/'runs/wave58_public_followup/candidate_123687.csv'
VER = ROOT/'src/verifier.py'
PID = 'scored_0051'
HASH = '103f7ea27904e181bde9945603537833cfdb0d871450c4adb477709aa4674527'
GRAPH = '5babddef0496daa54b5b3ae6dc9f828fedf601fecc02db4d9fc4dc30fced42a1'
PINS = {DATA:'b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428',
        VER:'2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106',
        FROZEN:'69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080',
        OTHER:'fb6202a0e16cab7c2ee303789affa69f947724855f210281ccd150a1c2ac1ddc'}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def canon(x):
    return json.dumps(x,separators=(',',':'))


def digest(x):
    return sha256(canon(x).encode()).hexdigest()


def write(path,x):
    with path.open('x') as f:
        json.dump(x,f,indent=1)
        f.write('\n')


def check():
    assert __debug__ and len(os.sched_getaffinity(0))==1 and os.getpriority(os.PRIO_PROCESS,0)>=12
    for path,expected in PINS.items():
        assert sha(path)==expected
    assert sha(ROOT/'submissions/head_current.csv')==PINS[FROZEN]


check()
sys.path.insert(0,str(ROOT))
from src.verifier import verify_program, verify_submission_csv, load_puzzles
p = load_puzzles(DATA)[PID]


def program(path):
    with path.open(newline='') as file:
        text,=[row['program'] for row in csv.DictReader(file) if row['id']==PID]
    r=verify_program(p,text)
    assert r.valid and r.length==259 and r.peak_live_regs==48
    data=json.loads(text)
    assert digest(data)==HASH
    return data


def trace(data):
    reg=[-1,-2]+[None]*46
    values=dict(zip((-1,-2),p.starting_values))
    assert len(p.starting_values)==2 and p.registers==48
    deps={}
    recipes=[]
    for i,(op,x,y,d) in enumerate(data,1):
        u,v=reg[x],reg[y]
        a,b=values[u],values[v]
        z={'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op]
        values[i]=z
        deps[i]=[u,v]
        reg[d]=i
        recipes.append((z,op,a,b))
    return deps,recipes


def identity(rows):
    return digest(sorted((z,op,min(a,b),max(a,b)) if op in ('+','*') else (z,op,a,b)
                         for z,op,a,b in rows))


def packet():
    old=program(FROZEN)
    assert old==program(OTHER)
    deps,recipes=trace(old)
    assert deps[18]==deps[139]==[-1,4] and deps[1]==[-1,-1]
    assert recipes[17] == recipes[138]
    assert recipes[0][0] == 1 and recipes[0][2] == recipes[0][3]
    assert len({s[0] for s in recipes})==258
    assert identity(recipes[:138]+recipes[139:])==GRAPH
    assert [i for i,r in deps.items() if 139 in r]==[140]
    return dict(start_count=2,cap=48,skip=139,keep=18,lo=106,hi=129,parents=list(deps.values()))
