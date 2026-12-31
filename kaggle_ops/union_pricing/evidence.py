import csv
import io
import json
import math
import re

from policy import (ARMS, CAT_BYTES, HARD, LIMITS, MIN_REST, OUTPUT_BYTES, PACE, PAGE,
                    PROBE_OPERATIONS, READY, STATE_BYTES, UNITS, age, assemble, canonical, digest, keys, phases)
from run import program_of, unsupported, verifier

EMPTY = 0xffffffff
# Word offsets in the pre-placement State image, in declaration order.
USE = 2*384
CHOSEN = USE+2*(384+64+384)
OLD = CHOSEN+4
KEEP = OLD+384*12
WIT = KEEP+24+384*2+42+48
PICK = WIT+64
OPTION = PICK+6+1+256+552*6


def records(path):
    with path.open('rb') as fp:
        for line in fp:
            yield json.loads(line)


def setup(path):
    events = list(records(path/'setup.jsonl'))
    assert events[-1]['event']=='ready' and events[-1]['finished']
    assert 0<=events[-1]['mono']-events[0]['start']<30
    pending = None
    units = []
    seq = 0
    for event in events:
        kind = event['event']
        if kind=='begin':
            seq += 1
            assert pending is None and event['seq']==seq
            pending = event
        elif kind=='end':
            for field in ('name', 'seq', 'begin', 'bytes', 'start'):
                assert event[field]==pending[field]
            assert 0<=event['seconds']<6 and event['status'] in (0, 'returned')
            pending = None
        elif kind=='native':
            units.append(event['unit'])
            assert event['source']==digest(assemble(units[-1])) and 0<event['size']<=2<<20
    assert pending is None and units==list(UNITS)


def probe_timing(row, item, previous):
    worker, guard = row['worker'], row['guard']
    assert row['serial']==guard['serial']==item['serial']
    assert guard['operation']==[item['name'], item['args']] and guard['reason']=='accepted'
    samples = [worker[k] for k in ('start', 'sent', 'returned', 'synced')]
    first, last = samples[0], samples[-1]
    assert first['mono']==item['start'] and last['mono']==item['end']
    for clock in ('mono', 'wall'):
        assert guard['start'][clock]==first[clock] and guard['end'][clock]==last[clock]
        times = [x[clock] for x in samples]
        assert all(map(math.isfinite, times)) and times==sorted(times)
        assert first[clock]<=guard['start_rx'][clock]<=guard['end_rx'][clock]<=guard['decision'][clock]
        assert last[clock]<=guard['end_rx'][clock]
        if previous is not None:
            assert previous[clock]<=guard['start_rx'][clock]
    assert age(guard['start'], **guard['end'], default=0)<=HARD
    assert age(guard['start'], **guard['decision'], default=0)<HARD
    for key in ('cpu_ns', 'voluntary', 'involuntary'):
        values = [x[key] for x in samples]
        assert all(type(x) is int and x>=0 for x in values) and values==sorted(values)
        assert worker['delta'][key]==values[-1]-values[0]
    return guard['decision']


def operations(path, seal, markers):
    busy = worst = rest = 0.
    sent = received = serial = 0
    previous = resumed = None
    trace = records(path/'timing.jsonl') if seal['phase']=='probe' else None
    decision = None
    milestones = {}
    for point in [*markers, seal['timing']]:
        milestones.setdefault(point['operations'], []).append(point)

    def reconcile():
        for status in milestones.pop(serial, []):
            assert (status['sync_s'], status['max_s'], status['rest_s'], status['sent'],
                    status['received'])==(busy, worst, rest, sent, received)
            if resumed is not None:
                assert status['mono']>=resumed

    reconcile()
    for item in records(path/'operations.jsonl'):
        serial += 1
        dt, t, end = item['sync_s'], item['start'], item['end']
        assert item['serial']==serial and dt==end-t and 0<=dt<=HARD
        if trace is not None:
            assert dt<=READY
            decision = probe_timing(next(trace), item, decision)
        assert item['interval_s']==(None if previous is None else t-previous)
        assert resumed is None or t>=resumed
        previous, resumed = t, item['resumed']
        assert end<=item['rest_start']<=resumed and math.isfinite(resumed)
        assert item['rest_s']==resumed-item['rest_start']
        assert item['rest_s']>=item['requested_s']==max(MIN_REST, PACE*dt)
        busy += dt
        rest += item['rest_s']
        worst = max(worst, dt)
        name, args = item['name'], item['args']
        if name=='input':
            assert args==[2456]
            sent += args[0]
        elif name in ('memset', 'fetch'):
            index, first, size = args
            assert index in ((1, 2, 3) if name=='memset' else (1, 3))
            assert 0<=first<first+size<=(0, STATE_BYTES, CAT_BYTES, OUTPUT_BYTES)[index]
            assert 0<size<=PAGE and first%PAGE==0
            if name=='fetch':
                received += size
        else:
            seed, b, phase, lo, hi = args
            assert 0<=lo<hi<=1048576 and hi-lo<=LIMITS[name]
        reconcile()
    assert serial==seal['timing']['operations'] and not milestones
    if trace is not None:
        assert serial==PROBE_OPERATIONS
        terminal = next(trace)
        assert set(terminal)=={'stop'} and next(trace, None) is None
        stop = terminal['stop']
        assert set(stop)=={'exit_observed', 'status', 'absent'} and stop['status']==0
        for origin in (decision, stop['exit_observed']):
            age(origin, **stop['absent'], default=0)
    assert busy<=rest/PACE+1e-8
    return serial, worst


def union(masks):
    total = shared = 0
    for mask in masks:
        shared |= total & mask
        total |= mask
    return total, shared


def proof_reader(state, n, b, header):
    def bits(index, width):
        return int.from_bytes(state[4*index:4*(index+width)], 'little')

    packet = bits(CHOSEN+2*b, 2)
    assert packet==header[8]+(header[9]<<32) and packet.bit_count()==6
    fixed = bits(KEEP, 12)
    assert fixed==sum(1<<i for i in range(n) if bits(USE+2*i, 2)&~packet)
    assert n-fixed.bit_count()==header[10]
    opt = {}
    for r in range(6):
        root = bits(PICK+r, 1)
        assert root<64 and packet&(1<<root)
        witness = bits(WIT+root, 1)
        assert witness<n
        for a in range(8):
            pos = OPTION+20*(8*r+a)
            if bits(pos+19, 1):
                opt[r, a] = bits(pos, 18)
        assert opt[r, 0]==bits(OLD+12*witness, 12)
        assert sum((r, a) in opt for a in range(1, 8))==header[46+r]
    originals = [opt[r, 0] for r in range(6)]
    assert union([fixed, *originals])[0]==(1<<n)-1
    assert math.prod(1+x for x in header[46:52])==header[31]

    def decode(code):
        chosen = [(code>>(15-3*r))&7 for r in range(6)]
        edits = [r for r in range(6) if chosen[r]]
        assert len(edits)>=2
        masks = [opt[r, a] for r, a in enumerate(chosen)]
        base = union([fixed]+[originals[r] for r in range(6) if not chosen[r]])[0]
        diff = [(originals[r]^masks[r])&~base for r in edits]
        connected = diff[0]
        for _ in edits:
            for change in diff:
                if connected&change:
                    connected |= change
        assert all(connected&change for change in diff)
        prices = [n-union([fixed, *originals[:r], masks[r], *originals[r+1:]])[0].bit_count()
                  for r in edits]
        active = union([fixed, *masks])[0]
        retired = union(originals[r] for r in edits)[1]&~active
        fresh = union(masks[r] for r in edits)[1]>>384
        size = active.bit_count()
        assert 0<size<n
        return dict(code=code, size=size, delta=n-size, solo=sum(prices),
                    positive_solos=sum(x>0 for x in prices), changed=len(edits),
                    retired=retired.bit_count(), shared_fresh=fresh.bit_count())
    return decode


def packet(raw, saved, puzzle, n, b, arm, verify):
    state = raw.read(STATE_BYTES)
    report = raw.read(OUTPUT_BYTES)
    output = raw.read(OUTPUT_BYTES)
    assert len(output)==OUTPUT_BYTES
    initial, final = [memoryview(x).cast('I') for x in (report, output)]
    assert initial[0]==0 and initial[1]==168920 and final[:80]==initial[:80]
    assert saved['common']==dict(counters=list(initial[:64]), rankings=list(initial[64:72]),
                                 state=digest(state), header=digest(report))
    assert saved['output']==digest(output)
    count = 14+math.ceil(n/8)+3*math.ceil(n/64)
    if not (initial[8] or initial[9]):
        assert initial[36]==0 and not saved['slots'] and list(initial[64:72])==[EMPTY]*8
        assert output==report
        return count
    assert not initial[2] and initial[31]==sum(initial[32:37]) and initial[32]==1
    assert initial[20]==sum(initial[24:28])+sum(initial[40:46])
    decode = proof_reader(state, n, b, initial)
    total = min(initial[36], 4)
    assert len(saved['slots'])==total
    for index, label in enumerate(ARMS):
        ranking = list(initial[64+4*index:68+4*index])
        assert ranking==sorted(ranking) and ranking[total:]==[EMPTY]*(4-total)
        assert len(set(ranking[:total]))==total
        for j, key in enumerate(ranking[:total]):
            expected = decode(key&262143)
            assert key>>18==4096-expected['delta' if index else 'solo']
            if label!=arm:
                continue
            slot = final[80+400*j:480+400*j]
            status, peak = slot[0], slot[2]
            assert status in (1, 2) and peak<=puzzle.registers
            expected.update(status=status, peak=peak)
            assert list(slot[:10])==[status, expected['size'], peak, expected['code'], expected['delta'],
                                    4096+expected['solo'], expected['positive_solos'], expected['retired'],
                                    expected['shared_fresh'], expected['changed']]
            if status==1:
                program = program_of(slot[16:16+expected['size']])
                proof = verify(puzzle, program)
                assert proof.valid and proof.length==expected['size'] and proof.peak_live_regs==peak
                genuine = not expected['positive_solos'] and bool(expected['retired'] or expected['shared_fresh'])
                expected.update(program=program, genuine=genuine)
            assert saved['slots'][j]==expected
    bank = 2*math.ceil(n/256)+math.ceil((n+len(puzzle.starting_values))/256)+1
    return count+bank+64+41+172+(62 if total else 0)


def check_record(raw, entry, record, puzzle, n, arm, verify):
    assert raw.tell()==entry['offset']
    reason = unsupported(puzzle, range(n))
    packets = record['packets']
    assert len(packets)==(0 if reason else 2)
    count = sum(packet(raw, p, puzzle, n, b, arm, verify) for b, p in enumerate(packets))
    if packets and packets[0]['common']['counters'][2]:
        assert packets[1]['common']['counters'][2]
        reason = 'unrooted'
    assert record['reason']==reason and record['eligible']==(reason is None)
    assert raw.tell()==entry['offset']+entry['length']
    return count


def measured(path, seal, v):
    phase = seal['phase']
    selected = json.loads((path/'selected.json').read_bytes())
    assert [r['ordinal'] for r in selected]==[i+1 for i in phases(phase)]
    puzzles = {}
    for row in selected:
        name = row['id']
        assert name==f"case_{row['ordinal']:02}" and re.fullmatch('[0-9a-f]{64}', row['parent'])
        assert row['row_sha256']==digest(row['constraints'].encode())
        data, = csv.reader(io.StringIO(row['constraints'], newline=''))
        assert data[0]==name and len(data)==5
        puzzle = v.Puzzle(name, tuple(json.loads(data[1])), tuple(json.loads(data[2])),
                          int(data[3]), int(data[4]))
        puzzles[name] = puzzle, row['length']
    seen, common, wins, markers = {}, {}, [], []
    trials = records(path/'trials.jsonl')
    lines = records(str_path(path, 'stdout'))
    count = 0
    with (path/'evidence.bin').open('rb') as raw:
        for key in keys(phase):
            name, seed, arm, repeat = key
            start, end = next(trials), next(trials)
            assert start['begin']==end['end']==key
            markers.extend([start['status'], end['status']])
            assert start['status']['operations']==count
            record = end['record']
            count += check_record(raw, end, record, *puzzles[name], arm, v.verify_program)
            assert end['status']['operations']==count
            bank = digest(canonical([p['common'] for p in record['packets']]))
            assert common.setdefault((name, seed), bank)==bank==end['common']
            signature = digest(canonical(record))
            assert signature==end['digest']
            assert next(lines)==dict(key=key, record=signature, common=bank)
            trial = name, seed, arm
            if repeat:
                assert seen[trial]==signature
            else:
                assert trial not in seen
                seen[trial] = signature
                if arm=='J' and any(s.get('genuine') for p in record['packets'] for s in p['slots']):
                    wins.append(key)
        assert not raw.read(1) and next(trials, None) is None
    assert wins==seal['joint_wins'] and count==seal['timing']['operations']
    return markers


def str_path(path, suffix):
    return path.with_name(path.name+'.'+suffix)

def synthetic(path, seal, v):
    tests = list(records(path/'controls.jsonl'))
    order = ['begin', 'limits-and-collisions', 'paid-labels', 'maximum-bank', 'dense-proof-bin',
             'retained', 'join', 'join', 'join', 'width', 'width', 'cycle-rejected', 'width',
             'mixed', 'mixed', 'fixed-pair', 'fixed-pair', 'paired', 'paired', 'complete']
    assert [t['test'] for t in tests]==order
    markers = [t['at'] for t in tests]
    spans = [77, 15, 200, 116, 130, 75, 74, 74, 68, 68, 15, 72, 20, 20, 197, 197, 379, 379, 0]
    assert markers[0]['operations']==0 and markers[-1]['operations']==seal['timing']['operations']
    assert [b['operations']-a['operations'] for a,b in zip(markers, markers[1:])]==spans
    assert not seal['joint_wins']
    clash, maximum, dense, retained = tests[1], tests[3], tests[4], tests[5]
    assert clash['contenders']==8192 and clash['retained']==2
    assert clash['hash_alias_rejected']==clash['full_match']==1
    assert maximum['entries']==256 and maximum['truncated']==176 and maximum['catalog']==164736
    assert maximum['offset']==61440 and maximum['valid_two_step']>0 and maximum['requests']>0
    assert dense['two_step']==4096 and dense['requests']==16384
    assert dense['accepted']==dense['full_matches']==32768 and dense['winner']==(388<<20)+61440*12
    assert retained['deep']==24576 and retained['expanded']==retained['supports']==[7]*6
    assert retained['four_writes']==42
    signed, disjoint, full = tests[6:9]
    assert [x['mode'] for x in tests[6:9]]==[2, 3, 4]
    assert signed['a5']==-1 and signed['counts'][5:7]==[6, 6]
    assert [(k>>18, (k>>15)&7) for k in signed['keys']]==[
        (4096, 2), (4096, 3), (4096, 4), (4096, 6),
        (4094, 1), (4094, 5), (4095, 2), (4095, 3)]
    assert disjoint['counts'][3]==1 and not disjoint['counts'][5]
    assert full['counts'][0]==262144 and full['counts'][5]==262101
    assert [(t['mode'],t['status'],t['size'],t['peak']) for t in (tests[9],tests[10],tests[12])]==[
        (3, 1, 384, 48), (4, 2, 384, 48), (6, 1, 383, 48)]
    wide = v.Puzzle('wide', tuple(range(2, 50)), (50,), (1<<64)-1, 48)
    for entry in (tests[9], tests[10], tests[12]):
        assert len(entry['cursors'])==4
        for cursor in entry['cursors']:
            assert len(cursor)==400 and cursor[:3]==[entry['status'], entry['size'], entry['peak']]
            words = cursor[16:16+entry['size']]
            assert words[-1]==entry['last']
            if entry['mode']==4:
                assert not any(words)
                continue
            replay = v.verify_program(wide, program_of(words))
            assert replay.valid and replay.length==entry['size'] and replay.peak_live_regs==48
    assert [(x['registers'], x['status']) for x in tests[13:15]]==[(2, 2), (3, 1)]
    result = v.verify_program(v.Puzzle('mixed', (1, 3), (25, 75, 50, 53), (1<<64)-1, 3),
                              program_of(tests[14]['words']))
    assert result.valid and result.peak_live_regs==3
    pos, neg = tests[15:17]
    assert pos['code']==neg['code'] and pos['code']!=0
    assert [(x['pinned'], x['cost'], x['delta'], x['outside']) for x in (pos, neg)]==[
        (False, 6, 1, 0), (True, 7, 0, 1)]
    assert pos['counts']==[4, 1, 2, 0, 0, 1, 1] and neg['counts']==[4, 1, 2, 1, 0, 0, 0]
    assert neg['keys']==[EMPTY]*8
    puzzle = v.Puzzle('paired', (2, 3, 5, 7, 11, 13, 22, 26), (110, 130, 9, 14, 16, 18), 256, 48)
    with (path/'controls.bin').open('rb') as raw:
        banks = []
        for arm, entry in zip(ARMS, tests[17:19]):
            assert entry['arm']==arm
            record = entry['result']
            assert check_record(raw, entry, record, puzzle, 7, arm, v.verify_program)==379
            banks.append([p['common'] for p in record['packets']])
            assert any(y.get('genuine') and y['size']==6 for p in record['packets'] for y in p['slots'])
        assert banks[0]==banks[1] and not raw.read(1)
    return markers


def reconcile(path, seal):
    setup(path)
    v = verifier()
    markers = (synthetic if seal['phase']=='probe' else measured)(path, seal, v)
    return operations(path, seal, markers)
