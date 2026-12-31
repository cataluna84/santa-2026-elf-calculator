import json

from driver import Input
from policy import ARMS, canonical, digest


def shape(n, starts=48, targets=64):
    row = Input()
    row.limit, row.regs, row.ns, row.nt, row.n = (1<<64)-1, 48, starts, targets, n
    row.starts[:starts] = list(range(1, starts+1))
    row.targets[:targets] = list(range(1000, 1000+targets))
    return row


def controls(d, v, stream, calculate, catalog, counters, program_of, marshal, raw):
    def note(name, **record):
        print(json.dumps(dict(test=name, at=counters(d), **record)), file=stream)

    def reset(row):
        d.clear(1, 3)
        d.put(row)

    note('begin')
    row = shape(384)
    row.targets[0] = 12
    reset(row)
    d.launch('catalog', phase=4)
    assert d.read()[29] == 1
    d.launch('bank', 256, 4)
    d.clear(2)
    d.launch('catalog', 8192, 2)
    d.launch('catalog', phase=3)
    d.launch('probe', 1, offset=128)
    a = d.read()
    assert list(a[14:17]) == [8192, 8192, 2]
    assert list(a[19:21]) == [1, 1] and a[24] == 1
    note('limits-and-collisions', contenders=a[14], retained=a[16],
         hash_alias_rejected=a[19], full_match=a[20])

    # The two 5s have different births, both required by the last sum.
    dup = shape(3, 2, 1)
    dup.starts[:2] = (2, 3)
    dup.targets[0] = 10
    dup.code[:3] = (0x102, 0x103, 0x20302)
    reset(dup)
    d.launch('trace')
    d.launch('trace', phase=1)
    d.launch('trace', phase=54)
    assert d.read()[28]==1
    d.launch('intern', 168, 7)
    d.launch('intern', 168, 1)
    d.launch('intern', 168, 2)
    d.launch('intern', phase=8)
    assert d.read()[30]==1
    note('paid-labels')

    # Exercise all 64 roots and all old ancestry words without using any puzzle data.
    for j in range(384):
        row.code[j] = 0x100
    row.targets[:64] = [1+2*j for j in range(321, 385)]
    reset(row)
    d.launch('trace')
    for j in range(48):
        d.launch('trace', phase=j+1)
    d.launch('trace', 384, 50)
    d.launch('trace', 64, 51)
    assert d.read()[2]==0
    d.launch('trace', 384, 52)
    for step in range(3):
        d.launch('groups', 384, step, 104729)
    d.read()
    reset(row)
    d.launch('trace', 384, 53)
    catalog(d, row, 104729, 0)
    a = d.read()
    assert a[12]==256 and a[13]==176 and a[14]==164736
    offset = 65536-4096
    d.launch('probe', 4096, 0, 104729, offset=offset)
    page = d.read()
    assert 0<page[17]<=4096 and page[18]>0
    note('maximum-bank', entries=a[12], truncated=a[13], catalog=a[14], kept=a[16],
         offset=offset, valid_two_step=page[17], requests=page[18])

    dense = shape(384)
    dense.targets[0] = 105
    reset(dense)
    d.launch('probe', 256, 2)
    d.launch('bank', phase=3)
    d.clear(2)
    d.launch('catalog', 256+5*256*256)
    d.launch('probe', 4096, 1, 104729, offset=offset)
    d.launch('expand', 42, 1, 104729)
    dense_counts = d.read()
    assert dense_counts[17]==4096 and dense_counts[18]==4096*4
    assert dense_counts[19]==0 and dense_counts[20]==dense_counts[40]==4096*8
    assert dense_counts[46]==1 and dense_counts[58]==(388<<20)+offset*12
    note('dense-proof-bin', two_step=dense_counts[17], requests=dense_counts[18],
         full_matches=dense_counts[20], accepted=dense_counts[40], winner=dense_counts[58])

    dense.targets[:6] = [105, 175, 38, 3710, 115, 100]
    reset(dense)
    d.launch('probe', 256, 4)
    d.launch('bank', phase=3)
    d.clear(2)
    d.launch('catalog', 256+5*256*256)
    for r in range(6):
        d.launch('probe', 4096, 5, 104729, offset=r*65536+offset)
    d.launch('expand', 42, 5, 104729)
    d.launch('options', 48, 6)
    for level in range(1, 7):
        d.launch('intern', 168, level)
    d.launch('options', 48)
    d.launch('options', 48, 1)
    a = d.read()
    assert a[17]==6*4096 and a[58]==42 and list(a[46:58])==[7]*12
    note('retained', deep=a[17], expanded=list(a[46:52]), supports=list(a[52:58]),
         four_writes=a[58], merged=a[21])

    for mode in (2, 3, 4):
        reset(shape(384 if mode==4 else 9))
        d.launch('options', 48, mode)
        d.launch('options', 48, 1)
        if mode==2:
            d.launch('options', 48, 5)
        d.launch('halves', 1024)
        d.launch('price', 262144)
        a = d.read()
        if mode==2:
            slot = lambda k: k<<15 | 1<<12
            expected_s = [(4096<<18)+slot(k) for k in [2, 3, 4, 6]]
            expected_j = [((4096-delta)<<18)+slot(k) for k, delta in [(1, 2), (5, 2), (2, 1), (3, 1)]]
            assert list(a[64:72])==expected_s+expected_j
            assert a[36]==a[37]==6 and a[58]==1023
        elif mode==3:
            assert a[34]==1 and not a[36]
        else:
            assert a[31]==262144 and a[36]==262101
        note('join', mode=mode, counts=list(a[31:40]), keys=list(a[64:72]), a5=a[58]-1024)

    row.starts[:48] = range(2, 50)
    for stage in (3, 4, 5, 6):
        reset(row)
        for k in range(4):
            d.launch('layout', 552, 8*stage+2*k)
            if stage==6:
                d.launch('layout', 552, 2*k)
            d.launch('layout', 552, 8+2*k)
        if stage==5:
            d.read(4096)
            note('cycle-rejected')
            continue
        d.read()
        for k in range(4):
            d.launch('layout', 1, 16+2*k)
        for page in range(48):
            d.launch('emit', 4, page)
        a = d.read()
        for k in range(4):
            word = a[80+k*400:480+k*400]
            assert word[0]==(2 if stage==4 else 1) and word[2]==48
            if stage!=4:
                assert word[1]==(383 if stage==6 else 384)
                result = v.verify_program(v.Puzzle('wide', tuple(row.starts), (50,), row.limit, 48),
                                          program_of(word[16:16+word[1]]))
                assert result.valid and result.peak_live_regs==48
        note('width', mode=stage, status=a[80], size=a[81], peak=a[82], last=a[95+a[81]],
             cursors=[list(a[80+k*400:480+k*400]) for k in range(4)])

    for regs in (2, 3):
        mixed = shape(12, 2, 4)
        mixed.regs = regs
        mixed.starts[:2] = (1, 3)
        mixed.targets[:4] = (25, 75, 50, 53)
        reset(mixed)
        d.launch('layout', 552, 56)
        for level in range(1, 7):
            d.launch('intern', 168, level)
        for stage, n in enumerate((552, 552, 1)):
            d.launch('layout', n, 8*stage)
        d.launch('emit', 1, 0)
        assert not d.read()[80]
        d.launch('emit', 1, 1)
        word = d.read()[80:480]
        assert list(word[:3]) == [2 if regs==2 else 1, 11, regs]
        words = list(word[16:27])
        if regs==3:
            puzzle = v.Puzzle('mixed', (1, 3), (25, 75, 50, 53), mixed.limit, regs)
            program = program_of(words)
            assert program == [['+', 1, 0, 0]]*8+[['*', 1, 0, 2], ['-', 2, 0, 0], ['+', 1, 0, 0]]
            proof = v.verify_program(puzzle, program)
            assert proof.valid and proof.peak_live_regs==3 and proof.length==11
            program[8][-1] = 0
            assert not v.verify_program(puzzle, program).valid
        note('mixed', registers=regs, status=word[0], peak=word[2], words=words)

    alias = v.Puzzle('transient', (2, 3), (5, 8), 8, 2)
    assert v.verify_program(alias, [['+', 0, 1, 0], ['+', 0, 1, 0]]).valid
    assert not v.verify_program(alias, [['+', 0, 1, 1], ['+', 0, 1, 0]]).valid
    starts = (2, 3, 5, 7, 11, 13, 22, 26)
    targets = (110, 130, 9, 14, 16, 18)
    parent = [['*', 0, 2, 8], ['*', 8, 4, 9], ['*', 8, 5, 10], ['+', 0, 3, 11],
              ['+', 1, 4, 12], ['+', 1, 5, 13], ['+', 2, 5, 14]]
    expected = [['*', 2, 6, 9], ['*', 2, 7, 10]]+parent[3:]
    for pin in (False, True):
        puzzle = v.Puzzle('paired', starts, targets+((10,) if pin else ()), 256, 48)
        assert v.verify_program(puzzle, parent).valid
        assert v.verify_program(puzzle, expected).valid == (not pin)
        assert v.verify_program(puzzle, [parent[0]]+expected).valid
        row = marshal(puzzle, parent)
        reset(row)
        d.launch('trace')
        d.launch('trace', phase=1)
        d.launch('trace', row.n, 50)
        d.launch('trace', row.nt, 51)
        d.launch('groups', phase=3)
        catalog(d, row, 104729, 0)
        d.launch('probe', 2, 3, 104729)
        d.launch('expand', 42, 0, 104729)
        d.read()
        for level in range(1, 7):
            d.launch('intern', 168, level)
        d.launch('options', 48)
        d.launch('options', 48, 1)
        d.launch('halves', 1024)
        d.launch('price', 262144, 1)
        a = d.read()
        assert a[8]==63 and a[9]==0
        assert list(a[40:46])==list(a[46:52])==[1, 1, 0, 0, 0, 0]
        assert list(a[31:34])==[4, 1, 2] and a[39]==1024
        assert a[58]==6+int(pin) and list(a[59:63])==[1024, 0, int(pin), 3]
        if pin:
            assert a[63]==pair and list(a[34:38])==[1, 0, 0, 0]
            assert all(key==0xffffffff for key in a[64:72])
        else:
            pair = a[63]
            assert pair and list(a[34:38])==[0, 0, 1, 1]
            assert a[64]&262143==a[68]&262143==pair
        note('fixed-pair', pinned=pin, code=a[63], cost=a[58], delta=row.n-a[58],
             outside=a[61], counts=list(a[31:38]), keys=list(a[64:72]))

    previous = None
    for arm in ARMS:
        puzzle = v.Puzzle('paired', starts, targets, 256, 48)
        offset = raw.tell()
        result = calculate(d, puzzle, parent, 104729, arm, v.verify_program, raw)
        packets = result['packets']
        h = digest(canonical([x['common'] for x in packets]))
        if previous is not None:
            assert h==previous
        previous = h
        planted = [y for x in packets for y in x['slots'] if y.get('genuine') and y['size']==6]
        assert planted
        for y in planted:
            regs = dict(enumerate(starts))
            products = []
            for op, a, b, dest in y['program']:
                assert op in '+*'
                x, z = regs[a], regs[b]
                if op=='*':
                    products.append(sorted((x, z)))
                regs[dest] = x+z if op=='+' else x*z
            assert sorted(products)==[[5, 22], [5, 26]]
        note('paired', arm=arm, offset=offset, length=raw.tell()-offset, result=result)
    note('complete')
