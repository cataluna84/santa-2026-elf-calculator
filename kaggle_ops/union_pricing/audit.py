import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds
from evidence import reconcile, records, str_path
from guard import within
from lease import split
from policy import HARD, READY, UNITS, age, assemble, canonical, digest, keys, priority, settings, source_hash, writer


def inert(path, source, stdout):
    raw = str_path(path, 'json').read_bytes()
    info = json.loads(raw)
    assert info['phase']=='inert' and info['source']==source and not info['device_used']
    assert all(info[k] is True for k in ('complete', 'child_reaped', 'parent_death',
                                        'stale_guard', 'stuck_work', 'lease'))
    assert 0<info['seconds']<8 and info['units']=={n:len(assemble(n)) for n in UNITS}
    assert info['readiness_s']==READY and info['operation_s']==HARD
    assert info['injected']=={
        'historical':'readiness', 'prospective':'accepted', 'boundary':'accepted',
        'above':'readiness', 'queued':'expired-start', 'missing':'missing-end',
        'late-mono':'late-end', 'late-wall':'late-end', 'hard-mono':'hard-endpoint',
        'hard-wall':'hard-endpoint', 'nonprobe':'accepted'}
    assert stdout==[dict(receipt=digest(raw), **info)]
    return digest(raw), 8


def guarded(path, command_hash, source, stdout, outer):
    phase = path.name
    lines = list(records(path/'guard.jsonl'))
    first = lines[0]
    assert first['event']=='start' and first['source']==source and first['phase']==phase
    assert [x['event'] for x in lines[-3:]]==['exit', 'post', 'release']
    assert lines[-3]['status']==0 and not lines[-2]['present'] and lines[-2]['job']==0
    assert any(x['event']=='during' and x['present'] for x in lines)
    assert not any(x.get('stop') or x['event'] in ('failure','terminated','abort','watch-fault') for x in lines)
    if phase=='probe':
        origin = first['enclosure']['start']
        assert first['enclosure']['command']==command_hash and first['enclosure']['source']==source
        assert first['enclosure']['phase']=='probe' and first['seconds']==72
        assert first['limits_ns']==bounds.deadlines(origin, first['inner_ns'])
        assert set(first['limits_ns'])==set(bounds.LIMIT)
    assert first['hard']==first['started']['mono']+first['seconds']
    assert first['absolute']==first['started']['wall']+first['seconds']
    receipt = (path/'release.json').read_bytes()
    info = json.loads(receipt)
    assert len(stdout)==len(keys(phase))+2
    seal, finish = stdout[-2:]
    assert finish['release']==digest(receipt)
    if phase=='probe':
        assert outer['start']==origin and outer['command_sha256']==command_hash
        for i, clock in enumerate(('mono','wall')):
            assert origin[i]/10**9<=first['started'][clock]<=finish['finished'][clock]<first['limits_ns']['release'][i]/10**9
    within(finish['finished'], first['hard'], first['absolute'])
    assert finish['duration_s']==age(first['started'], **finish['finished'], default=0)<first['seconds']
    assert lines[-1]['mono']<=finish['finished']['mono']
    assert seal==json.loads((path/'sealed.json').read_bytes())
    assert info['source']==seal['source']==source and info['phase']==seal['phase']==phase
    assert info['complete'] and seal['complete'] and info['exit']==0
    assert info['absent'] and info['owned_MiB']==0
    assert info['sealed']==digest((path/'sealed.json').read_bytes())
    assert info['guard']==digest((path/'guard.jsonl').read_bytes())
    if phase=='probe':
        assert info['timing']==digest((path/'timing.jsonl').read_bytes())
    assert seal['expected']==seal['actual']==keys(phase)
    assert info['settings']==seal['settings']==first['config']==digest(canonical(settings(phase)))
    assert info['manifest']==seal['manifest']==first['manifest']
    assert info['previous']==first['previous'] and info['command']==first['command']==command_hash
    grant = dict(command=command_hash, source=source, phase=phase, split=split(phase),
                 manifest=info['manifest'], previous=info['previous'])
    if phase in ('probe', 'pilot'):
        assert not first['prior_dev']
    if grant['split']=='confirmation':
        assert first['prior_dev']
    gained = grant['split']=='development' and bool(seal['joint_wins'])
    assert info['joint_dev']==(first['prior_dev'] or gained)
    assert first['approval']==info['approval']==digest(canonical(grant))
    files = {'settings.json','setup.jsonl','operations.jsonl'}
    files.update({'controls.jsonl','controls.bin'} if phase=='probe'
                 else {'trials.jsonl','evidence.bin','selected.json'})
    assert files==set(seal['files']) and seal['files']['settings.json']==info['settings']
    for name in files:
        assert seal['files'][name]==digest((path/name).read_bytes())
    assert reconcile(path, seal)==(lines[-3]['operations'], lines[-3]['max_s'])
    return digest(receipt), first['seconds']


def main():
    priority()
    dest, command_hash, expected_source = sys.argv[1:]
    path = Path(dest)
    source = source_hash()
    assert path.is_absolute() and expected_source==source and re.fullmatch('[0-9a-f]{64}', command_hash)
    outer_raw = str_path(path, 'outer.json').read_bytes()
    outer = json.loads(outer_raw)
    assert outer['exit']==0 and outer['signal'] is None and outer['stopped_processes']==0
    assert outer['command_sha256']==command_hash
    hashes = {k: digest(str_path(path, k).read_bytes()) for k in ('stdout','stderr')}
    assert outer['streams']==hashes and hashes['stderr']==digest(b'')
    stdout = list(records(str_path(path, 'stdout')))
    if path.name=='inert':
        release, seconds = inert(path, source, stdout)
    else:
        release, seconds = guarded(path, command_hash, source, stdout, outer)
    assert 0<outer['outer_elapsed_s']<seconds
    result = dict(phase=path.name, source=source, complete=True, command=command_hash,
                  streams=hashes, outer=digest(outer_raw), release=release)
    target = str_path(path, 'audit.json')
    assert not target.exists() and not target.is_symlink()
    writer(target, result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
