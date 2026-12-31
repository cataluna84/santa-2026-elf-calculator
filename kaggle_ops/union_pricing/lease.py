import fcntl
import bounds
import json
import os
import pwd
import re
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

from policy import BASE, canonical, digest, phases

DIR = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


def private_directory(path):
    if not path.is_absolute() or path.resolve()!=path:
        raise RuntimeError('untrusted directory')
    fd = os.open(path, DIR)
    st = os.fstat(fd)
    if st.st_uid!=os.getuid() or stat.S_IMODE(st.st_mode)!=0o700:
        os.close(fd)
        raise RuntimeError('directory access')
    return fd


def protected(path, limit):
    directory = private_directory(path.parent)
    try:
        mode = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with os.fdopen(os.open(path.name, mode, dir_fd=directory), 'rb') as handle:
            st = os.fstat(handle.fileno())
            if (not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_nlink!=1
                    or stat.S_IMODE(st.st_mode)!=0o400 or st.st_size>limit):
                raise RuntimeError('file access')
            raw = handle.read(limit+1)
            if len(raw)!=st.st_size:
                raise RuntimeError('file changed')
            return raw
    except OSError:
        raise RuntimeError('private file unavailable') from None
    finally:
        os.close(directory)


def pin(path):
    raw = protected(path, 64)
    if not re.fullmatch(rb'[0-9a-f]{64}', raw):
        raise RuntimeError('invalid pin')
    return raw.decode('ascii')


def shared_directory():
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    st = home.lstat()
    assert stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and not st.st_mode&0o022
    return home/'.santa-research-gpu0'


@contextmanager
def exclusive(path):
    path.mkdir(mode=0o700, exist_ok=True)
    fd = private_directory(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_lock(path, fd)
        yield fd
        check_lock(path, fd)
    finally:
        os.close(fd)


def check_lock(path, fd):
    if not os.path.samestat(path.lstat(), os.fstat(fd)):
        raise RuntimeError('lease replaced')


def claim(fd, previous, grant):
    assert re.fullmatch('[0-9a-f]{64}', previous)
    flags = os.O_EXCL | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW
    bounds.check('launch')
    with os.fdopen(os.open('spent-'+previous, flags, 0o600, dir_fd=fd), 'wb') as handle:
        handle.write(canonical(grant))
        handle.flush()
        os.fsync(handle.fileno())
    os.fsync(fd)


def split(phase):
    if phase=='probe':
        return 'none'
    return 'development' if phases(phase)[0]<6 else 'confirmation'


def transition(previous, phase, manifest):
    if phase=='probe':
        assert previous['phase']=='inert' and manifest=='-'
        return False
    assert re.fullmatch('[0-9a-f]{64}', manifest)
    if phase=='pilot':
        assert previous['phase']=='probe'
        return False
    first = phases(phase)[0]
    assert phases(previous['phase'])[-1]+1 == first
    if first!=6:
        assert previous['manifest']==manifest
    if first>=6:
        assert previous['joint_dev'] is True
    return previous['joint_dev']


def prerequisite(path, expected, source, phase, manifest):
    raw = path.read_bytes()
    assert path.is_absolute() and digest(raw)==expected
    audit = json.loads(raw)
    assert audit['complete'] and audit['source']==source
    name = audit['phase']
    assert path.name==name+'.audit.json'
    root = path.parent
    assert digest((root/(name+'.outer.json')).read_bytes())==audit['outer']
    for stream in ('stdout', 'stderr'):
        assert digest((root/(name+'.'+stream)).read_bytes())==audit['streams'][stream]
    item = root/(name+'.json') if name=='inert' else root/name/'release.json'
    raw = item.read_bytes()
    assert digest(raw)==audit['release']
    previous = json.loads(raw)
    assert previous['complete'] and previous['source']==source and previous['phase']==name
    if name!='inert':
        assert previous['exit']==0 and previous['absent'] and previous['owned_MiB']==0
        assert digest((item.parent/'guard.jsonl').read_bytes())==previous['guard']
        assert digest((item.parent/'sealed.json').read_bytes())==previous['sealed']
        if name=='probe':
            assert digest((item.parent/'timing.jsonl').read_bytes())==previous['timing']
        assert previous['command']==audit['command']
    return transition(previous, phase, manifest)


def command_hash(out, seconds):
    # Bind the outer watchdog and redirections too. The independent outer
    # receipt must separately attest the exact invocation after process exit.
    assert Path.cwd()==out.parent and Path(sys.argv[0])==BASE/'guard.py'
    env = [k+'='+os.environ[k] for k in ('SANTA_EXPECTED_PCI', 'SANTA_NVRTC',
                                          'SANTA_CARD_FILE', 'SANTA_APPROVAL')]
    if out.name == 'probe':
        env.extend(k+'='+os.environ[k] for k in ('SANTA_ENVELOPE', 'SANTA_WITNESS'))
    assert all(re.fullmatch(r'[a-zA-Z0-9_./:+=-]+', s) for s in env+sys.argv+[sys.executable])
    raw = (f'cd {out.parent} && umask 077 && set -C && /usr/bin/env -i PATH=/usr/bin:/bin '
           f'{" ".join(env)} /usr/bin/timeout -k 1s {seconds+2}s /usr/bin/taskset -c 6,7 '
           f'/usr/bin/nice -n 15 {sys.executable} -IBu {" ".join(sys.argv)} '
           f'> {out}.stdout 2> {out}.stderr')
    return digest(raw.encode())


def authorize(fd, out, seconds, prior, expected, source, phase, manifest):
    bounds.check('launch')
    command = command_hash(out, seconds)
    grant = dict(command=command, source=source, phase=phase, split=split(phase),
                 manifest=manifest, previous=expected)
    if protected(Path(os.environ['SANTA_APPROVAL']), 2048)!=canonical(grant):
        raise RuntimeError('no matching block approval')
    bounds.check('launch')
    wins = prerequisite(prior, expected, source, phase, manifest)
    bounds.check('launch')
    claim(fd, expected, grant)
    bounds.check('launch')
    return wins, command, digest(canonical(grant))
