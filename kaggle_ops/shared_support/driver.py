import ctypes as C
import json
import os
from pathlib import Path
import sys
import time
import uuid

Q, I, P = C.c_uint64, C.c_int32, C.c_void_p
at = C.byref
MiB = 1 << 20
N, K = 248, 128
BASE = Path(__file__).resolve().parent
CLOCK = time.monotonic


class Input(C.Structure):
    _fields_ = [('lim', Q), ('v', Q*N), ('n', I), ('s', I)] + [(k, I*N) for k in ('a', 'b', 'op', 'target')]


COUNT = ('pairs', 'dependent', 'private', 'joint4', 'inverses', 'intersections', 'joint_intersections',
         'paid_companions', 'direct', 'deferred', 'funded_direct', 'funded_deferred', 'place_direct',
         'place_deferred', 'placed_direct', 'placed_deferred')


class Out(C.Structure):
    _fields_ = [('cnt', Q*32)] + [(k, I) for k in ('nseeds', 'nreq', 'nerr', 'math')]

    def summary(self):
        assert not self.nerr and self.math == 1 and sum(self.cnt[len(COUNT):]) == 0
        return dict(zip(COUNT, self.cnt), seeds=self.nseeds, distinct_pairs=self.nreq,
                    tested=min(self.nreq, K), paired_cap=max(0, self.nreq-K),
                    repeat_requests=self.cnt[7]-self.nreq)


class Proof(C.Structure):
    _fields_ = [(k, Q) for k in ('x', 'w', 'y')] + [
        (k, I) for k in 'a b removed size kind xa xb xo wa wb wo yo ad ao bd bo'.split()
    ] + [('steps', (I*4)*(N+3))]


assert C.sizeof(Proof) == 4104 and C.sizeof(Out) == 272


class Driver:
    def __init__(self, out, hard):
        self.out = out
        self.hard = hard
        self.stop = min(hard-45, CLOCK()+90)
        self.ctx = P()
        self.busy = self.worst = self.rest = 0.
        self.count = self.allocated = 0
        self.log = (out/'launch.jsonl').open('x', buffering=1)
        self.fns = {}
        self.beat()

    def beat(self):
        while True:
            (self.out/'worker').touch()
            if CLOCK() >= self.stop:
                raise TimeoutError('trial deadline')
            if time.time() - (self.out/'guard').stat().st_mtime > 4:
                raise RuntimeError('lost guard')
            if not (self.out/'pause').exists():
                break
            time.sleep(.1)

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(name, status)

    def setup(self):
        mask = os.environ['CUDA_VISIBLE_DEVICES']
        assert len(mask) == 40 and mask.startswith('GPU-') and ',' not in mask
        self.beat()
        self.lib = C.CDLL('libcuda.so.1')
        self.call('cuInit', 0)
        count, device = I(), I()
        self.call('cuDeviceGetCount', at(count))
        assert count.value == 1
        self.call('cuDeviceGet', at(device), 0)
        name, bus, uid = (C.create_string_buffer(z) for z in (160, 40, 16))
        self.call('cuDeviceGetName', name, 160, device)
        self.call('cuDeviceGetPCIBusId', bus, 40, device)
        self.call('cuDeviceGetUuid', uid, device)
        assert bus.value.lower() == b'0000:01:00.0'
        assert name.value == b'NVIDIA GeForce RTX 2070'
        assert mask == 'GPU-'+str(uuid.UUID(bytes=uid.raw))
        print('child identity confirmed: single masked RTX 2070 at 0000:01:00.0; UUID match', flush=True)
        self.beat()
        self.call('cuCtxCreate_v2', at(self.ctx), 4, device)
        self.beat()
        rtc = C.CDLL(os.environ.get('SANTA_NVRTC', 'libnvrtc.so.13'))
        source = (BASE/'shared.cu').read_bytes()
        program = P()

        def compile_call(name, *args):
            code = getattr(rtc, name)(*args)
            if code:
                length = C.c_size_t()
                rtc.nvrtcGetProgramLogSize(program, at(length))
                if 0 < length.value < 16384:
                    text = C.create_string_buffer(length.value)
                    rtc.nvrtcGetProgramLog(program, text)
                    print(text.value.decode(errors='replace'), file=sys.stderr)
                raise RuntimeError(name, code)

        start = CLOCK()
        flags = (C.c_char_p*2)(b'--gpu-architecture=compute_75', b'--std=c++17')
        compile_call('nvrtcCreateProgram', at(program), source, b'shared.cu', 0, None, None)
        compile_call('nvrtcCompileProgram', program, 2, flags)
        self.beat()
        size = C.c_size_t()
        compile_call('nvrtcGetPTXSize', program, at(size))
        assert 0 < size.value < 4*MiB
        ptx = C.create_string_buffer(size.value)
        compile_call('nvrtcGetPTX', program, ptx)
        compile_call('nvrtcDestroyProgram', at(program))
        module = P()
        self.call('cuModuleLoadData', at(module), ptx)
        for k in ('init', 'branches', 'indexed', 'requests', 'select_pairs', 'join', 'place'):
            self.fns[k] = P()
            self.call('cuModuleGetFunction', at(self.fns[k]), module, k.encode())
        print('bounded NVRTC/JIT seconds', round(CLOCK()-start, 5), flush=True)
        self.buffers = [self.alloc(size) for size in (C.sizeof(Input), 64*MiB, C.sizeof(Out), C.sizeof(Proof)*K*2)]

    def alloc(self, size):
        self.beat()
        free, total = C.c_size_t(), C.c_size_t()
        self.call('cuMemGetInfo_v2', at(free), at(total))
        assert self.allocated+size < 80*MiB and free.value-size >= 3800*MiB
        ptr = Q()
        self.call('cuMemAlloc_v2', at(ptr), C.c_size_t(size))
        self.allocated += size
        return ptr, size

    def paced(self, name, work, *index):
        self.beat()
        start = CLOCK()
        work()
        self.call('cuCtxSynchronize')
        busy = CLOCK()-start
        self.count += 1
        self.busy += busy
        self.worst = max(self.worst, busy)
        delay = max(.004, busy*12)
        print(json.dumps([time.time(), name, index, busy, delay]), file=self.log)
        if busy > .080:
            raise RuntimeError('slow synchronized device operation', name, busy)
        time.sleep(delay)
        self.rest += delay

    def clear(self):
        for ptr, size in self.buffers[1:]:
            for i in range(0, size, 8*MiB):
                n = min(size-i, 8*MiB)
                self.paced('zero', lambda: self.call('cuMemsetD8_v2', Q(ptr.value+i), 0, C.c_size_t(n)), n)

    def snapshot(self, pos, kind):
        record = kind()
        n = C.sizeof(record)
        ptr, size = self.buffers[pos]
        assert n <= size
        self.paced('d2h', lambda: self.call('cuMemcpyDtoH_v2', at(record), ptr, C.c_size_t(n)), n)
        return record

    def run(self, name, count, arg=0):
        for start in range(0, count, 32768):
            end = min(start+32768, count)
            data = [ptr for ptr, _ in self.buffers] + [I(k) for k in (start, end, arg)]
            params = (P*len(data))(*(C.addressof(v) for v in data))
            block = 32 if name == 'place' else 128
            grid = (end-start+block-1)//block
            self.paced(name, lambda: self.call('cuLaunchKernel', self.fns[name], grid, 1, 1,
                                               block, 1, 1, 0, P(), params, P()), start, end, arg)

    def trial(self, inp):
        self.clear()
        n = inp.n
        assert inp.s < n <= N
        ptr, size = self.buffers[0]
        self.paced('h2d', lambda: self.call('cuMemcpyHtoD_v2', ptr, at(inp), C.c_size_t(size)), size)
        for k, length in (('init', n), ('branches', n*n), ('indexed', n*n*6),
                          ('requests', n*n*6), ('select_pairs', 1)):
            self.run(k, length)
        counts = self.snapshot(2, Out).summary()
        if not counts['tested']:
            return counts, []
        for j in range(counts['tested']):
            self.run('join', counts['seeds'], j)
        self.run('place', counts['tested']*2)
        after = self.snapshot(2, Out).summary()
        assert after['tested'] == counts['tested']
        proofs = []
        if after['placed_direct']+after['placed_deferred']:
            block = self.snapshot(3, Proof*(2*after['tested']))
            proofs = [h for h in block if h.size]
            for k, field in enumerate(('placed_direct', 'placed_deferred')):
                assert sum(h.kind == k for h in proofs) == after[field]
        return after, proofs

    def close(self):
        if self.ctx.value:
            self.call('cuCtxDestroy_v2', self.ctx)
        self.log.close()
        assert self.busy <= self.rest/12+1e-8
        print(json.dumps(dict(released=True, operations=self.count, busy=self.busy, worst=self.worst,
                              requested_sleep=self.rest, allocation=self.allocated)), flush=True)
