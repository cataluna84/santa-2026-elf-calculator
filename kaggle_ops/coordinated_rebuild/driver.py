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
N, B, S = 512, 528, 32
BASE = Path(__file__).resolve().parent
CLOCK = time.monotonic
HEAD = 'error math n s shared repeated sites legal seeds probes inverse chains links control'.split()
GEN = ('anchor wanted removed requested skipped probes one pair chain forked emit_one emit_pair '
       'emit_chain emit_fork rounds empty repairs repeats').split()
ARM = ('scored charged actual duplicate unrooted no_demand progress projected_gain reached paid neutral '
       'debt chosen bundles joint_only added restored targets_before targets_after missing purchases '
       'retained cost placements fit peak').split()
KERNELS = ('unpack index_values index_requests damage demands sample freeze begin_policy assess '
           'choose schedule sentinels').split()


class Input(C.Structure):
    _fields_ = [('limit', Q), ('start', Q*48), ('target', Q*N), ('ns', I), ('nt', I),
                ('length', I), ('regs', I), ('raw', (I*4)*4096)]


class Gen(C.Structure):
    _fields_ = [(k, I) for k in GEN] + [('fingerprint', Q)]


class Arm(C.Structure):
    _fields_ = [(k, I) for k in ARM] + [('code', (I*4)*B)]


class Out(C.Structure):
    _fields_ = [(k, I) for k in HEAD] + [('gen', Gen*S), ('arm', Arm*(2*S))]


assert tuple(map(C.sizeof, (Input, Gen, Arm, Out))) == (70040, 80, 8552, 549944)


class Driver:
    def __init__(self, out, hard):
        self.out = out
        self.hard = hard
        self.stop = hard-8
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
        source = (BASE/'rebuild.cu').read_bytes()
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
        compile_call('nvrtcCreateProgram', at(program), source, b'rebuild.cu', 0, None, None)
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
        for k in KERNELS:
            self.fns[k] = P()
            self.call('cuModuleGetFunction', at(self.fns[k]), module, k.encode())
        print('bounded NVRTC/JIT seconds', round(CLOCK()-start, 5), flush=True)
        self.buffers = [self.alloc(size) for size in (C.sizeof(Input), 80*MiB, 16*MiB, C.sizeof(Out))]

    def alloc(self, size):
        self.beat()
        free, total = C.c_size_t(), C.c_size_t()
        self.call('cuMemGetInfo_v2', at(free), at(total))
        assert self.allocated+size < 100*MiB and free.value-size >= 3800*MiB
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
            block = 128 if name in ('index_values', 'index_requests', 'sample') else 32
            grid = (end-start+block-1)//block
            self.paced(name, lambda: self.call('cuLaunchKernel', self.fns[name], grid, 1, 1,
                                               block, 1, 1, 0, P(), params, P()), start, end, arg)

    def trial(self, inp, sentinel=False):
        self.clear()
        ptr, size = self.buffers[0]
        self.paced('h2d', lambda: self.call('cuMemcpyHtoD_v2', ptr, at(inp), C.c_size_t(size)), size)
        self.run('unpack', 1)
        first = self.snapshot(3, Out)
        if first.error or first.math != 1 or not 0 < first.s <= first.n <= N:
            raise RuntimeError('predecessor device decode or arithmetic control failed', first.error)
        if sentinel:
            self.run('sentinels', 1)
        else:
            n = first.n
            for name, work in [('index_values', 6*n*n), ('index_requests', 6*n*n),
                               ('damage', S), ('demands', 4*S), ('sample', 4*S*24*6*n),
                               ('freeze', S), ('begin_policy', 2*S)]:
                self.run(name, work)
            for batch in range(8):
                self.run('assess', 2*S*16, batch)
                self.run('choose', 2*S, batch)
            self.run('schedule', 2*S)
        result = self.snapshot(3, Out)
        if result.error:
            raise RuntimeError('device invariant failed', result.error)
        return result

    def close(self):
        if self.ctx.value:
            self.call('cuCtxDestroy_v2', self.ctx)
        self.log.close()
        assert self.busy <= self.rest/12+1e-8
        print(json.dumps(dict(released=True, operations=self.count, busy=self.busy, worst=self.worst,
                              requested_sleep=self.rest, allocation=self.allocated)), flush=True)
