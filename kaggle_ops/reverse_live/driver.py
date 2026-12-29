import ctypes as C
import json
import os
import time
import uuid

from policy import CLOCK, FLAGS, UNITS, Setup, age, assemble, child_time, digest, stamp


Q, I, W, P, Z = C.c_uint64, C.c_int32, C.c_uint32, C.c_void_p, C.c_size_t
at = C.byref
MiB = 1 << 20
H = 32768
Q_RAW = 131072
STEPS = 384
HISTORY = 128*808+2048*840
COUNTS = ('slots reject pressure_at_reject length_at_reject quotient direct pending_pivot '
          'other_target activated lookups duplicate_offers dead_states choices finished settlement '
          'remade final_probes merge_limit merge_pressure stuck reverse_writes cut '
          'selected_reuse changed_without_credit').split()


class Input(C.Structure):
    _fields_ = [('limit', Q), ('start', Q*48), ('goal', Q*32), ('regs', I), ('ns', I), ('nt', I)]


class Answer(C.Structure):
    _fields_ = [('length', I), ('cross', I), ('peak', I), ('status', I), ('code', W*STEPS)]


class Output(C.Structure):
    _fields_ = [('counters', Q*24), ('decisions', Q), ('error', I), ('control', I),
                ('answers', Answer*16)]


assert C.sizeof(Input) == 664 and C.sizeof(Output) == 25040


class Driver:
    def __init__(self, out, hard):
        self.out, self.hard = out, hard
        self.ctx = P()
        self.fns = {}
        self.buffers = []
        self.budget = self.busy = self.rest = self.worst = 0.
        self.operations = 0
        self.overrun = False
        self.log = (out/'operations.jsonl').open('x', buffering=1)

    def setup(self):
        mask = os.environ['CUDA_VISIBLE_DEVICES']
        assert len(mask) == 40 and mask.startswith('GPU-') and ',' not in mask
        setup = Setup(self.out, self.hard)
        self.lib = setup.step('load_driver', C.CDLL, 'libcuda.so.1', status=False)

        def call(name, *args, size=0):
            setup.step(name, getattr(self.lib, name), *args, size=size)

        call('cuInit', 0)
        count, device = I(), I()
        call('cuDeviceGetCount', at(count))
        assert count.value == 1
        call('cuDeviceGet', at(device), 0)
        name, bus, uid = (C.create_string_buffer(n) for n in (160, 40, 16))
        call('cuDeviceGetName', name, 160, device)
        call('cuDeviceGetPCIBusId', bus, 40, device)
        call('cuDeviceGetUuid', uid, device)
        assert bus.value.lower() == b'0000:01:00.0'
        assert name.value == b'NVIDIA GeForce RTX 2070'
        assert mask == 'GPU-'+str(uuid.UUID(bytes=uid.raw))
        major, minor = I(), I()
        call('cuDeviceGetAttribute', at(major), 75, device)
        call('cuDeviceGetAttribute', at(minor), 76, device)
        assert (major.value, minor.value) == (7, 5)
        setup.marker('identity', model=name.value.decode(), bus=bus.value.decode(), capability=75)
        call('cuCtxCreate_v2', at(self.ctx), 4, device)
        rtc = setup.step('load_nvrtc', C.CDLL, os.environ.get('SANTA_NVRTC', 'libnvrtc.so.13'),
                         status=False)

        def compiler(api, *args, unit='', size=0):
            setup.step(unit+':'+api, getattr(rtc, api), *args, size=size)

        compiler('nvrtcVersion', at(major), at(minor))
        assert major.value == 13 and minor.value >= 5
        compiler('nvrtcGetNumSupportedArchs', at(count))
        assert 0 < count.value <= 256
        archs = (I*count.value)()
        compiler('nvrtcGetSupportedArchs', archs)
        assert 75 in archs
        opts = (C.c_char_p*len(FLAGS))(*(x.encode() for x in FLAGS))
        setup.marker('compiler', version=[major.value, minor.value],
                     flags=[x.decode() for x in opts])
        for unit, names in UNITS.items():
            raw = assemble(unit)
            handle, module = P(), P()
            compiler('nvrtcCreateProgram', at(handle), raw, (unit+'.cu').encode(), 0,
                     None, None, unit=unit, size=len(raw))
            compiler('nvrtcCompileProgram', handle, len(opts), opts, unit=unit, size=len(raw))
            n = Z()
            compiler('nvrtcGetCUBINSize', handle, at(n), unit=unit)
            assert 0 < n.value <= 2*MiB
            binary = C.create_string_buffer(n.value)
            compiler('nvrtcGetCUBIN', handle, binary, unit=unit, size=n.value)
            compiler('nvrtcDestroyProgram', at(handle), unit=unit)
            assert binary.raw[:4] == b'\x7fELF'
            setup.marker('native', unit=unit, source=digest(raw), size=n.value, cubin=digest(binary.raw))
            setup.step(unit+':cuModuleLoadData', self.lib.cuModuleLoadData,
                       at(module), binary, size=n.value)
            for k in names:
                fn = P()
                setup.step(unit+':cuModuleGetFunction:'+k, self.lib.cuModuleGetFunction,
                           at(fn), module, k.encode())
                self.fns[k] = fn
        for size in (C.sizeof(Input), 2*MiB, 8*MiB, C.sizeof(Output)):
            free, total = Z(), Z()
            call('cuMemGetInfo_v2', at(free), at(total))
            assert self.budget+size < 12*MiB and free.value-size >= 3800*MiB
            ptr = Q()
            call('cuMemAlloc_v2', at(ptr), Z(size), size=size)
            self.budget += size
            self.buffers.append((ptr, size))
        setup.finish()

    def check(self):
        while True:
            guard = json.loads((self.out/'guard').read_text())
            child_time(CLOCK(), self.hard, age(guard, CLOCK(), time.time(), 0))
            if not (self.out/'pause').exists():
                return
            time.sleep(.1)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(name, rc)

    def paced(self, name, arguments, work):
        self.check()
        start = CLOCK()
        work()
        self.call('cuCtxSynchronize')
        dt = CLOCK()-start
        self.busy += dt
        self.worst = max(self.worst, dt)
        self.operations += 1
        rest = max(.004, dt*12)
        print(json.dumps([time.time(), start, name, arguments, dt, rest]), file=self.log)
        if dt > .080:
            self.overrun = True
            raise TimeoutError('synchronized operation', name, dt)
        stamp(self.out/'worker')
        time.sleep(rest)
        self.rest += rest

    def clear(self, positions):
        for k in positions:
            ptr, size = self.buffers[k]
            self.paced('zero', [k, size],
                       lambda: self.call('cuMemsetD8_v2', ptr, 0, Z(size)))

    def launch(self, key, size, seed=0, joint=0, rnd=0):
        for j in range(0, size, 32768):
            end = min(j+32768, size)
            args = [ptr for ptr, _ in self.buffers]+[W(seed), I(joint), I(rnd), I(j), I(end)]
            params = (P*len(args))(*(C.addressof(v) for v in args))
            block = 128 if key in ('forge', 'catalog', 'expand') else 32
            grid = end-j if key == 'select_live' else (end-j+block-1)//block
            self.paced(key, [seed, joint, rnd, j, end],
                       lambda: self.call('cuLaunchKernel', self.fns[key], grid, 1, 1, block, 1, 1,
                                         0, P(), params, P()))

    def fetch(self, i, kind, offset=0):
        data = kind()
        size = C.sizeof(data)
        ptr, capacity = self.buffers[i]
        assert 0 <= offset <= capacity-size
        self.paced('copy_out', [i, offset, size],
                   lambda: self.call('cuMemcpyDtoH_v2', at(data), Q(ptr.value+offset), Z(size)))
        return data

    def result(self):
        out = self.fetch(3, Output)
        if out.error or sum(out.counters[len(COUNTS):]):
            raise RuntimeError('device invariant or unknown telemetry field', out.error)
        return out

    def index(self, puzzle, evidence=None):
        q = Input()
        q.ns, q.nt, q.limit, q.regs = (len(puzzle.starting_values), len(puzzle.targets),
                                       puzzle.value_limit, puzzle.registers)
        q.start[:q.ns] = puzzle.starting_values
        q.goal[:q.nt] = puzzle.targets
        self.clear([1, 2, 3])
        ptr, size = self.buffers[0]
        self.paced('input', [size], lambda: self.call('cuMemcpyHtoD_v2', ptr, at(q), Z(size)))
        self.launch('forge', Q_RAW)
        self.launch('catalog', H)
        self.result()
        count, signature = self.fetch(1, Q*2, H*36)
        assert 0 < count <= H
        raw = self.fetch(1, C.c_ubyte*(H*36+16))
        if evidence is not None:
            evidence.write(bytes(raw))
        return dict(occupied=count, signature=signature, sha256=digest(bytes(raw)),
                    slots=Q_RAW, probe_bound=6*Q_RAW+7*H)

    def trial(self, seed, joint, mode='normal'):
        self.clear([2, 3])
        self.launch('begin', 64, seed, joint)
        if mode == 'boundary':
            self.launch('boundary', 1, seed, joint)
            return self.result(), None
        if mode in ('plant', 'disjoint', 'width', 'empty'):
            kind = ('plant', 'disjoint', 'width', 'empty').index(mode)
            self.launch('plant', 1, seed, joint, kind)
            tapes = 1
        else:
            assert mode == 'normal'
            for j in range(320):
                self.launch('expand', 2048, seed, joint, j)
                self.launch('select_live', 64, seed, joint, j)
            self.launch('extract', 8, seed, joint)
            tapes = 8
        for j in range(25):
            self.launch('settle', tapes, seed, joint, j)
        self.launch('unroll', tapes, seed, joint)
        self.launch('repack', 2 if mode == 'width' else tapes, seed, joint)
        output = self.result()
        traces = self.fetch(2, C.c_ubyte*(320*64*24), HISTORY)
        return output, bytes(traces)

    def close(self):
        self.log.close()
        if self.ctx.value:
            self.call('cuCtxDestroy_v2', self.ctx)
        if not self.overrun:
            assert self.busy <= self.rest/12+1e-8
