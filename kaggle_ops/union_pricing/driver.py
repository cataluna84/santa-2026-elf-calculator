import ctypes as C
import json
import mmap
import os
import socket
import time
import uuid

import bounds
from diagnostics import SIZE, mark
from policy import (CAT_BYTES, CLOCK, FLAGS, HARD, LIMITS, MIN_REST, MODEL, OUTPUT_BYTES,
                    PACE, PAGE, READY, STATE_BYTES, UNITS, Setup, assemble, canonical, digest,
                    heartbeat, wait_guard, dispatch_ready)

Q, I, W, P, Z = C.c_uint64, C.c_int32, C.c_uint32, C.c_void_p, C.c_size_t
at = C.byref
MiB = 1 << 20


class Input(C.Structure):
    _fields_ = [('limit', Q), ('starts', Q*48), ('targets', Q*64),
                ('ns', I), ('nt', I), ('regs', I), ('n', I), ('code', W*384)]


assert C.sizeof(Input) == 2456

class Driver:
    def __init__(self, out, hard, probing):
        self.probing = probing
        self.tx = self.rx = self.beat = 0
        self.out, self.hard = out, hard
        self.ctx = P()
        self.fns = {}
        self.buffers = []
        self.budget = self.busy = self.rest = self.worst = 0.
        self.link = socket.socket(fileno=int(os.environ['SANTA_LINK']))
        self.trace = None
        if probing:
            fd = int(os.environ['SANTA_TIMING_FD'])
            self.trace = mmap.mmap(fd, SIZE)
            os.close(fd)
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
        assert bus.value.upper() == os.environ['SANTA_EXPECTED_PCI'][4:].upper().encode()
        assert name.value == MODEL.encode()
        assert mask == 'GPU-'+str(uuid.UUID(bytes=uid.raw))
        major, minor = I(), I()
        call('cuDeviceGetAttribute', at(major), 75, device)
        call('cuDeviceGetAttribute', at(minor), 76, device)
        assert (major.value, minor.value) == (7, 5)
        setup.marker('identity', model=name.value.decode(), capability=75)
        call('cuCtxCreate_v2', at(self.ctx), 4, device)
        rtc = setup.step('load_nvrtc', C.CDLL, os.environ['SANTA_NVRTC'],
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
        for size in (C.sizeof(Input), STATE_BYTES, CAT_BYTES, OUTPUT_BYTES):
            free, total = Z(), Z()
            call('cuMemGetInfo_v2', at(free), at(total))
            assert self.budget+size < 12*MiB and free.value-size >= 3800*MiB
            ptr = Q()
            call('cuMemAlloc_v2', at(ptr), Z(size), size=size)
            self.budget += size
            self.buffers.append((ptr, size))
        setup.finish()

    def check(self):
        wait_guard(self.out, self.hard)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(name, rc)

    def paced(self, name, args, call):
        self.check()
        bounds.check('worker', int(HARD*10**9))
        serial = self.operations+1
        t = CLOCK()
        wall = time.time()
        if self.probing:
            mark(self.trace, serial, 0, t, wall)
        self.link.sendall(canonical([serial, t, wall, name, args]))
        if self.probing:
            mark(self.trace, serial, 1, CLOCK(), time.time())
        if self.probing:
            dispatch_ready(self.out, self.hard, dict(mono=t, wall=wall))
        call()
        if self.probing:
            mark(self.trace, serial, 2, CLOCK(), time.time())
        bounds.check('worker')
        self.call('cuCtxSynchronize')
        end = CLOCK()
        end_wall = time.time()
        if self.probing:
            mark(self.trace, serial, 3, end, end_wall)
        self.link.sendall(canonical([-serial, end, end_wall]))
        dt = end-t
        self.busy += dt
        self.worst = max(self.worst, dt)
        self.operations = serial
        rest = max(MIN_REST, PACE*dt)
        if dt > HARD or (self.probing and dt > READY):
            self.overrun = True
            print(json.dumps(dict(overrun=name, serial=serial, start=t, sync_s=dt)), file=self.log)
            raise TimeoutError('synchronized operation', name, dt)
        if end-self.beat > .20:
            heartbeat(self.out/'worker', 12)
            self.beat = end
        start_rest = CLOCK()
        bounds.check('worker', int(rest*10**9))
        time.sleep(rest)
        bounds.check('worker')
        resumed = CLOCK()
        actual = resumed-start_rest
        assert actual >= rest
        self.rest += actual
        print(json.dumps(dict(serial=serial, epoch=time.time(), start=t, name=name, args=args,
                              sync_s=dt, end=end, requested_s=rest, rest_start=start_rest,
                              resumed=resumed, rest_s=actual,
                              interval_s=None if serial==1 else t-self.last_start)), file=self.log)
        self.last_start = t

    def clear(self, *ids):
        for i in ids:
            ptr, size = self.buffers[i]
            for start in range(0, size, PAGE):
                n = min(PAGE, size-start)
                self.paced('memset', [i, start, n],
                           lambda: self.call('cuMemsetD8_v2', Q(ptr.value+start), 255 if i==2 else 0, Z(n)))

    def put(self, data):
        ptr, size = self.buffers[0]
        assert C.sizeof(data) == size <= PAGE
        self.paced('input', [size], lambda: self.call('cuMemcpyHtoD_v2', ptr, at(data), Z(size)))
        self.tx += size

    def get(self, i=3):
        ptr, size = self.buffers[i]
        dest = C.create_string_buffer(size)
        for start in range(0, size, PAGE):
            n = min(PAGE, size-start)
            self.paced('fetch', [i, start, n],
                       lambda: self.call('cuMemcpyDtoH_v2', at(dest, start), Q(ptr.value+start), Z(n)))
        self.rx += size
        return dest.raw

    def read(self, expected=0):
        block = self.get()
        a = memoryview(block).cast('I')
        if a[0] != expected:
            raise RuntimeError('device invariant', a[0], expected)
        return a

    def launch(self, name, n=1, phase=0, seed=0, packet=0, *, offset=0):
        assert 0 <= offset < offset+n <= 1048576
        page = LIMITS[name]
        for lo in range(offset, offset+n, page):
            hi = min(offset+n, lo+page)
            args = [p for p, _ in self.buffers]+[W(seed), I(packet), I(phase), I(lo), I(hi)]
            params = (P*len(args))(*(C.addressof(x) for x in args))
            block = 128
            grid = (hi-lo+block-1)//block
            self.paced(name, [seed, packet, phase, lo, hi],
                       lambda: self.call('cuLaunchKernel', self.fns[name], grid, 1, 1,
                                         block, 1, 1, 0, P(), params, P()))

    def close(self):
        self.log.close()
        self.link.close()
        if self.trace is not None:
            self.trace.close()
        if self.ctx.value:
            self.call('cuCtxDestroy_v2', self.ctx)
        if not self.overrun:
            assert self.busy <= self.rest/PACE+1e-8
