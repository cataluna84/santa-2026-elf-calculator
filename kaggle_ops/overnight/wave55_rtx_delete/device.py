from ctypes import (CDLL, c_void_p, c_int, c_uint, c_ulonglong, c_size_t, byref,
                    addressof, create_string_buffer, sizeof)
from pathlib import Path
from time import perf_counter, time, sleep
import json
from supervise import emit, BASE

U, Q = c_uint, c_ulonglong
PTR = c_void_p
BYTES = 1 << 20


class Device:
    def __init__(self, out, deadline):
        self.out, self.deadline = out, deadline
        self.busy = self.calls = self.worst = self.idle = self.used = 0
        self.bufs = []
        self.file = (out / 'kernel.jsonl').open('x', buffering=1)
        self.lib = CDLL('libcuda.so.1')
        self.safe()
        self.call('cuInit', 0)
        card = c_int()
        self.call('cuDeviceGet', byref(card), 0)
        self.ctx = PTR()
        self.call('cuCtxCreate_v2', byref(self.ctx), 4, card)
        self.module = PTR()
        source = (BASE / 'delete.ptx').read_bytes()
        err = create_string_buffer(4096)
        opts = (c_int * 2)(5, 6)
        params = (PTR * 2)(addressof(err), 4096)
        try:
            self.call('cuModuleLoadDataEx', byref(self.module), source, 2, opts, params)
        except Exception:
            print(err.value.decode(errors='replace'), flush=True)
            raise
        self.fn = PTR()
        self.call('cuModuleGetFunction', byref(self.fn), self.module, b'delete')
        self.report('context')

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc != 0:
            raise RuntimeError(f'{name}: {rc}')

    def report(self, state):
        emit(state, kernels=self.calls, kernel_wall=self.busy, worst_ms=self.worst * 1000,
             slept=self.idle, allocated=self.used)

    def safe(self):
        while True:
            if time() + 4 >= self.deadline:
                raise RuntimeError('Worker deadline')
            beat = self.out / 'heartbeat'
            if not beat.exists():
                sleep(0.1)
                continue
            if time() - beat.stat().st_mtime > 4:
                raise RuntimeError('Lost watchdog')
            if not (self.out / 'pause').exists():
                return
            sleep(0.3)

    def alloc(self, total):
        self.safe()
        free, size = c_size_t(), c_size_t()
        self.call('cuMemGetInfo_v2', byref(free), byref(size))
        if total + self.used > 1500 * BYTES or free.value - total < 3300 * BYTES:
            raise RuntimeError('Insufficient VRAM')
        p = Q()
        self.call('cuMemAlloc_v2', byref(p), c_size_t(total))
        self.bufs.append(p)
        self.used += total
        return p.value

    def reset(self):
        for ptr in self.bufs:
            self.call('cuMemFree_v2', ptr)
        self.bufs.clear()
        self.used = 0

    def close(self):
        self.call('cuCtxDestroy_v2', self.ctx)
        self.report('released')
        self.file.close()

    def put(self, dest, kind, items):
        buf = (kind * len(items))(*items)
        self.call('cuMemcpyHtoD_v2', Q(dest), buf, c_size_t(len(items) * sizeof(kind)))

    def read(self, addr, kind, cnt):
        arr = (kind * cnt)()
        self.call('cuMemcpyDtoH_v2', arr, Q(addr), c_size_t(cnt * sizeof(kind)))
        return list(arr)

    def zero(self, addr, size):
        for offset in range(0, size, 16 * BYTES):
            self.safe()
            start = perf_counter()
            self.call('cuMemsetD8_v2', Q(addr + offset), 0, c_size_t(min(size - offset, 16 * BYTES)))
            self.call('cuCtxSynchronize')
            sleep(max(0.003, 7 * (perf_counter() - start)))

    def launch(self, ptrs, args, mode, base, width, row=0, rows=1, fn=None):
        self.safe()
        assert width <= 4194304 and rows * width <= 4194304
        data = [Q(x) for x in ptrs] + [U(x) for x in (*args, mode, base, width, row)]
        pp = (PTR * len(data))(*(addressof(x) for x in data))
        start = perf_counter()
        self.call('cuLaunchKernel', fn or self.fn, (width + 255) // 256, rows, 1, 256, 1, 1,
                  0, PTR(), pp, PTR())
        self.call('cuCtxSynchronize')
        took = perf_counter() - start
        self.calls += 1
        self.busy += took
        self.worst = max(self.worst, took)
        idle = max(0.004, took * (9 if self.calls < 60 else 5))
        print(json.dumps([round(time(), 4), mode, base, width, row, rows,
                          round(took, 7), round(idle, 7)]), file=self.file)
        if took > 0.080:
            raise RuntimeError(f'Slow batch: {took:.4f}s')
        sleep(idle)
        self.idle += idle
        return took
