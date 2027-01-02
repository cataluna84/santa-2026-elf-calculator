#pragma once
// thread CPU clock: fair comparisons on a full machine (--cpu 1); default is wall time
#include <x86intrin.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef small
#undef near
#undef far
static double tscHz() { static double hz = [] { double a = nowSec(); u64 c = __rdtsc(); while (nowSec() - a < 0.2); return (__rdtsc() - c) / (nowSec() - a); }(); return hz; }
static inline double cpuSec() { ULONG64 c; QueryThreadCycleTime(GetCurrentThread(), &c); return c / tscHz(); }
#else
#include <time.h>
static double tscHz() { return 1; }
static inline double cpuSec() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#endif
static bool gCpuClk = false;
static inline double clk() { return gCpuClk ? cpuSec() : nowSec(); }
