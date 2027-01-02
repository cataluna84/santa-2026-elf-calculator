// Common utilities for the value-set engine.
#pragma once
#include <bits/stdc++.h>
using namespace std;
typedef unsigned long long u64;
typedef long long ll;
typedef unsigned __int128 u128;
typedef unsigned int u32;

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 88172645463325252ULL) : s(seed ? seed : 1) {}
    inline u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    inline u64 operator()(u64 n) { return (u64)(((u128)next() * n) >> 64); }
    inline double u() { return (next() >> 11) * 0x1.0p-53; }
};

static inline u64 mix64(u64 x) {
    x ^= x >> 31; x *= 0x7fb5d329728ea185ULL; x ^= x >> 27; x *= 0x81dadef4bc2dd44dULL; x ^= x >> 33; return x;
}
static inline double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#include "clock_inc.h"
struct Puzzle { string id; vector<u64> start, targets; u64 L = 0; };
struct Ins { char op; int a, b, d; };

// exact validator: returns program length if valid, else -1
static int validateProg(const Puzzle& P, const vector<Ins>& prog, string* why = nullptr) {
    if (prog.size() > 4096) { if (why) *why = "long"; return -1; }
    u64 R[48]; bool def[48] = {};
    for (size_t i = 0; i < P.start.size() && i < 48; i++) { R[i] = P.start[i]; def[i] = true; }
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (u64 s : P.start) need.erase(s);
    for (size_t k = 0; k < prog.size(); k++) {
        const Ins& I = prog[k];
        if (I.a < 0 || I.a >= 48 || I.b < 0 || I.b >= 48 || I.d < 0 || I.d >= 48) { if (why) *why = "reg"; return -1; }
        if (!def[I.a] || !def[I.b]) { if (why) *why = "undef"; return -1; }
        u64 x = R[I.a], y = R[I.b], v;
        if (I.op == '+') { u128 s = (u128)x + y; if (s > P.L) { if (why) *why = "range+"; return -1; } v = (u64)s; }
        else if (I.op == '-') { if (x <= y) { if (why) *why = "neg"; return -1; } v = x - y; }
        else if (I.op == '*') { u128 s = (u128)x * y; if (s > P.L) { if (why) *why = "range*"; return -1; } v = (u64)s; }
        else if (I.op == '/') { if (y == 0 || x % y) { if (why) *why = "div"; return -1; } v = x / y; }
        else { if (why) *why = "op"; return -1; }
        if (v == 0 || v > P.L) { if (why) *why = "range"; return -1; }
        R[I.d] = v; def[I.d] = true; need.erase(v);
    }
    if (!need.empty()) { if (why) *why = "missing"; return -1; }
    return (int)prog.size();
}

// open-addressing u64 set (no deletion; 0 not storable)
struct U64Set {
    vector<u64> t; u64 mask = 0; vector<uint32_t> used;
    void init(int bits) { if (t.size() != (1ULL << bits)) { t.assign(1ULL << bits, 0); used.clear(); } else clear(); mask = (1ULL << bits) - 1; }
    void clear() { for (uint32_t i : used) t[i] = 0; used.clear(); }
    size_t size() const { return used.size(); }
    inline bool insert(u64 v) {
        size_t i = mix64(v) & mask;
        while (t[i]) { if (t[i] == v) return false; i = (i + 1) & mask; }
        t[i] = v; used.push_back((uint32_t)i); return true;
    }
    inline bool has(u64 v) const {
        size_t i = mix64(v) & mask;
        while (t[i]) { if (t[i] == v) return true; i = (i + 1) & mask; }
        return false;
    }
};

// all w such that y = w op d or y = d op w for some op (callback f(w, code)); code identifies the form
// codes: 0 y=w+d (w=y-d) ; 1 y=d-w (w=d-y) ; 2 y=w-d (w=y+d) ; 3 y=w*d (w=y/d) ; 4 y=d/w (w=d/y) ; 5 y=w/d (w=y*d)
template <class F> static inline void invOps(u64 y, u64 d, u64 L, F f) {
    if (y > d) f(y - d, 0); else if (d > y) f(d - y, 1);
    if (y <= L - d) f(y + d, 2);
    if (d > 1) {
        if (y % d == 0 && y / d > 1) f(y / d, 3);
        if (d > y && d % y == 0) f(d / y, 4);
        if (y <= L / d) f(y * d, 5);
    }
}
// all results of a op b (a,b unordered) within [1,L]; f(result)
template <class F> static inline void fwdOps(u64 a, u64 b, u64 L, F f) {
    if (a <= L - b) f(a + b);
    if (a > b) f(a - b); else if (b > a) f(b - a);
    if (a > 1 && b > 1) {
        if (a <= L / b) f(a * b);
        if (a > b) { if (a % b == 0) f(a / b); } else if (b > a) { if (b % a == 0) f(b / a); }
    }
}
// find op such that a op b == v; returns op char or 0
static inline char opFor(u64 a, u64 b, u64 v, u64 L) {
    if (a <= L - b && a + b == v) return '+';
    if (a > b && a - b == v) return '-';
    if (b > 1 && a <= L / b && a * b == v) return '*';
    if (b > 0 && a % b == 0 && a / b == v) return '/';
    return 0;
}

static vector<u64> parseList(const string& s) {
    vector<u64> r; u64 cur = 0; bool in = false;
    for (char c : s) { if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; } else { if (in) r.push_back(cur); cur = 0; in = false; } }
    if (in) r.push_back(cur);
    return r;
}
