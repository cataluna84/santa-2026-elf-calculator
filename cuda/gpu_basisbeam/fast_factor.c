#include <stdint.h>
#include <stddef.h>

typedef unsigned __int128 u128;
typedef uint64_t u64;

static inline u64 mul_mod(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * (u128)b) % (u128)m);
}

static u64 pow_mod(u64 a, u64 d, u64 m) {
    u64 r = 1ULL;
    a %= m;
    while (d) {
        if (d & 1ULL) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        d >>= 1;
    }
    return r;
}

static int is_prime64(u64 n) {
    if (n < 2ULL) return 0;
    static const u64 small[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (int i = 0; i < 12; i++) {
        if (n == small[i]) return 1;
        if (n % small[i] == 0ULL) return 0;
    }
    u64 d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) { d >>= 1; s++; }
    static const u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (int i = 0; i < 7; i++) {
        u64 a = bases[i] % n;
        if (a == 0ULL) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        int comp = 1;
        for (int r = 1; r < s; r++) {
            x = mul_mod(x, x, n);
            if (x == n - 1ULL) { comp = 0; break; }
        }
        if (comp) return 0;
    }
    return 1;
}

static inline u64 gcd64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}

static u64 pollard_rho(u64 n, int max_iter) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    for (u64 c = 1ULL; c <= 5ULL; c++) {
        u64 x = 2ULL, y = 2ULL, d = 1ULL, q = 1ULL;
        int it = 0;
        while (d == 1ULL && it < max_iter) {
            for (int k = 0; k < 32 && it < max_iter; k++, it++) {
                x = (mul_mod(x, x, n) + c) % n;
                y = (mul_mod(y, y, n) + c) % n;
                y = (mul_mod(y, y, n) + c) % n;
                u64 diff = (x > y) ? (x - y) : (y - x);
                if (diff == 0ULL) { d = n; break; }
                q = mul_mod(q, diff, n);
            }
            if (d == 1ULL) d = gcd64(q, n);
        }
        if (d > 1ULL && d < n) return d;
    }
    return 0ULL; // bail out quickly for hard semiprimes
}

static void factor_rec(u64 n, u64* primes, int* np, int max_p, int rho_lim) {
    if (n <= 1ULL || *np >= max_p) return;
    if (is_prime64(n)) {
        primes[(*np)++] = n;
        return;
    }
    u64 d = pollard_rho(n, rho_lim);
    if (d == 0ULL) return;
    factor_rec(d, primes, np, max_p, rho_lim);
    factor_rec(n / d, primes, np, max_p, rho_lim);
}

// Batch-extract balanced divisor pairs (v, N/v) with lo <= v <= hi for an array of N.
// Returns total number of pairs written into out_idx, out_v, out_q (up to max_out).
int batch_balanced_divisors(
    const u64* nums,
    int n_nums,
    u64 lo,
    u64 hi,
    int rho_lim,
    int max_per_num,
    int max_out,
    int* out_idx,
    u64* out_v,
    u64* out_q
) {
    static const u64 sprimes[] = {
        2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
        101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199
    };
    int total = 0;
    for (int idx = 0; idx < n_nums && total < max_out; idx++) {
        u64 N = nums[idx];
        if (N < 4ULL) continue;
        u64 rem = N;
        u64 pf[64];
        int pe[64];
        int nf = 0;

        for (int i = 0; i < 46; i++) {
            u64 p = sprimes[i];
            if (p * p > rem) break;
            if (rem % p == 0ULL) {
                int e = 0;
                while (rem % p == 0ULL) { rem /= p; e++; }
                pf[nf] = p; pe[nf] = e; nf++;
            }
        }
        if (rem > 1ULL) {
            u64 raw[32];
            int nr = 0;
            factor_rec(rem, raw, &nr, 32, rho_lim);
            // Verify full factorization (check product == rem)
            u64 chk = 1ULL;
            for (int i = 0; i < nr; i++) chk *= raw[i];
            if (chk != rem) continue; // skip hard semiprime cleanly!
            // Sort & group raw primes
            for (int i = 0; i < nr; i++) {
                for (int j = i + 1; j < nr; j++) {
                    if (raw[j] < raw[i]) { u64 t = raw[i]; raw[i] = raw[j]; raw[j] = t; }
                }
            }
            for (int i = 0; i < nr && nf < 64; ) {
                u64 p = raw[i];
                int e = 0;
                while (i < nr && raw[i] == p) { e++; i++; }
                pf[nf] = p; pe[nf] = e; nf++;
            }
        }
        if (nf == 0) continue;

        // Enumerate divisors via bounded DFS (only branches <= hi)
        u64 divs[512];
        int nd = 1;
        divs[0] = 1ULL;
        for (int i = 0; i < nf; i++) {
            u64 p = pf[i];
            int e = pe[i];
            int cur_n = nd;
            u64 pk = 1ULL;
            for (int k = 1; k <= e; k++) {
                if (pk > hi / p) break;
                pk *= p;
                for (int j = 0; j < cur_n && nd < 512; j++) {
                    if (divs[j] <= hi / pk) {
                        divs[nd++] = divs[j] * pk;
                    }
                }
            }
        }

        // Collect valid (v, q) with lo <= v <= hi and q >= v, preferring v closest to sqrt(N) (largest v <= sqrt(N))!
        u64 cand_v[512];
        int nc = 0;
        for (int j = 0; j < nd; j++) {
            u64 v = divs[j];
            if (v >= lo && v <= hi) {
                u64 q = N / v;
                if (q >= v && q >= 2ULL) cand_v[nc++] = v;
            }
        }
        // Partial selection sort: largest v (closest to sqrt(N)) first!
        int take = (nc < max_per_num) ? nc : max_per_num;
        for (int a = 0; a < take && total < max_out; a++) {
            int best = a;
            for (int b = a + 1; b < nc; b++) {
                if (cand_v[b] > cand_v[best]) best = b;
            }
            u64 v = cand_v[best];
            cand_v[best] = cand_v[a];
            out_idx[total] = idx;
            out_v[total] = v;
            out_q[total] = N / v;
            total++;
        }
    }
    return total;
}
