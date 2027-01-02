// AVX2 + BMI2 versions of the AVX-512 operations used by the engine (only included when the target has no AVX-512 F/DQ/BW/VL).
// A 512-bit vector is a pair of 256-bit ones; the intrinsic names are redirected with macros, so the engine source is the same for both.
#pragma once
#include <immintrin.h>
struct Z { __m256i a, b; }; struct ZD { __m256d a, b; }; typedef uint8_t M8;
struct ZC { __m256i a, b; int n; };       // compressed vector: n valid lanes in a, the rest in b
namespace v2 {
#define V2I static inline __attribute__((always_inline))
alignas(32) static const long long LM[16][4] = {{0,0,0,0},{-1,0,0,0},{0,-1,0,0},{-1,-1,0,0},{0,0,-1,0},{-1,0,-1,0},{0,-1,-1,0},{-1,-1,-1,0},{0,0,0,-1},{-1,0,0,-1},{0,-1,0,-1},{-1,-1,0,-1},{0,0,-1,-1},{-1,0,-1,-1},{0,-1,-1,-1},{-1,-1,-1,-1}};
alignas(32) static const int CP[16][8] = {{0,1,2,3,4,5,6,7},{0,1,2,3,4,5,6,7},{2,3,0,1,4,5,6,7},{0,1,2,3,4,5,6,7},{4,5,0,1,2,3,6,7},{0,1,4,5,2,3,6,7},{2,3,4,5,0,1,6,7},{0,1,2,3,4,5,6,7},
    {6,7,0,1,2,3,4,5},{0,1,6,7,2,3,4,5},{2,3,6,7,0,1,4,5},{0,1,2,3,6,7,4,5},{4,5,6,7,0,1,2,3},{0,1,4,5,6,7,2,3},{2,3,4,5,6,7,0,1},{0,1,2,3,4,5,6,7}};
V2I __m256i lm(unsigned k) { return _mm256_load_si256((const __m256i*)LM[k & 15]); }
V2I unsigned mk(__m256i x) { return (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(x)); }
V2I M8 mk2(__m256i x, __m256i y) { return (M8)(mk(x) | mk(y) << 4); }
V2I Z set1_epi64(long long v) { __m256i x = _mm256_set1_epi64x(v); return {x, x}; }
V2I Z setzero_si512() { __m256i x = _mm256_setzero_si256(); return {x, x}; }
V2I ZD set1_pd(double v) { __m256d x = _mm256_set1_pd(v); return {x, x}; }
V2I Z loadu(const void* p) { const __m256i* q = (const __m256i*)p; return {_mm256_loadu_si256(q), _mm256_loadu_si256(q + 1)}; }
V2I Z load(const void* p) { const __m256i* q = (const __m256i*)p; return {_mm256_load_si256(q), _mm256_load_si256(q + 1)}; }
V2I ZD loadu_pd(const double* p) { return {_mm256_loadu_pd(p), _mm256_loadu_pd(p + 4)}; }
V2I void storeu(void* p, Z v) { __m256i* q = (__m256i*)p; _mm256_storeu_si256(q, v.a); _mm256_storeu_si256(q + 1, v.b); }
V2I void storeu(void* p, ZC v) { _mm256_storeu_si256((__m256i*)p, v.a); _mm256_storeu_si256((__m256i*)((long long*)p + v.n), v.b); }
V2I void store(void* p, Z v) { __m256i* q = (__m256i*)p; _mm256_store_si256(q, v.a); _mm256_store_si256(q + 1, v.b); }
#define V2B(name, op) V2I Z name(Z x, Z y) { return {op(x.a, y.a), op(x.b, y.b)}; }
V2B(add_epi64, _mm256_add_epi64) V2B(sub_epi64, _mm256_sub_epi64) V2B(and_si512, _mm256_and_si256) V2B(or_si512, _mm256_or_si256) V2B(xor_si512, _mm256_xor_si256) V2B(andnot_si512, _mm256_andnot_si256)
V2I __m256i mul1(__m256i x, __m256i y) { __m256i c = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(x, 32), y), _mm256_mul_epu32(x, _mm256_srli_epi64(y, 32))); return _mm256_add_epi64(_mm256_mul_epu32(x, y), _mm256_slli_epi64(c, 32)); }
V2B(mullo_epi64, mul1)
V2I __m256i abs1(__m256i x) { __m256i s = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x); return _mm256_sub_epi64(_mm256_xor_si256(x, s), s); }
V2I Z abs_epi64(Z x) { return {abs1(x.a), abs1(x.b)}; }
V2I Z srli_epi64(Z x, int n) { __m128i c = _mm_cvtsi32_si128(n); return {_mm256_srl_epi64(x.a, c), _mm256_srl_epi64(x.b, c)}; }
// comparisons (signed, as in the source)
V2I M8 lt(Z x, Z y) { return mk2(_mm256_cmpgt_epi64(y.a, x.a), _mm256_cmpgt_epi64(y.b, x.b)); }
V2I M8 eq(Z x, Z y) { return mk2(_mm256_cmpeq_epi64(x.a, y.a), _mm256_cmpeq_epi64(x.b, y.b)); }
V2I M8 testn(Z x, Z y) { __m256i o = _mm256_setzero_si256(); return mk2(_mm256_cmpeq_epi64(_mm256_and_si256(x.a, y.a), o), _mm256_cmpeq_epi64(_mm256_and_si256(x.b, y.b), o)); }
V2I M8 test(Z x, Z y) { return (M8)~testn(x, y); }
V2I Z mask_mov(Z s, M8 k, Z x) { return {_mm256_blendv_epi8(s.a, x.a, lm(k)), _mm256_blendv_epi8(s.b, x.b, lm(k >> 4))}; }
V2I ZD mask_mov_pd(ZD s, M8 k, ZD x) { return {_mm256_blendv_pd(s.a, x.a, _mm256_castsi256_pd(lm(k))), _mm256_blendv_pd(s.b, x.b, _mm256_castsi256_pd(lm(k >> 4)))}; }
V2I ZC compress(M8 k, Z x) { return {_mm256_permutevar8x32_epi32(x.a, _mm256_load_si256((const __m256i*)CP[k & 15])), _mm256_permutevar8x32_epi32(x.b, _mm256_load_si256((const __m256i*)CP[k >> 4])), __builtin_popcount(k & 15)}; }
V2I Z maskz_set1(M8 k, long long v) { __m256i x = _mm256_set1_epi64x(v); return {_mm256_and_si256(x, lm(k)), _mm256_and_si256(x, lm(k >> 4))}; }
// doubles
V2I ZD mul_pd(ZD x, ZD y) { return {_mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b)}; }
V2I ZD sub_pd(ZD x, ZD y) { return {_mm256_sub_pd(x.a, y.a), _mm256_sub_pd(x.b, y.b)}; }
V2I ZD div_pd(ZD x, ZD y) { return {_mm256_div_pd(x.a, y.a), _mm256_div_pd(x.b, y.b)}; }
V2I ZD abs_pd(ZD x) { __m256d s = _mm256_set1_pd(-0.0); return {_mm256_andnot_pd(s, x.a), _mm256_andnot_pd(s, x.b)}; }
V2I ZD round_pd(ZD x) { return {_mm256_round_pd(x.a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _mm256_round_pd(x.b, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)}; }
V2I M8 le_pd(ZD x, ZD y) { return (M8)(_mm256_movemask_pd(_mm256_cmp_pd(x.a, y.a, _CMP_LE_OQ)) | _mm256_movemask_pd(_mm256_cmp_pd(x.b, y.b, _CMP_LE_OQ)) << 4); }
V2I __m256d i2d(__m256i v) {      // signed 64-bit integer -> double, correctly rounded
    __m256i h = _mm256_blend_epi16(_mm256_srai_epi32(v, 16), _mm256_setzero_si256(), 0x33); h = _mm256_add_epi64(h, _mm256_castpd_si256(_mm256_set1_pd(442721857769029238784.)));      // 3 * 2^67
    __m256i l = _mm256_blend_epi16(v, _mm256_castpd_si256(_mm256_set1_pd(0x1p52)), 0x88);
    return _mm256_add_pd(_mm256_sub_pd(_mm256_castsi256_pd(h), _mm256_set1_pd(442726361368656609280.)), _mm256_castsi256_pd(l));      // 3 * 2^67 + 2^52
}
V2I ZD cvtepi64_pd(Z x) { return {i2d(x.a), i2d(x.b)}; }
V2I __m256i d2i(__m256d x) {      // integral double, |x| < 2^62 -> int64
    const __m256d m = _mm256_set1_pd(0x1.8p52); __m256d h = _mm256_floor_pd(_mm256_mul_pd(x, _mm256_set1_pd(0x1p-32))), l = _mm256_sub_pd(x, _mm256_mul_pd(h, _mm256_set1_pd(0x1p32)));
    auto c = [&](__m256d y) { return _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(y, m)), _mm256_castpd_si256(m)); };
    return _mm256_add_epi64(_mm256_slli_epi64(c(h), 32), c(l));
}
V2I Z cvttpd(ZD x) { return {d2i(_mm256_round_pd(x.a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)), d2i(_mm256_round_pd(x.b, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC))}; }
V2I Z cvtpd(ZD x) { ZD r = round_pd(x); return {d2i(r.a), d2i(r.b)}; }
// bit (a << 2 | b << 1 | c) of IMM; only the tables used by the engine
template <int IMM> V2I __m256i t1(__m256i a, __m256i b, __m256i c) {
    static_assert(IMM == 0xF8 || IMM == 0xF4 || IMM == 0xF5 || IMM == 0x08, "ternary table");
    if constexpr (IMM == 0xF8) return _mm256_or_si256(a, _mm256_and_si256(b, c));                     // a | (b & c)
    else if constexpr (IMM == 0xF4) return _mm256_or_si256(a, _mm256_andnot_si256(c, b));             // a | (b & ~c)
    else if constexpr (IMM == 0xF5) return _mm256_or_si256(a, _mm256_xor_si256(c, _mm256_set1_epi64x(-1)));      // a | ~c
    else return _mm256_andnot_si256(a, _mm256_and_si256(b, c));                                         // ~a & b & c
}
template <int IMM> V2I Z tern(Z a, Z b, Z c) { return {t1<IMM>(a.a, b.a, c.a), t1<IMM>(a.b, b.b, c.b)}; }
}
#define _mm512_set1_epi64 v2::set1_epi64
#define _mm512_setzero_si512 v2::setzero_si512
#define _mm512_set1_pd v2::set1_pd
#define _mm512_loadu_si512 v2::loadu
#define _mm512_load_si512 v2::load
#define _mm512_loadu_pd v2::loadu_pd
#define _mm512_load_pd v2::loadu_pd
#define _mm512_storeu_si512 v2::storeu
#define _mm512_store_si512 v2::store
#define _mm512_add_epi64 v2::add_epi64
#define _mm512_sub_epi64 v2::sub_epi64
#define _mm512_and_si512 v2::and_si512
#define _mm512_or_si512 v2::or_si512
#define _mm512_xor_si512 v2::xor_si512
#define _mm512_andnot_si512 v2::andnot_si512
#define _mm512_mullo_epi64 v2::mullo_epi64
#define _mm512_abs_epi64 v2::abs_epi64
#define _mm512_srli_epi64 v2::srli_epi64
#define _mm512_cmplt_epi64_mask(x, y) v2::lt(x, y)
#define _mm512_mask_cmplt_epi64_mask(k, x, y) ((M8)((k) & v2::lt(x, y)))
#define _mm512_mask_cmpgt_epi64_mask(k, x, y) ((M8)((k) & v2::lt(y, x)))
#define _mm512_mask_cmple_epi64_mask(k, x, y) ((M8)((k) & ~v2::lt(y, x)))
#define _mm512_mask_cmpge_epi64_mask(k, x, y) ((M8)((k) & ~v2::lt(x, y)))
#define _mm512_mask_cmpeq_epi64_mask(k, x, y) ((M8)((k) & v2::eq(x, y)))
#define _mm512_mask_cmpneq_epi64_mask(k, x, y) ((M8)((k) & ~v2::eq(x, y)))
#define _mm512_test_epi64_mask v2::test
#define _mm512_testn_epi64_mask v2::testn
#define _mm512_mask_mov_epi64 v2::mask_mov
#define _mm512_mask_mov_pd v2::mask_mov_pd
#define _mm512_mask_mul_pd(s, k, x, y) v2::mask_mov_pd(s, k, v2::mul_pd(x, y))
#define _mm512_maskz_compress_epi64 v2::compress
#define _mm512_maskz_set1_epi64 v2::maskz_set1
#define _mm512_mul_pd v2::mul_pd
#define _mm512_sub_pd v2::sub_pd
#define _mm512_div_pd v2::div_pd
#define _mm512_abs_pd v2::abs_pd
#define _mm512_cvtepi64_pd v2::cvtepi64_pd
#define _mm512_cvttpd_epi64 v2::cvttpd
#define _mm512_cvtpd_epi64 v2::cvtpd
#undef _mm512_roundscale_pd
#define _mm512_roundscale_pd(x, m) v2::round_pd(x)
#undef _mm512_mask_cmp_pd_mask
#define _mm512_mask_cmp_pd_mask(k, x, y, op) ((M8)((k) & v2::le_pd(x, y)))
#undef _mm512_ternarylogic_epi64
#define _mm512_ternarylogic_epi64(x, y, z, imm) v2::tern<imm>(x, y, z)
// ---- filter operations (see simd.h)
static inline __m256i hi8(Z H) {      // high halves of |h|, lanes in order
    H = v2::abs_epi64(H); return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(H.a), _mm256_castsi256_ps(H.b), 0xDD)), 0xD8);
}
static inline __m256i fltBits(__m256i a, int fw) {
    const __m256i o = _mm256_set1_epi32(1), m = _mm256_set1_epi32(31);
    return _mm256_or_si256(_mm256_sllv_epi32(o, _mm256_and_si256(_mm256_srl_epi32(a, _mm_cvtsi32_si128(26 - fw)), m)), _mm256_sllv_epi32(o, _mm256_and_si256(_mm256_srl_epi32(a, _mm_cvtsi32_si128(21 - fw)), m)));
}
static inline unsigned flt8(const u32* f, int fw, Z H) {
    __m256i a = hi8(H), b = fltBits(a, fw), w = _mm256_i32gather_epi32((const int*)f, _mm256_srl_epi32(a, _mm_cvtsi32_si128(31 - fw)), 4);
    return (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(w, b), b)));
}
static inline unsigned flt16(const u32* f, int fw, Z H1, Z H2) { return flt8(f, fw, H1) | flt8(f, fw, H2) << 8; }
static inline void fltSet16(u32* f, int fw, Z H1, Z H2, int n) {
    alignas(32) u32 ix[16], bt[16];
    for (int q = 0; q < 2; q++) { __m256i a = hi8(q ? H2 : H1); _mm256_store_si256((__m256i*)(ix + 8 * q), _mm256_srl_epi32(a, _mm_cvtsi32_si128(31 - fw))); _mm256_store_si256((__m256i*)(bt + 8 * q), fltBits(a, fw)); }
    for (int l = 0; l < n; l++) f[ix[l]] |= bt[l];
}
