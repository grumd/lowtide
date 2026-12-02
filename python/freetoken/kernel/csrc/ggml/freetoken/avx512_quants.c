// FreeToken: AVX-512 VNNI vec_dot and AVX-512 BF16 row dequantizers for GGUF CPU MoE.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "avx512_quants.h"

#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu/simd-mappings.h"
#include "ggml-cpu/ggml-cpu-impl.h"

#include <immintrin.h>
#include <string.h>

#if defined(FT_HAS_AVX512_VNNI_QUANTS) || defined(FT_HAS_AVX512_BF16_DEQUANT)

static inline __m512i unpack_q2_0_64(const uint8_t * qs) {
    __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) qs));
    v = _mm512_or_si512(v, _mm512_slli_epi32(v, 12));
    v = _mm512_or_si512(v, _mm512_slli_epi32(v, 6));
    return _mm512_and_si512(v, _mm512_set1_epi32(0x03030303));
}

static inline void ft_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

#endif

#ifdef FT_HAS_AVX512_VNNI_QUANTS

void ft_vec_dot_q2_0_q8_0_avx512(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx,
                                 const void * GGML_RESTRICT vy, size_t by, int nrc) {
    (void) bs;
    (void) bx;
    (void) by;
    (void) nrc;
    const block_q2_0 * GGML_RESTRICT x = (const block_q2_0 *) vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *) vy;
    const int nb = n / QK2_0;

    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        // Block i
        {
            const __m512i qv = unpack_q2_0_64(x[i].qs);
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * i + 0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * i + 1].qs);
            const __m512i yv = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            const __m512i dot = _mm512_dpbusd_epi32(zero, qv, yv);
            const __m512i ysum = _mm512_dpbusd_epi32(zero, ones, yv);
            const __m512 diff = _mm512_cvtepi32_ps(_mm512_sub_epi32(dot, ysum));
            const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
            const __m256 d0 = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[2 * i + 0].d));
            const __m256 d1 = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[2 * i + 1].d));
            const __m512 dv = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
            acc0 = _mm512_fmadd_ps(dv, diff, acc0);
        }
        // Block i + 1
        {
            const __m512i qv = unpack_q2_0_64(x[i + 1].qs);
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * i + 2].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * i + 3].qs);
            const __m512i yv = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            const __m512i dot = _mm512_dpbusd_epi32(zero, qv, yv);
            const __m512i ysum = _mm512_dpbusd_epi32(zero, ones, yv);
            const __m512 diff = _mm512_cvtepi32_ps(_mm512_sub_epi32(dot, ysum));
            const float dx = GGML_CPU_FP16_TO_FP32(x[i + 1].d);
            const __m256 d0 = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[2 * i + 2].d));
            const __m256 d1 = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[2 * i + 3].d));
            const __m512 dv = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
            acc1 = _mm512_fmadd_ps(dv, diff, acc1);
        }
    }
    if (i < nb) {
        const __m512i qv = unpack_q2_0_64(x[i].qs);
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * i + 0].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * i + 1].qs);
        const __m512i yv = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
        const __m512i dot = _mm512_dpbusd_epi32(zero, qv, yv);
        const __m512i ysum = _mm512_dpbusd_epi32(zero, ones, yv);
        const __m512 diff = _mm512_cvtepi32_ps(_mm512_sub_epi32(dot, ysum));
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m256 d0 = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[2 * i + 0].d));
        const __m256 d1 = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[2 * i + 1].d));
        const __m512 dv = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
        acc0 = _mm512_fmadd_ps(dv, diff, acc0);
    }

    *s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

void ft_vec_dot_iq2_xxs_q8_K_avx512(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx,
                                    const void * GGML_RESTRICT vy, size_t by, int nrc) {
    (void) bs;
    (void) bx;
    (void) by;
    (void) nrc;
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const int nb = n / QK_K;

    const __m512i zero = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint32_t * q32 = (const uint32_t *) x[i].qs;
        __m512i bsum = zero;

        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t a0 = q32[4 * pair + 0];
            const uint32_t s0 = q32[4 * pair + 1];
            const uint32_t a1 = q32[4 * pair + 2];
            const uint32_t s1 = q32[4 * pair + 3];

            const __m512i gv = _mm512_set_epi64(
                (long long) iq2xxs_grid[(a1 >> 24) & 0xFF], (long long) iq2xxs_grid[(a1 >> 16) & 0xFF],
                (long long) iq2xxs_grid[(a1 >>  8) & 0xFF], (long long) iq2xxs_grid[(a1 >>  0) & 0xFF],
                (long long) iq2xxs_grid[(a0 >> 24) & 0xFF], (long long) iq2xxs_grid[(a0 >> 16) & 0xFF],
                (long long) iq2xxs_grid[(a0 >>  8) & 0xFF], (long long) iq2xxs_grid[(a0 >>  0) & 0xFF]);

            const uint32_t sm0 =
                (uint32_t) ksigns_iq2xs[(s0 >>  0) & 127] |
                ((uint32_t) ksigns_iq2xs[(s0 >>  7) & 127] << 8) |
                ((uint32_t) ksigns_iq2xs[(s0 >> 14) & 127] << 16) |
                ((uint32_t) ksigns_iq2xs[(s0 >> 21) & 127] << 24);
            const uint32_t sm1 =
                (uint32_t) ksigns_iq2xs[(s1 >>  0) & 127] |
                ((uint32_t) ksigns_iq2xs[(s1 >>  7) & 127] << 8) |
                ((uint32_t) ksigns_iq2xs[(s1 >> 14) & 127] << 16) |
                ((uint32_t) ksigns_iq2xs[(s1 >> 21) & 127] << 24);
            const __mmask64 sm = (__mmask64) sm0 | ((__mmask64) sm1 << 32);

            const __m512i yv = _mm512_loadu_si512((const __m512i *) (y[i].qs + 64 * pair));
            const __m512i ys = _mm512_mask_sub_epi8(yv, sm, zero, yv);
            const __m512i dot = _mm512_dpbusd_epi32(zero, gv, ys);
            const __m256i ls0 = _mm256_set1_epi32((int) (2u * (s0 >> 28) + 1u));
            const __m256i ls1 = _mm256_set1_epi32((int) (2u * (s1 >> 28) + 1u));
            const __m512i lsv = _mm512_inserti64x4(_mm512_castsi256_si512(ls0), ls1, 1);
            bsum = _mm512_add_epi32(bsum, _mm512_mullo_epi32(dot, lsv));
        }

        acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(bsum), acc);
    }

    *s = 0.125f * _mm512_reduce_add_ps(acc);
}

#endif  // FT_HAS_AVX512_VNNI_QUANTS

#ifdef FT_HAS_AVX512_BF16_DEQUANT

static inline uint16_t ft_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void ft_dequant_q2_0_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_q2_0 * GGML_RESTRICT x = (const block_q2_0 *) vx;
    const int64_t nb = k / QK2_0;

    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint16_t b0 = ft_f32_to_bf16(-d);
        const uint16_t b1 = 0;
        const uint16_t b2 = ft_f32_to_bf16(d);
        const uint16_t b3 = ft_f32_to_bf16(2.0f * d);
        const __m512i lut = _mm512_set_epi16(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (short) b3, (short) b2, (short) b1, (short) b0);

        const __m512i q64 = unpack_q2_0_64(x[i].qs);
        const __m512i lo16 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(q64));
        const __m512i hi16 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(q64, 1));
        _mm512_storeu_si512((__m512i *) (y + i * QK2_0 +  0), _mm512_permutexvar_epi16(lo16, lut));
        _mm512_storeu_si512((__m512i *) (y + i * QK2_0 + 32), _mm512_permutexvar_epi16(hi16, lut));
    }
}

void ft_dequant_iq2_xxs_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *) vx;
    const int64_t nb = k / QK_K;
    const __m512i sign_bit = _mm512_set1_epi16((short) 0x8000);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * 0.25f;
        const uint32_t * q32 = (const uint32_t *) x[i].qs;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const uint32_t a0 = q32[2 * ib32 + 0];
            const uint32_t s0 = q32[2 * ib32 + 1];
            const __m512 db = _mm512_set1_ps(d * (0.5f + (float) (s0 >> 28)));

            const __m128i g0 = _mm_set_epi64x((long long) iq2xxs_grid[(a0 >> 8) & 0xFF], (long long) iq2xxs_grid[(a0 >> 0) & 0xFF]);
            const __m128i g1 = _mm_set_epi64x((long long) iq2xxs_grid[(a0 >> 24) & 0xFF], (long long) iq2xxs_grid[(a0 >> 16) & 0xFF]);

            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g0)), db);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g1)), db);

            const __m512i bf = (__m512i) _mm512_cvtne2ps_pbh(f1, f0);
            const __mmask32 sm = (__mmask32) (
                (uint32_t) ksigns_iq2xs[(s0 >>  0) & 127] |
                ((uint32_t) ksigns_iq2xs[(s0 >>  7) & 127] << 8) |
                ((uint32_t) ksigns_iq2xs[(s0 >> 14) & 127] << 16) |
                ((uint32_t) ksigns_iq2xs[(s0 >> 21) & 127] << 24));
            // Adding 0x8000 mod 2^16 flips only bit 15 (the bf16 sign bit).
            const __m512i res = _mm512_mask_add_epi16(bf, sm, bf, sign_bit);
            _mm512_storeu_si512((__m512i *) (y + i * QK_K + 32 * ib32), res);
        }
    }
}

void ft_dequant_iq3_xxs_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_iq3_xxs * GGML_RESTRICT x = (const block_iq3_xxs *) vx;
    const int64_t nb = k / QK_K;
    const __m512i sign_bit = _mm512_set1_epi16((short) 0x8000);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * 0.5f;
        const uint8_t * qs = x[i].qs;
        const uint8_t * scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const __m512 db = _mm512_set1_ps(d * (0.5f + (float) (aux32 >> 28)));

            const __m128i g0 = _mm_set_epi32(
                (int) iq3xxs_grid[qs[3]], (int) iq3xxs_grid[qs[2]],
                (int) iq3xxs_grid[qs[1]], (int) iq3xxs_grid[qs[0]]);
            const __m128i g1 = _mm_set_epi32(
                (int) iq3xxs_grid[qs[7]], (int) iq3xxs_grid[qs[6]],
                (int) iq3xxs_grid[qs[5]], (int) iq3xxs_grid[qs[4]]);
            qs += 8;

            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g0)), db);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g1)), db);

            const __m512i bf = (__m512i) _mm512_cvtne2ps_pbh(f1, f0);
            const __mmask32 sm = (__mmask32) (
                (uint32_t) ksigns_iq2xs[(aux32 >>  0) & 127] |
                ((uint32_t) ksigns_iq2xs[(aux32 >>  7) & 127] << 8) |
                ((uint32_t) ksigns_iq2xs[(aux32 >> 14) & 127] << 16) |
                ((uint32_t) ksigns_iq2xs[(aux32 >> 21) & 127] << 24));
            const __m512i res = _mm512_mask_add_epi16(bf, sm, bf, sign_bit);
            _mm512_storeu_si512((__m512i *) (y + i * QK_K + 32 * ib32), res);
        }
    }
}

void ft_dequant_iq3_s_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_iq3_s * GGML_RESTRICT x = (const block_iq3_s *) vx;
    const int64_t nb = k / QK_K;
    const __m512i sign_bit = _mm512_set1_epi16((short) 0x8000);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = x[i].signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const uint8_t sc = (ib32 & 1) ? (x[i].scales[ib32 >> 1] >> 4) : (x[i].scales[ib32 >> 1] & 0x0F);
            const __m512 db = _mm512_set1_ps(d * (1.0f + 2.0f * (float) sc));
            const uint32_t qhb = qh[ib32];

            const __m128i g0 = _mm_set_epi32(
                (int) iq3s_grid[qs[3] | ((qhb << 5) & 256)], (int) iq3s_grid[qs[2] | ((qhb << 6) & 256)],
                (int) iq3s_grid[qs[1] | ((qhb << 7) & 256)], (int) iq3s_grid[qs[0] | ((qhb << 8) & 256)]);
            const __m128i g1 = _mm_set_epi32(
                (int) iq3s_grid[qs[7] | ((qhb << 1) & 256)], (int) iq3s_grid[qs[6] | ((qhb << 2) & 256)],
                (int) iq3s_grid[qs[5] | ((qhb << 3) & 256)], (int) iq3s_grid[qs[4] | ((qhb << 4) & 256)]);
            qs += 8;

            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g0)), db);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(g1)), db);

            const __m512i bf = (__m512i) _mm512_cvtne2ps_pbh(f1, f0);
            uint32_t sm32;
            memcpy(&sm32, signs, sizeof(uint32_t));
            signs += 4;
            const __m512i res = _mm512_mask_add_epi16(bf, (__mmask32) sm32, bf, sign_bit);
            _mm512_storeu_si512((__m512i *) (y + i * QK_K + 32 * ib32), res);
        }
    }
}

void ft_dequant_q5_1_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_q5_1 * GGML_RESTRICT x = (const block_q5_1 *) vx;
    const int64_t nb = k / QK5_1;
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m512i b16 = _mm512_set1_epi32(16);

    for (int64_t i = 0; i < nb; ++i) {
        const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d));
        const __m512 m = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].m));
        const __m128i qs = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i lo = _mm_and_si128(qs, m4b);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m4b);
        uint32_t qh;
        memcpy(&qh, x[i].qh, 4);

        __m512i i0 = _mm512_cvtepu8_epi32(lo);
        __m512i i1 = _mm512_cvtepu8_epi32(hi);
        i0 = _mm512_mask_add_epi32(i0, (__mmask16) (qh & 0xFFFFu), i0, b16);
        i1 = _mm512_mask_add_epi32(i1, (__mmask16) (qh >> 16), i1, b16);

        const __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i0), d, m);
        const __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i1), d, m);
        _mm512_storeu_si512((__m512i *) (y + i * QK5_1), (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    }
}

void ft_dequant_q5_K_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_q5_K * GGML_RESTRICT x = (const block_q5_K *) vx;
    const int64_t nb = k / QK_K;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m512i b16 = _mm512_set1_epi32(16);

    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin);
        const __m256i qh32 = _mm256_loadu_si256((const __m256i *) x[i].qh);
        const uint8_t * ql = x[i].qs;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            ft_get_scale_min_k4(2 * g + 0, x[i].scales, &sc0, &m0);
            ft_get_scale_min_k4(2 * g + 1, x[i].scales, &sc1, &m1);
            const __m512 d0 = _mm512_set1_ps(d * (float) sc0);
            const __m512 min0 = _mm512_set1_ps(dmin * (float) m0);
            const __m512 d1 = _mm512_set1_ps(d * (float) sc1);
            const __m512 min1 = _mm512_set1_ps(dmin * (float) m1);

            const __m256i ql32 = _mm256_loadu_si256((const __m256i *) (ql + 32 * g));
            const __m256i qlo = _mm256_and_si256(ql32, m4b);
            const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(ql32, 4), m4b);

            const uint32_t km0 = (uint32_t) _mm256_test_epi8_mask(qh32, _mm256_set1_epi8((char) (1 << (2 * g))));
            const uint32_t km1 = (uint32_t) _mm256_test_epi8_mask(qh32, _mm256_set1_epi8((char) (2 << (2 * g))));

            __m512i a0 = _mm512_cvtepu8_epi32(_mm256_castsi256_si128(qlo));
            __m512i a1 = _mm512_cvtepu8_epi32(_mm256_extracti128_si256(qlo, 1));
            a0 = _mm512_mask_add_epi32(a0, (__mmask16) (km0 & 0xFFFFu), a0, b16);
            a1 = _mm512_mask_add_epi32(a1, (__mmask16) (km0 >> 16), a1, b16);
            const __m512 fa0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(a0), d0, min0);
            const __m512 fa1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(a1), d0, min0);
            _mm512_storeu_si512((__m512i *) (y + i * QK_K + 64 * g + 0), (__m512i) _mm512_cvtne2ps_pbh(fa1, fa0));

            __m512i c0 = _mm512_cvtepu8_epi32(_mm256_castsi256_si128(qhi));
            __m512i c1 = _mm512_cvtepu8_epi32(_mm256_extracti128_si256(qhi, 1));
            c0 = _mm512_mask_add_epi32(c0, (__mmask16) (km1 & 0xFFFFu), c0, b16);
            c1 = _mm512_mask_add_epi32(c1, (__mmask16) (km1 >> 16), c1, b16);
            const __m512 fc0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(c0), d1, min1);
            const __m512 fc1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(c1), d1, min1);
            _mm512_storeu_si512((__m512i *) (y + i * QK_K + 64 * g + 32), (__m512i) _mm512_cvtne2ps_pbh(fc1, fc0));
        }
    }
}

void ft_dequant_q8_0_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_q8_0 * GGML_RESTRICT x = (const block_q8_0 *) vx;
    const int64_t nb = k / QK8_0;

    for (int64_t i = 0; i < nb; ++i) {
        const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d));
        const __m512i q0 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (x[i].qs + 0)));
        const __m512i q1 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (x[i].qs + 16)));
        const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(q0), d);
        const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1), d);
        _mm512_storeu_si512((__m512i *) (y + i * QK8_0), (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    }
}

void ft_dequant_iq4_nl_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_iq4_nl * GGML_RESTRICT x = (const block_iq4_nl *) vx;
    const int64_t nb = k / QK4_NL;
    const __m128i lut = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0F);

    for (int64_t i = 0; i < nb; ++i) {
        const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d));
        const __m128i qs = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i v0 = _mm_shuffle_epi8(lut, _mm_and_si128(qs, m4b));
        const __m128i v1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), m4b));
        const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v0)), d);
        const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v1)), d);
        _mm512_storeu_si512((__m512i *) (y + i * QK4_NL), (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    }
}

void ft_dequant_q4_0_bf16_avx512(const void * GGML_RESTRICT vx, uint16_t * GGML_RESTRICT y, int64_t k) {
    const block_q4_0 * GGML_RESTRICT x = (const block_q4_0 *) vx;
    const int64_t nb = k / QK4_0;
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m512i off = _mm512_set1_epi32(8);

    for (int64_t i = 0; i < nb; ++i) {
        const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d));
        const __m128i qs = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m512i i0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(qs, m4b)), off);
        const __m512i i1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qs, 4), m4b)), off);
        const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(i0), d);
        const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(i1), d);
        _mm512_storeu_si512((__m512i *) (y + i * QK4_0), (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    }
}

#endif  // FT_HAS_AVX512_BF16_DEQUANT
