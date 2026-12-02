// FreeToken: AVX-512 VNNI vec_dot and AVX-512 BF16 row dequantizers for GGUF CPU MoE.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define FT_HAS_AVX512_VNNI_QUANTS 1
void ft_vec_dot_q2_0_q8_0_avx512(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ft_vec_dot_iq2_xxs_q8_K_avx512(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512BF16__)
#define FT_HAS_AVX512_BF16_DEQUANT 1
void ft_dequant_q2_0_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_iq2_xxs_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_iq3_xxs_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_iq3_s_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_q5_1_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_q5_K_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_q8_0_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_iq4_nl_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
void ft_dequant_q4_0_bf16_avx512(const void * vx, uint16_t * y, int64_t k);
#endif

#ifdef __cplusplus
}
#endif
