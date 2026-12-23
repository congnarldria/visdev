#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <immintrin.h>
#endif

void vizion_mask_and_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_or_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_not_sse2(const uint8_t* src, uint8_t* dst, int count);
void vizion_paint_run_sse2(uint8_t* row, int length, uint8_t gray);

/* AVX2 一次處理 32 個遮罩位元組。 */

void vizion_mask_and_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8((char)255);
    for (; i + 32 <= count; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(left + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(right + i));
        __m256i on_a = _mm256_andnot_si256(_mm256_cmpeq_epi8(a, zero), ones);
        __m256i on_b = _mm256_andnot_si256(_mm256_cmpeq_epi8(b, zero), ones);
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_and_si256(on_a, on_b));
    }
    vizion_mask_and_sse2(left + i, right + i, dst + i, count - i);
}

void vizion_mask_or_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8((char)255);
    for (; i + 32 <= count; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(left + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(right + i));
        __m256i on_a = _mm256_andnot_si256(_mm256_cmpeq_epi8(a, zero), ones);
        __m256i on_b = _mm256_andnot_si256(_mm256_cmpeq_epi8(b, zero), ones);
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_or_si256(on_a, on_b));
    }
    vizion_mask_or_sse2(left + i, right + i, dst + i, count - i);
}

void vizion_mask_not_avx2(const uint8_t* src, uint8_t* dst, int count)
{
    int i = 0;
    __m256i ones = _mm256_set1_epi8((char)255);
    for (; i + 32 <= count; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_xor_si256(a, ones));
    }
    vizion_mask_not_sse2(src + i, dst + i, count - i);
}

void vizion_paint_run_avx2(uint8_t* row, int length, uint8_t gray)
{
    int i = 0;
    __m256i fill = _mm256_set1_epi8((char)gray);
    for (; i + 32 <= length; i += 32)
        _mm256_storeu_si256((__m256i*)(row + i), fill);
    vizion_paint_run_sse2(row + i, length - i, gray);
}