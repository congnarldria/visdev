#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <immintrin.h>
#else
#  include <immintrin.h>
#endif

/* AVX2 一次處理 32 個遮單位元組，列尾改走 SSE2。 */

void vizion_mask_andnot_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_prune_keep_sse2(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count);

void vizion_mask_andnot_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8((char)255);
    for (; i + 32 <= count; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(left + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(right + i));
        __m256i on = _mm256_andnot_si256(_mm256_cmpeq_epi8(a, zero), ones);
        __m256i off = _mm256_cmpeq_epi8(b, zero);
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_and_si256(on, off));
    }
    if (i < count)
        vizion_mask_andnot_sse2(left + i, right + i, dst + i, count - i);
}

void vizion_prune_keep_avx2(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count)
{
    int i = 0;
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8((char)255);
    __m256i one = _mm256_set1_epi8(1);
    for (; i + 32 <= count; i += 32) {
        __m256i on = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(src + i)), zero), ones);
        __m256i ends = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(neighbors + i)), one);
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_andnot_si256(ends, on));
    }
    if (i < count)
        vizion_prune_keep_sse2(src + i, neighbors + i, dst + i, count - i);
}
