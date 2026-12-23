#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <immintrin.h>
#endif

void vizion_copy_bytes_sse2(const uint8_t* src, uint8_t* dst, int count);
void vizion_fill_bytes_sse2(uint8_t* dst, int count, uint8_t value);
void vizion_clip_round_sse2(const float* src, uint8_t* dst, int count);

/* AVX2 一次複製或填 32 個位元組。 */

void vizion_copy_bytes_avx2(const uint8_t* src, uint8_t* dst, int count)
{
    int i = 0;
    for (; i + 32 <= count; i += 32)
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_loadu_si256((const __m256i*)(src + i)));
    vizion_copy_bytes_sse2(src + i, dst + i, count - i);
}

void vizion_fill_bytes_avx2(uint8_t* dst, int count, uint8_t value)
{
    int i = 0;
    __m256i fill = _mm256_set1_epi8((char)value);
    for (; i + 32 <= count; i += 32)
        _mm256_storeu_si256((__m256i*)(dst + i), fill);
    vizion_fill_bytes_sse2(dst + i, count - i, value);
}

void vizion_clip_round_avx2(const float* src, uint8_t* dst, int count)
{
    int i = 0;
    __m256 zero = _mm256_setzero_ps();
    __m256 cap = _mm256_set1_ps(255.0f);
    __m256 half = _mm256_set1_ps(0.5f);
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m256i n;
        int lane;
        v = _mm256_min_ps(_mm256_max_ps(v, zero), cap);
        v = _mm256_add_ps(v, half);
        n = _mm256_cvttps_epi32(v);
        {
            int packed[8];
            _mm256_storeu_si256((__m256i*)packed, n);
            for (lane = 0; lane < 8; lane++)
                dst[i + lane] = (uint8_t)packed[lane];
        }
    }
    vizion_clip_round_sse2(src + i, dst + i, count - i);
}