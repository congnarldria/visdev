#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <emmintrin.h>
#endif

/* SSE2 一次複製或填 16 個位元組。 */

void vizion_copy_bytes_sse2(const uint8_t* src, uint8_t* dst, int count)
{
    int i = 0;
    for (; i + 16 <= count; i += 16)
        _mm_storeu_si128((__m128i*)(dst + i), _mm_loadu_si128((const __m128i*)(src + i)));
    for (; i < count; i++)
        dst[i] = src[i];
}

void vizion_fill_bytes_sse2(uint8_t* dst, int count, uint8_t value)
{
    int i = 0;
    __m128i fill = _mm_set1_epi8((char)value);
    for (; i + 16 <= count; i += 16)
        _mm_storeu_si128((__m128i*)(dst + i), fill);
    for (; i < count; i++)
        dst[i] = value;
}

void vizion_clip_round_sse2(const float* src, uint8_t* dst, int count)
{
    int i = 0;
    __m128 zero = _mm_setzero_ps();
    __m128 cap = _mm_set1_ps(255.0f);
    __m128 half = _mm_set1_ps(0.5f);
    for (; i + 4 <= count; i += 4) {
        __m128 v = _mm_loadu_ps(src + i);
        __m128i n;
        v = _mm_min_ps(_mm_max_ps(v, zero), cap);
        v = _mm_add_ps(v, half);
        n = _mm_cvttps_epi32(v);
        dst[i] = (uint8_t)_mm_cvtsi128_si32(n);
        dst[i + 1] = (uint8_t)_mm_cvtsi128_si32(_mm_srli_si128(n, 4));
        dst[i + 2] = (uint8_t)_mm_cvtsi128_si32(_mm_srli_si128(n, 8));
        dst[i + 3] = (uint8_t)_mm_cvtsi128_si32(_mm_srli_si128(n, 12));
    }
    for (; i < count; i++) {
        float value = src[i];
        int rounded;
        if (!(value > 0.0f))
            dst[i] = 0;
        else if (value >= 255.0f)
            dst[i] = 255;
        else {
            rounded = (int)(value + 0.5f);
            dst[i] = (uint8_t)(rounded > 255 ? 255 : rounded);
        }
    }
}