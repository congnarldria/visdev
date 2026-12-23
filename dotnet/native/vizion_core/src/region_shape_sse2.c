#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <emmintrin.h>
#endif

/* SSE2 一次處理 16 個遮單位元組。 */

void vizion_mask_andnot_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    __m128i zero = _mm_setzero_si128();
    __m128i ones = _mm_set1_epi8((char)255);
    for (; i + 16 <= count; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(left + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(right + i));
        __m128i on = _mm_andnot_si128(_mm_cmpeq_epi8(a, zero), ones);
        __m128i off = _mm_cmpeq_epi8(b, zero);
        _mm_storeu_si128((__m128i*)(dst + i), _mm_and_si128(on, off));
    }
    for (; i < count; i++)
        dst[i] = left[i] && !right[i] ? 255 : 0;
}

void vizion_prune_keep_sse2(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count)
{
    int i = 0;
    __m128i zero = _mm_setzero_si128();
    __m128i ones = _mm_set1_epi8((char)255);
    __m128i one = _mm_set1_epi8(1);
    for (; i + 16 <= count; i += 16) {
        __m128i on = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(src + i)), zero), ones);
        __m128i ends = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(neighbors + i)), one);
        _mm_storeu_si128((__m128i*)(dst + i), _mm_andnot_si128(ends, on));
    }
    for (; i < count; i++)
        dst[i] = src[i] && neighbors[i] != 1 ? 255 : 0;
}
