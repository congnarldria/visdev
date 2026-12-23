#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <emmintrin.h>
#endif

/* SSE2 一次處理 16 個遮罩位元組。 */

void vizion_mask_and_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    __m128i zero = _mm_setzero_si128();
    __m128i ones = _mm_set1_epi8((char)255);
    for (; i + 16 <= count; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(left + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(right + i));
        __m128i on_a = _mm_andnot_si128(_mm_cmpeq_epi8(a, zero), ones);
        __m128i on_b = _mm_andnot_si128(_mm_cmpeq_epi8(b, zero), ones);
        _mm_storeu_si128((__m128i*)(dst + i), _mm_and_si128(on_a, on_b));
    }
    for (; i < count; i++)
        dst[i] = left[i] && right[i] ? 255 : 0;
}

void vizion_mask_or_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    __m128i zero = _mm_setzero_si128();
    __m128i ones = _mm_set1_epi8((char)255);
    for (; i + 16 <= count; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(left + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(right + i));
        __m128i on_a = _mm_andnot_si128(_mm_cmpeq_epi8(a, zero), ones);
        __m128i on_b = _mm_andnot_si128(_mm_cmpeq_epi8(b, zero), ones);
        _mm_storeu_si128((__m128i*)(dst + i), _mm_or_si128(on_a, on_b));
    }
    for (; i < count; i++)
        dst[i] = left[i] || right[i] ? 255 : 0;
}

void vizion_mask_not_sse2(const uint8_t* src, uint8_t* dst, int count)
{
    int i = 0;
    __m128i ones = _mm_set1_epi8((char)255);
    for (; i + 16 <= count; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(src + i));
        _mm_storeu_si128((__m128i*)(dst + i), _mm_xor_si128(a, ones));
    }
    for (; i < count; i++)
        dst[i] = src[i] ? 0 : 255;
}

void vizion_paint_run_sse2(uint8_t* row, int length, uint8_t gray)
{
    int i = 0;
    __m128i fill = _mm_set1_epi8((char)gray);
    for (; i + 16 <= length; i += 16)
        _mm_storeu_si128((__m128i*)(row + i), fill);
    for (; i < length; i++)
        row[i] = gray;
}