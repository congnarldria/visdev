#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <emmintrin.h>
#endif

/* 重建每一步把膨脹或侵蝕結果夾回原圖。upward 取較小，否則取較大。 */

void vizion_gray_clamp_sse2(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward)
{
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(moved + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(mask + i));
        __m128i mixed = upward ? _mm_min_epu8(a, b) : _mm_max_epu8(a, b);
        _mm_storeu_si128((__m128i*)(dst + i), mixed);
    }
    for (; i < count; i++) {
        if (upward)
            dst[i] = moved[i] < mask[i] ? moved[i] : mask[i];
        else
            dst[i] = moved[i] > mask[i] ? moved[i] : mask[i];
    }
}

/* 閉運算比重建更亮的像素。 */
void vizion_gray_pit_sse2(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int i = 0;
    __m128i zero = _mm_setzero_si128();
    for (; i + 16 <= count; i += 16) {
        __m128i closev = _mm_loadu_si128((const __m128i*)(closed + i));
        __m128i rest = _mm_loadu_si128((const __m128i*)(restored + i));
        __m128i delta = _mm_subs_epu8(closev, rest);
        __m128i on = _mm_andnot_si128(_mm_cmpeq_epi8(delta, zero), _mm_set1_epi8((char)255));
        if (domain) {
            __m128i keep = _mm_loadu_si128((const __m128i*)(domain + i));
            on = _mm_and_si128(on, _mm_andnot_si128(_mm_cmpeq_epi8(keep, zero), _mm_set1_epi8((char)255)));
        }
        _mm_storeu_si128((__m128i*)(mask + i), on);
    }
    for (; i < count; i++) {
        uint8_t on = closed[i] > restored[i] ? 255 : 0;
        if (domain && !domain[i])
            on = 0;
        mask[i] = on;
    }
}

void vizion_gray_gain_sse2(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int i = 0;
    __m128i zero = _mm_setzero_si128();
    for (; i + 16 <= count; i += 16) {
        __m128i openv = _mm_loadu_si128((const __m128i*)(opened + i));
        __m128i rest = _mm_loadu_si128((const __m128i*)(restored + i));
        __m128i delta = _mm_subs_epu8(rest, openv);
        __m128i on = _mm_andnot_si128(_mm_cmpeq_epi8(delta, zero), _mm_set1_epi8((char)255));
        if (domain) {
            __m128i keep = _mm_loadu_si128((const __m128i*)(domain + i));
            on = _mm_and_si128(on, _mm_andnot_si128(_mm_cmpeq_epi8(keep, zero), _mm_set1_epi8((char)255)));
        }
        _mm_storeu_si128((__m128i*)(mask + i), on);
    }
    for (; i < count; i++) {
        uint8_t on = restored[i] > opened[i] ? 255 : 0;
        if (domain && !domain[i])
            on = 0;
        mask[i] = on;
    }
}
