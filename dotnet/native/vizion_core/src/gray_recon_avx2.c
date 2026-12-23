#include "vizion_core.h"

#if defined(_MSC_VER)
#  include <immintrin.h>
#else
#  include <immintrin.h>
#endif

/* AVX2 一次夾 32 個像素，列尾改走 SSE2。 */

void vizion_gray_clamp_sse2(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward);
void vizion_gray_gain_sse2(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count);
void vizion_gray_pit_sse2(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count);

void vizion_gray_clamp_avx2(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward)
{
    int i = 0;
    for (; i + 32 <= count; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(moved + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(mask + i));
        __m256i mixed = upward ? _mm256_min_epu8(a, b) : _mm256_max_epu8(a, b);
        _mm256_storeu_si256((__m256i*)(dst + i), mixed);
    }
    if (i < count)
        vizion_gray_clamp_sse2(moved + i, mask + i, dst + i, count - i, upward);
}

void vizion_gray_pit_avx2(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int i = 0;
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8((char)255);
    for (; i + 32 <= count; i += 32) {
        __m256i closev = _mm256_loadu_si256((const __m256i*)(closed + i));
        __m256i rest = _mm256_loadu_si256((const __m256i*)(restored + i));
        __m256i delta = _mm256_subs_epu8(closev, rest);
        __m256i on = _mm256_andnot_si256(_mm256_cmpeq_epi8(delta, zero), ones);
        if (domain) {
            __m256i keep = _mm256_loadu_si256((const __m256i*)(domain + i));
            on = _mm256_and_si256(on, _mm256_andnot_si256(_mm256_cmpeq_epi8(keep, zero), ones));
        }
        _mm256_storeu_si256((__m256i*)(mask + i), on);
    }
    if (i < count)
        vizion_gray_pit_sse2(closed + i, restored + i, domain ? domain + i : 0, mask + i, count - i);
}

void vizion_gray_gain_avx2(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int i = 0;
    __m256i zero = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi8((char)255);
    for (; i + 32 <= count; i += 32) {
        __m256i openv = _mm256_loadu_si256((const __m256i*)(opened + i));
        __m256i rest = _mm256_loadu_si256((const __m256i*)(restored + i));
        __m256i delta = _mm256_subs_epu8(rest, openv);
        __m256i on = _mm256_andnot_si256(_mm256_cmpeq_epi8(delta, zero), ones);
        if (domain) {
            __m256i keep = _mm256_loadu_si256((const __m256i*)(domain + i));
            on = _mm256_and_si256(on, _mm256_andnot_si256(_mm256_cmpeq_epi8(keep, zero), ones));
        }
        _mm256_storeu_si256((__m256i*)(mask + i), on);
    }
    if (i < count)
        vizion_gray_gain_sse2(opened + i, restored + i, domain ? domain + i : 0, mask + i, count - i);
}
