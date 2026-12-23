#include "vizion_core.h"

#include <string.h>

#if defined(_MSC_VER)
#  include <immintrin.h>
#else
#  include <immintrin.h>
#endif

/* 圖外已補進 pad。AVX2 一次處理 32 個像素，列尾用 SSE2 再補純量。 */

void vizion_ellipse_minmax_avx2(
    const uint8_t* pad, int pad_width, uint8_t* dst, int width, int height,
    const int* off_row, const int* off_col, int offsets, int radius, int dilate)
{
    int index;
    int row;
    int col;
    memset(dst, dilate ? 0 : 255, (size_t)width * (size_t)height);
    for (index = 0; index < offsets; index++) {
        int ky = off_row[index] + radius;
        int kx = off_col[index] + radius;
        for (row = 0; row < height; row++) {
            const uint8_t* line = pad + ((size_t)row + (size_t)ky) * (size_t)pad_width + kx;
            uint8_t* out = dst + (size_t)row * (size_t)width;
            col = 0;
            for (; col + 32 <= width; col += 32) {
                __m256i sample = _mm256_loadu_si256((const __m256i*)(line + col));
                __m256i cur = _mm256_loadu_si256((const __m256i*)(out + col));
                __m256i mixed = dilate ? _mm256_max_epu8(cur, sample) : _mm256_min_epu8(cur, sample);
                _mm256_storeu_si256((__m256i*)(out + col), mixed);
            }
            for (; col + 16 <= width; col += 16) {
                __m128i sample = _mm_loadu_si128((const __m128i*)(line + col));
                __m128i cur = _mm_loadu_si128((const __m128i*)(out + col));
                __m128i mixed = dilate ? _mm_max_epu8(cur, sample) : _mm_min_epu8(cur, sample);
                _mm_storeu_si128((__m128i*)(out + col), mixed);
            }
            for (; col < width; col++) {
                uint8_t sample = line[col];
                if (dilate) {
                    if (sample > out[col])
                        out[col] = sample;
                } else if (sample < out[col]) {
                    out[col] = sample;
                }
            }
        }
    }
}

void vizion_sub_sat_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i = 0;
    for (; i + 32 <= count; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(left + i));
        __m256i b = _mm256_loadu_si256((const __m256i*)(right + i));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_subs_epu8(a, b));
    }
    for (; i + 16 <= count; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i*)(left + i));
        __m128i b = _mm_loadu_si128((const __m128i*)(right + i));
        _mm_storeu_si128((__m128i*)(dst + i), _mm_subs_epu8(a, b));
    }
    for (; i < count; i++)
        dst[i] = left[i] > right[i] ? (uint8_t)(left[i] - right[i]) : 0;
}
