#include "image_geom_internal.h"

#include <emmintrin.h>
#include <string.h>

static __m128i reverse_bytes16(__m128i value)
{
    value = _mm_or_si128(_mm_srli_epi16(value, 8), _mm_slli_epi16(value, 8));
    value = _mm_or_si128(_mm_srli_epi32(value, 16), _mm_slli_epi32(value, 16));
    return _mm_shuffle_epi32(value, 0x1b);
}

/* 灰階鏡像用 16 位元組搬移；左右翻轉用 SSE2 把位元組順序倒過來。 */
void vizion_mirror_gray_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int mode)
{
    int row;
    for (row = 0; row < height; row++) {
        int source_row = mode == 0 ? height - 1 - row : row;
        const uint8_t* from = src + (size_t)source_row * (size_t)width;
        uint8_t* to = dst + (size_t)row * (size_t)width;
        int column = 0;
        if (mode == 0) {
            for (; column + 16 <= width; column += 16)
                _mm_storeu_si128((__m128i*)(to + column), _mm_loadu_si128((const __m128i*)(from + column)));
            for (; column < width; column++)
                to[column] = from[column];
        } else {
            for (; column + 16 <= width; column += 16) {
                __m128i block = _mm_loadu_si128((const __m128i*)(from + width - column - 16));
                _mm_storeu_si128((__m128i*)(to + column), reverse_bytes16(block));
            }
            for (; column < width; column++)
                to[column] = from[width - 1 - column];
        }
    }
}
