#include "image_geom_internal.h"

#include <immintrin.h>
#include <string.h>

/* 灰階鏡像用 32 位元組搬移；左右翻轉先倒每個 128 位元組車道再交換兩半。 */
void vizion_mirror_gray_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int mode)
{
    int row;
    const __m256i reverse = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    for (row = 0; row < height; row++) {
        int source_row = mode == 0 ? height - 1 - row : row;
        const uint8_t* from = src + (size_t)source_row * (size_t)width;
        uint8_t* to = dst + (size_t)row * (size_t)width;
        int column = 0;
        if (mode == 0) {
            for (; column + 32 <= width; column += 32)
                _mm256_storeu_si256((__m256i*)(to + column), _mm256_loadu_si256((const __m256i*)(from + column)));
            for (; column < width; column++)
                to[column] = from[column];
        } else {
            for (; column + 32 <= width; column += 32) {
                __m256i block = _mm256_loadu_si256((const __m256i*)(from + width - column - 32));
                __m256i flipped = _mm256_shuffle_epi8(block, reverse);
                flipped = _mm256_permute2x128_si256(flipped, flipped, 1);
                _mm256_storeu_si256((__m256i*)(to + column), flipped);
            }
            for (; column < width; column++)
                to[column] = from[width - 1 - column];
        }
    }
}
