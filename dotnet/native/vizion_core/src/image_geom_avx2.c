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

static int wrap_shift(int value, int size)
{
    int wrapped = value % size;
    if (wrapped < 0)
        wrapped += size;
    return wrapped;
}

static void copy_bytes_avx2(const uint8_t* from, uint8_t* to, int count)
{
    int column = 0;
    for (; column + 32 <= count; column += 32)
        _mm256_storeu_si256((__m256i*)(to + column), _mm256_loadu_si256((const __m256i*)(from + column)));
    for (; column < count; column++)
        to[column] = from[column];
}

/* 灰階循環平移用 32 位元組搬兩段連續列。 */
void vizion_shift_gray_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int drow, int dcol)
{
    int row;
    int col_shift = wrap_shift(dcol, width);
    for (row = 0; row < height; row++) {
        int source_row = wrap_shift(row - drow, height);
        const uint8_t* from = src + (size_t)source_row * (size_t)width;
        uint8_t* to = dst + (size_t)row * (size_t)width;
        if (col_shift == 0) {
            copy_bytes_avx2(from, to, width);
        } else {
            copy_bytes_avx2(from + width - col_shift, to, col_shift);
            copy_bytes_avx2(from, to + col_shift, width - col_shift);
        }
    }
}

/* 灰階填值用 32 位元組寫入。 */
void vizion_fill_gray_avx2(uint8_t* dst, int count, uint8_t value)
{
    int column = 0;
    __m256i packed = _mm256_set1_epi8((char)value);
    for (; column + 32 <= count; column += 32)
        _mm256_storeu_si256((__m256i*)(dst + column), packed);
    for (; column < count; column++)
        dst[column] = value;
}

/* 灰階矩形逐列用 32 位元組搬移。 */
void vizion_copy_gray_avx2(
    const uint8_t* src, int src_w, int src_row, int src_col,
    uint8_t* dst, int dst_w, int dst_row, int dst_col, int width, int height)
{
    int row;
    for (row = 0; row < height; row++) {
        const uint8_t* from = src + (size_t)(src_row + row) * (size_t)src_w + (size_t)src_col;
        uint8_t* to = dst + (size_t)(dst_row + row) * (size_t)dst_w + (size_t)dst_col;
        copy_bytes_avx2(from, to, width);
    }
}
