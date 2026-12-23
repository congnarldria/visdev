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

static int wrap_shift(int value, int size)
{
    int wrapped = value % size;
    if (wrapped < 0)
        wrapped += size;
    return wrapped;
}

static void copy_bytes_sse2(const uint8_t* from, uint8_t* to, int count)
{
    int column = 0;
    for (; column + 16 <= count; column += 16)
        _mm_storeu_si128((__m128i*)(to + column), _mm_loadu_si128((const __m128i*)(from + column)));
    for (; column < count; column++)
        to[column] = from[column];
}

/* 灰階循環平移用 16 位元組搬兩段連續列。 */
void vizion_shift_gray_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int drow, int dcol)
{
    int row;
    int col_shift = wrap_shift(dcol, width);
    for (row = 0; row < height; row++) {
        int source_row = wrap_shift(row - drow, height);
        const uint8_t* from = src + (size_t)source_row * (size_t)width;
        uint8_t* to = dst + (size_t)row * (size_t)width;
        if (col_shift == 0) {
            copy_bytes_sse2(from, to, width);
        } else {
            copy_bytes_sse2(from + width - col_shift, to, col_shift);
            copy_bytes_sse2(from, to + col_shift, width - col_shift);
        }
    }
}

/* 灰階填值用 16 位元組寫入。 */
void vizion_fill_gray_sse2(uint8_t* dst, int count, uint8_t value)
{
    int column = 0;
    __m128i packed = _mm_set1_epi8((char)value);
    for (; column + 16 <= count; column += 16)
        _mm_storeu_si128((__m128i*)(dst + column), packed);
    for (; column < count; column++)
        dst[column] = value;
}

/* 灰階矩形逐列用 16 位元組搬移。 */
void vizion_copy_gray_sse2(
    const uint8_t* src, int src_w, int src_row, int src_col,
    uint8_t* dst, int dst_w, int dst_row, int dst_col, int width, int height)
{
    int row;
    for (row = 0; row < height; row++) {
        const uint8_t* from = src + (size_t)(src_row + row) * (size_t)src_w + (size_t)src_col;
        uint8_t* to = dst + (size_t)(dst_row + row) * (size_t)dst_w + (size_t)dst_col;
        copy_bytes_sse2(from, to, width);
    }
}
