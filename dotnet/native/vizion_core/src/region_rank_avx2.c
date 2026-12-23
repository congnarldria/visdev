#include "vizion_core.h"

#include <stdlib.h>

#if defined(_MSC_VER)
#  include <immintrin.h>
#else
#  include <immintrin.h>
#endif

int vizion_region_rank_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height, int rank);

static int vizion_rank_sample(const uint8_t* src, int width, int height, int row, int col)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)col >= (unsigned)width)
        return 0;
    return src[(size_t)row * (size_t)width + col] ? 1 : 0;
}

static __m256i vizion_load8_mask(const uint8_t* src, int width, int height, int row, int col)
{
    return _mm256_setr_epi32(
        vizion_rank_sample(src, width, height, row, col),
        vizion_rank_sample(src, width, height, row + 1, col),
        vizion_rank_sample(src, width, height, row + 2, col),
        vizion_rank_sample(src, width, height, row + 3, col),
        vizion_rank_sample(src, width, height, row + 4, col),
        vizion_rank_sample(src, width, height, row + 5, col),
        vizion_rank_sample(src, width, height, row + 6, col),
        vizion_rank_sample(src, width, height, row + 7, col));
}

static __m256i vizion_load8_sum(const unsigned int* src, int width, int height, int row, int col)
{
    if ((unsigned)row >= (unsigned)height)
        return _mm256_setzero_si256();
    return _mm256_setr_epi32(
        (int)src[(size_t)row * (size_t)width + col],
        (int)src[(size_t)row * (size_t)width + col + 1],
        (int)src[(size_t)row * (size_t)width + col + 2],
        (int)src[(size_t)row * (size_t)width + col + 3],
        (int)src[(size_t)row * (size_t)width + col + 4],
        (int)src[(size_t)row * (size_t)width + col + 5],
        (int)src[(size_t)row * (size_t)width + col + 6],
        (int)src[(size_t)row * (size_t)width + col + 7]);
}

static void vizion_store8(unsigned int* dst, int width, int row, int col, __m256i value)
{
    unsigned int packed[8];
    _mm256_storeu_si256((__m256i*)packed, value);
    dst[(size_t)row * (size_t)width + col] = packed[0];
    dst[((size_t)row + 1) * (size_t)width + col] = packed[1];
    dst[((size_t)row + 2) * (size_t)width + col] = packed[2];
    dst[((size_t)row + 3) * (size_t)width + col] = packed[3];
    dst[((size_t)row + 4) * (size_t)width + col] = packed[4];
    dst[((size_t)row + 5) * (size_t)width + col] = packed[5];
    dst[((size_t)row + 6) * (size_t)width + col] = packed[6];
    dst[((size_t)row + 7) * (size_t)width + col] = packed[7];
}

int vizion_region_rank_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height, int rank)
{
    unsigned int* horizontal;
    int anchor_x = mask_width / 2;
    int anchor_y = mask_height / 2;
    int row = 0;
    int col;
    if (!src || !dst || width < 1 || height < 1 || mask_width < 1 || mask_height < 1 || rank < 1)
        return -1;
    if (rank > mask_width * mask_height)
        return -1;
    horizontal = (unsigned int*)malloc((size_t)width * (size_t)height * sizeof(unsigned int));
    if (!horizontal)
        return vizion_region_rank_sse2(src, dst, width, height, mask_width, mask_height, rank);
    for (; row + 8 <= height; row += 8) {
        __m256i sum = _mm256_setzero_si256();
        int tap;
        for (tap = 0; tap < mask_width; tap++)
            sum = _mm256_add_epi32(sum, vizion_load8_mask(src, width, height, row, tap - anchor_x));
        vizion_store8(horizontal, width, row, 0, sum);
        for (col = 1; col < width; col++) {
            sum = _mm256_add_epi32(sum, vizion_load8_mask(src, width, height, row, col + mask_width - 1 - anchor_x));
            sum = _mm256_sub_epi32(sum, vizion_load8_mask(src, width, height, row, col - 1 - anchor_x));
            vizion_store8(horizontal, width, row, col, sum);
        }
    }
    for (; row < height; row++) {
        unsigned int sum = 0;
        int tap;
        for (tap = 0; tap < mask_width; tap++)
            sum += (unsigned int)vizion_rank_sample(src, width, height, row, tap - anchor_x);
        horizontal[(size_t)row * (size_t)width] = sum;
        for (col = 1; col < width; col++) {
            sum += (unsigned int)vizion_rank_sample(src, width, height, row, col + mask_width - 1 - anchor_x);
            sum -= (unsigned int)vizion_rank_sample(src, width, height, row, col - 1 - anchor_x);
            horizontal[(size_t)row * (size_t)width + col] = sum;
        }
    }
    for (col = 0; col + 8 <= width; col += 8) {
        __m256i sum = _mm256_setzero_si256();
        __m256i need = _mm256_set1_epi32(rank);
        int tap;
        int y;
        for (tap = 0; tap < mask_height; tap++)
            sum = _mm256_add_epi32(sum, vizion_load8_sum(horizontal, width, height, tap - anchor_y, col));
        {
            unsigned int packed[8];
            __m256i keep = _mm256_cmpgt_epi32(sum, _mm256_sub_epi32(need, _mm256_set1_epi32(1)));
            _mm256_storeu_si256((__m256i*)packed, keep);
            for (y = 0; y < 8; y++)
                dst[col + y] = packed[y] ? 255 : 0;
        }
        for (y = 1; y < height; y++) {
            sum = _mm256_add_epi32(sum, vizion_load8_sum(horizontal, width, height, y + mask_height - 1 - anchor_y, col));
            sum = _mm256_sub_epi32(sum, vizion_load8_sum(horizontal, width, height, y - 1 - anchor_y, col));
            {
                unsigned int packed[8];
                __m256i keep = _mm256_cmpgt_epi32(sum, _mm256_sub_epi32(need, _mm256_set1_epi32(1)));
                _mm256_storeu_si256((__m256i*)packed, keep);
                for (tap = 0; tap < 8; tap++)
                    dst[(size_t)y * (size_t)width + col + tap] = packed[tap] ? 255 : 0;
            }
        }
    }
    for (; col < width; col++) {
        unsigned int sum = 0;
        int tap;
        for (tap = 0; tap < mask_height; tap++) {
            int yy = tap - anchor_y;
            if ((unsigned)yy < (unsigned)height)
                sum += horizontal[(size_t)yy * (size_t)width + col];
        }
        dst[col] = sum >= (unsigned int)rank ? 255 : 0;
        for (row = 1; row < height; row++) {
            int incoming = row + mask_height - 1 - anchor_y;
            int outgoing = row - 1 - anchor_y;
            if ((unsigned)incoming < (unsigned)height)
                sum += horizontal[(size_t)incoming * (size_t)width + col];
            if ((unsigned)outgoing < (unsigned)height)
                sum -= horizontal[(size_t)outgoing * (size_t)width + col];
            dst[(size_t)row * (size_t)width + col] = sum >= (unsigned int)rank ? 255 : 0;
        }
    }
    free(horizontal);
    return 0;
}
