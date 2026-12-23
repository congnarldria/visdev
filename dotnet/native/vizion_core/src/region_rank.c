#include "vizion_core.h"

#include <stdlib.h>
#include <string.h>

/* 視窗裡的前景達到 Rank 就留下。圖外當 0，偶數寬高不補成奇數，原點在 k/2。 */

int vizion_region_rank_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height, int rank);
int vizion_region_rank_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height, int rank);

static int vizion_rank_sample(const uint8_t* src, int width, int height, int row, int col)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)col >= (unsigned)width)
        return 0;
    return src[(size_t)row * (size_t)width + col] ? 1 : 0;
}

int vizion_region_rank_scalar(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height, int rank)
{
    unsigned int* horizontal;
    int anchor_x;
    int anchor_y;
    int row;
    int col;
    if (!src || !dst || width < 1 || height < 1 || mask_width < 1 || mask_height < 1 || rank < 1)
        return -1;
    if (rank > mask_width * mask_height)
        return -1;
    horizontal = (unsigned int*)malloc((size_t)width * (size_t)height * sizeof(unsigned int));
    if (!horizontal)
        return -1;
    anchor_x = mask_width / 2;
    anchor_y = mask_height / 2;
    for (row = 0; row < height; row++) {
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
    for (col = 0; col < width; col++) {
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

static int vizion_paint_runs(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    memset(mask, 0, (size_t)width * (size_t)height);
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int end = columns[index] + lengths[index] - 1;
        int col;
        if ((unsigned)row >= (unsigned)height)
            continue;
        if (start < 0)
            start = 0;
        if (end >= width)
            end = width - 1;
        for (col = start; col <= end; col++)
            mask[(size_t)row * (size_t)width + col] = 1;
    }
    return 0;
}

int vizion_region_rank_mask(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height, int rank)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        return vizion_region_rank_avx2(src, dst, width, height, mask_width, mask_height, rank);
    if (flags & VIZION_CPU_SELECTED_SSE2)
        return vizion_region_rank_sse2(src, dst, width, height, mask_width, mask_height, rank);
    return vizion_region_rank_scalar(src, dst, width, height, mask_width, mask_height, rank);
}

/* 區域排序濾波。Rank 為 1 接近膨脹，Rank 等於視窗面積接近侵蝕。 */
int vizion_region_rank(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int mask_width, int mask_height, int rank,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    uint8_t* ranked;
    int code;
    if (!written || !rows || !columns || !lengths || width < 1 || height < 1 || count < 0)
        return -1;
    if (mask_width < 1 || mask_height < 1 || rank < 1 || rank > mask_width * mask_height)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    ranked = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !ranked) {
        free(mask);
        free(ranked);
        return -1;
    }
    vizion_paint_runs(mask, width, height, rows, columns, lengths, count);
    code = vizion_region_rank_mask(mask, ranked, width, height, mask_width, mask_height, rank);
    if (code == 0)
        code = vizion_threshold_runs(ranked, width, height, 255, 255, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    free(ranked);
    return code;
}

static int vizion_rank_same(const uint8_t* left, const uint8_t* right, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        if (left[i] != right[i])
            return 0;
    }
    return 1;
}

int vizion_region_rank_selftest(void)
{
    int flags = vizion_cpu_flags();
    int widths[] = {1, 3, 4, 9, 17};
    int heights[] = {1, 3, 8};
    int kernels[] = {1, 2, 3, 4};
    int wi, hi, khi, kwi, rank, i;
    uint32_t state = 11;
    for (wi = 0; wi < 5; wi++) {
        for (hi = 0; hi < 3; hi++) {
            int width = widths[wi];
            int height = heights[hi];
            int pixels = width * height;
            uint8_t* src = (uint8_t*)malloc((size_t)pixels);
            uint8_t* naive = (uint8_t*)malloc((size_t)pixels);
            uint8_t* fast = (uint8_t*)malloc((size_t)pixels);
            if (!src || !naive || !fast) {
                free(src);
                free(naive);
                free(fast);
                return 1;
            }
            for (i = 0; i < pixels; i++) {
                state = state * 1664525u + 1013904223u;
                src[i] = (state >> 24) > 140 ? 1 : 0;
            }
            for (khi = 0; khi < 4; khi++) {
                for (kwi = 0; kwi < 4; kwi++) {
                    int window = kernels[khi] * kernels[kwi];
                    for (rank = 1; rank <= window; rank += window > 4 ? window - 1 : 1) {
                        if (vizion_region_rank_scalar(src, naive, width, height, kernels[kwi], kernels[khi], rank) != 0) {
                            free(src);
                            free(naive);
                            free(fast);
                            return 2;
                        }
                        if ((flags & VIZION_CPU_SSE2) && (vizion_region_rank_sse2(src, fast, width, height, kernels[kwi], kernels[khi], rank) != 0 || !vizion_rank_same(naive, fast, pixels))) {
                            free(src);
                            free(naive);
                            free(fast);
                            return 3;
                        }
                        if ((flags & VIZION_CPU_AVX2) && (vizion_region_rank_avx2(src, fast, width, height, kernels[kwi], kernels[khi], rank) != 0 || !vizion_rank_same(naive, fast, pixels))) {
                            free(src);
                            free(naive);
                            free(fast);
                            return 4;
                        }
                    }
                }
            }
            free(src);
            free(naive);
            free(fast);
        }
    }
    return 0;
}
