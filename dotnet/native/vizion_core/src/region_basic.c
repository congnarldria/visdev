#include "vizion_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 區域交集聯集補集、產生矩形圓、依行程塗灰。遮罩運算走 SSE2 或 AVX2。 */

void vizion_mask_and_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_or_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_not_sse2(const uint8_t* src, uint8_t* dst, int count);
void vizion_paint_run_sse2(uint8_t* row, int length, uint8_t gray);
void vizion_mask_and_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_or_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_not_avx2(const uint8_t* src, uint8_t* dst, int count);
void vizion_paint_run_avx2(uint8_t* row, int length, uint8_t gray);
void vizion_mask_andnot_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_andnot_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);

static void vizion_fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    memset(mask, 0, (size_t)width * (size_t)height);
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if ((unsigned)row >= (unsigned)height)
            continue;
        if (start < 0) {
            length += start;
            start = 0;
        }
        if (start + length > width)
            length = width - start;
        for (step = 0; step < length; step++)
            mask[(size_t)row * (size_t)width + start + step] = 255;
    }
}

static void vizion_mask_andnot_scalar(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i;
    for (i = 0; i < count; i++)
        dst[i] = left[i] && !right[i] ? 255 : 0;
}

static void vizion_mask_and_scalar(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i;
    for (i = 0; i < count; i++)
        dst[i] = left[i] && right[i] ? 255 : 0;
}

static void vizion_mask_or_scalar(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i;
    for (i = 0; i < count; i++)
        dst[i] = left[i] || right[i] ? 255 : 0;
}

static void vizion_mask_not_scalar(const uint8_t* src, uint8_t* dst, int count)
{
    int i;
    for (i = 0; i < count; i++)
        dst[i] = src[i] ? 0 : 255;
}

static void vizion_mask_and(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_mask_and_avx2(left, right, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_mask_and_sse2(left, right, dst, count);
    else
        vizion_mask_and_scalar(left, right, dst, count);
}

static void vizion_mask_or(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_mask_or_avx2(left, right, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_mask_or_sse2(left, right, dst, count);
    else
        vizion_mask_or_scalar(left, right, dst, count);
}

static void vizion_mask_not(const uint8_t* src, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_mask_not_avx2(src, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_mask_not_sse2(src, dst, count);
    else
        vizion_mask_not_scalar(src, dst, count);
}

static void vizion_mask_andnot(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_mask_andnot_avx2(left, right, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_mask_andnot_sse2(left, right, dst, count);
    else
        vizion_mask_andnot_scalar(left, right, dst, count);
}

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static int vizion_mask_pair_runs(
    const int* left_rows, const int* left_columns, const int* left_lengths, int left_count,
    const int* right_rows, const int* right_columns, const int* right_lengths, int right_count,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    uint8_t* merged = 0;
    int pixels;
    int code = -1;
    if (width < 1 || height < 1 || !left_rows || !left_columns || !left_lengths || !right_rows || !right_columns || !right_lengths)
        return -1;
    if (left_count < 0 || right_count < 0 || (unsigned)mode > 2u)
        return -1;
    if (!written)
        return -1;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    merged = (uint8_t*)malloc((size_t)pixels);
    if (!left || !right || !merged) {
        code = -1;
        goto done;
    }
    vizion_fill_mask(left, width, height, left_rows, left_columns, left_lengths, left_count);
    vizion_fill_mask(right, width, height, right_rows, right_columns, right_lengths, right_count);
    if (mode == 0)
        vizion_mask_and(left, right, merged, pixels);
    else if (mode == 1)
        vizion_mask_or(left, right, merged, pixels);
    else
        vizion_mask_andnot(left, right, merged, pixels);
    code = vizion_mask_runs(merged, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(left);
    free(right);
    free(merged);
    return code;
}

/* 交集、聯集或相減後再收成行程。mode 0 交集 1 聯集 2 相減。 */
int vizion_region_combine(
    const int* left_rows, const int* left_columns, const int* left_lengths, int left_count,
    const int* right_rows, const int* right_columns, const int* right_lengths, int right_count,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int count = 0;
    int code;
    if (!written)
        return -1;
    *written = 0;
    code = vizion_mask_pair_runs(left_rows, left_columns, left_lengths, left_count, right_rows, right_columns, right_lengths, right_count, width, height, mode, 0, 0, 0, 0, &count);
    if (code != 0)
        return code;
    if (!out_rows || !out_columns || !out_lengths) {
        *written = count;
        return 0;
    }
    return vizion_mask_pair_runs(left_rows, left_columns, left_lengths, left_count, right_rows, right_columns, right_lengths, right_count, width, height, mode, out_rows, out_columns, out_lengths, capacity, written);
}

/* 在同一畫布上把前景與背景對調。 */
int vizion_region_complement(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    uint8_t* inverted = 0;
    int pixels;
    int need;
    int code = -1;
    if (width < 1 || height < 1 || count < 0 || !rows || !columns || !lengths || !written)
        return -1;
    *written = 0;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    inverted = (uint8_t*)malloc((size_t)pixels);
    if (!mask || !inverted)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    vizion_mask_not(mask, inverted, pixels);
    code = vizion_mask_runs(inverted, width, height, 0, 0, 0, 0, &need);
    if (code != 0)
        goto done;
    if (!out_rows || !out_columns || !out_lengths) {
        *written = need;
        code = 0;
        goto done;
    }
    code = vizion_mask_runs(inverted, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(mask);
    free(inverted);
    return code;
}

/* 產生軸對齊矩形區域的行程。 */
int vizion_region_gen_rect(
    int row1, int column1, int row2, int column2, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int top;
    int left;
    int bottom;
    int right;
    int row;
    int need;
    if (row2 < row1 || column2 < column1 || width < 1 || height < 1 || !written)
        return -1;
    *written = 0;
    top = row1 < 0 ? 0 : row1;
    left = column1 < 0 ? 0 : column1;
    bottom = row2 >= height ? height - 1 : row2;
    right = column2 >= width ? width - 1 : column2;
    if (bottom < top || right < left)
        return 0;
    need = bottom - top + 1;
    if (!out_rows || !out_columns || !out_lengths) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    for (row = top; row <= bottom; row++) {
        int index = row - top;
        out_rows[index] = row;
        out_columns[index] = left;
        out_lengths[index] = right - left + 1;
    }
    *written = need;
    return 0;
}

/* 產生實心圓形區域的行程。 */
int vizion_region_gen_circle(
    int row, int column, int radius, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    int r;
    int radius_sq;
    int code = -1;
    if (width < 1 || height < 1 || radius < 0 || !written)
        return -1;
    *written = 0;
    radius_sq = radius * radius;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    for (r = -radius; r <= radius; r++) {
        int y = row + r;
        int x;
        if ((unsigned)y >= (unsigned)height)
            continue;
        for (x = -radius; x <= radius; x++) {
            int c = column + x;
            if ((unsigned)c >= (unsigned)width)
                continue;
            if (r * r + x * x <= radius_sq)
                mask[(size_t)y * (size_t)width + c] = 255;
        }
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

static void vizion_paint_span(uint8_t* row, int length, uint8_t gray)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_paint_run_avx2(row, length, gray);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_paint_run_sse2(row, length, gray);
    else
        memset(row, gray, (size_t)length);
}

static uint8_t vizion_on(const uint8_t* mask, int width, int height, int row, int column)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return 0;
    return mask[(size_t)row * (size_t)width + column] ? 255 : 0;
}

static int vizion_margin_runs(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    uint8_t* edge = 0;
    int row;
    int col;
    int code = -1;
    if (!written)
        return -1;
    *written = 0;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    edge = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !edge)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    memset(edge, 0, (size_t)width * (size_t)height);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            size_t index = (size_t)row * (size_t)width + col;
            if (!mask[index])
                continue;
            if (vizion_on(mask, width, height, row - 1, col) == 0
                || vizion_on(mask, width, height, row + 1, col) == 0
                || vizion_on(mask, width, height, row, col - 1) == 0
                || vizion_on(mask, width, height, row, col + 1) == 0)
                edge[index] = 255;
        }
    }
    code = vizion_mask_runs(edge, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(mask);
    free(edge);
    return code;
}

/* kind 0 填滿、1 只畫一像素外框。channels 為 1 或 3。 */
int vizion_paint_region_runs(
    uint8_t* pixels, int width, int height, int channels,
    const int* rows, const int* columns, const int* lengths, int count,
    int gray, int kind)
{
    int index;
    uint8_t value;
    int* paint_rows = 0;
    int* paint_columns = 0;
    int* paint_lengths = 0;
    int paint_count = 0;
    int code = -1;
    if (!pixels || width < 1 || height < 1 || (channels != 1 && channels != 3) || count < 1 || !rows || !columns || !lengths)
        return -1;
    if (gray < 0)
        gray = 0;
    if (gray > 255)
        gray = 255;
    value = (uint8_t)gray;
    if (kind == 1) {
        paint_rows = (int*)malloc((size_t)count * sizeof(int) * 3);
        if (!paint_rows)
            return -1;
        paint_columns = paint_rows + count;
        paint_lengths = paint_columns + count;
        code = vizion_margin_runs(rows, columns, lengths, count, width, height, paint_rows, paint_columns, paint_lengths, count, &paint_count);
        if (code != 0) {
            free(paint_rows);
            return code;
        }
        rows = paint_rows;
        columns = paint_columns;
        lengths = paint_lengths;
        count = paint_count;
    }
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        if ((unsigned)row >= (unsigned)height)
            continue;
        if (start < 0) {
            length += start;
            start = 0;
        }
        if (start + length > width)
            length = width - start;
        if (length <= 0)
            continue;
        if (channels == 1) {
            vizion_paint_span(pixels + row * width + start, length, value);
        }
        else {
            int column;
            int offset = (row * width + start) * 3;
            for (column = 0; column < length; column++) {
                pixels[offset + column * 3] = value;
                pixels[offset + column * 3 + 1] = value;
                pixels[offset + column * 3 + 2] = value;
            }
        }
    }
    free(paint_rows);
    return 0;
}

int vizion_region_basic_selftest(void)
{
    static const int box_rows[] = {2, 3, 4};
    static const int box_cols[] = {2, 2, 2};
    static const int box_lens[] = {3, 3, 3};
    static const int dot_rows[] = {2};
    static const int dot_cols[] = {5};
    static const int dot_lens[] = {1};
    int out_rows[32];
    int out_cols[32];
    int out_lens[32];
    int written;
    uint8_t image[25];
    memset(image, 40, sizeof(image));
    if (vizion_region_combine(box_rows, box_cols, box_lens, 3, dot_rows, dot_cols, dot_lens, 1, 9, 9, 0, out_rows, out_cols, out_lens, 32, &written) != 0 || written != 0)
        return -1;
    if (vizion_region_combine(box_rows, box_cols, box_lens, 3, box_rows, box_cols, box_lens, 3, 9, 9, 0, out_rows, out_cols, out_lens, 32, &written) != 0 || written != 3)
        return -1;
    if (vizion_region_combine(box_rows, box_cols, box_lens, 3, dot_rows, dot_cols, dot_lens, 1, 9, 9, 1, out_rows, out_cols, out_lens, 32, &written) != 0 || written != 3)
        return -2;
    if (vizion_region_complement(dot_rows, dot_cols, dot_lens, 1, 5, 5, out_rows, out_cols, out_lens, 32, &written) != 0 || written < 5)
        return -3;
    if (vizion_region_gen_rect(1, 2, 3, 4, 8, 8, out_rows, out_cols, out_lens, 32, &written) != 0 || written != 3)
        return -4;
    if (vizion_region_gen_circle(4, 4, 2, 9, 9, out_rows, out_cols, out_lens, 32, &written) != 0 || written < 1)
        return -5;
    if (vizion_paint_region_runs(image, 5, 5, 1, box_rows, box_cols, box_lens, 3, 200, 0) != 0 || image[2 * 5 + 2] != 200 || image[0] != 40)
        return -6;
    return 0;
}