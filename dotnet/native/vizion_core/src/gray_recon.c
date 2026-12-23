#include "vizion_core.h"

#include <stdlib.h>
#include <string.h>

/* 正方形開閉運算後沿原圖重建。亮點統計走頂帽或底帽。重建長回來的像素比重建前更亮。 */

int vizion_gray_rect(const uint8_t* src, uint8_t* dst, int width, int height, int mask_height, int mask_width, int dilate);

void vizion_gray_clamp_sse2(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward);
void vizion_gray_clamp_avx2(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward);
void vizion_gray_gain_sse2(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count);
void vizion_gray_gain_avx2(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count);
void vizion_gray_pit_sse2(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count);
void vizion_gray_pit_avx2(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count);

static void vizion_gray_clamp_scalar(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward)
{
    int i;
    for (i = 0; i < count; i++) {
        if (upward)
            dst[i] = moved[i] < mask[i] ? moved[i] : mask[i];
        else
            dst[i] = moved[i] > mask[i] ? moved[i] : mask[i];
    }
}

static void vizion_gray_gain_scalar(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        uint8_t on = restored[i] > opened[i] ? 255 : 0;
        if (domain && !domain[i])
            on = 0;
        mask[i] = on;
    }
}

static void vizion_gray_pit_scalar(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        uint8_t on = closed[i] > restored[i] ? 255 : 0;
        if (domain && !domain[i])
            on = 0;
        mask[i] = on;
    }
}

static void vizion_gray_clamp(const uint8_t* moved, const uint8_t* mask, uint8_t* dst, int count, int upward)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_gray_clamp_avx2(moved, mask, dst, count, upward);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_gray_clamp_sse2(moved, mask, dst, count, upward);
    else
        vizion_gray_clamp_scalar(moved, mask, dst, count, upward);
}

static void vizion_gray_gain_mask(const uint8_t* opened, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_gray_gain_avx2(opened, restored, domain, mask, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_gray_gain_sse2(opened, restored, domain, mask, count);
    else
        vizion_gray_gain_scalar(opened, restored, domain, mask, count);
}

static void vizion_gray_pit_mask(const uint8_t* closed, const uint8_t* restored, const uint8_t* domain, uint8_t* mask, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_gray_pit_avx2(closed, restored, domain, mask, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_gray_pit_sse2(closed, restored, domain, mask, count);
    else
        vizion_gray_pit_scalar(closed, restored, domain, mask, count);
}

static int vizion_odd_size(int size)
{
    return size >= 1 && (size & 1) != 0;
}

static int vizion_clip_run(int width, int height, int* row, int* start, int* length)
{
    if ((unsigned)*row >= (unsigned)height)
        return 0;
    if (*start < 0) {
        *length += *start;
        *start = 0;
    }
    if (*start + *length > width)
        *length = width - *start;
    return *length > 0;
}

/* 先用正方形侵蝕或膨脹，再以 3x3 沿著原圖長回去。 */
int vizion_gray_reconstruct(const uint8_t* src, uint8_t* dst, int width, int height, int size, int closing)
{
    int pixels;
    int limit;
    int step;
    uint8_t* current;
    uint8_t* moved;
    uint8_t* next;
    if (!src || !dst || width < 1 || height < 1 || !vizion_odd_size(size))
        return -1;
    pixels = width * height;
    current = (uint8_t*)malloc((size_t)pixels);
    moved = (uint8_t*)malloc((size_t)pixels);
    next = (uint8_t*)malloc((size_t)pixels);
    if (!current || !moved || !next) {
        free(current);
        free(moved);
        free(next);
        return -1;
    }
    if (vizion_gray_rect(src, current, width, height, size, size, closing ? 1 : 0) != 0) {
        free(current);
        free(moved);
        free(next);
        return -1;
    }
    limit = width + height;
    for (step = 0; step < limit; step++) {
        if (vizion_gray_rect(current, moved, width, height, 3, 3, closing ? 0 : 1) != 0) {
            free(current);
            free(moved);
            free(next);
            return -1;
        }
        vizion_gray_clamp(moved, src, next, pixels, closing ? 0 : 1);
        if (memcmp(next, current, (size_t)pixels) == 0) {
            memcpy(dst, next, (size_t)pixels);
            free(current);
            free(moved);
            free(next);
            return 0;
        }
        memcpy(current, next, (size_t)pixels);
    }
    free(current);
    free(moved);
    free(next);
    return -1;
}

/* 區域行程裡的灰階取平均。定義域可為 NULL。空的區域回 -1。 */
int vizion_spot_mean(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double* mean)
{
    double sum = 0;
    int used = 0;
    int index;
    if (!hat || !rows || !columns || !lengths || !mean || width < 1 || height < 1 || count < 0)
        return -1;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if (!vizion_clip_run(width, height, &row, &start, &length))
            continue;
        for (step = 0; step < length; step++) {
            int col = start + step;
            if (domain && !domain[(size_t)row * (size_t)width + col])
                continue;
            sum += hat[(size_t)row * (size_t)width + col];
            used++;
        }
    }
    if (used == 0)
        return -1;
    *mean = sum / used;
    return 0;
}

/* 區域裡最高的灰階。一樣高時留列最小、再來行最小。 */
int vizion_spot_extreme(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, int* row_out, int* column_out, double* height_out)
{
    int found = 0;
    int best_row = 0;
    int best_col = 0;
    uint8_t best = 0;
    int index;
    if (!hat || !rows || !columns || !lengths || !row_out || !column_out || !height_out || width < 1 || height < 1 || count < 0)
        return -1;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if (!vizion_clip_run(width, height, &row, &start, &length))
            continue;
        for (step = 0; step < length; step++) {
            int col = start + step;
            uint8_t value;
            if (domain && !domain[(size_t)row * (size_t)width + col])
                continue;
            value = hat[(size_t)row * (size_t)width + col];
            if (!found || value > best || (value == best && (row < best_row || (row == best_row && col < best_col)))) {
                found = 1;
                best = value;
                best_row = row;
                best_col = col;
            }
        }
    }
    if (!found)
        return -1;
    *row_out = best_row;
    *column_out = best_col;
    *height_out = best;
    return 0;
}

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static void vizion_fill_runs(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count, const uint8_t* domain)
{
    int index;
    memset(mask, 0, (size_t)width * (size_t)height);
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if (!vizion_clip_run(width, height, &row, &start, &length))
            continue;
        for (step = 0; step < length; step++) {
            int col = start + step;
            if (domain && !domain[(size_t)row * (size_t)width + col])
                continue;
            mask[(size_t)row * (size_t)width + col] = 255;
        }
    }
}

/* 區域裡灰階落在下限和上限之間的像素。兩端都含。 */
int vizion_spot_band(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double low, double high,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int pixels;
    int i;
    int code;
    if (!hat || !rows || !columns || !lengths || !written || width < 1 || height < 1 || count < 0)
        return -1;
    if (high < low) {
        double swap = low;
        low = high;
        high = swap;
    }
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    if (!mask)
        return -1;
    vizion_fill_runs(mask, width, height, rows, columns, lengths, count, domain);
    for (i = 0; i < pixels; i++) {
        double value = hat[i];
        if (!mask[i] || value < low || value > high)
            mask[i] = 0;
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 區域行程裡 left 大於 right 的差加總。定義域可為 NULL。 */
int vizion_gain_volume(
    const uint8_t* left, const uint8_t* right, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double* volume)
{
    double sum = 0;
    int index;
    if (!left || !right || !rows || !columns || !lengths || !volume || width < 1 || height < 1 || count < 0)
        return -1;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if (!vizion_clip_run(width, height, &row, &start, &length))
            continue;
        for (step = 0; step < length; step++) {
            int col = start + step;
            int at;
            if (domain && !domain[(size_t)row * (size_t)width + col])
                continue;
            at = (int)left[(size_t)row * (size_t)width + col] - (int)right[(size_t)row * (size_t)width + col];
            if (at > 0)
                sum += at;
        }
    }
    *volume = sum;
    return 0;
}

/* 閉運算比重建更亮的像素收成行程。定義域可為 NULL。 */
int vizion_closing_gain(
    const uint8_t* closed, const uint8_t* restored, int width, int height, const uint8_t* domain,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int pixels;
    int code;
    if (!closed || !restored || !written || width < 1 || height < 1)
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    if (!mask)
        return -1;
    vizion_gray_pit_mask(closed, restored, domain, mask, pixels);
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 重建比開運算更亮的像素收成行程。定義域可為 NULL。 */
int vizion_opening_gain(
    const uint8_t* opened, const uint8_t* restored, int width, int height, const uint8_t* domain,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int pixels;
    int code;
    if (!opened || !restored || !written || width < 1 || height < 1)
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    if (!mask)
        return -1;
    vizion_gray_gain_mask(opened, restored, domain, mask, pixels);
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

int vizion_gray_recon_selftest(void)
{
    uint8_t src[16 * 12];
    uint8_t opened[16 * 12];
    uint8_t restored[16 * 12];
    uint8_t closed[16 * 12];
    uint8_t dark[16 * 12];
    uint8_t hat[25];
    uint8_t spot[25];
    uint8_t mask_a[16 * 12];
    uint8_t mask_b[16 * 12];
    uint8_t mid[16 * 12];
    int rows[8];
    int columns[8];
    int lengths[8];
    int written = 0;
    int row = 0;
    int col = 0;
    double mean = 0;
    double peak = 0;
    int i;
    int flags = vizion_cpu_flags();
    memset(src, 0, sizeof(src));
    for (row = 4; row <= 8; row++) {
        for (col = 4; col <= 8; col++)
            src[row * 16 + col] = 200;
    }
    for (col = 9; col <= 13; col++)
        src[6 * 16 + col] = 200;
    src[10 * 16 + 14] = 200;
    if (vizion_gray_rect(src, mid, 16, 12, 3, 3, 0) != 0
        || vizion_gray_rect(mid, opened, 16, 12, 3, 3, 1) != 0)
        return 1;
    if (opened[6 * 16 + 6] != 200 || opened[6 * 16 + 11] != 0 || opened[10 * 16 + 14] != 0)
        return 2;
    if (vizion_gray_reconstruct(src, restored, 16, 12, 3, 0) != 0)
        return 3;
    if (restored[6 * 16 + 6] != 200 || restored[6 * 16 + 11] != 200 || restored[10 * 16 + 14] != 0)
        return 4;
    if (vizion_gray_reconstruct(src, restored, 16, 12, 4, 0) == 0)
        return 5;
    memset(dark, 200, sizeof(dark));
    for (row = 4; row <= 8; row++) {
        for (col = 4; col <= 8; col++)
            dark[row * 16 + col] = 0;
    }
    for (col = 9; col <= 13; col++)
        dark[6 * 16 + col] = 0;
    dark[10 * 16 + 14] = 0;
    if (vizion_gray_rect(dark, mid, 16, 12, 3, 3, 1) != 0
        || vizion_gray_rect(mid, closed, 16, 12, 3, 3, 0) != 0)
        return 6;
    if (closed[6 * 16 + 6] != 0 || closed[6 * 16 + 11] != 200 || closed[10 * 16 + 14] != 200)
        return 7;
    if (vizion_gray_reconstruct(dark, restored, 16, 12, 3, 1) != 0)
        return 8;
    if (restored[6 * 16 + 11] != 0 || restored[10 * 16 + 14] != 200)
        return 9;
    if (vizion_gray_reconstruct(src, restored, 16, 12, 3, 0) != 0)
        return 10;
    if (vizion_opening_gain(opened, restored, 16, 12, 0, 0, 0, 0, 0, &written) != 0 || written != 1)
        return 11;
    if (vizion_opening_gain(opened, restored, 16, 12, 0, 0, 0, 0, 0, &written) != 0 || written != 1)
        return 12;
    if (vizion_opening_gain(opened, restored, 16, 12, 0, rows, columns, lengths, 8, &written) != 0)
        return 13;
    if (written != 1 || rows[0] != 6 || columns[0] != 9 || lengths[0] != 5)
        return 14;
    vizion_gray_gain_scalar(opened, restored, 0, mask_a, 16 * 12);
    vizion_gray_gain_mask(opened, restored, 0, mask_b, 16 * 12);
    if (memcmp(mask_a, mask_b, sizeof(mask_a)) != 0)
        return 15;
    if ((flags & VIZION_CPU_SSE2)) {
        vizion_gray_gain_sse2(opened, restored, 0, mask_b, 16 * 12);
        if (memcmp(mask_a, mask_b, sizeof(mask_a)) != 0)
            return 16;
    }
    if ((flags & VIZION_CPU_AVX2)) {
        vizion_gray_gain_avx2(opened, restored, 0, mask_b, 16 * 12);
        if (memcmp(mask_a, mask_b, sizeof(mask_a)) != 0)
            return 17;
    }
    memset(hat, 40, sizeof(hat));
    hat[12] = 90;
    if (vizion_gray_spot(hat, spot, 5, 5, 3, 0) != 0)
        return 18;
    {
        int one_row[1] = {2};
        int one_col[1] = {2};
        int one_len[1] = {1};
        int box_row[3] = {1, 2, 3};
        int box_col[3] = {1, 1, 1};
        int box_len[3] = {3, 3, 3};
        if (vizion_spot_mean(spot, 5, 5, one_row, one_col, one_len, 1, 0, &mean) != 0 || mean != 50)
            return 19;
        if (vizion_spot_mean(spot, 5, 5, box_row, box_col, box_len, 3, 0, &mean) != 0 || mean != (50.0 / 9.0))
            return 20;
        if (vizion_spot_extreme(spot, 5, 5, box_row, box_col, box_len, 3, 0, &row, &col, &peak) != 0)
            return 21;
        if (row != 2 || col != 2 || peak != 50)
            return 22;
        if (vizion_spot_band(spot, 5, 5, box_row, box_col, box_len, 3, 0, 40, 50, 0, 0, 0, 0, &written) != 0 || written != 1)
            return 23;
        if (vizion_spot_band(spot, 5, 5, box_row, box_col, box_len, 3, 0, 50, 40, rows, columns, lengths, 8, &written) != 0)
            return 24;
        if (written != 1 || rows[0] != 2 || columns[0] != 2 || lengths[0] != 1)
            return 25;
    }
    for (i = 0; i < 16 * 12; i++) {
        uint8_t moved = (uint8_t)(i * 3);
        uint8_t limitv = (uint8_t)(200 - (i & 31));
        mask_a[i] = moved < limitv ? moved : limitv;
        src[i] = moved;
        opened[i] = limitv;
    }
    vizion_gray_clamp_scalar(src, opened, mask_b, 16 * 12, 1);
    if (memcmp(mask_a, mask_b, sizeof(mask_a)) != 0)
        return 26;
    vizion_gray_clamp(src, opened, mask_b, 16 * 12, 1);
    if (memcmp(mask_a, mask_b, sizeof(mask_a)) != 0)
        return 27;
    return 0;
}
