#include "vizion_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 裁切、二值化、距離、平移鏡像縮放。複製與填色走 SSE2 或 AVX2。 */

void vizion_copy_bytes_sse2(const uint8_t* src, uint8_t* dst, int count);
void vizion_fill_bytes_sse2(uint8_t* dst, int count, uint8_t value);
void vizion_clip_round_sse2(const float* src, uint8_t* dst, int count);
void vizion_copy_bytes_avx2(const uint8_t* src, uint8_t* dst, int count);
void vizion_fill_bytes_avx2(uint8_t* dst, int count, uint8_t value);
void vizion_clip_round_avx2(const float* src, uint8_t* dst, int count);

static void vizion_copy_bytes(const uint8_t* src, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_copy_bytes_avx2(src, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_copy_bytes_sse2(src, dst, count);
    else
        memcpy(dst, src, (size_t)count);
}

static void vizion_fill_bytes(uint8_t* dst, int count, uint8_t value)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_fill_bytes_avx2(dst, count, value);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_fill_bytes_sse2(dst, count, value);
    else
        memset(dst, value, (size_t)count);
}

static void vizion_clip_round(const float* src, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    int i;
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_clip_round_avx2(src, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_clip_round_sse2(src, dst, count);
    else {
        for (i = 0; i < count; i++) {
            float value = src[i];
            int rounded;
            if (!(value > 0.0f))
                dst[i] = 0;
            else if (value >= 255.0f)
                dst[i] = 255;
            else {
                rounded = (int)(value + 0.5f);
                dst[i] = (uint8_t)(rounded > 255 ? 255 : rounded);
            }
        }
    }
}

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

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static uint8_t vizion_clamp_byte(int value)
{
    if (value < 0)
        return 0;
    if (value > 255)
        return 255;
    return (uint8_t)value;
}

/* 依左上角與寬高複製像素。channels 為 1 或 3。 */
int vizion_crop_image(
    const uint8_t* src, int src_width, int src_height, int channels,
    int top, int left, int width, int height, uint8_t* dst)
{
    int row;
    int row_bytes;
    if (!src || !dst || src_width < 1 || src_height < 1 || width < 1 || height < 1)
        return -1;
    if (channels != 1 && channels != 3)
        return -1;
    if (top < 0 || left < 0 || top + height > src_height || left + width > src_width)
        return -1;
    row_bytes = width * channels;
    for (row = 0; row < height; row++) {
        const uint8_t* from = src + ((top + row) * src_width + left) * channels;
        vizion_copy_bytes(from, dst + row * row_bytes, row_bytes);
    }
    return 0;
}

/* 先填背景再把行程塗成前景。 */
int vizion_region_to_bin(
    uint8_t* dst, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    int foreground, int background)
{
    int index;
    uint8_t fg;
    uint8_t bg;
    if (!dst || width < 1 || height < 1 || count < 0)
        return -1;
    if (count > 0 && (!rows || !columns || !lengths))
        return -1;
    fg = vizion_clamp_byte(foreground);
    bg = vizion_clamp_byte(background);
    vizion_fill_bytes(dst, width * height, bg);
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
        if (length > 0)
            vizion_fill_bytes(dst + row * width + start, length, fg);
    }
    return 0;
}

static void vizion_dt_city(float* dist, int width, int height)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[row * width + col];
            if (col > 0 && dist[row * width + col - 1] + 1.0f < value)
                value = dist[row * width + col - 1] + 1.0f;
            if (row > 0 && dist[(row - 1) * width + col] + 1.0f < value)
                value = dist[(row - 1) * width + col] + 1.0f;
            dist[row * width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[row * width + col];
            if (col + 1 < width && dist[row * width + col + 1] + 1.0f < value)
                value = dist[row * width + col + 1] + 1.0f;
            if (row + 1 < height && dist[(row + 1) * width + col] + 1.0f < value)
                value = dist[(row + 1) * width + col] + 1.0f;
            dist[row * width + col] = value;
        }
    }
}

static void vizion_dt_chess(float* dist, int width, int height)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[row * width + col];
            if (col > 0 && dist[row * width + col - 1] + 1.0f < value)
                value = dist[row * width + col - 1] + 1.0f;
            if (row > 0) {
                if (dist[(row - 1) * width + col] + 1.0f < value)
                    value = dist[(row - 1) * width + col] + 1.0f;
                if (col > 0 && dist[(row - 1) * width + col - 1] + 1.0f < value)
                    value = dist[(row - 1) * width + col - 1] + 1.0f;
                if (col + 1 < width && dist[(row - 1) * width + col + 1] + 1.0f < value)
                    value = dist[(row - 1) * width + col + 1] + 1.0f;
            }
            dist[row * width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[row * width + col];
            if (col + 1 < width && dist[row * width + col + 1] + 1.0f < value)
                value = dist[row * width + col + 1] + 1.0f;
            if (row + 1 < height) {
                if (dist[(row + 1) * width + col] + 1.0f < value)
                    value = dist[(row + 1) * width + col] + 1.0f;
                if (col + 1 < width && dist[(row + 1) * width + col + 1] + 1.0f < value)
                    value = dist[(row + 1) * width + col + 1] + 1.0f;
                if (col > 0 && dist[(row + 1) * width + col - 1] + 1.0f < value)
                    value = dist[(row + 1) * width + col - 1] + 1.0f;
            }
            dist[row * width + col] = value;
        }
    }
}

static void vizion_dt1d(const float* f, int n, float* d, int* v, float* z)
{
    int k = 0;
    int q;
    v[0] = 0;
    z[0] = -1.0e20f;
    z[1] = 1.0e20f;
    for (q = 1; q < n; q++) {
        float s;
        int r = v[k];
        s = ((f[q] + (float)q * (float)q) - (f[r] + (float)r * (float)r)) / (2.0f * (float)(q - r));
        while (s <= z[k]) {
            k--;
            r = v[k];
            s = ((f[q] + (float)q * (float)q) - (f[r] + (float)r * (float)r)) / (2.0f * (float)(q - r));
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1.0e20f;
    }
    k = 0;
    for (q = 0; q < n; q++) {
        int r;
        while (z[k + 1] < (float)q)
            k++;
        r = v[k];
        d[q] = (float)(q - r) * (float)(q - r) + f[r];
    }
}

static int vizion_dt_euclid(float* dist, int width, int height)
{
    float* column = 0;
    float* work = 0;
    float* envelope = 0;
    int* sites = 0;
    int row;
    int col;
    int n = width > height ? width : height;
    column = (float*)malloc((size_t)n * sizeof(float));
    work = (float*)malloc((size_t)n * sizeof(float));
    envelope = (float*)malloc(((size_t)n + 1) * sizeof(float));
    sites = (int*)malloc((size_t)n * sizeof(int));
    if (!column || !work || !envelope || !sites) {
        free(column);
        free(work);
        free(envelope);
        free(sites);
        return -1;
    }
    for (col = 0; col < width; col++) {
        for (row = 0; row < height; row++)
            column[row] = dist[row * width + col];
        vizion_dt1d(column, height, work, sites, envelope);
        for (row = 0; row < height; row++)
            dist[row * width + col] = work[row];
    }
    for (row = 0; row < height; row++) {
        vizion_dt1d(dist + row * width, width, work, sites, envelope);
        memcpy(dist + row * width, work, (size_t)width * sizeof(float));
    }
    for (row = 0; row < height * width; row++)
        dist[row] = sqrtf(dist[row]);
    free(column);
    free(work);
    free(envelope);
    free(sites);
    return 0;
}

/* metric 0 歐氏、1 街區、2 棋盤。foreground 非 0 時區域距離為 0。 */
int vizion_distance_transform(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, int foreground, uint8_t* dst)
{
    uint8_t* mask = 0;
    float* dist = 0;
    int pixels;
    int index;
    int seeds = 0;
    int code = -1;
    if (!dst || width < 1 || height < 1 || count < 0 || (unsigned)metric > 2u)
        return -1;
    if (count > 0 && (!rows || !columns || !lengths))
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!mask || !dist)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    for (index = 0; index < pixels; index++) {
        int on = mask[index] != 0;
        int seed = foreground ? on : !on;
        dist[index] = seed ? 0.0f : 1.0e12f;
        seeds += seed;
    }
    if (seeds == 0) {
        vizion_fill_bytes(dst, pixels, 255);
        code = 0;
        goto done;
    }
    if (metric == 1)
        vizion_dt_city(dist, width, height);
    else if (metric == 2)
        vizion_dt_chess(dist, width, height);
    else if (vizion_dt_euclid(dist, width, height) != 0)
        goto done;
    vizion_clip_round(dist, dst, pixels);
    code = 0;
done:
    free(mask);
    free(dist);
    return code;
}

static int vizion_runs_from_mask(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    int need = 0;
    int code = vizion_mask_runs(mask, width, height, 0, 0, 0, 0, &need);
    if (code != 0)
        return code;
    if (!rows || !columns || !lengths) {
        *written = need;
        return 0;
    }
    return vizion_mask_runs(mask, width, height, rows, columns, lengths, capacity, written);
}

/* 平移行程，移出畫布的部分切掉。 */
int vizion_region_move(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int drow, int dcol,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src = 0;
    uint8_t* dst = 0;
    int row;
    int col;
    int code = -1;
    if (width < 1 || height < 1 || count < 0 || !written)
        return -1;
    if (count > 0 && (!rows || !columns || !lengths))
        return -1;
    *written = 0;
    src = (uint8_t*)malloc((size_t)width * (size_t)height);
    dst = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!src || !dst)
        goto done;
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    for (row = 0; row < height; row++) {
        int dest_row = row + drow;
        if ((unsigned)dest_row >= (unsigned)height)
            continue;
        for (col = 0; col < width; col++) {
            int dest_col = col + dcol;
            if ((unsigned)dest_col >= (unsigned)width)
                continue;
            if (src[row * width + col])
                dst[dest_row * width + dest_col] = 255;
        }
    }
    code = vizion_runs_from_mask(dst, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(src);
    free(dst);
    return code;
}

/* mode 0 上下、1 左右、2 轉置。轉置後寬高交換。 */
int vizion_region_mirror(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int mode,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src = 0;
    uint8_t* dst = 0;
    int dest_w;
    int dest_h;
    int row;
    int col;
    int code = -1;
    if (width < 1 || height < 1 || count < 0 || (unsigned)mode > 2u || !written || !out_width || !out_height)
        return -1;
    if (count > 0 && (!rows || !columns || !lengths))
        return -1;
    *written = 0;
    dest_w = mode == 2 ? height : width;
    dest_h = mode == 2 ? width : height;
    *out_width = dest_w;
    *out_height = dest_h;
    src = (uint8_t*)malloc((size_t)width * (size_t)height);
    dst = (uint8_t*)calloc((size_t)dest_w * (size_t)dest_h, 1);
    if (!src || !dst)
        goto done;
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int dest_row = row;
            int dest_col = col;
            if (!src[row * width + col])
                continue;
            if (mode == 0)
                dest_row = height - 1 - row;
            else if (mode == 1)
                dest_col = width - 1 - col;
            else {
                dest_row = col;
                dest_col = row;
            }
            dst[dest_row * dest_w + dest_col] = 255;
        }
    }
    code = vizion_runs_from_mask(dst, dest_w, dest_h, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(src);
    free(dst);
    return code;
}

/* 最近鄰縮放。輸出寬高至少 1。 */
int vizion_region_zoom(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double scale_width, double scale_height,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src = 0;
    uint8_t* dst = 0;
    int dest_w;
    int dest_h;
    int row;
    int col;
    int code = -1;
    if (width < 1 || height < 1 || count < 0 || !(scale_width > 0.0) || !(scale_height > 0.0) || !written || !out_width || !out_height)
        return -1;
    if (count > 0 && (!rows || !columns || !lengths))
        return -1;
    *written = 0;
    dest_w = (int)floor(width * scale_width + 0.5);
    dest_h = (int)floor(height * scale_height + 0.5);
    if (dest_w < 1)
        dest_w = 1;
    if (dest_h < 1)
        dest_h = 1;
    *out_width = dest_w;
    *out_height = dest_h;
    src = (uint8_t*)malloc((size_t)width * (size_t)height);
    dst = (uint8_t*)calloc((size_t)dest_w * (size_t)dest_h, 1);
    if (!src || !dst)
        goto done;
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    for (row = 0; row < dest_h; row++) {
        int src_row = (int)floor((double)row * (double)height / (double)dest_h);
        if (src_row >= height)
            src_row = height - 1;
        for (col = 0; col < dest_w; col++) {
            int src_col = (int)floor((double)col * (double)width / (double)dest_w);
            if (src_col >= width)
                src_col = width - 1;
            if (src[src_row * width + src_col])
                dst[row * dest_w + col] = 255;
        }
    }
    code = vizion_runs_from_mask(dst, dest_w, dest_h, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(src);
    free(dst);
    return code;
}

int vizion_region_xform_selftest(void)
{
    static const int box_rows[] = {2, 3, 4};
    static const int box_cols[] = {2, 2, 2};
    static const int box_lens[] = {3, 3, 3};
    uint8_t src[25];
    uint8_t dst[9];
    uint8_t bin[25];
    uint8_t dist[25];
    int out_rows[16];
    int out_cols[16];
    int out_lens[16];
    int written;
    int out_w;
    int out_h;
    int i;
    for (i = 0; i < 25; i++)
        src[i] = (uint8_t)i;
    if (vizion_crop_image(src, 5, 5, 1, 1, 1, 3, 3, dst) != 0 || dst[0] != 6 || dst[8] != 18)
        return -1;
    if (vizion_region_to_bin(bin, 5, 5, box_rows, box_cols, box_lens, 3, 200, 40) != 0 || bin[2 * 5 + 2] != 200 || bin[0] != 40)
        return -2;
    if (vizion_distance_transform(box_rows, box_cols, box_lens, 3, 5, 5, 2, 1, dist) != 0 || dist[3 * 5 + 3] != 0 || dist[0] == 0)
        return -3;
    if (vizion_region_move(box_rows, box_cols, box_lens, 3, 9, 9, 1, 0, out_rows, out_cols, out_lens, 16, &written) != 0 || written != 3 || out_rows[0] != 3)
        return -4;
    if (vizion_region_mirror(box_rows, box_cols, box_lens, 3, 5, 5, 0, &out_w, &out_h, out_rows, out_cols, out_lens, 16, &written) != 0 || written != 3 || out_rows[0] != 0)
        return -5;
    if (vizion_region_zoom(box_rows, box_cols, box_lens, 3, 5, 5, 2.0, 2.0, &out_w, &out_h, out_rows, out_cols, out_lens, 16, &written) != 0 || out_w != 10 || out_h != 10 || written < 1)
        return -6;
    return 0;
}