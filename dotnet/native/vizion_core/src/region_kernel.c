#include "vizion_core.h"

#include <stdlib.h>
#include <string.h>

/* 任意結構元素在遮罩上做區域形態學，原點在結構元素外框中心。骨架與交叉拆分也走這裡。 */

int vizion_region_rect(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int kernel_width, int kernel_height, int dilate,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

static int vizion_kernel_full_rect(const uint8_t* kernel, int kh, int kw)
{
    int y;
    int x;
    for (y = 0; y < kh; y++)
        for (x = 0; x < kw; x++)
            if (!kernel[y * kw + x])
                return 0;
    return 1;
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

static uint8_t vizion_sample(const uint8_t* mask, int width, int height, int row, int column)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return 0;
    return mask[(size_t)row * (size_t)width + column] ? 255 : 0;
}

/* 二元遮罩侵蝕，原點在結構元素中心，圖外當 0。 */
static void vizion_mask_erode(const uint8_t* src, uint8_t* dst, int width, int height, const uint8_t* kernel, int kh, int kw)
{
    int ay = kh / 2;
    int ax = kw / 2;
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int keep = 1;
            int ky;
            for (ky = 0; ky < kh && keep; ky++) {
                int kx;
                for (kx = 0; kx < kw; kx++) {
                    if (!kernel[ky * kw + kx])
                        continue;
                    if (!vizion_sample(src, width, height, row + ky - ay, col + kx - ax)) {
                        keep = 0;
                        break;
                    }
                }
            }
            dst[(size_t)row * (size_t)width + col] = keep ? 255 : 0;
        }
    }
}

/* 二元遮罩膨脹，原點在結構元素中心，圖外不寫入。 */
static void vizion_mask_dilate(const uint8_t* src, uint8_t* dst, int width, int height, const uint8_t* kernel, int kh, int kw)
{
    int ay = kh / 2;
    int ax = kw / 2;
    int pixels = width * height;
    int ky;
    int kx;
    memset(dst, 0, (size_t)pixels);
    for (ky = 0; ky < kh; ky++) {
        for (kx = 0; kx < kw; kx++) {
            int dy = ky - ay;
            int dx = kx - ax;
            int row;
            if (!kernel[ky * kw + kx])
                continue;
            for (row = 0; row < height; row++) {
                int col;
                int src_row = row - dy;
                if ((unsigned)src_row >= (unsigned)height)
                    continue;
                for (col = 0; col < width; col++) {
                    int src_col = col - dx;
                    if ((unsigned)src_col >= (unsigned)width)
                        continue;
                    if (src[(size_t)src_row * (size_t)width + src_col])
                        dst[(size_t)row * (size_t)width + col] = 255;
                }
            }
        }
    }
}

static void vizion_mask_open(const uint8_t* src, uint8_t* mid, uint8_t* dst, int width, int height, const uint8_t* kernel, int kh, int kw)
{
    vizion_mask_erode(src, mid, width, height, kernel, kh, kw);
    vizion_mask_dilate(mid, dst, width, height, kernel, kh, kw);
}

static void vizion_mask_close(const uint8_t* src, uint8_t* mid, uint8_t* dst, int width, int height, const uint8_t* kernel, int kh, int kw)
{
    vizion_mask_dilate(src, mid, width, height, kernel, kh, kw);
    vizion_mask_erode(mid, dst, width, height, kernel, kh, kw);
}

static int vizion_mask_runs_out(const uint8_t* mask, int width, int height, int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, out_rows, out_columns, out_lengths, capacity, written);
}

/* mode：0 侵蝕、1 膨脹、2 開、3 閉。 */
int vizion_region_kernel(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const uint8_t* kernel, int kernel_height, int kernel_width, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src;
    uint8_t* mid;
    uint8_t* dst;
    int pixels;
    int code;
    if (!rows || !columns || !lengths || !written || !kernel || width < 1 || height < 1 || count < 0)
        return -1;
    if (kernel_height < 1 || kernel_width < 1 || mode < 0 || mode > 3)
        return -1;
    if (vizion_kernel_full_rect(kernel, kernel_height, kernel_width) && (mode == 0 || mode == 1))
        return vizion_region_rect(rows, columns, lengths, count, width, height, kernel_width, kernel_height, mode == 1, out_rows, out_columns, out_lengths, capacity, written);
    pixels = width * height;
    src = (uint8_t*)malloc((size_t)pixels);
    mid = (uint8_t*)malloc((size_t)pixels);
    dst = (uint8_t*)malloc((size_t)pixels);
    if (!src || !mid || !dst) {
        free(src);
        free(mid);
        free(dst);
        return -1;
    }
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    if (mode == 0)
        vizion_mask_erode(src, dst, width, height, kernel, kernel_height, kernel_width);
    else if (mode == 1)
        vizion_mask_dilate(src, dst, width, height, kernel, kernel_height, kernel_width);
    else if (mode == 2)
        vizion_mask_open(src, mid, dst, width, height, kernel, kernel_height, kernel_width);
    else
        vizion_mask_close(src, mid, dst, width, height, kernel, kernel_height, kernel_width);
    code = vizion_mask_runs_out(dst, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(src);
    free(mid);
    free(dst);
    return code;
}

static int vizion_mask_count_on(const uint8_t* mask, int count)
{
    int n = 0;
    int i;
    for (i = 0; i < count; i++)
        if (mask[i])
            n++;
    return n;
}

/* 十字細化，得到單一區域骨架。 */
int vizion_region_skeleton(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    static const uint8_t cross[9] = {0, 255, 0, 255, 255, 255, 0, 255, 0};
    uint8_t* work;
    uint8_t* skel;
    uint8_t* opened;
    uint8_t* eroded;
    uint8_t* mid;
    int pixels;
    int i;
    int code;
    if (!rows || !columns || !lengths || !written || width < 1 || height < 1 || count < 0)
        return -1;
    pixels = width * height;
    work = (uint8_t*)malloc((size_t)pixels);
    skel = (uint8_t*)calloc((size_t)pixels, 1);
    opened = (uint8_t*)malloc((size_t)pixels);
    eroded = (uint8_t*)malloc((size_t)pixels);
    mid = (uint8_t*)malloc((size_t)pixels);
    if (!work || !skel || !opened || !eroded || !mid) {
        free(work);
        free(skel);
        free(opened);
        free(eroded);
        free(mid);
        return -1;
    }
    vizion_fill_mask(work, width, height, rows, columns, lengths, count);
    while (vizion_mask_count_on(work, pixels)) {
        vizion_mask_open(work, mid, opened, width, height, cross, 3, 3);
        for (i = 0; i < pixels; i++) {
            if (work[i] > opened[i])
                skel[i] = 255;
        }
        vizion_mask_erode(work, eroded, width, height, cross, 3, 3);
        if (vizion_mask_count_on(eroded, pixels) == vizion_mask_count_on(work, pixels))
            break;
        memcpy(work, eroded, (size_t)pixels);
    }
    code = vizion_mask_runs_out(skel, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(work);
    free(skel);
    free(opened);
    free(eroded);
    free(mid);
    return code;
}

static int vizion_neighbor_count(const uint8_t* mask, int width, int height, int row, int column)
{
    static const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    int n = 0;
    int i;
    for (i = 0; i < 8; i++)
        if (vizion_sample(mask, width, height, row + dr[i], column + dc[i]))
            n++;
    return n;
}

/* 交叉點拿掉後做八連通，輸出全部行程。 */
int vizion_region_split_skeleton(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    uint8_t* arms;
    int pixels;
    int row;
    int col;
    int arm_runs;
    int* arm_rows;
    int* arm_columns;
    int* arm_lengths;
    int found;
    int index;
    int total;
    int code;
    if (!rows || !columns || !lengths || !written || width < 1 || height < 1 || count < 0)
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    arms = (uint8_t*)malloc((size_t)pixels);
    if (!mask || !arms) {
        free(mask);
        free(arms);
        return -1;
    }
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            if (!mask[at]) {
                arms[at] = 0;
                continue;
            }
            arms[at] = vizion_neighbor_count(mask, width, height, row, col) >= 3 ? 0 : 255;
        }
    }
    code = vizion_threshold_runs(arms, width, height, 1, 255, 0, 0, 0, 0, &arm_runs);
    if (code != 0 || arm_runs == 0) {
        free(mask);
        free(arms);
        *written = 0;
        return code;
    }
    arm_rows = (int*)malloc((size_t)arm_runs * sizeof(int));
    arm_columns = (int*)malloc((size_t)arm_runs * sizeof(int));
    arm_lengths = (int*)malloc((size_t)arm_runs * sizeof(int));
    if (!arm_rows || !arm_columns || !arm_lengths) {
        free(mask);
        free(arms);
        free(arm_rows);
        free(arm_columns);
        free(arm_lengths);
        return -1;
    }
    code = vizion_threshold_runs(arms, width, height, 1, 255, arm_rows, arm_columns, arm_lengths, arm_runs, &arm_runs);
    if (code != 0) {
        free(mask);
        free(arms);
        free(arm_rows);
        free(arm_columns);
        free(arm_lengths);
        return code;
    }
    {
        int* conn_rows = (int*)malloc((size_t)arm_runs * sizeof(int));
        int* conn_columns = (int*)malloc((size_t)arm_runs * sizeof(int));
        int* conn_lengths = (int*)malloc((size_t)arm_runs * sizeof(int));
        int* offsets = (int*)malloc((size_t)arm_runs * sizeof(int));
        int* counts = (int*)malloc((size_t)arm_runs * sizeof(int));
        if (!conn_rows || !conn_columns || !conn_lengths || !offsets || !counts) {
            free(mask);
            free(arms);
            free(arm_rows);
            free(arm_columns);
            free(arm_lengths);
            free(conn_rows);
            free(conn_columns);
            free(conn_lengths);
            free(offsets);
            free(counts);
            return -1;
        }
        found = vizion_connection8(arm_rows, arm_columns, arm_lengths, arm_runs, height, conn_rows, conn_columns, conn_lengths, offsets, counts);
        if (found < 0) {
            free(mask);
            free(arms);
            free(arm_rows);
            free(arm_columns);
            free(arm_lengths);
            free(conn_rows);
            free(conn_columns);
            free(conn_lengths);
            free(offsets);
            free(counts);
            return -1;
        }
        total = 0;
        for (index = 0; index < found; index++)
            total += counts[index];
        *written = total;
        if (!out_rows) {
            code = 0;
        } else if (total > capacity) {
            code = -2;
        } else {
            int at = 0;
            for (index = 0; index < found; index++) {
                int run = counts[index];
                memcpy(out_rows + at, conn_rows + offsets[index], (size_t)run * sizeof(int));
                memcpy(out_columns + at, conn_columns + offsets[index], (size_t)run * sizeof(int));
                memcpy(out_lengths + at, conn_lengths + offsets[index], (size_t)run * sizeof(int));
                at += run;
            }
            code = 0;
        }
        free(conn_rows);
        free(conn_columns);
        free(conn_lengths);
        free(offsets);
        free(counts);
    }
    free(mask);
    free(arms);
    free(arm_rows);
    free(arm_columns);
    free(arm_lengths);
    return code;
}

int vizion_region_kernel_selftest(void)
{
    uint8_t cross_se[9] = {0, 1, 0, 1, 1, 1, 0, 1, 0};
    uint8_t dot[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    int rows[5] = {1, 2, 2, 2, 3};
    int cols[5] = {2, 1, 2, 3, 2};
    int lens[5] = {1, 1, 1, 1, 1};
    int out_rows[8];
    int out_cols[8];
    int out_lens[8];
    int written = 0;
    if (vizion_region_kernel(rows, cols, lens, 5, 5, 5, cross_se, 3, 3, 1, 0, 0, 0, 0, &written) != 0 || written < 1)
        return 1;
    if (vizion_region_kernel(rows, cols, lens, 5, 5, 5, dot, 3, 3, 0, out_rows, out_cols, out_lens, 8, &written) != 0)
        return 2;
    if (vizion_region_skeleton(rows, cols, lens, 5, 5, 5, out_rows, out_cols, out_lens, 8, &written) != 0 || written == 0)
        return 3;
    {
        int bar_rows[6] = {3, 0, 1, 2, 4, 5};
        int bar_cols[6] = {1, 3, 3, 3, 3, 3};
        int bar_lens[6] = {5, 1, 1, 1, 1, 1};
        if (vizion_region_split_skeleton(bar_rows, bar_cols, bar_lens, 6, 7, 7, out_rows, out_cols, out_lens, 8, &written) != 0 || written == 0)
            return 4;
    }
    return 0;
}