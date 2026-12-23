#include "vizion_core.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 依特徵填洞、剪端點、命中不中。遮罩運算走 SSE2 或 AVX2。 */

void vizion_mask_andnot_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_mask_andnot_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_prune_keep_sse2(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count);
void vizion_prune_keep_avx2(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count);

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

static void vizion_prune_keep_scalar(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count)
{
    int i;
    for (i = 0; i < count; i++)
        dst[i] = src[i] && neighbors[i] != 1 ? 255 : 0;
}

static void vizion_prune_keep(const uint8_t* src, const uint8_t* neighbors, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_prune_keep_avx2(src, neighbors, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_prune_keep_sse2(src, neighbors, dst, count);
    else
        vizion_prune_keep_scalar(src, neighbors, dst, count);
}

static uint8_t vizion_on(const uint8_t* mask, int width, int height, int row, int column)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return 0;
    return mask[(size_t)row * (size_t)width + column] ? 255 : 0;
}

static void vizion_neighbor8(const uint8_t* mask, uint8_t* neighbors, int width, int height)
{
    static const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int n = 0;
            int i;
            for (i = 0; i < 8; i++)
                n += vizion_on(mask, width, height, row + dr[i], col + dc[i]) ? 1 : 0;
            neighbors[(size_t)row * (size_t)width + col] = (uint8_t)n;
        }
    }
}

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static void vizion_flood_outside(const uint8_t* foreground, uint8_t* outside, int width, int height)
{
    int* stack;
    int top = 0;
    int pixels = width * height;
    int column;
    int row;
    stack = (int*)malloc((size_t)pixels * sizeof(int));
    if (!stack)
        return;
    memset(outside, 0, (size_t)pixels);
    for (column = 0; column < width; column++) {
        int top_at = column;
        int bot_at = (height - 1) * width + column;
        if (!foreground[top_at] && !outside[top_at]) {
            outside[top_at] = 1;
            stack[top++] = top_at;
        }
        if (!foreground[bot_at] && !outside[bot_at]) {
            outside[bot_at] = 1;
            stack[top++] = bot_at;
        }
    }
    for (row = 0; row < height; row++) {
        int left_at = row * width;
        int right_at = row * width + width - 1;
        if (!foreground[left_at] && !outside[left_at]) {
            outside[left_at] = 1;
            stack[top++] = left_at;
        }
        if (!foreground[right_at] && !outside[right_at]) {
            outside[right_at] = 1;
            stack[top++] = right_at;
        }
    }
    while (top > 0) {
        int at = stack[--top];
        int r = at / width;
        int c = at - r * width;
        int nr[4] = {r - 1, r + 1, r, r};
        int nc[4] = {c, c, c - 1, c + 1};
        int i;
        for (i = 0; i < 4; i++) {
            int nat;
            if ((unsigned)nr[i] >= (unsigned)height || (unsigned)nc[i] >= (unsigned)width)
                continue;
            nat = nr[i] * width + nc[i];
            if (foreground[nat] || outside[nat])
                continue;
            outside[nat] = 1;
            stack[top++] = nat;
        }
    }
    free(stack);
}

static double vizion_hole_perimeter(const uint8_t* mask, int width, int height)
{
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    int start_row = -1;
    int start_col = -1;
    int row;
    int col;
    int dir;
    int prev_row;
    int prev_col;
    int cur_row;
    int cur_col;
    double peri = 0;
    int guard = 0;
    int pixels = width * height;
    for (row = 0; row < height && start_row < 0; row++) {
        for (col = 0; col < width; col++) {
            if (mask[row * width + col]) {
                start_row = row;
                start_col = col;
                break;
            }
        }
    }
    if (start_row < 0)
        return 0;
    cur_row = start_row;
    cur_col = start_col;
    prev_row = start_row;
    prev_col = start_col - 1;
    dir = 0;
    do {
        int found = 0;
        int step;
        int back = (dir + 6) & 7;
        for (step = 0; step < 8; step++) {
            int look = (back + step) & 7;
            int nr = cur_row + dy[look];
            int nc = cur_col + dx[look];
            if ((unsigned)nr < (unsigned)height && (unsigned)nc < (unsigned)width && mask[nr * width + nc]) {
                peri += hypot((double)(nc - cur_col), (double)(nr - cur_row));
                prev_row = cur_row;
                prev_col = cur_col;
                cur_row = nr;
                cur_col = nc;
                dir = look;
                found = 1;
                break;
            }
        }
        if (!found)
            break;
        guard++;
        (void)prev_row;
        (void)prev_col;
    } while ((cur_row != start_row || cur_col != start_col) && guard < pixels * 4);
    return peri;
}

static double vizion_hole_feature(const uint8_t* mask, int width, int height, int feature)
{
    double area = 0;
    double sum_row = 0;
    double sum_col = 0;
    double mu20 = 0;
    double mu02 = 0;
    double mu11 = 0;
    double peri;
    double circ;
    double compact;
    double spread;
    double major;
    double minor;
    double ra;
    double rb;
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (!mask[row * width + col])
                continue;
            area += 1;
            sum_row += row;
            sum_col += col;
        }
    }
    if (feature == 0)
        return area;
    if (area <= 0)
        return 0;
    {
        double mean_row = sum_row / area;
        double mean_col = sum_col / area;
        for (row = 0; row < height; row++) {
            for (col = 0; col < width; col++) {
                double dr;
                double dc;
                if (!mask[row * width + col])
                    continue;
                dr = row - mean_row;
                dc = col - mean_col;
                mu20 += dc * dc;
                mu02 += dr * dr;
                mu11 += dc * dr;
            }
        }
    }
    peri = vizion_hole_perimeter(mask, width, height);
    circ = (peri <= 0 || area <= 0) ? 0 : (4 * 3.141592653589793 * area) / (peri * peri);
    if (circ > 1)
        circ = 1;
    compact = area <= 0 ? 0 : (peri * peri) / (4 * 3.141592653589793 * area);
    spread = hypot(mu20 - mu02, 2.0 * mu11);
    major = (mu20 + mu02 + spread) / area;
    minor = (mu20 + mu02 - spread) / area;
    if (major < 0)
        major = 0;
    if (minor < 0)
        minor = 0;
    ra = sqrt(2.0 * major);
    rb = sqrt(2.0 * minor);
    if (feature == 1)
        return circ;
    if (feature == 2)
        return compact;
    if (feature == 3)
        return ra;
    if (feature == 4)
        return rb;
    if (feature == 5)
        return rb > 1e-6 ? ra / rb : 0;
    return -1;
}

/* 只填特徵落在範圍裡、而且不連到影像邊緣的洞。 */
int vizion_fill_up_shape(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int feature, double min_value, double max_value,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* foreground;
    uint8_t* outside;
    uint8_t* holes;
    uint8_t* filled;
    uint8_t* one;
    int pixels;
    int hole_runs;
    int* hole_rows;
    int* hole_cols;
    int* hole_lens;
    int found;
    int* conn_rows;
    int* conn_cols;
    int* conn_lens;
    int* offsets;
    int* counts;
    int index;
    int code;
    if (!rows || !columns || !lengths || !written || width < 1 || height < 1 || count < 0)
        return -1;
    if (feature < 0 || feature > 5)
        return -1;
    if (max_value < min_value) {
        double swap = min_value;
        min_value = max_value;
        max_value = swap;
    }
    pixels = width * height;
    foreground = (uint8_t*)malloc((size_t)pixels);
    outside = (uint8_t*)malloc((size_t)pixels);
    holes = (uint8_t*)malloc((size_t)pixels);
    filled = (uint8_t*)malloc((size_t)pixels);
    one = (uint8_t*)malloc((size_t)pixels);
    if (!foreground || !outside || !holes || !filled || !one) {
        free(foreground);
        free(outside);
        free(holes);
        free(filled);
        free(one);
        return -1;
    }
    vizion_fill_mask(foreground, width, height, rows, columns, lengths, count);
    vizion_flood_outside(foreground, outside, width, height);
    vizion_mask_andnot(outside, foreground, holes, pixels);
    {
        int i;
        for (i = 0; i < pixels; i++)
            holes[i] = (!foreground[i] && !outside[i]) ? 255 : 0;
    }
    memcpy(filled, foreground, (size_t)pixels);
    code = vizion_mask_runs(holes, width, height, 0, 0, 0, 0, &hole_runs);
    if (code != 0 || hole_runs == 0) {
        code = vizion_mask_runs(filled, width, height, out_rows, out_columns, out_lengths, capacity, written);
        free(foreground);
        free(outside);
        free(holes);
        free(filled);
        free(one);
        return code;
    }
    hole_rows = (int*)malloc((size_t)hole_runs * sizeof(int));
    hole_cols = (int*)malloc((size_t)hole_runs * sizeof(int));
    hole_lens = (int*)malloc((size_t)hole_runs * sizeof(int));
    if (!hole_rows || !hole_cols || !hole_lens) {
        free(foreground);
        free(outside);
        free(holes);
        free(filled);
        free(one);
        free(hole_rows);
        free(hole_cols);
        free(hole_lens);
        return -1;
    }
    code = vizion_mask_runs(holes, width, height, hole_rows, hole_cols, hole_lens, hole_runs, &hole_runs);
    if (code != 0) {
        free(foreground);
        free(outside);
        free(holes);
        free(filled);
        free(one);
        free(hole_rows);
        free(hole_cols);
        free(hole_lens);
        return code;
    }
    conn_rows = (int*)malloc((size_t)hole_runs * sizeof(int));
    conn_cols = (int*)malloc((size_t)hole_runs * sizeof(int));
    conn_lens = (int*)malloc((size_t)hole_runs * sizeof(int));
    offsets = (int*)malloc((size_t)hole_runs * sizeof(int));
    counts = (int*)malloc((size_t)hole_runs * sizeof(int));
    if (!conn_rows || !conn_cols || !conn_lens || !offsets || !counts) {
        free(foreground);
        free(outside);
        free(holes);
        free(filled);
        free(one);
        free(hole_rows);
        free(hole_cols);
        free(hole_lens);
        free(conn_rows);
        free(conn_cols);
        free(conn_lens);
        free(offsets);
        free(counts);
        return -1;
    }
    found = vizion_connection8(hole_rows, hole_cols, hole_lens, hole_runs, height, conn_rows, conn_cols, conn_lens, offsets, counts);
    if (found < 0) {
        free(foreground);
        free(outside);
        free(holes);
        free(filled);
        free(one);
        free(hole_rows);
        free(hole_cols);
        free(hole_lens);
        free(conn_rows);
        free(conn_cols);
        free(conn_lens);
        free(offsets);
        free(counts);
        return -1;
    }
    for (index = 0; index < found; index++) {
        double value;
        vizion_fill_mask(one, width, height, conn_rows + offsets[index], conn_cols + offsets[index], conn_lens + offsets[index], counts[index]);
        value = vizion_hole_feature(one, width, height, feature);
        if (value >= min_value && value <= max_value) {
            int i;
            for (i = 0; i < pixels; i++)
                if (one[i])
                    filled[i] = 255;
        }
    }
    code = vizion_mask_runs(filled, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(foreground);
    free(outside);
    free(holes);
    free(filled);
    free(one);
    free(hole_rows);
    free(hole_cols);
    free(hole_lens);
    free(conn_rows);
    free(conn_cols);
    free(conn_lens);
    free(offsets);
    free(counts);
    return code;
}

static int vizion_emit_objects(
    uint8_t** masks, int obj_n, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written, int* object_run_counts)
{
    int total = 0;
    int index;
    int code;
    *written = 0;
    for (index = 0; index < obj_n; index++) {
        int count = 0;
        code = vizion_mask_runs(masks[index], width, height, 0, 0, 0, 0, &count);
        if (code != 0)
            return code;
        if (object_run_counts)
            object_run_counts[index] = count;
        total += count;
    }
    *written = total;
    if (!out_rows)
        return 0;
    if (total > capacity)
        return -2;
    total = 0;
    for (index = 0; index < obj_n; index++) {
        int count = 0;
        code = vizion_mask_runs(masks[index], width, height, 0, 0, 0, 0, &count);
        if (code != 0)
            return code;
        if (object_run_counts)
            object_run_counts[index] = count;
        code = vizion_mask_runs(masks[index], width, height, out_rows + total, out_columns + total, out_lengths + total, count, &count);
        if (code != 0)
            return code;
        total += count;
    }
    return 0;
}

/* 每一輪拿掉只有一個八鄰居的端點。單獨一點留著。 */
int vizion_region_prune(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* object_offsets, const int* object_counts, int object_n,
    int width, int height, int iterations,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* object_run_counts)
{
    uint8_t** masks;
    uint8_t* neighbors;
    uint8_t* next;
    int pixels;
    int index;
    int step;
    int code = 0;
    (void)run_count;
    if (!rows || !columns || !lengths || !object_offsets || !object_counts || !written || width < 1 || height < 1)
        return -1;
    if (object_n < 1 || iterations < 0 || iterations > 100)
        return -1;
    pixels = width * height;
    masks = (uint8_t**)malloc((size_t)object_n * sizeof(uint8_t*));
    neighbors = (uint8_t*)malloc((size_t)pixels);
    next = (uint8_t*)malloc((size_t)pixels);
    if (!masks || !neighbors || !next) {
        free(masks);
        free(neighbors);
        free(next);
        return -1;
    }
    for (index = 0; index < object_n; index++) {
        masks[index] = (uint8_t*)calloc((size_t)pixels, 1);
        if (!masks[index]) {
            int cleanup;
            for (cleanup = 0; cleanup < index; cleanup++)
                free(masks[cleanup]);
            free(masks);
            free(neighbors);
            free(next);
            return -1;
        }
        vizion_fill_mask(masks[index], width, height, rows + object_offsets[index], columns + object_offsets[index], lengths + object_offsets[index], object_counts[index]);
        for (step = 0; step < iterations; step++) {
            vizion_neighbor8(masks[index], neighbors, width, height);
            vizion_prune_keep(masks[index], neighbors, next, pixels);
            memcpy(masks[index], next, (size_t)pixels);
        }
    }
    code = vizion_emit_objects(masks, object_n, width, height, out_rows, out_columns, out_lengths, capacity, written, object_run_counts);
    for (index = 0; index < object_n; index++)
        free(masks[index]);
    free(masks);
    free(neighbors);
    free(next);
    return code;
}

/* 前景結構對上區域、背景結構對上區域外。 */
int vizion_region_hitmiss(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const int8_t* kernel, int kernel_height, int kernel_width,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src;
    uint8_t* dst;
    int ay;
    int ax;
    int row;
    int col;
    int pixels;
    int code;
    if (!rows || !columns || !lengths || !written || !kernel || width < 1 || height < 1 || count < 0)
        return -1;
    if (kernel_height < 1 || kernel_width < 1)
        return -1;
    pixels = width * height;
    src = (uint8_t*)malloc((size_t)pixels);
    dst = (uint8_t*)calloc((size_t)pixels, 1);
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    ay = kernel_height / 2;
    ax = kernel_width / 2;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int keep = 1;
            int ky;
            for (ky = 0; ky < kernel_height && keep; ky++) {
                int kx;
                for (kx = 0; kx < kernel_width; kx++) {
                    int need = kernel[ky * kernel_width + kx];
                    int on;
                    if (need == 0)
                        continue;
                    on = vizion_on(src, width, height, row + ky - ay, col + kx - ax) ? 1 : 0;
                    if ((need > 0 && !on) || (need < 0 && on)) {
                        keep = 0;
                        break;
                    }
                }
            }
            dst[row * width + col] = keep ? 255 : 0;
        }
    }
    code = vizion_mask_runs(dst, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(src);
    free(dst);
    return code;
}

int vizion_region_shape_selftest(void)
{
    int rows[4] = {1, 2, 3, 4};
    int cols[4] = {1, 1, 1, 1};
    int lens[4] = {4, 1, 1, 4};
    int out_rows[16];
    int out_cols[16];
    int out_lens[16];
    int written = 0;
    int8_t kernel[9] = {-1, -1, -1, -1, 1, -1, -1, -1, -1};
    int offsets[1] = {0};
    int counts[1] = {1};
    int line_rows[1] = {2};
    int line_cols[1] = {1};
    int line_lens[1] = {5};
    int run_counts[1];
    if (vizion_fill_up_shape(rows, cols, lens, 4, 6, 6, 0, 1, 99, out_rows, out_cols, out_lens, 16, &written) != 0 || written < 4)
        return 1;
    if (vizion_region_hitmiss(line_rows, line_cols, line_lens, 1, 7, 5, kernel, 3, 3, out_rows, out_cols, out_lens, 16, &written) != 0)
        return 2;
    if (vizion_region_prune(line_rows, line_cols, line_lens, 1, offsets, counts, 1, 7, 5, 1, out_rows, out_cols, out_lens, 16, &written, run_counts) != 0 || written < 1)
        return 3;
    return 0;
}
