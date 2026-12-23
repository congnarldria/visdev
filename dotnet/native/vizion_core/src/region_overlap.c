#include "vizion_core.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* 重疊面積、聯集、差集與對稱差。計數走純量，避免像素次序漂移。 */

static int vizion_canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    return 1;
}

static int vizion_runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

static void vizion_fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    memset(mask, 0, (size_t)width * (size_t)height);
    if (count <= 0)
        return;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if ((unsigned)row >= (unsigned)height || length <= 0)
            continue;
        if (start < 0) {
            if (length <= -start)
                continue;
            length += start;
            start = 0;
        }
        if (start >= width)
            continue;
        if (length > width - start)
            length = width - start;
        for (step = 0; step < length; step++)
            mask[(size_t)row * (size_t)width + start + step] = 255;
    }
}

static int vizion_copy_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    int need = 0;
    int code = vizion_threshold_runs(mask, width, height, 1, 255, 0, 0, 0, 0, &need);
    if (code != 0)
        return code;
    if (!rows || !columns || !lengths) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static int vizion_count_on(const uint8_t* mask, int pixels)
{
    int index;
    int area = 0;
    for (index = 0; index < pixels; index++) {
        if (mask[index])
            area++;
    }
    return area;
}

/* 兩個區域的重疊、只在第一個、聯集與第一個的面積。空區域失敗。 */
int vizion_region_overlap(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* inter, int* only, int* union_area, int* area1)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    int pixels;
    int index;
    int hit = 0;
    int extra = 0;
    int joined = 0;
    int first = 0;
    int second = 0;
    int code = -1;
    if (!inter || !only || !union_area || !area1 || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    if (!left || !right)
        goto done;
    vizion_fill_mask(left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(right, width, height, rows2, columns2, lengths2, count2);
    for (index = 0; index < pixels; index++) {
        int one = left[index] != 0;
        int other = right[index] != 0;
        if (one)
            first++;
        if (other)
            second++;
        if (one && other)
            hit++;
        if (one && !other)
            extra++;
        if (one || other)
            joined++;
    }
    if (first == 0 || second == 0)
        goto done;
    *inter = hit;
    *only = extra;
    *union_area = joined;
    *area1 = first;
    code = 0;
done:
    free(left);
    free(right);
    return code;
}

/* 留下只在其中一邊的像素。兩邊都空時得到空行程。 */
int vizion_region_xor(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    uint8_t* out = 0;
    int pixels;
    int index;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    out = (uint8_t*)malloc((size_t)pixels);
    if (!left || !right || !out)
        goto done;
    vizion_fill_mask(left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(right, width, height, rows2, columns2, lengths2, count2);
    if (vizion_count_on(left, pixels) == 0 || vizion_count_on(right, pixels) == 0)
        goto done;
    for (index = 0; index < pixels; index++)
        out[index] = ((left[index] != 0) ^ (right[index] != 0)) ? 255 : 0;
    code = vizion_copy_runs(out, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(left);
    free(right);
    free(out);
    return code;
}

/* 自測重疊計數、對稱差、空區域與無效參數。 */
int vizion_region_overlap_selftest(void)
{
    int left_rows[5] = {1, 2, 3, 4, 5};
    int left_cols[5] = {1, 1, 1, 1, 1};
    int left_lens[5] = {5, 5, 5, 5, 5};
    int right_rows[5] = {1, 2, 3, 4, 5};
    int right_cols[5] = {3, 3, 3, 3, 3};
    int right_lens[5] = {5, 5, 5, 5, 5};
    int same_rows[5] = {1, 2, 3, 4, 5};
    int far_rows[2] = {8, 9};
    int far_cols[2] = {8, 8};
    int far_lens[2] = {2, 2};
    int inter = 0;
    int only = 0;
    int joined = 0;
    int area = 0;
    int out_rows[32];
    int out_cols[32];
    int out_lens[32];
    int written = 0;
    if (vizion_region_overlap(left_rows, left_cols, left_lens, 5, right_rows, right_cols, right_lens, 5, 10, 10, &inter, &only, &joined, &area) != 0)
        return 1;
    if (inter != 15 || only != 10 || joined != 35 || area != 25)
        return 2;
    if (vizion_region_overlap(left_rows, left_cols, left_lens, 5, same_rows, left_cols, left_lens, 5, 10, 10, &inter, &only, &joined, &area) != 0)
        return 3;
    if (inter != 25 || only != 0 || joined != 25 || area != 25)
        return 4;
    if (vizion_region_overlap(left_rows, left_cols, left_lens, 5, far_rows, far_cols, far_lens, 2, 10, 10, &inter, &only, &joined, &area) != 0)
        return 5;
    if (inter != 0 || only != 25 || joined != 29 || area != 25)
        return 6;
    if (vizion_region_overlap(0, 0, 0, 0, right_rows, right_cols, right_lens, 5, 10, 10, &inter, &only, &joined, &area) == 0)
        return 7;
    if (vizion_region_overlap(left_rows, left_cols, left_lens, 5, right_rows, right_cols, right_lens, 5, 0, 10, &inter, &only, &joined, &area) == 0)
        return 8;
    if (vizion_region_overlap(left_rows, left_cols, left_lens, 5, right_rows, right_cols, right_lens, 5, 10, 10, 0, &only, &joined, &area) == 0)
        return 9;
    if (vizion_region_xor(left_rows, left_cols, left_lens, 5, right_rows, right_cols, right_lens, 5, 10, 10, out_rows, out_cols, out_lens, 32, &written) != 0)
        return 10;
    if (written != 10)
        return 11;
    if (out_rows[0] != 1 || out_cols[0] != 1 || out_lens[0] != 2)
        return 12;
    if (out_rows[1] != 1 || out_cols[1] != 6 || out_lens[1] != 2)
        return 13;
    if (vizion_region_xor(left_rows, left_cols, left_lens, 5, same_rows, left_cols, left_lens, 5, 10, 10, out_rows, out_cols, out_lens, 32, &written) != 0 || written != 0)
        return 14;
    if (vizion_region_xor(0, 0, 0, 0, right_rows, right_cols, right_lens, 5, 10, 10, out_rows, out_cols, out_lens, 32, &written) == 0)
        return 15;
    if (vizion_region_xor(left_rows, left_cols, left_lens, 5, right_rows, right_cols, right_lens, 5, 10, 10, out_rows, out_cols, out_lens, 32, 0) == 0)
        return 16;
    return 0;
}
