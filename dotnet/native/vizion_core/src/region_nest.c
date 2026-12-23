#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 包住關係。填洞、掃描與比較走純量，避免次序漂移。 */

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

static int vizion_mask_area(const uint8_t* mask, int pixels)
{
    int index;
    int area = 0;
    for (index = 0; index < pixels; index++) {
        if (mask[index])
            area++;
    }
    return area;
}

static int vizion_mask_bounds(const uint8_t* mask, int width, int height, int* top, int* left, int* bottom, int* right)
{
    int row;
    int column;
    int found = 0;
    *top = height;
    *left = width;
    *bottom = -1;
    *right = -1;
    for (row = 0; row < height; row++) {
        for (column = 0; column < width; column++) {
            if (!mask[(size_t)row * (size_t)width + column])
                continue;
            if (!found) {
                *top = row;
                *bottom = row;
                *left = column;
                *right = column;
                found = 1;
            } else {
                if (row < *top)
                    *top = row;
                if (row > *bottom)
                    *bottom = row;
                if (column < *left)
                    *left = column;
                if (column > *right)
                    *right = column;
            }
        }
    }
    return found;
}

static int vizion_push_outside(uint8_t* foreground, uint8_t* outside, int* stack, int* top, int width, int height, int row, int column)
{
    int index;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return 0;
    index = row * width + column;
    if (outside[index] || foreground[index])
        return 0;
    outside[index] = 1;
    stack[*top] = index;
    *top += 1;
    return 0;
}

/* 外輪廓填滿：從影像邊緣以四連通走出外面，走不到的背景就是洞。這和 OpenCV 5 的 RETR_EXTERNAL 填色一致。 */
static int vizion_solid_mask(const uint8_t* mask, uint8_t* solid, int width, int height)
{
    int pixels = width * height;
    uint8_t* outside;
    int* stack;
    int top = 0;
    int row;
    int column;
    int index;
    outside = (uint8_t*)malloc((size_t)pixels);
    stack = (int*)malloc((size_t)pixels * sizeof(int));
    if (!outside || !stack) {
        free(outside);
        free(stack);
        return -1;
    }
    memset(outside, 0, (size_t)pixels);
    for (column = 0; column < width; column++) {
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, 0, column);
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, height - 1, column);
    }
    for (row = 0; row < height; row++) {
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, row, 0);
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, row, width - 1);
    }
    while (top > 0) {
        int at = stack[--top];
        int at_row = at / width;
        int at_col = at - at_row * width;
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, at_row - 1, at_col);
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, at_row + 1, at_col);
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, at_row, at_col - 1);
        vizion_push_outside((uint8_t*)mask, outside, stack, &top, width, height, at_row, at_col + 1);
    }
    for (index = 0; index < pixels; index++)
        solid[index] = (mask[index] || !outside[index]) ? 255 : 0;
    free(outside);
    free(stack);
    return 0;
}

static int vizion_contains_mask(const uint8_t* inner, const uint8_t* solid, int pixels)
{
    int index;
    for (index = 0; index < pixels; index++) {
        if (inner[index] && !solid[index])
            return 0;
    }
    return 1;
}

static int vizion_pack_ok(const int* offsets, const int* counts, int objects, int run_count)
{
    int index;
    int cursor = 0;
    if (!offsets || !counts || objects < 1)
        return 0;
    for (index = 0; index < objects; index++) {
        if (counts[index] < 0 || offsets[index] != cursor)
            return 0;
        if (counts[index] > run_count - cursor)
            return 0;
        cursor += counts[index];
    }
    return cursor == run_count;
}

/* 先把每個物件的外輪廓填滿，再判斷誰包住誰。自己不算。實心面積沒有比較大的不算。 */
int vizion_region_nesting(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    int* holders, int* inside, int* depth)
{
    uint8_t* masks = 0;
    uint8_t* solids = 0;
    int* object_area = 0;
    int* solid_area = 0;
    int* top = 0;
    int* left = 0;
    int* bottom = 0;
    int* right = 0;
    int* solid_top = 0;
    int* solid_left = 0;
    int* solid_bottom = 0;
    int* solid_right = 0;
    uint8_t* contains = 0;
    int pixels;
    int index;
    int inner;
    int outer;
    int code = -1;
    size_t plane;
    size_t slab;
    if (!holders || !inside || !depth)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    pixels = width * height;
    plane = (size_t)pixels;
    if ((size_t)objects > ((size_t)-1) / plane)
        return -1;
    slab = plane * (size_t)objects;
    masks = (uint8_t*)malloc(slab);
    solids = (uint8_t*)malloc(slab);
    object_area = (int*)malloc((size_t)objects * sizeof(int));
    solid_area = (int*)malloc((size_t)objects * sizeof(int));
    top = (int*)malloc((size_t)objects * sizeof(int));
    left = (int*)malloc((size_t)objects * sizeof(int));
    bottom = (int*)malloc((size_t)objects * sizeof(int));
    right = (int*)malloc((size_t)objects * sizeof(int));
    solid_top = (int*)malloc((size_t)objects * sizeof(int));
    solid_left = (int*)malloc((size_t)objects * sizeof(int));
    solid_bottom = (int*)malloc((size_t)objects * sizeof(int));
    solid_right = (int*)malloc((size_t)objects * sizeof(int));
    if ((size_t)objects > ((size_t)-1) / (size_t)objects)
        goto done;
    contains = (uint8_t*)malloc((size_t)objects * (size_t)objects);
    if (!masks || !solids || !object_area || !solid_area || !top || !left || !bottom || !right
        || !solid_top || !solid_left || !solid_bottom || !solid_right || !contains)
        goto done;
    memset(contains, 0, (size_t)objects * (size_t)objects);
    for (index = 0; index < objects; index++) {
        uint8_t* mask = masks + (size_t)index * plane;
        uint8_t* solid = solids + (size_t)index * plane;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        object_area[index] = vizion_mask_area(mask, pixels);
        if (object_area[index] < 1)
            goto done;
        if (!vizion_mask_bounds(mask, width, height, &top[index], &left[index], &bottom[index], &right[index]))
            goto done;
        if (vizion_solid_mask(mask, solid, width, height) != 0)
            goto done;
        solid_area[index] = vizion_mask_area(solid, pixels);
        if (!vizion_mask_bounds(solid, width, height, &solid_top[index], &solid_left[index], &solid_bottom[index], &solid_right[index]))
            goto done;
        holders[index] = 0;
        inside[index] = 0;
        depth[index] = 0;
    }
    for (inner = 0; inner < objects; inner++) {
        for (outer = 0; outer < objects; outer++) {
            const uint8_t* inner_mask;
            const uint8_t* outer_solid;
            if (inner == outer || solid_area[outer] <= object_area[inner])
                continue;
            if (top[inner] < solid_top[outer] || left[inner] < solid_left[outer]
                || bottom[inner] > solid_bottom[outer] || right[inner] > solid_right[outer])
                continue;
            inner_mask = masks + (size_t)inner * plane;
            outer_solid = solids + (size_t)outer * plane;
            if (vizion_contains_mask(inner_mask, outer_solid, pixels))
                contains[(size_t)outer * (size_t)objects + inner] = 1;
        }
    }
    for (inner = 0; inner < objects; inner++) {
        int best = -1;
        for (outer = 0; outer < objects; outer++) {
            if (!contains[(size_t)outer * (size_t)objects + inner])
                continue;
            depth[inner] += 1;
            inside[outer] += 1;
            if (best < 0 || solid_area[outer] < solid_area[best]
                || (solid_area[outer] == solid_area[best] && outer < best))
                best = outer;
        }
        holders[inner] = best < 0 ? 0 : best + 1;
    }
    code = 0;
done:
    free(masks);
    free(solids);
    free(object_area);
    free(solid_area);
    free(top);
    free(left);
    free(bottom);
    free(right);
    free(solid_top);
    free(solid_left);
    free(solid_bottom);
    free(solid_right);
    free(contains);
    return code;
}

static int vizion_add_rect(int* rows, int* cols, int* lens, int* cursor, int row1, int col1, int row2, int col2)
{
    int row;
    for (row = row1; row <= row2; row++) {
        rows[*cursor] = row;
        cols[*cursor] = col1;
        lens[*cursor] = col2 - col1 + 1;
        *cursor += 1;
    }
    return 0;
}

int vizion_region_nest_selftest(void)
{
    int rows[256];
    int cols[256];
    int lens[256];
    int offsets[4];
    int counts[4];
    int holders[4];
    int inside[4];
    int depth[4];
    int cursor = 0;
    int row;
    offsets[0] = 0;
    for (row = 5; row <= 44; row++) {
        if (row < 15 || row > 34) {
            rows[cursor] = row;
            cols[cursor] = 5;
            lens[cursor] = 40;
            cursor++;
        } else {
            rows[cursor] = row;
            cols[cursor] = 5;
            lens[cursor] = 10;
            cursor++;
            rows[cursor] = row;
            cols[cursor] = 35;
            lens[cursor] = 10;
            cursor++;
        }
    }
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 18, 18, 31, 31);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 22, 22, 25, 25);
    counts[2] = cursor - offsets[2];
    offsets[3] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 50, 50, 54, 54);
    counts[3] = cursor - offsets[3];
    if (vizion_region_nesting(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, holders, inside, depth) != 0)
        return 1;
    if (holders[0] != 0 || holders[1] != 1 || holders[2] != 2 || holders[3] != 0)
        return 2;
    if (inside[0] != 2 || inside[1] != 1 || inside[2] != 0 || inside[3] != 0)
        return 3;
    if (depth[0] != 0 || depth[1] != 1 || depth[2] != 2 || depth[3] != 0)
        return 4;
    {
        int same_rows[10];
        int same_cols[10];
        int same_lens[10];
        int same_offsets[2] = {0, 5};
        int same_counts[2] = {5, 5};
        int same_holders[2];
        int same_inside[2];
        int same_depth[2];
        int i;
        for (i = 0; i < 5; i++) {
            same_rows[i] = i;
            same_cols[i] = 0;
            same_lens[i] = 5;
            same_rows[5 + i] = i;
            same_cols[5 + i] = 0;
            same_lens[5 + i] = 5;
        }
        if (vizion_region_nesting(same_rows, same_cols, same_lens, 10, same_offsets, same_counts, 2, 20, 10, same_holders, same_inside, same_depth) != 0)
            return 5;
        if (same_holders[0] != 0 || same_holders[1] != 0 || same_depth[0] != 0 || same_depth[1] != 0)
            return 6;
        if (same_inside[0] != 0 || same_inside[1] != 0)
            return 7;
    }
    {
        int ring_rows[30];
        int ring_cols[30];
        int ring_lens[30];
        int ring_offsets[2] = {0, 15};
        int ring_counts[2] = {15, 15};
        int ring_holders[2];
        int ring_inside[2];
        int ring_depth[2];
        int i;
        int at = 0;
        for (i = 0; i < 2; i++) {
            int base = i * 15;
            int r;
            at = base;
            for (r = 2; r <= 12; r++) {
                ring_rows[at] = r;
                if (r < 5 || r > 8) {
                    ring_cols[at] = 2;
                    ring_lens[at] = 11;
                    at++;
                } else {
                    ring_cols[at] = 2;
                    ring_lens[at] = 3;
                    at++;
                    ring_rows[at] = r;
                    ring_cols[at] = 9;
                    ring_lens[at] = 4;
                    at++;
                }
            }
        }
        (void)at;
        if (at != 30)
            return 8;
        if (vizion_region_nesting(ring_rows, ring_cols, ring_lens, 30, ring_offsets, ring_counts, 2, 20, 20, ring_holders, ring_inside, ring_depth) != 0)
            return 8;
        if (ring_holders[0] != 2 || ring_holders[1] != 1 || ring_depth[0] != 1 || ring_depth[1] != 1)
            return 9;
        if (ring_inside[0] != 1 || ring_inside[1] != 1)
            return 10;
    }
    {
        int box_rows[10];
        int box_cols[10];
        int box_lens[10];
        int box_offsets[2];
        int box_counts[2];
        int box_holders[2];
        int box_inside[2];
        int box_depth[2];
        int i;
        for (i = 0; i < 9; i++) {
            box_rows[i] = 2 + i;
            box_cols[i] = 2;
            box_lens[i] = 9;
        }
        box_rows[9] = 5;
        box_cols[9] = 5;
        box_lens[9] = 1;
        box_offsets[0] = 0;
        box_counts[0] = 9;
        box_offsets[1] = 9;
        box_counts[1] = 1;
        if (vizion_region_nesting(box_rows, box_cols, box_lens, 10, box_offsets, box_counts, 2, 16, 16, box_holders, box_inside, box_depth) != 0)
            return 11;
        if (box_holders[0] != 0 || box_holders[1] != 1 || box_depth[1] != 1 || box_inside[0] != 1)
            return 12;
    }
    {
        int u_rows[20];
        int u_cols[20];
        int u_lens[20];
        int u_offsets[2];
        int u_counts[2];
        int u_holders[2];
        int u_inside[2];
        int u_depth[2];
        int i;
        int at = 0;
        for (i = 2; i <= 8; i++) {
            u_rows[at] = i;
            u_cols[at] = 2;
            u_lens[at] = 2;
            at++;
            u_rows[at] = i;
            u_cols[at] = 8;
            u_lens[at] = 2;
            at++;
        }
        u_rows[at] = 9;
        u_cols[at] = 2;
        u_lens[at] = 8;
        at++;
        u_rows[at] = 10;
        u_cols[at] = 2;
        u_lens[at] = 8;
        at++;
        u_offsets[0] = 0;
        u_counts[0] = at;
        u_rows[at] = 5;
        u_cols[at] = 5;
        u_lens[at] = 1;
        u_offsets[1] = at;
        u_counts[1] = 1;
        at++;
        if (vizion_region_nesting(u_rows, u_cols, u_lens, at, u_offsets, u_counts, 2, 16, 16, u_holders, u_inside, u_depth) != 0)
            return 13;
        if (u_holders[1] != 0 || u_depth[1] != 0 || u_inside[0] != 0)
            return 14;
    }
    {
        int one_rows[4];
        int one_cols[4];
        int one_lens[4];
        int one_offsets[1] = {0};
        int one_counts[1] = {4};
        int one_holders[1];
        int one_inside[1];
        int one_depth[1];
        int i;
        for (i = 0; i < 4; i++) {
            one_rows[i] = 1 + i;
            one_cols[i] = 1;
            one_lens[i] = 4;
        }
        if (vizion_region_nesting(one_rows, one_cols, one_lens, 4, one_offsets, one_counts, 1, 16, 16, one_holders, one_inside, one_depth) != 0)
            return 15;
        if (one_holders[0] != 0 || one_inside[0] != 0 || one_depth[0] != 0)
            return 16;
        if (vizion_region_nesting(one_rows, one_cols, one_lens, 4, one_offsets, one_counts, 1, 16, 16, 0, one_inside, one_depth) == 0)
            return 17;
        if (vizion_region_nesting(0, 0, 0, 0, one_offsets, one_counts, 1, 16, 16, one_holders, one_inside, one_depth) == 0)
            return 18;
        if (vizion_region_nesting(one_rows, one_cols, one_lens, 4, one_offsets, one_counts, 1, 0, 16, one_holders, one_inside, one_depth) == 0)
            return 19;
        if (vizion_region_nesting(one_rows, one_cols, one_lens, 4, one_offsets, one_counts, 0, 16, 16, one_holders, one_inside, one_depth) == 0)
            return 20;
    }
    {
        int empty_offsets[2] = {0, 4};
        int empty_counts[2] = {4, 0};
        int empty_holders[2];
        int empty_inside[2];
        int empty_depth[2];
        int one_rows[4] = {1, 2, 3, 4};
        int one_cols[4] = {1, 1, 1, 1};
        int one_lens[4] = {4, 4, 4, 4};
        if (vizion_region_nesting(one_rows, one_cols, one_lens, 4, empty_offsets, empty_counts, 2, 16, 16, empty_holders, empty_inside, empty_depth) == 0)
            return 21;
    }
    {
        int line_rows[1] = {4};
        int line_cols[1] = {2};
        int line_lens[1] = {8};
        int line_offsets[1] = {0};
        int line_counts[1] = {1};
        int line_holders[1];
        int line_inside[1];
        int line_depth[1];
        if (vizion_region_nesting(line_rows, line_cols, line_lens, 1, line_offsets, line_counts, 1, 16, 16, line_holders, line_inside, line_depth) != 0)
            return 22;
        if (line_holders[0] != 0 || line_depth[0] != 0)
            return 23;
    }
    {
        int bad_offsets[2] = {0, 3};
        int bad_counts[2] = {4, 1};
        int holders2[2];
        int inside2[2];
        int depth2[2];
        int one_rows[5] = {1, 2, 3, 4, 5};
        int one_cols[5] = {1, 1, 1, 1, 5};
        int one_lens[5] = {4, 4, 4, 4, 1};
        if (vizion_region_nesting(one_rows, one_cols, one_lens, 5, bad_offsets, bad_counts, 2, 16, 16, holders2, inside2, depth2) == 0)
            return 24;
    }
    return 0;
}
