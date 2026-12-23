#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 影像邊緣距離。掃描與比較走純量，避免次序漂移。 */

enum {
    VIZION_SIDE_TOP = 0,
    VIZION_SIDE_BOTTOM = 1,
    VIZION_SIDE_LEFT = 2,
    VIZION_SIDE_RIGHT = 3
};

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

static int vizion_pixel_gap(int row, int column, int width, int height)
{
    int top = row;
    int bottom = height - 1 - row;
    int left = column;
    int right = width - 1 - column;
    int gap = top;
    if (bottom < gap)
        gap = bottom;
    if (left < gap)
        gap = left;
    if (right < gap)
        gap = right;
    return gap;
}

static int vizion_pixel_side(int row, int column, int width, int height)
{
    int scores[4];
    int side = 0;
    int index;
    scores[VIZION_SIDE_TOP] = row;
    scores[VIZION_SIDE_BOTTOM] = height - 1 - row;
    scores[VIZION_SIDE_LEFT] = column;
    scores[VIZION_SIDE_RIGHT] = width - 1 - column;
    for (index = 1; index < 4; index++) {
        if (scores[index] < scores[side])
            side = index;
    }
    return side;
}

/* 每個物件到影像四邊的空隙、最近距離，以及掃描時第一個最近點和它靠哪一邊。 */
int vizion_region_border(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    int* top, int* bottom, int* left, int* right, int* distance,
    int* point_rows, int* point_columns, int* sides)
{
    uint8_t* mask = 0;
    int pixels;
    int index;
    int code = -1;
    if (!top || !bottom || !left || !right || !distance || !point_rows || !point_columns || !sides)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    if (!mask)
        return -1;
    for (index = 0; index < objects; index++) {
        int row;
        int column;
        int min_row = height;
        int max_row = -1;
        int min_col = width;
        int max_col = -1;
        int found = 0;
        int gap;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        for (row = 0; row < height; row++) {
            for (column = 0; column < width; column++) {
                if (!mask[(size_t)row * (size_t)width + column])
                    continue;
                if (row < min_row)
                    min_row = row;
                if (row > max_row)
                    max_row = row;
                if (column < min_col)
                    min_col = column;
                if (column > max_col)
                    max_col = column;
                found = 1;
            }
        }
        if (!found)
            goto done;
        top[index] = min_row;
        bottom[index] = height - 1 - max_row;
        left[index] = min_col;
        right[index] = width - 1 - max_col;
        gap = top[index];
        if (bottom[index] < gap)
            gap = bottom[index];
        if (left[index] < gap)
            gap = left[index];
        if (right[index] < gap)
            gap = right[index];
        distance[index] = gap;
        point_rows[index] = -1;
        point_columns[index] = -1;
        sides[index] = -1;
        for (row = 0; row < height && point_rows[index] < 0; row++) {
            for (column = 0; column < width; column++) {
                if (!mask[(size_t)row * (size_t)width + column])
                    continue;
                if (vizion_pixel_gap(row, column, width, height) != gap)
                    continue;
                point_rows[index] = row;
                point_columns[index] = column;
                sides[index] = vizion_pixel_side(row, column, width, height);
                break;
            }
        }
        if (point_rows[index] < 0)
            goto done;
    }
    code = 0;
done:
    free(mask);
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

int vizion_region_border_selftest(void)
{
    int rows[64];
    int cols[64];
    int lens[64];
    int offsets[4];
    int counts[4];
    int top[4];
    int bottom[4];
    int left[4];
    int right[4];
    int distance[4];
    int point_rows[4];
    int point_cols[4];
    int sides[4];
    int cursor = 0;
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 0, 20, 9, 29);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 20, 0, 29, 4);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 25, 35, 34, 44);
    counts[2] = cursor - offsets[2];
    offsets[3] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 40, 70, 49, 77);
    counts[3] = cursor - offsets[3];
    if (vizion_region_border(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, top, bottom, left, right, distance, point_rows, point_cols, sides) != 0)
        return 1;
    if (distance[0] != 0 || distance[1] != 0 || distance[2] != 25 || distance[3] != 2)
        return 2;
    if (top[0] != 0 || top[1] != 20 || top[2] != 25 || top[3] != 40)
        return 3;
    if (bottom[0] != 50 || bottom[2] != 25 || bottom[3] != 10)
        return 4;
    if (left[1] != 0 || left[2] != 35 || right[1] != 75 || right[3] != 2)
        return 5;
    if (point_rows[0] != 0 || point_cols[0] != 20 || sides[0] != VIZION_SIDE_TOP)
        return 6;
    if (point_rows[1] != 20 || point_cols[1] != 0 || sides[1] != VIZION_SIDE_LEFT)
        return 7;
    if (point_rows[2] != 25 || point_cols[2] != 35 || sides[2] != VIZION_SIDE_TOP)
        return 8;
    if (point_rows[3] != 40 || point_cols[3] != 77 || sides[3] != VIZION_SIDE_RIGHT)
        return 9;
    {
        int one_rows[1] = {0};
        int one_cols[1] = {0};
        int one_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_top[1];
        int one_bottom[1];
        int one_left[1];
        int one_right[1];
        int one_distance[1];
        int one_point_rows[1];
        int one_point_cols[1];
        int one_sides[1];
        if (vizion_region_border(one_rows, one_cols, one_lens, 1, one_offsets, one_counts, 1, 1, 1, one_top, one_bottom, one_left, one_right, one_distance, one_point_rows, one_point_cols, one_sides) != 0)
            return 10;
        if (one_distance[0] != 0 || one_point_rows[0] != 0 || one_point_cols[0] != 0 || one_sides[0] != VIZION_SIDE_TOP)
            return 11;
        if (one_top[0] != 0 || one_bottom[0] != 0 || one_left[0] != 0 || one_right[0] != 0)
            return 12;
    }
    {
        int corner_rows[4];
        int corner_cols[4];
        int corner_lens[4];
        int corner_offsets[1] = {0};
        int corner_counts[1] = {4};
        int corner_top[1];
        int corner_bottom[1];
        int corner_left[1];
        int corner_right[1];
        int corner_distance[1];
        int corner_point_rows[1];
        int corner_point_cols[1];
        int corner_sides[1];
        int i;
        for (i = 0; i < 4; i++) {
            corner_rows[i] = i;
            corner_cols[i] = 0;
            corner_lens[i] = 4;
        }
        if (vizion_region_border(corner_rows, corner_cols, corner_lens, 4, corner_offsets, corner_counts, 1, 30, 20, corner_top, corner_bottom, corner_left, corner_right, corner_distance, corner_point_rows, corner_point_cols, corner_sides) != 0)
            return 13;
        if (corner_point_rows[0] != 0 || corner_point_cols[0] != 0 || corner_sides[0] != VIZION_SIDE_TOP)
            return 14;
        if (corner_top[0] != 0 || corner_left[0] != 0)
            return 15;
    }
    {
        int thin_rows[1] = {2};
        int thin_cols[1] = {0};
        int thin_lens[1] = {1};
        int thin_offsets[1] = {0};
        int thin_counts[1] = {1};
        int thin_top[1];
        int thin_bottom[1];
        int thin_left[1];
        int thin_right[1];
        int thin_distance[1];
        int thin_point_rows[1];
        int thin_point_cols[1];
        int thin_sides[1];
        if (vizion_region_border(thin_rows, thin_cols, thin_lens, 1, thin_offsets, thin_counts, 1, 1, 5, thin_top, thin_bottom, thin_left, thin_right, thin_distance, thin_point_rows, thin_point_cols, thin_sides) != 0)
            return 16;
        if (thin_sides[0] != VIZION_SIDE_LEFT || thin_left[0] != 0 || thin_right[0] != 0 || thin_top[0] != 2)
            return 17;
    }
    {
        int line_rows[1] = {2};
        int line_cols[1] = {4};
        int line_lens[1] = {7};
        int line_offsets[1] = {0};
        int line_counts[1] = {1};
        int line_top[1];
        int line_bottom[1];
        int line_left[1];
        int line_right[1];
        int line_distance[1];
        int line_point_rows[1];
        int line_point_cols[1];
        int line_sides[1];
        if (vizion_region_border(line_rows, line_cols, line_lens, 1, line_offsets, line_counts, 1, 20, 10, line_top, line_bottom, line_left, line_right, line_distance, line_point_rows, line_point_cols, line_sides) != 0)
            return 18;
        if (line_distance[0] != 2 || line_point_rows[0] != 2 || line_point_cols[0] != 4 || line_sides[0] != VIZION_SIDE_TOP)
            return 19;
        if (vizion_region_border(line_rows, line_cols, line_lens, 1, line_offsets, line_counts, 1, 20, 10, 0, line_bottom, line_left, line_right, line_distance, line_point_rows, line_point_cols, line_sides) == 0)
            return 20;
        if (vizion_region_border(0, 0, 0, 0, line_offsets, line_counts, 1, 20, 10, line_top, line_bottom, line_left, line_right, line_distance, line_point_rows, line_point_cols, line_sides) == 0)
            return 21;
        if (vizion_region_border(line_rows, line_cols, line_lens, 1, line_offsets, line_counts, 1, 0, 10, line_top, line_bottom, line_left, line_right, line_distance, line_point_rows, line_point_cols, line_sides) == 0)
            return 22;
        if (vizion_region_border(line_rows, line_cols, line_lens, 1, line_offsets, line_counts, 0, 20, 10, line_top, line_bottom, line_left, line_right, line_distance, line_point_rows, line_point_cols, line_sides) == 0)
            return 23;
    }
    {
        int empty_offsets[2] = {0, 1};
        int empty_counts[2] = {1, 0};
        int empty_top[2];
        int empty_bottom[2];
        int empty_left[2];
        int empty_right[2];
        int empty_distance[2];
        int empty_point_rows[2];
        int empty_point_cols[2];
        int empty_sides[2];
        int line_rows[1] = {2};
        int line_cols[1] = {4};
        int line_lens[1] = {7};
        if (vizion_region_border(line_rows, line_cols, line_lens, 1, empty_offsets, empty_counts, 2, 20, 10, empty_top, empty_bottom, empty_left, empty_right, empty_distance, empty_point_rows, empty_point_cols, empty_sides) == 0)
            return 24;
    }
    {
        int bad_offsets[2] = {0, 0};
        int bad_counts[2] = {1, 1};
        int bad_top[2];
        int bad_bottom[2];
        int bad_left[2];
        int bad_right[2];
        int bad_distance[2];
        int bad_point_rows[2];
        int bad_point_cols[2];
        int bad_sides[2];
        int line_rows[1] = {2};
        int line_cols[1] = {4};
        int line_lens[1] = {7};
        if (vizion_region_border(line_rows, line_cols, line_lens, 1, bad_offsets, bad_counts, 2, 20, 10, bad_top, bad_bottom, bad_left, bad_right, bad_distance, bad_point_rows, bad_point_cols, bad_sides) == 0)
            return 25;
    }
    return 0;
}
