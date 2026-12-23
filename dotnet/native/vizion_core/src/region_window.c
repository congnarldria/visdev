#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 方框。邊算在裡面。先數裡外像素，再量跑出去最遠的距離。掃描走純量。 */

/* 畫布寬高至少 1，且像素數不能讓整數溢位。 */
static int vizion_canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    return 1;
}

/* 行程個數合法時，非空行程必須帶齊列、行與長度。 */
static int vizion_runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

/* 物件行程必須首尾相接，總段數要剛好等於打包長度。 */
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

/* 上要小於等於下，左要小於等於右。 */
static int vizion_box_ok(int row1, int column1, int row2, int column2)
{
    return row2 >= row1 && column2 >= column1;
}

/* 0 是 chessboard，1 是 city-block。 */
static int vizion_metric_ok(int metric)
{
    return metric == 0 || metric == 1;
}

/* 把行程塗成 0/255 遮罩，越界的列與行先裁掉。 */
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

/* 像素到閉區間的距離。區間裡是 0。 */
static int64_t vizion_axis_gap(int value, int low, int high)
{
    if (value < low)
        return (int64_t)low - (int64_t)value;
    if (value > high)
        return (int64_t)value - (int64_t)high;
    return 0;
}

/* 數一個物件在方框裡外的像素，並留下跑出去的遮罩。空物件回 -1。 */
static int vizion_window_measure(const uint8_t* mask, int width, int height,
    int row1, int column1, int row2, int column2, int metric,
    int* inside, int* outside, double* ratio, int* depth, uint8_t* overflow)
{
    int row;
    int column;
    int in_count = 0;
    int out_count = 0;
    int64_t farthest = 0;
    if (overflow)
        memset(overflow, 0, (size_t)width * (size_t)height);
    for (row = 0; row < height; row++) {
        for (column = 0; column < width; column++) {
            int64_t gap_row;
            int64_t gap_col;
            int64_t gap;
            if (!mask[(size_t)row * (size_t)width + column])
                continue;
            if (row >= row1 && row <= row2 && column >= column1 && column <= column2) {
                in_count++;
                continue;
            }
            out_count++;
            if (overflow)
                overflow[(size_t)row * (size_t)width + column] = 255;
            gap_row = vizion_axis_gap(row, row1, row2);
            gap_col = vizion_axis_gap(column, column1, column2);
            gap = metric == 1 ? gap_row + gap_col : (gap_row > gap_col ? gap_row : gap_col);
            if (gap > farthest)
                farthest = gap;
        }
    }
    if (in_count + out_count < 1)
        return -1;
    if (farthest > INT_MAX)
        return -1;
    *inside = in_count;
    *outside = out_count;
    *ratio = (double)in_count / (double)(in_count + out_count);
    *depth = (int)farthest;
    return 0;
}

/* 每個物件在方框裡外的像素、比例，以及跑出去的距離。 */
VIZION_EXPORT int VIZION_CALL vizion_region_window_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int row1, int column1, int row2, int column2, int metric,
    int* inside, int* outside, double* ratio, int* depth)
{
    uint8_t* mask = 0;
    int index;
    if (!inside || !outside || !ratio || !depth)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    if (!vizion_box_ok(row1, column1, row2, column2) || !vizion_metric_ok(metric))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    for (index = 0; index < objects; index++) {
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_window_measure(mask, width, height, row1, column1, row2, column2, metric,
                &inside[index], &outside[index], &ratio[index], &depth[index], 0) != 0) {
            free(mask);
            return -1;
        }
    }
    free(mask);
    return 0;
}

/* 留下跑出方框的像素。完全在裡面的物件不留下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_window_overflow(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int row1, int column1, int row2, int column2,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    uint8_t* mask = 0;
    uint8_t* overflow = 0;
    int index;
    int cursor = 0;
    int kept = 0;
    int writing = out_rows && out_columns && out_lengths;
    if (!written || !pieces)
        return -1;
    *written = 0;
    *pieces = 0;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    if (!vizion_box_ok(row1, column1, row2, column2))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    overflow = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !overflow) {
        free(mask);
        free(overflow);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        int inside = 0;
        int outside = 0;
        int depth = 0;
        double ratio = 0.0;
        int need = 0;
        int code;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_window_measure(mask, width, height, row1, column1, row2, column2, 0,
                &inside, &outside, &ratio, &depth, overflow) != 0) {
            free(mask);
            free(overflow);
            return -1;
        }
        if (outside < 1)
            continue;
        code = vizion_threshold_runs(overflow, width, height, 1, 255, 0, 0, 0, 0, &need);
        if (code != 0) {
            free(mask);
            free(overflow);
            return code;
        }
        if (writing) {
            if (need > capacity - cursor) {
                free(mask);
                free(overflow);
                return -2;
            }
            code = vizion_threshold_runs(overflow, width, height, 1, 255,
                out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
            if (code != 0) {
                free(mask);
                free(overflow);
                return code;
            }
        }
        if (out_offsets && out_counts) {
            if (kept >= piece_cap) {
                free(mask);
                free(overflow);
                return -2;
            }
            out_offsets[kept] = cursor;
            out_counts[kept] = need;
        }
        cursor += need;
        kept++;
    }
    *written = cursor;
    *pieces = kept;
    free(mask);
    free(overflow);
    return 0;
}

/* 自我檢查用的閉區間矩形行程。 */
static void vizion_add_rect(int* rows, int* columns, int* lengths, int* cursor, int row1, int col1, int row2, int col2)
{
    int row;
    for (row = row1; row <= row2; row++) {
        rows[*cursor] = row;
        columns[*cursor] = col1;
        lengths[*cursor] = col2 - col1 + 1;
        (*cursor)++;
    }
}

/* 方框自我檢查：對過裡面、跨邊、外面、兩種距離與跑出去的像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_window_selftest(void)
{
    int rows[40];
    int cols[40];
    int lens[40];
    int offsets[3];
    int counts[3];
    int cursor = 0;
    int inside[3];
    int outside[3];
    int depth[3];
    double ratio[3];
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 22, 22, 31, 31);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 30, 29, 39);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 45, 45, 54, 54);
    counts[2] = cursor - offsets[2];
    if (vizion_region_window_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39, 0,
            inside, outside, ratio, depth) != 0)
        return 1;
    if (inside[0] != 100 || inside[1] != 100 || inside[2] != 0)
        return 2;
    if (outside[0] != 0 || outside[1] != 100 || outside[2] != 100)
        return 3;
    if (ratio[0] != 1.0 || ratio[1] != 0.5 || ratio[2] != 0.0)
        return 4;
    if (depth[0] != 0 || depth[1] != 10 || depth[2] != 15)
        return 5;
    if (vizion_region_window_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39, 1,
            inside, outside, ratio, depth) != 0)
        return 6;
    if (depth[0] != 0 || depth[1] != 10 || depth[2] != 30)
        return 7;
    {
        int out_rows[40];
        int out_cols[40];
        int out_lens[40];
        int out_offsets[4];
        int out_counts[4];
        int written = 0;
        int pieces = 0;
        if (vizion_region_window_overflow(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 8;
        if (pieces != 2)
            return 9;
        if (vizion_region_window_overflow(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 4, &pieces) != 0)
            return 10;
        if (out_counts[0] != 10 || out_rows[0] != 10 || out_cols[0] != 30 || out_lens[0] != 10)
            return 11;
        if (out_counts[1] != 10 || out_rows[out_offsets[1]] != 45 || out_cols[out_offsets[1]] != 45)
            return 12;
    }
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_inside[1];
        int one_outside[1];
        int one_depth[1];
        double one_ratio[1];
        if (vizion_region_window_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8, 3, 3, 3, 3, 0,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 13;
        if (one_inside[0] != 1 || one_outside[0] != 0 || one_depth[0] != 0)
            return 14;
        if (vizion_region_window_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8, 0, 0, 2, 2, 0,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 15;
        if (one_inside[0] != 0 || one_outside[0] != 1 || one_depth[0] != 1)
            return 16;
        if (vizion_region_window_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8, -10, -10, -5, -5, 0,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 17;
        if (one_depth[0] != 8)
            return 18;
    }
    {
        int line_rows[1] = {4};
        int line_cols[1] = {2};
        int line_lens[1] = {6};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_inside[1];
        int one_outside[1];
        int one_depth[1];
        double one_ratio[1];
        if (vizion_region_window_facts(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 10, 10, 4, 4, 4, 6, 0,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 19;
        if (one_inside[0] != 3 || one_outside[0] != 3 || one_ratio[0] != 0.5 || one_depth[0] != 2)
            return 20;
    }
    {
        int diag_rows[1] = {10};
        int diag_cols[1] = {10};
        int diag_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_inside[1];
        int one_outside[1];
        int one_depth[1];
        double one_ratio[1];
        if (vizion_region_window_facts(diag_rows, diag_cols, diag_lens, 1, one_offsets, one_counts, 1, 80, 60, 20, 20, 39, 39, 0,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 21;
        if (one_depth[0] != 10)
            return 22;
        if (vizion_region_window_facts(diag_rows, diag_cols, diag_lens, 1, one_offsets, one_counts, 1, 80, 60, 20, 20, 39, 39, 1,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 23;
        if (one_depth[0] != 20)
            return 24;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        int one_inside[1];
        int one_outside[1];
        int one_depth[1];
        double one_ratio[1];
        int written = 0;
        int pieces = 0;
        int tiny_rows[1];
        int tiny_cols[1];
        int tiny_lens[1];
        if (vizion_region_window_facts(rows, cols, lens, 0, empty_offsets, empty_counts, 1, 80, 60, 20, 20, 39, 39, 0,
                one_inside, one_outside, one_ratio, one_depth) == 0)
            return 25;
        if (vizion_region_window_facts(0, 0, 0, 0, 0, 0, 0, 80, 60, 20, 20, 39, 39, 0,
                one_inside, one_outside, one_ratio, one_depth) == 0)
            return 26;
        if (vizion_region_window_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39, 0,
                0, outside, ratio, depth) == 0)
            return 27;
        if (vizion_region_window_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 39, 20, 20, 39, 0,
                inside, outside, ratio, depth) == 0)
            return 28;
        if (vizion_region_window_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39, 2,
                inside, outside, ratio, depth) == 0)
            return 29;
        if (vizion_region_window_overflow(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39,
                0, 0, 0, 0, 0, 0, 0, 0, &pieces) == 0)
            return 30;
        if (vizion_region_window_facts(rows, cols, lens, cursor, offsets, counts, 3, 0, 60, 20, 20, 39, 39, 0,
                inside, outside, ratio, depth) == 0)
            return 31;
        if (vizion_region_window_overflow(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 20, 20, 39, 39,
                tiny_rows, tiny_cols, tiny_lens, 0, &written, 0, 0, 0, &pieces) == 0)
            return 32;
    }
    {
        int oob_rows[12];
        int oob_cols[12];
        int oob_lens[12];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        int one_inside[1];
        int one_outside[1];
        int one_depth[1];
        double one_ratio[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        vizion_add_rect(oob_rows, oob_cols, oob_lens, &oob_cursor, 22, 22, 31, 31);
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_window_facts(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 80, 60, 20, 20, 39, 39, 0,
                one_inside, one_outside, one_ratio, one_depth) != 0)
            return 33;
        if (one_inside[0] != 100 || one_outside[0] != 0)
            return 34;
    }
    return 0;
}
