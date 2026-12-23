#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 端點與邊線。找真的有像素的最上、最下、最左、最右，平手時走上或左。掃描走純量。 */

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

/* 0 最上，1 最下，2 最左，3 最右。 */
static int vizion_side_ok(int side)
{
    return side == 0 || side == 1 || side == 2 || side == 3;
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

/* 外框是前景的最小軸對齊矩形。空物件回 -1。 */
static int vizion_bbox(const uint8_t* mask, int width, int height, int* row1, int* col1, int* row2, int* col2)
{
    int row;
    int col;
    int count = 0;
    *row1 = height;
    *col1 = width;
    *row2 = -1;
    *col2 = -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            count++;
            if (row < *row1)
                *row1 = row;
            if (col < *col1)
                *col1 = col;
            if (row > *row2)
                *row2 = row;
            if (col > *col2)
                *col2 = col;
        }
    }
    return count > 0 ? 0 : -1;
}

/* 最上與最下留該列最左邊的點，最左與最右留該行最上面的點。 */
static int vizion_measure_ends(const uint8_t* mask, int width, int height,
    double* top_row, double* top_col, double* bottom_row, double* bottom_col,
    double* left_row, double* left_col, double* right_row, double* right_col)
{
    int row1;
    int col1;
    int row2;
    int col2;
    int col;
    int row;
    int top_found = 0;
    int bottom_found = 0;
    int left_found = 0;
    int right_found = 0;
    if (vizion_bbox(mask, width, height, &row1, &col1, &row2, &col2) != 0)
        return -1;
    for (col = col1; col <= col2; col++) {
        if (!top_found && mask[(size_t)row1 * (size_t)width + col]) {
            *top_row = (double)row1;
            *top_col = (double)col;
            top_found = 1;
        }
        if (!bottom_found && mask[(size_t)row2 * (size_t)width + col]) {
            *bottom_row = (double)row2;
            *bottom_col = (double)col;
            bottom_found = 1;
        }
    }
    for (row = row1; row <= row2; row++) {
        if (!left_found && mask[(size_t)row * (size_t)width + col1]) {
            *left_row = (double)row;
            *left_col = (double)col1;
            left_found = 1;
        }
        if (!right_found && mask[(size_t)row * (size_t)width + col2]) {
            *right_row = (double)row;
            *right_col = (double)col2;
            right_found = 1;
        }
    }
    return (top_found && bottom_found && left_found && right_found) ? 0 : -1;
}

/* 留下最上、最下的整列，或最左、最右的整行。同一列或同一行上的像素全部留下。 */
static int vizion_build_edge(const uint8_t* mask, uint8_t* edge, int width, int height, int side)
{
    int row1;
    int col1;
    int row2;
    int col2;
    int row;
    int col;
    memset(edge, 0, (size_t)width * (size_t)height);
    if (vizion_bbox(mask, width, height, &row1, &col1, &row2, &col2) != 0)
        return -1;
    if (side == 0 || side == 1) {
        int line = side == 0 ? row1 : row2;
        for (col = col1; col <= col2; col++) {
            if (mask[(size_t)line * (size_t)width + col])
                edge[(size_t)line * (size_t)width + col] = 255;
        }
    } else {
        int line = side == 2 ? col1 : col2;
        for (row = row1; row <= row2; row++) {
            if (mask[(size_t)row * (size_t)width + line])
                edge[(size_t)row * (size_t)width + line] = 255;
        }
    }
    return 0;
}

/* 每個物件的四個端點。座標是真的有像素的點，不是外框空角。 */
VIZION_EXPORT int VIZION_CALL vizion_region_end_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    double* top_row, double* top_col, double* bottom_row, double* bottom_col,
    double* left_row, double* left_col, double* right_row, double* right_col)
{
    uint8_t* mask = 0;
    int index;
    if (!top_row || !top_col || !bottom_row || !bottom_col || !left_row || !left_col || !right_row || !right_col)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    for (index = 0; index < objects; index++) {
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_measure_ends(mask, width, height,
                &top_row[index], &top_col[index], &bottom_row[index], &bottom_col[index],
                &left_row[index], &left_col[index], &right_row[index], &right_col[index]) != 0) {
            free(mask);
            return -1;
        }
    }
    free(mask);
    return 0;
}

/* 依邊輸出每個物件的行程。每個非空物件都會留下一條邊。 */
VIZION_EXPORT int VIZION_CALL vizion_region_end_edge(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int side,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    uint8_t* mask = 0;
    uint8_t* edge = 0;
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
    if (!vizion_pack_ok(offsets, counts, objects, run_count) || !vizion_side_ok(side))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    edge = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !edge) {
        free(mask);
        free(edge);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        int need = 0;
        int code;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_build_edge(mask, edge, width, height, side) != 0) {
            free(mask);
            free(edge);
            return -1;
        }
        code = vizion_threshold_runs(edge, width, height, 1, 255, 0, 0, 0, 0, &need);
        if (code != 0) {
            free(mask);
            free(edge);
            return code;
        }
        if (writing) {
            if (need > capacity - cursor) {
                free(mask);
                free(edge);
                return -2;
            }
            code = vizion_threshold_runs(edge, width, height, 1, 255,
                out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
            if (code != 0) {
                free(mask);
                free(edge);
                return code;
            }
        }
        if (out_offsets && out_counts) {
            if (kept >= piece_cap) {
                free(mask);
                free(edge);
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
    free(edge);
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

/* 端點自我檢查：對過缺角方塊、單點、細線、平手取左上與整條邊。 */
VIZION_EXPORT int VIZION_CALL vizion_region_end_selftest(void)
{
    int rows[32];
    int cols[32];
    int lens[32];
    int offsets[2];
    int counts[2];
    int cursor = 0;
    double top_row[2];
    double top_col[2];
    double bottom_row[2];
    double bottom_col[2];
    double left_row[2];
    double left_col[2];
    double right_row[2];
    double right_col[2];
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 10, 19, 29);
    counts[0] = cursor;
    offsets[1] = cursor;
    rows[cursor] = 30;
    cols[cursor] = 41;
    lens[cursor] = 9;
    cursor++;
    vizion_add_rect(rows, cols, lens, &cursor, 31, 40, 39, 49);
    counts[1] = cursor - offsets[1];
    if (vizion_region_end_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60,
            top_row, top_col, bottom_row, bottom_col, left_row, left_col, right_row, right_col) != 0)
        return 1;
    if (top_row[0] != 10.0 || top_col[0] != 10.0 || top_row[1] != 30.0 || top_col[1] != 41.0)
        return 2;
    if (bottom_row[0] != 19.0 || bottom_col[0] != 10.0)
        return 3;
    if (left_row[0] != 10.0 || left_col[0] != 10.0 || left_row[1] != 31.0 || left_col[1] != 40.0)
        return 4;
    if (right_row[0] != 10.0 || right_col[0] != 29.0 || right_row[1] != 30.0 || right_col[1] != 49.0)
        return 5;
    {
        int out_rows[32];
        int out_cols[32];
        int out_lens[32];
        int out_offsets[2];
        int out_counts[2];
        int written = 0;
        int pieces = 0;
        if (vizion_region_end_edge(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 6;
        if (pieces != 2 || written != 2)
            return 7;
        if (vizion_region_end_edge(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 2, &pieces) != 0)
            return 8;
        if (out_rows[0] != 10 || out_cols[0] != 10 || out_lens[0] != 20)
            return 9;
        if (out_rows[1] != 30 || out_cols[1] != 41 || out_lens[1] != 9)
            return 10;
        {
            int one_offsets[1] = {0};
            int one_counts[1] = {counts[1]};
            if (vizion_region_end_edge(rows + offsets[1], cols + offsets[1], lens + offsets[1], counts[1], one_offsets, one_counts, 1, 80, 60, 2,
                    out_rows, out_cols, out_lens, 32, &written, out_offsets, out_counts, 1, &pieces) != 0)
                return 11;
        }
        if (pieces != 1 || out_counts[0] != 9 || out_rows[0] != 31 || out_cols[0] != 40 || out_lens[0] != 1)
            return 12;
        if (vizion_region_end_edge(rows, cols, lens, counts[0], offsets, counts, 1, 80, 60, 3,
                out_rows, out_cols, out_lens, 32, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 13;
        if (pieces != 1 || out_counts[0] != 10 || out_rows[0] != 10 || out_cols[0] != 29)
            return 14;
    }
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        double one_top_row[1];
        double one_top_col[1];
        double one_bottom_row[1];
        double one_bottom_col[1];
        double one_left_row[1];
        double one_left_col[1];
        double one_right_row[1];
        double one_right_col[1];
        if (vizion_region_end_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8,
                one_top_row, one_top_col, one_bottom_row, one_bottom_col,
                one_left_row, one_left_col, one_right_row, one_right_col) != 0)
            return 15;
        if (one_top_row[0] != 3.0 || one_top_col[0] != 3.0 || one_right_col[0] != 3.0)
            return 16;
    }
    {
        int line_rows[1] = {4};
        int line_cols[1] = {2};
        int line_lens[1] = {6};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        double one_top_row[1];
        double one_top_col[1];
        double one_bottom_row[1];
        double one_bottom_col[1];
        double one_left_row[1];
        double one_left_col[1];
        double one_right_row[1];
        double one_right_col[1];
        int written = 0;
        int pieces = 0;
        int out_rows[4];
        int out_cols[4];
        int out_lens[4];
        int out_offsets[1];
        int out_counts[1];
        if (vizion_region_end_facts(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 10, 10,
                one_top_row, one_top_col, one_bottom_row, one_bottom_col,
                one_left_row, one_left_col, one_right_row, one_right_col) != 0)
            return 17;
        if (one_top_row[0] != 4.0 || one_top_col[0] != 2.0 || one_right_col[0] != 7.0)
            return 18;
        if (vizion_region_end_edge(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 10, 10, 0,
                out_rows, out_cols, out_lens, 4, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 19;
        if (out_lens[0] != 6)
            return 20;
        if (vizion_region_end_edge(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 10, 10, 2,
                out_rows, out_cols, out_lens, 4, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 21;
        if (out_counts[0] != 1 || out_lens[0] != 1)
            return 22;
    }
    {
        int scatter_rows[5] = {1, 1, 3, 3, 5};
        int scatter_cols[5] = {4, 2, 1, 6, 3};
        int scatter_lens[5] = {1, 1, 1, 1, 1};
        int one_offsets[1] = {0};
        int one_counts[1] = {5};
        double one_top_row[1];
        double one_top_col[1];
        double one_bottom_row[1];
        double one_bottom_col[1];
        double one_left_row[1];
        double one_left_col[1];
        double one_right_row[1];
        double one_right_col[1];
        if (vizion_region_end_facts(scatter_rows, scatter_cols, scatter_lens, 5, one_offsets, one_counts, 1, 8, 8,
                one_top_row, one_top_col, one_bottom_row, one_bottom_col,
                one_left_row, one_left_col, one_right_row, one_right_col) != 0)
            return 23;
        if (one_top_row[0] != 1.0 || one_top_col[0] != 2.0)
            return 24;
        if (one_left_row[0] != 3.0 || one_left_col[0] != 1.0 || one_right_col[0] != 6.0)
            return 25;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        double one_top_row[1];
        double one_top_col[1];
        double one_bottom_row[1];
        double one_bottom_col[1];
        double one_left_row[1];
        double one_left_col[1];
        double one_right_row[1];
        double one_right_col[1];
        int written = 0;
        int pieces = 0;
        int tiny_rows[1];
        int tiny_cols[1];
        int tiny_lens[1];
        if (vizion_region_end_facts(rows, cols, lens, 0, empty_offsets, empty_counts, 1, 80, 60,
                one_top_row, one_top_col, one_bottom_row, one_bottom_col,
                one_left_row, one_left_col, one_right_row, one_right_col) == 0)
            return 26;
        if (vizion_region_end_facts(0, 0, 0, 0, 0, 0, 0, 80, 60,
                one_top_row, one_top_col, one_bottom_row, one_bottom_col,
                one_left_row, one_left_col, one_right_row, one_right_col) == 0)
            return 27;
        if (vizion_region_end_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60,
                0, top_col, bottom_row, bottom_col, left_row, left_col, right_row, right_col) == 0)
            return 28;
        if (vizion_region_end_edge(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 4,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) == 0)
            return 29;
        if (vizion_region_end_edge(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0,
                0, 0, 0, 0, 0, 0, 0, 0, &pieces) == 0)
            return 30;
        if (vizion_region_end_facts(rows, cols, lens, cursor, offsets, counts, 2, 0, 60,
                top_row, top_col, bottom_row, bottom_col, left_row, left_col, right_row, right_col) == 0)
            return 31;
        if (vizion_region_end_edge(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0,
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
        double one_top_row[1];
        double one_top_col[1];
        double one_bottom_row[1];
        double one_bottom_col[1];
        double one_left_row[1];
        double one_left_col[1];
        double one_right_row[1];
        double one_right_col[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_rows[oob_cursor] = 30;
        oob_cols[oob_cursor] = 41;
        oob_lens[oob_cursor] = 9;
        oob_cursor++;
        vizion_add_rect(oob_rows, oob_cols, oob_lens, &oob_cursor, 31, 40, 39, 49);
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_end_facts(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 80, 60,
                one_top_row, one_top_col, one_bottom_row, one_bottom_col,
                one_left_row, one_left_col, one_right_row, one_right_col) != 0)
            return 33;
        if (one_top_row[0] != 30.0 || one_top_col[0] != 41.0 || one_left_row[0] != 31.0)
            return 34;
    }
    return 0;
}
