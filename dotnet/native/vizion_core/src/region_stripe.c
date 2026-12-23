#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 條帶。同一列或同一行只要有像素就算佔用，連續佔用收成一條。掃描與取最長走純量。 */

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

/* 0 看橫條，1 看直條。 */
static int vizion_direction_ok(int direction)
{
    return direction == 0 || direction == 1;
}

/* 把裁切後的行程標成佔用列與佔用行。 */
static void vizion_mark_occupied(
    uint8_t* row_on, uint8_t* col_on, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    memset(row_on, 0, (size_t)height);
    memset(col_on, 0, (size_t)width);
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
        row_on[row] = 1;
        for (step = 0; step < length; step++)
            col_on[start + step] = 1;
    }
}

/* 連續佔用收成一條。一樣長時留先出現的那一條，對齊 numpy.argmax。 */
static int vizion_count_runs(const uint8_t* occupied, int length, int* longest, int* start, int* stop)
{
    int index = 0;
    int count = 0;
    int best = 0;
    int best_start = 0;
    int best_stop = 0;
    while (index < length) {
        int begin;
        int run;
        while (index < length && !occupied[index])
            index++;
        if (index >= length)
            break;
        begin = index;
        while (index < length && occupied[index])
            index++;
        run = index - begin;
        count++;
        if (run > best) {
            best = run;
            best_start = begin;
            best_stop = index;
        }
    }
    if (longest)
        *longest = best;
    if (start)
        *start = best_start;
    if (stop)
        *stop = best_stop;
    return count;
}

/* 至少有一列或一行被佔用，物件才不是空的。 */
static int vizion_any_occupied(const uint8_t* occupied, int length)
{
    int index;
    for (index = 0; index < length; index++) {
        if (occupied[index])
            return 1;
    }
    return 0;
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

/* 每個物件的橫條數、直條數、最長高度、最長寬度與空隙次數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_stripe_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    int* row_runs, int* col_runs, int* longest_rows, int* longest_cols,
    int* row_gaps, int* col_gaps)
{
    uint8_t* row_on = 0;
    uint8_t* col_on = 0;
    int index;
    if (!row_runs || !col_runs || !longest_rows || !longest_cols || !row_gaps || !col_gaps)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    row_on = (uint8_t*)malloc((size_t)height);
    col_on = (uint8_t*)malloc((size_t)width);
    if (!row_on || !col_on) {
        free(row_on);
        free(col_on);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        int rows_n;
        int cols_n;
        int long_row;
        int long_col;
        vizion_mark_occupied(row_on, col_on, width, height,
            rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (!vizion_any_occupied(row_on, height)) {
            free(row_on);
            free(col_on);
            return -1;
        }
        rows_n = vizion_count_runs(row_on, height, &long_row, 0, 0);
        cols_n = vizion_count_runs(col_on, width, &long_col, 0, 0);
        row_runs[index] = rows_n;
        col_runs[index] = cols_n;
        longest_rows[index] = long_row;
        longest_cols[index] = long_col;
        row_gaps[index] = rows_n > 0 ? rows_n - 1 : 0;
        col_gaps[index] = cols_n > 0 ? cols_n - 1 : 0;
    }
    free(row_on);
    free(col_on);
    return 0;
}

/* 留下最長的橫條或直條，一樣長時留上面或左邊，空白不補。 */
VIZION_EXPORT int VIZION_CALL vizion_region_stripe_keep(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int direction,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    uint8_t* row_on = 0;
    uint8_t* col_on = 0;
    uint8_t* mask = 0;
    uint8_t* piece = 0;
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
    if (!vizion_pack_ok(offsets, counts, objects, run_count) || !vizion_direction_ok(direction))
        return -1;
    row_on = (uint8_t*)malloc((size_t)height);
    col_on = (uint8_t*)malloc((size_t)width);
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    piece = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!row_on || !col_on || !mask || !piece) {
        free(row_on);
        free(col_on);
        free(mask);
        free(piece);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        int start = 0;
        int stop = 0;
        int longest = 0;
        int need = 0;
        int code;
        int row;
        int col;
        vizion_mark_occupied(row_on, col_on, width, height,
            rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (!vizion_any_occupied(row_on, height)) {
            free(row_on);
            free(col_on);
            free(mask);
            free(piece);
            return -1;
        }
        if (direction == 0)
            vizion_count_runs(row_on, height, &longest, &start, &stop);
        else
            vizion_count_runs(col_on, width, &longest, &start, &stop);
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        memset(piece, 0, (size_t)width * (size_t)height);
        if (direction == 0) {
            for (row = start; row < stop; row++)
                memcpy(piece + (size_t)row * (size_t)width, mask + (size_t)row * (size_t)width, (size_t)width);
        } else {
            for (row = 0; row < height; row++) {
                for (col = start; col < stop; col++)
                    piece[(size_t)row * (size_t)width + col] = mask[(size_t)row * (size_t)width + col];
            }
        }
        code = vizion_threshold_runs(piece, width, height, 1, 255, 0, 0, 0, 0, &need);
        if (code != 0) {
            free(row_on);
            free(col_on);
            free(mask);
            free(piece);
            return code;
        }
        if (need < 1)
            continue;
        if (writing) {
            if (need > capacity - cursor) {
                free(row_on);
                free(col_on);
                free(mask);
                free(piece);
                return -2;
            }
            code = vizion_threshold_runs(piece, width, height, 1, 255,
                out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
            if (code != 0) {
                free(row_on);
                free(col_on);
                free(mask);
                free(piece);
                return code;
            }
        }
        if (out_offsets && out_counts) {
            if (kept >= piece_cap) {
                free(row_on);
                free(col_on);
                free(mask);
                free(piece);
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
    free(row_on);
    free(col_on);
    free(mask);
    free(piece);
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

/* 條帶自我檢查：對過三條橫帶、單點、細線、左右分開與一樣長留上面。 */
VIZION_EXPORT int VIZION_CALL vizion_region_stripe_selftest(void)
{
    int rows[80];
    int cols[80];
    int lens[80];
    int offsets[3];
    int counts[3];
    int cursor = 0;
    int row_runs[3];
    int col_runs[3];
    int longest_rows[3];
    int longest_cols[3];
    int row_gaps[3];
    int col_gaps[3];
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 10, 12, 29);
    vizion_add_rect(rows, cols, lens, &cursor, 17, 10, 19, 29);
    vizion_add_rect(rows, cols, lens, &cursor, 24, 10, 29, 29);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 40, 10, 54, 13);
    vizion_add_rect(rows, cols, lens, &cursor, 40, 17, 54, 20);
    vizion_add_rect(rows, cols, lens, &cursor, 40, 24, 54, 29);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 40, 19, 49);
    counts[2] = cursor - offsets[2];
    if (vizion_region_stripe_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60,
            row_runs, col_runs, longest_rows, longest_cols, row_gaps, col_gaps) != 0)
        return 1;
    if (row_runs[0] != 3 || row_runs[1] != 1 || row_runs[2] != 1)
        return 2;
    if (col_runs[0] != 1 || col_runs[1] != 3 || col_runs[2] != 1)
        return 3;
    if (longest_rows[0] != 6 || longest_rows[1] != 15 || longest_rows[2] != 10)
        return 4;
    if (longest_cols[0] != 20 || longest_cols[1] != 6 || longest_cols[2] != 10)
        return 5;
    if (row_gaps[0] != 2 || row_gaps[1] != 0 || col_gaps[1] != 2 || col_gaps[2] != 0)
        return 6;
    {
        int out_rows[64];
        int out_cols[64];
        int out_lens[64];
        int out_offsets[3];
        int out_counts[3];
        int written = 0;
        int pieces = 0;
        if (vizion_region_stripe_keep(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 7;
        /* 第一塊最長橫條 6 列各一段；第二塊 15 列、每列三段；第三塊 10 列各一段。 */
        if (pieces != 3 || written != 6 + 45 + 10)
            return 8;
        if (vizion_region_stripe_keep(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 3, &pieces) != 0)
            return 9;
        if (out_counts[0] != 6 || out_rows[0] != 24 || out_cols[0] != 10 || out_lens[0] != 20)
            return 10;
        if (vizion_region_stripe_keep(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 1,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 11;
        if (pieces != 3)
            return 12;
        if (vizion_region_stripe_keep(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 1,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 3, &pieces) != 0)
            return 13;
        if (out_counts[1] != 15 || out_cols[out_offsets[1]] != 24 || out_lens[out_offsets[1]] != 6)
            return 14;
    }
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_row[1];
        int one_col[1];
        int one_lr[1];
        int one_lc[1];
        int one_rg[1];
        int one_cg[1];
        if (vizion_region_stripe_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8,
                one_row, one_col, one_lr, one_lc, one_rg, one_cg) != 0)
            return 15;
        if (one_row[0] != 1 || one_col[0] != 1 || one_lr[0] != 1 || one_lc[0] != 1 || one_rg[0] != 0)
            return 16;
    }
    {
        int line_rows[1] = {4};
        int line_cols[1] = {2};
        int line_lens[1] = {6};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_row[1];
        int one_col[1];
        int one_lr[1];
        int one_lc[1];
        int one_rg[1];
        int one_cg[1];
        if (vizion_region_stripe_facts(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 10, 10,
                one_row, one_col, one_lr, one_lc, one_rg, one_cg) != 0)
            return 17;
        if (one_row[0] != 1 || one_col[0] != 1 || one_lr[0] != 1 || one_lc[0] != 6)
            return 18;
    }
    {
        int split_rows[2] = {3, 3};
        int split_cols[2] = {1, 8};
        int split_lens[2] = {2, 3};
        int split_offsets[1] = {0};
        int split_counts[1] = {2};
        int one_row[1];
        int one_col[1];
        int one_lr[1];
        int one_lc[1];
        int one_rg[1];
        int one_cg[1];
        if (vizion_region_stripe_facts(split_rows, split_cols, split_lens, 2, split_offsets, split_counts, 1, 12, 8,
                one_row, one_col, one_lr, one_lc, one_rg, one_cg) != 0)
            return 19;
        if (one_row[0] != 1 || one_col[0] != 2 || one_lc[0] != 3 || one_cg[0] != 1)
            return 20;
    }
    {
        int tie_rows[4];
        int tie_cols[4];
        int tie_lens[4];
        int tie_offsets[1] = {0};
        int tie_counts[1];
        int tie_cursor = 0;
        int out_rows[4];
        int out_cols[4];
        int out_lens[4];
        int out_offsets[1];
        int out_counts[1];
        int written = 0;
        int pieces = 0;
        vizion_add_rect(tie_rows, tie_cols, tie_lens, &tie_cursor, 1, 1, 2, 3);
        vizion_add_rect(tie_rows, tie_cols, tie_lens, &tie_cursor, 6, 1, 7, 3);
        tie_counts[0] = tie_cursor;
        if (vizion_region_stripe_keep(tie_rows, tie_cols, tie_lens, tie_cursor, tie_offsets, tie_counts, 1, 12, 12, 0,
                out_rows, out_cols, out_lens, 4, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 21;
        if (pieces != 1 || out_counts[0] != 2 || out_rows[0] != 1)
            return 22;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        int one_row[1];
        int one_col[1];
        int one_lr[1];
        int one_lc[1];
        int one_rg[1];
        int one_cg[1];
        int written = 0;
        int pieces = 0;
        if (vizion_region_stripe_facts(rows, cols, lens, 0, empty_offsets, empty_counts, 1, 80, 60,
                one_row, one_col, one_lr, one_lc, one_rg, one_cg) == 0)
            return 23;
        if (vizion_region_stripe_facts(0, 0, 0, 0, 0, 0, 0, 80, 60,
                one_row, one_col, one_lr, one_lc, one_rg, one_cg) == 0)
            return 24;
        if (vizion_region_stripe_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60,
                0, col_runs, longest_rows, longest_cols, row_gaps, col_gaps) == 0)
            return 25;
        if (vizion_region_stripe_keep(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 2,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) == 0)
            return 26;
        if (vizion_region_stripe_keep(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                0, 0, 0, 0, 0, 0, 0, 0, &pieces) == 0)
            return 27;
    }
    {
        int oob_rows[5];
        int oob_cols[5];
        int oob_lens[5];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        int one_row[1];
        int one_col[1];
        int one_lr[1];
        int one_lc[1];
        int one_rg[1];
        int one_cg[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        vizion_add_rect(oob_rows, oob_cols, oob_lens, &oob_cursor, 10, 10, 12, 29);
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_stripe_facts(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 80, 60,
                one_row, one_col, one_lr, one_lc, one_rg, one_cg) != 0)
            return 28;
        if (one_row[0] != 1 || one_lr[0] != 3 || one_lc[0] != 20)
            return 29;
    }
    return 0;
}
