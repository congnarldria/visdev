#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 對稱。以外框中心翻面，對不到的像素與分數走純量，對齊 Python 的逐點鏡射。 */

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

/* 0 左右，1 上下，2 轉 180 度。 */
static int vizion_axis_ok(int axis)
{
    return axis == 0 || axis == 1 || axis == 2;
}

/* 0 留下對不上的像素，1 留下對得上的，2 以自己的中心翻面。 */
static int vizion_mode_ok(int mode)
{
    return mode == 0 || mode == 1 || mode == 2;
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
static int vizion_bbox(const uint8_t* mask, int width, int height, int* row1, int* col1, int* row2, int* col2, int* area)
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
    *area = count;
    return count > 0 ? 0 : -1;
}

/* 依軸把一點翻到外框對面。先減再加，避免外框兩端相加溢位。 */
static void vizion_mirror_point(int row, int col, int row1, int col1, int row2, int col2, int axis, int* out_row, int* out_col)
{
    *out_row = (axis == 1 || axis == 2) ? (row1 + (row2 - row)) : row;
    *out_col = (axis == 0 || axis == 2) ? (col1 + (col2 - col)) : col;
}

/* 分數是翻過去還在自己身上的像素比例，對不上的個數是面積減這個數。 */
static int vizion_measure_mask(const uint8_t* mask, int width, int height, int axis,
    double* score, double* miss, double* center_row, double* center_col)
{
    int row1;
    int col1;
    int row2;
    int col2;
    int area = 0;
    int partner = 0;
    int row;
    int col;
    if (vizion_bbox(mask, width, height, &row1, &col1, &row2, &col2, &area) != 0)
        return -1;
    for (row = row1; row <= row2; row++) {
        for (col = col1; col <= col2; col++) {
            int mirror_row;
            int mirror_col;
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            vizion_mirror_point(row, col, row1, col1, row2, col2, axis, &mirror_row, &mirror_col);
            if ((unsigned)mirror_row < (unsigned)height && (unsigned)mirror_col < (unsigned)width
                && mask[(size_t)mirror_row * (size_t)width + mirror_col])
                partner++;
        }
    }
    if (score)
        *score = (double)partner / (double)area;
    if (miss)
        *miss = (double)(area - partner);
    if (center_row)
        *center_row = ((double)row1 + (double)row2) * 0.5;
    if (center_col)
        *center_col = ((double)col1 + (double)col2) * 0.5;
    return 0;
}

/* 依模式留下對不上、對得上，或翻面後的像素。翻出畫布的點切掉。 */
static int vizion_build_piece(const uint8_t* mask, uint8_t* piece, int width, int height, int axis, int mode)
{
    int row1;
    int col1;
    int row2;
    int col2;
    int area = 0;
    int row;
    int col;
    memset(piece, 0, (size_t)width * (size_t)height);
    if (vizion_bbox(mask, width, height, &row1, &col1, &row2, &col2, &area) != 0)
        return -1;
    for (row = row1; row <= row2; row++) {
        for (col = col1; col <= col2; col++) {
            int mirror_row;
            int mirror_col;
            int matched;
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            vizion_mirror_point(row, col, row1, col1, row2, col2, axis, &mirror_row, &mirror_col);
            matched = (unsigned)mirror_row < (unsigned)height && (unsigned)mirror_col < (unsigned)width
                && mask[(size_t)mirror_row * (size_t)width + mirror_col];
            if (mode == 0 && !matched)
                piece[(size_t)row * (size_t)width + col] = 255;
            else if (mode == 1 && matched)
                piece[(size_t)row * (size_t)width + col] = 255;
            else if (mode == 2 && (unsigned)mirror_row < (unsigned)height && (unsigned)mirror_col < (unsigned)width)
                piece[(size_t)mirror_row * (size_t)width + mirror_col] = 255;
        }
    }
    return 0;
}

/* 數遮罩裡的前景像素，空的結果不留下。 */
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

/* 每個物件的對稱分數、對不上的像素，以及外框中心。 */
VIZION_EXPORT int VIZION_CALL vizion_region_symmetry_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int axis,
    double* score, double* miss, double* center_row, double* center_col)
{
    uint8_t* mask = 0;
    int index;
    if (!score || !miss || !center_row || !center_col)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count) || !vizion_axis_ok(axis))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    for (index = 0; index < objects; index++) {
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_measure_mask(mask, width, height, axis, &score[index], &miss[index], &center_row[index], &center_col[index]) != 0) {
            free(mask);
            return -1;
        }
    }
    free(mask);
    return 0;
}

/* 依模式輸出每個非空結果的行程。完全對稱時對不上的物件不留下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_symmetry_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int axis, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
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
    if (!vizion_pack_ok(offsets, counts, objects, run_count) || !vizion_axis_ok(axis) || !vizion_mode_ok(mode))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    piece = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !piece) {
        free(mask);
        free(piece);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        int need = 0;
        int code;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_build_piece(mask, piece, width, height, axis, mode) != 0) {
            free(mask);
            free(piece);
            return -1;
        }
        if (vizion_mask_area(piece, width * height) < 1)
            continue;
        code = vizion_threshold_runs(piece, width, height, 1, 255, 0, 0, 0, 0, &need);
        if (code != 0) {
            free(mask);
            free(piece);
            return code;
        }
        if (writing) {
            if (need > capacity - cursor) {
                free(mask);
                free(piece);
                return -2;
            }
            code = vizion_threshold_runs(piece, width, height, 1, 255,
                out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
            if (code != 0) {
                free(mask);
                free(piece);
                return code;
            }
        }
        if (out_offsets && out_counts) {
            if (kept >= piece_cap) {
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

/* 對稱自我檢查：對過缺角方塊、單點、細線、外框中心與翻面。 */
VIZION_EXPORT int VIZION_CALL vizion_region_symmetry_selftest(void)
{
    int rows[48];
    int cols[48];
    int lens[48];
    int offsets[2];
    int counts[2];
    int cursor = 0;
    int row;
    double score[2];
    double miss[2];
    double center_row[2];
    double center_col[2];
    offsets[0] = 0;
    for (row = 10; row <= 29; row++) {
        rows[cursor] = row;
        cols[cursor] = 10;
        lens[cursor] = (row >= 18 && row <= 21) ? 16 : 20;
        cursor++;
    }
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 50, 19, 59);
    counts[1] = cursor - offsets[1];
    if (vizion_region_symmetry_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0,
            score, miss, center_row, center_col) != 0)
        return 1;
    if (score[0] != 368.0 / 384.0 || miss[0] != 16.0 || score[1] != 1.0 || miss[1] != 0.0)
        return 2;
    if (center_row[0] != 19.5 || center_col[0] != 19.5 || center_row[1] != 14.5 || center_col[1] != 54.5)
        return 3;
    if (vizion_region_symmetry_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 1,
            score, miss, center_row, center_col) != 0)
        return 4;
    if (score[0] != 1.0 || score[1] != 1.0)
        return 5;
    if (vizion_region_symmetry_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 2,
            score, miss, center_row, center_col) != 0)
        return 6;
    if (score[0] != 368.0 / 384.0)
        return 7;
    {
        int out_rows[64];
        int out_cols[64];
        int out_lens[64];
        int out_offsets[2];
        int out_counts[2];
        int written = 0;
        int pieces = 0;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 0,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 8;
        if (pieces != 1 || written != 4)
            return 9;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 0,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 2, &pieces) != 0)
            return 10;
        if (out_rows[0] != 18 || out_cols[0] != 10 || out_lens[0] != 4)
            return 11;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 1,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 12;
        if (pieces != 2)
            return 13;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 1,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 2, &pieces) != 0)
            return 14;
        if (out_counts[0] != 20 || out_rows[8] != 18 || out_cols[8] != 14 || out_lens[8] != 12)
            return 15;
        if (vizion_region_symmetry_piece(rows, cols, lens, offsets[0] + counts[0], offsets, counts, 1, 80, 60, 0, 2,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 16;
        if (pieces != 1 || out_counts[0] != 20)
            return 17;
        if (out_rows[8] != 18 || out_cols[8] != 14 || out_lens[8] != 16)
            return 18;
    }
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        double one_score[1];
        double one_miss[1];
        double one_row[1];
        double one_col[1];
        if (vizion_region_symmetry_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8, 2,
                one_score, one_miss, one_row, one_col) != 0)
            return 19;
        if (one_score[0] != 1.0 || one_miss[0] != 0.0 || one_row[0] != 3.0 || one_col[0] != 3.0)
            return 19;
    }
    {
        int line_rows[1] = {4};
        int line_cols[1] = {2};
        int line_lens[1] = {6};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        double one_score[1];
        double one_miss[1];
        double one_row[1];
        double one_col[1];
        if (vizion_region_symmetry_facts(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 10, 10, 0,
                one_score, one_miss, one_row, one_col) != 0)
            return 20;
        if (one_score[0] != 1.0 || one_row[0] != 4.0 || one_col[0] != 4.5)
            return 20;
    }
    {
        int edge_rows[3] = {0, 1, 2};
        int edge_cols[3] = {0, 0, 0};
        int edge_lens[3] = {4, 4, 4};
        int one_offsets[1] = {0};
        int one_counts[1] = {3};
        double one_score[1];
        double one_miss[1];
        double one_row[1];
        double one_col[1];
        if (vizion_region_symmetry_facts(edge_rows, edge_cols, edge_lens, 3, one_offsets, one_counts, 1, 8, 8, 0,
                one_score, one_miss, one_row, one_col) != 0)
            return 21;
        if (one_score[0] != 1.0 || one_row[0] != 1.0 || one_col[0] != 1.5)
            return 22;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        double one_score[1];
        double one_miss[1];
        double one_row[1];
        double one_col[1];
        int written = 0;
        int pieces = 0;
        int tiny_rows[1];
        int tiny_cols[1];
        int tiny_lens[1];
        if (vizion_region_symmetry_facts(rows, cols, lens, 0, empty_offsets, empty_counts, 1, 80, 60, 0,
                one_score, one_miss, one_row, one_col) == 0)
            return 23;
        if (vizion_region_symmetry_facts(0, 0, 0, 0, 0, 0, 0, 80, 60, 0,
                one_score, one_miss, one_row, one_col) == 0)
            return 24;
        if (vizion_region_symmetry_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 3,
                score, miss, center_row, center_col) == 0)
            return 25;
        if (vizion_region_symmetry_facts(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0,
                0, miss, center_row, center_col) == 0)
            return 26;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 3,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) == 0)
            return 27;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, &pieces) == 0)
            return 28;
        if (vizion_region_symmetry_facts(rows, cols, lens, cursor, offsets, counts, 2, 0, 60, 0,
                score, miss, center_row, center_col) == 0)
            return 29;
        if (vizion_region_symmetry_piece(rows, cols, lens, cursor, offsets, counts, 2, 80, 60, 0, 0,
                tiny_rows, tiny_cols, tiny_lens, 0, &written, 0, 0, 0, &pieces) == 0)
            return 30;
    }
    {
        int oob_rows[22];
        int oob_cols[22];
        int oob_lens[22];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        double one_score[1];
        double one_miss[1];
        double one_row[1];
        double one_col[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        for (row = 10; row <= 29; row++) {
            oob_rows[oob_cursor] = row;
            oob_cols[oob_cursor] = 10;
            oob_lens[oob_cursor] = (row >= 18 && row <= 21) ? 16 : 20;
            oob_cursor++;
        }
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_symmetry_facts(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 80, 60, 0,
                one_score, one_miss, one_row, one_col) != 0)
            return 31;
        if (one_score[0] != 368.0 / 384.0 || one_miss[0] != 16.0)
            return 32;
    }
    return 0;
}
