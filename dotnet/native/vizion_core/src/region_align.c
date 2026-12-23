#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 對齊。影像矩、角度與最近鄰走純量，捨入對齊 Python round 與 OpenCV INTER_NEAREST。 */

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct vizion_align_pose {
    double row;
    double col;
    double phi;
} vizion_align_pose;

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

static int vizion_mode_ok(int mode)
{
    return mode == 0 || mode == 1;
}

static int vizion_finite(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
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

/* OpenCV INTER_NEAREST 與 Python round 都是遇到 .5 取偶數。 */
static int vizion_round_even(double value, int* out)
{
    double base;
    double frac;
    long long whole;
    if (!out || !vizion_finite(value) || value > 2147483646.0 || value < -2147483647.0)
        return -1;
    base = floor(value);
    frac = value - base;
    whole = (long long)base;
    if (frac > 0.5)
        whole += 1;
    else if (frac == 0.5 && (whole % 2 != 0))
        whole += 1;
    if (whole > INT_MAX || whole < INT_MIN)
        return -1;
    *out = (int)whole;
    return 0;
}

static double vizion_fold_phi(double delta)
{
    int guard = 0;
    if (!vizion_finite(delta))
        return 0.0;
    while (delta > M_PI / 2.0 && guard < 1000000) {
        delta -= M_PI;
        guard++;
    }
    while (delta < -M_PI / 2.0 && guard < 1000000) {
        delta += M_PI;
        guard++;
    }
    return delta;
}

/* 用 0/255 影像矩求中心與長軸，對齊 cv2.moments。 */
static int vizion_mask_pose(const uint8_t* mask, int width, int height, vizion_align_pose* pose)
{
    double m00 = 0.0;
    double m10 = 0.0;
    double m01 = 0.0;
    double m20 = 0.0;
    double m02 = 0.0;
    double m11 = 0.0;
    double mu20;
    double mu02;
    double mu11;
    int row;
    int col;
    if (!mask || !pose)
        return -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double value = mask[(size_t)row * (size_t)width + col] ? 255.0 : 0.0;
            if (value == 0.0)
                continue;
            m00 += value;
            m10 += (double)col * value;
            m01 += (double)row * value;
            m20 += (double)col * (double)col * value;
            m02 += (double)row * (double)row * value;
            m11 += (double)col * (double)row * value;
        }
    }
    if (m00 == 0.0)
        return -1;
    pose->col = m10 / m00;
    pose->row = m01 / m00;
    mu20 = m20 - pose->col * m10;
    mu02 = m02 - pose->row * m01;
    mu11 = m11 - pose->col * m01;
    if (mu20 + mu02 < 1e-6)
        pose->phi = 0.0;
    else
        pose->phi = 0.5 * atan2(2.0 * mu11, mu20 - mu02);
    return 0;
}

static int vizion_shift_mask(const uint8_t* src, uint8_t* dst, int width, int height, int drow, int dcol)
{
    int row;
    int col;
    memset(dst, 0, (size_t)width * (size_t)height);
    for (row = 0; row < height; row++) {
        long long src_row = (long long)row - (long long)drow;
        if (src_row < 0 || src_row >= height)
            continue;
        for (col = 0; col < width; col++) {
            long long src_col = (long long)col - (long long)dcol;
            if (src_col < 0 || src_col >= width)
                continue;
            if (src[(size_t)src_row * (size_t)width + (size_t)src_col])
                dst[(size_t)row * (size_t)width + col] = 255;
        }
    }
    return 0;
}

/* 先求 OpenCV 反矩陣，再從目的像素回推來源做最近鄰。 */
static int vizion_warp_rigid(
    const uint8_t* src, uint8_t* dst, int width, int height,
    double obj_row, double obj_col, double pat_row, double pat_col, double dphi)
{
    double cosine = cos(dphi);
    double sine = sin(dphi);
    double m00 = cosine;
    double m01 = -sine;
    double m02 = pat_col - cosine * obj_col + sine * obj_row;
    double m10 = sine;
    double m11 = cosine;
    double m12 = pat_row - sine * obj_col - cosine * obj_row;
    double det = m00 * m11 - m01 * m10;
    double inv00;
    double inv01;
    double inv02;
    double inv10;
    double inv11;
    double inv12;
    int row;
    int col;
    if (fabs(det) < 1.0e-15)
        return -1;
    inv00 = m11 / det;
    inv01 = -m01 / det;
    inv02 = -(inv00 * m02 + inv01 * m12);
    inv10 = -m10 / det;
    inv11 = m00 / det;
    inv12 = -(inv10 * m02 + inv11 * m12);
    memset(dst, 0, (size_t)width * (size_t)height);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double src_col = inv00 * (double)col + inv01 * (double)row + inv02;
            double src_row = inv10 * (double)col + inv11 * (double)row + inv12;
            int ic;
            int ir;
            if (vizion_round_even(src_col, &ic) != 0 || vizion_round_even(src_row, &ir) != 0)
                continue;
            if ((unsigned)ic < (unsigned)width && (unsigned)ir < (unsigned)height
                && src[(size_t)ir * (size_t)width + ic])
                dst[(size_t)row * (size_t)width + col] = 255;
        }
    }
    return 0;
}

static int vizion_place_mask(
    const uint8_t* src, uint8_t* dst, int width, int height, int mode,
    const vizion_align_pose* object_pose, const vizion_align_pose* pattern_pose,
    double drow, double dcol, double dphi)
{
    if (mode == 0) {
        int shift_row;
        int shift_col;
        if (vizion_round_even(drow, &shift_row) != 0 || vizion_round_even(dcol, &shift_col) != 0)
            return -1;
        return vizion_shift_mask(src, dst, width, height, shift_row, shift_col);
    }
    return vizion_warp_rigid(src, dst, width, height, object_pose->row, object_pose->col,
        pattern_pose->row, pattern_pose->col, dphi);
}

static void vizion_place_stats(const uint8_t* aligned, const uint8_t* pattern, int pixels,
    double* overlap, double* mismatch, double* cover)
{
    int index;
    int both = 0;
    int either = 0;
    int total = 0;
    for (index = 0; index < pixels; index++) {
        int left = aligned[index] != 0;
        int right = pattern[index] != 0;
        if (left && right)
            both++;
        if (left != right)
            either++;
        if (right)
            total++;
    }
    if (overlap)
        *overlap = (double)both;
    if (mismatch)
        *mismatch = (double)either;
    if (cover)
        *cover = total ? (double)both / (double)total : 0.0;
}

static int vizion_copy_runs(const uint8_t* mask, int width, int height,
    int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static int vizion_emit_kept(
    uint8_t* pieces, int kept, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* offsets, int* counts, int piece_cap)
{
    int index;
    int cursor = 0;
    int writing = out_rows && out_columns && out_lengths;
    if (!written)
        return -1;
    *written = 0;
    if (kept > 0 && offsets && counts && piece_cap < kept)
        return -2;
    for (index = 0; index < kept; index++) {
        int need = 0;
        int code = vizion_copy_runs(pieces + (size_t)index * (size_t)width * (size_t)height, width, height, 0, 0, 0, 0, &need);
        if (code != 0)
            return code;
        if (offsets)
            offsets[index] = cursor;
        if (counts)
            counts[index] = need;
        if (writing) {
            if (need > 0 && capacity < cursor + need)
                return -2;
            if (need > 0) {
                code = vizion_copy_runs(pieces + (size_t)index * (size_t)width * (size_t)height, width, height,
                    out_rows + cursor, out_columns + cursor, out_lengths + cursor, capacity - cursor, &need);
                if (code != 0)
                    return code;
            }
        }
        cursor += need;
    }
    *written = cursor;
    return 0;
}

static int vizion_align_inputs_ok(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height)
{
    if (!vizion_canvas_ok(width, height))
        return 0;
    if (!vizion_runs_ok(rows, columns, lengths, run_count) || !vizion_pack_ok(offsets, counts, objects, run_count))
        return 0;
    if (!vizion_runs_ok(pat_rows, pat_columns, pat_lengths, pat_run_count) || !vizion_pack_ok(pat_offsets, pat_counts, patterns, pat_run_count))
        return 0;
    if (patterns != 1 && patterns != objects)
        return 0;
    return 1;
}

static int vizion_load_pose(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, uint8_t* mask, vizion_align_pose* pose)
{
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    return vizion_mask_pose(mask, width, height, pose);
}

/* 物件中心與長軸相對範本的位移和轉角。範本只有一個時會拿去比對每一個物件。 */
int vizion_region_align_pose(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height, double* drow, double* dcol, double* dphi)
{
    uint8_t* mask = 0;
    uint8_t* pat_mask = 0;
    vizion_align_pose* models = 0;
    int index;
    int code = -1;
    if (!drow || !dcol || !dphi)
        return -1;
    if (!vizion_align_inputs_ok(rows, columns, lengths, run_count, offsets, counts, objects,
            pat_rows, pat_columns, pat_lengths, pat_run_count, pat_offsets, pat_counts, patterns, width, height))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    pat_mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    models = (vizion_align_pose*)malloc((size_t)patterns * sizeof(vizion_align_pose));
    if (!mask || !pat_mask || !models)
        goto done;
    for (index = 0; index < patterns; index++) {
        if (vizion_load_pose(pat_rows + pat_offsets[index], pat_columns + pat_offsets[index], pat_lengths + pat_offsets[index],
                pat_counts[index], width, height, pat_mask, &models[index]) != 0)
            goto done;
    }
    for (index = 0; index < objects; index++) {
        vizion_align_pose pose;
        int model = patterns == 1 ? 0 : index;
        if (vizion_load_pose(rows + offsets[index], columns + offsets[index], lengths + offsets[index],
                counts[index], width, height, mask, &pose) != 0)
            goto done;
        drow[index] = models[model].row - pose.row;
        dcol[index] = models[model].col - pose.col;
        dphi[index] = vizion_fold_phi(models[model].phi - pose.phi);
    }
    code = 0;
done:
    free(mask);
    free(pat_mask);
    free(models);
    return code;
}

/* 把物件搬到範本上，並算出重疊、差集與蓋住比例。center 只平移，rigid 再轉長軸。 */
int vizion_region_align_apply(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height, int mode,
    double* overlap, double* mismatch, double* cover,
    int* placed_rows, int* placed_columns, int* placed_lengths, int placed_capacity, int* placed_written,
    int* placed_offsets, int* placed_counts, int placed_cap, int* placed_pieces,
    int* miss_rows, int* miss_columns, int* miss_lengths, int miss_capacity, int* miss_written,
    int* miss_offsets, int* miss_counts, int miss_cap, int* miss_pieces)
{
    uint8_t* mask = 0;
    uint8_t* placed = 0;
    uint8_t* either = 0;
    uint8_t* placed_keep = 0;
    uint8_t* miss_keep = 0;
    vizion_align_pose* models = 0;
    uint8_t* model_masks = 0;
    int pixels;
    int index;
    int placed_kept = 0;
    int miss_kept = 0;
    int code = -1;
    if (!placed_written || !placed_pieces || !miss_written || !miss_pieces)
        return -1;
    if (placed_capacity < 0 || miss_capacity < 0 || placed_cap < 0 || miss_cap < 0 || !vizion_mode_ok(mode))
        return -1;
    if (!vizion_align_inputs_ok(rows, columns, lengths, run_count, offsets, counts, objects,
            pat_rows, pat_columns, pat_lengths, pat_run_count, pat_offsets, pat_counts, patterns, width, height))
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    placed = (uint8_t*)malloc((size_t)pixels);
    either = (uint8_t*)malloc((size_t)pixels);
    placed_keep = (uint8_t*)malloc((size_t)objects * (size_t)pixels);
    miss_keep = (uint8_t*)malloc((size_t)objects * (size_t)pixels);
    models = (vizion_align_pose*)malloc((size_t)patterns * sizeof(vizion_align_pose));
    model_masks = (uint8_t*)malloc((size_t)patterns * (size_t)pixels);
    if (!mask || !placed || !either || !placed_keep || !miss_keep || !models || !model_masks)
        goto done;
    for (index = 0; index < patterns; index++) {
        uint8_t* dest = model_masks + (size_t)index * (size_t)pixels;
        vizion_fill_mask(dest, width, height, pat_rows + pat_offsets[index], pat_columns + pat_offsets[index],
            pat_lengths + pat_offsets[index], pat_counts[index]);
        if (vizion_mask_pose(dest, width, height, &models[index]) != 0)
            goto done;
    }
    for (index = 0; index < objects; index++) {
        vizion_align_pose pose;
        int model = patterns == 1 ? 0 : index;
        const uint8_t* pattern = model_masks + (size_t)model * (size_t)pixels;
        double drow;
        double dcol;
        double dphi;
        int pixel;
        int placed_area;
        int miss_area = 0;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_mask_pose(mask, width, height, &pose) != 0)
            goto done;
        drow = models[model].row - pose.row;
        dcol = models[model].col - pose.col;
        dphi = vizion_fold_phi(models[model].phi - pose.phi);
        if (vizion_place_mask(mask, placed, width, height, mode, &pose, &models[model], drow, dcol, dphi) != 0)
            goto done;
        vizion_place_stats(placed, pattern, pixels,
            overlap ? overlap + index : 0,
            mismatch ? mismatch + index : 0,
            cover ? cover + index : 0);
        placed_area = vizion_mask_area(placed, pixels);
        if (placed_area > 0) {
            memcpy(placed_keep + (size_t)placed_kept * (size_t)pixels, placed, (size_t)pixels);
            placed_kept++;
        }
        for (pixel = 0; pixel < pixels; pixel++) {
            int left = placed[pixel] != 0;
            int right = pattern[pixel] != 0;
            either[pixel] = left != right ? 255 : 0;
            if (either[pixel])
                miss_area++;
        }
        if (miss_area > 0) {
            memcpy(miss_keep + (size_t)miss_kept * (size_t)pixels, either, (size_t)pixels);
            miss_kept++;
        }
    }
    *placed_pieces = placed_kept;
    *miss_pieces = miss_kept;
    code = vizion_emit_kept(placed_keep, placed_kept, width, height,
        placed_rows, placed_columns, placed_lengths, placed_capacity, placed_written,
        placed_offsets, placed_counts, placed_cap);
    if (code != 0)
        goto done;
    code = vizion_emit_kept(miss_keep, miss_kept, width, height,
        miss_rows, miss_columns, miss_lengths, miss_capacity, miss_written,
        miss_offsets, miss_counts, miss_cap);
done:
    free(mask);
    free(placed);
    free(either);
    free(placed_keep);
    free(miss_keep);
    free(models);
    free(model_masks);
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

int vizion_region_align_selftest(void)
{
    int rows[80];
    int cols[80];
    int lens[80];
    int offsets[3];
    int counts[3];
    int pat_rows[10];
    int pat_cols[10];
    int pat_lens[10];
    int pat_offsets[1] = {0};
    int pat_counts[1];
    double drow[3];
    double dcol[3];
    double dphi[3];
    double overlap[3];
    double mismatch[3];
    double cover[3];
    int cursor = 0;
    int pat_cursor = 0;
    int placed_written = 0;
    int placed_pieces = 0;
    int miss_written = 0;
    int miss_pieces = 0;
    vizion_add_rect(pat_rows, pat_cols, pat_lens, &pat_cursor, 10, 10, 19, 19);
    pat_counts[0] = pat_cursor;
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 40, 19, 49);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 40, 40, 45, 45);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 30, 50, 34, 69);
    counts[2] = cursor - offsets[2];
    if (vizion_region_align_pose(rows, cols, lens, cursor, offsets, counts, 3,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, drow, dcol, dphi) != 0)
        return 1;
    if (drow[0] != 0.0 || dcol[0] != -30.0 || drow[1] != -28.0 || dcol[1] != -28.0)
        return 2;
    if (fabs(drow[2] + 17.5) > 1e-12 || dcol[2] != -45.0)
        return 3;
    if (vizion_region_align_apply(rows, cols, lens, cursor, offsets, counts, 3,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 0, overlap, mismatch, cover,
            0, 0, 0, 0, &placed_written, 0, 0, 0, &placed_pieces,
            0, 0, 0, 0, &miss_written, 0, 0, 0, &miss_pieces) != 0)
        return 4;
    if (overlap[0] != 100.0 || overlap[1] != 36.0 || overlap[2] != 50.0)
        return 5;
    if (cover[0] != 1.0 || fabs(cover[1] - 0.36) > 1e-12 || fabs(cover[2] - 0.5) > 1e-12)
        return 6;
    if (mismatch[0] != 0.0 || mismatch[1] != 64.0 || mismatch[2] != 100.0)
        return 7;
    if (placed_pieces != 3 || miss_pieces != 2)
        return 8;
    {
        int wide_rows[5];
        int wide_cols[5];
        int wide_lens[5];
        int tall_rows[20];
        int tall_cols[20];
        int tall_lens[20];
        int one_offsets[1] = {0};
        int wide_counts[1];
        int tall_counts[1];
        int wide_cursor = 0;
        int tall_cursor = 0;
        double one_phi[1];
        double one_row[1];
        double one_col[1];
        double one_overlap[1];
        vizion_add_rect(wide_rows, wide_cols, wide_lens, &wide_cursor, 50, 10, 54, 29);
        vizion_add_rect(tall_rows, tall_cols, tall_lens, &tall_cursor, 10, 70, 29, 74);
        wide_counts[0] = wide_cursor;
        tall_counts[0] = tall_cursor;
        if (vizion_region_align_pose(tall_rows, tall_cols, tall_lens, tall_cursor, one_offsets, tall_counts, 1,
                wide_rows, wide_cols, wide_lens, wide_cursor, one_offsets, wide_counts, 1,
                80, 60, one_row, one_col, one_phi) != 0)
            return 9;
        if (fabs(one_phi[0] + 1.5707963267948966) > 1e-12)
            return 10;
        if (vizion_region_align_apply(tall_rows, tall_cols, tall_lens, tall_cursor, one_offsets, tall_counts, 1,
                wide_rows, wide_cols, wide_lens, wide_cursor, one_offsets, wide_counts, 1,
                80, 60, 0, one_overlap, 0, 0,
                0, 0, 0, 0, &placed_written, 0, 0, 0, &placed_pieces,
                0, 0, 0, 0, &miss_written, 0, 0, 0, &miss_pieces) != 0)
            return 11;
        if (one_overlap[0] != 25.0)
            return 12;
        if (vizion_region_align_apply(tall_rows, tall_cols, tall_lens, tall_cursor, one_offsets, tall_counts, 1,
                wide_rows, wide_cols, wide_lens, wide_cursor, one_offsets, wide_counts, 1,
                80, 60, 1, one_overlap, 0, 0,
                0, 0, 0, 0, &placed_written, 0, 0, 0, &placed_pieces,
                0, 0, 0, 0, &miss_written, 0, 0, 0, &miss_pieces) != 0)
            return 13;
        if (one_overlap[0] != 100.0)
            return 14;
    }
    if (vizion_region_align_pose(rows, cols, lens, cursor, offsets, counts, 3,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 0, dcol, dphi) == 0)
        return 15;
    if (vizion_region_align_pose(rows, cols, lens, cursor, offsets, counts, 3,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            0, 60, drow, dcol, dphi) == 0)
        return 16;
    if (vizion_region_align_apply(rows, cols, lens, cursor, offsets, counts, 3,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 2, overlap, mismatch, cover,
            0, 0, 0, 0, &placed_written, 0, 0, 0, &placed_pieces,
            0, 0, 0, 0, &miss_written, 0, 0, 0, &miss_pieces) == 0)
        return 17;
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        double one_row[1];
        double one_col[1];
        double one_phi[1];
        if (vizion_region_align_pose(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1,
                pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1,
                8, 8, one_row, one_col, one_phi) != 0)
            return 18;
        if (one_row[0] != 0.0 || one_col[0] != 0.0 || one_phi[0] != 0.0)
            return 19;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        if (vizion_region_align_pose(rows, cols, lens, 0, empty_offsets, empty_counts, 1,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                80, 60, drow, dcol, dphi) == 0)
            return 20;
    }
    {
        int oob_rows[12];
        int oob_cols[12];
        int oob_lens[12];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        int row;
        double one_row[1];
        double one_col[1];
        double one_phi[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        for (row = 10; row <= 19; row++) {
            oob_rows[oob_cursor] = row;
            oob_cols[oob_cursor] = 10;
            oob_lens[oob_cursor] = 10;
            oob_cursor++;
        }
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_align_pose(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                80, 60, one_row, one_col, one_phi) != 0)
            return 21;
        if (one_row[0] != 0.0 || one_col[0] != 0.0)
            return 22;
    }
    {
        int far_rows[10];
        int far_cols[10];
        int far_lens[10];
        int far_offsets[1] = {0};
        int far_counts[1];
        int far_cursor = 0;
        double one_overlap[1];
        vizion_add_rect(far_rows, far_cols, far_lens, &far_cursor, 0, 0, 9, 9);
        far_counts[0] = far_cursor;
        if (vizion_region_align_apply(far_rows, far_cols, far_lens, far_cursor, far_offsets, far_counts, 1,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                20, 20, 0, one_overlap, 0, 0,
                0, 0, 0, 0, &placed_written, 0, 0, 0, &placed_pieces,
                0, 0, 0, 0, &miss_written, 0, 0, 0, &miss_pieces) != 0)
            return 23;
        if (placed_pieces != 1 || one_overlap[0] != 100.0)
            return 24;
    }
    {
        int two_rows[20];
        int two_cols[20];
        int two_lens[20];
        int two_offsets[2] = {0, 5};
        int two_counts[2] = {5, 5};
        int pat2_rows[20];
        int pat2_cols[20];
        int pat2_lens[20];
        int pat2_offsets[2] = {0, 5};
        int pat2_counts[2] = {5, 5};
        int two_cursor = 0;
        int pat2_cursor = 0;
        double two_row[2];
        double two_col[2];
        double two_phi[2];
        vizion_add_rect(two_rows, two_cols, two_lens, &two_cursor, 0, 0, 4, 4);
        vizion_add_rect(two_rows, two_cols, two_lens, &two_cursor, 0, 8, 4, 12);
        vizion_add_rect(pat2_rows, pat2_cols, pat2_lens, &pat2_cursor, 0, 0, 4, 4);
        vizion_add_rect(pat2_rows, pat2_cols, pat2_lens, &pat2_cursor, 8, 0, 12, 4);
        if (vizion_region_align_pose(two_rows, two_cols, two_lens, two_cursor, two_offsets, two_counts, 2,
                pat2_rows, pat2_cols, pat2_lens, pat2_cursor, pat2_offsets, pat2_counts, 2,
                40, 20, two_row, two_col, two_phi) != 0)
            return 25;
        if (two_row[0] != 0.0 || two_col[0] != 0.0 || two_row[1] != 8.0 || two_col[1] != -8.0)
            return 26;
        two_counts[1] = 0;
        if (vizion_region_align_pose(two_rows, two_cols, two_lens, two_cursor, two_offsets, two_counts, 2,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                40, 20, two_row, two_col, two_phi) == 0)
            return 27;
    }
    {
        int shift_rows[5];
        int shift_cols[5];
        int shift_lens[5];
        int pat_shift_rows[5];
        int pat_shift_cols[5];
        int pat_shift_lens[5];
        int one_offsets[1] = {0};
        int one_counts[1];
        int pat_counts_one[1];
        int shift_cursor = 0;
        int pat_shift_cursor = 0;
        double one_row[1];
        double one_col[1];
        double one_phi[1];
        double one_overlap[1];
        /* 5x5 對 4x4，列差 1.5，Python round 取偶數成 2。 */
        vizion_add_rect(pat_shift_rows, pat_shift_cols, pat_shift_lens, &pat_shift_cursor, 10, 10, 13, 13);
        vizion_add_rect(shift_rows, shift_cols, shift_lens, &shift_cursor, 8, 10, 12, 14);
        one_counts[0] = shift_cursor;
        pat_counts_one[0] = pat_shift_cursor;
        if (vizion_region_align_pose(shift_rows, shift_cols, shift_lens, shift_cursor, one_offsets, one_counts, 1,
                pat_shift_rows, pat_shift_cols, pat_shift_lens, pat_shift_cursor, one_offsets, pat_counts_one, 1,
                30, 30, one_row, one_col, one_phi) != 0)
            return 28;
        if (fabs(one_row[0] - 1.5) > 1e-12)
            return 29;
        if (vizion_region_align_apply(shift_rows, shift_cols, shift_lens, shift_cursor, one_offsets, one_counts, 1,
                pat_shift_rows, pat_shift_cols, pat_shift_lens, pat_shift_cursor, one_offsets, pat_counts_one, 1,
                30, 30, 0, one_overlap, 0, 0,
                0, 0, 0, 0, &placed_written, 0, 0, 0, &placed_pieces,
                0, 0, 0, 0, &miss_written, 0, 0, 0, &miss_pieces) != 0)
            return 30;
        if (placed_pieces != 1)
            return 31;
    }
    return 0;
}
