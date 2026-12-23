#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 形狀比對。輪廓、矩與分數走純量，避免和 OpenCV 的次序與捨入漂移。 */

static int vizion_canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    if (width > INT_MAX - 2 || height > INT_MAX - 2)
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

static int vizion_method_ok(int method)
{
    return method >= 1 && method <= 3;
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

static const int vizion_chain_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int vizion_chain_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

static int vizion_delta(int s, int step)
{
    int dir = s & 7;
    return vizion_chain_dx[dir] + vizion_chain_dy[dir] * step;
}

static int vizion_right_bound(int s, int s_end)
{
    return ((unsigned)(s - 1) < (unsigned)s_end);
}

/* Suzuki 外框追蹤，只在方向改變時留點，對齊 OpenCV CHAIN_APPROX_SIMPLE。 */
static int vizion_fetch_simple(
    signed char* img, int step, int x, int y,
    int* out_cols, int* out_rows, int* count, int capacity)
{
    signed char* i0 = img + y * step + x;
    signed char* i1;
    signed char* i3;
    signed char* i4 = 0;
    int s_end = 4;
    int s = 4;
    int prev_s;
    int px = x;
    int py = y;
    int guard = 0;
    int limit = step * 8 + 16;
    do {
        s = (s - 1) & 7;
        i1 = i0 + vizion_delta(s, step);
    } while (*i1 == 0 && s != s_end);
    if (s == s_end) {
        *i0 = (signed char)(2 | -128);
        if (*count >= capacity)
            return -2;
        out_cols[*count] = x - 1;
        out_rows[*count] = y - 1;
        (*count)++;
        return 0;
    }
    i3 = i0;
    prev_s = s ^ 4;
    for (;;) {
        if (++guard > limit)
            return -1;
        s_end = s;
        if (s > 15)
            s = 15;
        while (s < 15) {
            s++;
            i4 = i3 + vizion_delta(s, step);
            if (*i4 != 0)
                break;
        }
        s &= 7;
        if (vizion_right_bound(s, s_end))
            *i3 = (signed char)(2 | -128);
        else if (*i3 == 1)
            *i3 = 2;
        if (s != prev_s) {
            if (*count >= capacity)
                return -2;
            out_cols[*count] = px - 1;
            out_rows[*count] = py - 1;
            (*count)++;
            prev_s = s;
        }
        px += vizion_chain_dx[s];
        py += vizion_chain_dy[s];
        if (i4 == i0 && i3 == i1)
            break;
        i3 = i4;
        s = (s + 4) & 7;
    }
    return 0;
}

static double vizion_contour_area(const int* cols, const int* rows, int count)
{
    double area = 0.0;
    int i;
    if (count < 3)
        return 0.0;
    for (i = 0; i < count; i++) {
        int j = i + 1 == count ? 0 : i + 1;
        area += (double)cols[i] * (double)rows[j] - (double)cols[j] * (double)rows[i];
    }
    if (area < 0.0)
        area = -area;
    return area * 0.5;
}

static int vizion_outer_simple(
    const uint8_t* mask, int width, int height,
    int* best_cols, int* best_rows, int cap_pts, int* best_n)
{
    signed char* img = 0;
    int* cols_buf = 0;
    int* rows_buf = 0;
    int pad_w = width + 2;
    int pad_h = height + 2;
    int step;
    int y;
    int x;
    int prev;
    int p;
    int last_y;
    int last_x;
    double best_area = -1.0;
    int code = -1;
    if (pad_w > INT_MAX / pad_h)
        return -1;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cols_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    if (!img || !cols_buf || !rows_buf)
        goto done;
    step = pad_w;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (mask[(size_t)y * (size_t)width + x])
                img[(y + 1) * step + (x + 1)] = 1;
        }
    }
    *best_n = 0;
    last_y = 1;
    last_x = 0;
    for (y = 1; y <= height; y++) {
        prev = 0;
        x = 1;
        while (x <= width) {
            int n = 0;
            int is_hole = 0;
            p = img[y * step + x];
            if (p == prev) {
                x++;
                continue;
            }
            if (!(prev == 0 && p == 1)) {
                if (p != 0 || prev < 1) {
                    prev = p;
                    if (prev & ~1)
                        last_x = x, last_y = y;
                    x++;
                    continue;
                }
                if (prev & ~1)
                    last_x = x - 1, last_y = y;
                is_hole = 1;
            }
            if (is_hole || img[last_y * step + last_x] > 0) {
                prev = p;
                if (prev & ~1)
                    last_x = x, last_y = y;
                x++;
                continue;
            }
            last_y = y;
            last_x = x;
            code = vizion_fetch_simple(img, step, x, y, cols_buf, rows_buf, &n, cap_pts);
            if (code != 0)
                goto done;
            {
                double area = vizion_contour_area(cols_buf, rows_buf, n);
                /* OpenCV 5 清單與掃描相反，面積相同時留後掃到的那個。 */
                if (*best_n == 0 || area >= best_area) {
                    best_area = area;
                    *best_n = n;
                    memcpy(best_cols, cols_buf, (size_t)n * sizeof(int));
                    memcpy(best_rows, rows_buf, (size_t)n * sizeof(int));
                }
            }
            prev = img[y * step + x];
            x++;
        }
        last_y = y + 1;
        last_x = 0;
    }
    code = 0;
done:
    free(img);
    free(cols_buf);
    free(rows_buf);
    return code;
}

typedef struct vizion_hu_state {
    double hu[7];
} vizion_hu_state;

static int vizion_contour_hu(const int* cols, const int* rows, int count, double hu[7])
{
    double a00 = 0.0;
    double a10 = 0.0;
    double a01 = 0.0;
    double a20 = 0.0;
    double a11 = 0.0;
    double a02 = 0.0;
    double a30 = 0.0;
    double a21 = 0.0;
    double a12 = 0.0;
    double a03 = 0.0;
    double xi_1;
    double yi_1;
    double xi_12;
    double yi_12;
    double m00 = 0.0;
    double m10 = 0.0;
    double m01 = 0.0;
    double m20 = 0.0;
    double m11 = 0.0;
    double m02 = 0.0;
    double m30 = 0.0;
    double m21 = 0.0;
    double m12 = 0.0;
    double m03 = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double inv_m00 = 0.0;
    double mu20;
    double mu11;
    double mu02;
    double mu30;
    double mu21;
    double mu12;
    double mu03;
    double inv_sqrt_m00;
    double s2;
    double s3;
    double nu20;
    double nu11;
    double nu02;
    double nu30;
    double nu21;
    double nu12;
    double nu03;
    double t0;
    double t1;
    double q0;
    double q1;
    double n4;
    double s;
    double d;
    int i;
    if (count < 3)
        return -1;
    xi_1 = (double)cols[count - 1];
    yi_1 = (double)rows[count - 1];
    xi_12 = xi_1 * xi_1;
    yi_12 = yi_1 * yi_1;
    for (i = 0; i < count; i++) {
        double xi = (double)cols[i];
        double yi = (double)rows[i];
        double xi2 = xi * xi;
        double yi2 = yi * yi;
        double dxy = xi_1 * yi - xi * yi_1;
        double xii_1 = xi_1 + xi;
        double yii_1 = yi_1 + yi;
        a00 += dxy;
        a10 += dxy * xii_1;
        a01 += dxy * yii_1;
        a20 += dxy * (xi_1 * xii_1 + xi2);
        a11 += dxy * (xi_1 * (yii_1 + yi_1) + xi * (yii_1 + yi));
        a02 += dxy * (yi_1 * yii_1 + yi2);
        a30 += dxy * xii_1 * (xi_12 + xi2);
        a03 += dxy * yii_1 * (yi_12 + yi2);
        a21 += dxy * (xi_12 * (3.0 * yi_1 + yi) + 2.0 * xi * xi_1 * yii_1 + xi2 * (yi_1 + 3.0 * yi));
        a12 += dxy * (yi_12 * (3.0 * xi_1 + xi) + 2.0 * yi * yi_1 * xii_1 + yi2 * (xi_1 + 3.0 * xi));
        xi_1 = xi;
        yi_1 = yi;
        xi_12 = xi2;
        yi_12 = yi2;
    }
    if (fabs(a00) > (double)FLT_EPSILON) {
        double db1_2;
        double db1_6;
        double db1_12;
        double db1_24;
        double db1_20;
        double db1_60;
        if (a00 > 0.0) {
            db1_2 = 0.5;
            db1_6 = 0.16666666666666666666666666666667;
            db1_12 = 0.083333333333333333333333333333333;
            db1_24 = 0.041666666666666666666666666666667;
            db1_20 = 0.05;
            db1_60 = 0.016666666666666666666666666666667;
        } else {
            db1_2 = -0.5;
            db1_6 = -0.16666666666666666666666666666667;
            db1_12 = -0.083333333333333333333333333333333;
            db1_24 = -0.041666666666666666666666666666667;
            db1_20 = -0.05;
            db1_60 = -0.016666666666666666666666666666667;
        }
        m00 = a00 * db1_2;
        m10 = a10 * db1_6;
        m01 = a01 * db1_6;
        m20 = a20 * db1_12;
        m11 = a11 * db1_24;
        m02 = a02 * db1_12;
        m30 = a30 * db1_20;
        m21 = a21 * db1_60;
        m12 = a12 * db1_60;
        m03 = a03 * db1_20;
    }
    if (fabs(m00) > DBL_EPSILON) {
        inv_m00 = 1.0 / m00;
        cx = m10 * inv_m00;
        cy = m01 * inv_m00;
    }
    mu20 = m20 - m10 * cx;
    mu11 = m11 - m10 * cy;
    mu02 = m02 - m01 * cy;
    mu30 = m30 - cx * (3.0 * mu20 + cx * m10);
    mu11 += mu11;
    mu21 = m21 - cx * (mu11 + cx * m01) - cy * mu20;
    mu12 = m12 - cy * (mu11 + cy * m10) - cx * mu02;
    mu03 = m03 - cy * (3.0 * mu02 + cy * m01);
    inv_sqrt_m00 = sqrt(fabs(inv_m00));
    s2 = inv_m00 * inv_m00;
    s3 = s2 * inv_sqrt_m00;
    nu20 = mu20 * s2;
    nu11 = mu11 * s2;
    nu02 = mu02 * s2;
    nu30 = mu30 * s3;
    nu21 = mu21 * s3;
    nu12 = mu12 * s3;
    nu03 = mu03 * s3;
    t0 = nu30 + nu12;
    t1 = nu21 + nu03;
    q0 = t0 * t0;
    q1 = t1 * t1;
    n4 = 4.0 * nu11;
    s = nu20 + nu02;
    d = nu20 - nu02;
    hu[0] = s;
    hu[1] = d * d + n4 * nu11;
    hu[3] = q0 + q1;
    hu[5] = d * (q0 - q1) + n4 * t0 * t1;
    t0 *= q0 - 3.0 * q1;
    t1 *= 3.0 * q0 - q1;
    q0 = nu30 - 3.0 * nu12;
    q1 = 3.0 * nu21 - nu03;
    hu[2] = q0 * q0 + q1 * q1;
    hu[4] = q0 * t0 + q1 * t1;
    hu[6] = q1 * t0 - q0 * t1;
    return 0;
}

static double vizion_match_hu(const double ma[7], const double mb[7], int method)
{
    const double eps = 1.e-5;
    double result = 0.0;
    int any_a = 0;
    int any_b = 0;
    int i;
    for (i = 0; i < 7; i++) {
        double ama = fabs(ma[i]);
        double amb = fabs(mb[i]);
        int sma;
        int smb;
        if (ama > 0.0)
            any_a = 1;
        if (amb > 0.0)
            any_b = 1;
        if (ma[i] > 0.0)
            sma = 1;
        else if (ma[i] < 0.0)
            sma = -1;
        else
            sma = 0;
        if (mb[i] > 0.0)
            smb = 1;
        else if (mb[i] < 0.0)
            smb = -1;
        else
            smb = 0;
        if (ama > eps && amb > eps) {
            if (method == 1) {
                ama = 1.0 / ((double)sma * log10(ama));
                amb = 1.0 / ((double)smb * log10(amb));
                result += fabs(-ama + amb);
            } else if (method == 2) {
                ama = (double)sma * log10(ama);
                amb = (double)smb * log10(amb);
                result += fabs(-ama + amb);
            } else {
                double mmm;
                ama = (double)sma * log10(ama);
                amb = (double)smb * log10(amb);
                mmm = fabs((ama - amb) / ama);
                if (result < mmm)
                    result = mmm;
            }
        }
    }
    if (any_a != any_b)
        result = DBL_MAX;
    return result;
}

static int vizion_object_hu(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double hu[7])
{
    uint8_t* mask = 0;
    int* cols = 0;
    int* rows_buf = 0;
    int pixels;
    int cap_pts;
    int n = 0;
    int code = -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    pixels = width * height;
    cap_pts = pixels * 2 + 8;
    if (cap_pts < 16)
        cap_pts = 16;
    mask = (uint8_t*)malloc((size_t)pixels);
    cols = (int*)malloc((size_t)cap_pts * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    if (!mask || !cols || !rows_buf)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    if (vizion_mask_area(mask, pixels) < 1)
        goto done;
    if (vizion_outer_simple(mask, width, height, cols, rows_buf, cap_pts, &n) != 0)
        goto done;
    if (n < 3)
        goto done;
    code = vizion_contour_hu(cols, rows_buf, n, hu);
done:
    free(mask);
    free(cols);
    free(rows_buf);
    return code;
}

/* 每個物件和對應範本的形狀分數。範本只有一個時會拿去比對每一個物件。 */
int vizion_region_shape_scores(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height, int pat_width, int pat_height, int method,
    double* scores)
{
    vizion_hu_state* models = 0;
    int index;
    if (!scores || !vizion_method_ok(method))
        return -1;
    if (!vizion_runs_ok(rows, columns, lengths, run_count) || !vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    if (!vizion_runs_ok(pat_rows, pat_columns, pat_lengths, pat_run_count) || !vizion_pack_ok(pat_offsets, pat_counts, patterns, pat_run_count))
        return -1;
    if (patterns != 1 && patterns != objects)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_canvas_ok(pat_width, pat_height))
        return -1;
    models = (vizion_hu_state*)malloc((size_t)patterns * sizeof(vizion_hu_state));
    if (!models)
        return -1;
    for (index = 0; index < patterns; index++) {
        if (vizion_object_hu(pat_rows + pat_offsets[index], pat_columns + pat_offsets[index], pat_lengths + pat_offsets[index],
                pat_counts[index], pat_width, pat_height, models[index].hu) != 0) {
            free(models);
            return -1;
        }
    }
    for (index = 0; index < objects; index++) {
        double hu[7];
        int model = patterns == 1 ? 0 : index;
        if (vizion_object_hu(rows + offsets[index], columns + offsets[index], lengths + offsets[index],
                counts[index], width, height, hu) != 0) {
            free(models);
            return -1;
        }
        scores[index] = vizion_match_hu(hu, models[model].hu, method);
    }
    free(models);
    return 0;
}

/* 每個物件外輪廓的七個 Hu 不變矩，不看位置、角度和大小。 */
int vizion_region_hu_moments(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double* hu)
{
    int index;
    if (!hu || !vizion_canvas_ok(width, height))
        return -1;
    if (!vizion_runs_ok(rows, columns, lengths, run_count) || !vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    for (index = 0; index < objects; index++) {
        if (vizion_object_hu(rows + offsets[index], columns + offsets[index], lengths + offsets[index],
                counts[index], width, height, hu + (size_t)index * 7) != 0)
            return -1;
    }
    return 0;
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

int vizion_region_match_selftest(void)
{
    int rows[80];
    int cols[80];
    int lens[80];
    int offsets[4];
    int counts[4];
    int pat_rows[10];
    int pat_cols[10];
    int pat_lens[10];
    int pat_offsets[1] = {0};
    int pat_counts[1];
    double scores[4];
    double hu[7];
    int cursor = 0;
    int pat_cursor = 0;
    vizion_add_rect(pat_rows, pat_cols, pat_lens, &pat_cursor, 10, 10, 19, 19);
    pat_counts[0] = pat_cursor;
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 40, 19, 49);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 40, 40, 54, 54);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    {
        static const int tilt_rows[17] = {22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38};
        static const int tilt_cols[17] = {56, 56, 55, 55, 55, 54, 54, 54, 53, 53, 53, 52, 52, 54, 57, 60, 63};
        static const int tilt_lens[17] = {2, 5, 9, 12, 14, 15, 14, 14, 15, 14, 14, 15, 14, 12, 9, 5, 2};
        int i;
        for (i = 0; i < 17; i++) {
            rows[cursor] = tilt_rows[i];
            cols[cursor] = tilt_cols[i];
            lens[cursor] = tilt_lens[i];
            cursor++;
        }
    }
    counts[2] = cursor - offsets[2];
    offsets[3] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 30, 10, 34, 39);
    counts[3] = cursor - offsets[3];
    if (vizion_region_shape_scores(rows, cols, lens, cursor, offsets, counts, 4,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 80, 60, 1, scores) != 0)
        return 1;
    if (scores[0] != 0.0 || fabs(scores[1]) > 1e-12)
        return 2;
    if (fabs(scores[2] - 0.001793327482459972) > 1e-9)
        return 3;
    if (fabs(scores[3] - 3.461924208773209) > 1e-9)
        return 4;
    if (vizion_region_shape_scores(rows, cols, lens, cursor, offsets, counts, 4,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 80, 60, 2, scores) != 0)
        return 5;
    if (fabs(scores[3] - 0.5674928370322976) > 1e-9)
        return 6;
    if (vizion_region_shape_scores(rows, cols, lens, cursor, offsets, counts, 4,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 80, 60, 3, scores) != 0)
        return 7;
    if (fabs(scores[3] - 2.6939006517902793) > 1e-9)
        return 8;
    if (vizion_region_hu_moments(pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1, 80, 60, hu) != 0)
        return 9;
    if (fabs(hu[0] - 1.0 / 6.0) > 1e-9)
        return 10;
    {
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        if (vizion_region_shape_scores(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                80, 60, 80, 60, 1, scores) == 0)
            return 11;
        if (vizion_region_hu_moments(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 80, 60, hu) == 0)
            return 12;
    }
    {
        int line_rows[1] = {2};
        int line_cols[1] = {2};
        int line_lens[1] = {7};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        if (vizion_region_shape_scores(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                20, 10, 80, 60, 1, scores) == 0)
            return 13;
    }
    if (vizion_region_shape_scores(rows, cols, lens, cursor, offsets, counts, 4,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 80, 60, 4, scores) == 0)
        return 14;
    if (vizion_region_shape_scores(rows, cols, lens, cursor, offsets, counts, 4,
            pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
            80, 60, 80, 60, 1, 0) == 0)
        return 15;
    if (vizion_region_hu_moments(pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1, 0, 60, hu) == 0)
        return 16;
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
        double two_scores[2];
        vizion_add_rect(two_rows, two_cols, two_lens, &two_cursor, 0, 0, 4, 4);
        vizion_add_rect(two_rows, two_cols, two_lens, &two_cursor, 0, 8, 4, 12);
        vizion_add_rect(pat2_rows, pat2_cols, pat2_lens, &pat2_cursor, 0, 0, 4, 4);
        vizion_add_rect(pat2_rows, pat2_cols, pat2_lens, &pat2_cursor, 8, 0, 12, 8);
        if (vizion_region_shape_scores(two_rows, two_cols, two_lens, two_cursor, two_offsets, two_counts, 2,
                pat2_rows, pat2_cols, pat2_lens, pat2_cursor, pat2_offsets, pat2_counts, 2,
                40, 20, 40, 20, 1, two_scores) != 0)
            return 17;
        if (two_scores[0] != 0.0 || fabs(two_scores[1] - 0.18281158039495282) > 1e-9)
            return 18;
        if (vizion_region_shape_scores(two_rows, two_cols, two_lens, two_cursor, two_offsets, two_counts, 2,
                pat2_rows, pat2_cols, pat2_lens, pat2_cursor, pat2_offsets, pat2_counts, 2,
                40, 20, 40, 20, 1, two_scores) != 0)
            return 19;
        two_counts[1] = 0;
        if (vizion_region_shape_scores(two_rows, two_cols, two_lens, two_cursor, two_offsets, two_counts, 2,
                pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1,
                40, 20, 80, 60, 1, two_scores) == 0)
            return 20;
    }
    {
        int hole_rows[8] = {2, 3, 4, 4, 5, 5, 6, 7};
        int hole_cols[8] = {2, 2, 2, 6, 2, 6, 2, 2};
        int hole_lens[8] = {6, 6, 2, 2, 2, 2, 6, 6};
        int hole_offsets[1] = {0};
        int hole_counts[1] = {8};
        if (vizion_region_hu_moments(hole_rows, hole_cols, hole_lens, 8, hole_offsets, hole_counts, 1, 10, 10, hu) != 0)
            return 21;
        if (fabs(hu[0] - 1.0 / 6.0) > 1e-9)
            return 22;
    }
    {
        int blob_rows[2] = {2, 7};
        int blob_cols[2] = {2, 7};
        int blob_lens[2] = {1, 1};
        int blob_offsets[1] = {0};
        int blob_counts[1] = {2};
        if (vizion_region_hu_moments(blob_rows, blob_cols, blob_lens, 2, blob_offsets, blob_counts, 1, 10, 10, hu) == 0)
            return 23;
    }
    if (vizion_region_hu_moments(pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1, 80, 60, 0) == 0)
        return 24;
    if (vizion_region_hu_moments(pat_rows, pat_cols, pat_lens, pat_cursor, pat_offsets, pat_counts, 1, INT_MAX, 60, hu) == 0)
        return 25;
    {
        int edge_rows[10];
        int edge_cols[10];
        int edge_lens[10];
        int edge_offsets[1] = {0};
        int edge_counts[1];
        int edge_cursor = 0;
        vizion_add_rect(edge_rows, edge_cols, edge_lens, &edge_cursor, 0, 0, 9, 9);
        edge_counts[0] = edge_cursor;
        if (vizion_region_hu_moments(edge_rows, edge_cols, edge_lens, edge_cursor, edge_offsets, edge_counts, 1, 10, 10, hu) != 0)
            return 26;
        if (fabs(hu[0] - 1.0 / 6.0) > 1e-9)
            return 27;
    }
    {
        int oob_rows[12];
        int oob_cols[12];
        int oob_lens[12];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        int row;
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        for (row = 0; row < 10; row++) {
            oob_rows[oob_cursor] = row;
            oob_cols[oob_cursor] = -2;
            oob_lens[oob_cursor] = 12;
            oob_cursor++;
        }
        oob_rows[oob_cursor] = 10;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_hu_moments(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 10, 10, hu) != 0)
            return 28;
        if (fabs(hu[0] - 1.0 / 6.0) > 1e-9)
            return 29;
    }
    {
        int two_rows[1] = {1};
        int two_cols[1] = {1};
        int two_lens[1] = {2};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        if (vizion_region_hu_moments(two_rows, two_cols, two_lens, 1, one_offsets, one_counts, 1, 8, 8, hu) == 0)
            return 30;
    }
    return 0;
}
