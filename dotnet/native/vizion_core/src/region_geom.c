#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 仿射、裁切、多邊形與橢圓產生、點列舉、外形轉換，以及線段、轉置、格線、內切圓。 */

void vizion_fill_bytes_sse2(uint8_t* dst, int count, uint8_t value);
void vizion_fill_bytes_avx2(uint8_t* dst, int count, uint8_t value);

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

static void vizion_fill_bytes(uint8_t* dst, int count, uint8_t value)
{
    int flags;
    if (count <= 0)
        return;
    flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_fill_bytes_avx2(dst, count, value);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_fill_bytes_sse2(dst, count, value);
    else
        memset(dst, value, (size_t)count);
}

static void vizion_fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    vizion_fill_bytes(mask, width * height, 0);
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

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static int vizion_round_int(double value)
{
    if (value >= 0.0)
        return (int)floor(value + 0.5);
    return (int)ceil(value - 0.5);
}

static int vizion_finite(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

/* 仿射最近鄰：先求反矩陣，再用目的像素回推來源，畫布大小不變。 */
int vizion_region_affine(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double m00, double m01, double m02, double m10, double m11, double m12,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src = 0;
    uint8_t* dst = 0;
    double det;
    double inv00;
    double inv01;
    double inv10;
    double inv11;
    int row;
    int col;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (!vizion_finite(m00) || !vizion_finite(m01) || !vizion_finite(m02)
        || !vizion_finite(m10) || !vizion_finite(m11) || !vizion_finite(m12))
        return -1;
    det = m00 * m11 - m01 * m10;
    if (fabs(det) < 1.0e-15)
        return -1;
    inv00 = m11 / det;
    inv01 = -m01 / det;
    inv10 = -m10 / det;
    inv11 = m00 / det;
    src = (uint8_t*)malloc((size_t)width * (size_t)height);
    dst = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!src || !dst)
        goto done;
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    vizion_fill_bytes(dst, width * height, 0);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double dr = (double)row - m02;
            double dc = (double)col - m12;
            double rs = inv00 * dr + inv01 * dc;
            double cs = inv10 * dr + inv11 * dc;
            int ir = vizion_round_int(rs);
            int ic = vizion_round_int(cs);
            if ((unsigned)ic < (unsigned)width && (unsigned)ir < (unsigned)height
                && src[(size_t)ir * (size_t)width + ic])
                dst[(size_t)row * (size_t)width + col] = 255;
        }
    }
    code = vizion_mask_runs(dst, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(src);
    free(dst);
    return code;
}

/* 矩形裁切行程，區外像素清掉。座標含頭含尾，超出畫布會先夾住。 */
int vizion_region_clip(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int row1, int column1, int row2, int column2,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int* rect_rows = 0;
    int* rect_cols = 0;
    int* rect_lens = 0;
    int rect_count = 0;
    int need = 0;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (row2 < row1 || column2 < column1)
        return -1;
    if (vizion_region_gen_rect(row1, column1, row2, column2, width, height, 0, 0, 0, 0, &need) != 0)
        return -1;
    if (need == 0) {
        *written = 0;
        return 0;
    }
    rect_rows = (int*)malloc((size_t)need * sizeof(int));
    rect_cols = (int*)malloc((size_t)need * sizeof(int));
    rect_lens = (int*)malloc((size_t)need * sizeof(int));
    if (!rect_rows || !rect_cols || !rect_lens)
        goto done;
    if (vizion_region_gen_rect(row1, column1, row2, column2, width, height, rect_rows, rect_cols, rect_lens, need, &rect_count) != 0)
        goto done;
    code = vizion_region_combine(rows, columns, lengths, count, rect_rows, rect_cols, rect_lens, rect_count, width, height, 0,
        out_rows, out_columns, out_lengths, capacity, written);
done:
    free(rect_rows);
    free(rect_cols);
    free(rect_lens);
    return code;
}

static int vizion_on_segment(double row, double col, double r0, double c0, double r1, double c1)
{
    double cross = (c1 - c0) * (row - r0) - (r1 - r0) * (col - c0);
    double dot;
    if (fabs(cross) > 1e-6)
        return 0;
    dot = (col - c0) * (col - c1) + (row - r0) * (row - r1);
    return dot <= 1e-6;
}

static int vizion_point_in_polygon(double row, double col, const double* rows, const double* cols, int n)
{
    int i;
    int inside = 0;
    for (i = 0; i < n; i++) {
        int j = (i + 1) % n;
        double r0 = rows[i];
        double c0 = cols[i];
        double r1 = rows[j];
        double c1 = cols[j];
        if (vizion_on_segment(row, col, r0, c0, r1, c1))
            return 1;
        if ((r0 > row) != (r1 > row)) {
            double at = c0 + (row - r0) * (c1 - c0) / (r1 - r0);
            if (col < at)
                inside = !inside;
        }
    }
    return inside;
}

static int vizion_fill_scanline_polygon(uint8_t* mask, int width, int height, const double* row_pts, const double* col_pts, int n)
{
    double* rows;
    double* cols;
    int i;
    int row;
    int col;
    if (n < 3)
        return -1;
    rows = (double*)malloc((size_t)n * sizeof(double));
    cols = (double*)malloc((size_t)n * sizeof(double));
    if (!rows || !cols) {
        free(rows);
        free(cols);
        return -1;
    }
    for (i = 0; i < n; i++) {
        if (!vizion_finite(row_pts[i]) || !vizion_finite(col_pts[i])) {
            free(rows);
            free(cols);
            return -1;
        }
        rows[i] = (double)vizion_round_int(row_pts[i]);
        cols[i] = (double)vizion_round_int(col_pts[i]);
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (vizion_point_in_polygon((double)row, (double)col, rows, cols, n))
                mask[(size_t)row * (size_t)width + col] = 255;
        }
    }
    free(rows);
    free(cols);
    return 0;
}

/* 以多邊形頂點列、行填滿區域。至少三個點。 */
int vizion_region_fill_polygon(
    const double* rows, const double* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int code;
    if (!rows || !columns || !written || !vizion_canvas_ok(width, height) || count < 3)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    vizion_fill_bytes(mask, width * height, 0);
    if (vizion_fill_scanline_polygon(mask, width, height, rows, columns, count) != 0) {
        free(mask);
        return -1;
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 旋轉矩形：中心列、行，角度弳度，兩半軸長。頂點順序與 Python 相同。 */
int vizion_region_gen_rect2(
    double row, double column, double phi, double length1, double length2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    double cosine;
    double sine;
    double along_col;
    double along_row;
    double side_col;
    double side_row;
    double row_pts[4];
    double col_pts[4];
    static const int signs[4][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};
    int index;
    if (!written || !vizion_canvas_ok(width, height) || length1 < 0.0 || length2 < 0.0)
        return -1;
    if (!vizion_finite(row) || !vizion_finite(column) || !vizion_finite(phi)
        || !vizion_finite(length1) || !vizion_finite(length2))
        return -1;
    cosine = cos(phi);
    sine = sin(phi);
    along_col = length1 * cosine;
    along_row = length1 * sine;
    side_col = -length2 * sine;
    side_row = length2 * cosine;
    for (index = 0; index < 4; index++) {
        double sc = (double)signs[index][0];
        double ss = (double)signs[index][1];
        col_pts[index] = column + sc * along_col + ss * side_col;
        row_pts[index] = row + sc * along_row + ss * side_row;
    }
    return vizion_region_fill_polygon(row_pts, col_pts, 4, width, height, out_rows, out_columns, out_lengths, capacity, written);
}

/* 實心橢圓：中心列、行，角度弳度，兩半軸四捨五入成像素。 */
int vizion_region_gen_ellipse(
    double row, double column, double phi, double radius1, double radius2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    double cosine;
    double sine;
    int a;
    int b;
    int row_idx;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || radius1 <= 0.0 || radius2 <= 0.0)
        return -1;
    if (!vizion_finite(row) || !vizion_finite(column) || !vizion_finite(phi)
        || !vizion_finite(radius1) || !vizion_finite(radius2))
        return -1;
    a = vizion_round_int(radius1);
    b = vizion_round_int(radius2);
    if (a < 1)
        a = 1;
    if (b < 1)
        b = 1;
    cosine = cos(phi);
    sine = sin(phi);
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    vizion_fill_bytes(mask, width * height, 0);
    for (row_idx = 0; row_idx < height; row_idx++) {
        int col_idx;
        for (col_idx = 0; col_idx < width; col_idx++) {
            double dr = (double)row_idx - row;
            double dc = (double)col_idx - column;
            double nr = dr * cosine + dc * sine;
            double nc = -dr * sine + dc * cosine;
            if ((nr * nr) / ((double)a * (double)a) + (nc * nc) / ((double)b * (double)b) <= 1.0 + 1e-9)
                mask[(size_t)row_idx * (size_t)width + col_idx] = 255;
        }
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 依列再行列出前景像素座標。 */
int vizion_region_enumerate_points(
    const int* rows, const int* columns, const int* lengths, int count,
    int* out_rows, int* out_columns, int capacity, int* written)
{
    long long total = 0;
    int index;
    int cursor = 0;
    if (!written || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    for (index = 0; index < count; index++) {
        if (lengths[index] < 0)
            return -1;
        total += lengths[index];
        if (total > INT_MAX)
            return -1;
    }
    if (!out_rows || !out_columns) {
        *written = (int)total;
        return 0;
    }
    if (capacity < (int)total)
        return -2;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        for (step = 0; step < length; step++) {
            out_rows[cursor] = row;
            out_columns[cursor] = start + step;
            cursor++;
        }
    }
    *written = (int)total;
    return 0;
}

/* 把離散點收成區域行程。越界的點略過。 */
int vizion_region_from_points(
    const int* rows, const int* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int i;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || count < 0)
        return -1;
    if (count > 0 && (!rows || !columns))
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    for (i = 0; i < count; i++) {
        int row = rows[i];
        int col = columns[i];
        if ((unsigned)row < (unsigned)height && (unsigned)col < (unsigned)width)
            mask[(size_t)row * (size_t)width + col] = 255;
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

static int vizion_collect_points_heap(const int* rows, const int* columns, const int* lengths, int count,
    double** row_pts, double** col_pts, int* point_count)
{
    long long total = 0;
    int index;
    int cursor = 0;
    double* rr;
    double* cc;
    *row_pts = 0;
    *col_pts = 0;
    *point_count = 0;
    for (index = 0; index < count; index++) {
        if (lengths[index] < 0)
            return -1;
        total += lengths[index];
        if (total > 8000000)
            return -1;
    }
    if (total == 0)
        return 0;
    rr = (double*)malloc((size_t)total * sizeof(double));
    cc = (double*)malloc((size_t)total * sizeof(double));
    if (!rr || !cc) {
        free(rr);
        free(cc);
        return -1;
    }
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        for (step = 0; step < length; step++) {
            rr[cursor] = (double)row;
            cc[cursor] = (double)(start + step);
            cursor++;
        }
    }
    *row_pts = rr;
    *col_pts = cc;
    *point_count = cursor;
    return 0;
}

static void vizion_equivalent_ellipse(const double* row_pts, const double* col_pts, int n,
    double* out_row, double* out_col, double* ra, double* rb, double* phi)
{
    double m00 = 0.0;
    double m10 = 0.0;
    double m01 = 0.0;
    double m20 = 0.0;
    double m02 = 0.0;
    double m11 = 0.0;
    int i;
    for (i = 0; i < n; i++) {
        double r = row_pts[i];
        double c = col_pts[i];
        m00 += 1.0;
        m10 += c;
        m01 += r;
        m20 += c * c;
        m02 += r * r;
        m11 += c * r;
    }
    if (m00 <= 0.0) {
        *ra = *rb = *phi = 0.0;
        *out_row = *out_col = 0.0;
        return;
    }
    {
        double cx = m10 / m00;
        double ry = m01 / m00;
        double mu20 = m20 / m00 - cx * cx;
        double mu02 = m02 / m00 - ry * ry;
        double mu11 = m11 / m00 - cx * ry;
        double spread = hypot(mu20 - mu02, 2.0 * mu11);
        double major = (mu20 + mu02 + spread) / m00;
        double minor = (mu20 + mu02 - spread) / m00;
        if (major < 0.0)
            major = 0.0;
        if (minor < 0.0)
            minor = 0.0;
        if (mu20 + mu02 < 1e-6)
            *phi = 0.0;
        else
            *phi = 0.5 * atan2(2.0 * mu11, mu20 - mu02);
        *ra = sqrt(2.0 * major);
        *rb = sqrt(2.0 * minor);
        *out_row = ry;
        *out_col = cx;
    }
}

static int vizion_circle_covers(double cx, double cy, double radius, const double* rows, const double* cols, int n)
{
    int i;
    double limit = radius + 1e-7;
    double limit_sq = limit * limit;
    for (i = 0; i < n; i++) {
        double dx = cols[i] - cx;
        double dy = rows[i] - cy;
        if (dx * dx + dy * dy > limit_sq)
            return 0;
    }
    return 1;
}

static void vizion_circle_two(double r0, double c0, double r1, double c1, double* cy, double* cx, double* radius)
{
    *cy = 0.5 * (r0 + r1);
    *cx = 0.5 * (c0 + c1);
    *radius = 0.5 * hypot(r1 - r0, c1 - c0);
}

static int vizion_circle_three(double r0, double c0, double r1, double c1, double r2, double c2,
    double* cy, double* cx, double* radius)
{
    double d = 2.0 * (c0 * (r1 - r2) + c1 * (r2 - r0) + c2 * (r0 - r1));
    double ux;
    double uy;
    if (fabs(d) < 1e-12)
        return 0;
    ux = ((c0 * c0 + r0 * r0) * (r1 - r2) + (c1 * c1 + r1 * r1) * (r2 - r0) + (c2 * c2 + r2 * r2) * (r0 - r1)) / d;
    uy = ((c0 * c0 + r0 * r0) * (c2 - c1) + (c1 * c1 + r1 * r1) * (c0 - c2) + (c2 * c2 + r2 * r2) * (c1 - c0)) / d;
    *cx = ux;
    *cy = uy;
    *radius = hypot(c0 - ux, r0 - uy);
    return 1;
}

static int vizion_min_enclosing_circle(const double* rows, const double* cols, int n, double* cy, double* cx, double* radius)
{
    int i;
    int j;
    int k;
    double best = 1.0e300;
    double best_r = 0.0;
    double best_c = 0.0;
    if (n <= 0)
        return -1;
    if (n == 1) {
        *cy = rows[0];
        *cx = cols[0];
        *radius = 0.0;
        return 0;
    }
    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            double cr;
            double cc;
            double rad;
            vizion_circle_two(rows[i], cols[i], rows[j], cols[j], &cr, &cc, &rad);
            if (rad < best && vizion_circle_covers(cc, cr, rad, rows, cols, n)) {
                best = rad;
                best_r = cr;
                best_c = cc;
            }
        }
    }
    if (n <= 48) {
        for (i = 0; i < n; i++) {
            for (j = i + 1; j < n; j++) {
                for (k = j + 1; k < n; k++) {
                    double cr;
                    double cc;
                    double rad;
                    if (!vizion_circle_three(rows[i], cols[i], rows[j], cols[j], rows[k], cols[k], &cr, &cc, &rad))
                        continue;
                    if (rad < best && vizion_circle_covers(cc, cr, rad, rows, cols, n)) {
                        best = rad;
                        best_r = cr;
                        best_c = cc;
                    }
                }
            }
        }
    } else {
        /* 點很多時用 Ritter：先取最遠點對，再把落在圓外的點往外推。 */
        int far_i = 0;
        int far_j = 1;
        double far = -1.0;
        for (i = 0; i < n; i++) {
            for (j = i + 1; j < n; j++) {
                double d = hypot(rows[i] - rows[j], cols[i] - cols[j]);
                if (d > far) {
                    far = d;
                    far_i = i;
                    far_j = j;
                }
            }
        }
        vizion_circle_two(rows[far_i], cols[far_i], rows[far_j], cols[far_j], &best_r, &best_c, &best);
        for (i = 0; i < n; i++) {
            double dx = cols[i] - best_c;
            double dy = rows[i] - best_r;
            double d = hypot(dx, dy);
            if (d > best + 1e-9) {
                double nr = (best + d) * 0.5;
                best_c += (d - best) * dx / (2.0 * d);
                best_r += (d - best) * dy / (2.0 * d);
                best = nr;
            }
        }
    }
    if (best >= 1.0e299)
        return -1;
    *cy = best_r;
    *cx = best_c;
    *radius = best;
    return 0;
}

static int vizion_build_hull(const double* row_pts, const double* col_pts, int point_count,
    double* hr, double* hc, int hull_cap, int* hull_count)
{
    int* indices;
    int i;
    int count = 0;
    if (point_count < 1)
        return -1;
    indices = (int*)malloc((size_t)point_count * sizeof(int));
    if (!indices)
        return -1;
    for (i = 0; i < point_count; i++)
        indices[i] = i;
    for (i = 0; i < point_count - 1; i++) {
        int best = i;
        int j;
        for (j = i + 1; j < point_count; j++) {
            if (col_pts[indices[j]] < col_pts[indices[best]]
                || (col_pts[indices[j]] == col_pts[indices[best]] && row_pts[indices[j]] < row_pts[indices[best]]))
                best = j;
        }
        if (best != i) {
            int tmp = indices[i];
            indices[i] = indices[best];
            indices[best] = tmp;
        }
    }
    for (i = 0; i < point_count; i++) {
        double px = col_pts[indices[i]];
        double py = row_pts[indices[i]];
        while (count >= 2) {
            double ax = hc[count - 2];
            double ay = hr[count - 2];
            double bx = hc[count - 1];
            double by = hr[count - 1];
            double cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
            if (cross <= 0.0)
                count--;
            else
                break;
        }
        if (count >= hull_cap) {
            free(indices);
            return -1;
        }
        hr[count] = py;
        hc[count] = px;
        count++;
    }
    {
        int lower = count;
        for (i = point_count - 2; i >= 0; i--) {
            double px = col_pts[indices[i]];
            double py = row_pts[indices[i]];
            while (count > lower) {
                double ax = hc[count - 2];
                double ay = hr[count - 2];
                double bx = hc[count - 1];
                double by = hr[count - 1];
                double cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                if (cross <= 0.0)
                    count--;
                else
                    break;
            }
            if (count >= hull_cap) {
                free(indices);
                return -1;
            }
            hr[count] = py;
            hc[count] = px;
            count++;
        }
        if (count > 1)
            count--;
    }
    free(indices);
    *hull_count = count;
    return 0;
}

static void vizion_dt1d_local(const float* f, int n, float* d, int* v, float* z)
{
    int k = 0;
    int q;
    v[0] = 0;
    z[0] = -1.0e20f;
    z[1] = 1.0e20f;
    for (q = 1; q < n; q++) {
        float s;
        int r = v[k];
        s = ((f[q] + (float)q * (float)q) - (f[r] + (float)r * (float)r)) / (2.0f * (float)(q - r));
        while (s <= z[k]) {
            k--;
            r = v[k];
            s = ((f[q] + (float)q * (float)q) - (f[r] + (float)r * (float)r)) / (2.0f * (float)(q - r));
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1.0e20f;
    }
    k = 0;
    for (q = 0; q < n; q++) {
        int r;
        while (z[k + 1] < (float)q)
            k++;
        r = v[k];
        d[q] = (float)(q - r) * (float)(q - r) + f[r];
    }
}

static int vizion_euclid_inside(const uint8_t* mask, int width, int height, float* dist)
{
    float* column = 0;
    float* work = 0;
    float* envelope = 0;
    int* sites = 0;
    int row;
    int col;
    int n = width > height ? width : height;
    int pixels = width * height;
    int seeds = 0;
    column = (float*)malloc((size_t)n * sizeof(float));
    work = (float*)malloc((size_t)n * sizeof(float));
    envelope = (float*)malloc(((size_t)n + 1) * sizeof(float));
    sites = (int*)malloc((size_t)n * sizeof(int));
    if (!column || !work || !envelope || !sites) {
        free(column);
        free(work);
        free(envelope);
        free(sites);
        return -1;
    }
    for (row = 0; row < pixels; row++) {
        dist[row] = mask[row] ? 1.0e12f : 0.0f;
        if (!mask[row])
            seeds++;
    }
    if (seeds == 0) {
        for (row = 0; row < pixels; row++)
            dist[row] = (float)(width + height);
        free(column);
        free(work);
        free(envelope);
        free(sites);
        return 0;
    }
    for (col = 0; col < width; col++) {
        for (row = 0; row < height; row++)
            column[row] = dist[row * width + col];
        vizion_dt1d_local(column, height, work, sites, envelope);
        for (row = 0; row < height; row++)
            dist[row * width + col] = work[row];
    }
    for (row = 0; row < height; row++) {
        vizion_dt1d_local(dist + row * width, width, work, sites, envelope);
        memcpy(dist + row * width, work, (size_t)width * sizeof(float));
    }
    for (row = 0; row < pixels; row++)
        dist[row] = sqrtf(dist[row]);
    free(column);
    free(work);
    free(envelope);
    free(sites);
    return 0;
}

/* 找區域內離背景最遠的點。半徑是歐氏距離，不是四捨五入後的灰階。 */
int vizion_region_inner_circle(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* out_row, int* out_column, double* out_radius)
{
    uint8_t* mask = 0;
    float* dist = 0;
    int best_row = 0;
    int best_col = 0;
    float best = -1.0f;
    int r;
    int c;
    int code = -1;
    if (!out_row || !out_column || !out_radius || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows, columns, lengths, count) || count < 1)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    dist = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    if (!mask || !dist)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    if (vizion_euclid_inside(mask, width, height, dist) != 0)
        goto done;
    for (r = 0; r < height; r++) {
        for (c = 0; c < width; c++) {
            float value = dist[(size_t)r * (size_t)width + c];
            if (mask[(size_t)r * (size_t)width + c] && value > best) {
                best = value;
                best_row = r;
                best_col = c;
            }
        }
    }
    if (best < 0.0f)
        goto done;
    *out_row = best_row;
    *out_column = best_col;
    *out_radius = (double)best;
    code = 0;
done:
    free(mask);
    free(dist);
    return code;
}

/* mode 0 rectangle1、1 convex、2 outer_circle、3 inner_circle、4 rectangle2、5 ellipse。 */
int vizion_region_shape_trans(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int row1;
    int col1;
    int row2;
    int col2;
    double* row_pts = 0;
    double* col_pts = 0;
    int point_count = 0;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (count == 0) {
        *written = 0;
        return 0;
    }
    if (mode == 0) {
        if (vizion_bounds(rows, columns, lengths, count, &row1, &col1, &row2, &col2) != 0)
            return -1;
        return vizion_region_gen_rect(row1, col1, row2, col2, width, height, out_rows, out_columns, out_lengths, capacity, written);
    }
    if (vizion_collect_points_heap(rows, columns, lengths, count, &row_pts, &col_pts, &point_count) != 0)
        return -1;
    if (point_count == 0) {
        *written = 0;
        code = 0;
        goto done;
    }
    if (mode == 2) {
        double* hr = 0;
        double* hc = 0;
        int hull_count = 0;
        double cy;
        double cx;
        double radius;
        if (point_count == 1) {
            code = vizion_region_gen_circle(vizion_round_int(row_pts[0]), vizion_round_int(col_pts[0]), 0, width, height,
                out_rows, out_columns, out_lengths, capacity, written);
            goto done;
        }
        hr = (double*)malloc((size_t)(point_count + 2) * sizeof(double));
        hc = (double*)malloc((size_t)(point_count + 2) * sizeof(double));
        if (!hr || !hc) {
            free(hr);
            free(hc);
            goto done;
        }
        if (vizion_build_hull(row_pts, col_pts, point_count, hr, hc, point_count + 2, &hull_count) != 0
            || vizion_min_enclosing_circle(hr, hc, hull_count, &cy, &cx, &radius) != 0) {
            free(hr);
            free(hc);
            goto done;
        }
        free(hr);
        free(hc);
        code = vizion_region_gen_circle(vizion_round_int(cy), vizion_round_int(cx), vizion_round_int(radius), width, height,
            out_rows, out_columns, out_lengths, capacity, written);
        goto done;
    }
    if (mode == 3) {
        int center_row;
        int center_col;
        double radius;
        if (vizion_region_inner_circle(rows, columns, lengths, count, width, height, &center_row, &center_col, &radius) != 0)
            goto done;
        if (radius <= 0.0) {
            *written = 0;
            code = 0;
            goto done;
        }
        code = vizion_region_gen_circle(center_row, center_col, (int)floor(radius), width, height,
            out_rows, out_columns, out_lengths, capacity, written);
        goto done;
    }
    if (mode == 1 || mode == 4) {
        double* hr = 0;
        double* hc = 0;
        int hull_count = 0;
        if (point_count < 3) {
            if (vizion_bounds(rows, columns, lengths, count, &row1, &col1, &row2, &col2) != 0)
                goto done;
            code = vizion_region_gen_rect(row1, col1, row2, col2, width, height, out_rows, out_columns, out_lengths, capacity, written);
            goto done;
        }
        hr = (double*)malloc((size_t)(point_count + 2) * sizeof(double));
        hc = (double*)malloc((size_t)(point_count + 2) * sizeof(double));
        if (!hr || !hc) {
            free(hr);
            free(hc);
            goto done;
        }
        if (vizion_build_hull(row_pts, col_pts, point_count, hr, hc, point_count + 2, &hull_count) != 0 || hull_count < 3) {
            free(hr);
            free(hc);
            goto done;
        }
        if (mode == 1) {
            code = vizion_region_fill_polygon(hr, hc, hull_count, width, height, out_rows, out_columns, out_lengths, capacity, written);
            free(hr);
            free(hc);
            goto done;
        }
        {
            double best_area = 1.0e30;
            double best_row = 0.0;
            double best_col = 0.0;
            double best_phi = 0.0;
            double best_l1 = 0.0;
            double best_l2 = 0.0;
            int edge;
            for (edge = 0; edge < hull_count; edge++) {
                int j;
                double dx = hc[(edge + 1) % hull_count] - hc[edge];
                double dy = hr[(edge + 1) % hull_count] - hr[edge];
                double angle = atan2(dy, dx);
                double cosine = cos(-angle);
                double sine = sin(-angle);
                double min_x = 0.0;
                double max_x = 0.0;
                double min_y = 0.0;
                double max_y = 0.0;
                for (j = 0; j < hull_count; j++) {
                    double lx = (hc[j] - hc[edge]) * cosine - (hr[j] - hr[edge]) * sine;
                    double ly = (hc[j] - hc[edge]) * sine + (hr[j] - hr[edge]) * cosine;
                    if (j == 0 || lx < min_x)
                        min_x = lx;
                    if (j == 0 || lx > max_x)
                        max_x = lx;
                    if (j == 0 || ly < min_y)
                        min_y = ly;
                    if (j == 0 || ly > max_y)
                        max_y = ly;
                }
                {
                    double area = (max_x - min_x) * (max_y - min_y);
                    double cx = hc[edge] + 0.5 * ((min_x + max_x) * cos(angle) - (min_y + max_y) * sin(angle));
                    double cy = hr[edge] + 0.5 * ((min_x + max_x) * sin(angle) + (min_y + max_y) * cos(angle));
                    if (area < best_area) {
                        best_area = area;
                        best_row = cy;
                        best_col = cx;
                        best_phi = angle;
                        best_l1 = 0.5 * (max_x - min_x);
                        best_l2 = 0.5 * (max_y - min_y);
                    }
                }
            }
            code = vizion_region_gen_rect2(best_row, best_col, best_phi, best_l1, best_l2, width, height,
                out_rows, out_columns, out_lengths, capacity, written);
        }
        free(hr);
        free(hc);
        goto done;
    }
    if (mode == 5) {
        double er;
        double ec;
        double ra;
        double rb;
        double phi;
        vizion_equivalent_ellipse(row_pts, col_pts, point_count, &er, &ec, &ra, &rb, &phi);
        if (ra < 0.5) {
            *written = 0;
            code = 0;
            goto done;
        }
        code = vizion_region_gen_ellipse(er, ec, phi, ra, rb, width, height, out_rows, out_columns, out_lengths, capacity, written);
        goto done;
    }
done:
    free(row_pts);
    free(col_pts);
    return code;
}

static void vizion_plot(uint8_t* mask, int width, int height, int row, int col)
{
    if ((unsigned)row < (unsigned)height && (unsigned)col < (unsigned)width)
        mask[(size_t)row * (size_t)width + col] = 255;
}

/* 一像素寬線段。超出畫布的部分略過。 */
int vizion_region_gen_line(
    int begin_row, int begin_col, int end_row, int end_col,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    long long row = begin_row;
    long long col = begin_col;
    long long drow = end_row >= begin_row ? (long long)end_row - begin_row : (long long)begin_row - end_row;
    long long dcol = end_col >= begin_col ? (long long)end_col - begin_col : (long long)begin_col - end_col;
    int srow = begin_row < end_row ? 1 : -1;
    int scol = begin_col < end_col ? 1 : -1;
    long long err = dcol - drow;
    int code;
    if (!written || !vizion_canvas_ok(width, height))
        return -1;
    if (drow > 1000000 || dcol > 1000000)
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    for (;;) {
        long long twice;
        vizion_plot(mask, width, height, (int)row, (int)col);
        if (row == end_row && col == end_col)
            break;
        twice = err * 2;
        if (twice > -drow) {
            err -= drow;
            col += scol;
        }
        if (twice < dcol) {
            err += dcol;
            row += srow;
        }
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 測試點是否落在行程裡。越界算不在。 */
int vizion_region_test_points(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const int* query_rows, const int* query_cols, int query_count, int* flags)
{
    int i;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count) || query_count < 1
        || !query_rows || !query_cols || !flags)
        return -1;
    for (i = 0; i < query_count; i++) {
        int row = query_rows[i];
        int col = query_cols[i];
        int hit = 0;
        int index;
        if ((unsigned)row < (unsigned)height && (unsigned)col < (unsigned)width) {
            for (index = 0; index < count; index++) {
                if (rows[index] != row)
                    continue;
                if (col >= columns[index] && col < columns[index] + lengths[index]) {
                    hit = 1;
                    break;
                }
            }
        }
        flags[i] = hit;
    }
    return 0;
}

/* 對角轉置。點 (r,c) 映到 (origin_row + c - origin_col, origin_col + r - origin_row)。 */
int vizion_region_transpose(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double origin_row, double origin_col,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int index;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (!vizion_finite(origin_row) || !vizion_finite(origin_col))
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        for (step = 0; step < length; step++) {
            int col = start + step;
            int nr = vizion_round_int(origin_row + (double)col - origin_col);
            int nc = vizion_round_int(origin_col + (double)row - origin_row);
            vizion_plot(mask, width, height, nr, nc);
        }
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 依間距畫橫線與直線，合成一個區域。 */
int vizion_region_gen_grid_lines(
    int row_steps, int column_steps, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int row;
    int col;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || row_steps < 1 || column_steps < 1)
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    for (row = 0; row < height; row += row_steps)
        vizion_fill_bytes(mask + (size_t)row * (size_t)width, width, 255);
    for (col = 0; col < width; col += column_steps) {
        for (row = 0; row < height; row++)
            mask[(size_t)row * (size_t)width + col] = 255;
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 用水平線段畫區域。結束行含在內，越界部分切掉。 */
int vizion_region_from_runs(
    const int* rows, const int* begins, const int* ends, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int i;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || count < 1 || !rows || !begins || !ends)
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    for (i = 0; i < count; i++) {
        int row = rows[i];
        int begin = begins[i];
        int end = ends[i];
        int col;
        if (end < begin) {
            int tmp = begin;
            begin = end;
            end = tmp;
        }
        if ((unsigned)row >= (unsigned)height)
            continue;
        if (begin < 0)
            begin = 0;
        if (end >= width)
            end = width - 1;
        for (col = begin; col <= end; col++)
            mask[(size_t)row * (size_t)width + col] = 255;
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

int vizion_region_geom_selftest(void)
{
    int rows[4] = {2, 2, 3, 3};
    int cols[4] = {2, 5, 2, 5};
    int lens[4] = {2, 2, 2, 2};
    int out_rows[64];
    int out_cols[64];
    int out_lens[64];
    int written;
    int code;
    double identity[6] = {1, 0, 0, 0, 1, 0};
    if (vizion_region_affine(rows, cols, lens, 4, 8, 8, identity[0], identity[1], identity[2], identity[3], identity[4], identity[5],
            out_rows, out_cols, out_lens, 64, &written) != 0 || written != 4)
        return 1;
    if (vizion_region_affine(rows, cols, lens, 4, 8, 8, 1, 0, 1, 0, 1, 0,
            out_rows, out_cols, out_lens, 64, &written) != 0 || written != 4 || out_rows[0] != 3)
        return 9;
    if (vizion_region_affine(0, 0, 0, 0, 8, 8, 1, 0, 0, 0, 1, 0, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 0)
        return 10;
    if (vizion_region_clip(rows, cols, lens, 4, 8, 8, 2, 2, 4, 6, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 4)
        return 2;
    if (vizion_region_clip(rows, cols, lens, 4, 8, 8, 20, 20, 30, 30, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 0)
        return 11;
    {
        double pr[3] = {1.0, 1.0, 4.0};
        double pc[3] = {1.0, 4.0, 2.0};
        if (vizion_region_fill_polygon(pr, pc, 3, 6, 6, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
            return 3;
    }
    if (vizion_region_gen_rect2(3.0, 3.0, 0.0, 2.0, 1.0, 8, 8, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 3)
        return 4;
    if (out_rows[0] != 2 || out_cols[0] != 1 || out_lens[0] != 5)
        return 12;
    if (vizion_region_gen_ellipse(4.0, 4.0, 0.0, 2.0, 2.0, 8, 8, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
        return 5;
    if (vizion_region_enumerate_points(rows, cols, lens, 4, out_rows, out_cols, 64, &written) != 0 || written != 8)
        return 6;
    {
        int rebuilt_rows[64];
        int rebuilt_cols[64];
        int rebuilt_lens[64];
        if (vizion_region_from_points(out_rows, out_cols, written, 8, 8, rebuilt_rows, rebuilt_cols, rebuilt_lens, 64, &code) != 0
            || code != 4)
            return 7;
    }
    if (vizion_region_shape_trans(rows, cols, lens, 4, 8, 8, 0, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
        return 8;
    if (vizion_region_gen_line(0, 0, 0, 4, 8, 8, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 1
        || out_lens[0] != 5)
        return 13;
    {
        int flags[3];
        int qr[3] = {2, 0, 2};
        int qc[3] = {2, 0, 9};
        if (vizion_region_test_points(rows, cols, lens, 4, 8, 8, qr, qc, 3, flags) != 0 || flags[0] != 1 || flags[1] != 0 || flags[2] != 0)
            return 14;
    }
    if (vizion_region_transpose(rows, cols, lens, 4, 8, 8, 0.0, 0.0, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
        return 15;
    if (vizion_region_gen_grid_lines(2, 2, 5, 5, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
        return 16;
    {
        int rr[1] = {1};
        int bb[1] = {1};
        int ee[1] = {3};
        if (vizion_region_from_runs(rr, bb, ee, 1, 6, 6, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 1
            || out_lens[0] != 3)
            return 17;
    }
    {
        int box_rows[3] = {1, 2, 3};
        int box_cols[3] = {1, 1, 1};
        int box_lens[3] = {3, 3, 3};
        int center_row;
        int center_col;
        double radius;
        if (vizion_region_inner_circle(box_rows, box_cols, box_lens, 3, 5, 5, &center_row, &center_col, &radius) != 0)
            return 18;
        if (center_row != 2 || center_col != 2 || radius < 0.9)
            return 19;
    }
    return 0;
}