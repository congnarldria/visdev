#include "vizion_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 仿射、裁切、多邊形與橢圓產生、點列舉、外形轉換。 */

void vizion_fill_bytes_sse2(uint8_t* dst, int count, uint8_t value);
void vizion_fill_bytes_avx2(uint8_t* dst, int count, uint8_t value);

static void vizion_fill_bytes(uint8_t* dst, int count, uint8_t value)
{
    int flags = vizion_cpu_flags();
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
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if ((unsigned)row >= (unsigned)height)
            continue;
        if (start < 0) {
            length += start;
            start = 0;
        }
        if (start + length > width)
            length = width - start;
        for (step = 0; step < length; step++)
            mask[(size_t)row * (size_t)width + start + step] = 255;
    }
}

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

/* 仿射最近鄰：與 affine_trans_region 相同，畫布大小不變。 */
int vizion_region_affine(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double m00, double m01, double m02, double m10, double m11, double m12,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src;
    uint8_t* dst;
    int row;
    int col;
    int code;
    if (!rows || !columns || !lengths || !written || width < 1 || height < 1)
        return -1;
    src = (uint8_t*)malloc((size_t)width * (size_t)height);
    dst = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    vizion_fill_bytes(dst, width * height, 0);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double cs = m11 * (double)col + m10 * (double)row + m12;
            double rs = m01 * (double)col + m00 * (double)row + m02;
            int ic = (int)floor(cs + 0.5);
            int ir = (int)floor(rs + 0.5);
            if ((unsigned)ic < (unsigned)width && (unsigned)ir < (unsigned)height && src[(size_t)ir * (size_t)width + ic])
                dst[(size_t)row * (size_t)width + col] = 255;
        }
    }
    code = vizion_mask_runs(dst, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(src);
    free(dst);
    return code;
}

/* 矩形裁切行程，區外像素清掉。 */
int vizion_region_clip(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int row1, int column1, int row2, int column2,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int* rect_rows;
    int* rect_cols;
    int* rect_lens;
    int rect_count = 0;
    int code;
    if (!rows || !columns || !lengths || !written || width < 1 || height < 1)
        return -1;
    if (row2 < row1 || column2 < column1)
        return -1;
    rect_rows = (int*)malloc((size_t)(row2 - row1 + 1) * sizeof(int));
    rect_cols = (int*)malloc((size_t)(row2 - row1 + 1) * sizeof(int));
    rect_lens = (int*)malloc((size_t)(row2 - row1 + 1) * sizeof(int));
    if (!rect_rows || !rect_cols || !rect_lens) {
        free(rect_rows);
        free(rect_cols);
        free(rect_lens);
        return -1;
    }
    if (vizion_region_gen_rect(row1, column1, row2, column2, width, height, rect_rows, rect_cols, rect_lens, row2 - row1 + 1, &rect_count) != 0) {
        free(rect_rows);
        free(rect_cols);
        free(rect_lens);
        return -1;
    }
    code = vizion_region_combine(rows, columns, lengths, count, rect_rows, rect_cols, rect_lens, rect_count, width, height, 0,
        out_rows, out_columns, out_lengths, capacity, written);
    free(rect_rows);
    free(rect_cols);
    free(rect_lens);
    return code;
}

static void vizion_fill_scanline_polygon(uint8_t* mask, int width, int height, const double* row_pts, const double* col_pts, int n)
{
    int row;
    int i;
    if (n < 3)
        return;
    for (row = 0; row < height; row++) {
        double ys[64];
        double xs[64];
        int count = 0;
        for (i = 0; i < n; i++) {
            int j = (i + 1) % n;
            double y0 = row_pts[i];
            double x0 = col_pts[i];
            double y1 = row_pts[j];
            double x1 = col_pts[j];
            double ymin = y0 < y1 ? y0 : y1;
            double ymax = y0 < y1 ? y1 : y0;
            if ((double)row + 0.5 < ymin || (double)row + 0.5 > ymax)
                continue;
            if (fabs(y1 - y0) < 1e-9) {
                if (fabs(y0 - (double)row - 0.5) < 1e-6) {
                    int c0 = (int)floor(x0 + 0.5);
                    int c1 = (int)floor(x1 + 0.5);
                    int left = c0 < c1 ? c0 : c1;
                    int right = c0 > c1 ? c0 : c1;
                    int c;
                    for (c = left; c <= right; c++)
                        if ((unsigned)c < (unsigned)width)
                            mask[(size_t)row * (size_t)width + c] = 255;
                }
                continue;
            }
            {
                double t = ((double)row + 0.5 - y0) / (y1 - y0);
                double x = x0 + t * (x1 - x0);
                if (count < 64) {
                    ys[count] = (double)row;
                    xs[count] = x;
                    count++;
                }
            }
        }
        for (i = 0; i + 1 < count; i += 2) {
            int left = (int)floor(xs[i] + 0.5);
            int right = (int)floor(xs[i + 1] + 0.5);
            int c;
            if (left > right) {
                int tmp = left;
                left = right;
                right = tmp;
            }
            for (c = left; c <= right; c++)
                if ((unsigned)c < (unsigned)width)
                    mask[(size_t)row * (size_t)width + c] = 255;
        }
    }
}

/* 以多邊形頂點列、行填滿區域。 */
int vizion_region_fill_polygon(
    const double* rows, const double* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int code;
    if (!rows || !columns || !written || width < 1 || height < 1 || count < 3)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    vizion_fill_bytes(mask, width * height, 0);
    vizion_fill_scanline_polygon(mask, width, height, rows, columns, count);
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 旋轉矩形：中心列、行，角度弳度，兩半軸長。 */
int vizion_region_gen_rect2(
    double row, double column, double phi, double length1, double length2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    double cosine = cos(phi);
    double sine = sin(phi);
    double along_col = length1 * cosine;
    double along_row = length1 * sine;
    double side_col = -length2 * sine;
    double side_row = length2 * cosine;
    double row_pts[4];
    double col_pts[4];
    int sign_along;
    int sign_side;
    int index = 0;
    if (!written || width < 1 || height < 1 || length1 < 0.0 || length2 < 0.0)
        return -1;
    for (sign_along = -1; sign_along <= 1; sign_along += 2) {
        for (sign_side = -1; sign_side <= 1; sign_side += 2) {
            double sc = (double)sign_along;
            double ss = (double)sign_side;
            col_pts[index] = column + sc * along_col + ss * side_col;
            row_pts[index] = row + sc * along_row + ss * side_row;
            index++;
            if (index >= 4)
                goto fill;
        }
    }
fill:
    return vizion_region_fill_polygon(row_pts, col_pts, 4, width, height, out_rows, out_columns, out_lengths, capacity, written);
}

/* 實心橢圓：中心列、行，角度弳度，兩半軸。 */
int vizion_region_gen_ellipse(
    double row, double column, double phi, double radius1, double radius2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    double cosine = cos(phi);
    double sine = sin(phi);
    int a = (int)floor(radius1 + 0.5);
    int b = (int)floor(radius2 + 0.5);
    int row_idx;
    int code;
    if (!written || width < 1 || height < 1 || radius1 <= 0.0 || radius2 <= 0.0)
        return -1;
    if (a < 1)
        a = 1;
    if (b < 1)
        b = 1;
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
    int total = 0;
    int index;
    int cursor = 0;
    if (!rows || !columns || !lengths || !written)
        return -1;
    for (index = 0; index < count; index++)
        total += lengths[index];
    if (!out_rows || !out_columns) {
        *written = total;
        return 0;
    }
    if (capacity < total)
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
    *written = total;
    return 0;
}

/* 把離散點收成區域行程。 */
int vizion_region_from_points(
    const int* rows, const int* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int i;
    int code;
    if (!rows || !columns || !written || width < 1 || height < 1)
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

static void vizion_collect_points(const int* rows, const int* columns, const int* lengths, int count,
    double* row_pts, double* col_pts, int* point_count, int max_points)
{
    int index;
    int cursor = 0;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        for (step = 0; step < length; step++) {
            if (cursor >= max_points)
                return;
            row_pts[cursor] = (double)row;
            col_pts[cursor] = (double)(start + step);
            cursor++;
        }
    }
    *point_count = cursor;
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
    double row_pts[8192];
    double col_pts[8192];
    int point_count = 0;
    if (!rows || !columns || !lengths || !written || width < 1 || height < 1)
        return -1;
    if (mode == 0) {
        if (vizion_bounds(rows, columns, lengths, count, &row1, &col1, &row2, &col2) != 0)
            return -1;
        if (row2 < row1 || col2 < col1) {
            *written = 0;
            return 0;
        }
        return vizion_region_gen_rect(row1, col1, row2, col2, width, height, out_rows, out_columns, out_lengths, capacity, written);
    }
    vizion_collect_points(rows, columns, lengths, count, row_pts, col_pts, &point_count, 8192);
    if (point_count == 0) {
        *written = 0;
        return 0;
    }
    if (mode == 2) {
        double cx = 0.0;
        double cy = 0.0;
        double radius = 0.0;
        int i;
        for (i = 0; i < point_count; i++) {
            cx += col_pts[i];
            cy += row_pts[i];
        }
        cx /= (double)point_count;
        cy /= (double)point_count;
        for (i = 0; i < point_count; i++) {
            double dx = col_pts[i] - cx;
            double dy = row_pts[i] - cy;
            double d = hypot(dx, dy);
            if (d > radius)
                radius = d;
        }
        return vizion_region_gen_circle((int)floor(cy + 0.5), (int)floor(cx + 0.5), (int)floor(radius + 0.5), width, height,
            out_rows, out_columns, out_lengths, capacity, written);
    }
    if (mode == 3) {
        uint8_t* dist;
        int best = 0;
        int best_row = 0;
        int best_col = 0;
        int r;
        int c;
        int code;
        dist = (uint8_t*)malloc((size_t)width * (size_t)height);
        if (!dist)
            return -1;
        if (vizion_distance_transform(rows, columns, lengths, count, width, height, 0, 1, dist) != 0) {
            free(dist);
            return -1;
        }
        for (r = 0; r < height; r++) {
            for (c = 0; c < width; c++) {
                int value = dist[(size_t)r * (size_t)width + c];
                if (value > best) {
                    best = value;
                    best_row = r;
                    best_col = c;
                }
            }
        }
        free(dist);
        if (best <= 0) {
            *written = 0;
            return 0;
        }
        code = vizion_region_gen_circle(best_row, best_col, best - 1, width, height, out_rows, out_columns, out_lengths, capacity, written);
        return code;
    }
    if (mode == 1 || mode == 4) {
        double hr[512];
        double hc[512];
        int hull_count = 0;
        int i;
        if (point_count < 3) {
            if (vizion_bounds(rows, columns, lengths, count, &row1, &col1, &row2, &col2) != 0)
                return -1;
            return vizion_region_gen_rect(row1, col1, row2, col2, width, height, out_rows, out_columns, out_lengths, capacity, written);
        }
        {
            int indices[8192];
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
                while (hull_count >= 2) {
                    double ax = hc[hull_count - 2];
                    double ay = hr[hull_count - 2];
                    double bx = hc[hull_count - 1];
                    double by = hr[hull_count - 1];
                    double cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                    if (cross <= 0.0)
                        hull_count--;
                    else
                        break;
                }
                if (hull_count < 512) {
                    hr[hull_count] = py;
                    hc[hull_count] = px;
                    hull_count++;
                }
            }
            {
                int lower = hull_count;
                for (i = point_count - 2; i >= 0; i--) {
                    double px = col_pts[indices[i]];
                    double py = row_pts[indices[i]];
                    while (hull_count > lower) {
                        double ax = hc[hull_count - 2];
                        double ay = hr[hull_count - 2];
                        double bx = hc[hull_count - 1];
                        double by = hr[hull_count - 1];
                        double cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                        if (cross <= 0.0)
                            hull_count--;
                        else
                            break;
                    }
                    if (hull_count < 512) {
                        hr[hull_count] = py;
                        hc[hull_count] = px;
                        hull_count++;
                    }
                }
                hull_count--;
            }
        }
        if (mode == 1)
            return vizion_region_fill_polygon(hr, hc, hull_count, width, height, out_rows, out_columns, out_lengths, capacity, written);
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
            return vizion_region_gen_rect2(best_row, best_col, best_phi, best_l1, best_l2, width, height,
                out_rows, out_columns, out_lengths, capacity, written);
        }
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
            return 0;
        }
        return vizion_region_gen_ellipse(er, ec, phi, ra, rb, width, height, out_rows, out_columns, out_lengths, capacity, written);
    }
    return -1;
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
    if (vizion_region_clip(rows, cols, lens, 4, 8, 8, 2, 2, 4, 6, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 4)
        return 2;
    {
        double pr[3] = {1.0, 1.0, 4.0};
        double pc[3] = {1.0, 4.0, 2.0};
        if (vizion_region_fill_polygon(pr, pc, 3, 6, 6, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
            return 3;
    }
    if (vizion_region_gen_rect2(3.0, 3.0, 0.0, 2.0, 1.0, 8, 8, out_rows, out_cols, out_lens, 64, &written) != 0 || written < 1)
        return 4;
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
    return 0;
}