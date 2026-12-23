#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 外輪廓、投影轉換、骨架端點與交叉、內接矩形、漢明距離。追蹤與反投影走純量，避免和 OpenCV 次序不一致。 */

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

static int vizion_finite(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

/* 最近鄰跟 OpenCV 一樣，剛好 0.5 時取偶數。 */
static int vizion_round_even(double value)
{
    double base;
    double frac;
    int whole;
    if (!vizion_finite(value) || value > (double)INT_MAX - 1.0 || value < (double)INT_MIN + 1.0)
        return INT_MIN;
    base = floor(value);
    frac = value - base;
    whole = (int)base;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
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

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static int vizion_copy_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    int need = 0;
    int code = vizion_mask_runs(mask, width, height, 0, 0, 0, 0, &need);
    if (code != 0)
        return code;
    if (!rows || !columns || !lengths) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    return vizion_mask_runs(mask, width, height, rows, columns, lengths, capacity, written);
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

/* Suzuki 外框追蹤，點序對齊 OpenCV CHAIN_APPROX_NONE。 */
static int vizion_fetch_contour(
    signed char* img, int step, int x, int y,
    int* out_cols, int* out_rows, int* count, int capacity)
{
    signed char* i0 = img + y * step + x;
    signed char* i1;
    signed char* i3;
    signed char* i4 = 0;
    int s_end = 4;
    int s = 4;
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
        if (*count >= capacity)
            return -2;
        out_cols[*count] = px - 1;
        out_rows[*count] = py - 1;
        (*count)++;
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

/* 每個物件取面積最大的外輪廓，不含孔洞。空區域 written 為 0。 */
int vizion_region_contour(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* out_rows, int* out_columns, int capacity, int* written)
{
    uint8_t* mask = 0;
    signed char* img = 0;
    int* cols_buf = 0;
    int* rows_buf = 0;
    int* best_cols = 0;
    int* best_rows = 0;
    int pad_w;
    int pad_h;
    int step;
    int y;
    int x;
    int prev;
    int p;
    int last_y;
    int last_x;
    int best_n = 0;
    double best_area = -1.0;
    int cap_pts;
    int code = -1;
    int i;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (capacity < 0)
        return -1;
    pad_w = width + 2;
    pad_h = height + 2;
    if (pad_w > INT_MAX / pad_h)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cap_pts = width * height * 2 + 8;
    if (cap_pts < 16)
        cap_pts = 16;
    cols_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    best_cols = (int*)malloc((size_t)cap_pts * sizeof(int));
    best_rows = (int*)malloc((size_t)cap_pts * sizeof(int));
    if (!mask || !img || !cols_buf || !rows_buf || !best_cols || !best_rows)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    step = pad_w;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (mask[(size_t)y * (size_t)width + x])
                img[(y + 1) * step + (x + 1)] = 1;
        }
    }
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
            code = vizion_fetch_contour(img, step, x, y, cols_buf, rows_buf, &n, cap_pts);
            if (code != 0)
                goto done;
            {
                double area = vizion_contour_area(cols_buf, rows_buf, n);
                /* OpenCV 5 清單與掃描相反，面積相同時留後掃到的那個。 */
                if (best_n == 0 || area >= best_area) {
                    best_area = area;
                    best_n = n;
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
    if (!out_rows || !out_columns) {
        *written = best_n;
        code = 0;
        goto done;
    }
    if (capacity < best_n) {
        code = -2;
        goto done;
    }
    for (i = 0; i < best_n; i++) {
        out_rows[i] = best_rows[i];
        out_columns[i] = best_cols[i];
    }
    *written = best_n;
    code = 0;
done:
    free(mask);
    free(img);
    free(cols_buf);
    free(rows_buf);
    free(best_cols);
    free(best_rows);
    return code;
}

static int vizion_invert3(const double* m, double* inv)
{
    double c00 = m[4] * m[8] - m[5] * m[7];
    double c01 = m[5] * m[6] - m[3] * m[8];
    double c02 = m[3] * m[7] - m[4] * m[6];
    double c10 = m[2] * m[7] - m[1] * m[8];
    double c11 = m[0] * m[8] - m[2] * m[6];
    double c12 = m[1] * m[6] - m[0] * m[7];
    double c20 = m[1] * m[5] - m[2] * m[4];
    double c21 = m[2] * m[3] - m[0] * m[5];
    double c22 = m[0] * m[4] - m[1] * m[3];
    double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    double scale;
    if (!vizion_finite(det) || fabs(det) < 1.0e-15)
        return 0;
    scale = 1.0 / det;
    inv[0] = c00 * scale;
    inv[1] = c10 * scale;
    inv[2] = c20 * scale;
    inv[3] = c01 * scale;
    inv[4] = c11 * scale;
    inv[5] = c21 * scale;
    inv[6] = c02 * scale;
    inv[7] = c12 * scale;
    inv[8] = c22 * scale;
    return vizion_finite(inv[0]) && vizion_finite(inv[1]) && vizion_finite(inv[2])
        && vizion_finite(inv[3]) && vizion_finite(inv[4]) && vizion_finite(inv[5])
        && vizion_finite(inv[6]) && vizion_finite(inv[7]) && vizion_finite(inv[8]);
}

/* 投影最近鄰：先求反矩陣，再從目的像素回推來源。圖外當 0，畫布大小不變。 */
int vizion_region_projective(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const double* hom, int hom_count,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* src = 0;
    uint8_t* dst = 0;
    double matrix[9];
    double inv[9];
    int row;
    int col;
    int i;
    int code = -1;
    if (!written || !hom || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (hom_count == 6) {
        for (i = 0; i < 6; i++)
            matrix[i] = hom[i];
        matrix[6] = 0.0;
        matrix[7] = 0.0;
        matrix[8] = 1.0;
    } else if (hom_count == 9) {
        for (i = 0; i < 9; i++)
            matrix[i] = hom[i];
    } else {
        return -1;
    }
    for (i = 0; i < 9; i++) {
        if (!vizion_finite(matrix[i]))
            return -1;
    }
    if (!vizion_invert3(matrix, inv))
        return -1;
    src = (uint8_t*)malloc((size_t)width * (size_t)height);
    dst = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!src || !dst)
        goto done;
    vizion_fill_mask(src, width, height, rows, columns, lengths, count);
    memset(dst, 0, (size_t)width * (size_t)height);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double weight = inv[6] * (double)row + inv[7] * (double)col + inv[8];
            double rs;
            double cs;
            int ir;
            int ic;
            if (!vizion_finite(weight) || fabs(weight) < 1.0e-12)
                continue;
            rs = (inv[0] * (double)row + inv[1] * (double)col + inv[2]) / weight;
            cs = (inv[3] * (double)row + inv[4] * (double)col + inv[5]) / weight;
            ir = vizion_round_even(rs);
            ic = vizion_round_even(cs);
            if ((unsigned)ic < (unsigned)width && (unsigned)ir < (unsigned)height
                && src[(size_t)ir * (size_t)width + ic])
                dst[(size_t)row * (size_t)width + col] = 255;
        }
    }
    code = vizion_copy_runs(dst, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(src);
    free(dst);
    return code;
}

static int vizion_on_pad(const uint8_t* mask, int width, int height, int row, int col)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)col >= (unsigned)width)
        return 0;
    return mask[(size_t)row * (size_t)width + col] ? 1 : 0;
}

/* 八鄰域繞一圈，0 變 1 的次數是 1 為端點，3 次以上為交叉。 */
int vizion_region_junctions(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* end_rows, int* end_columns, int* end_lengths, int end_capacity, int* end_written,
    int* joint_rows, int* joint_columns, int* joint_lengths, int joint_capacity, int* joint_written)
{
    uint8_t* mask = 0;
    uint8_t* ends = 0;
    uint8_t* joints = 0;
    static const int ring_r[8] = {-1, -1, -1, 0, 1, 1, 1, 0};
    static const int ring_c[8] = {-1, 0, 1, 1, 1, 0, -1, -1};
    int row;
    int col;
    int code = -1;
    if (!end_written || !joint_written || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    ends = (uint8_t*)malloc((size_t)width * (size_t)height);
    joints = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !ends || !joints)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    memset(ends, 0, (size_t)width * (size_t)height);
    memset(joints, 0, (size_t)width * (size_t)height);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int crossings = 0;
            int k;
            int prev;
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            prev = vizion_on_pad(mask, width, height, row + ring_r[7], col + ring_c[7]);
            for (k = 0; k < 8; k++) {
                int now = vizion_on_pad(mask, width, height, row + ring_r[k], col + ring_c[k]);
                if (prev == 0 && now == 1)
                    crossings++;
                prev = now;
            }
            if (crossings == 1)
                ends[(size_t)row * (size_t)width + col] = 255;
            else if (crossings >= 3)
                joints[(size_t)row * (size_t)width + col] = 255;
        }
    }
    code = vizion_copy_runs(ends, width, height, end_rows, end_columns, end_lengths, end_capacity, end_written);
    if (code != 0)
        goto done;
    code = vizion_copy_runs(joints, width, height, joint_rows, joint_columns, joint_lengths, joint_capacity, joint_written);
done:
    free(mask);
    free(ends);
    free(joints);
    return code;
}

/* 直方圖加單調堆疊，找整塊都在區域裡的最大軸對齊矩形。 */
int vizion_region_inner_rectangle1(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* row1, int* column1, int* row2, int* column2)
{
    uint8_t* mask = 0;
    int* heights = 0;
    int* stack = 0;
    int row;
    int col;
    int best_area = 0;
    int found = 0;
    int code = -1;
    if (!row1 || !column1 || !row2 || !column2 || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    heights = (int*)calloc((size_t)width, sizeof(int));
    stack = (int*)malloc(((size_t)width + 2) * sizeof(int));
    if (!mask || !heights || !stack)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    for (row = 0; row < height; row++) {
        int top = 0;
        stack[0] = -1;
        for (col = 0; col < width; col++) {
            if (mask[(size_t)row * (size_t)width + col]) {
                if (heights[col] == INT_MAX) {
                    code = -1;
                    goto done;
                }
                heights[col]++;
            } else {
                heights[col] = 0;
            }
        }
        for (col = 0; col <= width; col++) {
            int current = col < width ? heights[col] : 0;
            while (top > 0 && heights[stack[top]] > current) {
                int at = stack[top--];
                int high = heights[at];
                int left = stack[top];
                int wide = col - left - 1;
                int area;
                if (high > 0 && wide > 0 && high > INT_MAX / wide)
                    area = INT_MAX;
                else
                    area = high * wide;
                if (area > best_area) {
                    best_area = area;
                    *row1 = row - high + 1;
                    *column1 = left + 1;
                    *row2 = row;
                    *column2 = col - 1;
                    found = 1;
                }
            }
            stack[++top] = col;
        }
    }
    code = found ? 0 : -1;
done:
    free(mask);
    free(heights);
    free(stack);
    return code;
}

/* 聯集後算互斥像素數。兩邊都空時距離 0、相似 1。 */
int vizion_region_hamming(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* distance, double* similarity)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    int i;
    int pixels;
    int diff = 0;
    int total = 0;
    int code = -1;
    if (!distance || !similarity || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    if (!left || !right)
        goto done;
    vizion_fill_mask(left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(right, width, height, rows2, columns2, lengths2, count2);
    for (i = 0; i < pixels; i++) {
        int a = left[i] ? 1 : 0;
        int b = right[i] ? 1 : 0;
        total += a + b;
        if (a != b)
            diff++;
    }
    *distance = diff;
    *similarity = total == 0 ? 1.0 : 1.0 - (double)diff / (double)total;
    code = 0;
done:
    free(left);
    free(right);
    return code;
}

int vizion_region_trace_selftest(void)
{
    int rows[3] = {1, 2, 3};
    int cols[3] = {1, 1, 1};
    int lens[3] = {3, 3, 3};
    int out_rows[64];
    int out_cols[64];
    int out_lens[64];
    int written;
    int end_n;
    int joint_n;
    int row1;
    int col1;
    int row2;
    int col2;
    int distance;
    double similarity;
    double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double shift[9] = {1, 0, 1, 0, 1, 2, 0, 0, 1};
    double half[9] = {1, 0, 0.5, 0, 1, 0.5, 0, 0, 1};
    double singular[9] = {1, 0, 0, 2, 0, 0, 0, 0, 1};
    int expect_r[8] = {1, 2, 3, 3, 3, 2, 1, 1};
    int expect_c[8] = {1, 1, 1, 2, 3, 3, 3, 2};
    int i;
    if (vizion_region_contour(rows, cols, lens, 3, 6, 6, out_rows, out_cols, 64, &written) != 0 || written != 8)
        return 1;
    for (i = 0; i < 8; i++) {
        if (out_rows[i] != expect_r[i] || out_cols[i] != expect_c[i])
            return 2;
    }
    if (vizion_region_contour(0, 0, 0, 0, 6, 6, out_rows, out_cols, 64, &written) != 0 || written != 0)
        return 3;
    {
        int dot_r[1] = {2};
        int dot_c[1] = {2};
        int dot_l[1] = {1};
        if (vizion_region_contour(dot_r, dot_c, dot_l, 1, 5, 5, out_rows, out_cols, 64, &written) != 0
            || written != 1 || out_rows[0] != 2 || out_cols[0] != 2)
            return 4;
    }
    {
        int line_r[1] = {2};
        int line_c[1] = {1};
        int line_l[1] = {5};
        int line_expect_c[8] = {1, 2, 3, 4, 5, 4, 3, 2};
        if (vizion_region_contour(line_r, line_c, line_l, 1, 7, 5, out_rows, out_cols, 64, &written) != 0 || written != 8)
            return 5;
        for (i = 0; i < 8; i++) {
            if (out_rows[i] != 2 || out_cols[i] != line_expect_c[i])
                return 6;
        }
    }
    if (vizion_region_projective(rows, cols, lens, 3, 6, 6, identity, 9, out_rows, out_cols, out_lens, 64, &written) != 0
        || written != 3)
        return 7;
    if (vizion_region_projective(rows, cols, lens, 3, 6, 6, shift, 9, out_rows, out_cols, out_lens, 64, &written) != 0
        || written != 3 || out_rows[0] != 2 || out_cols[0] != 3)
        return 8;
    if (vizion_region_projective(rows, cols, lens, 3, 8, 8, half, 9, out_rows, out_cols, out_lens, 64, &written) != 0
        || written != 2 || out_rows[0] != 2 || out_cols[0] != 2 || out_lens[0] != 2)
        return 9;
    {
        int mid_rows[3] = {2, 3, 4};
        int mid_cols[3] = {2, 2, 2};
        int mid_lens[3] = {3, 3, 3};
        if (vizion_region_projective(mid_rows, mid_cols, mid_lens, 3, 8, 8, half, 9, out_rows, out_cols, out_lens, 64, &written) != 0
            || written != 4 || out_rows[0] != 2 || out_lens[0] != 4)
            return 23;
    }
    if (vizion_region_projective(rows, cols, lens, 3, 6, 6, singular, 9, out_rows, out_cols, out_lens, 64, &written) == 0)
        return 10;
    if (vizion_region_projective(0, 0, 0, 0, 6, 6, identity, 9, out_rows, out_cols, out_lens, 64, &written) != 0
        || written != 0)
        return 11;
    {
        int t_rows[9] = {1, 1, 1, 1, 1, 2, 3, 4, 5};
        int t_cols[9] = {1, 2, 3, 4, 5, 3, 3, 3, 3};
        int t_lens[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        if (vizion_region_junctions(t_rows, t_cols, t_lens, 9, 7, 7,
                out_rows, out_cols, out_lens, 64, &end_n,
                out_rows, out_cols, out_lens, 64, &joint_n) != 0)
            return 12;
        if (end_n != 3 || joint_n != 1)
            return 13;
    }
    {
        int x_rows[9] = {1, 1, 2, 2, 3, 4, 4, 5, 5};
        int x_cols[9] = {1, 5, 2, 4, 3, 2, 4, 1, 5};
        int x_lens[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        int end_rows[16];
        int end_cols[16];
        int end_lens[16];
        int joint_rows[16];
        int joint_cols[16];
        int joint_lens[16];
        if (vizion_region_junctions(x_rows, x_cols, x_lens, 9, 7, 7,
                end_rows, end_cols, end_lens, 16, &end_n,
                joint_rows, joint_cols, joint_lens, 16, &joint_n) != 0)
            return 14;
        if (end_n != 4 || joint_n != 1 || joint_rows[0] != 3 || joint_cols[0] != 3)
            return 15;
    }
    if (vizion_region_junctions(0, 0, 0, 0, 5, 5,
            out_rows, out_cols, out_lens, 64, &end_n,
            out_rows, out_cols, out_lens, 64, &joint_n) != 0
        || end_n != 0 || joint_n != 0)
        return 16;
    if (vizion_region_inner_rectangle1(rows, cols, lens, 3, 6, 6, &row1, &col1, &row2, &col2) != 0
        || row1 != 1 || col1 != 1 || row2 != 3 || col2 != 3)
        return 17;
    if (vizion_region_inner_rectangle1(0, 0, 0, 0, 6, 6, &row1, &col1, &row2, &col2) == 0)
        return 18;
    {
        int a_rows[2] = {1, 2};
        int a_cols[2] = {1, 1};
        int a_lens[2] = {2, 2};
        int b_rows[2] = {1, 2};
        int b_cols[2] = {2, 2};
        int b_lens[2] = {2, 2};
        if (vizion_region_hamming(a_rows, a_cols, a_lens, 2, b_rows, b_cols, b_lens, 2, 4, 4, &distance, &similarity) != 0
            || distance != 4 || similarity < 0.49 || similarity > 0.51)
            return 19;
        if (vizion_region_hamming(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, &distance, &similarity) != 0
            || distance != 0 || similarity != 1.0)
            return 20;
    }
    if (vizion_region_contour(rows, cols, lens, 3, 6, 6, 0, 0, 0, &written) != 0 || written != 8)
        return 21;
    if (vizion_region_contour(rows, cols, lens, 3, 6, 6, out_rows, out_cols, 2, &written) != -2)
        return 22;
    return 0;
}
