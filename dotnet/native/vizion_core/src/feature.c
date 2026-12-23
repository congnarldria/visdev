#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 特徵：最小外接旋轉矩形與圓、區域／灰階特徵、讀灰階、直方圖、投影與 Harris 角點。幾何與統計走純量，避免和 OpenCV 的次序與捨入漂移。
   直方圖的格子更新、帶遮罩的投影加總與 Percent 分位都依像素次序；SSE2／AVX2 可以做同樣的整數加總，但這批固定走純量，結果與純量逐位相同。 */

static const double k_pi = 3.14159265358979323846;
static const int k_chain_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int k_chain_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

static int canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    if (width > INT_MAX - 2 || height > INT_MAX - 2)
        return 0;
    return 1;
}

static int runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

static int finite_d(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

static float as_f32(double value)
{
    return (float)value;
}

static void fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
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

static int mask_area(const uint8_t* mask, int pixels)
{
    int index;
    int area = 0;
    for (index = 0; index < pixels; index++) {
        if (mask[index])
            area++;
    }
    return area;
}

static int chain_delta(int s, int step)
{
    int dir = s & 7;
    return k_chain_dx[dir] + k_chain_dy[dir] * step;
}

static int right_bound(int s, int s_end)
{
    return ((unsigned)(s - 1) < (unsigned)s_end);
}

/* Suzuki 外框，只在方向改變時留點，對齊 OpenCV CHAIN_APPROX_SIMPLE。洞從方向 0 起追。 */
static int fetch_simple(signed char* img, int step, int x, int y, int is_hole, int* out_cols, int* out_rows, int* count, int capacity)
{
    signed char* i0 = img + y * step + x;
    signed char* i1;
    signed char* i3;
    signed char* i4 = 0;
    int s_end = is_hole ? 0 : 4;
    int s = s_end;
    int prev_s;
    int px = x;
    int py = y;
    int guard = 0;
    int limit = step * 8 + 16;
    do {
        s = (s - 1) & 7;
        i1 = i0 + chain_delta(s, step);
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
            i4 = i3 + chain_delta(s, step);
            if (*i4 != 0)
                break;
        }
        s &= 7;
        if (right_bound(s, s_end))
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
        px += k_chain_dx[s];
        py += k_chain_dy[s];
        if (i4 == i0 && i3 == i1)
            break;
        i3 = i4;
        s = (s + 4) & 7;
    }
    return 0;
}

static double contour_area_abs(const int* cols, const int* rows, int count)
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

static double contour_length(const int* cols, const int* rows, int count)
{
    double sum = 0.0;
    float buf[16];
    int i;
    int filled = 0;
    int prev_c;
    int prev_r;
    if (count < 2)
        return 0.0;
    prev_c = cols[count - 1];
    prev_r = rows[count - 1];
    for (i = 0; i < count; i++) {
        float dx = (float)cols[i] - (float)prev_c;
        float dy = (float)rows[i] - (float)prev_r;
        int k;
        buf[filled++] = dx * dx + dy * dy;
        prev_c = cols[i];
        prev_r = rows[i];
        if (filled == 16 || i == count - 1) {
            for (k = filled - 1; k >= 0; k--)
                sum += (double)sqrtf(buf[k]);
            filled = 0;
        }
    }
    return sum;
}

typedef struct {
    int* cols;
    int* rows;
    int n;
} Contour;

static void contour_free(Contour* contour)
{
    free(contour->cols);
    free(contour->rows);
    contour->cols = 0;
    contour->rows = 0;
    contour->n = 0;
}

/* 取面積最大的外輪廓。面積相同時留後掃到的，對齊既有 OpenCV 5 清單次序。 */
static int largest_outer_simple(const uint8_t* mask, int width, int height, Contour* best)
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
    int cap_pts;
    double best_area = -1.0;
    int code = -1;
    best->cols = 0;
    best->rows = 0;
    best->n = 0;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cap_pts = width * height * 2 + 8;
    if (cap_pts < 16)
        cap_pts = 16;
    cols_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    best->cols = (int*)malloc((size_t)cap_pts * sizeof(int));
    best->rows = (int*)malloc((size_t)cap_pts * sizeof(int));
    if (!img || !cols_buf || !rows_buf || !best->cols || !best->rows)
        goto done;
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
            code = fetch_simple(img, step, x, y, 0, cols_buf, rows_buf, &n, cap_pts);
            if (code != 0)
                goto done;
            {
                double area = contour_area_abs(cols_buf, rows_buf, n);
                if (best->n == 0 || area >= best_area) {
                    best_area = area;
                    best->n = n;
                    memcpy(best->cols, cols_buf, (size_t)n * sizeof(int));
                    memcpy(best->rows, rows_buf, (size_t)n * sizeof(int));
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
    if (code != 0)
        contour_free(best);
    return code;
}

/* 取 OpenCV 5 清單的第一條外輪廓。清單與掃描相反，所以留最後掃到的那條。 */
static int last_outer_simple(const uint8_t* mask, int width, int height, Contour* last)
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
    int cap_pts;
    int code = -1;
    last->cols = 0;
    last->rows = 0;
    last->n = 0;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cap_pts = width * height * 2 + 8;
    if (cap_pts < 16)
        cap_pts = 16;
    cols_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    last->cols = (int*)malloc((size_t)cap_pts * sizeof(int));
    last->rows = (int*)malloc((size_t)cap_pts * sizeof(int));
    if (!img || !cols_buf || !rows_buf || !last->cols || !last->rows)
        goto done;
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
            code = fetch_simple(img, step, x, y, 0, cols_buf, rows_buf, &n, cap_pts);
            if (code != 0)
                goto done;
            last->n = n;
            memcpy(last->cols, cols_buf, (size_t)n * sizeof(int));
            memcpy(last->rows, rows_buf, (size_t)n * sizeof(int));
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
    if (code != 0)
        contour_free(last);
    return code;
}

/* 收集 RETR_CCOMP 的洞輪廓，面積用 contourArea。 */
static int hole_stats_simple(const uint8_t* mask, int width, int height, int* holes, double* hole_area)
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
    int cap_pts;
    int code = -1;
    *holes = 0;
    *hole_area = 0.0;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cap_pts = width * height * 2 + 8;
    if (cap_pts < 16)
        cap_pts = 16;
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
    for (y = 1; y <= height; y++) {
        prev = 0;
        x = 1;
        while (x <= width) {
            int n = 0;
            int is_hole = 0;
            int start_x;
            p = img[y * step + x];
            if (p == prev) {
                x++;
                continue;
            }
            if (!(prev == 0 && p == 1)) {
                if (p != 0 || prev < 1) {
                    prev = p;
                    x++;
                    continue;
                }
                is_hole = 1;
            }
            start_x = is_hole ? x - 1 : x;
            code = fetch_simple(img, step, start_x, y, is_hole, cols_buf, rows_buf, &n, cap_pts);
            if (code != 0)
                goto done;
            if (is_hole) {
                (*holes)++;
                *hole_area += contour_area_abs(cols_buf, rows_buf, n);
            }
            prev = img[y * step + x];
            x++;
        }
    }
    code = 0;
done:
    free(img);
    free(cols_buf);
    free(rows_buf);
    return code;
}

static long long cross_pt(int ax, int ay, int bx, int by, int cx, int cy)
{
    return (long long)(bx - ax) * (long long)(cy - ay) - (long long)(by - ay) * (long long)(cx - ax);
}

static int point_less(int c0, int r0, int c1, int r1)
{
    if (c0 != c1)
        return c0 < c1;
    return r0 < r1;
}

static int convex_hull(const int* cols, const int* rows, int count, int* hull_cols, int* hull_rows)
{
    int* order;
    int* stack;
    int index;
    int top = 0;
    int lower;
    if (count <= 0)
        return 0;
    if (count == 1) {
        hull_cols[0] = cols[0];
        hull_rows[0] = rows[0];
        return 1;
    }
    order = (int*)malloc((size_t)count * sizeof(int));
    stack = (int*)malloc((size_t)(count * 2 + 1) * sizeof(int));
    if (!order || !stack) {
        free(order);
        free(stack);
        return -1;
    }
    for (index = 0; index < count; index++)
        order[index] = index;
    for (index = 1; index < count; index++) {
        int key = order[index];
        int cursor = index;
        while (cursor > 0 && point_less(cols[key], rows[key], cols[order[cursor - 1]], rows[order[cursor - 1]])) {
            order[cursor] = order[cursor - 1];
            cursor--;
        }
        order[cursor] = key;
    }
    for (index = 0; index < count; index++) {
        int id = order[index];
        if (index > 0 && cols[id] == cols[order[index - 1]] && rows[id] == rows[order[index - 1]])
            continue;
        while (top >= 2 && cross_pt(cols[stack[top - 2]], rows[stack[top - 2]], cols[stack[top - 1]], rows[stack[top - 1]], cols[id], rows[id]) <= 0)
            top--;
        stack[top++] = id;
    }
    lower = top + 1;
    for (index = count - 2; index >= 0; index--) {
        int id = order[index];
        if (cols[id] == cols[order[index + 1]] && rows[id] == rows[order[index + 1]])
            continue;
        while (top >= lower && cross_pt(cols[stack[top - 2]], rows[stack[top - 2]], cols[stack[top - 1]], rows[stack[top - 1]], cols[id], rows[id]) <= 0)
            top--;
        stack[top++] = id;
    }
    if (top > 1)
        top--;
    for (index = 0; index < top; index++) {
        hull_cols[index] = cols[stack[index]];
        hull_rows[index] = rows[stack[index]];
    }
    free(order);
    free(stack);
    return top;
}

static void rotate90_ccw(float x, float y, float* ox, float* oy)
{
    *ox = -y;
    *oy = x;
}

static void rotate90_cw(float x, float y, float* ox, float* oy)
{
    *ox = y;
    *oy = -x;
}

static int first_vec_is_right(float x1, float y1, float x2, float y2)
{
    float tx;
    float ty;
    rotate90_cw(x1, y1, &tx, &ty);
    return tx * x2 + ty * y2 < 0.0f;
}

/* OpenCV 5 rotatingCalipers，只做最小外接矩形。hull 是逆時針 float 點。 */
static int rotating_calipers_rect(const float* hx, const float* hy, int n, float* out6)
{
    float minarea = 3.402823466e+38f;
    float* inv_len;
    float* vx;
    float* vy;
    int left = 0;
    int bottom = 0;
    int right = 0;
    int top = 0;
    int seq[4];
    float rot_x[4];
    float rot_y[4];
    float orientation = 1.0f;
    float base_a;
    float base_b = 0.0f;
    float left_x;
    float right_x;
    float top_y;
    float bottom_y;
    int i;
    int k;
    int buf_left = 0;
    int buf_bottom = 0;
    float buf_a = 0.0f;
    float buf_b = 0.0f;
    float buf_w = 0.0f;
    float buf_h = 0.0f;
    if (n < 3)
        return -1;
    inv_len = (float*)malloc((size_t)n * sizeof(float));
    vx = (float*)malloc((size_t)n * sizeof(float));
    vy = (float*)malloc((size_t)n * sizeof(float));
    if (!inv_len || !vx || !vy) {
        free(inv_len);
        free(vx);
        free(vy);
        return -1;
    }
    left_x = right_x = hx[0];
    top_y = bottom_y = hy[0];
    for (i = 0; i < n; i++) {
        int next = i + 1 < n ? i + 1 : 0;
        double dx;
        double dy;
        if (hx[i] < left_x)
            left_x = hx[i], left = i;
        if (hx[i] > right_x)
            right_x = hx[i], right = i;
        if (hy[i] > top_y)
            top_y = hy[i], top = i;
        if (hy[i] < bottom_y)
            bottom_y = hy[i], bottom = i;
        dx = (double)hx[next] - (double)hx[i];
        dy = (double)hy[next] - (double)hy[i];
        vx[i] = (float)dx;
        vy[i] = (float)dy;
        inv_len[i] = (float)(1.0 / sqrt(dx * dx + dy * dy));
    }
    base_a = orientation;
    seq[0] = bottom;
    seq[1] = right;
    seq[2] = top;
    seq[3] = left;
    for (k = 0; k < n; k++) {
        int main_element = 0;
        int pindex;
        float lead_x;
        float lead_y;
        float width;
        float height;
        float area;
        float dx;
        float dy;
        rot_x[0] = vx[seq[0]];
        rot_y[0] = vy[seq[0]];
        rotate90_cw(vx[seq[1]], vy[seq[1]], &rot_x[1], &rot_y[1]);
        rot_x[2] = -vx[seq[2]];
        rot_y[2] = -vy[seq[2]];
        rotate90_ccw(vx[seq[3]], vy[seq[3]], &rot_x[3], &rot_y[3]);
        for (i = 1; i < 4; i++) {
            if (first_vec_is_right(rot_x[i], rot_y[i], rot_x[main_element], rot_y[main_element]))
                main_element = i;
        }
        pindex = seq[main_element];
        lead_x = vx[pindex] * inv_len[pindex];
        lead_y = vy[pindex] * inv_len[pindex];
        if (main_element == 0) {
            base_a = lead_x;
            base_b = lead_y;
        } else if (main_element == 1) {
            base_a = lead_y;
            base_b = -lead_x;
        } else if (main_element == 2) {
            base_a = -lead_x;
            base_b = -lead_y;
        } else {
            base_a = -lead_y;
            base_b = lead_x;
        }
        seq[main_element] += 1;
        if (seq[main_element] == n)
            seq[main_element] = 0;
        dx = hx[seq[1]] - hx[seq[3]];
        dy = hy[seq[1]] - hy[seq[3]];
        width = dx * base_a + dy * base_b;
        dx = hx[seq[2]] - hx[seq[0]];
        dy = hy[seq[2]] - hy[seq[0]];
        height = -dx * base_b + dy * base_a;
        area = width * height;
        if (area <= minarea) {
            minarea = area;
            buf_left = seq[3];
            buf_a = base_a;
            buf_w = width;
            buf_b = base_b;
            buf_h = height;
            buf_bottom = seq[0];
        }
    }
    {
        float a1 = buf_a;
        float b1 = buf_b;
        float a2 = -buf_b;
        float b2 = buf_a;
        float c1 = a1 * hx[buf_left] + hy[buf_left] * b1;
        float c2 = a2 * hx[buf_bottom] + hy[buf_bottom] * b2;
        float idet = 1.0f / (a1 * b2 - a2 * b1);
        float px = (c1 * b2 - c2 * b1) * idet;
        float py = (a1 * c2 - a2 * c1) * idet;
        out6[0] = px;
        out6[1] = py;
        out6[2] = a1 * buf_w;
        out6[3] = b1 * buf_w;
        out6[4] = a2 * buf_h;
        out6[5] = b2 * buf_h;
    }
    free(inv_len);
    free(vx);
    free(vy);
    return 0;
}

/* 最小外接矩形。輸出對齊 OpenCV 5 minAreaRect：角度在 [-90, 0)。 */
static int min_area_rect(const int* cols, const int* rows, int count, double* cx, double* cy, double* width, double* height, double* angle)
{
    int* hull_c;
    int* hull_r;
    float* hx;
    float* hy;
    int n;
    int i;
    double ang = -k_pi / 2.0;
    if (count <= 0)
        return -1;
    hull_c = (int*)malloc((size_t)count * sizeof(int));
    hull_r = (int*)malloc((size_t)count * sizeof(int));
    if (!hull_c || !hull_r) {
        free(hull_c);
        free(hull_r);
        return -1;
    }
    n = convex_hull(cols, rows, count, hull_c, hull_r);
    if (n < 1) {
        free(hull_c);
        free(hull_r);
        return -1;
    }
    /* OpenCV convexHull clockwise=false 是逆時針。單調鏈在影像座標可能相反，必要時反轉。 */
    if (n >= 3) {
        double area2 = 0.0;
        for (i = 0; i < n; i++) {
            int j = i + 1 == n ? 0 : i + 1;
            area2 += (double)hull_c[i] * (double)hull_r[j] - (double)hull_c[j] * (double)hull_r[i];
        }
        if (area2 < 0.0) {
            for (i = 0; i < n / 2; i++) {
                int tc = hull_c[i];
                int tr = hull_r[i];
                hull_c[i] = hull_c[n - 1 - i];
                hull_r[i] = hull_r[n - 1 - i];
                hull_c[n - 1 - i] = tc;
                hull_r[n - 1 - i] = tr;
            }
        }
    }
    *cx = (double)as_f32(hull_c[0]);
    *cy = (double)as_f32(hull_r[0]);
    *width = 0.0;
    *height = 0.0;
    if (n > 2) {
        float out6[6];
        hx = (float*)malloc((size_t)n * sizeof(float));
        hy = (float*)malloc((size_t)n * sizeof(float));
        if (!hx || !hy) {
            free(hx);
            free(hy);
            free(hull_c);
            free(hull_r);
            return -1;
        }
        for (i = 0; i < n; i++) {
            hx[i] = (float)hull_c[i];
            hy[i] = (float)hull_r[i];
        }
        if (rotating_calipers_rect(hx, hy, n, out6) != 0) {
            free(hx);
            free(hy);
            free(hull_c);
            free(hull_r);
            return -1;
        }
        *cx = (double)(out6[0] + (out6[2] + out6[4]) * 0.5f);
        *cy = (double)(out6[1] + (out6[3] + out6[5]) * 0.5f);
        *width = (double)as_f32(sqrt((double)out6[4] * out6[4] + (double)out6[5] * out6[5]));
        *height = (double)as_f32(sqrt((double)out6[2] * out6[2] + (double)out6[3] * out6[3]));
        if (out6[2] == 0.0f && out6[3] > 0.0f) {
            double tmp = *width;
            *width = *height;
            *height = tmp;
        } else {
            ang = -atan2((double)out6[2], (double)out6[3]);
        }
        free(hx);
        free(hy);
    } else if (n == 2) {
        double dx = (double)hull_c[0] - (double)hull_c[1];
        double dy = (double)hull_r[0] - (double)hull_r[1];
        *cx = (double)(((float)hull_c[0] + (float)hull_c[1]) * 0.5f);
        *cy = (double)(((float)hull_r[0] + (float)hull_r[1]) * 0.5f);
        *width = 0.0;
        *height = (double)as_f32(sqrt(dx * dx + dy * dy));
        if (dx == 0.0) {
            double tmp = *width;
            *width = *height;
            *height = tmp;
        } else if (dy < 0.0) {
            ang = atan2(dy, dx);
            {
                double tmp = *width;
                *width = *height;
                *height = tmp;
            }
        } else if (dy > 0.0) {
            ang = -atan2(dx, dy);
        }
    }
    *angle = (double)as_f32(ang * 180.0 / k_pi);
    free(hull_c);
    free(hull_r);
    return 0;
}

static int circle_covers(double cx, double cy, double radius, const int* cols, const int* rows, int n)
{
    int i;
    double limit = radius + 1e-9;
    double limit_sq = limit * limit;
    for (i = 0; i < n; i++) {
        double dx = (double)cols[i] - cx;
        double dy = (double)rows[i] - cy;
        if (dx * dx + dy * dy > limit_sq)
            return 0;
    }
    return 1;
}

static void circle_two(double c0, double r0, double c1, double r1, double* cx, double* cy, double* radius)
{
    *cx = 0.5 * (c0 + c1);
    *cy = 0.5 * (r0 + r1);
    *radius = 0.5 * hypot(c1 - c0, r1 - r0);
}

static int circle_three(double c0, double r0, double c1, double r1, double c2, double r2, double* cx, double* cy, double* radius)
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

/* 凸包上的 Welzl／窮舉最小外接圓。半徑再加 1e-4 並收成 float32，對齊 OpenCV。 */
static int min_enclosing_circle(const int* cols, const int* rows, int count, double* cx, double* cy, double* radius)
{
    int* hull_c;
    int* hull_r;
    int n;
    int i;
    int j;
    int k;
    double best = 1.0e300;
    double best_c = 0.0;
    double best_r = 0.0;
    if (count <= 0)
        return -1;
    hull_c = (int*)malloc((size_t)count * sizeof(int));
    hull_r = (int*)malloc((size_t)count * sizeof(int));
    if (!hull_c || !hull_r) {
        free(hull_c);
        free(hull_r);
        return -1;
    }
    n = convex_hull(cols, rows, count, hull_c, hull_r);
    if (n < 1) {
        free(hull_c);
        free(hull_r);
        return -1;
    }
    if (n == 1) {
        *cx = (double)as_f32(hull_c[0]);
        *cy = (double)as_f32(hull_r[0]);
        *radius = (double)as_f32(1.0e-4);
        free(hull_c);
        free(hull_r);
        return 0;
    }
    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            double cc;
            double cr;
            double rad;
            circle_two(hull_c[i], hull_r[i], hull_c[j], hull_r[j], &cc, &cr, &rad);
            if (rad < best && circle_covers(cc, cr, rad, hull_c, hull_r, n)) {
                best = rad;
                best_c = cc;
                best_r = cr;
            }
        }
    }
    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            for (k = j + 1; k < n; k++) {
                double cc;
                double cr;
                double rad;
                if (!circle_three(hull_c[i], hull_r[i], hull_c[j], hull_r[j], hull_c[k], hull_r[k], &cc, &cr, &rad))
                    continue;
                if (rad < best && circle_covers(cc, cr, rad, hull_c, hull_r, n)) {
                    best = rad;
                    best_c = cc;
                    best_r = cr;
                }
            }
        }
    }
    *cx = (double)as_f32(best_c);
    *cy = (double)as_f32(best_r);
    {
        /* 先收成 float32 再加，避免 x86 的 80 位元暫存把半徑留在雙精度。 */
        float radius_f = as_f32(best) + 1.0e-4f;
        *radius = (double)radius_f;
    }
    free(hull_c);
    free(hull_r);
    return 0;
}

static int load_contour(const int* rows, const int* columns, const int* lengths, int count, int width, int height, uint8_t** mask_out, Contour* contour)
{
    uint8_t* mask;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    if (largest_outer_simple(mask, width, height, contour) != 0) {
        free(mask);
        return -1;
    }
    *mask_out = mask;
    return 0;
}

/* 最小外接旋轉矩形。空區域 found 為 0。 */
int vizion_smallest_rectangle2(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* row, double* column, double* phi, double* length1, double* length2, int* found)
{
    uint8_t* mask = 0;
    Contour contour;
    double cx;
    double cy;
    double rw;
    double rh;
    double angle;
    if (!found || !row || !column || !phi || !length1 || !length2)
        return -1;
    *found = 0;
    if (load_contour(rows, columns, lengths, count, width, height, &mask, &contour) != 0)
        return -1;
    if (mask_area(mask, width * height) == 0 || contour.n <= 0) {
        free(mask);
        contour_free(&contour);
        return 0;
    }
    if (min_area_rect(contour.cols, contour.rows, contour.n, &cx, &cy, &rw, &rh, &angle) != 0) {
        free(mask);
        contour_free(&contour);
        return -1;
    }
    if (rw < rh) {
        double tmp = rw;
        rw = rh;
        rh = tmp;
        angle += 90.0;
    }
    while (angle >= 90.0)
        angle -= 180.0;
    while (angle < -90.0)
        angle += 180.0;
    *row = cy;
    *column = cx;
    *phi = angle * k_pi / 180.0;
    *length1 = rw / 2.0;
    *length2 = rh / 2.0;
    *found = 1;
    free(mask);
    contour_free(&contour);
    return 0;
}

/* 最小外接圓。空區域 found 為 0。 */
int vizion_smallest_circle(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* row, double* column, double* radius, int* found)
{
    uint8_t* mask = 0;
    Contour contour;
    double cx;
    double cy;
    double rad;
    if (!found || !row || !column || !radius)
        return -1;
    *found = 0;
    if (load_contour(rows, columns, lengths, count, width, height, &mask, &contour) != 0)
        return -1;
    if (contour.n <= 0) {
        free(mask);
        contour_free(&contour);
        return 0;
    }
    if (min_enclosing_circle(contour.cols, contour.rows, contour.n, &cx, &cy, &rad) != 0) {
        free(mask);
        contour_free(&contour);
        return -1;
    }
    *row = cy;
    *column = cx;
    *radius = rad;
    *found = 1;
    free(mask);
    contour_free(&contour);
    return 0;
}

static void mask_moments(const uint8_t* mask, int width, int height, double* m00, double* row, double* column, double* mu20, double* mu02, double* mu11)
{
    double sum_r = 0.0;
    double sum_c = 0.0;
    double mass = 0.0;
    int y;
    int x;
    *mu20 = 0.0;
    *mu02 = 0.0;
    *mu11 = 0.0;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (!mask[(size_t)y * (size_t)width + x])
                continue;
            mass += 1.0;
            sum_r += (double)y;
            sum_c += (double)x;
        }
    }
    *m00 = mass;
    if (mass <= 0.0) {
        *row = 0.0;
        *column = 0.0;
        return;
    }
    *row = sum_r / mass;
    *column = sum_c / mass;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double dy;
            double dx;
            if (!mask[(size_t)y * (size_t)width + x])
                continue;
            dy = (double)y - *row;
            dx = (double)x - *column;
            *mu20 += dx * dx;
            *mu02 += dy * dy;
            *mu11 += dx * dy;
        }
    }
}

static void equivalent_ellipse(double m00, double mu20, double mu02, double mu11, double* ra, double* rb, double* phi)
{
    double spread;
    double major;
    double minor;
    if (m00 <= 0.0) {
        *ra = 0.0;
        *rb = 0.0;
        *phi = 0.0;
        return;
    }
    spread = hypot(mu20 - mu02, 2.0 * mu11);
    major = (mu20 + mu02 + spread) / m00;
    minor = (mu20 + mu02 - spread) / m00;
    if (major < 0.0)
        major = 0.0;
    if (minor < 0.0)
        minor = 0.0;
    *ra = sqrt(2.0 * major);
    *rb = sqrt(2.0 * minor);
    *phi = (mu20 + mu02 < 1e-6) ? 0.0 : 0.5 * atan2(2.0 * mu11, mu20 - mu02);
}

static int connect_num_8(const uint8_t* mask, int width, int height)
{
    uint8_t* seen;
    int* stack_r;
    int* stack_c;
    int pixels = width * height;
    int count = 0;
    int y;
    int x;
    seen = (uint8_t*)calloc((size_t)pixels, 1);
    stack_r = (int*)malloc((size_t)pixels * sizeof(int));
    stack_c = (int*)malloc((size_t)pixels * sizeof(int));
    if (!seen || !stack_r || !stack_c) {
        free(seen);
        free(stack_r);
        free(stack_c);
        return -1;
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int top;
            if (!mask[y * width + x] || seen[y * width + x])
                continue;
            count++;
            top = 0;
            stack_r[top] = y;
            stack_c[top] = x;
            seen[y * width + x] = 1;
            top++;
            while (top > 0) {
                int cy;
                int cx;
                int dy;
                int dx;
                top--;
                cy = stack_r[top];
                cx = stack_c[top];
                for (dy = -1; dy <= 1; dy++) {
                    for (dx = -1; dx <= 1; dx++) {
                        int ny = cy + dy;
                        int nx = cx + dx;
                        if (dy == 0 && dx == 0)
                            continue;
                        if ((unsigned)ny >= (unsigned)height || (unsigned)nx >= (unsigned)width)
                            continue;
                        if (!mask[ny * width + nx] || seen[ny * width + nx])
                            continue;
                        seen[ny * width + nx] = 1;
                        stack_r[top] = ny;
                        stack_c[top] = nx;
                        top++;
                    }
                }
            }
        }
    }
    free(seen);
    free(stack_r);
    free(stack_c);
    return count;
}

typedef struct {
    int start;
    int end;
} PolySlice;

/* OpenCV 5 approxPolyDP：閉合輪廓先找遠點，再用線段距離做 Douglas-Peucker。 */
static int approx_poly_dp(const int* src_x, const int* src_y, int count0, int* dst_x, int* dst_y, double eps)
{
    int init_iters = 3;
    PolySlice slice;
    PolySlice right_slice;
    int start_x = -1000000;
    int start_y = -1000000;
    int end_x = 0;
    int end_y = 0;
    int pt_x = 0;
    int pt_y = 0;
    int i = 0;
    int j;
    int pos = 0;
    int wpos;
    int count = count0;
    int new_count = 0;
    int le_eps = 0;
    int top = 0;
    int stacksz;
    PolySlice* stack;
    if (count == 0)
        return 0;
    stacksz = count > 8 ? count : 8;
    stack = (PolySlice*)malloc((size_t)stacksz * sizeof(PolySlice));
    if (!stack)
        return -1;
    slice.start = 0;
    slice.end = 0;
    right_slice.start = 0;
    right_slice.end = 0;
    eps *= eps;
    right_slice.start = 0;
    for (i = 0; i < init_iters; i++) {
        double dist;
        double max_dist = 0;
        pos = (pos + right_slice.start) % count;
        start_x = src_x[pos];
        start_y = src_y[pos];
        if (++pos >= count)
            pos = 0;
        for (j = 1; j < count; j++) {
            double dx;
            double dy;
            pt_x = src_x[pos];
            pt_y = src_y[pos];
            if (++pos >= count)
                pos = 0;
            dx = pt_x - start_x;
            dy = pt_y - start_y;
            dist = dx * dx + dy * dy;
            if (dist > max_dist) {
                max_dist = dist;
                right_slice.start = j;
            }
        }
        le_eps = max_dist <= eps;
    }
    if (!le_eps) {
        right_slice.end = slice.start = pos % count;
        slice.end = right_slice.start = (right_slice.start + slice.start) % count;
        if (top + 2 > stacksz) {
            stacksz = stacksz * 3 / 2 + 2;
            stack = (PolySlice*)realloc(stack, (size_t)stacksz * sizeof(PolySlice));
            if (!stack)
                return -1;
        }
        stack[top++] = right_slice;
        stack[top++] = slice;
    } else {
        dst_x[new_count] = start_x;
        dst_y[new_count] = start_y;
        new_count++;
    }
    while (top > 0) {
        slice = stack[--top];
        end_x = src_x[slice.end];
        end_y = src_y[slice.end];
        pos = slice.start;
        start_x = src_x[pos];
        start_y = src_y[pos];
        if (++pos >= count)
            pos = 0;
        if (pos != slice.end) {
            double dx;
            double dy;
            double max_dist = 0;
            double segment_len_2;
            dx = end_x - start_x;
            dy = end_y - start_y;
            segment_len_2 = dx * dx + dy * dy;
            if (dx == 0 && dy == 0) {
                free(stack);
                return -1;
            }
            while (pos != slice.end) {
                double projection;
                double dist_mul;
                pt_x = src_x[pos];
                pt_y = src_y[pos];
                if (++pos >= count)
                    pos = 0;
                projection = ((double)(pt_x - start_x) * dx + (double)(pt_y - start_y) * dy);
                if (projection < 0) {
                    dist_mul = ((double)(pt_x - start_x) * (pt_x - start_x) + (double)(pt_y - start_y) * (pt_y - start_y)) * segment_len_2;
                } else if (projection > segment_len_2) {
                    dist_mul = ((double)(pt_x - end_x) * (pt_x - end_x) + (double)(pt_y - end_y) * (pt_y - end_y)) * segment_len_2;
                } else {
                    double dist = ((double)(pt_y - start_y) * dx - (double)(pt_x - start_x) * dy);
                    dist_mul = dist * dist;
                }
                if (dist_mul > max_dist) {
                    max_dist = dist_mul;
                    right_slice.start = (pos + count - 1) % count;
                }
            }
            le_eps = max_dist <= eps * segment_len_2;
        } else {
            le_eps = 1;
            start_x = src_x[slice.start];
            start_y = src_y[slice.start];
        }
        if (le_eps) {
            dst_x[new_count] = start_x;
            dst_y[new_count] = start_y;
            new_count++;
        } else {
            right_slice.end = slice.end;
            slice.end = right_slice.start;
            if (top + 2 > stacksz) {
                PolySlice* grown;
                stacksz = stacksz * 3 / 2 + 2;
                grown = (PolySlice*)realloc(stack, (size_t)stacksz * sizeof(PolySlice));
                if (!grown) {
                    free(stack);
                    return -1;
                }
                stack = grown;
            }
            stack[top++] = right_slice;
            stack[top++] = slice;
        }
    }
    count = new_count;
    pos = count - 1;
    start_x = dst_x[pos];
    start_y = dst_y[pos];
    if (++pos >= count)
        pos = 0;
    wpos = pos;
    pt_x = dst_x[pos];
    pt_y = dst_y[pos];
    if (++pos >= count)
        pos = 0;
    for (i = 0; i < count && new_count > 2; i++) {
        double dx;
        double dy;
        double dist;
        double successive;
        end_x = dst_x[pos];
        end_y = dst_y[pos];
        if (++pos >= count)
            pos = 0;
        dx = end_x - start_x;
        dy = end_y - start_y;
        dist = fabs((double)(pt_x - start_x) * dy - (double)(pt_y - start_y) * dx);
        successive = (double)(pt_x - start_x) * (end_x - pt_x) + (double)(pt_y - start_y) * (end_y - pt_y);
        if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0 && dy != 0 && successive >= 0) {
            new_count--;
            dst_x[wpos] = start_x = end_x;
            dst_y[wpos] = start_y = end_y;
            if (++wpos >= count)
                wpos = 0;
            pt_x = dst_x[pos];
            pt_y = dst_y[pos];
            if (++pos >= count)
                pos = 0;
            i++;
            continue;
        }
        dst_x[wpos] = start_x = pt_x;
        dst_y[wpos] = start_y = pt_y;
        if (++wpos >= count)
            wpos = 0;
        pt_x = end_x;
        pt_y = end_y;
    }
    free(stack);
    return new_count;
}

enum {
    FEAT_AREA = 0, FEAT_ROW, FEAT_COLUMN, FEAT_WIDTH, FEAT_HEIGHT, FEAT_RATIO,
    FEAT_CIRCULARITY, FEAT_COMPACTNESS, FEAT_CONTLENGTH, FEAT_RECTANGULARITY, FEAT_CONVEXITY,
    FEAT_RA, FEAT_RB, FEAT_PHI, FEAT_ANISOMETRY, FEAT_BULKINESS, FEAT_STRUCT,
    FEAT_OUTER, FEAT_DIAMETER, FEAT_ORIENT,
    FEAT_RECT2_PHI, FEAT_RECT2_LEN1, FEAT_RECT2_LEN2,
    FEAT_HOLES, FEAT_HOLE_AREA, FEAT_ROUNDNESS, FEAT_SIDES, FEAT_EULER,
    FEAT_ROW1, FEAT_COL1, FEAT_ROW2, FEAT_COL2, FEAT_CONNECT,
    FEAT_COUNT
};

/* 單一區域物件的 33 個形狀特徵，次序與 Python REGION_FEATURES 相同。 */
int vizion_region_features(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* out33)
{
    uint8_t* mask = 0;
    Contour contour;
    double m00, row, column, mu20, mu02, mu11;
    double ra, rb, phi;
    int area;
    int box_x = 0, box_y = 0, box_w = 0, box_h = 0;
    int min_r, min_c, max_r, max_c;
    int y, x;
    double peri = 0.0;
    double circularity = 0.0;
    double compactness = 0.0;
    double rect_len1 = 0.0, rect_len2 = 0.0, rect_phi = 0.0, rect_area = 0.0;
    double rectangularity = 0.0;
    double hull_area = 0.0;
    double convexity = 0.0;
    double outer = 0.0;
    double diameter = 0.0;
    double anisometry = 0.0;
    double bulkiness = 0.0;
    int holes = 0;
    double hole_area = 0.0;
    double roundness = 0.0;
    double sides = 0.0;
    int connect;
    int i;
    if (!out33)
        return -1;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    area = mask_area(mask, width * height);
    mask_moments(mask, width, height, &m00, &row, &column, &mu20, &mu02, &mu11);
    equivalent_ellipse(m00, mu20, mu02, mu11, &ra, &rb, &phi);
    min_r = height;
    min_c = width;
    max_r = -1;
    max_c = -1;
    if (area) {
        for (y = 0; y < height; y++) {
            for (x = 0; x < width; x++) {
                if (!mask[y * width + x])
                    continue;
                if (y < min_r) min_r = y;
                if (y > max_r) max_r = y;
                if (x < min_c) min_c = x;
                if (x > max_c) max_c = x;
            }
        }
        box_x = min_c;
        box_y = min_r;
        box_w = max_c - min_c + 1;
        box_h = max_r - min_r + 1;
    }
    connect = area ? connect_num_8(mask, width, height) : 0;
    if (connect < 0) {
        free(mask);
        return -1;
    }
    if (last_outer_simple(mask, width, height, &contour) != 0) {
        free(mask);
        return -1;
    }
    if (contour.n > 0)
        peri = contour_length(contour.cols, contour.rows, contour.n);
    circularity = (peri <= 0.0 || area <= 0) ? 0.0 : (4.0 * k_pi * (double)area) / (peri * peri);
    if (circularity > 1.0)
        circularity = 1.0;
    compactness = area <= 0 ? 0.0 : (peri * peri) / (4.0 * k_pi * (double)area);
    if (contour.n >= 3) {
        double cx, cy, rw, rh, angle;
        if (min_area_rect(contour.cols, contour.rows, contour.n, &cx, &cy, &rw, &rh, &angle) == 0) {
            rect_area = rw * rh;
            rect_len1 = (rw > rh ? rw : rh) / 2.0;
            rect_len2 = (rw < rh ? rw : rh) / 2.0;
            rect_phi = angle * k_pi / 180.0;
        }
    }
    rectangularity = rect_area > 0.0 ? (double)area / rect_area : 0.0;
    if (contour.n > 0) {
        int* hull_c = (int*)malloc((size_t)contour.n * sizeof(int));
        int* hull_r = (int*)malloc((size_t)contour.n * sizeof(int));
        int hn;
        if (!hull_c || !hull_r) {
            free(hull_c);
            free(hull_r);
            contour_free(&contour);
            free(mask);
            return -1;
        }
        hn = convex_hull(contour.cols, contour.rows, contour.n, hull_c, hull_r);
        if (hn > 0)
            hull_area = contour_area_abs(hull_c, hull_r, hn);
        convexity = hull_area > 0.0 ? (double)area / hull_area : 0.0;
        for (i = 0; i < contour.n; i++) {
            double dist = hypot((double)contour.cols[i] - column, (double)contour.rows[i] - row);
            if (dist > outer)
                outer = dist;
        }
        for (i = 0; i < hn; i++) {
            int j;
            for (j = i + 1; j < hn; j++) {
                double dist = hypot((double)hull_c[j] - (double)hull_c[i], (double)hull_r[j] - (double)hull_r[i]);
                if (dist > diameter)
                    diameter = dist;
            }
        }
        if (area && contour.n > 0) {
            double sum = 0.0;
            double mean;
            double var = 0.0;
            for (i = 0; i < contour.n; i++)
                sum += hypot((double)contour.cols[i] - column, (double)contour.rows[i] - row);
            mean = sum / (double)contour.n;
            for (i = 0; i < contour.n; i++) {
                double dist = hypot((double)contour.cols[i] - column, (double)contour.rows[i] - row);
                var += (dist - mean) * (dist - mean);
            }
            var = sqrt(var / (double)contour.n);
            roundness = mean <= 1e-6 ? 0.0 : 1.0 - var / mean;
            if (roundness < 0.0)
                roundness = 0.0;
        }
        if (peri > 0.0) {
            int* ax = (int*)malloc((size_t)contour.n * sizeof(int));
            int* ay = (int*)malloc((size_t)contour.n * sizeof(int));
            int ns;
            if (!ax || !ay) {
                free(ax);
                free(ay);
                free(hull_c);
                free(hull_r);
                contour_free(&contour);
                free(mask);
                return -1;
            }
            ns = approx_poly_dp(contour.cols, contour.rows, contour.n, ax, ay, 0.02 * peri);
            sides = ns < 0 ? 0.0 : (double)ns;
            free(ax);
            free(ay);
        }
        free(hull_c);
        free(hull_r);
    }
    anisometry = rb > 1e-6 ? ra / rb : 0.0;
    bulkiness = area > 0 ? (k_pi * ra * rb / (double)area) : 0.0;
    if (hole_stats_simple(mask, width, height, &holes, &hole_area) != 0) {
        contour_free(&contour);
        free(mask);
        return -1;
    }
    out33[FEAT_AREA] = (double)area;
    out33[FEAT_ROW] = row;
    out33[FEAT_COLUMN] = column;
    out33[FEAT_WIDTH] = (double)box_w;
    out33[FEAT_HEIGHT] = (double)box_h;
    out33[FEAT_RATIO] = box_h ? (double)box_w / (double)box_h : 0.0;
    out33[FEAT_CIRCULARITY] = circularity;
    out33[FEAT_COMPACTNESS] = compactness;
    out33[FEAT_CONTLENGTH] = peri;
    out33[FEAT_RECTANGULARITY] = rectangularity;
    out33[FEAT_CONVEXITY] = convexity;
    out33[FEAT_RA] = ra;
    out33[FEAT_RB] = rb;
    out33[FEAT_PHI] = phi;
    out33[FEAT_ANISOMETRY] = anisometry;
    out33[FEAT_BULKINESS] = bulkiness;
    out33[FEAT_STRUCT] = anisometry * bulkiness - 1.0;
    out33[FEAT_OUTER] = outer;
    out33[FEAT_DIAMETER] = diameter;
    out33[FEAT_ORIENT] = phi;
    out33[FEAT_RECT2_PHI] = rect_phi;
    out33[FEAT_RECT2_LEN1] = rect_len1;
    out33[FEAT_RECT2_LEN2] = rect_len2;
    out33[FEAT_HOLES] = (double)holes;
    out33[FEAT_HOLE_AREA] = hole_area;
    out33[FEAT_ROUNDNESS] = roundness;
    out33[FEAT_SIDES] = sides;
    out33[FEAT_EULER] = (double)(1 - holes);
    out33[FEAT_ROW1] = (double)box_y;
    out33[FEAT_COL1] = (double)box_x;
    out33[FEAT_ROW2] = box_h ? (double)(box_y + box_h - 1) : 0.0;
    out33[FEAT_COL2] = box_w ? (double)(box_x + box_w - 1) : 0.0;
    out33[FEAT_CONNECT] = (double)connect;
    contour_free(&contour);
    free(mask);
    return 0;
}

static int collect_gray(const uint8_t* gray, const uint8_t* mask, int pixels, uint8_t** values_out, int* count_out)
{
    uint8_t* values;
    int index;
    int count = 0;
    values = (uint8_t*)malloc((size_t)pixels);
    if (!values)
        return -1;
    for (index = 0; index < pixels; index++) {
        if (mask[index])
            values[count++] = gray[index];
    }
    *values_out = values;
    *count_out = count;
    return 0;
}

static int cmp_u8(const void* left, const void* right)
{
    return (int)(*(const uint8_t*)left) - (int)(*(const uint8_t*)right);
}

/* 灰階特徵。0 min、1 max、2 mean、3 deviation、4 median。空交集回 0。 */
int vizion_gray_features(
    const uint8_t* gray, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    int feature, double* value)
{
    uint8_t* mask;
    uint8_t* values = 0;
    int n = 0;
    int i;
    double sum = 0.0;
    double mean;
    double square = 0.0;
    if (!value || !gray || feature < 0 || feature > 4)
        return -1;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    if (collect_gray(gray, mask, width * height, &values, &n) != 0) {
        free(mask);
        return -1;
    }
    free(mask);
    if (n == 0) {
        *value = 0.0;
        free(values);
        return 0;
    }
    if (feature == 0 || feature == 1) {
        uint8_t best = values[0];
        for (i = 1; i < n; i++) {
            if (feature == 0 && values[i] < best)
                best = values[i];
            if (feature == 1 && values[i] > best)
                best = values[i];
        }
        *value = (double)best;
        free(values);
        return 0;
    }
    for (i = 0; i < n; i++)
        sum += (double)values[i];
    mean = sum / (double)n;
    if (feature == 2) {
        *value = mean;
        free(values);
        return 0;
    }
    if (feature == 3) {
        for (i = 0; i < n; i++) {
            double delta = (double)values[i] - mean;
            square += delta * delta;
        }
        *value = sqrt(square / (double)n);
        free(values);
        return 0;
    }
    qsort(values, (size_t)n, 1, cmp_u8);
    if (n & 1)
        *value = (double)values[n / 2];
    else
        *value = 0.5 * ((double)values[n / 2 - 1] + (double)values[n / 2]);
    free(values);
    return 0;
}

/* 影像寬高。 */
int vizion_get_image_size(int width, int height, int* out_width, int* out_height)
{
    if (!out_width || !out_height || width < 1 || height < 1)
        return -1;
    *out_width = width;
    *out_height = height;
    return 0;
}

static int bankers_round(double value)
{
    double base;
    double frac;
    int whole;
    if (!finite_d(value) || value > (double)INT_MAX - 1.0 || value < (double)INT_MIN + 1.0)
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

/* 讀像素。灰階寫一個值，三通道寫紅、綠、藍。越界回 -2。 */
int vizion_get_grayval(
    const uint8_t* pixels, int width, int height, int channels,
    const double* rows, const double* columns, int count,
    int* values, int capacity, int* written)
{
    int i;
    int need;
    if (!pixels || !rows || !columns || !written || count < 1)
        return -1;
    if (width < 1 || height < 1 || (channels != 1 && channels != 3))
        return -1;
    need = channels == 1 ? count : count * 3;
    if (!values) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    for (i = 0; i < count; i++) {
        int row = bankers_round(rows[i]);
        int column = bankers_round(columns[i]);
        int pixel;
        if (row < 0 || column < 0 || row >= height || column >= width)
            return -2;
        pixel = (row * width + column) * channels;
        if (channels == 1) {
            values[i] = pixels[pixel];
        } else {
            values[i * 3] = pixels[pixel + 2];
            values[i * 3 + 1] = pixels[pixel + 1];
            values[i * 3 + 2] = pixels[pixel];
        }
    }
    *written = need;
    return 0;
}

static void apply_domain(uint8_t* mask, const uint8_t* domain, int pixels)
{
    int i;
    if (!domain)
        return;
    for (i = 0; i < pixels; i++) {
        if (!domain[i])
            mask[i] = 0;
    }
}

static double percentile_u8(uint8_t* values, int n, double percent)
{
    double index;
    int lo;
    int hi;
    double frac;
    if (n <= 0)
        return 0.0;
    if (percent <= 0.0)
        return (double)values[0];
    if (percent >= 100.0)
        return (double)values[n - 1];
    index = (percent / 100.0) * (double)(n - 1);
    lo = (int)floor(index);
    hi = (int)ceil(index);
    frac = index - (double)lo;
    return (double)values[lo] * (1.0 - frac) + (double)values[hi] * frac;
}

/* 區域最小最大灰階。Percent 0 用真正極值，否則兩邊各裁一半。空區域回 -2。 */
int vizion_min_max_gray(
    const uint8_t* gray, const uint8_t* mask, const uint8_t* domain,
    int width, int height, double percent,
    double* minimum, double* maximum, double* range)
{
    uint8_t* work;
    uint8_t* values = 0;
    int n = 0;
    int i;
    if (!gray || !mask || !minimum || !maximum || !range)
        return -1;
    if (!canvas_ok(width, height) || !finite_d(percent) || percent < 0.0 || percent > 100.0)
        return -1;
    work = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!work)
        return -1;
    memcpy(work, mask, (size_t)width * (size_t)height);
    apply_domain(work, domain, width * height);
    if (collect_gray(gray, work, width * height, &values, &n) != 0) {
        free(work);
        return -1;
    }
    free(work);
    if (n == 0) {
        free(values);
        return -2;
    }
    if (percent == 0.0) {
        uint8_t low = values[0];
        uint8_t high = values[0];
        for (i = 1; i < n; i++) {
            if (values[i] < low)
                low = values[i];
            if (values[i] > high)
                high = values[i];
        }
        *minimum = (double)low;
        *maximum = (double)high;
    } else {
        qsort(values, (size_t)n, 1, cmp_u8);
        *minimum = percentile_u8(values, n, percent / 2.0);
        *maximum = percentile_u8(values, n, 100.0 - percent / 2.0);
    }
    *range = *maximum - *minimum;
    free(values);
    return 0;
}

/* 256 格灰階直方圖。空區域得到全 0。 */
int vizion_gray_histo(
    const uint8_t* gray, const uint8_t* mask, const uint8_t* domain,
    int width, int height, int* absolute, double* relative)
{
    uint8_t* work;
    int pixels;
    int i;
    int total = 0;
    if (!gray || !mask || !absolute || !relative || !canvas_ok(width, height))
        return -1;
    pixels = width * height;
    work = (uint8_t*)malloc((size_t)pixels);
    if (!work)
        return -1;
    memcpy(work, mask, (size_t)pixels);
    apply_domain(work, domain, pixels);
    memset(absolute, 0, 256 * sizeof(int));
    for (i = 0; i < pixels; i++) {
        if (work[i]) {
            absolute[gray[i]]++;
            total++;
        }
    }
    free(work);
    for (i = 0; i < 256; i++)
        relative[i] = total ? (double)absolute[i] / (double)total : 0.0;
    return 0;
}

/* simple 灰階投影。水平長度等於高，垂直長度等於寬。 */
int vizion_gray_projections(
    const uint8_t* gray, const uint8_t* mask, const uint8_t* domain,
    int width, int height, double* hor, double* vert)
{
    int y;
    int x;
    if (!gray || !mask || !hor || !vert || !canvas_ok(width, height))
        return -1;
    for (y = 0; y < height; y++)
        hor[y] = 0.0;
    for (x = 0; x < width; x++)
        vert[x] = 0.0;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int index = y * width + x;
            if (!mask[index])
                continue;
            if (domain && !domain[index])
                continue;
            hor[y] += (double)gray[index];
            vert[x] += (double)gray[index];
        }
    }
    return 0;
}

static int reflect_101(int index, int length)
{
    if (length <= 1)
        return 0;
    while (index < 0 || index >= length) {
        if (index < 0)
            index = -index;
        if (index >= length)
            index = 2 * length - 2 - index;
    }
    return index;
}

static int bankers_int(double value)
{
    double base = floor(value);
    double frac = value - base;
    int whole = (int)base;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

static void gauss_deriv_kernels(double sigma, float** smooth_out, float** first_out, int* radius_out)
{
    int radius = (int)ceil(sigma * 4.0);
    int n;
    int i;
    double variance = sigma * sigma;
    double sum = 0.0;
    float* smooth;
    float* first;
    if (radius < 1)
        radius = 1;
    n = radius * 2 + 1;
    smooth = (float*)malloc((size_t)n * sizeof(float));
    first = (float*)malloc((size_t)n * sizeof(float));
    for (i = 0; i < n; i++) {
        double axis = (double)(i - radius);
        double value = exp(-0.5 * axis * axis / variance);
        smooth[i] = (float)value;
        sum += value;
    }
    for (i = 0; i < n; i++) {
        double axis = (double)(i - radius);
        smooth[i] = (float)((double)smooth[i] / sum);
        first[i] = (float)((axis / variance) * (double)smooth[i]);
    }
    *smooth_out = smooth;
    *first_out = first;
    *radius_out = radius;
}

static void sep_filter(const float* src, float* dst, int width, int height, const float* kx, const float* ky, int radius)
{
    float* tmp = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    int y;
    int x;
    int k;
    int n = radius * 2 + 1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (k = 0; k < n; k++) {
                int xx = reflect_101(x + k - radius, width);
                sum += (double)src[y * width + xx] * (double)kx[k];
            }
            tmp[y * width + x] = (float)sum;
        }
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (k = 0; k < n; k++) {
                int yy = reflect_101(y + k - radius, height);
                sum += (double)tmp[yy * width + x] * (double)ky[k];
            }
            dst[y * width + x] = (float)sum;
        }
    }
    free(tmp);
}

static void gauss_blur_f32(const float* src, float* dst, int width, int height, int ksize, double sigma)
{
    float* kernel = (float*)malloc((size_t)ksize * sizeof(float));
    double* raw = (double*)malloc((size_t)ksize * sizeof(double));
    double scale = -0.5 / (sigma * sigma);
    double half = (ksize - 1) * 0.5;
    double sum = 0.0;
    int i;
    int radius = ksize / 2;
    for (i = 0; i < ksize; i++) {
        double x = (double)i - half;
        raw[i] = exp(scale * x * x);
        sum += raw[i];
    }
    for (i = 0; i < ksize; i++)
        kernel[i] = (float)(raw[i] / sum);
    sep_filter(src, dst, width, height, kernel, kernel, radius);
    free(kernel);
    free(raw);
}

static void refine_harris(const float* gx, const float* gy, int width, int height, int row, int col, double sigma, double* out_row, double* out_col)
{
    int radius = (int)ceil(sigma * 2.0);
    int row0, row1, col0, col1;
    int y, x;
    double sxx = 0.0, syy = 0.0, sxy = 0.0, bx = 0.0, by = 0.0;
    double det;
    if (radius < 2)
        radius = 2;
    row0 = row - radius;
    row1 = row + radius + 1;
    col0 = col - radius;
    col1 = col + radius + 1;
    if (row0 < 0) row0 = 0;
    if (col0 < 0) col0 = 0;
    if (row1 > height) row1 = height;
    if (col1 > width) col1 = width;
    for (y = row0; y < row1; y++) {
        for (x = col0; x < col1; x++) {
            double offset_row = (double)(y - row);
            double offset_col = (double)(x - col);
            double weight = exp(-0.5 * (offset_row * offset_row + offset_col * offset_col) / (sigma * sigma));
            double gxv = (double)gx[y * width + x];
            double gyv = (double)gy[y * width + x];
            sxx += weight * gxv * gxv;
            syy += weight * gyv * gyv;
            sxy += weight * gxv * gyv;
            bx += weight * (gxv * gxv * (double)x + gxv * gyv * (double)y);
            by += weight * (gxv * gyv * (double)x + gyv * gyv * (double)y);
        }
    }
    det = sxx * syy - sxy * sxy;
    if (fabs(det) < 1e-6) {
        *out_row = (double)row;
        *out_col = (double)col;
        return;
    }
    *out_col = (syy * bx - sxy * by) / det;
    *out_row = (sxx * by - sxy * bx) / det;
    if (fabs(*out_row - (double)row) > 1.0 || fabs(*out_col - (double)col) > 1.0) {
        *out_row = (double)row;
        *out_col = (double)col;
    }
}

/* Harris 角點。先高斯導數，再結構張量與 3×3 非極大抑制。rows 傳 NULL 時只回傳個數。 */
int vizion_points_harris(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double threshold, double alpha, int subpixel,
    double* rows, double* columns, int capacity, int* written)
{
    int pixels;
    float* image = 0;
    float* gx = 0;
    float* gy = 0;
    float* gxx = 0;
    float* gyy = 0;
    float* gxy = 0;
    float* sxx = 0;
    float* syy = 0;
    float* sxy = 0;
    float* response = 0;
    float* smooth = 0;
    float* first = 0;
    int* peak_r = 0;
    int* peak_c = 0;
    float* peak_v = 0;
    int radius = 0;
    int ksize;
    int y, x;
    int npeak = 0;
    int i;
    float peak = 0.0f;
    float limit;
    int code = -1;
    if (!gray || !written || !canvas_ok(width, height))
        return -1;
    if (!finite_d(sigma) || sigma <= 0.0 || !finite_d(threshold) || threshold < 0.0 || threshold > 1.0 || !finite_d(alpha))
        return -1;
    pixels = width * height;
    image = (float*)malloc((size_t)pixels * sizeof(float));
    gx = (float*)malloc((size_t)pixels * sizeof(float));
    gy = (float*)malloc((size_t)pixels * sizeof(float));
    gxx = (float*)malloc((size_t)pixels * sizeof(float));
    gyy = (float*)malloc((size_t)pixels * sizeof(float));
    gxy = (float*)malloc((size_t)pixels * sizeof(float));
    sxx = (float*)malloc((size_t)pixels * sizeof(float));
    syy = (float*)malloc((size_t)pixels * sizeof(float));
    sxy = (float*)malloc((size_t)pixels * sizeof(float));
    response = (float*)malloc((size_t)pixels * sizeof(float));
    peak_r = (int*)malloc((size_t)pixels * sizeof(int));
    peak_c = (int*)malloc((size_t)pixels * sizeof(int));
    peak_v = (float*)malloc((size_t)pixels * sizeof(float));
    if (!image || !gx || !gy || !gxx || !gyy || !gxy || !sxx || !syy || !sxy || !response || !peak_r || !peak_c || !peak_v)
        goto done;
    for (i = 0; i < pixels; i++)
        image[i] = (float)gray[i];
    gauss_deriv_kernels(sigma, &smooth, &first, &radius);
    if (!smooth || !first)
        goto done;
    sep_filter(image, gx, width, height, first, smooth, radius);
    sep_filter(image, gy, width, height, smooth, first, radius);
    for (i = 0; i < pixels; i++) {
        gxx[i] = gx[i] * gx[i];
        gyy[i] = gy[i] * gy[i];
        gxy[i] = gx[i] * gy[i];
    }
    ksize = bankers_int(sigma * 6.0) | 1;
    if (ksize < 3)
        ksize = 3;
    if (ksize > 31)
        ksize = 31;
    gauss_blur_f32(gxx, sxx, width, height, ksize, sigma);
    gauss_blur_f32(gyy, syy, width, height, ksize, sigma);
    gauss_blur_f32(gxy, sxy, width, height, ksize, sigma);
    for (i = 0; i < pixels; i++) {
        float det = sxx[i] * syy[i] - sxy[i] * sxy[i];
        float trace = sxx[i] + syy[i];
        response[i] = det - (float)alpha * trace * trace;
        if (response[i] > peak)
            peak = response[i];
    }
    limit = peak * (float)threshold;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            float here = response[y * width + x];
            int dy, dx;
            int is_peak = 1;
            if (!(here >= limit) || !(here > 0.0f))
                continue;
            if (domain && !domain[y * width + x])
                continue;
            for (dy = -1; dy <= 1 && is_peak; dy++) {
                for (dx = -1; dx <= 1; dx++) {
                    int yy = y + dy;
                    int xx = x + dx;
                    float other;
                    if (dy == 0 && dx == 0)
                        continue;
                    if ((unsigned)yy >= (unsigned)height || (unsigned)xx >= (unsigned)width)
                        other = 0.0f; /* dilate 邊界外當 0，和 OpenCV 預設相同 */
                    else
                        other = response[yy * width + xx];
                    /* OpenCV dilate 預設邊界是形態學最小值，對 float 是 -FLT_MAX，所以邊界像素仍可比內部。 */
                    if ((unsigned)yy >= (unsigned)height || (unsigned)xx >= (unsigned)width)
                        continue;
                    if (other > here)
                        is_peak = 0;
                }
            }
            if (!is_peak)
                continue;
            /* 與 dilate 相等才算峰，平坦高台整片都會留下，和 Python 相同。 */
            peak_r[npeak] = y;
            peak_c[npeak] = x;
            peak_v[npeak] = here;
            npeak++;
        }
    }
    for (i = 1; i < npeak; i++) {
        int rr = peak_r[i];
        int cc = peak_c[i];
        float vv = peak_v[i];
        int j = i;
        while (j > 0 && peak_v[j - 1] < vv) {
            peak_r[j] = peak_r[j - 1];
            peak_c[j] = peak_c[j - 1];
            peak_v[j] = peak_v[j - 1];
            j--;
        }
        peak_r[j] = rr;
        peak_c[j] = cc;
        peak_v[j] = vv;
    }
    if (!rows || !columns) {
        *written = npeak;
        code = 0;
        goto done;
    }
    if (capacity < npeak) {
        code = -2;
        goto done;
    }
    for (i = 0; i < npeak; i++) {
        if (subpixel) {
            refine_harris(gx, gy, width, height, peak_r[i], peak_c[i], sigma, &rows[i], &columns[i]);
        } else {
            rows[i] = (double)peak_r[i];
            columns[i] = (double)peak_c[i];
        }
    }
    *written = npeak;
    code = 0;
done:
    free(image);
    free(gx);
    free(gy);
    free(gxx);
    free(gyy);
    free(gxy);
    free(sxx);
    free(syy);
    free(sxy);
    free(response);
    free(smooth);
    free(first);
    free(peak_r);
    free(peak_c);
    free(peak_v);
    return code;
}

static int hull_sign(int value)
{
    if (value > 0)
        return 1;
    if (value < 0)
        return -1;
    return 0;
}

/* OpenCV 5 Sklansky 的一段。stack 存排序後的索引。 */
static int sklansky_half(const int* cols, const int* rows, int start, int end, int* stack, int nsign, int sign2)
{
    int incr = end > start ? 1 : -1;
    int pprev = start;
    int pcur = pprev + incr;
    int pnext = pcur + incr;
    int stacksize = 3;
    int after;
    if (start == end || (cols[start] == cols[end] && rows[start] == rows[end])) {
        stack[0] = start;
        return 1;
    }
    stack[0] = pprev;
    stack[1] = pcur;
    stack[2] = pnext;
    after = end + incr;
    while (pnext != after) {
        int by = rows[pnext] - rows[pcur];
        if (hull_sign(by) != nsign) {
            int ax = cols[pcur] - cols[pprev];
            int ay = rows[pcur] - rows[pprev];
            int bx = cols[pnext] - cols[pcur];
            long long convexity = (long long)ay * (long long)bx - (long long)ax * (long long)by;
            int convex_sign = convexity > 0 ? 1 : convexity < 0 ? -1 : 0;
            if (convex_sign == sign2 && (ax != 0 || ay != 0)) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext;
                stacksize++;
            } else if (pprev == start) {
                pcur = pnext;
                stack[1] = pcur;
                pnext += incr;
                stack[2] = pnext;
            } else {
                stack[stacksize - 2] = pnext;
                pcur = pprev;
                pprev = stack[stacksize - 4];
                stacksize--;
            }
        } else {
            pnext += incr;
            stack[stacksize - 1] = pnext;
        }
    }
    return stacksize - 1;
}

/* OpenCV 5 convexHull 預設順序：先依行再依列排序，再做循環平移，讓索引盡量單調。 */
static int opencv_hull(const int* cols, const int* rows, int count, int* hull_cols, int* hull_rows)
{
    int* order;
    int* sorted_c;
    int* sorted_r;
    int* stack;
    int* hull;
    int* scratch;
    int index;
    int miny = 0;
    int maxy = 0;
    int nout = 0;
    int tl_count;
    int tr_count;
    int bl_count;
    int br_count;
    int stop_idx;
    int* tl;
    int* tr;
    int* bl;
    int* br;
    if (count <= 0)
        return 0;
    if (count == 1) {
        hull_cols[0] = cols[0];
        hull_rows[0] = rows[0];
        return 1;
    }
    order = (int*)malloc((size_t)count * sizeof(int));
    sorted_c = (int*)malloc((size_t)count * sizeof(int));
    sorted_r = (int*)malloc((size_t)count * sizeof(int));
    stack = (int*)malloc((size_t)(count * 4 + 8) * sizeof(int));
    hull = (int*)malloc((size_t)count * sizeof(int));
    scratch = (int*)malloc((size_t)count * sizeof(int));
    if (!order || !sorted_c || !sorted_r || !stack || !hull || !scratch) {
        free(order);
        free(sorted_c);
        free(sorted_r);
        free(stack);
        free(hull);
        free(scratch);
        return -1;
    }
    for (index = 0; index < count; index++)
        order[index] = index;
    for (index = 1; index < count; index++) {
        int key = order[index];
        int cursor = index;
        while (cursor > 0) {
            int prev = order[cursor - 1];
            int less = cols[key] < cols[prev] || (cols[key] == cols[prev] && (rows[key] < rows[prev] || (rows[key] == rows[prev] && key < prev)));
            if (!less)
                break;
            order[cursor] = prev;
            cursor--;
        }
        order[cursor] = key;
    }
    for (index = 0; index < count; index++) {
        sorted_c[index] = cols[order[index]];
        sorted_r[index] = rows[order[index]];
    }
    for (index = 1; index < count; index++) {
        if (sorted_r[miny] > sorted_r[index])
            miny = index;
        if (sorted_r[maxy] < sorted_r[index])
            maxy = index;
    }
    if (sorted_c[0] == sorted_c[count - 1] && sorted_r[0] == sorted_r[count - 1]) {
        hull[nout++] = 0;
    } else {
        tl = stack;
        tl_count = sklansky_half(sorted_c, sorted_r, 0, maxy, tl, -1, 1);
        tr = stack + tl_count;
        tr_count = sklansky_half(sorted_c, sorted_r, count - 1, maxy, tr, -1, -1);
        {
            int* swap_stack = tl;
            int swap_count = tl_count;
            tl = tr;
            tl_count = tr_count;
            tr = swap_stack;
            tr_count = swap_count;
        }
        for (index = 0; index < tl_count - 1; index++)
            hull[nout++] = tl[index];
        for (index = tr_count - 1; index > 0; index--)
            hull[nout++] = tr[index];
        stop_idx = tr_count > 2 ? tr[1] : tl_count > 2 ? tl[tl_count - 2] : -1;
        bl = stack;
        bl_count = sklansky_half(sorted_c, sorted_r, 0, miny, bl, 1, -1);
        br = stack + bl_count;
        br_count = sklansky_half(sorted_c, sorted_r, count - 1, miny, br, 1, 1);
        if (stop_idx >= 0) {
            int check_idx = bl_count > 2 ? bl[1] : bl_count + br_count > 2 ? br[2 - bl_count] : -1;
            if (check_idx == stop_idx || (check_idx >= 0 && sorted_c[check_idx] == sorted_c[stop_idx] && sorted_r[check_idx] == sorted_r[stop_idx])) {
                if (bl_count > 2)
                    bl_count = 2;
                if (br_count > 2)
                    br_count = 2;
            }
        }
        for (index = 0; index < bl_count - 1; index++)
            hull[nout++] = bl[index];
        for (index = br_count - 1; index > 0; index--)
            hull[nout++] = br[index];
        for (index = 0; index < nout; index++)
            hull[index] = order[hull[index]];
        if (nout >= 3) {
            int min_idx = 0;
            int max_idx = 0;
            int lt = 0;
            int cursor = 1;
            for (; cursor < nout; cursor++) {
                int idx = hull[cursor];
                lt += hull[cursor - 1] < idx;
                if (lt > 1 && lt <= cursor - 2)
                    break;
                if (idx < hull[min_idx])
                    min_idx = cursor;
                if (idx > hull[max_idx])
                    max_idx = cursor;
            }
            {
                int mmdist = max_idx > min_idx ? max_idx - min_idx : min_idx - max_idx;
                if ((mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt >= nout - 2)) {
                    int ascending = (max_idx + 1) % nout == min_idx;
                    int i0 = ascending ? min_idx : max_idx;
                    int j = i0;
                    if (i0 > 0) {
                        int step;
                        int ok = 1;
                        for (step = 0; step < nout; step++) {
                            int curr = hull[j];
                            int next_j = j + 1 < nout ? j + 1 : 0;
                            int next_idx = hull[next_j];
                            scratch[step] = curr;
                            if (step < nout - 1 && (ascending != (curr < next_idx))) {
                                ok = 0;
                                break;
                            }
                            j = next_j;
                        }
                        if (ok)
                            memcpy(hull, scratch, (size_t)nout * sizeof(int));
                    }
                }
            }
        }
    }
    for (index = 0; index < nout; index++) {
        hull_cols[index] = cols[hull[index]];
        hull_rows[index] = rows[hull[index]];
    }
    free(order);
    free(sorted_c);
    free(sorted_r);
    free(stack);
    free(hull);
    free(scratch);
    return nout;
}

/* 最大直徑取面積最大的外輪廓凸包，同分留掃描較後的那條，對齊 OpenCV 5 清單的第一個最大。 */
int vizion_diameter_region(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* row1, double* column1, double* row2, double* column2, double* diameter)
{
    uint8_t* mask = 0;
    Contour contour;
    int* hull_c = 0;
    int* hull_r = 0;
    int hn;
    int index;
    double best = -1.0;
    int first_c;
    int first_r;
    int second_c;
    int second_r;
    if (!row1 || !column1 || !row2 || !column2 || !diameter)
        return -1;
    *row1 = 0.0;
    *column1 = 0.0;
    *row2 = 0.0;
    *column2 = 0.0;
    *diameter = 0.0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    if (largest_outer_simple(mask, width, height, &contour) != 0) {
        free(mask);
        return -1;
    }
    free(mask);
    if (contour.n <= 0) {
        contour_free(&contour);
        return 0;
    }
    hull_c = (int*)malloc((size_t)contour.n * sizeof(int));
    hull_r = (int*)malloc((size_t)contour.n * sizeof(int));
    if (!hull_c || !hull_r) {
        free(hull_c);
        free(hull_r);
        contour_free(&contour);
        return -1;
    }
    hn = opencv_hull(contour.cols, contour.rows, contour.n, hull_c, hull_r);
    contour_free(&contour);
    if (hn < 0) {
        free(hull_c);
        free(hull_r);
        return -1;
    }
    if (hn == 1) {
        *row1 = (double)hull_r[0];
        *column1 = (double)hull_c[0];
        *row2 = (double)hull_r[0];
        *column2 = (double)hull_c[0];
        *diameter = 0.0;
        free(hull_c);
        free(hull_r);
        return 0;
    }
    first_c = hull_c[0];
    first_r = hull_r[0];
    second_c = hull_c[0];
    second_r = hull_r[0];
    for (index = 0; index < hn; index++) {
        int other;
        for (other = index + 1; other < hn; other++) {
            double dist = hypot((double)hull_c[other] - (double)hull_c[index], (double)hull_r[other] - (double)hull_r[index]);
            if (dist > best) {
                best = dist;
                first_c = hull_c[index];
                first_r = hull_r[index];
                second_c = hull_c[other];
                second_r = hull_r[other];
            }
        }
    }
    *row1 = (double)first_r;
    *column1 = (double)first_c;
    *row2 = (double)second_r;
    *column2 = (double)second_c;
    *diameter = best < 0.0 ? 0.0 : best;
    free(hull_c);
    free(hull_r);
    return 0;
}

int vizion_feature_selftest(void)
{
    int rows[4] = {4, 5, 6, 7};
    int cols[4] = {4, 4, 4, 4};
    int lens[4] = {4, 4, 4, 4};
    double row, column, phi, len1, len2, radius;
    int found = 0;
    double feat[33];
    uint8_t gray[64];
    uint8_t mask[64];
    int hist[256];
    double rel[256];
    double hor[8];
    double vert[8];
    double low, high, span;
    int i;
    if (vizion_smallest_rectangle2(rows, cols, lens, 4, 20, 20, &row, &column, &phi, &len1, &len2, &found) != 0 || !found)
        return 1;
    if (fabs(row - 5.5) > 1e-5 || fabs(column - 5.5) > 1e-5 || fabs(len1 - 1.5) > 1e-5 || fabs(len2 - 1.5) > 1e-5)
        return 2;
    if (vizion_smallest_circle(rows, cols, lens, 4, 20, 20, &row, &column, &radius, &found) != 0 || !found)
        return 3;
    if (fabs(row - 5.5) > 1e-6 || fabs(column - 5.5) > 1e-6 || fabs(radius - 2.12142014503479) > 1e-7)
        return 4;
    if (vizion_region_features(rows, cols, lens, 4, 20, 20, feat) != 0 || fabs(feat[0] - 16.0) > 0.0)
        return 5;
    if (fabs(feat[1] - 5.5) > 1e-12 || fabs(feat[8] - 12.0) > 1e-9)
        return 6;
    {
        int hole_rows[22];
        int hole_cols[22];
        int hole_lens[22];
        int n = 0;
        int y;
        /* 外框 16×16、內洞 6×6。 */
        for (y = 2; y < 18; y++) {
            if (y >= 6 && y < 12) {
                hole_rows[n] = y;
                hole_cols[n] = 2;
                hole_lens[n] = 4;
                n++;
                hole_rows[n] = y;
                hole_cols[n] = 12;
                hole_lens[n] = 6;
                n++;
            } else {
                hole_rows[n] = y;
                hole_cols[n] = 2;
                hole_lens[n] = 16;
                n++;
            }
        }
        if (vizion_region_features(hole_rows, hole_cols, hole_lens, n, 20, 20, feat) != 0)
            return 14;
        if (fabs(feat[23] - 1.0) > 0.0 || fabs(feat[24] - 47.0) > 0.0 || fabs(feat[27] - 0.0) > 0.0)
            return 15;
    }
    for (i = 0; i < 64; i++) {
        gray[i] = (uint8_t)i;
        mask[i] = 255;
    }
    if (vizion_gray_features(gray, 8, 8, 0, 0, 0, 0, 2, &low) != 0 || fabs(low - 0.0) > 0.0)
        return 7;
    {
        int full_r[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int full_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int full_l[8] = {8, 8, 8, 8, 8, 8, 8, 8};
        if (vizion_gray_features(gray, 8, 8, full_r, full_c, full_l, 8, 0, &low) != 0 || low != 0.0)
            return 8;
        if (vizion_gray_features(gray, 8, 8, full_r, full_c, full_l, 8, 1, &high) != 0 || high != 63.0)
            return 9;
    }
    if (vizion_min_max_gray(gray, mask, 0, 8, 8, 0.0, &low, &high, &span) != 0 || low != 0.0 || high != 63.0 || span != 63.0)
        return 10;
    if (vizion_gray_histo(gray, mask, 0, 8, 8, hist, rel) != 0 || hist[0] != 1 || hist[63] != 1)
        return 11;
    if (vizion_gray_projections(gray, mask, 0, 8, 8, hor, vert) != 0 || fabs(hor[0] - 28.0) > 0.0)
        return 12;
    if (vizion_get_image_size(8, 8, &rows[0], &cols[0]) != 0 || rows[0] != 8)
        return 13;
    return 0;
}

/* 中心二次矩：M11 是行列交叉項，M20 是列散布（OpenCV mu02），M02 是行散布（OpenCV mu20）。空區域三個值都是 0。 */
int vizion_moments_region_2nd(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* m11, double* m20, double* m02)
{
    uint8_t* mask = 0;
    double mass, row, column, mu20, mu02, mu11;
    if (!m11 || !m20 || !m02)
        return -1;
    *m11 = 0.0;
    *m20 = 0.0;
    *m02 = 0.0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    mask_moments(mask, width, height, &mass, &row, &column, &mu20, &mu02, &mu11);
    *m11 = mu11;
    *m20 = mu02;
    *m02 = mu20;
    free(mask);
    return 0;
}

int vizion_feature_shape_selftest(void)
{
    int square_r[4] = {4, 5, 6, 7};
    int square_c[4] = {4, 4, 4, 4};
    int square_l[4] = {4, 4, 4, 4};
    int pixel_r[1] = {3};
    int pixel_c[1] = {4};
    int pixel_l[1] = {1};
    int line_r[1] = {2};
    int line_c[1] = {1};
    int line_l[1] = {7};
    int vert_r[16];
    int vert_c[16];
    int vert_l[16];
    double feat[33];
    double m11, m20, m02;
    int i;
    if (vizion_region_features(square_r, square_c, square_l, 4, 20, 20, feat) != 0)
        return 1;
    if (fabs(feat[6] - 1.0) > 1e-12 || fabs(feat[8] - 12.0) > 1e-9)
        return 2;
    if (vizion_region_features(0, 0, 0, 0, 20, 20, feat) != 0)
        return 3;
    if (feat[6] != 0.0 || feat[7] != 0.0 || feat[8] != 0.0 || feat[25] != 0.0)
        return 4;
    if (vizion_region_features(pixel_r, pixel_c, pixel_l, 1, 20, 20, feat) != 0)
        return 5;
    if (feat[6] != 0.0 || feat[8] != 0.0 || feat[10] != 0.0 || feat[14] != 0.0)
        return 6;
    if (vizion_region_features(line_r, line_c, line_l, 1, 10, 10, feat) != 0)
        return 7;
    if (fabs(feat[8] - 12.0) > 1e-9 || feat[9] != 0.0 || feat[10] != 0.0)
        return 8;
    if (vizion_moments_region_2nd(square_r, square_c, square_l, 4, 20, 20, &m11, &m20, &m02) != 0)
        return 9;
    if (fabs(m11) > 1e-12 || fabs(m20 - 20.0) > 1e-12 || fabs(m02 - 20.0) > 1e-12)
        return 10;
    if (vizion_moments_region_2nd(0, 0, 0, 0, 20, 20, &m11, &m20, &m02) != 0)
        return 11;
    if (m11 != 0.0 || m20 != 0.0 || m02 != 0.0)
        return 12;
    if (vizion_moments_region_2nd(pixel_r, pixel_c, pixel_l, 1, 20, 20, &m11, &m20, &m02) != 0)
        return 13;
    if (m11 != 0.0 || m20 != 0.0 || m02 != 0.0)
        return 14;
    for (i = 0; i < 16; i++) {
        vert_r[i] = 2 + i;
        vert_c[i] = 3;
        vert_l[i] = 1;
    }
    if (vizion_moments_region_2nd(vert_r, vert_c, vert_l, 16, 10, 20, &m11, &m20, &m02) != 0)
        return 15;
    if (fabs(m11) > 1e-12 || fabs(m20 - 340.0) > 1e-12 || fabs(m02) > 1e-12)
        return 16;
    if (vizion_moments_region_2nd(line_r, line_c, line_l, 1, 10, 10, &m11, &m20, &m02) != 0)
        return 17;
    if (fabs(m11) > 1e-12 || fabs(m20) > 1e-12 || fabs(m02 - 28.0) > 1e-12)
        return 18;
    return 0;
}
