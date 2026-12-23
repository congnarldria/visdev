#include "vizion_core.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 函數運算、區域距離與直線輪廓交點分支多，固定走純量。 */

static int funct_ready(const double* x, const double* y, int n)
{
    int index;
    if (!x || !y || n < 2)
        return -1;
    for (index = 1; index < n; index++) {
        if (!(x[index] > x[index - 1]))
            return -1;
    }
    return 0;
}

static double knot_slope(const double* x, const double* y, int index)
{
    return (y[index + 1] - y[index]) / (x[index + 1] - x[index]);
}

/* 節點導數：端點用單側斜率，中間用左右斜率平均。 */
static void knot_derivative(const double* x, const double* y, int n, double* out)
{
    int index;
    out[0] = knot_slope(x, y, 0);
    out[n - 1] = knot_slope(x, y, n - 2);
    for (index = 1; index < n - 1; index++)
        out[index] = 0.5 * (knot_slope(x, y, index - 1) + knot_slope(x, y, index));
}

/* 梯形積分。範圍外的呼叫由上層拒絕，這裡只累加落在區間內的線段。 */
int vizion_funct_integrate(const double* x, const double* y, int n, double x_min, double x_max, double* integral)
{
    int index;
    double total = 0.0;
    if (!integral || funct_ready(x, y, n) != 0)
        return -1;
    for (index = 0; index < n - 1; index++) {
        double left = x[index];
        double right = x[index + 1];
        double begin;
        double end;
        double span;
        double y_begin;
        double y_end;
        if (right <= x_min || left >= x_max)
            continue;
        begin = left > x_min ? left : x_min;
        end = right < x_max ? right : x_max;
        span = right - left;
        y_begin = y[index] + (y[index + 1] - y[index]) * (begin - left) / span;
        y_end = y[index] + (y[index + 1] - y[index]) * (end - left) / span;
        total += (y_begin + y_end) * 0.5 * (end - begin);
    }
    *integral = total;
    return 0;
}

/* 一階或二階導數，結果仍記在原來的節點上。second 非 0 時再導一次。 */
int vizion_funct_derivative(const double* x, const double* y, int n, int second, double* out_y)
{
    double* first;
    if (!out_y || funct_ready(x, y, n) != 0 || (second != 0 && second != 1))
        return -1;
    first = (double*)malloc((size_t)n * sizeof(double));
    if (!first)
        return -1;
    knot_derivative(x, y, n, first);
    if (second)
        knot_derivative(x, first, n, out_y);
    else
        memcpy(out_y, first, (size_t)n * sizeof(double));
    free(first);
    return 0;
}

/* 反函數：Y 嚴格單調時，把 Y 當新的 X、X 當新的 Y。遞減時反轉順序。 */
int vizion_funct_invert(const double* x, const double* y, int n, double* out_x, double* out_y)
{
    int index;
    int rising = 1;
    int falling = 1;
    if (!out_x || !out_y || funct_ready(x, y, n) != 0)
        return -1;
    for (index = 1; index < n; index++) {
        if (!(y[index] > y[index - 1]))
            rising = 0;
        if (!(y[index] < y[index - 1]))
            falling = 0;
    }
    if (!rising && !falling)
        return -3;
    for (index = 0; index < n; index++) {
        int source = rising ? index : n - 1 - index;
        out_x[index] = y[source];
        out_y[index] = x[source];
    }
    return 0;
}

/* 局部極值只看中間節點，必須嚴格低於或高於左右鄰居。 */
int vizion_funct_extrema(
    const double* x, const double* y, int n,
    double* min_x, double* max_x, int capacity, int* min_n, int* max_n)
{
    int index;
    int mins = 0;
    int maxs = 0;
    if (!min_n || !max_n || funct_ready(x, y, n) != 0 || capacity < 0)
        return -1;
    for (index = 1; index < n - 1; index++) {
        double value = y[index];
        double left = y[index - 1];
        double right = y[index + 1];
        if (value < left && value < right)
            mins++;
        else if (value > left && value > right)
            maxs++;
    }
    *min_n = mins;
    *max_n = maxs;
    if (mins > capacity || maxs > capacity)
        return -2;
    if ((mins > 0 && !min_x) || (maxs > 0 && !max_x))
        return -1;
    mins = 0;
    maxs = 0;
    for (index = 1; index < n - 1; index++) {
        double value = y[index];
        double left = y[index - 1];
        double right = y[index + 1];
        if (value < left && value < right)
            min_x[mins++] = x[index];
        else if (value > left && value > right)
            max_x[maxs++] = x[index];
    }
    return 0;
}

/* 絕對值函數。跨過 0 的線段補上零點，折線才不會把正負直接連起來。 */
int vizion_funct_abs(
    const double* x, const double* y, int n,
    double* out_x, double* out_y, int capacity, int* written)
{
    int index;
    int count = 1;
    if (!written || funct_ready(x, y, n) != 0 || capacity < 0)
        return -1;
    for (index = 0; index < n - 1; index++) {
        if (y[index] * y[index + 1] < 0.0)
            count++;
        count++;
    }
    *written = count;
    if (count > capacity)
        return -2;
    if (!out_x || !out_y)
        return -1;
    out_x[0] = x[0];
    out_y[0] = fabs(y[0]);
    count = 1;
    for (index = 0; index < n - 1; index++) {
        double left = y[index];
        double right = y[index + 1];
        if (left * right < 0.0) {
            double blend = -left / (right - left);
            out_x[count] = x[index] + blend * (x[index + 1] - x[index]);
            out_y[count] = 0.0;
            count++;
        }
        out_x[count] = x[index + 1];
        out_y[count] = fabs(right);
        count++;
    }
    return 0;
}

/* 合成函數：節點沿用內層 X，值是外層在內層 Y 上的取樣。 */
int vizion_funct_compose(
    const double* outer_x, const double* outer_y, int outer_n,
    const double* inner_x, const double* inner_y, int inner_n,
    int border, double* out_y)
{
    if (!out_y || funct_ready(inner_x, inner_y, inner_n) != 0)
        return -1;
    return vizion_funct_values(outer_x, outer_y, outer_n, inner_y, inner_n, border, out_y);
}

static int runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

static int fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    int area = 0;
    memset(mask, 0, (size_t)width * (size_t)height);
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
        for (step = 0; step < length; step++) {
            size_t at = (size_t)row * (size_t)width + (size_t)(start + step);
            if (!mask[at]) {
                mask[at] = 255;
                area++;
            }
        }
    }
    return area;
}

static float chamfer_take(const float* dist, int width, int height, int row, int column, float value, float step)
{
    float candidate;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return value;
    candidate = dist[(size_t)row * (size_t)width + column] + step;
    return candidate < value ? candidate : value;
}

/* 和 cv2.distanceTransform(..., DIST_L2, 5) 相同的 5×5 倒角距離。 */
static void chamfer_l2_5(float* dist, int width, int height)
{
    const float orthogonal = 1.0f;
    const float diagonal = 1.4f;
    const float knight = 2.1969f;
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            value = chamfer_take(dist, width, height, row, col - 1, value, orthogonal);
            value = chamfer_take(dist, width, height, row, col - 2, value, orthogonal + orthogonal);
            value = chamfer_take(dist, width, height, row - 1, col, value, orthogonal);
            value = chamfer_take(dist, width, height, row - 1, col - 1, value, diagonal);
            value = chamfer_take(dist, width, height, row - 1, col + 1, value, diagonal);
            value = chamfer_take(dist, width, height, row - 1, col - 2, value, knight);
            value = chamfer_take(dist, width, height, row - 1, col + 2, value, knight);
            value = chamfer_take(dist, width, height, row - 2, col - 1, value, knight);
            value = chamfer_take(dist, width, height, row - 2, col + 1, value, knight);
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            value = chamfer_take(dist, width, height, row, col + 1, value, orthogonal);
            value = chamfer_take(dist, width, height, row, col + 2, value, orthogonal + orthogonal);
            value = chamfer_take(dist, width, height, row + 1, col, value, orthogonal);
            value = chamfer_take(dist, width, height, row + 1, col + 1, value, diagonal);
            value = chamfer_take(dist, width, height, row + 1, col - 1, value, diagonal);
            value = chamfer_take(dist, width, height, row + 1, col + 2, value, knight);
            value = chamfer_take(dist, width, height, row + 1, col - 2, value, knight);
            value = chamfer_take(dist, width, height, row + 2, col + 1, value, knight);
            value = chamfer_take(dist, width, height, row + 2, col - 1, value, knight);
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

static const int chain_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int chain_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

static int chain_delta(int s, int step)
{
    int dir = s & 7;
    return chain_dx[dir] + chain_dy[dir] * step;
}

static int right_bound(int s, int s_end)
{
    return (unsigned)(s - 1) < (unsigned)s_end;
}

/* Suzuki 外框，只在方向改變時留點，對齊 OpenCV CHAIN_APPROX_SIMPLE。 */
static int fetch_simple(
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
        px += chain_dx[s];
        py += chain_dy[s];
        if (i4 == i0 && i3 == i1)
            break;
        i3 = i4;
        s = (s + 4) & 7;
    }
    return 0;
}

/* 收集全部外輪廓點，孔洞不列入。點序不影響後面的凸包距離。 */
static int collect_outer_points(const uint8_t* mask, int width, int height, int** cols, int** rows, int* count)
{
    int pad_w = width + 2;
    int pad_h = height + 2;
    int step = pad_w;
    signed char* img = 0;
    int* cols_buf = 0;
    int* rows_buf = 0;
    int cap = width * height * 2 + 16;
    int n = 0;
    int x;
    int y;
    int code = -1;
    if (pad_w < width || pad_h < height || cap < 16)
        return -1;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cols_buf = (int*)malloc((size_t)cap * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap * sizeof(int));
    if (!img || !cols_buf || !rows_buf)
        goto done;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (mask[(size_t)y * (size_t)width + x])
                img[(y + 1) * step + (x + 1)] = 1;
        }
    }
    {
        int last_y = 1;
        int last_x = 0;
        for (y = 1; y <= height; y++) {
            int prev = 0;
            x = 1;
            while (x <= width) {
                int found = n;
                int is_hole = 0;
                int p = img[y * step + x];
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
                code = fetch_simple(img, step, x, y, cols_buf, rows_buf, &found, cap);
                if (code != 0)
                    goto done;
                n = found;
                prev = img[y * step + x];
                x++;
            }
            last_y = y + 1;
            last_x = 0;
        }
    }
    *cols = cols_buf;
    *rows = rows_buf;
    *count = n;
    cols_buf = 0;
    rows_buf = 0;
    code = n > 0 ? 0 : -1;
done:
    free(img);
    free(cols_buf);
    free(rows_buf);
    return code;
}

static int point_less(int col_a, int row_a, int col_b, int row_b)
{
    if (col_a != col_b)
        return col_a < col_b;
    return row_a < row_b;
}

static long long cross_pt(int ax, int ay, int bx, int by, int cx, int cy)
{
    return (long long)(bx - ax) * (long long)(cy - ay) - (long long)(by - ay) * (long long)(cx - ax);
}

/* 單調鏈凸包。共線點不留，最遠距離只看頂點。 */
static int convex_hull(const int* cols, const int* rows, int count, int* hull_cols, int* hull_rows)
{
    int* order = (int*)malloc((size_t)count * sizeof(int));
    int* stack = (int*)malloc((size_t)(count * 2 + 1) * sizeof(int));
    int index;
    int top = 0;
    int lower;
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

static int region_hull(const uint8_t* mask, int width, int height, int** hull_cols, int** hull_rows, int* hull_n)
{
    int* cols = 0;
    int* rows = 0;
    int count = 0;
    int* out_cols;
    int* out_rows;
    int n;
    if (collect_outer_points(mask, width, height, &cols, &rows, &count) != 0)
        return -1;
    out_cols = (int*)malloc((size_t)count * sizeof(int));
    out_rows = (int*)malloc((size_t)count * sizeof(int));
    if (!out_cols || !out_rows) {
        free(cols);
        free(rows);
        free(out_cols);
        free(out_rows);
        return -1;
    }
    n = convex_hull(cols, rows, count, out_cols, out_rows);
    free(cols);
    free(rows);
    if (n < 1) {
        free(out_cols);
        free(out_rows);
        return -1;
    }
    *hull_cols = out_cols;
    *hull_rows = out_rows;
    *hull_n = n;
    return 0;
}

static void distance_field(const uint8_t* mask, int width, int height, float* dist)
{
    int pixels = width * height;
    int index;
    for (index = 0; index < pixels; index++)
        dist[index] = mask[index] ? 0.0f : FLT_MAX;
    chamfer_l2_5(dist, width, height);
}

/* 點到區域：最近距離用 5×5 倒角，最遠距離量到聯集外輪廓的凸包頂點。 */
int vizion_distance_pr(
    const int* rows, const int* columns, const int* lengths, int run_count,
    int width, int height, const int* query_rows, const int* query_cols, int query_n,
    double* distance_min, double* distance_max)
{
    uint8_t* mask = 0;
    float* dist = 0;
    int* hull_cols = 0;
    int* hull_rows = 0;
    int hull_n = 0;
    int index;
    int code = -1;
    if (!distance_min || !distance_max || !query_rows || !query_cols || query_n < 1 || width < 1 || height < 1)
        return -1;
    if (!runs_ok(rows, columns, lengths, run_count) || width > 2147483647 / height)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    dist = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    if (!mask || !dist)
        goto done;
    if (fill_mask(mask, width, height, rows, columns, lengths, run_count) <= 0)
        goto done;
    if (region_hull(mask, width, height, &hull_cols, &hull_rows, &hull_n) != 0)
        goto done;
    distance_field(mask, width, height, dist);
    for (index = 0; index < query_n; index++) {
        int row = query_rows[index];
        int col = query_cols[index];
        double best = 0.0;
        int vertex;
        if ((unsigned)row >= (unsigned)height || (unsigned)col >= (unsigned)width)
            goto done;
        distance_min[index] = (double)dist[(size_t)row * (size_t)width + col];
        for (vertex = 0; vertex < hull_n; vertex++) {
            double gap = hypot((double)hull_cols[vertex] - (double)col, (double)hull_rows[vertex] - (double)row);
            if (vertex == 0 || gap > best)
                best = gap;
        }
        distance_max[index] = best;
    }
    code = 0;
done:
    free(mask);
    free(dist);
    free(hull_cols);
    free(hull_rows);
    return code;
}

/* 兩個區域：最近距離是第一個區域像素到第二個區域的最小倒角距離，最遠距離量兩個凸包頂點。 */
int vizion_distance_rr(
    const int* rows1, const int* columns1, const int* lengths1, int run_count1,
    const int* rows2, const int* columns2, const int* lengths2, int run_count2,
    int width, int height, double* distance_min, double* distance_max)
{
    uint8_t* mask1 = 0;
    uint8_t* mask2 = 0;
    float* dist = 0;
    int* hull1_cols = 0;
    int* hull1_rows = 0;
    int* hull2_cols = 0;
    int* hull2_rows = 0;
    int hull1_n = 0;
    int hull2_n = 0;
    int index;
    int found = 0;
    float best_min = 0.0f;
    double best_max = 0.0;
    int code = -1;
    if (!distance_min || !distance_max || width < 1 || height < 1 || width > 2147483647 / height)
        return -1;
    if (!runs_ok(rows1, columns1, lengths1, run_count1) || !runs_ok(rows2, columns2, lengths2, run_count2))
        return -1;
    mask1 = (uint8_t*)malloc((size_t)width * (size_t)height);
    mask2 = (uint8_t*)malloc((size_t)width * (size_t)height);
    dist = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    if (!mask1 || !mask2 || !dist)
        goto done;
    if (fill_mask(mask1, width, height, rows1, columns1, lengths1, run_count1) <= 0)
        goto done;
    if (fill_mask(mask2, width, height, rows2, columns2, lengths2, run_count2) <= 0)
        goto done;
    if (region_hull(mask1, width, height, &hull1_cols, &hull1_rows, &hull1_n) != 0)
        goto done;
    if (region_hull(mask2, width, height, &hull2_cols, &hull2_rows, &hull2_n) != 0)
        goto done;
    distance_field(mask2, width, height, dist);
    for (index = 0; index < width * height; index++) {
        if (!mask1[index])
            continue;
        if (!found || dist[index] < best_min) {
            best_min = dist[index];
            found = 1;
        }
    }
    if (!found)
        goto done;
    for (index = 0; index < hull1_n; index++) {
        int other;
        for (other = 0; other < hull2_n; other++) {
            double gap = hypot((double)hull1_cols[index] - (double)hull2_cols[other], (double)hull1_rows[index] - (double)hull2_rows[other]);
            if ((index == 0 && other == 0) || gap > best_max)
                best_max = gap;
        }
    }
    *distance_min = (double)best_min;
    *distance_max = best_max;
    code = 0;
done:
    free(mask1);
    free(mask2);
    free(dist);
    free(hull1_cols);
    free(hull1_rows);
    free(hull2_cols);
    free(hull2_rows);
    return code;
}

static double round_even6(double value)
{
    double scaled = value * 1000000.0;
    double sign = scaled < 0.0 ? -1.0 : 1.0;
    double absolute = fabs(scaled);
    double base = floor(absolute);
    double diff = absolute - base;
    double whole = base;
    if (diff > 0.5)
        whole = base + 1.0;
    else if (diff == 0.5)
        whole = fmod(base, 2.0) == 0.0 ? base : base + 1.0;
    return sign * whole / 1000000.0;
}

/* 無限長直線與一條折線的交點。平行或重合不回傳；同一輪廓內依 6 位小數去重，並保留先出現的點。 */
int vizion_intersection_line_contour(
    const double* rows, const double* cols, int count,
    double row1, double column1, double row2, double column2,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    double line_row;
    double line_col;
    int index;
    int hits = 0;
    double* hit_rows = 0;
    double* hit_cols = 0;
    int code = -1;
    if (!written || count < 0 || capacity < 0)
        return -1;
    *written = 0;
    if (count > 0 && (!rows || !cols))
        return -1;
    if (hypot(row2 - row1, column2 - column1) < 1e-9)
        return -1;
    if (count < 2)
        return 0;
    line_row = row2 - row1;
    line_col = column2 - column1;
    hit_rows = (double*)malloc((size_t)(count - 1) * sizeof(double));
    hit_cols = (double*)malloc((size_t)(count - 1) * sizeof(double));
    if (!hit_rows || !hit_cols)
        goto done;
    for (index = 0; index < count - 1; index++) {
        double start_row = rows[index];
        double start_col = cols[index];
        double stop_row = rows[index + 1];
        double stop_col = cols[index + 1];
        double edge_row = stop_row - start_row;
        double edge_col = stop_col - start_col;
        double den = line_row * edge_col - line_col * edge_row;
        double origin_row;
        double origin_col;
        double along;
        double across;
        double hit_row;
        double hit_col;
        double key_row;
        double key_col;
        int seen = 0;
        int prior;
        if (!(fabs(den) > 1e-9))
            continue;
        origin_row = start_row - row1;
        origin_col = start_col - column1;
        along = (origin_row * edge_col - origin_col * edge_row) / den;
        across = (origin_row * line_col - origin_col * line_row) / den;
        if (!(across >= -1e-6 && across <= 1.0 + 1e-6))
            continue;
        hit_row = row1 + along * line_row;
        hit_col = column1 + along * line_col;
        key_row = round_even6(hit_row);
        key_col = round_even6(hit_col);
        for (prior = 0; prior < hits; prior++) {
            if (round_even6(hit_rows[prior]) == key_row && round_even6(hit_cols[prior]) == key_col) {
                seen = 1;
                break;
            }
        }
        if (seen)
            continue;
        hit_rows[hits] = hit_row;
        hit_cols[hits] = hit_col;
        hits++;
    }
    *written = hits;
    if (hits > capacity)
        return -2;
    if (hits > 0 && (!out_rows || !out_cols))
        return -1;
    for (index = 0; index < hits; index++) {
        out_rows[index] = hit_rows[index];
        out_cols[index] = hit_cols[index];
    }
    code = 0;
done:
    free(hit_rows);
    free(hit_cols);
    return code;
}

static int remember_hit(
    double hit_row, double hit_col,
    double* hit_rows, double* hit_cols, int* hits)
{
    double key_row = round_even6(hit_row);
    double key_col = round_even6(hit_col);
    int prior;
    for (prior = 0; prior < *hits; prior++) {
        if (round_even6(hit_rows[prior]) == key_row && round_even6(hit_cols[prior]) == key_col)
            return 0;
    }
    hit_rows[*hits] = hit_row;
    hit_cols[*hits] = hit_col;
    (*hits)++;
    return 0;
}

static int publish_hits(
    const double* hit_rows, const double* hit_cols, int hits,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    int index;
    *written = hits;
    if (hits > capacity)
        return -2;
    if (hits > 0 && (!out_rows || !out_cols))
        return -1;
    for (index = 0; index < hits; index++) {
        out_rows[index] = hit_rows[index];
        out_cols[index] = hit_cols[index];
    }
    return 0;
}

/* 線段與一條折線的交點。線段外的交點不算；平行或重合不回傳；同一輪廓依 6 位小數去重。 */
int vizion_intersection_segment_contour(
    const double* rows, const double* cols, int count,
    double row1, double column1, double row2, double column2,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    double line_row, line_col;
    int index, hits = 0, code = -1;
    double* hit_rows = 0;
    double* hit_cols = 0;
    if (!written || count < 0 || capacity < 0)
        return -1;
    *written = 0;
    if (count > 0 && (!rows || !cols))
        return -1;
    if (hypot(row2 - row1, column2 - column1) < 1e-9)
        return -1;
    if (count < 2)
        return 0;
    line_row = row2 - row1;
    line_col = column2 - column1;
    hit_rows = (double*)malloc((size_t)(count - 1) * sizeof(double));
    hit_cols = (double*)malloc((size_t)(count - 1) * sizeof(double));
    if (!hit_rows || !hit_cols)
        goto done;
    for (index = 0; index < count - 1; index++) {
        double start_row = rows[index];
        double start_col = cols[index];
        double edge_row = rows[index + 1] - start_row;
        double edge_col = cols[index + 1] - start_col;
        double den = line_row * edge_col - line_col * edge_row;
        double origin_row, origin_col, along, across;
        if (!(fabs(den) > 1e-9))
            continue;
        origin_row = start_row - row1;
        origin_col = start_col - column1;
        along = (origin_row * edge_col - origin_col * edge_row) / den;
        across = (origin_row * line_col - origin_col * line_row) / den;
        if (!(across >= -1e-6 && across <= 1.0 + 1e-6))
            continue;
        if (!(along >= -1e-6 && along <= 1.0 + 1e-6))
            continue;
        remember_hit(row1 + along * line_row, column1 + along * line_col, hit_rows, hit_cols, &hits);
    }
    code = publish_hits(hit_rows, hit_cols, hits, out_rows, out_cols, capacity, written);
done:
    free(hit_rows);
    free(hit_cols);
    return code;
}

/* 圓與一條折線的交點。先收各段的負根再收正根，相切或頂點重複的點依 6 位小數只留第一次。 */
int vizion_intersection_circle_contour(
    const double* rows, const double* cols, int count,
    double center_row, double center_col, double radius,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    int index, sign_index, hits = 0, code = -1;
    int slots;
    double* hit_rows = 0;
    double* hit_cols = 0;
    if (!written || count < 0 || capacity < 0 || !(radius >= 0.0))
        return -1;
    *written = 0;
    if (count > 0 && (!rows || !cols))
        return -1;
    if (count < 2)
        return 0;
    slots = (count - 1) * 2;
    hit_rows = (double*)malloc((size_t)slots * sizeof(double));
    hit_cols = (double*)malloc((size_t)slots * sizeof(double));
    if (!hit_rows || !hit_cols)
        goto done;
    for (sign_index = 0; sign_index < 2; sign_index++) {
        double sign = sign_index == 0 ? -1.0 : 1.0;
        for (index = 0; index < count - 1; index++) {
            double start_row = rows[index];
            double start_col = cols[index];
            double delta_row = rows[index + 1] - start_row;
            double delta_col = cols[index + 1] - start_col;
            double offset_row = start_row - center_row;
            double offset_col = start_col - center_col;
            double quad_a = delta_row * delta_row + delta_col * delta_col;
            double quad_b = 2.0 * (offset_row * delta_row + offset_col * delta_col);
            double quad_c = offset_row * offset_row + offset_col * offset_col - radius * radius;
            double disc, root, along;
            if (!(quad_a > 1e-12))
                continue;
            disc = quad_b * quad_b - 4.0 * quad_a * quad_c;
            if (!(disc >= -1e-8))
                continue;
            root = sqrt(disc > 0.0 ? disc : 0.0);
            along = (-quad_b + sign * root) / (2.0 * quad_a);
            if (!isfinite(along) || !(along >= -1e-6 && along <= 1.0 + 1e-6))
                continue;
            remember_hit(start_row + along * delta_row, start_col + along * delta_col, hit_rows, hit_cols, &hits);
        }
    }
    code = publish_hits(hit_rows, hit_cols, hits, out_rows, out_cols, capacity, written);
done:
    free(hit_rows);
    free(hit_cols);
    return code;
}

/* 輪廓點到橢圓的徑向距離，回傳最大值。中心點取兩軸較短的半徑。 */
int vizion_dist_ellipse_contour(
    const double* rows, const double* cols, int count,
    double center_row, double center_col, double phi, double radius1, double radius2,
    double* distance)
{
    double cosine, sine, best = 0.0;
    int index;
    if (!rows || !cols || !distance || count < 1 || !(radius1 > 0.0) || !(radius2 > 0.0))
        return -1;
    cosine = cos(phi);
    sine = sin(phi);
    for (index = 0; index < count; index++) {
        double delta_col = cols[index] - center_col;
        double delta_row = rows[index] - center_row;
        double local_a = cosine * delta_col + sine * delta_row;
        double local_b = -sine * delta_col + cosine * delta_row;
        double unit_a = local_a / radius1;
        double unit_b = local_b / radius2;
        double norm = hypot(unit_a, unit_b);
        double gap;
        if (norm <= 1e-12) {
            gap = radius1 < radius2 ? radius1 : radius2;
        } else {
            double scale = 1.0 / norm;
            double on_a = unit_a * scale * radius1;
            double on_b = unit_b * scale * radius2;
            gap = hypot(local_a - on_a, local_b - on_b);
        }
        if (index == 0 || gap > best)
            best = gap;
    }
    *distance = best;
    return 0;
}

/* 輪廓點到旋轉矩形邊界的距離，回傳最大值。內部是到最近邊，外部是到矩形的歐氏距離。 */
int vizion_dist_rectangle2_contour(
    const double* rows, const double* cols, int count,
    double center_row, double center_col, double phi, double length1, double length2,
    double* distance)
{
    double cosine, sine, best = 0.0;
    int index;
    if (!rows || !cols || !distance || count < 1 || !(length1 > 0.0) || !(length2 > 0.0))
        return -1;
    cosine = cos(phi);
    sine = sin(phi);
    for (index = 0; index < count; index++) {
        double delta_col = cols[index] - center_col;
        double delta_row = rows[index] - center_row;
        double along = fabs(delta_col * cosine + delta_row * sine);
        double side = fabs(-delta_col * sine + delta_row * cosine);
        double outside_along = along - length1 > 0.0 ? along - length1 : 0.0;
        double outside_side = side - length2 > 0.0 ? side - length2 : 0.0;
        double gap;
        if (outside_along == 0.0 && outside_side == 0.0) {
            double inside_along = length1 - along;
            double inside_side = length2 - side;
            gap = inside_along < inside_side ? inside_along : inside_side;
        } else {
            gap = hypot(outside_along, outside_side);
        }
        if (index == 0 || gap > best)
            best = gap;
    }
    *distance = best;
    return 0;
}
