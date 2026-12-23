#include "vizion_core.h"
#include "contour_xld_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 77 批：XLD 外接框與圓、箭頭、輪廓距離、畫輪廓、投影、骨架輪廓與 Hessian 脊線。
   幾何與脊線都走純量，對齊 Python 參考的逐點次序與 float32 脊線欄位。
   x86 由 CMake 加上 -msse2 -mfpmath=sse。 */

#define RIDGE_EPS 1.0e-4f

extern int vizion_ccl_bolelli(const uint8_t* mask, int width, int height, int connectivity, int32_t* labels, int* count);

typedef struct {
    double* cols;
    double* rows;
    int* lens;
    int point_cap;
    int chain_cap;
    int points;
    int chains;
    int count_only;
} ridge_sink;

static int ridge_bankers(double value)
{
    double base;
    double frac;
    int whole;
    if (!isfinite(value))
        return 0;
    base = floor(value);
    frac = value - base;
    whole = (int)base;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

/* 銀行家捨入，給邊緣與脊線共用。 */
int vizion_xld_bankers(double value)
{
    return ridge_bankers(value);
}

static int ridge_reflect101(int position, int length)
{
    if (length <= 1)
        return 0;
    while (position < 0 || position >= length) {
        if (position < 0)
            position = -position;
        if (position >= length)
            position = 2 * length - 2 - position;
    }
    return position;
}

static int ridge_replicate(int position, int length)
{
    if (position < 0)
        return 0;
    if (position >= length)
        return length - 1;
    return position;
}

static void ridge_sink_begin(ridge_sink* sink, double* cols, double* rows, int* lens, int point_cap, int chain_cap)
{
    sink->cols = cols;
    sink->rows = rows;
    sink->lens = lens;
    sink->point_cap = point_cap;
    sink->chain_cap = chain_cap;
    sink->points = 0;
    sink->chains = 0;
    sink->count_only = cols == 0 || rows == 0 || lens == 0;
}

static int ridge_sink_add(ridge_sink* sink, const double* cols, const double* rows, int count)
{
    int i;
    if (count < 1)
        return 0;
    if (!sink->count_only) {
        if (sink->chains >= sink->chain_cap || sink->points + count > sink->point_cap)
            return -1;
        for (i = 0; i < count; i++) {
            sink->cols[sink->points + i] = cols[i];
            sink->rows[sink->points + i] = rows[i];
        }
        sink->lens[sink->chains] = count;
    }
    sink->points += count;
    sink->chains += 1;
    return 0;
}

static int ridge_sink_finish(const ridge_sink* sink, int* point_count, int* chain_count)
{
    if (!point_count || !chain_count)
        return -1;
    *point_count = sink->points;
    *chain_count = sink->chains;
    return 0;
}

static int ridge_chains_ok(const double* cols, const double* rows, const int* chain_len, int chain_count, int* points)
{
    int chain;
    int total = 0;
    if (!chain_len || chain_count < 0)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        if (chain_len[chain] < 0)
            return -1;
        total += chain_len[chain];
    }
    if (total > 0 && (!cols || !rows))
        return -1;
    *points = total;
    return 0;
}

/* 每條輪廓的正外包矩形。空輪廓回 -2。 */
int vizion_smallest_rectangle1_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* row1, double* col1, double* row2, double* col2)
{
    int at = 0;
    int chain;
    int points = 0;
    if (ridge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (chain_count < 1)
        return -2;
    if (chain_count > 0 && (!row1 || !col1 || !row2 || !col2))
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int i;
        double min_r;
        double min_c;
        double max_r;
        double max_c;
        if (n < 1)
            return -2;
        min_c = max_c = cols[at];
        min_r = max_r = rows[at];
        for (i = 1; i < n; i++) {
            double col = cols[at + i];
            double row = rows[at + i];
            if (col < min_c)
                min_c = col;
            if (col > max_c)
                max_c = col;
            if (row < min_r)
                min_r = row;
            if (row > max_r)
                max_r = row;
        }
        row1[chain] = min_r;
        col1[chain] = min_c;
        row2[chain] = max_r;
        col2[chain] = max_c;
        at += n;
    }
    return 0;
}

static float ridge_norm2(float dx, float dy)
{
    return sqrtf(dx * dx + dy * dy);
}

/* OpenCV findCircle3pts 的 float32 路徑。 */
static void ridge_circle3(float x0, float y0, float x1, float y1, float x2, float y2, float* cx, float* cy, float* radius)
{
    float v1x = x1 - x0;
    float v1y = y1 - y0;
    float v2x = x2 - x0;
    float v2y = y2 - y0;
    float mid1x = (x0 + x1) / 2.0f;
    float mid1y = (y0 + y1) / 2.0f;
    float mid2x = (x0 + x2) / 2.0f;
    float mid2y = (y0 + y2) / 2.0f;
    float c1 = mid1x * v1x + mid1y * v1y;
    float c2 = mid2x * v2x + mid2y * v2y;
    float det = v1x * v2y - v1y * v2x;
    float ux;
    float uy;
    if (fabsf(det) <= RIDGE_EPS)
        return;
    ux = (c1 * v2y - c2 * v1y) / det;
    uy = (v1x * c2 - v2x * c1) / det;
    *cx = ux;
    *cy = uy;
    ux -= x0;
    uy -= y0;
    *radius = sqrtf(ux * ux + uy * uy) + RIDGE_EPS;
}

static void ridge_third(const float* xs, const float* ys, int i, int j, float* cx, float* cy, float* radius)
{
    int k;
    *cx = (xs[j] + xs[i]) / 2.0f;
    *cy = (ys[j] + ys[i]) / 2.0f;
    *radius = ridge_norm2(xs[j] - xs[i], ys[j] - ys[i]) / 2.0f + RIDGE_EPS;
    for (k = 0; k < j; k++) {
        float dx = *cx - xs[k];
        float dy = *cy - ys[k];
        if (ridge_norm2(dx, dy) < *radius)
            continue;
        ridge_circle3(xs[i], ys[i], xs[j], ys[j], xs[k], ys[k], cx, cy, radius);
    }
}

static uint32_t ridge_bits(float value)
{
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = value;
    return bits.u;
}

/* OpenCV RNG：state = low32 * 4164903690 + high32。 */
static unsigned ridge_rng_next(uint64_t* state)
{
    *state = (uint64_t)(unsigned)(*state) * 4164903690U + (unsigned)(*state >> 32);
    return (unsigned)(*state);
}

/* 點數大於 10 時，依 OpenCV 5 的種子打亂，再做 Welzl。 */
static void ridge_shuffle(float* xs, float* ys, int count)
{
    uint64_t state;
    uint32_t seed;
    int i;
    if (count <= 10)
        return;
    seed = (uint32_t)count ^ ridge_bits(xs[0]) ^ (ridge_bits(ys[0]) << 8) ^ (ridge_bits(xs[count - 1]) << 16) ^ (ridge_bits(ys[count - 1]) << 24);
    state = seed ? (uint64_t)seed : 0xffffffffULL;
    for (i = 1; i < count; i++) {
        int j = (int)(ridge_rng_next(&state) % (unsigned)(i + 1));
        float tx = xs[i];
        float ty = ys[i];
        xs[i] = xs[j];
        ys[i] = ys[j];
        xs[j] = tx;
        ys[j] = ty;
    }
}

static void ridge_second(const float* xs, const float* ys, int i, float* cx, float* cy, float* radius)
{
    int j;
    *cx = (xs[0] + xs[i]) / 2.0f;
    *cy = (ys[0] + ys[i]) / 2.0f;
    *radius = ridge_norm2(xs[0] - xs[i], ys[0] - ys[i]) / 2.0f + RIDGE_EPS;
    for (j = 1; j < i; j++) {
        float dx = *cx - xs[j];
        float dy = *cy - ys[j];
        if (ridge_norm2(dx, dy) < *radius)
            continue;
        ridge_third(xs, ys, i, j, cx, cy, radius);
    }
}

/* 點先收成 float32，再走 OpenCV minEnclosingCircle。空輪廓回 -2。 */
int vizion_smallest_circle_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_rows, double* out_cols, double* radii)
{
    int at = 0;
    int chain;
    int points = 0;
    if (ridge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (chain_count < 1)
        return -2;
    if (!out_rows || !out_cols || !radii)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        float* xs;
        float* ys;
        float cx;
        float cy;
        float radius;
        int i;
        if (n < 1)
            return -2;
        xs = (float*)malloc((size_t)n * sizeof(float));
        ys = (float*)malloc((size_t)n * sizeof(float));
        if (!xs || !ys) {
            free(xs);
            free(ys);
            return -1;
        }
        for (i = 0; i < n; i++) {
            xs[i] = (float)cols[at + i];
            ys[i] = (float)rows[at + i];
        }
        if (n == 1) {
            cx = xs[0];
            cy = ys[0];
            radius = RIDGE_EPS;
        } else {
            ridge_shuffle(xs, ys, n);
            cx = (xs[0] + xs[1]) / 2.0f;
            cy = (ys[0] + ys[1]) / 2.0f;
            radius = ridge_norm2(xs[0] - xs[1], ys[0] - ys[1]) / 2.0f + RIDGE_EPS;
            for (i = 2; i < n; i++) {
                float dx = xs[i] - cx;
                float dy = ys[i] - cy;
                if (ridge_norm2(dx, dy) < radius)
                    continue;
                ridge_second(xs, ys, i, &cx, &cy, &radius);
            }
        }
        out_cols[chain] = (double)cx;
        out_rows[chain] = (double)cy;
        radii[chain] = (double)radius;
        free(xs);
        free(ys);
        at += n;
    }
    return 0;
}

/* 箭身加上左右兩翼。兩點重合回 -2。輸出固定 3 條、每條 2 點。 */
int vizion_gen_arrow_contour_xld(
    double row1, double col1, double row2, double col2, double head_length, double head_width,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    double dx = col2 - col1;
    double dy = row2 - row1;
    double length = hypot(dx, dy);
    double dir_c;
    double dir_r;
    double nor_c;
    double nor_r;
    double head;
    double half;
    double base_c;
    double base_r;
    double cols[6];
    double rows[6];
    int i;
    if (!point_count || !chain_count_out)
        return -1;
    if (length < 1e-6)
        return -2;
    dir_c = dx / length;
    dir_r = dy / length;
    nor_c = -dir_r;
    nor_r = dir_c;
    head = head_length;
    if (head < 0.0)
        head = 0.0;
    if (head > length)
        head = length;
    half = head_width;
    if (half < 0.0)
        half = 0.0;
    half *= 0.5;
    base_c = col2 - dir_c * head;
    base_r = row2 - dir_r * head;
    cols[0] = col1;
    rows[0] = row1;
    cols[1] = col2;
    rows[1] = row2;
    cols[2] = base_c + nor_c * half;
    rows[2] = base_r + nor_r * half;
    cols[3] = col2;
    rows[3] = row2;
    cols[4] = base_c - nor_c * half;
    rows[4] = base_r - nor_r * half;
    cols[5] = col2;
    rows[5] = row2;
    *point_count = 6;
    *chain_count_out = 3;
    if (!out_cols || !out_rows || !out_chain_len)
        return 0;
    if (point_capacity < 6 || chain_capacity < 3)
        return -1;
    for (i = 0; i < 6; i++) {
        out_cols[i] = cols[i];
        out_rows[i] = rows[i];
    }
    out_chain_len[0] = 2;
    out_chain_len[1] = 2;
    out_chain_len[2] = 2;
    return 0;
}

static double ridge_point_segment_min(const double* pc, const double* pr, int np, const double* cc, const double* cr, int nc)
{
    double best = 1e300;
    int i;
    int s;
    if (nc < 2) {
        for (i = 0; i < np; i++) {
            double d = hypot(pc[i] - cc[0], pr[i] - cr[0]);
            if (d < best)
                best = d;
        }
        return best;
    }
    for (i = 0; i < np; i++) {
        for (s = 0; s + 1 < nc; s++) {
            double ec = cc[s + 1] - cc[s];
            double er = cr[s + 1] - cr[s];
            double length2 = ec * ec + er * er;
            double scale;
            double qc;
            double qr;
            double d;
            if (length2 < 1e-12)
                length2 = 1e-12;
            scale = ((pc[i] - cc[s]) * ec + (pr[i] - cr[s]) * er) / length2;
            if (scale < 0.0)
                scale = 0.0;
            if (scale > 1.0)
                scale = 1.0;
            qc = cc[s] + scale * ec;
            qr = cr[s] + scale * er;
            d = hypot(pc[i] - qc, pr[i] - qr);
            if (d < best)
                best = d;
        }
    }
    return best;
}

/* 多條輪廓先接成一條再量。mode 0 是 point_to_point，1 是 point_to_segment。空輪廓回 -2。 */
int vizion_distance_cc(
    const double* cols1, const double* rows1, const int* len1, int count1,
    const double* cols2, const double* rows2, const int* len2, int count2,
    int mode, double* distance_min, double* distance_max)
{
    int n1 = 0;
    int n2 = 0;
    int i;
    int j;
    double nearest = 1e300;
    double farthest = 0.0;
    if (ridge_chains_ok(cols1, rows1, len1, count1, &n1) != 0 || ridge_chains_ok(cols2, rows2, len2, count2, &n2) != 0)
        return -1;
    if ((mode != 0 && mode != 1) || !distance_min || !distance_max)
        return -1;
    if (count1 < 1 || count2 < 1 || n1 < 1 || n2 < 1)
        return -2;
    for (i = 0; i < count1; i++) {
        if (len1[i] < 1)
            return -2;
    }
    for (i = 0; i < count2; i++) {
        if (len2[i] < 1)
            return -2;
    }
    for (i = 0; i < n1; i++) {
        for (j = 0; j < n2; j++) {
            double d = hypot(cols1[i] - cols2[j], rows1[i] - rows2[j]);
            if (d > farthest)
                farthest = d;
            if (mode == 0 && d < nearest)
                nearest = d;
        }
    }
    if (mode == 1) {
        double a = ridge_point_segment_min(cols1, rows1, n1, cols2, rows2, n2);
        double b = ridge_point_segment_min(cols2, rows2, n2, cols1, rows1, n1);
        nearest = a < b ? a : b;
    }
    *distance_min = nearest;
    *distance_max = farthest;
    return 0;
}

static int ridge_clip_line(int width, int height, int* x1, int* y1, int* x2, int* y2)
{
    int64_t right = width - 1;
    int64_t bottom = height - 1;
    int64_t ax = *x1, ay = *y1, bx = *x2, by = *y2;
    int c1, c2;
    if (width <= 0 || height <= 0)
        return 0;
    c1 = (ax < 0) + (ax > right) * 2 + (ay < 0) * 4 + (ay > bottom) * 8;
    c2 = (bx < 0) + (bx > right) * 2 + (by < 0) * 4 + (by > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        int64_t a;
        if (c1 & 12) {
            a = c1 < 8 ? 0 : bottom;
            ax += (int64_t)((double)(a - ay) * (double)(bx - ax) / (double)(by - ay));
            ay = a;
            c1 = (ax < 0) + (ax > right) * 2;
        }
        if (c2 & 12) {
            a = c2 < 8 ? 0 : bottom;
            bx += (int64_t)((double)(a - by) * (double)(bx - ax) / (double)(by - ay));
            by = a;
            c2 = (bx < 0) + (bx > right) * 2;
        }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) {
                a = c1 == 1 ? 0 : right;
                ay += (int64_t)((double)(a - ax) * (double)(by - ay) / (double)(bx - ax));
                ax = a;
            }
            if (c2) {
                a = c2 == 1 ? 0 : right;
                by += (int64_t)((double)(a - bx) * (double)(by - ay) / (double)(bx - ax));
                bx = a;
            }
        }
    }
    *x1 = (int)ax;
    *y1 = (int)ay;
    *x2 = (int)bx;
    *y2 = (int)by;
    c1 = (ax < 0) + (ax > right) * 2 + (ay < 0) * 4 + (ay > bottom) * 8;
    c2 = (bx < 0) + (bx > right) * 2 + (by < 0) * 4 + (by > bottom) * 8;
    return (c1 | c2) == 0;
}

/* 八連通線段，走向對齊 OpenCV LINE_8。 */
static void ridge_draw_line(uint8_t* image, int width, int height, int channels, int x1, int y1, int x2, int y2, const uint8_t* color)
{
    int dx, dy, delta_x = 1, delta_y = 1, vert, err, plus_delta, minus_delta, plus_step, minus_step, plus_shift, minus_shift, count, i;
    int x = x1, y = y1;
    int ch;
    if ((unsigned)x1 >= (unsigned)width || (unsigned)x2 >= (unsigned)width || (unsigned)y1 >= (unsigned)height || (unsigned)y2 >= (unsigned)height) {
        if (!ridge_clip_line(width, height, &x1, &y1, &x2, &y2))
            return;
        x = x1;
        y = y1;
    }
    dx = x2 - x1;
    dy = y2 - y1;
    if (dx < 0) {
        dx = -dx;
        dy = -dy;
        x = x2;
        y = y2;
    }
    if (dy < 0) {
        dy = -dy;
        delta_y = -1;
    }
    vert = dy > dx;
    if (vert) {
        int tmp = dx;
        dx = dy;
        dy = tmp;
        tmp = delta_x;
        delta_x = delta_y;
        delta_y = tmp;
    }
    err = dx - (dy + dy);
    plus_delta = dx + dx;
    minus_delta = -(dy + dy);
    minus_shift = delta_x;
    plus_shift = 0;
    minus_step = 0;
    plus_step = delta_y;
    count = dx + 1;
    if (vert) {
        int tmp = plus_step;
        plus_step = plus_shift;
        plus_shift = tmp;
        tmp = minus_step;
        minus_step = minus_shift;
        minus_shift = tmp;
    }
    for (i = 0; i < count; i++) {
        if ((unsigned)x < (unsigned)width && (unsigned)y < (unsigned)height) {
            uint8_t* pixel = image + ((size_t)y * (size_t)width + (size_t)x) * (size_t)channels;
            for (ch = 0; ch < channels; ch++)
                pixel[ch] = color[ch];
        }
        {
            int mask_step = err < 0 ? -1 : 0;
            err += minus_delta + (plus_delta & mask_step);
            x += minus_shift + (plus_shift & mask_step);
            y += minus_step + (plus_step & mask_step);
        }
    }
}

/* 把輪廓以線寬 1 畫進影像。點先銀行家捨入。少於兩點的輪廓跳過。 */
int vizion_paint_xld(
    uint8_t* image, int width, int height, int channels,
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    const uint8_t* color, int color_count)
{
    int at = 0;
    int chain;
    int points = 0;
    uint8_t paint[4];
    int ch;
    if (!image || width < 1 || height < 1 || channels < 1 || channels > 4 || !color)
        return -1;
    if (ridge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (channels == 1) {
        if (color_count != 1)
            return -1;
        paint[0] = color[0];
    } else if (color_count == 1) {
        for (ch = 0; ch < channels; ch++)
            paint[ch] = color[0];
    } else if (color_count == 3 && channels >= 3) {
        paint[0] = color[2];
        paint[1] = color[1];
        paint[2] = color[0];
        if (channels == 4)
            paint[3] = 255;
    } else {
        return -1;
    }
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int i;
        int x0;
        int y0;
        if (n < 2) {
            at += n;
            continue;
        }
        x0 = ridge_bankers(cols[at]);
        y0 = ridge_bankers(rows[at]);
        for (i = 1; i < n; i++) {
            int x1 = ridge_bankers(cols[at + i]);
            int y1 = ridge_bankers(rows[at + i]);
            ridge_draw_line(image, width, height, channels, x0, y0, x1, y1, paint);
            x0 = x1;
            y0 = y1;
        }
        at += n;
    }
    return 0;
}

/* 投影矩陣轉換輪廓。6 個數補成仿射。權重接近 0 回 -3。沒有可轉換輪廓回 -2。 */
int vizion_projective_trans_contour_xld(
    const double* matrix, int matrix_count,
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    ridge_sink sink;
    int at = 0;
    int chain;
    int points = 0;
    int kept = 0;
    if (!matrix || ridge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0 || !point_count || !chain_count_out)
        return -1;
    if (matrix_count != 6 && matrix_count != 9)
        return -1;
    ridge_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double* oc;
        double* orow;
        int code;
        if (n < 2) {
            at += n;
            continue;
        }
        oc = (double*)malloc((size_t)n * sizeof(double));
        orow = (double*)malloc((size_t)n * sizeof(double));
        if (!oc || !orow) {
            free(oc);
            free(orow);
            return -1;
        }
        code = vizion_projective_trans_pixel(matrix, matrix_count, rows + at, n, cols + at, n, orow, oc);
        if (code < 0) {
            free(oc);
            free(orow);
            return code == -2 ? -3 : -1;
        }
        if (ridge_sink_add(&sink, oc, orow, n) != 0) {
            free(oc);
            free(orow);
            return -1;
        }
        free(oc);
        free(orow);
        kept++;
        at += n;
    }
    if (kept == 0)
        return -2;
    return ridge_sink_finish(&sink, point_count, chain_count_out);
}

static const int ridge_chain_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int ridge_chain_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

static int ridge_delta(int s, int step)
{
    int dir = s & 7;
    return ridge_chain_dx[dir] + ridge_chain_dy[dir] * step;
}

/* Suzuki 邊界追蹤。hole 非 0 時從方向 0 起追。座標已扣掉 1 像素邊框。 */
static int ridge_fetch(signed char* img, int step, int x, int y, int hole, int* out_cols, int* out_rows, int* count, int capacity)
{
    signed char* i0 = img + y * step + x;
    signed char* i1;
    signed char* i3;
    signed char* i4 = 0;
    int s_end = hole ? 0 : 4;
    int s = s_end;
    int px = x;
    int py = y;
    int guard = 0;
    int limit = step * 8 + 16;
    do {
        s = (s - 1) & 7;
        i1 = i0 + ridge_delta(s, step);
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
            i4 = i3 + ridge_delta(s, step);
            if (*i4 != 0)
                break;
        }
        s &= 7;
        if ((unsigned)(s - 1) < (unsigned)s_end)
            *i3 = (signed char)(2 | -128);
        else if (*i3 == 1)
            *i3 = 2;
        if (*count >= capacity)
            return -2;
        out_cols[*count] = px - 1;
        out_rows[*count] = py - 1;
        (*count)++;
        px += ridge_chain_dx[s];
        py += ridge_chain_dy[s];
        if (i4 == i0 && i3 == i1)
            break;
        i3 = i4;
        s = (s + 4) & 7;
    }
    return 0;
}

/* RETR_LIST、CHAIN_APPROX_NONE。輸出順序與這份 OpenCV 的清單相反於掃描順序。 */
static int ridge_find_contours(const uint8_t* mask, int width, int height, ridge_sink* sink)
{
    signed char* img;
    int pad_w = width + 2;
    int pad_h = height + 2;
    int step = pad_w;
    int* cols_buf;
    int* rows_buf;
    double* dc;
    double* dr;
    int cap;
    int y;
    int x;
    int prev;
    int last_x;
    int last_y;
    int found = 0;
    int i;
    int code = 0;
    typedef struct {
        int* cols;
        int* rows;
        int n;
    } ridge_contour;
    ridge_contour* list = 0;
    int list_n = 0;
    int list_cap = 0;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cap = width * height * 4 + 16;
    cols_buf = (int*)malloc((size_t)cap * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap * sizeof(int));
    dc = (double*)malloc((size_t)cap * sizeof(double));
    dr = (double*)malloc((size_t)cap * sizeof(double));
    if (!img || !cols_buf || !rows_buf || !dc || !dr) {
        free(img);
        free(cols_buf);
        free(rows_buf);
        free(dc);
        free(dr);
        return -1;
    }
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
            last_y = y;
            last_x = x;
            code = ridge_fetch(img, step, x - is_hole, y, is_hole, cols_buf, rows_buf, &n, cap);
            if (code != 0)
                goto done;
            if (list_n >= list_cap) {
                int next = list_cap ? list_cap * 2 : 8;
                ridge_contour* grown = (ridge_contour*)realloc(list, (size_t)next * sizeof(ridge_contour));
                if (!grown) {
                    code = -1;
                    goto done;
                }
                list = grown;
                list_cap = next;
            }
            list[list_n].cols = (int*)malloc((size_t)n * sizeof(int));
            list[list_n].rows = (int*)malloc((size_t)n * sizeof(int));
            if (!list[list_n].cols || !list[list_n].rows) {
                free(list[list_n].cols);
                free(list[list_n].rows);
                code = -1;
                goto done;
            }
            memcpy(list[list_n].cols, cols_buf, (size_t)n * sizeof(int));
            memcpy(list[list_n].rows, rows_buf, (size_t)n * sizeof(int));
            list[list_n].n = n;
            list_n++;
            found++;
            prev = img[y * step + x];
            x++;
        }
        last_y = y + 1;
        last_x = 0;
    }
    for (i = list_n - 1; i >= 0; i--) {
        int k;
        if (list[i].n < 2)
            continue;
        for (k = 0; k < list[i].n; k++) {
            dc[k] = (double)list[i].cols[k];
            dr[k] = (double)list[i].rows[k];
        }
        if (ridge_sink_add(sink, dc, dr, list[i].n) != 0) {
            code = -1;
            goto done;
        }
    }
    (void)found;
    (void)last_x;
    (void)last_y;
done:
    for (i = 0; i < list_n; i++) {
        free(list[i].cols);
        free(list[i].rows);
    }
    free(list);
    free(img);
    free(cols_buf);
    free(rows_buf);
    free(dc);
    free(dr);
    return code;
}

static int ridge_mask_to_runs(const uint8_t* mask, int width, int height, int** rows, int** cols, int** lens, int* count)
{
    int y;
    int x;
    int n = 0;
    int cap = 16;
    int* rr = (int*)malloc((size_t)cap * sizeof(int));
    int* cc = (int*)malloc((size_t)cap * sizeof(int));
    int* ll = (int*)malloc((size_t)cap * sizeof(int));
    if (!rr || !cc || !ll) {
        free(rr);
        free(cc);
        free(ll);
        return -1;
    }
    for (y = 0; y < height; y++) {
        x = 0;
        while (x < width) {
            int start;
            while (x < width && !mask[y * width + x])
                x++;
            start = x;
            while (x < width && mask[y * width + x])
                x++;
            if (x > start) {
                if (n >= cap) {
                    int next = cap * 2;
                    int* a = (int*)realloc(rr, (size_t)next * sizeof(int));
                    int* b = (int*)realloc(cc, (size_t)next * sizeof(int));
                    int* c = (int*)realloc(ll, (size_t)next * sizeof(int));
                    if (!a || !b || !c) {
                        free(a ? a : rr);
                        free(b ? b : cc);
                        free(c ? c : ll);
                        return -1;
                    }
                    rr = a;
                    cc = b;
                    ll = c;
                    cap = next;
                }
                rr[n] = y;
                cc[n] = start;
                ll[n] = x - start;
                n++;
            }
        }
    }
    *rows = rr;
    *cols = cc;
    *lens = ll;
    *count = n;
    return 0;
}

/* 先做形態學骨架，再用 RETR_LIST 收成輪廓。沒有可連成線的點回 -2。 */
int vizion_gen_contours_skeleton_xld(
    const uint8_t* mask, int width, int height,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    int* rows = 0;
    int* cols = 0;
    int* lens = 0;
    int runs = 0;
    int* out_r = 0;
    int* out_c = 0;
    int* out_l = 0;
    int written = 0;
    uint8_t* skel;
    ridge_sink sink;
    int code;
    int i;
    if (!mask || width < 1 || height < 1 || !point_count || !chain_count_out)
        return -1;
    if (ridge_mask_to_runs(mask, width, height, &rows, &cols, &lens, &runs) != 0)
        return -1;
    if (runs == 0) {
        free(rows);
        free(cols);
        free(lens);
        return -2;
    }
    code = vizion_region_skeleton(rows, cols, lens, runs, width, height, 0, 0, 0, 0, &written);
    if (code != 0) {
        free(rows);
        free(cols);
        free(lens);
        return -1;
    }
    out_r = (int*)malloc((size_t)(written > 0 ? written : 1) * sizeof(int));
    out_c = (int*)malloc((size_t)(written > 0 ? written : 1) * sizeof(int));
    out_l = (int*)malloc((size_t)(written > 0 ? written : 1) * sizeof(int));
    skel = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!out_r || !out_c || !out_l || !skel) {
        free(rows);
        free(cols);
        free(lens);
        free(out_r);
        free(out_c);
        free(out_l);
        free(skel);
        return -1;
    }
    code = vizion_region_skeleton(rows, cols, lens, runs, width, height, out_r, out_c, out_l, written, &written);
    free(rows);
    free(cols);
    free(lens);
    if (code != 0) {
        free(out_r);
        free(out_c);
        free(out_l);
        free(skel);
        return -1;
    }
    for (i = 0; i < written; i++) {
        int x;
        for (x = 0; x < out_l[i]; x++)
            skel[out_r[i] * width + out_c[i] + x] = 255;
    }
    free(out_r);
    free(out_c);
    free(out_l);
    ridge_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    code = ridge_find_contours(skel, width, height, &sink);
    free(skel);
    if (code != 0)
        return code;
    if (sink.chains == 0)
        return -2;
    return ridge_sink_finish(&sink, point_count, chain_count_out);
}

static int ridge_kernels(double sigma, float** smooth, float** first, float** second, int* radius_out)
{
    int radius = (int)ceil(sigma * 4.0);
    int n;
    int i;
    double variance = sigma * sigma;
    double sum = 0.0;
    double* smooth64;
    if (radius < 1)
        radius = 1;
    n = radius * 2 + 1;
    smooth64 = (double*)malloc((size_t)n * sizeof(double));
    *smooth = (float*)malloc((size_t)n * sizeof(float));
    *first = (float*)malloc((size_t)n * sizeof(float));
    *second = (float*)malloc((size_t)n * sizeof(float));
    if (!smooth64 || !*smooth || !*first || !*second) {
        free(smooth64);
        free(*smooth);
        free(*first);
        free(*second);
        return -1;
    }
    for (i = 0; i < n; i++) {
        double axis = (double)(i - radius);
        smooth64[i] = exp(-0.5 * axis * axis / variance);
        sum += smooth64[i];
    }
    for (i = 0; i < n; i++) {
        double axis = (double)(i - radius);
        double value = smooth64[i] / sum;
        (*smooth)[i] = (float)value;
        (*first)[i] = (float)((-axis / variance) * value);
        (*second)[i] = (float)(((axis * axis / (variance * variance)) - (1.0 / variance)) * value);
    }
    free(smooth64);
    *radius_out = radius;
    return 0;
}

/* 高斯平滑與一、二階導數核。 */
int vizion_xld_ridge_kernels(double sigma, float** smooth, float** first, float** second, int* radius)
{
    return ridge_kernels(sigma, smooth, first, second, radius);
}

/* 可分離濾波，邊界鏡射且不重複邊緣，累加後收成 float32。 */
static int ridge_sep(const float* src, float* dst, int width, int height, const float* kx, const float* ky, int radius)
{
    float* tmp = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    int y;
    int x;
    int k;
    int n = radius * 2 + 1;
    if (!tmp)
        return -1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (k = 0; k < n; k++) {
                int xx = ridge_reflect101(x + k - radius, width);
                sum += (double)src[y * width + xx] * (double)kx[k];
            }
            tmp[y * width + x] = (float)sum;
        }
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (k = 0; k < n; k++) {
                int yy = ridge_reflect101(y + k - radius, height);
                sum += (double)tmp[yy * width + x] * (double)ky[k];
            }
            dst[y * width + x] = (float)sum;
        }
    }
    free(tmp);
    return 0;
}

/* 可分離濾波，邊界 REFLECT_101。 */
int vizion_xld_ridge_sep(const float* src, float* dst, int width, int height, const float* kx, const float* ky, int radius)
{
    return ridge_sep(src, dst, width, height, kx, ky, radius);
}

static float ridge_sample(const float* image, int width, int height, float col, float row)
{
    int x0 = (int)floorf(col);
    int y0 = (int)floorf(row);
    float ax = col - (float)x0;
    float ay = row - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    float v00, v01, v10, v11;
    x0 = ridge_replicate(x0, width);
    x1 = ridge_replicate(x1, width);
    y0 = ridge_replicate(y0, height);
    y1 = ridge_replicate(y1, height);
    v00 = image[y0 * width + x0];
    v01 = image[y0 * width + x1];
    v10 = image[y1 * width + x0];
    v11 = image[y1 * width + x1];
    return (v00 * (1.f - ax) + v01 * ax) * (1.f - ay) + (v10 * (1.f - ax) + v11 * ax) * ay;
}

/* 雙線性取樣，邊界複製。 */
float vizion_xld_ridge_sample(const float* image, int width, int height, float col, float row)
{
    return ridge_sample(image, width, height, col, row);
}

/* Steger 脊線欄位。kind 0 light、1 dark、2 both。呼叫端負責釋放。 */
static int ridge_fields(
    const uint8_t* gray, const uint8_t* domain, int width, int height, double sigma, int kind,
    float** strength_out, float** nx_out, float** ny_out, float** shift_out, uint8_t** center_out)
{
    int count = width * height;
    int radius = 0;
    float* smooth = 0;
    float* first = 0;
    float* second = 0;
    float* image = 0;
    float* dx = 0;
    float* dy = 0;
    float* dxx = 0;
    float* dyy = 0;
    float* dxy = 0;
    float* strength = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    int i;
    int row;
    int col;
    if (!(sigma > 0.0) || (kind != 0 && kind != 1 && kind != 2))
        return -1;
    if (ridge_kernels(sigma, &smooth, &first, &second, &radius) != 0)
        return -1;
    image = (float*)malloc((size_t)count * sizeof(float));
    dx = (float*)malloc((size_t)count * sizeof(float));
    dy = (float*)malloc((size_t)count * sizeof(float));
    dxx = (float*)malloc((size_t)count * sizeof(float));
    dyy = (float*)malloc((size_t)count * sizeof(float));
    dxy = (float*)malloc((size_t)count * sizeof(float));
    strength = (float*)malloc((size_t)count * sizeof(float));
    nx = (float*)malloc((size_t)count * sizeof(float));
    ny = (float*)malloc((size_t)count * sizeof(float));
    shift = (float*)malloc((size_t)count * sizeof(float));
    center = (uint8_t*)malloc((size_t)count);
    if (!image || !dx || !dy || !dxx || !dyy || !dxy || !strength || !nx || !ny || !shift || !center)
        goto fail;
    for (i = 0; i < count; i++)
        image[i] = (float)gray[i];
    if (ridge_sep(image, dx, width, height, first, smooth, radius) != 0
        || ridge_sep(image, dy, width, height, smooth, first, radius) != 0
        || ridge_sep(image, dxx, width, height, second, smooth, radius) != 0
        || ridge_sep(image, dyy, width, height, smooth, second, radius) != 0
        || ridge_sep(image, dxy, width, height, first, first, radius) != 0)
        goto fail;
    for (i = 0; i < count; i++) {
        float trace = dxx[i] + dyy[i];
        float det = dxx[i] * dyy[i] - dxy[i] * dxy[i];
        float disc = sqrtf(fmaxf(trace * trace * 0.25f - det, 0.f));
        float larger = trace * 0.5f + disc;
        float smaller = trace * 0.5f - disc;
        float light = fmaxf(-smaller, 0.f);
        float dark = fmaxf(larger, 0.f);
        int use_light = kind == 0 ? 1 : (kind == 1 ? 0 : (light >= dark));
        float curvature = use_light ? smaller : larger;
        float other = use_light ? larger : smaller;
        float left = dxx[i] - curvature;
        float right = dyy[i] - curvature;
        int prefer_left = fabsf(left) >= fabsf(right);
        float normal_x = prefer_left ? -dxy[i] : right;
        float normal_y = prefer_left ? left : -dxy[i];
        float norm = hypotf(normal_x, normal_y);
        float slope;
        strength[i] = use_light ? light : dark;
        if (norm > 1e-6f) {
            normal_x /= norm;
            normal_y /= norm;
        } else {
            normal_x = 0.f;
            normal_y = 0.f;
        }
        nx[i] = normal_x;
        ny[i] = normal_y;
        slope = normal_x * dx[i] + normal_y * dy[i];
        shift[i] = fabsf(curvature) > 1e-6f ? -slope / curvature : 9.f;
        (void)other;
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            float trace = dxx[at] + dyy[at];
            float det = dxx[at] * dyy[at] - dxy[at] * dxy[at];
            float disc = sqrtf(fmaxf(trace * trace * 0.25f - det, 0.f));
            float larger = trace * 0.5f + disc;
            float smaller = trace * 0.5f - disc;
            float light = fmaxf(-smaller, 0.f);
            float dark = fmaxf(larger, 0.f);
            int use_light = kind == 0 ? 1 : (kind == 1 ? 0 : (light >= dark));
            float other = use_light ? larger : smaller;
            float ahead;
            float behind;
            float sample_c;
            float sample_r;
            int pointed = hypotf(nx[at], ny[at]) > 0.f;
            int linear;
            int on;
            sample_c = (float)col + nx[at];
            sample_r = (float)row + ny[at];
            ahead = ridge_sample(strength, width, height, sample_c, sample_r);
            behind = ridge_sample(strength, width, height, (float)col - nx[at], (float)row - ny[at]);
            linear = fabsf(other) <= 0.5f * fmaxf(strength[at], 1e-6f);
            on = pointed && linear && fabsf(shift[at]) <= 0.5f && strength[at] >= ahead && strength[at] >= behind && strength[at] > 0.f;
            if (domain && !domain[at])
                on = 0;
            center[at] = on ? 255 : 0;
        }
    }
    free(smooth);
    free(first);
    free(second);
    free(image);
    free(dx);
    free(dy);
    free(dxx);
    free(dyy);
    free(dxy);
    *strength_out = strength;
    *nx_out = nx;
    *ny_out = ny;
    *shift_out = shift;
    *center_out = center;
    return 0;
fail:
    free(smooth);
    free(first);
    free(second);
    free(image);
    free(dx);
    free(dy);
    free(dxx);
    free(dyy);
    free(dxy);
    free(strength);
    free(nx);
    free(ny);
    free(shift);
    free(center);
    return -1;
}

static void ridge_free_fields(float* strength, float* nx, float* ny, float* shift, uint8_t* center)
{
    free(strength);
    free(nx);
    free(ny);
    free(shift);
    free(center);
}

/* 8 連通分量裡，碰到種子的整塊留下。 */
static int ridge_keep_seeded(const uint8_t* allowed, const uint8_t* seed, int width, int height, uint8_t* out)
{
    int count = width * height;
    int32_t* labels;
    uint8_t* keep;
    int labels_n = 0;
    int i;
    int any = 0;
    for (i = 0; i < count; i++) {
        if (seed[i]) {
            any = 1;
            break;
        }
    }
    if (!any) {
        memset(out, 0, (size_t)count);
        return 0;
    }
    labels = (int32_t*)malloc((size_t)count * sizeof(int32_t));
    if (!labels)
        return -1;
    if (vizion_ccl_bolelli(allowed, width, height, 8, labels, &labels_n) != 0) {
        free(labels);
        return -1;
    }
    keep = (uint8_t*)calloc((size_t)labels_n + 1, 1);
    if (!keep) {
        free(labels);
        return -1;
    }
    for (i = 0; i < count; i++) {
        if (seed[i] && labels[i] > 0)
            keep[labels[i]] = 1;
    }
    for (i = 0; i < count; i++)
        out[i] = (labels[i] > 0 && keep[labels[i]]) ? 255 : 0;
    free(keep);
    free(labels);
    return 0;
}

typedef struct {
    int row;
    int col;
} ridge_pt;

static int ridge_pt_less(ridge_pt a, ridge_pt b)
{
    if (a.row != b.row)
        return a.row < b.row;
    return a.col < b.col;
}

/* 把脊線中心收成折線。交叉處拆開，次像素位移沿法線。 */
static int ridge_link(const uint8_t* mask, const float* shift, const float* nx, const float* ny, int width, int height, ridge_sink* sink)
{
    int count = width * height;
    int n = 0;
    int i;
    int* index;
    ridge_pt* pts;
    int* degree;
    int* neigh;
    uint8_t* used;
    int starts_n = 0;
    int* starts;
    double* chain_c;
    double* chain_r;
    for (i = 0; i < count; i++) {
        if (mask[i])
            n++;
    }
    if (n == 0)
        return 0;
    index = (int*)malloc((size_t)count * sizeof(int));
    pts = (ridge_pt*)malloc((size_t)n * sizeof(ridge_pt));
    degree = (int*)calloc((size_t)n, sizeof(int));
    neigh = (int*)malloc((size_t)n * 8 * sizeof(int));
    used = (uint8_t*)calloc((size_t)n * (size_t)n, 1);
    starts = (int*)malloc((size_t)n * sizeof(int));
    chain_c = (double*)malloc((size_t)n * sizeof(double));
    chain_r = (double*)malloc((size_t)n * sizeof(double));
    if (!index || !pts || !degree || !neigh || !used || !starts || !chain_c || !chain_r) {
        free(index);
        free(pts);
        free(degree);
        free(neigh);
        free(used);
        free(starts);
        free(chain_c);
        free(chain_r);
        return -1;
    }
    for (i = 0; i < count; i++)
        index[i] = -1;
    n = 0;
    for (i = 0; i < count; i++) {
        if (!mask[i])
            continue;
        pts[n].row = i / width;
        pts[n].col = i - pts[n].row * width;
        index[i] = n;
        n++;
    }
    for (i = 0; i < n; i++) {
        int d_row;
        int d_col;
        int found = 0;
        for (d_row = -1; d_row <= 1; d_row++) {
            for (d_col = -1; d_col <= 1; d_col++) {
                int rr = pts[i].row + d_row;
                int cc = pts[i].col + d_col;
                int at;
                if ((d_row == 0 && d_col == 0) || rr < 0 || cc < 0 || rr >= height || cc >= width)
                    continue;
                at = index[rr * width + cc];
                if (at < 0)
                    continue;
                neigh[i * 8 + found] = at;
                found++;
            }
        }
        degree[i] = found;
    }
    for (i = 0; i < n; i++) {
        if (degree[i] != 2)
            starts[starts_n++] = i;
    }
    if (starts_n == 0) {
        int best = 0;
        for (i = 1; i < n; i++) {
            if (ridge_pt_less(pts[i], pts[best]))
                best = i;
        }
        starts[starts_n++] = best;
    } else {
        int a;
        for (a = 1; a < starts_n; a++) {
            int key = starts[a];
            int cursor = a;
            while (cursor > 0 && ridge_pt_less(pts[key], pts[starts[cursor - 1]])) {
                starts[cursor] = starts[cursor - 1];
                cursor--;
            }
            starts[cursor] = key;
        }
    }
    for (i = 0; i < starts_n; i++) {
        int s;
        int start = starts[i];
        for (s = 0; s < degree[start]; s++) {
            int nxt = neigh[start * 8 + s];
            int previous;
            int current;
            int length = 0;
            if (used[start * n + nxt])
                continue;
            used[start * n + nxt] = 1;
            used[nxt * n + start] = 1;
            chain_c[length] = (double)pts[start].col + (double)shift[pts[start].row * width + pts[start].col] * (double)nx[pts[start].row * width + pts[start].col];
            chain_r[length] = (double)pts[start].row + (double)shift[pts[start].row * width + pts[start].col] * (double)ny[pts[start].row * width + pts[start].col];
            length++;
            previous = start;
            current = nxt;
            for (;;) {
                int choices = 0;
                int choice = -1;
                int k;
                chain_c[length] = (double)pts[current].col + (double)shift[pts[current].row * width + pts[current].col] * (double)nx[pts[current].row * width + pts[current].col];
                chain_r[length] = (double)pts[current].row + (double)shift[pts[current].row * width + pts[current].col] * (double)ny[pts[current].row * width + pts[current].col];
                length++;
                for (k = 0; k < degree[current]; k++) {
                    int cand = neigh[current * 8 + k];
                    if (!used[current * n + cand]) {
                        choices++;
                        choice = cand;
                    }
                }
                if (choices != 1)
                    break;
                used[current * n + choice] = 1;
                used[choice * n + current] = 1;
                previous = current;
                current = choice;
            }
            (void)previous;
            if (length >= 2 && ridge_sink_add(sink, chain_c, chain_r, length) != 0) {
                free(index);
                free(pts);
                free(degree);
                free(neigh);
                free(used);
                free(starts);
                free(chain_c);
                free(chain_r);
                return -1;
            }
        }
    }
    free(index);
    free(pts);
    free(degree);
    free(neigh);
    free(used);
    free(starts);
    free(chain_c);
    free(chain_r);
    return 0;
}

/* 把中心遮罩收成次像素折線。 */
int vizion_xld_link_ridge(
    const uint8_t* mask, const float* shift, const float* nx, const float* ny, int width, int height,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count)
{
    ridge_sink sink;
    int code;
    if (!mask || !shift || !nx || !ny || width < 1 || height < 1 || !point_count || !chain_count)
        return -1;
    ridge_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    code = ridge_link(mask, shift, nx, ny, width, height, &sink);
    if (code != 0)
        return code;
    return ridge_sink_finish(&sink, point_count, chain_count);
}

/* 折線的條數、最長長度、方向與中心。 */
void vizion_xld_line_facts(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* count, double* length, double* phi, double* row, double* column)
{
    int chain;
    int at = 0;
    int best = -1;
    double best_length = 0.0;
    double best_row = 0.0;
    double best_col = 0.0;
    double best_phi = 0.0;
    if (count)
        *count = 0.0;
    if (length)
        *length = 0.0;
    if (phi)
        *phi = 0.0;
    if (row)
        *row = 0.0;
    if (column)
        *column = 0.0;
    if (!chain_len || chain_count < 1 || !cols || !rows)
        return;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int i;
        double piece = 0.0;
        double sum_r = 0.0;
        double sum_c = 0.0;
        double mean_r;
        double mean_c;
        double angle;
        if (n < 1) {
            at += n;
            continue;
        }
        for (i = 0; i + 1 < n; i++)
            piece += hypot(cols[at + i + 1] - cols[at + i], rows[at + i + 1] - rows[at + i]);
        for (i = 0; i < n; i++) {
            sum_c += cols[at + i];
            sum_r += rows[at + i];
        }
        mean_r = sum_r / (double)n;
        mean_c = sum_c / (double)n;
        angle = atan2(rows[at + n - 1] - rows[at], cols[at + n - 1] - cols[at]);
        if (angle <= -3.14159265358979323846 / 2.0)
            angle += 3.14159265358979323846;
        else if (angle > 3.14159265358979323846 / 2.0)
            angle -= 3.14159265358979323846;
        if (best < 0 || piece > best_length || (piece == best_length && (-mean_r > -best_row || (mean_r == best_row && -mean_c > -best_col)))) {
            best = chain;
            best_length = piece;
            best_row = mean_r;
            best_col = mean_c;
            best_phi = angle;
        }
        at += n;
    }
    if (best < 0)
        return;
    if (count)
        *count = (double)chain_count;
    if (length)
        *length = best_length;
    if (phi)
        *phi = best_phi;
    if (row)
        *row = best_row;
    if (column)
        *column = best_col;
}

/* 抽出亮線或暗線。沒有種子時輸出空輪廓。 */
int vizion_lines_gauss(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double low, double high, int kind,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    float* strength = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    uint8_t* allowed;
    uint8_t* seeds;
    uint8_t* keep;
    ridge_sink sink;
    int count;
    int i;
    int code;
    if (!gray || width < 1 || height < 1 || !point_count || !chain_count_out || high < low)
        return -1;
    if (ridge_fields(gray, domain, width, height, sigma, kind, &strength, &nx, &ny, &shift, &center) != 0)
        return -1;
    count = width * height;
    allowed = (uint8_t*)malloc((size_t)count);
    seeds = (uint8_t*)malloc((size_t)count);
    keep = (uint8_t*)malloc((size_t)count);
    if (!allowed || !seeds || !keep) {
        free(allowed);
        free(seeds);
        free(keep);
        ridge_free_fields(strength, nx, ny, shift, center);
        return -1;
    }
    for (i = 0; i < count; i++) {
        int on = center[i] && strength[i] >= (float)low;
        allowed[i] = on ? 255 : 0;
        seeds[i] = (center[i] && strength[i] >= (float)high) ? 255 : 0;
    }
    code = ridge_keep_seeded(allowed, seeds, width, height, keep);
    ridge_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    if (code == 0)
        code = ridge_link(keep, shift, nx, ny, width, height, &sink);
    free(allowed);
    free(seeds);
    free(keep);
    ridge_free_fields(strength, nx, ny, shift, center);
    if (code != 0)
        return code;
    return ridge_sink_finish(&sink, point_count, chain_count_out);
}

/* 脊線中心強度收成灰階。非中心是 0。 */
int vizion_ridge_response(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, int kind, uint8_t* out)
{
    float* strength = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    int i;
    int count;
    if (!gray || !out || width < 1 || height < 1)
        return -1;
    if (ridge_fields(gray, domain, width, height, sigma, kind, &strength, &nx, &ny, &shift, &center) != 0)
        return -1;
    count = width * height;
    for (i = 0; i < count; i++) {
        int value;
        if (!center[i]) {
            out[i] = 0;
            continue;
        }
        value = ridge_bankers((double)strength[i]);
        if (value < 0)
            value = 0;
        if (value > 255)
            value = 255;
        out[i] = (uint8_t)value;
    }
    ridge_free_fields(strength, nx, ny, shift, center);
    return 0;
}

/* 脊線中心依掃描順序拆成連通物件。labels 為 NULL 時只回傳物件數。 */
int vizion_ridge_region(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double minimum, int kind, int32_t* labels, int* object_count)
{
    float* strength = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    uint8_t* mask;
    int count;
    int i;
    int next = 1;
    int* map;
    int labels_n = 0;
    int32_t* raw;
    if (!gray || !object_count || width < 1 || height < 1 || minimum < 0.0)
        return -1;
    if (ridge_fields(gray, domain, width, height, sigma, kind, &strength, &nx, &ny, &shift, &center) != 0)
        return -1;
    count = width * height;
    mask = (uint8_t*)malloc((size_t)count);
    raw = (int32_t*)malloc((size_t)count * sizeof(int32_t));
    if (!mask || !raw) {
        free(mask);
        free(raw);
        ridge_free_fields(strength, nx, ny, shift, center);
        return -1;
    }
    for (i = 0; i < count; i++)
        mask[i] = (center[i] && strength[i] >= (float)minimum) ? 255 : 0;
    ridge_free_fields(strength, nx, ny, shift, center);
    if (vizion_ccl_bolelli(mask, width, height, 8, raw, &labels_n) != 0) {
        free(mask);
        free(raw);
        return -1;
    }
    map = (int*)calloc((size_t)labels_n + 1, sizeof(int));
    if (!map) {
        free(mask);
        free(raw);
        return -1;
    }
    for (i = 0; i < count; i++) {
        int label = raw[i];
        if (label > 0 && map[label] == 0)
            map[label] = next++;
        if (labels)
            labels[i] = label > 0 ? map[label] : 0;
    }
    *object_count = next - 1;
    free(map);
    free(mask);
    free(raw);
    return 0;
}

/* 細線條數、最長長度、方向與中心。沒有線時五個數都是 0。 */
int vizion_ridge_stats(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double minimum, int kind,
    double* count, double* length, double* phi, double* row, double* column)
{
    float* strength = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    uint8_t* mask;
    int points = 0;
    int chains = 0;
    int code;
    double* cols;
    double* rows;
    int* lens;
    int i;
    int total;
    if (!gray || !count || !length || !phi || !row || !column || width < 1 || height < 1 || minimum < 0.0)
        return -1;
    if (ridge_fields(gray, domain, width, height, sigma, kind, &strength, &nx, &ny, &shift, &center) != 0)
        return -1;
    total = width * height;
    mask = (uint8_t*)malloc((size_t)total);
    if (!mask) {
        ridge_free_fields(strength, nx, ny, shift, center);
        return -1;
    }
    for (i = 0; i < total; i++)
        mask[i] = (center[i] && strength[i] >= (float)minimum) ? 255 : 0;
    code = vizion_xld_link_ridge(mask, shift, nx, ny, width, height, 0, 0, 0, 0, 0, &points, &chains);
    if (code != 0) {
        free(mask);
        ridge_free_fields(strength, nx, ny, shift, center);
        return code;
    }
    cols = (double*)malloc((size_t)(points > 0 ? points : 1) * sizeof(double));
    rows = (double*)malloc((size_t)(points > 0 ? points : 1) * sizeof(double));
    lens = (int*)malloc((size_t)(chains > 0 ? chains : 1) * sizeof(int));
    if (!cols || !rows || !lens) {
        free(cols);
        free(rows);
        free(lens);
        free(mask);
        ridge_free_fields(strength, nx, ny, shift, center);
        return -1;
    }
    if (chains > 0)
        code = vizion_xld_link_ridge(mask, shift, nx, ny, width, height, cols, rows, lens, points, chains, &points, &chains);
    free(mask);
    ridge_free_fields(strength, nx, ny, shift, center);
    if (code != 0) {
        free(cols);
        free(rows);
        free(lens);
        return code;
    }
    vizion_xld_line_facts(cols, rows, lens, chains, count, length, phi, row, column);
    free(cols);
    free(rows);
    free(lens);
    return 0;
}

/* 第 77 批自我檢查：外接框、單點圓、箭頭、重合距離、投影與平坦脊線。 */
int vizion_contour_ridge_selftest(void)
{
    double cols[3] = {1, 4, 1};
    double rows[3] = {2, 2, 5};
    int lens[1] = {3};
    double row1, col1, row2, col2;
    double crow, ccol, crad;
    double out_c[8];
    double out_r[8];
    int out_len[4];
    int points = 0;
    int chains = 0;
    double dmin = 0;
    double dmax = 0;
    uint8_t flat[16];
    uint8_t response[16];
    int objects = 0;
    int i;
    if (vizion_smallest_rectangle1_xld(cols, rows, lens, 1, &row1, &col1, &row2, &col2) != 0)
        return 1;
    if (row1 != 2.0 || col1 != 1.0 || row2 != 5.0 || col2 != 4.0)
        return 2;
    {
        double one_c[1] = {3};
        double one_r[1] = {4};
        int one_n[1] = {1};
        if (vizion_smallest_circle_xld(one_c, one_r, one_n, 1, &crow, &ccol, &crad) != 0)
            return 3;
        if (ccol != 3.0 || crow != 4.0 || fabs(crad - (double)RIDGE_EPS) > 1e-12)
            return 4;
    }
    if (vizion_gen_arrow_contour_xld(5, 5, 5, 25, 6, 3, out_c, out_r, out_len, 8, 4, &points, &chains) != 0)
        return 5;
    if (chains != 3 || points != 6 || out_c[0] != 5.0 || out_c[1] != 25.0)
        return 6;
    if (vizion_gen_arrow_contour_xld(1, 1, 1, 1, 4, 2, out_c, out_r, out_len, 8, 4, &points, &chains) != -2)
        return 7;
    if (vizion_distance_cc(cols, rows, lens, 1, cols, rows, lens, 1, 1, &dmin, &dmax) != 0 || dmin != 0.0)
        return 8;
    {
        double matrix[6] = {1, 0, 2, 0, 1, 3};
        if (vizion_projective_trans_contour_xld(matrix, 6, cols, rows, lens, 1, out_c, out_r, out_len, 8, 4, &points, &chains) != 0)
            return 9;
        if (chains != 1 || out_r[0] != 4.0 || out_c[0] != 4.0)
            return 10;
    }
    memset(flat, 40, sizeof(flat));
    if (vizion_lines_gauss(flat, 0, 4, 4, 1.0, 1, 2, 2, out_c, out_r, out_len, 8, 4, &points, &chains) != 0 || chains != 0)
        return 11;
    if (vizion_ridge_response(flat, 0, 4, 4, 1.0, 1, response) != 0)
        return 12;
    for (i = 0; i < 16; i++) {
        if (response[i] != 0)
            return 13;
    }
    if (vizion_ridge_region(flat, 0, 4, 4, 1.0, 0, 1, 0, &objects) != 0 || objects != 0)
        return 14;
    {
        uint8_t empty[16];
        memset(empty, 0, sizeof(empty));
        if (vizion_gen_contours_skeleton_xld(empty, 4, 4, out_c, out_r, out_len, 8, 4, &points, &chains) != -2)
            return 15;
    }
    {
        double count = 1;
        double length = 1;
        double phi = 1;
        double row = 1;
        double column = 1;
        if (vizion_ridge_stats(flat, 0, 4, 4, 1.0, 0, 1, &count, &length, &phi, &row, &column) != 0)
            return 16;
        if (count != 0.0 || length != 0.0 || phi != 0.0 || row != 0.0 || column != 0.0)
            return 17;
        if (vizion_ridge_stats(flat, 0, 4, 4, 1.0, -1, 1, &count, &length, &phi, &row, &column) != -1)
            return 18;
    }
    return 0;
}
