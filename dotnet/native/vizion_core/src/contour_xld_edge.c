#include "vizion_core.h"
#include "contour_xld_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 78 批：脊線統計已在 contour_xld_ridge.c。這裡做 Zernike 邊緣、高斯邊緣、
   旋轉外接矩形、直線回歸、主軸、橢圓軸與圓角折線。全部純量，對齊 Python 逐點次序。
   x86 由 CMake 加上 -msse2 -mfpmath=sse。 */

#define EDGE_PI 3.14159265358979323846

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
} edge_sink;

static int edge_chains_ok(const double* cols, const double* rows, const int* chain_len, int chain_count, int* points)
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

static void edge_sink_begin(edge_sink* sink, double* cols, double* rows, int* lens, int point_cap, int chain_cap)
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

static int edge_sink_add(edge_sink* sink, const double* cols, const double* rows, int count)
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

static int edge_replicate(int position, int length)
{
    if (position < 0)
        return 0;
    if (position >= length)
        return length - 1;
    return position;
}

/* 高斯梯度邊緣欄位。呼叫端釋放。 */
static int edge_fields(
    const uint8_t* gray, const uint8_t* domain, int width, int height, double sigma,
    float** magnitude_out, float** nx_out, float** ny_out, float** shift_out, uint8_t** center_out)
{
    int count = width * height;
    int radius = 0;
    float* smooth = 0;
    float* first = 0;
    float* second = 0;
    float* image = 0;
    float* dx = 0;
    float* dy = 0;
    float* magnitude = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    int i;
    int row;
    int col;
    if (!(sigma > 0.0))
        return -1;
    if (vizion_xld_ridge_kernels(sigma, &smooth, &first, &second, &radius) != 0)
        return -1;
    image = (float*)malloc((size_t)count * sizeof(float));
    dx = (float*)malloc((size_t)count * sizeof(float));
    dy = (float*)malloc((size_t)count * sizeof(float));
    magnitude = (float*)malloc((size_t)count * sizeof(float));
    nx = (float*)malloc((size_t)count * sizeof(float));
    ny = (float*)malloc((size_t)count * sizeof(float));
    shift = (float*)malloc((size_t)count * sizeof(float));
    center = (uint8_t*)malloc((size_t)count);
    if (!image || !dx || !dy || !magnitude || !nx || !ny || !shift || !center)
        goto fail;
    for (i = 0; i < count; i++)
        image[i] = (float)gray[i];
    if (vizion_xld_ridge_sep(image, dx, width, height, first, smooth, radius) != 0
        || vizion_xld_ridge_sep(image, dy, width, height, smooth, first, radius) != 0)
        goto fail;
    for (i = 0; i < count; i++) {
        float mag = hypotf(dx[i], dy[i]);
        float scale = mag > 1e-6f ? mag : 1e-6f;
        magnitude[i] = mag;
        nx[i] = dx[i] / scale;
        ny[i] = dy[i] / scale;
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            float ahead = vizion_xld_ridge_sample(magnitude, width, height, (float)col + nx[at], (float)row + ny[at]);
            float behind = vizion_xld_ridge_sample(magnitude, width, height, (float)col - nx[at], (float)row - ny[at]);
            float denom = behind + ahead - 2.f * magnitude[at];
            float moved = fabsf(denom) > 1e-6f ? 0.5f * (behind - ahead) / denom : 9.f;
            int on = magnitude[at] >= ahead && magnitude[at] >= behind && magnitude[at] > 0.f && moved > -0.5f && moved <= 0.5f;
            shift[at] = moved;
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
    *magnitude_out = magnitude;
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
    free(magnitude);
    free(nx);
    free(ny);
    free(shift);
    free(center);
    return -1;
}

static void edge_free_fields(float* magnitude, float* nx, float* ny, float* shift, uint8_t* center)
{
    free(magnitude);
    free(nx);
    free(ny);
    free(shift);
    free(center);
}

static int edge_label_scan(const uint8_t* mask, int width, int height, int32_t* labels, int* object_count)
{
    int count = width * height;
    int labels_n = 0;
    int32_t* raw;
    int* map;
    int next = 1;
    int i;
    raw = (int32_t*)malloc((size_t)count * sizeof(int32_t));
    if (!raw)
        return -1;
    if (vizion_ccl_bolelli(mask, width, height, 8, raw, &labels_n) != 0) {
        free(raw);
        return -1;
    }
    map = (int*)calloc((size_t)labels_n + 1, sizeof(int));
    if (!map) {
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
    free(raw);
    return 0;
}

/* 邊緣中心梯度收成灰階。非中心是 0。 */
int vizion_edge_response(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double alpha, uint8_t* out)
{
    float* magnitude = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    int i;
    int count;
    if (!gray || !out || width < 1 || height < 1)
        return -1;
    if (edge_fields(gray, domain, width, height, alpha, &magnitude, &nx, &ny, &shift, &center) != 0)
        return -1;
    count = width * height;
    for (i = 0; i < count; i++) {
        int value;
        if (!center[i]) {
            out[i] = 0;
            continue;
        }
        value = vizion_xld_bankers((double)magnitude[i]);
        if (value < 0)
            value = 0;
        if (value > 255)
            value = 255;
        out[i] = (uint8_t)value;
    }
    edge_free_fields(magnitude, nx, ny, shift, center);
    return 0;
}

/* 邊緣中心依掃描順序拆成連通物件。 */
int vizion_edge_region(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double alpha, double minimum, int32_t* labels, int* object_count)
{
    float* magnitude = 0;
    float* nx = 0;
    float* ny = 0;
    float* shift = 0;
    uint8_t* center = 0;
    uint8_t* mask;
    int count;
    int i;
    if (!gray || !object_count || width < 1 || height < 1 || minimum < 0.0)
        return -1;
    if (edge_fields(gray, domain, width, height, alpha, &magnitude, &nx, &ny, &shift, &center) != 0)
        return -1;
    count = width * height;
    mask = (uint8_t*)malloc((size_t)count);
    if (!mask) {
        edge_free_fields(magnitude, nx, ny, shift, center);
        return -1;
    }
    for (i = 0; i < count; i++)
        mask[i] = (center[i] && magnitude[i] >= (float)minimum) ? 255 : 0;
    edge_free_fields(magnitude, nx, ny, shift, center);
    i = edge_label_scan(mask, width, height, labels, object_count);
    free(mask);
    return i;
}

/* 邊緣條數、最長長度、方向與次像素中心。 */
int vizion_edge_stats(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double alpha, double minimum,
    double* count, double* length, double* phi, double* row, double* column)
{
    float* magnitude = 0;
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
    if (edge_fields(gray, domain, width, height, alpha, &magnitude, &nx, &ny, &shift, &center) != 0)
        return -1;
    total = width * height;
    mask = (uint8_t*)malloc((size_t)total);
    if (!mask) {
        edge_free_fields(magnitude, nx, ny, shift, center);
        return -1;
    }
    for (i = 0; i < total; i++)
        mask[i] = (center[i] && magnitude[i] >= (float)minimum) ? 255 : 0;
    code = vizion_xld_link_ridge(mask, shift, nx, ny, width, height, 0, 0, 0, 0, 0, &points, &chains);
    if (code != 0) {
        free(mask);
        edge_free_fields(magnitude, nx, ny, shift, center);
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
        edge_free_fields(magnitude, nx, ny, shift, center);
        return -1;
    }
    if (chains > 0)
        code = vizion_xld_link_ridge(mask, shift, nx, ny, width, height, cols, rows, lens, points, chains, &points, &chains);
    free(mask);
    edge_free_fields(magnitude, nx, ny, shift, center);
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

/* 單位圓上的 Zernike 1 階與 2 階遮罩，5×5 子取樣。 */
static int zernike_masks(int size, double** real11, double** imag11, double** moment20)
{
    double radius = size / 2.0;
    int samples = 5;
    double sub_area = (1.0 / radius) * (1.0 / radius) / (double)(samples * samples);
    double center = (size - 1) / 2.0;
    int row;
    int col;
    int n = size * size;
    *real11 = (double*)calloc((size_t)n, sizeof(double));
    *imag11 = (double*)calloc((size_t)n, sizeof(double));
    *moment20 = (double*)calloc((size_t)n, sizeof(double));
    if (!*real11 || !*imag11 || !*moment20) {
        free(*real11);
        free(*imag11);
        free(*moment20);
        return -1;
    }
    for (row = 0; row < size; row++) {
        for (col = 0; col < size; col++) {
            double total_x = 0.0;
            double total_y = 0.0;
            double total_r = 0.0;
            int sy;
            int sx;
            for (sy = 0; sy < samples; sy++) {
                for (sx = 0; sx < samples; sx++) {
                    double yy = (double)row + ((double)sy + 0.5) / (double)samples - center;
                    double xx = (double)col + ((double)sx + 0.5) / (double)samples - center;
                    double x = xx / radius;
                    double y = -yy / radius;
                    if (x * x + y * y > 1.0)
                        continue;
                    total_x += x;
                    total_y += y;
                    total_r += 2.0 * (x * x + y * y) - 1.0;
                }
            }
            (*real11)[row * size + col] = total_x * sub_area;
            (*imag11)[row * size + col] = (-total_y) * sub_area;
            (*moment20)[row * size + col] = total_r * sub_area;
        }
    }
    return 0;
}

/* filter2D，邊界複製，核不正交翻轉。 */
static void zernike_filter(const double* gray, int width, int height, const double* kernel, int size, double* out)
{
    int anchor = size / 2;
    int row;
    int col;
    int ky;
    int kx;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double sum = 0.0;
            for (ky = 0; ky < size; ky++) {
                int sy = edge_replicate(row + ky - anchor, height);
                for (kx = 0; kx < size; kx++) {
                    int sx = edge_replicate(col + kx - anchor, width);
                    sum += gray[sy * width + sx] * kernel[ky * size + kx];
                }
            }
            out[row * width + col] = sum;
        }
    }
}

typedef struct {
    double key;
    int index;
} zernike_order;

static int zernike_order_less(zernike_order a, zernike_order b)
{
    if (a.key != b.key)
        return a.key < b.key;
    return a.index < b.index;
}

/* Zernike 矩把邊緣定到次像素。沒有邊緣時輸出空輪廓。 */
int vizion_edges_zernike(
    const uint8_t* gray, int width, int height, int size, double min_amp,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    int count;
    double* image = 0;
    double* real11 = 0;
    double* imag11 = 0;
    double* moment20 = 0;
    double* moment_real = 0;
    double* moment_imag = 0;
    double* moment_r = 0;
    double* strength = 0;
    double* distance = 0;
    double* step = 0;
    double* angle = 0;
    uint8_t* keep = 0;
    int32_t* labels = 0;
    int objects = 0;
    int i;
    int row;
    int col;
    int margin;
    double radius;
    double limit;
    edge_sink sink;
    int label;
    if (!gray || width < 1 || height < 1 || !point_count || !chain_count_out)
        return -1;
    if (size < 5 || (size % 2) == 0 || !(min_amp > 0.0))
        return -1;
    count = width * height;
    image = (double*)malloc((size_t)count * sizeof(double));
    moment_real = (double*)malloc((size_t)count * sizeof(double));
    moment_imag = (double*)malloc((size_t)count * sizeof(double));
    moment_r = (double*)malloc((size_t)count * sizeof(double));
    strength = (double*)malloc((size_t)count * sizeof(double));
    distance = (double*)calloc((size_t)count, sizeof(double));
    step = (double*)calloc((size_t)count, sizeof(double));
    angle = (double*)malloc((size_t)count * sizeof(double));
    keep = (uint8_t*)calloc((size_t)count, 1);
    labels = (int32_t*)malloc((size_t)count * sizeof(int32_t));
    if (!image || !moment_real || !moment_imag || !moment_r || !strength || !distance || !step || !angle || !keep || !labels)
        goto fail;
    if (zernike_masks(size, &real11, &imag11, &moment20) != 0)
        goto fail;
    for (i = 0; i < count; i++)
        image[i] = (double)gray[i];
    zernike_filter(image, width, height, real11, size, moment_real);
    zernike_filter(image, width, height, imag11, size, moment_imag);
    zernike_filter(image, width, height, moment20, size, moment_r);
    limit = 1.0 / sqrt(2.0);
    radius = size / 2.0;
    margin = size / 2;
    for (i = 0; i < count; i++) {
        strength[i] = hypot(moment_real[i], moment_imag[i]);
        angle[i] = atan2(moment_imag[i], moment_real[i]);
        if (strength[i] > 1e-8)
            distance[i] = moment_r[i] / strength[i];
        if (strength[i] > 1e-8 && fabs(distance[i]) < limit) {
            double height_term = pow(fmax(1.0 - distance[i] * distance[i], 1e-8), 1.5);
            step[i] = 3.0 * strength[i] / (2.0 * height_term);
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            int step_row;
            int step_col;
            int ahead_row;
            int ahead_col;
            int back_row;
            int back_col;
            double ahead;
            double back;
            if (!(strength[at] > 1e-8 && fabs(distance[at]) < limit))
                continue;
            if (row < margin || col < margin || row >= height - margin || col >= width - margin)
                continue;
            if (step[at] < min_amp)
                continue;
            step_row = vizion_xld_bankers(sin(angle[at]));
            step_col = vizion_xld_bankers(cos(angle[at]));
            if (step_row == 0 && step_col == 0)
                continue;
            ahead_row = row + step_row;
            ahead_col = col + step_col;
            back_row = row - step_row;
            back_col = col - step_col;
            ahead = (ahead_row >= 0 && ahead_col >= 0 && ahead_row < height && ahead_col < width) ? strength[ahead_row * width + ahead_col] : 0.0;
            back = (back_row >= 0 && back_col >= 0 && back_row < height && back_col < width) ? strength[back_row * width + back_col] : 0.0;
            if (strength[at] >= ahead && strength[at] > back)
                keep[at] = 255;
        }
    }
    if (edge_label_scan(keep, width, height, labels, &objects) != 0)
        goto fail;
    edge_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    for (label = 1; label <= objects; label++) {
        int n = 0;
        double* sub_c;
        double* sub_r;
        double* phis;
        zernike_order* order;
        double tangent_c = 0.0;
        double tangent_r = 0.0;
        double* chain_c;
        double* chain_r;
        int k;
        for (i = 0; i < count; i++) {
            if (labels[i] == label)
                n++;
        }
        if (n < 1)
            continue;
        sub_c = (double*)malloc((size_t)n * sizeof(double));
        sub_r = (double*)malloc((size_t)n * sizeof(double));
        phis = (double*)malloc((size_t)n * sizeof(double));
        order = (zernike_order*)malloc((size_t)n * sizeof(zernike_order));
        chain_c = (double*)malloc((size_t)n * sizeof(double));
        chain_r = (double*)malloc((size_t)n * sizeof(double));
        if (!sub_c || !sub_r || !phis || !order || !chain_c || !chain_r) {
            free(sub_c);
            free(sub_r);
            free(phis);
            free(order);
            free(chain_c);
            free(chain_r);
            goto fail;
        }
        k = 0;
        for (i = 0; i < count; i++) {
            double moved;
            if (labels[i] != label)
                continue;
            row = i / width;
            col = i - row * width;
            moved = distance[i] * radius;
            phis[k] = angle[i];
            sub_c[k] = (double)col + moved * cos(phis[k]);
            sub_r[k] = (double)row + moved * sin(phis[k]);
            tangent_c += -sin(phis[k]);
            tangent_r += cos(phis[k]);
            k++;
        }
        tangent_c /= (double)n;
        tangent_r /= (double)n;
        for (k = 0; k < n; k++) {
            order[k].key = sub_c[k] * tangent_c + sub_r[k] * tangent_r;
            order[k].index = k;
        }
        for (k = 1; k < n; k++) {
            zernike_order item = order[k];
            int cursor = k;
            while (cursor > 0 && zernike_order_less(item, order[cursor - 1])) {
                order[cursor] = order[cursor - 1];
                cursor--;
            }
            order[cursor] = item;
        }
        for (k = 0; k < n; k++) {
            chain_c[k] = sub_c[order[k].index];
            chain_r[k] = sub_r[order[k].index];
        }
        if (edge_sink_add(&sink, chain_c, chain_r, n) != 0) {
            free(sub_c);
            free(sub_r);
            free(phis);
            free(order);
            free(chain_c);
            free(chain_r);
            goto fail;
        }
        free(sub_c);
        free(sub_r);
        free(phis);
        free(order);
        free(chain_c);
        free(chain_r);
    }
    free(image);
    free(real11);
    free(imag11);
    free(moment20);
    free(moment_real);
    free(moment_imag);
    free(moment_r);
    free(strength);
    free(distance);
    free(step);
    free(angle);
    free(keep);
    free(labels);
    *point_count = sink.points;
    *chain_count_out = sink.chains;
    return 0;
fail:
    free(image);
    free(real11);
    free(imag11);
    free(moment20);
    free(moment_real);
    free(moment_imag);
    free(moment_r);
    free(strength);
    free(distance);
    free(step);
    free(angle);
    free(keep);
    free(labels);
    return -1;
}

static double edge_wrap_phi(double phi)
{
    if (phi > EDGE_PI / 2.0)
        phi -= EDGE_PI;
    else if (phi <= -EDGE_PI / 2.0)
        phi += EDGE_PI;
    return phi;
}

/* 每條輪廓的最小旋轉外接矩形。點先收成 float32。 */
int vizion_smallest_rectangle2_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_rows, double* out_cols, double* phis, double* length1, double* length2)
{
    int at = 0;
    int chain;
    int points = 0;
    if (edge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (chain_count < 1)
        return -2;
    if (!out_rows || !out_cols || !phis || !length1 || !length2)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double cx;
        double cy;
        double width;
        double height;
        double angle;
        if (n < 3)
            return -2;
        if (vizion_xld_min_area_rect(cols + at, rows + at, n, &cx, &cy, &width, &height, &angle) != 0)
            return -1;
        if (width < height) {
            double tmp = width;
            width = height;
            height = tmp;
            angle += 90.0;
        }
        while (angle >= 90.0)
            angle -= 180.0;
        while (angle < -90.0)
            angle += 180.0;
        out_rows[chain] = cy;
        out_cols[chain] = cx;
        phis[chain] = angle * EDGE_PI / 180.0;
        length1[chain] = width / 2.0;
        length2[chain] = height / 2.0;
        at += n;
    }
    return 0;
}

static int edge_principal(const double* cols, const double* rows, const double* weights, int n, double* center_c, double* center_r, double* dir_c, double* dir_r)
{
    double wsum = 0.0;
    double sum_c = 0.0;
    double sum_r = 0.0;
    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    double max_abs = 0.0;
    double trace;
    double det;
    double disc;
    double lambda;
    double vx;
    double vy;
    double norm;
    int i;
    for (i = 0; i < n; i++) {
        double w = weights ? weights[i] : 1.0;
        wsum += w;
        sum_c += w * cols[i];
        sum_r += w * rows[i];
    }
    if (wsum < 1e-8)
        return -2;
    *center_c = sum_c / wsum;
    *center_r = sum_r / wsum;
    for (i = 0; i < n; i++) {
        double w = weights ? weights[i] : 1.0;
        double scale = sqrt(w);
        double dc = (cols[i] - *center_c) * scale;
        double dr = (rows[i] - *center_r) * scale;
        if (fabs(dc) > max_abs)
            max_abs = fabs(dc);
        if (fabs(dr) > max_abs)
            max_abs = fabs(dr);
        sxx += dc * dc;
        sxy += dc * dr;
        syy += dr * dr;
    }
    if (max_abs < 1e-9)
        return -2;
    trace = sxx + syy;
    det = sxx * syy - sxy * sxy;
    disc = sqrt(fmax(trace * trace * 0.25 - det, 0.0));
    lambda = trace * 0.5 + disc;
    if (fabs(sxy) > 1e-15) {
        vx = lambda - syy;
        vy = sxy;
    } else if (sxx >= syy) {
        vx = 1.0;
        vy = 0.0;
    } else {
        vx = 0.0;
        vy = 1.0;
    }
    norm = hypot(vx, vy);
    if (norm < 1e-15) {
        vx = 1.0;
        vy = 0.0;
        norm = 1.0;
    }
    *dir_c = vx / norm;
    *dir_r = vy / norm;
    return 0;
}

static double edge_median(double* values, int n)
{
    int i;
    int j;
    if (n < 1)
        return 0.0;
    for (i = 1; i < n; i++) {
        double key = values[i];
        j = i;
        while (j > 0 && values[j - 1] > key) {
            values[j] = values[j - 1];
            j--;
        }
        values[j] = key;
    }
    if (n & 1)
        return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

static int edge_segment(
    const double* cols, const double* rows, int n, double center_c, double center_r, double dir_c, double dir_r,
    const uint8_t* keep, double* out_c, double* out_r)
{
    int i;
    int kept = 0;
    double min_off = 0.0;
    double max_off = 0.0;
    int first = 1;
    if (keep) {
        for (i = 0; i < n; i++) {
            if (keep[i])
                kept++;
        }
    }
    for (i = 0; i < n; i++) {
        double offset;
        if (keep && kept >= 2 && !keep[i])
            continue;
        offset = (cols[i] - center_c) * dir_c + (rows[i] - center_r) * dir_r;
        if (first || offset < min_off)
            min_off = offset;
        if (first || offset > max_off)
            max_off = offset;
        first = 0;
    }
    out_c[0] = center_c + dir_c * min_off;
    out_r[0] = center_r + dir_r * min_off;
    out_c[1] = center_c + dir_c * max_off;
    out_r[1] = center_r + dir_r * max_off;
    return 0;
}

static int edge_line_through(const double* cols, const double* rows, int n, int mode, int iterations, double* out_c, double* out_r)
{
    double* work_c;
    double* work_r;
    double* weights;
    double* distance;
    double* scratch;
    uint8_t* keep;
    int current;
    int step;
    int passes;
    double center_c;
    double center_r;
    double dir_c;
    double dir_r;
    int i;
    if (n < 2)
        return -2;
    work_c = (double*)malloc((size_t)n * sizeof(double));
    work_r = (double*)malloc((size_t)n * sizeof(double));
    weights = (double*)malloc((size_t)n * sizeof(double));
    distance = (double*)malloc((size_t)n * sizeof(double));
    scratch = (double*)malloc((size_t)n * sizeof(double));
    keep = (uint8_t*)malloc((size_t)n);
    if (!work_c || !work_r || !weights || !distance || !scratch || !keep) {
        free(work_c);
        free(work_r);
        free(weights);
        free(distance);
        free(scratch);
        free(keep);
        return -1;
    }
    memcpy(work_c, cols, (size_t)n * sizeof(double));
    memcpy(work_r, rows, (size_t)n * sizeof(double));
    current = n;
    if (mode == 2) {
        passes = iterations > 0 ? iterations : 4;
        for (i = 0; i < current; i++)
            weights[i] = 1.0;
        if (edge_principal(work_c, work_r, weights, current, &center_c, &center_r, &dir_c, &dir_r) != 0) {
            free(work_c);
            free(work_r);
            free(weights);
            free(distance);
            free(scratch);
            free(keep);
            return -2;
        }
        for (step = 0; step < passes; step++) {
            double max_d = 0.0;
            double med;
            double deviation;
            double sigma;
            for (i = 0; i < current; i++) {
                distance[i] = fabs((work_c[i] - center_c) * (-dir_r) + (work_r[i] - center_r) * dir_c);
                if (distance[i] > max_d)
                    max_d = distance[i];
            }
            if (max_d < 1e-8)
                break;
            memcpy(scratch, distance, (size_t)current * sizeof(double));
            med = edge_median(scratch, current);
            for (i = 0; i < current; i++)
                scratch[i] = fabs(distance[i] - med);
            deviation = edge_median(scratch, current);
            sigma = deviation > 0.05 ? 1.4826 * deviation : 1.0;
            for (i = 0; i < current; i++)
                weights[i] = exp(-0.5 * (distance[i] / sigma) * (distance[i] / sigma));
            if (edge_principal(work_c, work_r, weights, current, &center_c, &center_r, &dir_c, &dir_r) != 0) {
                free(work_c);
                free(work_r);
                free(weights);
                free(distance);
                free(scratch);
                free(keep);
                return -2;
            }
        }
        for (i = 0; i < current; i++)
            keep[i] = weights[i] > 0.05 ? 1 : 0;
        edge_segment(work_c, work_r, current, center_c, center_r, dir_c, dir_r, keep, out_c, out_r);
        free(work_c);
        free(work_r);
        free(weights);
        free(distance);
        free(scratch);
        free(keep);
        return 0;
    }
    passes = mode == 1 ? iterations : 0;
    for (step = 0; step < passes + 1; step++) {
        if (current < 2) {
            free(work_c);
            free(work_r);
            free(weights);
            free(distance);
            free(scratch);
            free(keep);
            return -2;
        }
        for (i = 0; i < current; i++)
            weights[i] = 1.0;
        if (edge_principal(work_c, work_r, weights, current, &center_c, &center_r, &dir_c, &dir_r) != 0) {
            free(work_c);
            free(work_r);
            free(weights);
            free(distance);
            free(scratch);
            free(keep);
            return -2;
        }
        for (i = 0; i < current; i++)
            distance[i] = fabs((work_c[i] - center_c) * dir_r - (work_r[i] - center_r) * dir_c);
        if (mode == 1 && step < passes && current > 4) {
            double limit;
            int kept = 0;
            memcpy(scratch, distance, (size_t)current * sizeof(double));
            limit = edge_median(scratch, current) * 2.0;
            if (limit < 0.5)
                limit = 0.5;
            for (i = 0; i < current; i++) {
                if (distance[i] <= limit) {
                    work_c[kept] = work_c[i];
                    work_r[kept] = work_r[i];
                    kept++;
                }
            }
            if (kept >= 2 && kept < current) {
                current = kept;
                continue;
            }
        }
        edge_segment(work_c, work_r, current, center_c, center_r, dir_c, dir_r, 0, out_c, out_r);
        free(work_c);
        free(work_r);
        free(weights);
        free(distance);
        free(scratch);
        free(keep);
        return 0;
    }
    free(work_c);
    free(work_r);
    free(weights);
    free(distance);
    free(scratch);
    free(keep);
    return -2;
}

/* 每條輪廓換成直線上的投影範圍。 */
int vizion_regress_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int mode, int iterations,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    int at = 0;
    int chain;
    int points = 0;
    edge_sink sink;
    if (edge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (chain_count < 1)
        return -2;
    if ((mode != 0 && mode != 1 && mode != 2) || iterations < 0 || !point_count || !chain_count_out)
        return -1;
    edge_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    for (chain = 0; chain < chain_count; chain++) {
        double line_c[2];
        double line_r[2];
        int code = edge_line_through(cols + at, rows + at, chain_len[chain], mode, iterations, line_c, line_r);
        if (code != 0)
            return code;
        if (edge_sink_add(&sink, line_c, line_r, 2) != 0)
            return -1;
        at += chain_len[chain];
    }
    *point_count = sink.points;
    *chain_count_out = sink.chains;
    return 0;
}

/* 每條輪廓的主軸方向。 */
int vizion_orientation_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, double* phis)
{
    int at = 0;
    int chain;
    int points = 0;
    if (edge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (chain_count < 1 || !phis)
        return -2;
    for (chain = 0; chain < chain_count; chain++) {
        double center_c;
        double center_r;
        double dir_c;
        double dir_r;
        int n = chain_len[chain];
        if (n < 1)
            return -2;
        if (edge_principal(cols + at, rows + at, 0, n, &center_c, &center_r, &dir_c, &dir_r) != 0)
            return -2;
        phis[chain] = edge_wrap_phi(atan2(dir_r, dir_c));
        at += n;
    }
    return 0;
}

/* 用輪廓點的二階矩估計橢圓軸。 */
int vizion_elliptic_axis_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* ra, double* rb, double* phis)
{
    int at = 0;
    int chain;
    int points = 0;
    if (edge_chains_ok(cols, rows, chain_len, chain_count, &points) != 0)
        return -1;
    if (chain_count < 1 || !ra || !rb || !phis)
        return -2;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double mean_c = 0.0;
        double mean_r = 0.0;
        double max_abs = 0.0;
        double sxx = 0.0;
        double sxy = 0.0;
        double syy = 0.0;
        double trace;
        double det;
        double disc;
        double larger;
        double smaller;
        double vx;
        double vy;
        double norm;
        int i;
        if (n < 2)
            return -2;
        for (i = 0; i < n; i++) {
            mean_c += cols[at + i];
            mean_r += rows[at + i];
        }
        mean_c /= (double)n;
        mean_r /= (double)n;
        for (i = 0; i < n; i++) {
            double dc = cols[at + i] - mean_c;
            double dr = rows[at + i] - mean_r;
            if (fabs(dc) > max_abs)
                max_abs = fabs(dc);
            if (fabs(dr) > max_abs)
                max_abs = fabs(dr);
            sxx += dc * dc;
            sxy += dc * dr;
            syy += dr * dr;
        }
        if (max_abs < 1e-9)
            return -2;
        sxx /= (double)n;
        sxy /= (double)n;
        syy /= (double)n;
        trace = sxx + syy;
        det = sxx * syy - sxy * sxy;
        disc = sqrt(fmax(trace * trace * 0.25 - det, 0.0));
        larger = trace * 0.5 + disc;
        smaller = trace * 0.5 - disc;
        if (fabs(sxy) > 1e-15) {
            vx = larger - syy;
            vy = sxy;
        } else if (sxx >= syy) {
            vx = 1.0;
            vy = 0.0;
        } else {
            vx = 0.0;
            vy = 1.0;
        }
        norm = hypot(vx, vy);
        if (norm < 1e-15) {
            vx = 1.0;
            vy = 0.0;
            norm = 1.0;
        }
        ra[chain] = 2.0 * sqrt(fmax(larger, 0.0));
        rb[chain] = 2.0 * sqrt(fmax(smaller, 0.0));
        phis[chain] = edge_wrap_phi(atan2(vy / norm, vx / norm));
        at += n;
    }
    return 0;
}

typedef struct {
    double* cols;
    double* rows;
    int count;
    int cap;
} edge_poly;

static int edge_poly_emit(edge_poly* poly, double col, double row)
{
    if (poly->count > 0) {
        double dc = col - poly->cols[poly->count - 1];
        double dr = row - poly->rows[poly->count - 1];
        if (hypot(dc, dr) <= 1e-6)
            return 0;
    }
    if (poly->count >= poly->cap) {
        int cap = poly->cap < 8 ? 8 : poly->cap * 2;
        double* cols = (double*)realloc(poly->cols, (size_t)cap * sizeof(double));
        double* rows = (double*)realloc(poly->rows, (size_t)cap * sizeof(double));
        if (!cols || !rows) {
            free(cols);
            free(rows);
            return -1;
        }
        poly->cols = cols;
        poly->rows = rows;
        poly->cap = cap;
    }
    poly->cols[poly->count] = col;
    poly->rows[poly->count] = row;
    poly->count++;
    return 0;
}

/* 一個轉角的圓弧。不能修時回 0。 */
static int edge_fillet(
    double prev_c, double prev_r, double cur_c, double cur_r, double next_c, double next_r, double radius,
    double** arc_c, double** arc_r, int* arc_n)
{
    double back_c = prev_c - cur_c;
    double back_r = prev_r - cur_r;
    double fwd_c = next_c - cur_c;
    double fwd_r = next_r - cur_r;
    double length_back = hypot(back_c, back_r);
    double length_fwd = hypot(fwd_c, fwd_r);
    double unit_bc;
    double unit_br;
    double unit_fc;
    double unit_fr;
    double cosine;
    double angle;
    double half;
    double inset;
    double used;
    double bis_c;
    double bis_r;
    double bis_n;
    double center_c;
    double center_r;
    double angle_start;
    double angle_stop;
    double sweep;
    int steps;
    int step;
    *arc_c = 0;
    *arc_r = 0;
    *arc_n = 0;
    if (length_back < 1e-6 || length_fwd < 1e-6)
        return 0;
    unit_bc = back_c / length_back;
    unit_br = back_r / length_back;
    unit_fc = fwd_c / length_fwd;
    unit_fr = fwd_r / length_fwd;
    cosine = unit_bc * unit_fc + unit_br * unit_fr;
    if (cosine > 1.0)
        cosine = 1.0;
    if (cosine < -1.0)
        cosine = -1.0;
    angle = acos(cosine);
    if (angle < 1e-3 || fabs(EDGE_PI - angle) < 1e-3)
        return 0;
    half = angle / 2.0;
    inset = radius / tan(half);
    if (length_back * 0.5 < inset)
        inset = length_back * 0.5;
    if (length_fwd * 0.5 < inset)
        inset = length_fwd * 0.5;
    if (inset < 1e-6)
        return 0;
    used = inset * tan(half);
    bis_c = unit_bc + unit_fc;
    bis_r = unit_br + unit_fr;
    bis_n = hypot(bis_c, bis_r);
    center_c = cur_c + bis_c / bis_n * (used / sin(half));
    center_r = cur_r + bis_r / bis_n * (used / sin(half));
    angle_start = atan2((cur_r + unit_br * inset) - center_r, (cur_c + unit_bc * inset) - center_c);
    angle_stop = atan2((cur_r + unit_fr * inset) - center_r, (cur_c + unit_fc * inset) - center_c);
    {
        double turn = angle_stop - angle_start + EDGE_PI;
        double period = 2.0 * EDGE_PI;
        turn = turn - floor(turn / period) * period;
        sweep = turn - EDGE_PI;
    }
    steps = (int)ceil(fabs(sweep) * used);
    if (steps < 2)
        steps = 2;
    *arc_c = (double*)malloc((size_t)(steps + 1) * sizeof(double));
    *arc_r = (double*)malloc((size_t)(steps + 1) * sizeof(double));
    if (!*arc_c || !*arc_r) {
        free(*arc_c);
        free(*arc_r);
        return -1;
    }
    for (step = 0; step <= steps; step++) {
        double theta = angle_start + sweep * (double)step / (double)steps;
        (*arc_c)[step] = center_c + used * cos(theta);
        (*arc_r)[step] = center_r + used * sin(theta);
    }
    *arc_n = steps + 1;
    return 1;
}

/* 把折線的轉角修成圓弧。 */
int vizion_gen_contour_polygon_rounded_xld(
    const double* rows, const double* cols, int count, double radius, double sampling,
    double* out_cols, double* out_rows, int capacity, int* out_count)
{
    int closed;
    int core;
    int i;
    edge_poly poly;
    int gap;
    if (!rows || !cols || !out_count || count < 2)
        return -1;
    if (radius < 0.0 || !(sampling > 0.0))
        return -1;
    closed = hypot(cols[0] - cols[count - 1], rows[0] - rows[count - 1]) < 1e-6;
    core = (closed && count > 2) ? count - 1 : count;
    poly.cols = 0;
    poly.rows = 0;
    poly.count = 0;
    poly.cap = 0;
    if (radius == 0.0 || core < 3) {
        for (i = 0; i < count; i++) {
            if (edge_poly_emit(&poly, cols[i], rows[i]) != 0) {
                free(poly.cols);
                free(poly.rows);
                return -1;
            }
        }
        /* 半徑 0 或點太少時保留原折線，重合點也不拿掉。 */
        free(poly.cols);
        free(poly.rows);
        poly.cols = 0;
        poly.rows = 0;
        poly.count = 0;
        poly.cap = 0;
        for (i = 0; i < count; i++) {
            if (poly.count >= poly.cap) {
                int cap = poly.cap < 8 ? 8 : poly.cap * 2;
                double* nc = (double*)realloc(poly.cols, (size_t)cap * sizeof(double));
                double* nr = (double*)realloc(poly.rows, (size_t)cap * sizeof(double));
                if (!nc || !nr) {
                    free(nc);
                    free(nr);
                    free(poly.cols);
                    free(poly.rows);
                    return -1;
                }
                poly.cols = nc;
                poly.rows = nr;
                poly.cap = cap;
            }
            poly.cols[poly.count] = cols[i];
            poly.rows[poly.count] = rows[i];
            poly.count++;
        }
    } else {
        int corner_count = closed ? core : core - 2;
        gap = vizion_xld_bankers(sampling);
        if (gap < 1)
            gap = 1;
        if (!closed && edge_poly_emit(&poly, cols[0], rows[0]) != 0)
            goto rounded_fail;
        for (i = 0; i < corner_count; i++) {
            int vertex = closed ? i : i + 1;
            int prev = (vertex - 1 + core) % core;
            int next = (vertex + 1) % core;
            double* arc_c = 0;
            double* arc_r = 0;
            int arc_n = 0;
            int code = edge_fillet(cols[prev], rows[prev], cols[vertex], rows[vertex], cols[next], rows[next], radius, &arc_c, &arc_r, &arc_n);
            int k;
            if (code < 0)
                goto rounded_fail;
            if (code == 0) {
                if (edge_poly_emit(&poly, cols[vertex], rows[vertex]) != 0)
                    goto rounded_fail;
            } else {
                for (k = 0; k < arc_n; k += gap) {
                    if (edge_poly_emit(&poly, arc_c[k], arc_r[k]) != 0) {
                        free(arc_c);
                        free(arc_r);
                        goto rounded_fail;
                    }
                }
                if (edge_poly_emit(&poly, arc_c[arc_n - 1], arc_r[arc_n - 1]) != 0) {
                    free(arc_c);
                    free(arc_r);
                    goto rounded_fail;
                }
                free(arc_c);
                free(arc_r);
            }
        }
        if (!closed) {
            if (edge_poly_emit(&poly, cols[core - 1], rows[core - 1]) != 0)
                goto rounded_fail;
        } else if (poly.count > 0) {
            if (edge_poly_emit(&poly, poly.cols[0], poly.rows[0]) != 0)
                goto rounded_fail;
        }
    }
    *out_count = poly.count;
    if (!out_cols || !out_rows) {
        free(poly.cols);
        free(poly.rows);
        return 0;
    }
    if (capacity < poly.count) {
        free(poly.cols);
        free(poly.rows);
        return -1;
    }
    for (i = 0; i < poly.count; i++) {
        out_cols[i] = poly.cols[i];
        out_rows[i] = poly.rows[i];
    }
    free(poly.cols);
    free(poly.rows);
    return 0;
rounded_fail:
    free(poly.cols);
    free(poly.rows);
    return -1;
}

/* 第 78 批自我檢查：平坦邊緣、旋轉矩形、水平主軸、圓角與退化。 */
int vizion_contour_edge_selftest(void)
{
    uint8_t flat[16];
    uint8_t response[16];
    int objects = 0;
    double count = 1;
    double length = 1;
    double phi = 1;
    double row = 1;
    double column = 1;
    double cols[4] = {0, 10, 10, 0};
    double rows[4] = {0, 0, 4, 4};
    int lens[1] = {4};
    double out_r[1];
    double out_c[1];
    double out_phi[1];
    double len1[1];
    double len2[1];
    double line_c[4];
    double line_r[4];
    int line_len[2];
    int points = 0;
    int chains = 0;
    double ra[1];
    double rb[1];
    int rounded = 0;
    int i;
    memset(flat, 40, sizeof(flat));
    if (vizion_edge_response(flat, 0, 4, 4, 1.0, response) != 0)
        return 1;
    for (i = 0; i < 16; i++) {
        if (response[i] != 0)
            return 2;
    }
    if (vizion_edge_region(flat, 0, 4, 4, 1.0, 0, 0, &objects) != 0 || objects != 0)
        return 3;
    if (vizion_edge_stats(flat, 0, 4, 4, 1.0, 0, &count, &length, &phi, &row, &column) != 0)
        return 4;
    if (count != 0.0 || length != 0.0)
        return 5;
    if (vizion_edges_zernike(flat, 4, 4, 7, 30, 0, 0, 0, 0, 0, &points, &chains) != 0 || chains != 0)
        return 6;
    if (vizion_edges_zernike(flat, 4, 4, 6, 30, 0, 0, 0, 0, 0, &points, &chains) != -1)
        return 7;
    if (vizion_smallest_rectangle2_xld(cols, rows, lens, 1, out_r, out_c, out_phi, len1, len2) != 0)
        return 8;
    if (!(len1[0] > 4.9 && len1[0] < 5.1) || !(len2[0] > 1.9 && len2[0] < 2.1))
        return 9;
    {
        int short_len[1] = {2};
        if (vizion_smallest_rectangle2_xld(cols, rows, short_len, 1, out_r, out_c, out_phi, len1, len2) != -2)
            return 10;
    }
    if (vizion_orientation_xld(cols, rows, lens, 1, out_phi) != 0)
        return 11;
    if (fabs(out_phi[0]) > 1e-6 && fabs(fabs(out_phi[0]) - EDGE_PI / 2.0) > 1e-6)
        return 12;
    if (vizion_elliptic_axis_xld(cols, rows, lens, 1, ra, rb, out_phi) != 0 || !(ra[0] > rb[0]))
        return 13;
    if (vizion_regress_contours_xld(cols, rows, lens, 1, 0, 0, line_c, line_r, line_len, 4, 2, &points, &chains) != 0)
        return 14;
    if (chains != 1 || points != 2 || line_len[0] != 2)
        return 15;
    {
        double prow[3] = {0, 0, 20};
        double pcol[3] = {0, 20, 20};
        if (vizion_gen_contour_polygon_rounded_xld(prow, pcol, 3, 5, 1, 0, 0, 0, &rounded) != 0 || rounded < 3)
            return 16;
        if (vizion_gen_contour_polygon_rounded_xld(prow, pcol, 3, -1, 1, 0, 0, 0, &rounded) != -1)
            return 17;
        if (vizion_gen_contour_polygon_rounded_xld(prow, pcol, 3, 0, 1, line_c, line_r, 4, &rounded) != 0 || rounded != 3)
            return 18;
    }
    {
        double same_c[2] = {1, 1};
        double same_r[2] = {2, 2};
        int same_n[1] = {2};
        if (vizion_orientation_xld(same_c, same_r, same_n, 1, out_phi) != -2)
            return 19;
    }
    return 0;
}
