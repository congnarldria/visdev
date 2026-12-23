#include "vizion_core.h"
#include "gauge_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 剖面取樣在沒有定義域時可走既有 SSE2／AVX2；峰值、擬合與距離因分支與精度固定走純量。
   本檔後面的線段、輪廓、角度與交點也是小量幾何或區域行程，分支多，維持純量。
   measure_pos 的剖面要依內插、定義域與寬度平均逐點決定，同樣維持純量。 */

void vizion_sample_line_scalar(const uint8_t* gray, int width, int height, double x0, double y0, double dx, double dy, const double* ts, int count, double* values);
void vizion_sample_line_sse2(const uint8_t* gray, int width, int height, double x0, double y0, double dx, double dy, const double* ts, int count, double* values);
void vizion_sample_line_avx2(const uint8_t* gray, int width, int height, double x0, double y0, double dx, double dy, const double* ts, int count, double* values);

int gauge_round_even(double value)
{
    double base = floor(value);
    double diff = value - base;
    int whole = (int)base;
    if (diff > 0.5)
        return whole + 1;
    if (diff < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

static int gauge_pixels(int width, int height, int* pixels)
{
    if (width < 1 || height < 1 || !pixels)
        return -1;
    if (width > 2147483647 / height)
        return -1;
    *pixels = width * height;
    return 0;
}

double gauge_sample(const uint8_t* gray, const uint8_t* domain, int width, int height, double x, double y)
{
    int x0, y0, x1, y1, ix, iy;
    double dx, dy, top, bottom;
    if (x < 0.0 || y < 0.0 || x > (double)width - 1.0 || y > (double)height - 1.0)
        return nan("");
    if (domain) {
        ix = gauge_round_even(x);
        iy = gauge_round_even(y);
        if (ix < 0)
            ix = 0;
        if (iy < 0)
            iy = 0;
        if (ix > width - 1)
            ix = width - 1;
        if (iy > height - 1)
            iy = height - 1;
        if (domain[iy * width + ix] <= 0)
            return nan("");
    }
    x0 = (int)floor(x);
    y0 = (int)floor(y);
    x1 = x0 + 1 < width ? x0 + 1 : width - 1;
    y1 = y0 + 1 < height ? y0 + 1 : height - 1;
    dx = x - x0;
    dy = y - y0;
    top = gray[y0 * width + x0] * (1.0 - dx) + gray[y0 * width + x1] * dx;
    bottom = gray[y1 * width + x0] * (1.0 - dx) + gray[y1 * width + x1] * dx;
    return top * (1.0 - dy) + bottom * dy;
}

static void gauge_sample_line(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double dx, double dy, const double* ts, int count, double* values)
{
    int index;
    int flags;
    if (domain) {
        for (index = 0; index < count; index++)
            values[index] = gauge_sample(gray, domain, width, height, x0 + dx * ts[index], y0 + dy * ts[index]);
        return;
    }
    flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2) {
        vizion_sample_line_avx2(gray, width, height, x0, y0, dx, dy, ts, count, values);
        return;
    }
    if (flags & VIZION_CPU_SELECTED_SSE2) {
        vizion_sample_line_sse2(gray, width, height, x0, y0, dx, dy, ts, count, values);
        return;
    }
    vizion_sample_line_scalar(gray, width, height, x0, y0, dx, dy, ts, count, values);
}

int gauge_smooth(double* values, int count, double sigma_px, double step)
{
    double sigma;
    int radius;
    int kernel_len;
    double* kernel;
    double* number;
    double* weight;
    double sum;
    int i;
    int offset;
    if (sigma_px <= 0.05 || count < 5)
        return 0;
    sigma = fmax(sigma_px / step, 0.25);
    radius = gauge_round_even(sigma * 3.0);
    if (radius < 1)
        radius = 1;
    if (radius > (count - 1) / 2)
        radius = (count - 1) / 2;
    kernel_len = radius * 2 + 1;
    kernel = (double*)malloc((size_t)kernel_len * sizeof(double));
    number = (double*)calloc((size_t)count, sizeof(double));
    weight = (double*)calloc((size_t)count, sizeof(double));
    if (!kernel || !number || !weight) {
        free(kernel);
        free(number);
        free(weight);
        return -1;
    }
    sum = 0.0;
    for (offset = -radius; offset <= radius; offset++) {
        double tap = exp(-0.5 * ((double)offset / sigma) * ((double)offset / sigma));
        kernel[offset + radius] = tap;
        sum += tap;
    }
    for (offset = 0; offset < kernel_len; offset++)
        kernel[offset] /= sum;
    for (i = 0; i < count; i++) {
        double filled = isfinite(values[i]) ? values[i] : 0.0;
        double mask = isfinite(values[i]) ? 1.0 : 0.0;
        for (offset = -radius; offset <= radius; offset++) {
            int at = i + offset;
            if (at < 0 || at >= count)
                continue;
            number[at] += filled * kernel[offset + radius];
            weight[at] += mask * kernel[offset + radius];
        }
    }
    for (i = 0; i < count; i++)
        values[i] = weight[i] > 0.5 ? number[i] / weight[i] : nan("");
    free(kernel);
    free(number);
    free(weight);
    return 0;
}

int gauge_locate(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition,
    GaugeHit* hits, int capacity, int* written)
{
    double length = hypot(x1 - x0, y1 - y0);
    double step = 0.5;
    int count;
    double* ts = 0;
    double* xs = 0;
    double* ys = 0;
    double* values = 0;
    double* grad = 0;
    double dx, dy, spacing;
    int index;
    int found = 0;
    if (!written)
        return -1;
    *written = 0;
    if (length < 1.5)
        return 0;
    count = (int)(length / step) + 1;
    ts = (double*)malloc((size_t)count * sizeof(double));
    xs = (double*)malloc((size_t)count * sizeof(double));
    ys = (double*)malloc((size_t)count * sizeof(double));
    values = (double*)malloc((size_t)count * sizeof(double));
    grad = (double*)malloc((size_t)count * sizeof(double));
    if (!ts || !xs || !ys || !values || !grad)
        goto fail;
    dx = (x1 - x0) / length;
    dy = (y1 - y0) / length;
    for (index = 0; index < count; index++) {
        ts[index] = length * (double)index / (double)(count - 1);
        xs[index] = x0 + dx * ts[index];
        ys[index] = y0 + dy * ts[index];
        grad[index] = nan("");
    }
    spacing = ts[1] - ts[0];
    gauge_sample_line(gray, domain, width, height, x0, y0, dx, dy, ts, count, values);
    if (gauge_smooth(values, count, sigma, step) != 0)
        goto fail;
    for (index = 1; index < count - 1; index++) {
        if (isfinite(values[index - 1]) && isfinite(values[index + 1]))
            grad[index] = (values[index + 1] - values[index - 1]) / (2.0 * step);
    }
    for (index = 2; index < count - 2; index++) {
        double left = grad[index - 1];
        double mid = grad[index];
        double right = grad[index + 1];
        int positive;
        int negative;
        double denom;
        double delta;
        double at;
        int i0;
        int i1;
        double frac;
        if (!isfinite(left) || !isfinite(mid) || !isfinite(right))
            continue;
        positive = mid >= threshold && mid >= left && mid > right;
        negative = mid <= -threshold && mid <= left && mid < right;
        if (transition == 1 && !positive)
            continue;
        if (transition == 2 && !negative)
            continue;
        if (transition == 0 && !(positive || negative))
            continue;
        denom = left - 2.0 * mid + right;
        delta = fabs(denom) < 1e-9 ? 0.0 : 0.5 * (left - right) / denom;
        if (delta < -1.0)
            delta = -1.0;
        if (delta > 1.0)
            delta = 1.0;
        at = index + delta;
        i0 = (int)floor(at);
        i1 = i0 + 1 < count ? i0 + 1 : count - 1;
        frac = at - i0;
        if (hits && found < capacity) {
            hits[found].row = ys[i0] * (1.0 - frac) + ys[i1] * frac;
            hits[found].column = xs[i0] * (1.0 - frac) + xs[i1] * frac;
            hits[found].amplitude = mid;
            hits[found].distance = at * spacing;
        }
        found++;
    }
    *written = found;
    free(ts);
    free(xs);
    free(ys);
    free(values);
    free(grad);
    if (hits && found > capacity)
        return -2;
    return 0;
fail:
    free(ts);
    free(xs);
    free(ys);
    free(values);
    free(grad);
    return -1;
}

int gauge_hit_cmp(const void* left, const void* right)
{
    const GaugeHit* a = (const GaugeHit*)left;
    const GaugeHit* b = (const GaugeHit*)right;
    if (a->distance < b->distance)
        return -1;
    if (a->distance > b->distance)
        return 1;
    return 0;
}

/* select：0 全部、1 最強、2 第一個、3 最後一個。 */
int gauge_pick(GaugeHit* hits, int count, int select, GaugeHit* out, int* written)
{
    int index;
    int best = 0;
    if (!written)
        return -1;
    *written = 0;
    if (count <= 0)
        return 0;
    qsort(hits, (size_t)count, sizeof(GaugeHit), gauge_hit_cmp);
    if (select == 0) {
        if (out) {
            for (index = 0; index < count; index++)
                out[index] = hits[index];
        }
        *written = count;
        return 0;
    }
    if (select == 2)
        best = 0;
    else if (select == 3)
        best = count - 1;
    else {
        for (index = 1; index < count; index++) {
            if (fabs(hits[index].amplitude) > fabs(hits[best].amplitude))
                best = index;
        }
    }
    if (out)
        out[0] = hits[best];
    *written = 1;
    return 0;
}

int gauge_unit(double dx, double dy, double* ux, double* uy, double* length)
{
    double span = hypot(dx, dy);
    if (span < 1e-6)
        return -1;
    *ux = dx / span;
    *uy = dy / span;
    *length = span;
    return 0;
}

int gauge_buf_push(GaugeBuf* buf, double x, double y)
{
    double* grown;
    int next;
    if (buf->count + 2 > buf->capacity) {
        next = buf->capacity == 0 ? 32 : buf->capacity * 2;
        grown = (double*)realloc(buf->data, (size_t)next * sizeof(double));
        if (!grown)
            return -1;
        buf->data = grown;
        buf->capacity = next;
    }
    buf->data[buf->count++] = x;
    buf->data[buf->count++] = y;
    return 0;
}

int gauge_search_one(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition, int select,
    GaugeHit* picked, int* pick_n)
{
    double length = hypot(x1 - x0, y1 - y0);
    int room = (int)(length / 0.5) + 4;
    GaugeHit* raw;
    int raw_n = 0;
    int code;
    if (room < 8)
        room = 8;
    raw = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    if (!raw)
        return -1;
    code = gauge_locate(gray, domain, width, height, x0, y0, x1, y1, sigma, threshold, transition, raw, room, &raw_n);
    if (code == 0)
        code = gauge_pick(raw, raw_n, select, picked, pick_n);
    free(raw);
    return code;
}

static int gauge_along(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double tolerance, double sigma, double threshold, int transition, int select,
    GaugeBuf* points)
{
    double dx, dy, length, nx, ny;
    int count;
    int index;
    int choice = select == 0 ? 1 : select;
    if (gauge_unit(x1 - x0, y1 - y0, &dx, &dy, &length) != 0)
        return -1;
    nx = -dy;
    ny = dx;
    count = gauge_round_even(length / 3.5);
    if (count < 8)
        count = 8;
    if (count > 56)
        count = 56;
    for (index = 0; index < count; index++) {
        double t = length * ((double)index + 0.5) / (double)count;
        double cx = x0 + dx * t;
        double cy = y0 + dy * t;
        GaugeHit picked;
        int pick_n = 0;
        if (gauge_search_one(
                gray, domain, width, height,
                cx - nx * tolerance, cy - ny * tolerance,
                cx + nx * tolerance, cy + ny * tolerance,
                sigma, threshold, transition, choice, &picked, &pick_n) != 0)
            return -1;
        if (pick_n > 0 && gauge_buf_push(points, picked.column, picked.row) != 0)
            return -1;
    }
    return 0;
}

void gauge_shrink(double x0, double y0, double x1, double y1, double pixels, double* ox0, double* oy0, double* ox1, double* oy1)
{
    double dx, dy, length;
    if (gauge_unit(x1 - x0, y1 - y0, &dx, &dy, &length) != 0 || length <= pixels * 2.0 + 2.0) {
        *ox0 = x0;
        *oy0 = y0;
        *ox1 = x1;
        *oy1 = y1;
        return;
    }
    *ox0 = x0 + dx * pixels;
    *oy0 = y0 + dy * pixels;
    *ox1 = x1 - dx * pixels;
    *oy1 = y1 - dy * pixels;
}

static int gauge_svd_line(const double* points, int count, double nx, double ny, double* ox, double* oy, double* dx, double* dy)
{
    double cx = 0.0;
    double cy = 0.0;
    double xx = 0.0;
    double xy = 0.0;
    double yy = 0.0;
    double disc;
    double lambda;
    double vx;
    double vy;
    double norm;
    int index;
    if (count < 1)
        return -1;
    for (index = 0; index < count; index++) {
        cx += points[index * 2];
        cy += points[index * 2 + 1];
    }
    cx /= count;
    cy /= count;
    for (index = 0; index < count; index++) {
        double px = points[index * 2] - cx;
        double py = points[index * 2 + 1] - cy;
        xx += px * px;
        xy += px * py;
        yy += py * py;
    }
    disc = sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy);
    lambda = 0.5 * (xx + yy + disc);
    if (sqrt(lambda) < 1e-6)
        return -1;
    if (fabs(xy) > 1e-15 || fabs(lambda - yy) > 1e-15) {
        vx = lambda - yy;
        vy = xy;
        if (fabs(vx) < 1e-15 && fabs(vy) < 1e-15) {
            vx = xy;
            vy = lambda - xx;
        }
    } else if (xx >= yy) {
        vx = 1.0;
        vy = 0.0;
    } else {
        vx = 0.0;
        vy = 1.0;
    }
    norm = hypot(vx, vy);
    if (norm < 1e-15)
        return -1;
    vx /= norm;
    vy /= norm;
    if (vx * nx + vy * ny < 0.0) {
        vx = -vx;
        vy = -vy;
    }
    *ox = cx;
    *oy = cy;
    *dx = vx;
    *dy = vy;
    return 0;
}

int gauge_refit_line(const double* points, int count, double nx, double ny, double* ox, double* oy, double* dx, double* dy, int* used)
{
    double* kept;
    int kept_n = 0;
    int index;
    if (gauge_svd_line(points, count, nx, ny, ox, oy, dx, dy) != 0)
        return -1;
    kept = (double*)malloc((size_t)count * 2 * sizeof(double));
    if (!kept)
        return -1;
    for (index = 0; index < count; index++) {
        double dist = fabs((points[index * 2] - *ox) * (*dy) - (points[index * 2 + 1] - *oy) * (*dx));
        if (dist <= 2.0) {
            kept[kept_n * 2] = points[index * 2];
            kept[kept_n * 2 + 1] = points[index * 2 + 1];
            kept_n++;
        }
    }
    if (kept_n >= 2 && kept_n < count) {
        if (gauge_svd_line(kept, kept_n, nx, ny, ox, oy, dx, dy) != 0) {
            free(kept);
            return -1;
        }
        *used = kept_n;
    } else {
        *used = count;
    }
    free(kept);
    return 0;
}

void gauge_project(double ox, double oy, double dx, double dy, double x, double y, double* px, double* py)
{
    double t = (x - ox) * dx + (y - oy) * dy;
    *px = ox + dx * t;
    *py = oy + dy * t;
}

static int gauge_solve3(double a[3][3], double b[3], double x[3])
{
    int i, j, k, pivot;
    for (i = 0; i < 3; i++) {
        pivot = i;
        for (j = i + 1; j < 3; j++) {
            if (fabs(a[j][i]) > fabs(a[pivot][i]))
                pivot = j;
        }
        if (fabs(a[pivot][i]) < 1e-18)
            return -1;
        if (pivot != i) {
            for (k = 0; k < 3; k++) {
                double swap = a[i][k];
                a[i][k] = a[pivot][k];
                a[pivot][k] = swap;
            }
            {
                double swap = b[i];
                b[i] = b[pivot];
                b[pivot] = swap;
            }
        }
        for (j = i + 1; j < 3; j++) {
            double factor = a[j][i] / a[i][i];
            for (k = i; k < 3; k++)
                a[j][k] -= factor * a[i][k];
            b[j] -= factor * b[i];
        }
    }
    for (i = 2; i >= 0; i--) {
        double sum = b[i];
        for (j = i + 1; j < 3; j++)
            sum -= a[i][j] * x[j];
        x[i] = sum / a[i][i];
    }
    return isfinite(x[0]) && isfinite(x[1]) && isfinite(x[2]) ? 0 : -1;
}

static int gauge_fit_circle(const double* points, int count, double guess_row, double guess_col, double guess_radius, double* row, double* col, double* radius)
{
    double cx = guess_col;
    double cy = guess_row;
    double rad = guess_radius;
    int iter;
    int index;
    for (iter = 0; iter < 12; iter++) {
        double ata[3][3] = {{0}};
        double atb[3] = {0};
        double step[3] = {0};
        double move;
        for (index = 0; index < count; index++) {
            double dx = points[index * 2] - cx;
            double dy = points[index * 2 + 1] - cy;
            double dist = hypot(dx, dy);
            double jac[3];
            double residual;
            int r, c;
            if (dist < 1e-6)
                dist = 1e-6;
            residual = dist - rad;
            jac[0] = -dx / dist;
            jac[1] = -dy / dist;
            jac[2] = -1.0;
            for (r = 0; r < 3; r++) {
                atb[r] += jac[r] * residual;
                for (c = 0; c < 3; c++)
                    ata[r][c] += jac[r] * jac[c];
            }
        }
        if (gauge_solve3(ata, atb, step) != 0)
            break;
        move = hypot(step[0], step[1]);
        if (move > 6.0) {
            step[0] *= 6.0 / move;
            step[1] *= 6.0 / move;
            step[2] *= 6.0 / move;
            move = 6.0;
        }
        cx -= step[0];
        cy -= step[1];
        rad = fmax(0.5, rad - step[2]);
        if (move < 1e-4 && fabs(step[2]) < 1e-4)
            break;
    }
    *row = cy;
    *col = cx;
    *radius = rad;
    return 0;
}

static void gauge_clamp_center(double row, double col, double nominal_row, double nominal_col, double tolerance, double* out_row, double* out_col)
{
    double dr = row - nominal_row;
    double dc = col - nominal_col;
    double dist = hypot(dr, dc);
    if (dist <= tolerance || dist < 1e-9) {
        *out_row = row;
        *out_col = col;
        return;
    }
    *out_row = nominal_row + dr * (tolerance / dist);
    *out_col = nominal_col + dc * (tolerance / dist);
}

int gauge_refit_circle(
    const double* points, int count, double row, double col, double radius, double tolerance,
    double* out_row, double* out_col, double* out_radius, double* kept, int* used)
{
    double fitted_row, fitted_col, fitted_radius;
    int kept_n = 0;
    int index;
    gauge_fit_circle(points, count, row, col, radius, &fitted_row, &fitted_col, &fitted_radius);
    for (index = 0; index < count; index++) {
        double dist = hypot(points[index * 2] - fitted_col, points[index * 2 + 1] - fitted_row);
        if (fabs(dist - fitted_radius) <= 2.0) {
            kept[kept_n * 2] = points[index * 2];
            kept[kept_n * 2 + 1] = points[index * 2 + 1];
            kept_n++;
        }
    }
    if (kept_n >= 3 && kept_n < count)
        gauge_fit_circle(kept, kept_n, fitted_row, fitted_col, fitted_radius, &fitted_row, &fitted_col, &fitted_radius);
    else {
        kept_n = count;
        memcpy(kept, points, (size_t)count * 2 * sizeof(double));
    }
    gauge_clamp_center(fitted_row, fitted_col, row, col, tolerance, &fitted_row, &fitted_col);
    if (fitted_radius < radius - tolerance)
        fitted_radius = radius - tolerance;
    if (fitted_radius > radius + tolerance)
        fitted_radius = radius + tolerance;
    *out_row = fitted_row;
    *out_col = fitted_col;
    *out_radius = fitted_radius;
    *used = kept_n;
    return 0;
}

static int gauge_circle_points(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double col, double radius, double tolerance, double sigma, double threshold, int transition, int select,
    GaugeBuf* points)
{
    int count = gauge_round_even(GAUGE_TAU * radius / 4.0);
    int choice = select == 0 ? 1 : select;
    int index;
    double inner = fmax(0.0, radius - tolerance);
    double outer = radius + tolerance;
    if (count < 24)
        count = 24;
    if (count > 72)
        count = 72;
    for (index = 0; index < count; index++) {
        double angle = GAUGE_TAU * (double)index / (double)count;
        double dx = cos(angle);
        double dy = sin(angle);
        GaugeHit picked;
        int pick_n = 0;
        if (gauge_search_one(
                gray, domain, width, height,
                col + dx * inner, row + dy * inner,
                col + dx * outer, row + dy * outer,
                sigma, threshold, transition, choice, &picked, &pick_n) != 0)
            return -1;
        if (pick_n > 0 && gauge_buf_push(points, picked.column, picked.row) != 0)
            return -1;
    }
    return 0;
}

int gauge_ready(const uint8_t* gray, int width, int height, double sigma, double threshold, int transition, int select)
{
    int pixels;
    if (!gray || gauge_pixels(width, height, &pixels) != 0)
        return -1;
    if (sigma < 0.0 || threshold < 0.0)
        return -1;
    if (transition < 0 || transition > 2 || select < 0 || select > 3)
        return -1;
    return 0;
}

/* 沿一條搜尋線找次像素邊緣，再依 Select 留下要的點。 */
int vizion_gauge_point(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row1, double column1, double row2, double column2,
    double sigma, double threshold, int transition, int select,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written)
{
    GaugeHit* raw;
    GaugeHit* picked;
    int raw_n = 0;
    int pick_n = 0;
    int index;
    int code;
    if (!written || gauge_ready(gray, width, height, sigma, threshold, transition, select) != 0)
        return -1;
    {
        double length = hypot(column2 - column1, row2 - row1);
        int room = (int)(length / 0.5) + 4;
        if (room < 8)
            room = 8;
        raw = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
        picked = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
        if (!raw || !picked) {
            free(raw);
            free(picked);
            return -1;
        }
        code = gauge_locate(gray, domain, width, height, column1, row1, column2, row2, sigma, threshold, transition, raw, room, &raw_n);
    }
    if (code != 0 || gauge_pick(raw, raw_n, select, picked, &pick_n) != 0 || pick_n < 1) {
        free(raw);
        free(picked);
        return -1;
    }
    if (out_rows) {
        if (pick_n > capacity) {
            free(raw);
            free(picked);
            *written = pick_n;
            return -2;
        }
        for (index = 0; index < pick_n; index++) {
            out_rows[index] = picked[index].row;
            out_columns[index] = picked[index].column;
            out_amps[index] = picked[index].amplitude;
            out_dists[index] = picked[index].distance;
        }
    }
    *written = pick_n;
    free(raw);
    free(picked);
    return 0;
}

/* 沿名義直線放垂直搜尋線，取邊緣後擬合直線。 */
int vizion_gauge_line(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row1, double column1, double row2, double column2, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row1, double* out_column1, double* out_row2, double* out_column2, double* out_angle, int* used)
{
    GaugeBuf points = {0};
    double dx, dy, length;
    double sx0, sy0, sx1, sy1;
    double ox, oy, dirx, diry;
    double startx, starty, endx, endy;
    int kept = 0;
    if (!out_row1 || !out_column1 || !out_row2 || !out_column2 || !out_angle || !used)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, transition, select) != 0 || !(tolerance >= 1.0))
        return -1;
    if (gauge_unit(column2 - column1, row2 - row1, &dx, &dy, &length) != 0)
        return -1;
    gauge_shrink(column1, row1, column2, row2, fmin(4.0, length * 0.08), &sx0, &sy0, &sx1, &sy1);
    if (gauge_along(gray, domain, width, height, sx0, sy0, sx1, sy1, tolerance, sigma, threshold, transition, select, &points) != 0) {
        free(points.data);
        return -1;
    }
    if (points.count / 2 < 2 || gauge_refit_line(points.data, points.count / 2, dx, dy, &ox, &oy, &dirx, &diry, &kept) != 0) {
        free(points.data);
        return -1;
    }
    gauge_project(ox, oy, dirx, diry, column1, row1, &startx, &starty);
    gauge_project(ox, oy, dirx, diry, column2, row2, &endx, &endy);
    *out_row1 = starty;
    *out_column1 = startx;
    *out_row2 = endy;
    *out_column2 = endx;
    *out_angle = atan2(diry, dirx);
    *used = kept;
    free(points.data);
    return 0;
}

/* 繞名義圓由內往外找邊，再做幾何圓擬合。 */
int vizion_gauge_circle(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row, double* out_column, double* out_radius, int* used)
{
    GaugeBuf points = {0};
    double* kept;
    int kept_n = 0;
    if (!out_row || !out_column || !out_radius || !used)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, transition, select) != 0 || !(tolerance >= 1.0) || !(radius >= 1.0))
        return -1;
    if (gauge_circle_points(gray, domain, width, height, row, column, radius, tolerance, sigma, threshold, transition, select, &points) != 0) {
        free(points.data);
        return -1;
    }
    if (points.count / 2 < 3) {
        free(points.data);
        return -1;
    }
    kept = (double*)malloc((size_t)points.count * sizeof(double));
    if (!kept) {
        free(points.data);
        return -1;
    }
    gauge_refit_circle(points.data, points.count / 2, row, column, radius, tolerance, out_row, out_column, out_radius, kept, &kept_n);
    *used = kept_n;
    free(kept);
    free(points.data);
    return 0;
}

static int gauge_intersect(double ox1, double oy1, double dx1, double dy1, double ox2, double oy2, double dx2, double dy2, double* x, double* y)
{
    double det = dx1 * dy2 - dy1 * dx2;
    double t;
    if (fabs(det) < 1e-8)
        return -1;
    t = ((ox2 - ox1) * dy2 - (oy2 - oy1) * dx2) / det;
    *x = ox1 + dx1 * t;
    *y = oy1 + dy1 * t;
    return 0;
}

static int gauge_side_line(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* ox, double* oy, double* dx, double* dy, int* used)
{
    GaugeBuf points = {0};
    double cut = hypot(x1 - x0, y1 - y0) * 0.12;
    double sx0, sy0, sx1, sy1;
    double ux, uy, length;
    gauge_shrink(x0, y0, x1, y1, cut, &sx0, &sy0, &sx1, &sy1);
    if (gauge_along(gray, domain, width, height, sx0, sy0, sx1, sy1, tolerance, sigma, threshold, transition, select, &points) != 0) {
        free(points.data);
        return -1;
    }
    if (points.count / 2 < 2 || gauge_unit(x1 - x0, y1 - y0, &ux, &uy, &length) != 0) {
        free(points.data);
        return -1;
    }
    if (gauge_refit_line(points.data, points.count / 2, ux, uy, ox, oy, dx, dy, used) != 0) {
        free(points.data);
        return -1;
    }
    free(points.data);
    return 0;
}

/* 矩形四邊各自擬合直線，交點決定中心、方向與半長。 */
int vizion_gauge_rectangle(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row, double* out_column, double* out_phi, double* out_length1, double* out_length2, int* used,
    double* out_corners)
{
    double ux = cos(phi);
    double uy = sin(phi);
    double vx = -sin(phi);
    double vy = cos(phi);
    double corners[8];
    double lines[16];
    double fitted[8];
    double centerx, centery, uxx, uyy, vxx, vyy;
    int used_sum = 0;
    int index;
    int signs[8] = {1, 1, -1, 1, -1, -1, 1, -1};
    if (!out_row || !out_column || !out_phi || !out_length1 || !out_length2 || !used)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, transition, select) != 0 || !(tolerance >= 1.0) || !(length1 >= 1.0) || !(length2 >= 1.0))
        return -1;
    for (index = 0; index < 4; index++) {
        corners[index * 2] = column + signs[index * 2] * length1 * ux + signs[index * 2 + 1] * length2 * vx;
        corners[index * 2 + 1] = row + signs[index * 2] * length1 * uy + signs[index * 2 + 1] * length2 * vy;
    }
    for (index = 0; index < 4; index++) {
        int next = (index + 1) % 4;
        int kept = 0;
        if (gauge_side_line(
                gray, domain, width, height,
                corners[index * 2], corners[index * 2 + 1], corners[next * 2], corners[next * 2 + 1],
                tolerance, sigma, threshold, transition, select,
                &lines[index * 4], &lines[index * 4 + 1], &lines[index * 4 + 2], &lines[index * 4 + 3], &kept) != 0)
            return -1;
        used_sum += kept;
    }
    for (index = 0; index < 4; index++) {
        int prev = (index + 3) % 4;
        if (gauge_intersect(
                lines[prev * 4], lines[prev * 4 + 1], lines[prev * 4 + 2], lines[prev * 4 + 3],
                lines[index * 4], lines[index * 4 + 1], lines[index * 4 + 2], lines[index * 4 + 3],
                &fitted[index * 2], &fitted[index * 2 + 1]) != 0)
            return -1;
    }
    centerx = (fitted[0] + fitted[2] + fitted[4] + fitted[6]) / 4.0;
    centery = (fitted[1] + fitted[3] + fitted[5] + fitted[7]) / 4.0;
    uxx = (fitted[0] + fitted[6]) / 2.0 - centerx;
    uyy = (fitted[1] + fitted[7]) / 2.0 - centery;
    vxx = (fitted[0] + fitted[2]) / 2.0 - centerx;
    vyy = (fitted[1] + fitted[3]) / 2.0 - centery;
    if (uxx * ux + uyy * uy < 0.0) {
        uxx = -uxx;
        uyy = -uyy;
    }
    *out_row = centery;
    *out_column = centerx;
    *out_phi = atan2(uyy, uxx);
    *out_length1 = hypot(uxx, uyy);
    *out_length2 = hypot(vxx, vyy);
    *used = used_sum;
    if (out_corners)
        memcpy(out_corners, fitted, sizeof(fitted));
    return 0;
}

static int gauge_arc_points(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double col, double radius, double start, double extent, double tolerance,
    double sigma, double threshold, int transition, int select, double margin, GaugeBuf* points)
{
    int count = gauge_round_even(fabs(extent) * radius / 4.0);
    int choice = select == 0 ? 1 : select;
    int index;
    double inner = fmax(0.0, radius - tolerance);
    double outer = radius + tolerance;
    if (count < 8)
        count = 8;
    if (count > 48)
        count = 48;
    for (index = 0; index < count; index++) {
        double angle = start + extent * (margin + (1.0 - 2.0 * margin) * ((double)index + 0.5) / (double)count);
        double dx = cos(angle);
        double dy = sin(angle);
        GaugeHit picked;
        int pick_n = 0;
        if (gauge_search_one(
                gray, domain, width, height,
                col + dx * inner, row + dy * inner,
                col + dx * outer, row + dy * outer,
                sigma, threshold, transition, choice, &picked, &pick_n) != 0)
            return -1;
        if (pick_n > 0 && gauge_buf_push(points, picked.column, picked.row) != 0)
            return -1;
    }
    return 0;
}

static int gauge_radial_points(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double col, double radius1, double radius2, double angle, double tolerance,
    double sigma, double threshold, int transition, int select, GaugeBuf* points)
{
    double span = radius2 - radius1;
    double near = radius1 + span * 0.15;
    double far = radius2 - span * 0.15;
    double dx = cos(angle);
    double dy = sin(angle);
    double tx = -dy;
    double ty = dx;
    double length = far - near;
    int count = gauge_round_even(length / 3.5);
    int choice = select == 0 ? 1 : select;
    int index;
    if (count < 6)
        count = 6;
    if (count > 24)
        count = 24;
    for (index = 0; index < count; index++) {
        double radius = near + length * ((double)index + 0.5) / (double)count;
        double cx = col + dx * radius;
        double cy = row + dy * radius;
        GaugeHit picked;
        int pick_n = 0;
        if (gauge_search_one(
                gray, domain, width, height,
                cx - tx * tolerance, cy - ty * tolerance,
                cx + tx * tolerance, cy + ty * tolerance,
                sigma, threshold, transition, choice, &picked, &pick_n) != 0)
            return -1;
        if (pick_n > 0 && gauge_buf_push(points, picked.column, picked.row) != 0)
            return -1;
    }
    return 0;
}

static int gauge_cmp_double(const void* left, const void* right)
{
    double a = *(const double*)left;
    double b = *(const double*)right;
    if (a < b)
        return -1;
    if (a > b)
        return 1;
    return 0;
}

static double gauge_median_radius(const double* points, int count, double row, double col)
{
    double* dists = (double*)malloc((size_t)count * sizeof(double));
    double value;
    int index;
    if (!dists || count < 1) {
        free(dists);
        return 0.0;
    }
    for (index = 0; index < count; index++)
        dists[index] = hypot(points[index * 2] - col, points[index * 2 + 1] - row);
    qsort(dists, (size_t)count, sizeof(double), gauge_cmp_double);
    if (count & 1)
        value = dists[count / 2];
    else
        value = 0.5 * (dists[count / 2 - 1] + dists[count / 2]);
    free(dists);
    return value;
}

static double gauge_mean_angle(const double* points, int count, double row, double col)
{
    double sine = 0.0;
    double cosine = 0.0;
    int index;
    for (index = 0; index < count; index++) {
        double angle = atan2(points[index * 2 + 1] - row, points[index * 2] - col);
        sine += sin(angle);
        cosine += cos(angle);
    }
    return atan2(sine, cosine);
}

/* 扇形量內弧、外弧和兩條半徑，再用外弧擬合圓心。 */
int vizion_gauge_wedge(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius1, double radius2, double angle_start, double angle_extent, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row, double* out_column, double* out_radius1, double* out_radius2, double* out_start, double* out_extent, int* used)
{
    GaugeBuf outer = {0};
    GaugeBuf inner = {0};
    GaugeBuf begin = {0};
    GaugeBuf end = {0};
    double* kept = 0;
    double fitted_row, fitted_col, fitted_radius;
    int kept_n = 0;
    double angle0, angle1, sweep;
    int code = -1;
    if (!out_row || !out_column || !out_radius1 || !out_radius2 || !out_start || !out_extent || !used)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, transition, select) != 0 || !(tolerance >= 1.0) || !(radius1 >= 1.0) || !(radius2 >= 0.0))
        return -1;
    if (radius2 <= radius1)
        return -1;
    if (fabs(angle_extent) < 0.05 || fabs(angle_extent) > GAUGE_TAU - 0.05)
        return -1;
    if (gauge_arc_points(gray, domain, width, height, row, column, radius2, angle_start, angle_extent, tolerance, sigma, threshold, transition, select, 0.08, &outer) != 0)
        goto done;
    if (gauge_arc_points(gray, domain, width, height, row, column, radius1, angle_start, angle_extent, tolerance, sigma, threshold, transition, select, 0.08, &inner) != 0)
        goto done;
    if (outer.count / 2 < 3 || inner.count / 2 < 3)
        goto done;
    if (gauge_radial_points(gray, domain, width, height, row, column, radius1, radius2, angle_start, tolerance, sigma, threshold, transition, select, &begin) != 0)
        goto done;
    if (gauge_radial_points(gray, domain, width, height, row, column, radius1, radius2, angle_start + angle_extent, tolerance, sigma, threshold, transition, select, &end) != 0)
        goto done;
    if (begin.count / 2 < 2 || end.count / 2 < 2)
        goto done;
    kept = (double*)malloc((size_t)outer.count * sizeof(double));
    if (!kept)
        goto done;
    gauge_refit_circle(outer.data, outer.count / 2, row, column, radius2, tolerance, &fitted_row, &fitted_col, &fitted_radius, kept, &kept_n);
    angle0 = gauge_mean_angle(begin.data, begin.count / 2, fitted_row, fitted_col);
    angle1 = gauge_mean_angle(end.data, end.count / 2, fitted_row, fitted_col);
    if (angle_extent >= 0.0)
        sweep = fmod(angle1 - angle0, GAUGE_TAU);
    else
        sweep = -fmod(angle0 - angle1, GAUGE_TAU);
    if (sweep < 0.0 && angle_extent >= 0.0)
        sweep += GAUGE_TAU;
    if (sweep > 0.0 && angle_extent < 0.0)
        sweep -= GAUGE_TAU;
    *out_row = fitted_row;
    *out_column = fitted_col;
    *out_radius1 = gauge_median_radius(inner.data, inner.count / 2, fitted_row, fitted_col);
    *out_radius2 = gauge_median_radius(kept, kept_n, fitted_row, fitted_col);
    *out_start = angle0;
    *out_extent = sweep;
    *used = kept_n + inner.count / 2 + begin.count / 2 + end.count / 2;
    code = 0;
done:
    free(outer.data);
    free(inner.data);
    free(begin.data);
    free(end.data);
    free(kept);
    return code;
}

/* 多邊形每邊擬合直線，相鄰邊相交成頂點。 */
int vizion_gauge_polygon(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    const double* rows, const double* columns, int count, double tolerance,
    double sigma, double threshold, int transition, int select, int closed,
    double* out_rows, double* out_columns, int capacity, int* out_count, int* used)
{
    double* verts_r;
    double* verts_c;
    double* lines;
    int n;
    int edge_count;
    int index;
    int used_sum = 0;
    int vertex_count;
    if (!rows || !columns || !out_count || !used || count < 2)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, transition, select) != 0 || !(tolerance >= 1.0))
        return -1;
    n = count;
    if (n >= 2 && fabs(rows[0] - rows[n - 1]) < 1e-3 && fabs(columns[0] - columns[n - 1]) < 1e-3) {
        n -= 1;
        closed = 1;
    }
    if (n < (closed ? 3 : 2))
        return -1;
    edge_count = closed ? n : n - 1;
    vertex_count = closed ? n : n;
    lines = (double*)malloc((size_t)edge_count * 4 * sizeof(double));
    verts_r = (double*)malloc((size_t)vertex_count * sizeof(double));
    verts_c = (double*)malloc((size_t)vertex_count * sizeof(double));
    if (!lines || !verts_r || !verts_c) {
        free(lines);
        free(verts_r);
        free(verts_c);
        return -1;
    }
    for (index = 0; index < edge_count; index++) {
        int next = (index + 1) % n;
        int kept = 0;
        if (gauge_side_line(
                gray, domain, width, height,
                columns[index], rows[index], columns[next], rows[next],
                tolerance, sigma, threshold, transition, select,
                &lines[index * 4], &lines[index * 4 + 1], &lines[index * 4 + 2], &lines[index * 4 + 3], &kept) != 0) {
            free(lines);
            free(verts_r);
            free(verts_c);
            return -1;
        }
        used_sum += kept;
    }
    if (closed) {
        for (index = 0; index < edge_count; index++) {
            int prev = (index + edge_count - 1) % edge_count;
            double x, y;
            if (gauge_intersect(
                    lines[prev * 4], lines[prev * 4 + 1], lines[prev * 4 + 2], lines[prev * 4 + 3],
                    lines[index * 4], lines[index * 4 + 1], lines[index * 4 + 2], lines[index * 4 + 3],
                    &x, &y) != 0) {
                x = columns[index];
                y = rows[index];
            }
            verts_c[index] = x;
            verts_r[index] = y;
        }
    } else {
        double x, y;
        gauge_project(lines[0], lines[1], lines[2], lines[3], columns[0], rows[0], &x, &y);
        verts_c[0] = x;
        verts_r[0] = y;
        for (index = 1; index < edge_count; index++) {
            if (gauge_intersect(
                    lines[(index - 1) * 4], lines[(index - 1) * 4 + 1], lines[(index - 1) * 4 + 2], lines[(index - 1) * 4 + 3],
                    lines[index * 4], lines[index * 4 + 1], lines[index * 4 + 2], lines[index * 4 + 3],
                    &x, &y) != 0) {
                x = columns[index];
                y = rows[index];
            }
            verts_c[index] = x;
            verts_r[index] = y;
        }
        gauge_project(lines[(edge_count - 1) * 4], lines[(edge_count - 1) * 4 + 1], lines[(edge_count - 1) * 4 + 2], lines[(edge_count - 1) * 4 + 3], columns[n - 1], rows[n - 1], &x, &y);
        verts_c[n - 1] = x;
        verts_r[n - 1] = y;
    }
    *out_count = vertex_count;
    *used = used_sum;
    if (out_rows && out_columns) {
        if (vertex_count > capacity) {
            free(lines);
            free(verts_r);
            free(verts_c);
            return -2;
        }
        memcpy(out_rows, verts_r, (size_t)vertex_count * sizeof(double));
        memcpy(out_columns, verts_c, (size_t)vertex_count * sizeof(double));
    }
    free(lines);
    free(verts_r);
    free(verts_c);
    return 0;
}

/* 兩點歐氏距離，座標是列與行。 */
int vizion_distance_pp(double row1, double column1, double row2, double column2, double* distance)
{
    if (!distance)
        return -1;
    *distance = hypot(row2 - row1, column2 - column1);
    return 0;
}

/* 點到無限長直線的垂直距離。兩點重疊時失敗。 */
int vizion_distance_pl(double row, double column, double row1, double column1, double row2, double column2, double* distance)
{
    double dx, dy, length;
    if (!distance)
        return -1;
    if (gauge_unit(column2 - column1, row2 - row1, &dx, &dy, &length) != 0)
        return -1;
    *distance = fabs((column - column1) * dy - (row - row1) * dx);
    return 0;
}

/* 點到線段的距離。垂足在線段外時改量較近端點。 */
int vizion_distance_ps(double row, double column, double row1, double column1, double row2, double column2, double* distance)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double length2 = drow * drow + dcol * dcol;
    double scale;
    double proj_row;
    double proj_col;
    if (!distance)
        return -1;
    if (length2 < 1e-12) {
        *distance = hypot(row - row1, column - column1);
        return 0;
    }
    scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
    if (scale < 0.0) {
        proj_row = row1;
        proj_col = column1;
    } else if (scale > 1.0) {
        proj_row = row2;
        proj_col = column2;
    } else {
        proj_row = row1 + scale * drow;
        proj_col = column1 + scale * dcol;
    }
    *distance = hypot(row - proj_row, column - proj_col);
    return 0;
}

/* 區域行程裡最近像素到無限長直線的垂直距離。 */
int vizion_distance_lr(
    const int* rows, const int* columns, const int* lengths, int run_count,
    double row1, double column1, double row2, double column2, double* distance)
{
    double dx, dy, length;
    double best = 0.0;
    int found = 0;
    int run;
    if (!distance || run_count < 0 || (run_count > 0 && (!rows || !columns || !lengths)))
        return -1;
    if (gauge_unit(column2 - column1, row2 - row1, &dx, &dy, &length) != 0)
        return -1;
    for (run = 0; run < run_count; run++) {
        int column;
        if (lengths[run] < 1)
            continue;
        for (column = columns[run]; column < columns[run] + lengths[run]; column++) {
            double dist = fabs(((double)column - column1) * dy - ((double)rows[run] - row1) * dx);
            if (!found || dist < best) {
                best = dist;
                found = 1;
            }
        }
    }
    if (!found)
        return -1;
    *distance = best;
    return 0;
}

/* 點到線段的距離，線長用 hypot，和區域／輪廓量測的 Python 公式相同。兩點重疊時失敗。 */
static int gauge_point_on_segment(
    double row, double column, double row1, double column1, double row2, double column2, double* distance)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double length = hypot(drow, dcol);
    double scale;
    if (length < 1e-6)
        return -1;
    scale = ((row - row1) * drow + (column - column1) * dcol) / (length * length);
    if (scale < 0.0)
        scale = 0.0;
    else if (scale > 1.0)
        scale = 1.0;
    *distance = hypot(row - (row1 + scale * drow), column - (column1 + scale * dcol));
    return 0;
}

/* 點到線段的距離。線段退化時改量起點，投影參數不先夾住。 */
static double gauge_point_gap(double row, double column, double row1, double column1, double row2, double column2)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double length2 = drow * drow + dcol * dcol;
    double scale;
    double proj_row = row1;
    double proj_col = column1;
    if (length2 >= 1e-12) {
        scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
        if (scale < 0.0) {
            proj_row = row1;
            proj_col = column1;
        } else if (scale > 1.0) {
            proj_row = row2;
            proj_col = column2;
        } else {
            proj_row = row1 + scale * drow;
            proj_col = column1 + scale * dcol;
        }
    }
    return hypot(row - proj_row, column - proj_col);
}

/* 三點的有向面積，用來判斷兩段是否分居兩側。 */
static double gauge_side(double orow, double ocol, double arow, double acol, double brow, double bcol)
{
    return (arow - orow) * (bcol - ocol) - (acol - ocol) * (brow - orow);
}

/* 兩線段是否嚴格相交。端點相碰或共線重疊不算。 */
static int gauge_segments_cross(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4)
{
    double left = gauge_side(row1, column1, row2, column2, row3, column3);
    double right = gauge_side(row1, column1, row2, column2, row4, column4);
    double start = gauge_side(row3, column3, row4, column4, row1, column1);
    double end = gauge_side(row3, column3, row4, column4, row2, column2);
    return left * right < 0.0 && start * end < 0.0;
}

/* 區域行程裡最近像素到線段的距離。垂足在線段外時改量端點。 */
int vizion_distance_sr(
    const int* rows, const int* columns, const int* lengths, int run_count,
    double row1, double column1, double row2, double column2, double* distance)
{
    double best = 0.0;
    int found = 0;
    int run;
    if (!distance || run_count < 0 || (run_count > 0 && (!rows || !columns || !lengths)))
        return -1;
    if (hypot(row2 - row1, column2 - column1) < 1e-6)
        return -1;
    for (run = 0; run < run_count; run++) {
        int column;
        if (lengths[run] < 1)
            continue;
        for (column = columns[run]; column < columns[run] + lengths[run]; column++) {
            double dist = 0.0;
            if (gauge_point_on_segment((double)rows[run], (double)column, row1, column1, row2, column2, &dist) != 0)
                return -1;
            if (!found || dist < best || dist != dist) {
                best = dist;
                found = 1;
            }
        }
    }
    if (!found)
        return -1;
    *distance = best;
    return 0;
}

/* 輪廓點到無限長直線的最短垂直距離。少於兩點時失敗。 */
int vizion_distance_lc(
    const double* rows, const double* columns, int count,
    double row1, double column1, double row2, double column2, double* distance)
{
    double dx, dy, length;
    double best = 0.0;
    int index;
    if (!distance || !rows || !columns || count < 2)
        return -1;
    if (gauge_unit(column2 - column1, row2 - row1, &dx, &dy, &length) != 0)
        return -1;
    for (index = 0; index < count; index++) {
        double dist = fabs((columns[index] - column1) * dy - (rows[index] - row1) * dx);
        if (index == 0 || dist < best || dist != dist)
            best = dist;
    }
    *distance = best;
    return 0;
}

/* 折線到線段的最短距離。嚴格相交是 0，不會把輪廓封閉。 */
int vizion_distance_sc(
    const double* rows, const double* columns, int count,
    double row1, double column1, double row2, double column2, double* distance)
{
    double best = 0.0;
    int index;
    if (!distance || !rows || !columns || count < 2)
        return -1;
    if (gauge_point_on_segment(rows[0], columns[0], row1, column1, row2, column2, &best) != 0)
        return -1;
    for (index = 1; index < count; index++) {
        double dist = 0.0;
        if (gauge_point_on_segment(rows[index], columns[index], row1, column1, row2, column2, &dist) != 0)
            return -1;
        if (dist < best || dist != dist)
            best = dist;
    }
    for (index = 0; index + 1 < count; index++) {
        if (gauge_segments_cross(row1, column1, row2, column2, rows[index], columns[index], rows[index + 1], columns[index + 1])) {
            *distance = 0.0;
            return 0;
        }
    }
    for (index = 0; index + 1 < count; index++) {
        double first = 0.0;
        double second = 0.0;
        if (gauge_point_on_segment(row1, column1, rows[index], columns[index], rows[index + 1], columns[index + 1], &first) != 0)
            return -1;
        if (gauge_point_on_segment(row2, column2, rows[index], columns[index], rows[index + 1], columns[index + 1], &second) != 0)
            return -1;
        if (first < best || first != first)
            best = first;
        if (second < best || second != second)
            best = second;
    }
    *distance = best;
    return 0;
}

/* 兩條線段的最短距離。嚴格相交是 0；端點落在另一段上時也是 0。 */
int vizion_distance_ss(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4, double* distance)
{
    double gap;
    if (!distance)
        return -1;
    if (gauge_segments_cross(row1, column1, row2, column2, row3, column3, row4, column4)) {
        *distance = 0.0;
        return 0;
    }
    gap = gauge_point_gap(row1, column1, row3, column3, row4, column4);
    /* 和 Python min 一樣：後面的 NaN 不會蓋掉前面的有限值。 */
    {
        double next = gauge_point_gap(row2, column2, row3, column3, row4, column4);
        if (next < gap)
            gap = next;
        next = gauge_point_gap(row3, column3, row1, column1, row2, column2);
        if (next < gap)
            gap = next;
        next = gauge_point_gap(row4, column4, row1, column1, row2, column2);
        if (next < gap)
            gap = next;
    }
    *distance = gap;
    return 0;
}

/* 點在無限長直線上的垂足。兩點重合時垂足就是那個點。 */
int vizion_projection_pl(
    double row, double column, double row1, double column1, double row2, double column2,
    double* row_proj, double* column_proj)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double length2 = drow * drow + dcol * dcol;
    double scale;
    if (!row_proj || !column_proj)
        return -1;
    if (length2 < 1e-12) {
        *row_proj = row1;
        *column_proj = column1;
        return 0;
    }
    scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
    *row_proj = row1 + scale * drow;
    *column_proj = column1 + scale * dcol;
    return 0;
}

/* 點到圓周的距離。半徑取絕對值，點在圓內仍回傳正距離。 */
int vizion_distance_pc(double row, double column, double center_row, double center_col, double radius, double* distance)
{
    if (!distance)
        return -1;
    *distance = fabs(hypot(row - center_row, column - center_col) - fabs(radius));
    return 0;
}

/* 兩直線較小的夾角，範圍 0 到 π/2。方向相反視為平行。 */
int vizion_angle_ll(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4, double* angle)
{
    double ax, ay, alen, bx, by, blen, dot;
    if (!angle)
        return -1;
    if (gauge_unit(column2 - column1, row2 - row1, &ax, &ay, &alen) != 0)
        return -1;
    if (gauge_unit(column4 - column3, row4 - row3, &bx, &by, &blen) != 0)
        return -1;
    /* Python 的 max／min 遇到 NaN 會收成 0，反餘弦因此是 π/2。 */
    dot = fabs(ax * bx + ay * by);
    if (!(dot > 0.0))
        dot = 0.0;
    else if (!(dot < 1.0))
        dot = 1.0;
    *angle = acos(dot);
    return 0;
}

/* 兩條無限長直線的交點。行列式絕對值小於 1e-8 視為平行。 */
int vizion_intersection_ll(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column)
{
    double d1x = column2 - column1;
    double d1y = row2 - row1;
    double d2x = column4 - column3;
    double d2y = row4 - row3;
    double det = d1x * d2y - d1y * d2x;
    double t;
    if (!row || !column)
        return -1;
    if (fabs(det) < 1e-8)
        return -1;
    t = ((column3 - column1) * d2y - (row3 - row1) * d2x) / det;
    *row = row1 + d1y * t;
    *column = column1 + d1x * t;
    return 0;
}

/* 有向直線和水平向右的夾角，atan2(列差, 行差)，範圍 −π 到 π。 */
int vizion_angle_lx(double row1, double column1, double row2, double column2, double* angle)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    if (!angle)
        return -1;
    if (fabs(drow) < 1e-12 && fabs(dcol) < 1e-12)
        return -1;
    *angle = atan2(drow, dcol);
    return 0;
}

/* 無向直線的方向，把有向角收到 −π/2 到 π/2。 */
int vizion_line_orientation(double row1, double column1, double row2, double column2, double* phi)
{
    double angle = 0.0;
    if (!phi)
        return -1;
    if (vizion_angle_lx(row1, column1, row2, column2, &angle) != 0)
        return -1;
    while (angle > GAUGE_PI / 2.0)
        angle -= GAUGE_PI;
    while (angle < -GAUGE_PI / 2.0)
        angle += GAUGE_PI;
    *phi = angle;
    return 0;
}

/* 直線中點、長度與有向角。兩點重合時失敗。 */
int vizion_line_position(
    double row1, double column1, double row2, double column2,
    double* row_center, double* column_center, double* length, double* phi)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    if (!row_center || !column_center || !length || !phi)
        return -1;
    if (fabs(drow) < 1e-12 && fabs(dcol) < 1e-12)
        return -1;
    *row_center = (row1 + row2) / 2.0;
    *column_center = (column1 + column2) / 2.0;
    *length = hypot(drow, dcol);
    *phi = atan2(drow, dcol);
    return 0;
}

/* 點是否落在線段上。投影稍出端點時，距離不超過 1e-4 仍算在線段上。 */
static int gauge_on_segment(double row, double column, double row1, double column1, double row2, double column2)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double length2 = drow * drow + dcol * dcol;
    double scale = 0.0;
    double foot_row = row1;
    double foot_col = column1;
    if (length2 >= 1e-12)
        scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
    if (scale < -1e-6 || scale > 1.0 + 1e-6)
        return 0;
    if (scale < 0.0)
        return hypot(row - row1, column - column1) <= 1e-4;
    if (scale > 1.0)
        return hypot(row - row2, column - column2) <= 1e-4;
    foot_row = row1 + scale * drow;
    foot_col = column1 + scale * dcol;
    return hypot(row - foot_row, column - foot_col) <= 1e-4;
}

/* 兩條線段的交點。沒有交點時座標與旗標都是 0。 */
int vizion_intersection_segments(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column, int* overlapping)
{
    double drow1 = row2 - row1;
    double dcol1 = column2 - column1;
    double drow2 = row4 - row3;
    double dcol2 = column4 - column3;
    double den = drow1 * dcol2 - dcol1 * drow2;
    if (!row || !column || !overlapping)
        return -1;
    if (fabs(den) >= 1e-9) {
        double t = ((row3 - row1) * dcol2 - (column3 - column1) * drow2) / den;
        double u = ((row3 - row1) * dcol1 - (column3 - column1) * drow1) / den;
        if (t >= -1e-6 && t <= 1.0 + 1e-6 && u >= -1e-6 && u <= 1.0 + 1e-6) {
            *row = row1 + t * drow1;
            *column = column1 + t * dcol1;
            *overlapping = 1;
            return 0;
        }
        *row = 0.0;
        *column = 0.0;
        *overlapping = 0;
        return 0;
    }
    if (gauge_on_segment(row1, column1, row3, column3, row4, column4)) {
        *row = row1;
        *column = column1;
        *overlapping = 1;
        return 0;
    }
    if (gauge_on_segment(row2, column2, row3, column3, row4, column4)) {
        *row = row2;
        *column = column2;
        *overlapping = 1;
        return 0;
    }
    if (gauge_on_segment(row3, column3, row1, column1, row2, column2)) {
        *row = row3;
        *column = column3;
        *overlapping = 1;
        return 0;
    }
    if (gauge_on_segment(row4, column4, row1, column1, row2, column2)) {
        *row = row4;
        *column = column4;
        *overlapping = 1;
        return 0;
    }
    *row = 0.0;
    *column = 0.0;
    *overlapping = 0;
    return 0;
}

/* 兩條無限長直線的交點。平行時旗標是 0，兩點重合時失敗。 */
int vizion_intersection_lines(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column, int* overlapping)
{
    double drow1 = row2 - row1;
    double dcol1 = column2 - column1;
    double drow2 = row4 - row3;
    double dcol2 = column4 - column3;
    double den;
    double along;
    if (!row || !column || !overlapping)
        return -1;
    if (hypot(drow1, dcol1) < 1e-9 || hypot(drow2, dcol2) < 1e-9)
        return -1;
    den = drow1 * dcol2 - dcol1 * drow2;
    if (fabs(den) < 1e-9) {
        *row = 0.0;
        *column = 0.0;
        *overlapping = 0;
        return 0;
    }
    along = ((row3 - row1) * dcol2 - (column3 - column1) * drow2) / den;
    *row = row1 + along * drow1;
    *column = column1 + along * dcol1;
    *overlapping = 1;
    return 0;
}

/* 線段和無限長直線的交點。交點不在線段上或平行時旗標是 0。 */
int vizion_intersection_segment_line(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column, int* overlapping)
{
    double drow1 = row2 - row1;
    double dcol1 = column2 - column1;
    double drow2 = row4 - row3;
    double dcol2 = column4 - column3;
    double den;
    double along;
    if (!row || !column || !overlapping)
        return -1;
    if (hypot(drow1, dcol1) < 1e-9 || hypot(drow2, dcol2) < 1e-9)
        return -1;
    den = drow1 * dcol2 - dcol1 * drow2;
    if (fabs(den) < 1e-9) {
        *row = 0.0;
        *column = 0.0;
        *overlapping = 0;
        return 0;
    }
    along = ((row3 - row1) * dcol2 - (column3 - column1) * drow2) / den;
    if (along < -1e-9 || along > 1.0 + 1e-9) {
        *row = 0.0;
        *column = 0.0;
        *overlapping = 0;
        return 0;
    }
    *row = row1 + along * drow1;
    *column = column1 + along * dcol1;
    *overlapping = 1;
    return 0;
}

/* 直線與圓的交點參數。相切只留一個根。 */
static int gauge_circle_hits(
    double row1, double column1, double row2, double column2,
    double center_row, double center_col, double radius,
    double* times, double* rows, double* columns, int* count)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double quad_a = drow * drow + dcol * dcol;
    double rel_row = row1 - center_row;
    double rel_col = column1 - center_col;
    double quad_b;
    double quad_c;
    double disc;
    double root;
    if (radius < 0.0)
        return -1;
    if (quad_a < 1e-12)
        return -1;
    quad_b = 2.0 * (rel_row * drow + rel_col * dcol);
    quad_c = rel_row * rel_row + rel_col * rel_col - radius * radius;
    disc = quad_b * quad_b - 4.0 * quad_a * quad_c;
    *count = 0;
    if (disc < -1e-6)
        return 0;
    if (disc < 0.0)
        disc = 0.0;
    root = sqrt(disc);
    times[0] = (-quad_b - root) / (2.0 * quad_a);
    rows[0] = row1 + times[0] * drow;
    columns[0] = column1 + times[0] * dcol;
    *count = 1;
    if (root > 1e-6) {
        times[1] = (-quad_b + root) / (2.0 * quad_a);
        rows[1] = row1 + times[1] * drow;
        columns[1] = column1 + times[1] * dcol;
        *count = 2;
    }
    return 0;
}

/* 無限長直線和圓的交點。沒有交點時個數是 0。 */
int vizion_intersection_line_circle(
    double row1, double column1, double row2, double column2,
    double center_row, double center_col, double radius,
    double* rows, double* columns, int capacity, int* written)
{
    double times[2];
    double hit_rows[2];
    double hit_cols[2];
    int count = 0;
    int index;
    if (!written)
        return -1;
    if (gauge_circle_hits(row1, column1, row2, column2, center_row, center_col, radius, times, hit_rows, hit_cols, &count) != 0)
        return -1;
    *written = count;
    if (count > capacity)
        return -2;
    if (count > 0 && (!rows || !columns))
        return -1;
    for (index = 0; index < count; index++) {
        rows[index] = hit_rows[index];
        columns[index] = hit_cols[index];
    }
    return 0;
}

/* 線段到無限長直線的距離。線段穿過直線時是 0。 */
int vizion_distance_sl(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4, double* distance)
{
    double drow = row4 - row3;
    double dcol = column4 - column3;
    double length = hypot(drow, dcol);
    double side1;
    double side2;
    if (!distance)
        return -1;
    if (length < 1e-12)
        return -1;
    side1 = (drow * (column1 - column3) - dcol * (row1 - row3)) / length;
    side2 = (drow * (column2 - column3) - dcol * (row2 - row3)) / length;
    if (side1 * side2 <= 0.0)
        *distance = 0.0;
    else
        *distance = fabs(side1) < fabs(side2) ? fabs(side1) : fabs(side2);
    return 0;
}

/* 兩個圓的交點。重合失敗，相切一個點，相離或內含沒有點。 */
int vizion_intersection_circles(
    double row1, double column1, double radius1,
    double row2, double column2, double radius2,
    double* rows, double* columns, int capacity, int* written)
{
    double drow = row2 - row1;
    double dcol = column2 - column1;
    double dist = hypot(drow, dcol);
    double along;
    double height;
    double mid_row;
    double mid_col;
    double off_row;
    double off_col;
    if (!written)
        return -1;
    if (radius1 < 0.0 || radius2 < 0.0)
        return -1;
    if (dist < 1e-9) {
        if (fabs(radius1 - radius2) < 1e-6)
            return -1;
        *written = 0;
        return 0;
    }
    if (dist > radius1 + radius2 + 1e-6 || dist < fabs(radius1 - radius2) - 1e-6) {
        *written = 0;
        return 0;
    }
    along = (radius1 * radius1 - radius2 * radius2 + dist * dist) / (2.0 * dist);
    height = sqrt(fmax(radius1 * radius1 - along * along, 0.0));
    mid_row = row1 + along * drow / dist;
    mid_col = column1 + along * dcol / dist;
    if (height < 1e-6) {
        *written = 1;
        if (capacity < 1)
            return -2;
        if (!rows || !columns)
            return -1;
        rows[0] = mid_row;
        columns[0] = mid_col;
        return 0;
    }
    *written = 2;
    if (capacity < 2)
        return -2;
    if (!rows || !columns)
        return -1;
    off_row = -height * dcol / dist;
    off_col = height * drow / dist;
    rows[0] = mid_row + off_row;
    columns[0] = mid_col + off_col;
    rows[1] = mid_row - off_row;
    columns[1] = mid_col - off_col;
    return 0;
}

/* 線段和圓的交點。只保留參數落在線段上的根。 */
int vizion_intersection_segment_circle(
    double row1, double column1, double row2, double column2,
    double center_row, double center_col, double radius,
    double* rows, double* columns, int capacity, int* written)
{
    double times[2];
    double hit_rows[2];
    double hit_cols[2];
    int count = 0;
    int kept = 0;
    int index;
    if (!written)
        return -1;
    if (gauge_circle_hits(row1, column1, row2, column2, center_row, center_col, radius, times, hit_rows, hit_cols, &count) != 0)
        return -1;
    for (index = 0; index < count; index++) {
        if (times[index] >= -1e-6 && times[index] <= 1.0 + 1e-6)
            kept++;
    }
    *written = kept;
    if (kept > capacity)
        return -2;
    if (kept > 0 && (!rows || !columns))
        return -1;
    kept = 0;
    for (index = 0; index < count; index++) {
        if (times[index] < -1e-6 || times[index] > 1.0 + 1e-6)
            continue;
        rows[kept] = hit_rows[index];
        columns[kept] = hit_cols[index];
        kept++;
    }
    return 0;
}

/* Keys 三次核，a = -0.5。 */
static double gauge_cubic(double offset)
{
    double span = fabs(offset);
    double square = span * span;
    double cube = square * span;
    if (span <= 1.0)
        return 1.5 * cube - 2.5 * square + 1.0;
    if (span < 2.0)
        return -0.5 * cube + 2.5 * square - 4.0 * span + 2.0;
    return 0.0;
}

/* 量測矩形的單點取樣。0 最近鄰、1 雙線性、2 三次。影像外回傳 NaN。 */
double gauge_measure_sample(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double column, double row, int interpolation)
{
    int row_offset;
    int col_offset;
    int row0;
    int col0;
    double total = 0.0;
    if (interpolation == 0) {
        column = (double)gauge_round_even(column);
        row = (double)gauge_round_even(row);
    }
    if (interpolation != 2)
        return gauge_sample(gray, domain, width, height, column, row);
    if (column < 0.0 || row < 0.0 || column > (double)width - 1.0 || row > (double)height - 1.0)
        return nan("");
    if (domain) {
        int ix = gauge_round_even(column);
        int iy = gauge_round_even(row);
        if (ix < 0)
            ix = 0;
        if (iy < 0)
            iy = 0;
        if (ix > width - 1)
            ix = width - 1;
        if (iy > height - 1)
            iy = height - 1;
        if (domain[iy * width + ix] <= 0)
            return nan("");
    }
    row0 = (int)floor(row);
    col0 = (int)floor(column);
    for (row_offset = -1; row_offset <= 2; row_offset++) {
        int raw_row = row0 + row_offset;
        int iy = raw_row < 0 ? 0 : (raw_row > height - 1 ? height - 1 : raw_row);
        double row_weight = gauge_cubic((double)row_offset - (row - (double)row0));
        for (col_offset = -1; col_offset <= 2; col_offset++) {
            int raw_col = col0 + col_offset;
            int ix = raw_col < 0 ? 0 : (raw_col > width - 1 ? width - 1 : raw_col);
            double col_weight = gauge_cubic((double)col_offset - (column - (double)col0));
            total += (double)gray[iy * width + ix] * row_weight * col_weight;
        }
    }
    return total;
}

/* 在三列相同的浮點剖面上做雙線性取樣，對齊 Python 把剖面再交給 _locate。 */
double gauge_profile_sample(const double* band, int count, double x, double y)
{
    int x0;
    int y0;
    int x1;
    int y1;
    double dx;
    double dy;
    double top;
    double bottom;
    if (x < 0.0 || y < 0.0 || x > (double)count - 1.0 || y > 2.0)
        return nan("");
    x0 = (int)floor(x);
    y0 = (int)floor(y);
    x1 = x0 + 1 < count ? x0 + 1 : count - 1;
    y1 = y0 + 1 < 3 ? y0 + 1 : 2;
    dx = x - (double)x0;
    dy = y - (double)y0;
    top = band[y0 * count + x0] * (1.0 - dx) + band[y0 * count + x1] * dx;
    bottom = band[y1 * count + x0] * (1.0 - dx) + band[y1 * count + x1] * dx;
    return top * (1.0 - dy) + bottom * dy;
}

/* 沿量測矩形找邊緣。剖面先在 Length2 寬度裡平均，再做次像素定位。 */
int vizion_measure_pos(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, int interpolation,
    double sigma, double threshold, int transition, int select,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written)
{
    double sine = sin(phi);
    double cosine = cos(phi);
    double row1 = row - length1 * sine;
    double col1 = column - length1 * cosine;
    double row2 = row + length1 * sine;
    double col2 = column + length1 * cosine;
    double real = hypot(col2 - col1, row2 - row1);
    double dx;
    double dy;
    double normal_col;
    double normal_row;
    int half;
    int count;
    int index;
    int locate_count;
    int found = 0;
    int chosen = 0;
    double* profile = 0;
    double* band = 0;
    double* ts = 0;
    double* xs = 0;
    double* values = 0;
    double* grad = 0;
    GaugeHit* hits = 0;
    GaugeHit* picked = 0;
    double scale;
    double spacing;
    if (!written || !gray || width < 2 || height < 2 || interpolation < 0 || interpolation > 2)
        return -1;
    if (transition < 0 || transition > 2 || select < 0 || select > 3 || capacity < 0)
        return -1;
    *written = 0;
    if (real < 1.5)
        return 0;
    count = (int)(real / 0.5) + 1;
    half = gauge_round_even(length2);
    if (half < 0)
        half = 0;
    dx = (col2 - col1) / real;
    dy = (row2 - row1) / real;
    normal_col = -dy;
    normal_row = dx;
    profile = (double*)malloc((size_t)count * sizeof(double));
    band = (double*)malloc((size_t)count * 3u * sizeof(double));
    if (!profile || !band)
        goto fail;
    for (index = 0; index < count; index++) {
        double distance = real * (double)index / (double)(count - 1);
        double sample_col = col1 + dx * distance;
        double sample_row = row1 + dy * distance;
        double sum = 0.0;
        int finite = 0;
        int offset;
        for (offset = -half; offset <= half; offset++) {
            double value = gauge_measure_sample(
                gray, domain, width, height,
                sample_col + normal_col * (double)offset,
                sample_row + normal_row * (double)offset,
                interpolation);
            if (isfinite(value)) {
                sum += value;
                finite++;
            }
        }
        profile[index] = finite ? sum / (double)finite : nan("");
        band[index] = profile[index];
        band[count + index] = profile[index];
        band[2 * count + index] = profile[index];
    }
    locate_count = (int)(((double)count - 1.0) / 0.5) + 1;
    ts = (double*)malloc((size_t)locate_count * sizeof(double));
    xs = (double*)malloc((size_t)locate_count * sizeof(double));
    values = (double*)malloc((size_t)locate_count * sizeof(double));
    grad = (double*)malloc((size_t)locate_count * sizeof(double));
    hits = (GaugeHit*)malloc((size_t)locate_count * sizeof(GaugeHit));
    picked = (GaugeHit*)malloc((size_t)locate_count * sizeof(GaugeHit));
    if (!ts || !xs || !values || !grad || !hits || !picked)
        goto fail;
    for (index = 0; index < locate_count; index++) {
        ts[index] = ((double)count - 1.0) * (double)index / (double)(locate_count - 1);
        xs[index] = ts[index];
        values[index] = gauge_profile_sample(band, count, xs[index], 1.0);
        grad[index] = nan("");
    }
    spacing = ts[1] - ts[0];
    if (gauge_smooth(values, locate_count, sigma, 0.5) != 0)
        goto fail;
    for (index = 1; index < locate_count - 1; index++) {
        if (isfinite(values[index - 1]) && isfinite(values[index + 1]))
            grad[index] = (values[index + 1] - values[index - 1]) / (2.0 * 0.5);
    }
    for (index = 2; index < locate_count - 2; index++) {
        double left = grad[index - 1];
        double mid = grad[index];
        double right = grad[index + 1];
        int positive;
        int negative;
        double denom;
        double delta;
        double at;
        int i0;
        int i1;
        double frac;
        if (!isfinite(left) || !isfinite(mid) || !isfinite(right))
            continue;
        positive = mid >= threshold && mid >= left && mid > right;
        negative = mid <= -threshold && mid <= left && mid < right;
        if (transition == 1 && !positive)
            continue;
        if (transition == 2 && !negative)
            continue;
        if (transition == 0 && !(positive || negative))
            continue;
        denom = left - 2.0 * mid + right;
        delta = fabs(denom) < 1e-9 ? 0.0 : 0.5 * (left - right) / denom;
        if (delta < -1.0)
            delta = -1.0;
        if (delta > 1.0)
            delta = 1.0;
        at = index + delta;
        i0 = (int)floor(at);
        i1 = i0 + 1 < locate_count ? i0 + 1 : locate_count - 1;
        frac = at - i0;
        hits[found].column = xs[i0] * (1.0 - frac) + xs[i1] * frac;
        hits[found].row = 1.0;
        hits[found].amplitude = mid;
        hits[found].distance = at * spacing;
        found++;
    }
    if (gauge_pick(hits, found, select, picked, &chosen) != 0)
        goto fail;
    scale = real / (double)(count - 1 > 0 ? count - 1 : 1);
    *written = chosen;
    if (chosen > capacity) {
        free(profile);
        free(band);
        free(ts);
        free(xs);
        free(values);
        free(grad);
        free(hits);
        free(picked);
        return -2;
    }
    if (chosen > 0 && (!out_rows || !out_columns || !out_amps || !out_dists))
        goto fail;
    for (index = 0; index < chosen; index++) {
        double distance = picked[index].distance * scale;
        out_rows[index] = row1 + dy * distance;
        out_columns[index] = col1 + dx * distance;
        out_amps[index] = picked[index].amplitude;
        out_dists[index] = index == 0 ? distance : distance - picked[index - 1].distance * scale;
    }
    free(profile);
    free(band);
    free(ts);
    free(xs);
    free(values);
    free(grad);
    free(hits);
    free(picked);
    return 0;
fail:
    free(profile);
    free(band);
    free(ts);
    free(xs);
    free(values);
    free(grad);
    free(hits);
    free(picked);
    return -1;
}

/* 核對距離公式與合成階躍上的點量規。 */
int vizion_gauge_selftest(void)
{
    double distance = 0.0;
    uint8_t image[30 * 180];
    double rows[4], cols[4], amps[4], dists[4];
    int written = 0;
    int row, col;
    int runs_r[1] = {2};
    int runs_c[1] = {4};
    int runs_l[1] = {3};
    if (vizion_distance_pp(0, 0, 3, 4, &distance) != 0 || fabs(distance - 5.0) > 1e-12)
        return 1;
    if (vizion_distance_pl(20, 0, 0, 10, 50, 10, &distance) != 0 || fabs(distance - 10.0) > 1e-12)
        return 2;
    if (vizion_distance_ps(0, 0, 0, 10, 0, 20, &distance) != 0 || fabs(distance - 10.0) > 1e-12)
        return 3;
    if (vizion_distance_pl(0, 0, 1, 1, 1, 1, &distance) == 0)
        return 4;
    if (vizion_distance_ps(5, 5, 1, 1, 1, 1, &distance) != 0 || fabs(distance - hypot(4, 4)) > 1e-12)
        return 5;
    if (vizion_distance_lr(runs_r, runs_c, runs_l, 1, 0, 0, 0, 10, &distance) != 0 || fabs(distance - 2.0) > 1e-12)
        return 6;
    if (vizion_distance_pp(0, 0, 3, 4, 0) == 0)
        return 7;
    memset(image, 20, sizeof(image));
    for (row = 0; row < 30; row++) {
        for (col = 100; col < 180; col++)
            image[row * 180 + col] = 200;
    }
    if (vizion_gauge_point(image, 0, 180, 30, 15, 40, 15, 160, 1, 8, 0, 1, rows, cols, amps, dists, 4, &written) != 0 || written != 1)
        return 8;
    if (fabs(cols[0] - 99.5) > 0.45)
        return 9;
    if (vizion_gauge_point(image, 0, 180, 30, 15, 40, 15, 160, 1, 8, 2, 1, rows, cols, amps, dists, 4, &written) == 0)
        return 10;
    if (vizion_gauge_point(0, 0, 180, 30, 15, 40, 15, 160, 1, 8, 0, 1, rows, cols, amps, dists, 4, &written) == 0)
        return 11;
    {
        int seg_r[1] = {2};
        int seg_c[1] = {4};
        int seg_l[1] = {3};
        double contour_r[2] = {2.0, 2.0};
        double contour_c[2] = {4.0, 6.0};
        double row_proj = 0.0;
        double col_proj = 0.0;
        double angle = 0.0;
        double hit_row = 0.0;
        double hit_col = 0.0;
        if (vizion_distance_sr(seg_r, seg_c, seg_l, 1, 0, 0, 0, 3, &distance) != 0 || fabs(distance - hypot(2.0, 1.0)) > 1e-12)
            return 12;
        if (vizion_distance_sr(seg_r, seg_c, seg_l, 1, 1, 1, 1, 1, &distance) == 0)
            return 13;
        if (vizion_distance_lc(contour_r, contour_c, 2, 0, 0, 0, 10, &distance) != 0 || fabs(distance - 2.0) > 1e-12)
            return 14;
        if (vizion_distance_sc(contour_r, contour_c, 2, 1, 5, 3, 5, &distance) != 0 || fabs(distance) > 1e-12)
            return 15;
        if (vizion_distance_ss(0, 0, 0, 10, 5, 0, 5, 10, &distance) != 0 || fabs(distance - 5.0) > 1e-12)
            return 16;
        if (vizion_distance_ss(0, 0, 10, 10, 0, 10, 10, 0, &distance) != 0 || fabs(distance) > 1e-12)
            return 17;
        if (vizion_projection_pl(5, 4, 0, 0, 0, 10, &row_proj, &col_proj) != 0 || fabs(row_proj) > 1e-12 || fabs(col_proj - 4.0) > 1e-12)
            return 18;
        if (vizion_projection_pl(5, 4, 2, 3, 2, 3, &row_proj, &col_proj) != 0 || fabs(row_proj - 2.0) > 1e-12 || fabs(col_proj - 3.0) > 1e-12)
            return 19;
        if (vizion_distance_pc(110, 160, 110, 150, 42, &distance) != 0 || fabs(distance - 32.0) > 1e-12)
            return 20;
        if (vizion_angle_ll(0, 0, 0, 10, 0, 0, 10, 0, &angle) != 0 || fabs(angle - GAUGE_PI / 2.0) > 1e-12)
            return 21;
        if (vizion_intersection_ll(0, 10, 50, 10, 20, 0, 20, 40, &hit_row, &hit_col) != 0 || fabs(hit_row - 20.0) > 1e-12 || fabs(hit_col - 10.0) > 1e-12)
            return 22;
        if (vizion_intersection_ll(0, 0, 0, 10, 2, 0, 2, 10, &hit_row, &hit_col) == 0)
            return 23;
        if (vizion_angle_lx(0, 10, 0, 0, &angle) != 0 || fabs(angle - GAUGE_PI) > 1e-12)
            return 24;
        if (vizion_line_orientation(0, 10, 0, 0, &angle) != 0 || fabs(angle) > 1e-12)
            return 25;
        if (vizion_angle_lx(1, 1, 1, 1, &angle) == 0)
            return 26;
        {
            double center_row = 0.0;
            double center_col = 0.0;
            double length = 0.0;
            double phi = 0.0;
            int overlapping = 0;
            double hit_rows[2];
            double hit_cols[2];
            int written_hits = 0;
            uint8_t step[40 * 80];
            double edge_row[4];
            double edge_col[4];
            double edge_amp[4];
            double edge_dist[4];
            int edge_count = 0;
            int pixel;
            if (vizion_line_position(0, 0, 0, 10, &center_row, &center_col, &length, &phi) != 0 || fabs(center_col - 5.0) > 1e-12 || fabs(length - 10.0) > 1e-12 || fabs(phi) > 1e-12)
                return 27;
            if (vizion_intersection_segments(0, 0, 10, 10, 0, 10, 10, 0, &hit_row, &hit_col, &overlapping) != 0 || overlapping != 1 || fabs(hit_row - 5.0) > 1e-12)
                return 28;
            if (vizion_intersection_lines(0, 0, 0, 10, 2, 0, 2, 10, &hit_row, &hit_col, &overlapping) != 0 || overlapping != 0)
                return 29;
            if (vizion_intersection_segment_line(10, 0, 10, 40, 0, 20, 40, 20, &hit_row, &hit_col, &overlapping) != 0 || overlapping != 1 || fabs(hit_col - 20.0) > 1e-12)
                return 30;
            if (vizion_intersection_line_circle(0, -10, 0, 10, 0, 0, 5, hit_rows, hit_cols, 2, &written_hits) != 0 || written_hits != 2 || fabs(hit_cols[0] + 5.0) > 1e-12)
                return 31;
            if (vizion_distance_sl(0, 0, 0, 10, 5, 0, 5, 20, &distance) != 0 || fabs(distance - 5.0) > 1e-12)
                return 32;
            if (vizion_intersection_circles(0, 0, 5, 0, 6, 5, hit_rows, hit_cols, 2, &written_hits) != 0 || written_hits != 2 || fabs(hit_rows[0] + 4.0) > 1e-12)
                return 33;
            if (vizion_intersection_circles(0, 0, 5, 0, 0, 5, hit_rows, hit_cols, 2, &written_hits) == 0)
                return 34;
            if (vizion_intersection_segment_circle(0, 0, 0, 10, 0, 0, 5, hit_rows, hit_cols, 2, &written_hits) != 0 || written_hits != 1 || fabs(hit_cols[0] - 5.0) > 1e-12)
                return 35;
            memset(step, 20, sizeof(step));
            for (pixel = 0; pixel < 40 * 80; pixel++) {
                if (pixel % 80 >= 40)
                    step[pixel] = 200;
            }
            if (vizion_measure_pos(step, 0, 80, 40, 20, 40, 0, 20, 1, 1, 1, 8, 0, 0, edge_row, edge_col, edge_amp, edge_dist, 4, &edge_count) != 0 || edge_count != 1)
                return 36;
            if (fabs(edge_row[0] - 20.0) > 1e-9 || fabs(edge_col[0] - 39.5) > 1e-9 || fabs(edge_dist[0] - 19.5) > 1e-9)
                return 37;
            {
                uint8_t bars[80 * 200];
                double row1[4], col1[4], amp1[4], row2[4], col2[4], amp2[4], intra[4], inter[4];
                int pair_n = 0;
                int pixel;
                memset(bars, 30, sizeof(bars));
                for (pixel = 0; pixel < 80 * 200; pixel++) {
                    int col = pixel % 200;
                    if ((col >= 40 && col < 70) || (col >= 110 && col < 150))
                        bars[pixel] = 200;
                }
                if (vizion_measure_pairs(bars, 0, 200, 80, 40, 100, 0, 90, 2, 1, 1, 20, 0, 0, row1, col1, amp1, row2, col2, amp2, intra, inter, 4, &pair_n) != 0 || pair_n != 2)
                    return 38;
                if (fabs(col1[0] - 39.5) > 1e-6 || fabs(col2[0] - 69.5) > 1e-6 || fabs(intra[0] - 30.0) > 1e-6 || fabs(inter[0] - 29.5) > 1e-6)
                    return 39;
                if (vizion_measure_pairs(bars, 0, 200, 80, 40, 100, 0, 90, 2, 1, 1, 20, 2, 0, row1, col1, amp1, row2, col2, amp2, intra, inter, 4, &pair_n) != 0 || pair_n != 1)
                    return 40;
                if (fabs(col1[0] - 69.5) > 1e-6 || fabs(intra[0] - 40.0) > 1e-6)
                    return 41;
            }
            {
                uint8_t ramp[60 * 80];
                double profile[64];
                double hit_row[8], hit_col[8], hit_dist[8];
                double xs[2] = {0.0, 2.0};
                double ys[2] = {10.0, 30.0};
                double query[1] = {1.0};
                double value[1];
                double zeros[4];
                int profile_n = 0;
                int hit_n = 0;
                int zero_n = 0;
                int pixel;
                for (pixel = 0; pixel < 60 * 80; pixel++)
                    ramp[pixel] = (uint8_t)(pixel % 80);
                if (vizion_measure_profile(ramp, 0, 80, 60, 0, 30, 40, 0, 10, 0, 0, 1, profile, 64, &profile_n) != 0 || profile_n != 41)
                    return 42;
                if (fabs(profile[0] - 30.0) > 1e-6 || fabs(profile[20] - 40.0) > 1e-6 || fabs(profile[40] - 50.0) > 1e-6)
                    return 43;
                if (vizion_measure_thresh(ramp, 0, 80, 60, 0, 30, 40, 0, 10, 0, 0, 1, 0, 40, 0, hit_row, hit_col, hit_dist, 8, &hit_n) != 0 || hit_n < 1)
                    return 44;
                if (fabs(hit_row[0] - 30.0) > 1e-4 || fabs(hit_col[0] - 40.0) > 1e-4 || fabs(hit_dist[0] - 10.0) > 1e-4)
                    return 45;
                if (vizion_measure_profile(ramp, 0, 80, 60, 1, 30, 40, 0, 10, 0, GAUGE_PI, 1, profile, 64, &profile_n) != 0 || profile_n != 63)
                    return 46;
                if (vizion_funct_values(xs, ys, 2, query, 1, 0, value) != 0 || fabs(value[0] - 20.0) > 1e-12)
                    return 47;
                ys[0] = -1.0;
                ys[1] = 1.0;
                if (vizion_funct_zeros(xs, ys, 2, zeros, 4, &zero_n) != 0 || zero_n != 1 || fabs(zeros[0] - 1.0) > 1e-12)
                    return 48;
            }
            {
                double xs[2] = {0.0, 2.0};
                double ys[2] = {10.0, 30.0};
                double integral = 0.0;
                double slope[2];
                double inv_x[2];
                double inv_y[2];
                double abs_x[4];
                double abs_y[4];
                int abs_n = 0;
                int rows[2] = {5, 6};
                int cols[2] = {4, 4};
                int lens[2] = {8, 8};
                double dmin = 0.0;
                double dmax = 0.0;
                int query_r[1] = {0};
                int query_c[1] = {0};
                double hit_r[4];
                double hit_c[4];
                int hit_n = 0;
                double line_r[3] = {0.0, 10.0, 0.0};
                double line_c[3] = {0.0, 10.0, 20.0};
                if (vizion_funct_integrate(xs, ys, 2, 0.0, 2.0, &integral) != 0 || fabs(integral - 40.0) > 1e-12)
                    return 49;
                if (vizion_funct_derivative(xs, ys, 2, 0, slope) != 0 || fabs(slope[0] - 10.0) > 1e-12 || fabs(slope[1] - 10.0) > 1e-12)
                    return 50;
                if (vizion_funct_invert(xs, ys, 2, inv_x, inv_y) != 0 || fabs(inv_x[0] - 10.0) > 1e-12 || fabs(inv_y[1] - 2.0) > 1e-12)
                    return 51;
                ys[0] = -1.0;
                ys[1] = 1.0;
                if (vizion_funct_abs(xs, ys, 2, abs_x, abs_y, 4, &abs_n) != 0 || abs_n != 3 || fabs(abs_x[1] - 1.0) > 1e-12 || abs_y[1] != 0.0)
                    return 52;
                if (vizion_distance_pr(rows, cols, lens, 2, 20, 20, query_r, query_c, 1, &dmin, &dmax) != 0 || !(dmin > 0.0) || !(dmax > dmin))
                    return 53;
                if (vizion_intersection_line_contour(line_r, line_c, 3, 5.0, -5.0, 5.0, 25.0, hit_r, hit_c, 4, &hit_n) != 0 || hit_n != 2)
                    return 54;
                if (fabs(hit_r[0] - 5.0) > 1e-9 || fabs(hit_c[0] - 5.0) > 1e-9 || fabs(hit_c[1] - 15.0) > 1e-9)
                    return 55;
                if (vizion_intersection_segment_contour(line_r, line_c, 3, 5.0, 4.0, 5.0, 6.0, hit_r, hit_c, 4, &hit_n) != 0 || hit_n != 1)
                    return 56;
                if (vizion_intersection_segment_contour(line_r, line_c, 3, 5.0, -5.0, 5.0, 4.0, hit_r, hit_c, 4, &hit_n) != 0 || hit_n != 0)
                    return 57;
                if (vizion_intersection_circle_contour(line_r, line_c, 3, 5.0, 10.0, 5.0, hit_r, hit_c, 4, &hit_n) != 0 || hit_n < 1)
                    return 58;
                if (vizion_intersection_circle_contour(line_r, line_c, 3, 0.0, 0.0, -1.0, hit_r, hit_c, 4, &hit_n) == 0)
                    return 59;
                if (vizion_dist_ellipse_contour(line_r, line_c, 3, 5.0, 10.0, 0.0, 10.0, 10.0, &distance) != 0 || fabs(distance - 5.0) > 1e-9)
                    return 60;
                if (vizion_dist_rectangle2_contour(line_r, line_c, 3, 5.0, 10.0, 0.0, 4.0, 2.0, &distance) != 0 || !(distance > 0.0))
                    return 61;
                if (vizion_image_geom_selftest() != 0)
                    return 62;
                if (vizion_feature_selftest() != 0)
                    return 63;
            }
        }
    }
    return 0;
}
