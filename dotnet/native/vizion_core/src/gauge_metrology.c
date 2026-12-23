#include "vizion_core.h"
#include "gauge_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 計量與成對量測的剖面、峰值與擬合分支多，固定走純量。 */

#define METRO_FLT_EPS 1.1920928955078125e-07

static int metro_locate_width(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition, double caliper_width,
    GaugeHit* hits, int capacity, int* written)
{
    double length = hypot(x1 - x0, y1 - y0);
    double step = 0.5;
    int half = gauge_round_even(caliper_width);
    int count;
    double* ts = 0;
    double* xs = 0;
    double* ys = 0;
    double* values = 0;
    double* grad = 0;
    double dx, dy, spacing, nx, ny;
    int index;
    int found = 0;
    if (!written)
        return -1;
    *written = 0;
    if (half < 0)
        half = 0;
    if (half == 0)
        return gauge_locate(gray, domain, width, height, x0, y0, x1, y1, sigma, threshold, transition, hits, capacity, written);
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
    nx = -dy;
    ny = dx;
    for (index = 0; index < count; index++) {
        double sum = 0.0;
        int finite = 0;
        int offset;
        ts[index] = length * (double)index / (double)(count - 1);
        xs[index] = x0 + dx * ts[index];
        ys[index] = y0 + dy * ts[index];
        for (offset = -half; offset <= half; offset++) {
            double value = gauge_sample(
                gray, domain, width, height,
                xs[index] + nx * (double)offset,
                ys[index] + ny * (double)offset);
            if (isfinite(value)) {
                sum += value;
                finite++;
            }
        }
        values[index] = finite ? sum / (double)finite : nan("");
        grad[index] = nan("");
    }
    spacing = ts[1] - ts[0];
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

static int metro_search_one(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition, int select, double caliper_width,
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
    code = metro_locate_width(gray, domain, width, height, x0, y0, x1, y1, sigma, threshold, transition, caliper_width, raw, room, &raw_n);
    if (code == 0)
        code = gauge_pick(raw, raw_n, select, picked, pick_n);
    free(raw);
    return code;
}

static int metro_along(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double tolerance, double sigma, double threshold, int transition, int select, double caliper_width,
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
        if (metro_search_one(
                gray, domain, width, height,
                cx - nx * tolerance, cy - ny * tolerance,
                cx + nx * tolerance, cy + ny * tolerance,
                sigma, threshold, transition, choice, caliper_width, &picked, &pick_n) != 0)
            return -1;
        if (pick_n > 0 && gauge_buf_push(points, picked.column, picked.row) != 0)
            return -1;
    }
    return 0;
}

static int metro_circle_points(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double col, double radius, double tolerance, double sigma, double threshold, int transition, int select, double caliper_width,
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
        if (metro_search_one(
                gray, domain, width, height,
                col + dx * inner, row + dy * inner,
                col + dx * outer, row + dy * outer,
                sigma, threshold, transition, choice, caliper_width, &picked, &pick_n) != 0)
            return -1;
        if (pick_n > 0 && gauge_buf_push(points, picked.column, picked.row) != 0)
            return -1;
    }
    return 0;
}

static int metro_profile_hits(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, int interpolation,
    double sigma, double threshold,
    GaugeHit* hits, int capacity, int* written)
{
    double sine = sin(phi);
    double cosine = cos(phi);
    double row1 = row - length1 * sine;
    double col1 = column - length1 * cosine;
    double row2 = row + length1 * sine;
    double col2 = column + length1 * cosine;
    double real = hypot(col2 - col1, row2 - row1);
    double dx, dy, normal_col, normal_row, spacing, scale;
    int half;
    int count;
    int index;
    int locate_count;
    int found = 0;
    double* profile = 0;
    double* band = 0;
    double* ts = 0;
    double* xs = 0;
    double* values = 0;
    double* grad = 0;
    if (!written)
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
    if (!ts || !xs || !values || !grad)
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
    scale = real / (double)(count - 1 > 0 ? count - 1 : 1);
    for (index = 2; index < locate_count - 2; index++) {
        double left = grad[index - 1];
        double mid = grad[index];
        double right = grad[index + 1];
        int positive;
        int negative;
        double denom;
        double delta;
        double at;
        double distance;
        if (!isfinite(left) || !isfinite(mid) || !isfinite(right))
            continue;
        positive = mid >= threshold && mid >= left && mid > right;
        negative = mid <= -threshold && mid <= left && mid < right;
        if (!(positive || negative))
            continue;
        denom = left - 2.0 * mid + right;
        delta = fabs(denom) < 1e-9 ? 0.0 : 0.5 * (left - right) / denom;
        if (delta < -1.0)
            delta = -1.0;
        if (delta > 1.0)
            delta = 1.0;
        at = index + delta;
        distance = at * spacing * scale;
        if (hits && found < capacity) {
            hits[found].row = row1 + dy * distance;
            hits[found].column = col1 + dx * distance;
            hits[found].amplitude = mid;
            hits[found].distance = distance;
        }
        found++;
    }
    *written = found;
    free(profile);
    free(band);
    free(ts);
    free(xs);
    free(values);
    free(grad);
    if (hits && found > capacity)
        return -2;
    return 0;
fail:
    free(profile);
    free(band);
    free(ts);
    free(xs);
    free(values);
    free(grad);
    return -1;
}

static void metro_jacobi5(double a[5][5], double v[5][5])
{
    int i, j, p, q, iter;
    for (i = 0; i < 5; i++) {
        for (j = 0; j < 5; j++)
            v[i][j] = i == j ? 1.0 : 0.0;
    }
    for (iter = 0; iter < 64; iter++) {
        double maxv = 0.0;
        p = 0;
        q = 1;
        for (i = 0; i < 5; i++) {
            for (j = i + 1; j < 5; j++) {
                if (fabs(a[i][j]) > maxv) {
                    maxv = fabs(a[i][j]);
                    p = i;
                    q = j;
                }
            }
        }
        if (maxv < 1e-18)
            break;
        {
            double app = a[p][p];
            double aqq = a[q][q];
            double apq = a[p][q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for (i = 0; i < 5; i++) {
                if (i == p || i == q)
                    continue;
                {
                    double aip = a[i][p];
                    double aiq = a[i][q];
                    a[i][p] = c * aip - s * aiq;
                    a[p][i] = a[i][p];
                    a[i][q] = s * aip + c * aiq;
                    a[q][i] = a[i][q];
                }
            }
            for (i = 0; i < 5; i++) {
                double vip = v[i][p];
                double viq = v[i][q];
                v[i][p] = c * vip - s * viq;
                v[i][q] = s * vip + c * viq;
            }
        }
    }
}

static int metro_lstsq(const double* a, int rows, int cols, const double* b, double* x)
{
    double ata[5][5];
    double vec[5][5];
    double eval[5];
    double atb[5];
    int i, j, k, p, q;
    if (cols < 1 || cols > 5 || rows < cols)
        return -1;
    for (i = 0; i < cols; i++) {
        atb[i] = 0.0;
        for (j = 0; j < cols; j++)
            ata[i][j] = 0.0;
    }
    for (k = 0; k < rows; k++) {
        for (i = 0; i < cols; i++) {
            atb[i] += a[k * cols + i] * b[k];
            for (j = 0; j < cols; j++)
                ata[i][j] += a[k * cols + i] * a[k * cols + j];
        }
    }
    if (cols == 5) {
        metro_jacobi5(ata, vec);
    } else {
        for (i = 0; i < cols; i++) {
            for (j = 0; j < cols; j++)
                vec[i][j] = i == j ? 1.0 : 0.0;
        }
        for (k = 0; k < 48; k++) {
            double maxv = 0.0;
            p = 0;
            q = 1;
            for (i = 0; i < cols; i++) {
                for (j = i + 1; j < cols; j++) {
                    if (fabs(ata[i][j]) > maxv) {
                        maxv = fabs(ata[i][j]);
                        p = i;
                        q = j;
                    }
                }
            }
            if (maxv < 1e-18)
                break;
            {
                double app = ata[p][p];
                double aqq = ata[q][q];
                double apq = ata[p][q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                ata[p][p] = app - t * apq;
                ata[q][q] = aqq + t * apq;
                ata[p][q] = 0.0;
                ata[q][p] = 0.0;
                for (i = 0; i < cols; i++) {
                    if (i == p || i == q)
                        continue;
                    {
                        double aip = ata[i][p];
                        double aiq = ata[i][q];
                        ata[i][p] = c * aip - s * aiq;
                        ata[p][i] = ata[i][p];
                        ata[i][q] = s * aip + c * aiq;
                        ata[q][i] = ata[i][q];
                    }
                }
                for (i = 0; i < cols; i++) {
                    double vip = vec[i][p];
                    double viq = vec[i][q];
                    vec[i][p] = c * vip - s * viq;
                    vec[i][q] = s * vip + c * viq;
                }
            }
        }
    }
    for (i = 0; i < cols; i++)
        eval[i] = ata[i][i];
    for (i = 0; i < cols; i++)
        x[i] = 0.0;
    for (j = 0; j < cols; j++) {
        double proj = 0.0;
        if (eval[j] < 1e-18)
            continue;
        for (i = 0; i < cols; i++)
            proj += vec[i][j] * atb[i];
        proj /= eval[j];
        for (i = 0; i < cols; i++)
            x[i] += vec[i][j] * proj;
    }
    for (i = 0; i < cols; i++) {
        if (!isfinite(x[i]))
            return -1;
    }
    return 0;
}

static int metro_fit_ellipse(const double* points, int count, double* row, double* column, double* phi, double* radius1, double* radius2)
{
    float* px;
    float* py;
    float cx = 0.0f;
    float cy = 0.0f;
    double s = 0.0;
    double scale;
    double* design = 0;
    double* rhs = 0;
    double gfp[5];
    double rp[5];
    double t;
    int i;
    if (count < 5)
        return -1;
    px = (float*)malloc((size_t)count * sizeof(float));
    py = (float*)malloc((size_t)count * sizeof(float));
    design = (double*)malloc((size_t)count * 5u * sizeof(double));
    rhs = (double*)malloc((size_t)count * sizeof(double));
    if (!px || !py || !design || !rhs)
        goto fail;
    for (i = 0; i < count; i++) {
        px[i] = (float)points[i * 2];
        py[i] = (float)points[i * 2 + 1];
        cx += px[i];
        cy += py[i];
    }
    cx /= (float)count;
    cy /= (float)count;
    for (i = 0; i < count; i++) {
        float dx = px[i] - cx;
        float dy = py[i] - cy;
        s += fabs((double)dx) + fabs((double)dy);
    }
    scale = 100.0 / (s > (double)METRO_FLT_EPS ? s : (double)METRO_FLT_EPS);
    for (i = 0; i < count; i++) {
        double x = ((double)(px[i] - cx)) * scale;
        double y = ((double)(py[i] - cy)) * scale;
        rhs[i] = 10000.0;
        design[i * 5] = -x * x;
        design[i * 5 + 1] = -y * y;
        design[i * 5 + 2] = -x * y;
        design[i * 5 + 3] = x;
        design[i * 5 + 4] = y;
    }
    if (metro_lstsq(design, count, 5, rhs, gfp) != 0)
        goto fail;
    {
        double center_a[4] = {2.0 * gfp[0], gfp[2], gfp[2], 2.0 * gfp[1]};
        double center_b[2] = {gfp[3], gfp[4]};
        if (metro_lstsq(center_a, 2, 2, center_b, rp) != 0)
            goto fail;
    }
    for (i = 0; i < count; i++) {
        double x = ((double)(px[i] - cx)) * scale;
        double y = ((double)(py[i] - cy)) * scale;
        double dx = x - rp[0];
        double dy = y - rp[1];
        rhs[i] = 1.0;
        design[i * 3] = dx * dx;
        design[i * 3 + 1] = dy * dy;
        design[i * 3 + 2] = dx * dy;
    }
    if (metro_lstsq(design, count, 3, rhs, gfp) != 0)
        goto fail;
    rp[4] = -0.5 * atan2(gfp[2], gfp[1] - gfp[0]);
    if (fabs(gfp[2]) > 1e-8)
        t = gfp[2] / sin(-2.0 * rp[4]);
    else
        t = gfp[1] - gfp[0];
    rp[2] = fabs(gfp[0] + gfp[1] - t);
    if (rp[2] > 1e-8)
        rp[2] = sqrt(2.0 / rp[2]);
    rp[3] = fabs(gfp[0] + gfp[1] + t);
    if (rp[3] > 1e-8)
        rp[3] = sqrt(2.0 / rp[3]);
    {
        float box_x = (float)(rp[0] / scale) + cx;
        float box_y = (float)(rp[1] / scale) + cy;
        float box_w = (float)(rp[2] * 2.0 / scale);
        float box_h = (float)(rp[3] * 2.0 / scale);
        float angle = 0.0f;
        if (box_w > box_h) {
            float tmp = box_w;
            box_w = box_h;
            box_h = tmp;
            angle = (float)(90.0 + rp[4] * 180.0 / GAUGE_PI);
        }
        if (angle < -180.0f)
            angle += 360.0f;
        if (angle > 360.0f)
            angle -= 360.0f;
        *column = (double)box_x;
        *row = (double)box_y;
        *phi = (double)angle * GAUGE_PI / 180.0;
        *radius1 = (double)box_w / 2.0;
        *radius2 = (double)box_h / 2.0;
    }
    free(px);
    free(py);
    free(design);
    free(rhs);
    return isfinite(*row) && isfinite(*column) && isfinite(*phi) && isfinite(*radius1) && isfinite(*radius2) ? 0 : -1;
fail:
    free(px);
    free(py);
    free(design);
    free(rhs);
    return -1;
}

/* 沿量測矩形找梯度方向相反的成對邊緣。找不到時 written 為 0。 */
int vizion_measure_pairs(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, int interpolation,
    double sigma, double threshold, int transition, int select,
    double* out_row1, double* out_col1, double* out_amp1,
    double* out_row2, double* out_col2, double* out_amp2,
    double* out_intra, double* out_inter,
    int capacity, int* written)
{
    GaugeHit* hits = 0;
    GaugeHit* ordered = 0;
    int found = 0;
    int room;
    int code;
    int index;
    int pair_n = 0;
    int chosen = 0;
    double real;
    if (!written || !gray || width < 2 || height < 2 || interpolation < 0 || interpolation > 2)
        return -1;
    if (transition < 0 || transition > 2 || select < 0 || select > 3 || capacity < 0)
        return -1;
    *written = 0;
    real = hypot(2.0 * length1, 0.0);
    room = (int)(real / 0.25) + 8;
    if (room < 16)
        room = 16;
    hits = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    ordered = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    if (!hits || !ordered)
        goto fail;
    code = metro_profile_hits(gray, domain, width, height, row, column, phi, length1, length2, interpolation, sigma, threshold, hits, room, &found);
    if (code == -1)
        goto fail;
    if (code == -2) {
        free(hits);
        free(ordered);
        return -1;
    }
    memcpy(ordered, hits, (size_t)found * sizeof(GaugeHit));
    qsort(ordered, (size_t)found, sizeof(GaugeHit), gauge_hit_cmp);
    index = 0;
    while (index < found - 1) {
        GaugeHit first = ordered[index];
        GaugeHit second = ordered[index + 1];
        int opposite = first.amplitude * second.amplitude < 0.0;
        int wanted = transition == 0 || (transition == 1 && first.amplitude > 0.0) || (transition == 2 && first.amplitude < 0.0);
        if (opposite && wanted) {
            if (pair_n < room) {
                hits[pair_n * 2] = first;
                hits[pair_n * 2 + 1] = second;
            }
            pair_n++;
            index += 2;
        } else {
            index += 1;
        }
    }
    if (pair_n > room)
        goto fail;
    if (pair_n == 0 || select == 0) {
        chosen = pair_n;
    } else if (select == 2) {
        chosen = pair_n > 0 ? 1 : 0;
    } else if (select == 3) {
        if (pair_n > 1) {
            hits[0] = hits[(pair_n - 1) * 2];
            hits[1] = hits[(pair_n - 1) * 2 + 1];
        }
        chosen = pair_n > 0 ? 1 : 0;
    } else {
        int best = 0;
        for (index = 1; index < pair_n; index++) {
            if (fabs(hits[index * 2].amplitude) > fabs(hits[best * 2].amplitude))
                best = index;
        }
        if (pair_n > 0 && best != 0) {
            hits[0] = hits[best * 2];
            hits[1] = hits[best * 2 + 1];
        }
        chosen = pair_n > 0 ? 1 : 0;
    }
    *written = chosen;
    if (chosen > capacity) {
        free(hits);
        free(ordered);
        return -2;
    }
    if (chosen > 0 && (!out_row1 || !out_col1 || !out_amp1 || !out_row2 || !out_col2 || !out_amp2 || !out_intra || !out_inter))
        goto fail;
    {
        double previous = 0.0;
        for (index = 0; index < chosen; index++) {
            GaugeHit first = hits[index * 2];
            GaugeHit second = hits[index * 2 + 1];
            out_row1[index] = first.row;
            out_col1[index] = first.column;
            out_amp1[index] = first.amplitude;
            out_row2[index] = second.row;
            out_col2[index] = second.column;
            out_amp2[index] = second.amplitude;
            out_intra[index] = second.distance - first.distance;
            out_inter[index] = index == 0 ? first.distance : first.distance - previous;
            previous = second.distance;
        }
    }
    free(hits);
    free(ordered);
    return 0;
fail:
    free(hits);
    free(ordered);
    return -1;
}

/* 沿名義直線放寬度卡尺，取邊緣後擬合直線。 */
int vizion_metrology_line(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row1, double column1, double row2, double column2,
    double length1, double length2, double sigma, double threshold,
    double* out_row1, double* out_column1, double* out_row2, double* out_column2)
{
    GaugeBuf points = {0};
    double dx, dy, length;
    double sx0, sy0, sx1, sy1;
    double ox, oy, dirx, diry;
    double startx, starty, endx, endy;
    int kept = 0;
    if (!out_row1 || !out_column1 || !out_row2 || !out_column2)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, 0, 0) != 0 || !(length1 >= 1.0) || length2 < 0.0)
        return -1;
    if (gauge_unit(column2 - column1, row2 - row1, &dx, &dy, &length) != 0)
        return -1;
    gauge_shrink(column1, row1, column2, row2, fmin(4.0, length * 0.08), &sx0, &sy0, &sx1, &sy1);
    if (metro_along(gray, domain, width, height, sx0, sy0, sx1, sy1, length1, sigma, threshold, 0, 0, length2, &points) != 0) {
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
    free(points.data);
    return 0;
}

/* 繞名義圓由內往外放寬度卡尺，再做幾何圓擬合。 */
int vizion_metrology_circle(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius,
    double length1, double length2, double sigma, double threshold,
    double* out_row, double* out_column, double* out_radius)
{
    GaugeBuf points = {0};
    double* kept;
    int kept_n = 0;
    if (!out_row || !out_column || !out_radius)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, 0, 0) != 0 || !(length1 >= 1.0) || length2 < 0.0 || !(radius >= 1.0))
        return -1;
    if (metro_circle_points(gray, domain, width, height, row, column, radius, length1, sigma, threshold, 0, 0, length2, &points) != 0) {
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
    gauge_refit_circle(points.data, points.count / 2, row, column, radius, length1, out_row, out_column, out_radius, kept, &kept_n);
    free(kept);
    free(points.data);
    return 0;
}

/* 沿名義橢圓法向取最強邊緣，再用這些點擬合橢圓。 */
int vizion_metrology_ellipse(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double radius1, double radius2,
    double length1, double length2, double sigma, double threshold,
    double* out_row, double* out_column, double* out_phi, double* out_radius1, double* out_radius2)
{
    double* points = 0;
    GaugeHit* raw = 0;
    int found = 0;
    int index;
    int room;
    if (!out_row || !out_column || !out_phi || !out_radius1 || !out_radius2)
        return -1;
    if (gauge_ready(gray, width, height, sigma, threshold, 0, 0) != 0 || !(length1 >= 1.0) || length2 < 0.0)
        return -1;
    room = (int)((2.0 * length1) / 0.5) + 8;
    if (room < 16)
        room = 16;
    points = (double*)malloc(36u * 2u * sizeof(double));
    raw = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    if (!points || !raw) {
        free(points);
        free(raw);
        return -1;
    }
    for (index = 0; index < 36; index++) {
        double theta = (double)index * GAUGE_TAU / 36.0;
        double edge_row = row + radius1 * cos(theta) * sin(phi) + radius2 * sin(theta) * cos(phi);
        double edge_col = column + radius1 * cos(theta) * cos(phi) - radius2 * sin(theta) * sin(phi);
        double normal_col = edge_col - column;
        double normal_row = edge_row - row;
        double norm = hypot(normal_col, normal_row);
        int raw_n = 0;
        int best = 0;
        int hit;
        if (norm < 1e-12)
            norm = 1.0;
        normal_col /= norm;
        normal_row /= norm;
        if (metro_locate_width(
                gray, domain, width, height,
                edge_col - normal_col * length1, edge_row - normal_row * length1,
                edge_col + normal_col * length1, edge_row + normal_row * length1,
                sigma, threshold, 0, length2, raw, room, &raw_n) != 0) {
            free(points);
            free(raw);
            return -1;
        }
        if (raw_n <= 0)
            continue;
        for (hit = 1; hit < raw_n; hit++) {
            if (fabs(raw[hit].amplitude) > fabs(raw[best].amplitude))
                best = hit;
        }
        points[found * 2] = raw[best].column;
        points[found * 2 + 1] = raw[best].row;
        found++;
    }
    if (found < 5 || metro_fit_ellipse(points, found, out_row, out_column, out_phi, out_radius1, out_radius2) != 0) {
        free(points);
        free(raw);
        return -1;
    }
    free(points);
    free(raw);
    return 0;
}

static int metro_write_contour(const double* rows, const double* cols, int count, double* out_rows, double* out_cols, int capacity, int* written)
{
    int index;
    if (!written)
        return -1;
    *written = count;
    if (count > capacity)
        return -2;
    if (count > 0 && (!out_rows || !out_cols))
        return -1;
    for (index = 0; index < count; index++) {
        out_rows[index] = rows[index];
        out_cols[index] = cols[index];
    }
    return 0;
}

/* 把擬合直線依點距拆成輪廓點，含終點。 */
int vizion_metrology_contour_line(
    double row1, double column1, double row2, double column2, double resolution,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    double length = hypot(column2 - column1, row2 - row1);
    double spacing = resolution > 0.5 ? resolution : 0.5;
    int count;
    int index;
    double* rows;
    double* cols;
    int code;
    if (!(resolution > 0.0))
        return -1;
    count = (int)ceil(length / spacing);
    if (count < 1)
        count = 1;
    rows = (double*)malloc((size_t)(count + 1) * sizeof(double));
    cols = (double*)malloc((size_t)(count + 1) * sizeof(double));
    if (!rows || !cols) {
        free(rows);
        free(cols);
        return -1;
    }
    for (index = 0; index <= count; index++) {
        cols[index] = column1 + (column2 - column1) * (double)index / (double)count;
        rows[index] = row1 + (row2 - row1) * (double)index / (double)count;
    }
    code = metro_write_contour(rows, cols, count + 1, out_rows, out_cols, capacity, written);
    free(rows);
    free(cols);
    return code;
}

/* 把擬合圓依點距拆成封閉輪廓，最後一點回到起點。 */
int vizion_metrology_contour_circle(
    double row, double column, double radius, double resolution,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    double spacing = resolution > 0.5 ? resolution : 0.5;
    int count;
    int index;
    double* rows;
    double* cols;
    int code;
    if (!(resolution > 0.0))
        return -1;
    count = (int)ceil(GAUGE_TAU * fmax(radius, 1.0) / spacing);
    if (count < 12)
        count = 12;
    rows = (double*)malloc((size_t)(count + 1) * sizeof(double));
    cols = (double*)malloc((size_t)(count + 1) * sizeof(double));
    if (!rows || !cols) {
        free(rows);
        free(cols);
        return -1;
    }
    for (index = 0; index <= count; index++) {
        cols[index] = column + radius * cos(GAUGE_TAU * (double)index / (double)count);
        rows[index] = row + radius * sin(GAUGE_TAU * (double)index / (double)count);
    }
    code = metro_write_contour(rows, cols, count + 1, out_rows, out_cols, capacity, written);
    free(rows);
    free(cols);
    return code;
}

/* 把擬合橢圓依近似周長拆成封閉輪廓。 */
int vizion_metrology_contour_ellipse(
    double row, double column, double phi, double radius1, double radius2, double resolution,
    double* out_rows, double* out_cols, int capacity, int* written)
{
    double spacing = resolution > 0.5 ? resolution : 0.5;
    double perimeter = GAUGE_TAU * sqrt((radius1 * radius1 + radius2 * radius2) / 2.0);
    int count;
    int index;
    double* rows;
    double* cols;
    int code;
    if (!(resolution > 0.0))
        return -1;
    count = (int)ceil(fmax(perimeter, 1.0) / spacing);
    if (count < 16)
        count = 16;
    rows = (double*)malloc((size_t)(count + 1) * sizeof(double));
    cols = (double*)malloc((size_t)(count + 1) * sizeof(double));
    if (!rows || !cols) {
        free(rows);
        free(cols);
        return -1;
    }
    for (index = 0; index <= count; index++) {
        double theta = GAUGE_TAU * (double)index / (double)count;
        cols[index] = column + radius1 * cos(theta) * cos(phi) - radius2 * sin(theta) * sin(phi);
        rows[index] = row + radius1 * cos(theta) * sin(phi) + radius2 * sin(theta) * cos(phi);
    }
    code = metro_write_contour(rows, cols, count + 1, out_rows, out_cols, capacity, written);
    free(rows);
    free(cols);
    return code;
}
