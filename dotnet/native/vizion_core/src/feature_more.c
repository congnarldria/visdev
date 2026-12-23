#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 65 批特徵：Förstner／FAST 角點、次像素極值與鞍點、共生矩陣與灰階平面統計。
   幾何與統計走純量，對齊 Python／OpenCV 的像素次序與 float32 中間值。
   x86 由 CMake 加上 -msse2 -mfpmath=sse，避免 x87 擴展精度把半徑與導數算歪。 */

static const int k_fast_dcol[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
static const int k_fast_drow[16] = {3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};
static const int k_facet_drow[9] = {-1, -1, -1, 0, 0, 0, 1, 1, 1};
static const int k_facet_dcol[9] = {-1, 0, 1, -1, 0, 1, -1, 0, 1};

/* numpy.linalg.pinv 對 3×3 二次設計矩陣的 6×9 偽逆，係數次序是 dx²、dy²、dx·dy、dx、dy、1。 */
static const double k_facet_pinv[6][9] = {
    {1.6666666666666691e-01, -3.3333333333333331e-01, 1.6666666666666669e-01, 1.6666666666666693e-01, -3.3333333333333343e-01, 1.6666666666666674e-01, 1.6666666666666663e-01, -3.3333333333333365e-01, 1.6666666666666663e-01},
    {1.6666666666666741e-01, 1.6666666666666696e-01, 1.6666666666666657e-01, -3.3333333333333298e-01, -3.3333333333333337e-01, -3.3333333333333365e-01, 1.6666666666666638e-01, 1.6666666666666638e-01, 1.6666666666666632e-01},
    {2.4999999999999992e-01, 5.6492960310516228e-17, -2.4999999999999967e-01, -2.1403898467405331e-16, -1.5017220827387876e-16, 9.8250088746085712e-17, -2.5000000000000011e-01, -1.2257900555508195e-16, 2.5000000000000000e-01},
    {-1.6666666666666663e-01, 8.7075967266538354e-17, 1.6666666666666674e-01, -1.6666666666666663e-01, 3.8652012644445977e-17, 1.6666666666666669e-01, -1.6666666666666677e-01, -1.2510753849623153e-17, 1.6666666666666657e-01},
    {-1.6666666666666666e-01, -1.6666666666666657e-01, -1.6666666666666666e-01, 7.9583688854054567e-17, 3.6085627032048971e-17, -5.0676163149586661e-17, 1.6666666666666660e-01, 1.6666666666666663e-01, 1.6666666666666657e-01},
    {-1.1111111111111173e-01, 2.2222222222222188e-01, -1.1111111111111094e-01, 2.2222222222222177e-01, 5.5555555555555558e-01, 2.2222222222222243e-01, -1.1111111111111074e-01, 2.2222222222222263e-01, -1.1111111111111072e-01}
};

static int canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    return 1;
}

static int finite_d(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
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

static int gauss_ksize(double sigma)
{
    int ksize = bankers_int(sigma * 6.0) | 1;
    if (ksize < 3)
        ksize = 3;
    if (ksize > 31)
        ksize = 31;
    return ksize;
}

/* 可分離高斯與一、二階導數核。先在 float64 正規化再轉 float32，對齊 Python _deriv_gauss_kernels。 */
static int gauss_kernels3(double sigma, float** smooth_out, float** first_out, float** second_out, int* radius_out)
{
    int radius = (int)ceil(sigma * 4.0);
    int n;
    int i;
    double variance = sigma * sigma;
    double sum = 0.0;
    double* smooth64;
    float* smooth;
    float* first;
    float* second = 0;
    if (radius < 1)
        radius = 1;
    n = radius * 2 + 1;
    smooth64 = (double*)malloc((size_t)n * sizeof(double));
    smooth = (float*)malloc((size_t)n * sizeof(float));
    first = (float*)malloc((size_t)n * sizeof(float));
    if (second_out)
        second = (float*)malloc((size_t)n * sizeof(float));
    if (!smooth64 || !smooth || !first || (second_out && !second)) {
        free(smooth64);
        free(smooth);
        free(first);
        free(second);
        return 0;
    }
    for (i = 0; i < n; i++) {
        double axis = (double)(i - radius);
        smooth64[i] = exp(-0.5 * axis * axis / variance);
        sum += smooth64[i];
    }
    for (i = 0; i < n; i++) {
        double axis = (double)(i - radius);
        double value = smooth64[i] / sum;
        smooth[i] = (float)value;
        first[i] = (float)((axis / variance) * value);
        if (second)
            second[i] = (float)(((axis * axis / (variance * variance)) - (1.0 / variance)) * value);
    }
    free(smooth64);
    *smooth_out = smooth;
    *first_out = first;
    if (second_out)
        *second_out = second;
    *radius_out = radius;
    return 1;
}

static void sep_filter(const float* src, float* dst, int width, int height, const float* kx, const float* ky, int radius)
{
    float* tmp = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    int y;
    int x;
    int k;
    int n = radius * 2 + 1;
    if (!tmp)
        return;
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
    if (!kernel || !raw) {
        free(kernel);
        free(raw);
        return;
    }
    for (i = 0; i < ksize; i++) {
        double x = (double)i - half;
        raw[i] = exp(scale * x * x);
        sum += raw[i];
    }
    for (i = 0; i < ksize; i++)
        kernel[i] = (float)(raw[i] / sum);
    sep_filter(src, dst, width, height, kernel, kernel, ksize / 2);
    free(kernel);
    free(raw);
}

static void gray_to_f32(const uint8_t* gray, float* image, int pixels)
{
    int i;
    for (i = 0; i < pixels; i++)
        image[i] = (float)gray[i];
}

static float neigh_max(const float* src, int width, int height, int y, int x)
{
    float best = src[y * width + x];
    int dy;
    int dx;
    for (dy = -1; dy <= 1; dy++) {
        for (dx = -1; dx <= 1; dx++) {
            int yy = y + dy;
            int xx = x + dx;
            float other;
            if ((unsigned)yy >= (unsigned)height || (unsigned)xx >= (unsigned)width)
                continue;
            other = src[yy * width + xx];
            if (other > best)
                best = other;
        }
    }
    return best;
}

static float neigh_min(const float* src, int width, int height, int y, int x)
{
    float best = src[y * width + x];
    int dy;
    int dx;
    for (dy = -1; dy <= 1; dy++) {
        for (dx = -1; dx <= 1; dx++) {
            int yy = y + dy;
            int xx = x + dx;
            float other;
            if ((unsigned)yy >= (unsigned)height || (unsigned)xx >= (unsigned)width)
                continue;
            other = src[yy * width + xx];
            if (other < best)
                best = other;
        }
    }
    return best;
}

static void sort_peaks(int* rows, int* cols, float* values, int count, int descending)
{
    int i;
    for (i = 1; i < count; i++) {
        int rr = rows[i];
        int cc = cols[i];
        float vv = values[i];
        int j = i;
        while (j > 0 && (descending ? values[j - 1] < vv : values[j - 1] > vv)) {
            rows[j] = rows[j - 1];
            cols[j] = cols[j - 1];
            values[j] = values[j - 1];
            j--;
        }
        rows[j] = rr;
        cols[j] = cc;
        values[j] = vv;
    }
}

/* 加權最小二乘把整數峰修到次像素。位移超過 1 像素就留在整數位置。 */
static void refine_corner(const float* gx, const float* gy, int width, int height, int row, int col, double sigma, double* out_row, double* out_col)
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

static int write_points(const double* src_r, const double* src_c, int count, double* rows, double* columns, int capacity, int* written)
{
    int i;
    *written = count;
    if (!rows || !columns)
        return 0;
    if (capacity < count)
        return -2;
    for (i = 0; i < count; i++) {
        rows[i] = src_r[i];
        columns[i] = src_c[i];
    }
    return 0;
}

static void facet_coeff(const float* gray, int width, int row, int col, double* coeff)
{
    double patch[9];
    int i;
    int j;
    for (i = 0; i < 9; i++)
        patch[i] = (double)gray[(row + k_facet_drow[i]) * width + (col + k_facet_dcol[i])];
    for (j = 0; j < 6; j++) {
        double sum = 0.0;
        for (i = 0; i < 9; i++)
            sum += patch[i] * k_facet_pinv[j][i];
        coeff[j] = sum;
    }
}

static double clip_shift(double value, double limit)
{
    if (value < -limit)
        return -limit;
    if (value > limit)
        return limit;
    return value;
}

/* Förstner 角點。結構張量的圓度與相對強度過門檻後，再用加權最小二乘修到次像素。 */
int vizion_points_foerstner(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double threshold,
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
    float* strength = 0;
    float* roundness = 0;
    float* smooth = 0;
    float* first = 0;
    int* peak_r = 0;
    int* peak_c = 0;
    float* peak_v = 0;
    double* out_r = 0;
    double* out_c = 0;
    int radius = 0;
    int ksize;
    int y, x, i;
    int npeak = 0;
    float peak = 0.0f;
    double limit;
    int code = -1;
    if (!gray || !written || !canvas_ok(width, height))
        return -1;
    if (!finite_d(sigma) || sigma <= 0.0 || !finite_d(threshold) || threshold < 0.0 || threshold > 1.0)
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
    strength = (float*)malloc((size_t)pixels * sizeof(float));
    roundness = (float*)malloc((size_t)pixels * sizeof(float));
    peak_r = (int*)malloc((size_t)pixels * sizeof(int));
    peak_c = (int*)malloc((size_t)pixels * sizeof(int));
    peak_v = (float*)malloc((size_t)pixels * sizeof(float));
    out_r = (double*)malloc((size_t)pixels * sizeof(double));
    out_c = (double*)malloc((size_t)pixels * sizeof(double));
    if (!image || !gx || !gy || !gxx || !gyy || !gxy || !sxx || !syy || !sxy || !strength || !roundness || !peak_r || !peak_c || !peak_v || !out_r || !out_c)
        goto done;
    gray_to_f32(gray, image, pixels);
    if (!gauss_kernels3(sigma, &smooth, &first, 0, &radius))
        goto done;
    sep_filter(image, gx, width, height, first, smooth, radius);
    sep_filter(image, gy, width, height, smooth, first, radius);
    for (i = 0; i < pixels; i++) {
        gxx[i] = gx[i] * gx[i];
        gyy[i] = gy[i] * gy[i];
        gxy[i] = gx[i] * gy[i];
    }
    ksize = gauss_ksize(sigma);
    gauss_blur_f32(gxx, sxx, width, height, ksize, sigma);
    gauss_blur_f32(gyy, syy, width, height, ksize, sigma);
    gauss_blur_f32(gxy, sxy, width, height, ksize, sigma);
    for (i = 0; i < pixels; i++) {
        float det = sxx[i] * syy[i] - sxy[i] * sxy[i];
        float trace = sxx[i] + syy[i];
        strength[i] = 0.0f;
        roundness[i] = 0.0f;
        if (trace > 1e-6f) {
            strength[i] = det / trace;
            roundness[i] = 4.0f * det / (trace * trace);
        }
        if (strength[i] > peak)
            peak = strength[i];
    }
    limit = (double)peak * threshold;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            float here = strength[y * width + x];
            if (!(roundness[y * width + x] >= 0.5f) || !((double)here >= limit) || !(here > 0.0f))
                continue;
            if (domain && !domain[y * width + x])
                continue;
            if (here != neigh_max(strength, width, height, y, x))
                continue;
            peak_r[npeak] = y;
            peak_c[npeak] = x;
            peak_v[npeak] = here;
            npeak++;
        }
    }
    sort_peaks(peak_r, peak_c, peak_v, npeak, 1);
    for (i = 0; i < npeak; i++)
        refine_corner(gx, gy, width, height, peak_r[i], peak_c[i], sigma, &out_r[i], &out_c[i]);
    code = write_points(out_r, out_c, npeak, rows, columns, capacity, written);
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
    free(strength);
    free(roundness);
    free(smooth);
    free(first);
    free(peak_r);
    free(peak_c);
    free(peak_v);
    free(out_r);
    free(out_c);
    return code;
}

static float fast_arc(const float* delta)
{
    float best = 0.0f;
    int start;
    int first = 1;
    for (start = 0; start < 16; start++) {
        float window = delta[start];
        int k;
        for (k = 1; k < 9; k++) {
            float value = delta[(start + k) & 15];
            if (value < window)
                window = value;
        }
        if (first || window > best) {
            best = window;
            first = 0;
        }
    }
    return best;
}

/* FAST 分數。半徑 3 的圓周上，連續 9 點都比中心亮或暗的最大對比。 */
static void fast_score(const float* gray, float* score, int width, int height)
{
    int pixels = width * height;
    int y, x, i;
    memset(score, 0, (size_t)pixels * sizeof(float));
    if (height < 7 || width < 7)
        return;
    for (y = 3; y < height - 3; y++) {
        for (x = 3; x < width - 3; x++) {
            float center = gray[y * width + x];
            float bright[16];
            float dark[16];
            float best_bright;
            float best_dark;
            for (i = 0; i < 16; i++) {
                float sample = gray[(y + k_fast_drow[i]) * width + (x + k_fast_dcol[i])];
                bright[i] = sample - center;
                dark[i] = center - sample;
            }
            best_bright = fast_arc(bright);
            best_dark = fast_arc(dark);
            score[y * width + x] = best_bright > best_dark ? best_bright : best_dark;
        }
    }
}

/* FAST 角點。分數過 MinGray 後可做 3×3 非極大抑制，再用 Förstner 的 Sigma=1 修到次像素。 */
int vizion_points_lepetit(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int min_gray, int nonmax,
    double* rows, double* columns, int capacity, int* written)
{
    int pixels;
    float* image = 0;
    float* score = 0;
    float* gx = 0;
    float* gy = 0;
    float* smooth = 0;
    float* first = 0;
    int* peak_r = 0;
    int* peak_c = 0;
    float* peak_v = 0;
    double* out_r = 0;
    double* out_c = 0;
    int radius = 0;
    int y, x, i;
    int npeak = 0;
    int code = -1;
    if (!gray || !written || !canvas_ok(width, height))
        return -1;
    if (min_gray < 1 || min_gray > 255 || (nonmax != 0 && nonmax != 1))
        return -1;
    pixels = width * height;
    image = (float*)malloc((size_t)pixels * sizeof(float));
    score = (float*)malloc((size_t)pixels * sizeof(float));
    gx = (float*)malloc((size_t)pixels * sizeof(float));
    gy = (float*)malloc((size_t)pixels * sizeof(float));
    peak_r = (int*)malloc((size_t)pixels * sizeof(int));
    peak_c = (int*)malloc((size_t)pixels * sizeof(int));
    peak_v = (float*)malloc((size_t)pixels * sizeof(float));
    out_r = (double*)malloc((size_t)pixels * sizeof(double));
    out_c = (double*)malloc((size_t)pixels * sizeof(double));
    if (!image || !score || !gx || !gy || !peak_r || !peak_c || !peak_v || !out_r || !out_c)
        goto done;
    gray_to_f32(gray, image, pixels);
    fast_score(image, score, width, height);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            float here = score[y * width + x];
            if (!(here >= (float)min_gray))
                continue;
            if (domain && !domain[y * width + x])
                continue;
            if (nonmax && here < neigh_max(score, width, height, y, x))
                continue;
            peak_r[npeak] = y;
            peak_c[npeak] = x;
            peak_v[npeak] = here;
            npeak++;
        }
    }
    sort_peaks(peak_r, peak_c, peak_v, npeak, 1);
    if (npeak > 0) {
        if (!gauss_kernels3(1.0, &smooth, &first, 0, &radius))
            goto done;
        sep_filter(image, gx, width, height, first, smooth, radius);
        sep_filter(image, gy, width, height, smooth, first, radius);
        for (i = 0; i < npeak; i++)
            refine_corner(gx, gy, width, height, peak_r[i], peak_c[i], 1.0, &out_r[i], &out_c[i]);
    }
    code = write_points(out_r, out_c, npeak, rows, columns, capacity, written);
done:
    free(image);
    free(score);
    free(gx);
    free(gy);
    free(smooth);
    free(first);
    free(peak_r);
    free(peak_c);
    free(peak_v);
    free(out_r);
    free(out_c);
    return code;
}

static int collect_facet_extrema(
    const float* gray, const uint8_t* domain, int width, int height,
    double limit, int maxima,
    int* peak_r, int* peak_c, float* peak_v)
{
    int npeak = 0;
    int y, x;
    if (height < 3 || width < 3)
        return 0;
    for (y = 1; y < height - 1; y++) {
        for (x = 1; x < width - 1; x++) {
            float here = gray[y * width + x];
            if (maxima) {
                if (!(here == neigh_max(gray, width, height, y, x)) || !(here > neigh_min(gray, width, height, y, x)) || !((double)here >= limit))
                    continue;
            } else {
                if (!(here == neigh_min(gray, width, height, y, x)) || !(here < neigh_max(gray, width, height, y, x)) || !((double)here <= limit))
                    continue;
            }
            if (domain && !domain[y * width + x])
                continue;
            peak_r[npeak] = y;
            peak_c[npeak] = x;
            peak_v[npeak] = here;
            npeak++;
        }
    }
    return npeak;
}

static void refine_facet(const float* gray, int width, int row, int col, int maxima, double* out_row, double* out_col)
{
    double coeff[6];
    double quad_x, quad_y, cross, linear_x, linear_y, disc;
    double shift_x = 0.0;
    double shift_y = 0.0;
    facet_coeff(gray, width, row, col, coeff);
    quad_x = coeff[0];
    quad_y = coeff[1];
    cross = coeff[2];
    linear_x = coeff[3];
    linear_y = coeff[4];
    disc = 4.0 * quad_x * quad_y - cross * cross;
    if (disc > 1e-6 && ((maxima && quad_x < 0.0 && quad_y < 0.0) || (!maxima && quad_x > 0.0 && quad_y > 0.0))) {
        shift_x = (cross * linear_y - 2.0 * quad_y * linear_x) / disc;
        shift_y = (cross * linear_x - 2.0 * quad_x * linear_y) / disc;
    }
    *out_row = (double)row + clip_shift(shift_y, 1.0);
    *out_col = (double)col + clip_shift(shift_x, 1.0);
}

/* 次像素局部極大或極小。facet 用 3×3 二次曲面，gauss 用高斯導數的牛頓步。 */
int vizion_local_extrema_sub_pix(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int filter, double sigma, double limit, int maxima,
    double* rows, double* columns, int capacity, int* written)
{
    int pixels;
    float* image = 0;
    float* value = 0;
    float* slope_col = 0;
    float* slope_row = 0;
    float* curve_col = 0;
    float* curve_row = 0;
    float* curve_cross = 0;
    float* smooth = 0;
    float* first = 0;
    float* second = 0;
    int* peak_r = 0;
    int* peak_c = 0;
    float* peak_v = 0;
    double* out_r = 0;
    double* out_c = 0;
    int radius = 0;
    int npeak = 0;
    int i;
    int code = -1;
    if (!gray || !written || !canvas_ok(width, height))
        return -1;
    if ((filter != 0 && filter != 1) || (maxima != 0 && maxima != 1) || !finite_d(sigma) || !finite_d(limit))
        return -1;
    if (filter == 1 && sigma <= 0.0)
        return -1;
    pixels = width * height;
    image = (float*)malloc((size_t)pixels * sizeof(float));
    peak_r = (int*)malloc((size_t)pixels * sizeof(int));
    peak_c = (int*)malloc((size_t)pixels * sizeof(int));
    peak_v = (float*)malloc((size_t)pixels * sizeof(float));
    out_r = (double*)malloc((size_t)pixels * sizeof(double));
    out_c = (double*)malloc((size_t)pixels * sizeof(double));
    if (!image || !peak_r || !peak_c || !peak_v || !out_r || !out_c)
        goto done;
    gray_to_f32(gray, image, pixels);
    if (filter == 0) {
        npeak = collect_facet_extrema(image, domain, width, height, limit, maxima, peak_r, peak_c, peak_v);
        sort_peaks(peak_r, peak_c, peak_v, npeak, maxima);
        for (i = 0; i < npeak; i++)
            refine_facet(image, width, peak_r[i], peak_c[i], maxima, &out_r[i], &out_c[i]);
        code = write_points(out_r, out_c, npeak, rows, columns, capacity, written);
        goto done;
    }
    value = (float*)malloc((size_t)pixels * sizeof(float));
    slope_col = (float*)malloc((size_t)pixels * sizeof(float));
    slope_row = (float*)malloc((size_t)pixels * sizeof(float));
    curve_col = (float*)malloc((size_t)pixels * sizeof(float));
    curve_row = (float*)malloc((size_t)pixels * sizeof(float));
    curve_cross = (float*)malloc((size_t)pixels * sizeof(float));
    if (!value || !slope_col || !slope_row || !curve_col || !curve_row || !curve_cross)
        goto done;
    if (!gauss_kernels3(sigma, &smooth, &first, &second, &radius))
        goto done;
    sep_filter(image, value, width, height, smooth, smooth, radius);
    sep_filter(image, slope_col, width, height, first, smooth, radius);
    sep_filter(image, slope_row, width, height, smooth, first, radius);
    sep_filter(image, curve_col, width, height, second, smooth, radius);
    sep_filter(image, curve_row, width, height, smooth, second, radius);
    sep_filter(image, curve_cross, width, height, first, first, radius);
    npeak = collect_facet_extrema(value, domain, width, height, limit, maxima, peak_r, peak_c, peak_v);
    sort_peaks(peak_r, peak_c, peak_v, npeak, maxima);
    for (i = 0; i < npeak; i++) {
        int row = peak_r[i];
        int col = peak_c[i];
        /* Python 在 float32 導數上做牛頓步，再加回 float64 座標。 */
        float lx = slope_col[row * width + col];
        float ly = slope_row[row * width + col];
        float lxx = curve_col[row * width + col];
        float lyy = curve_row[row * width + col];
        float lxy = curve_cross[row * width + col];
        float det = lxx * lyy - lxy * lxy;
        float shift_col = 0.0f;
        float shift_row = 0.0f;
        if (det > 1e-6f && ((maxima && lxx < 0.0f && lyy < 0.0f) || (!maxima && lxx > 0.0f && lyy > 0.0f))) {
            shift_col = (lxy * ly - lyy * lx) / det;
            shift_row = (lxy * lx - lxx * ly) / det;
        }
        out_r[i] = (double)row + clip_shift((double)shift_row, 0.5);
        out_c[i] = (double)col + clip_shift((double)shift_col, 0.5);
    }
    code = write_points(out_r, out_c, npeak, rows, columns, capacity, written);
done:
    free(image);
    free(value);
    free(slope_col);
    free(slope_row);
    free(curve_col);
    free(curve_row);
    free(curve_cross);
    free(smooth);
    free(first);
    free(second);
    free(peak_r);
    free(peak_c);
    free(peak_v);
    free(out_r);
    free(out_c);
    return code;
}

/* 次像素鞍點。兩個主曲率異號，彎曲中心落在像素內，再依曲率乘積由強到弱排列。 */
int vizion_saddle_points_sub_pix(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double threshold,
    double* rows, double* columns, int capacity, int* written)
{
    int pixels;
    float* image = 0;
    float* work = 0;
    int* peak_r = 0;
    int* peak_c = 0;
    double* peak_v = 0;
    double* out_r = 0;
    double* out_c = 0;
    int npeak = 0;
    int y, x, i;
    int code = -1;
    if (!gray || !written || !canvas_ok(width, height))
        return -1;
    if (!finite_d(sigma) || sigma < 0.0 || !finite_d(threshold) || threshold < 0.0)
        return -1;
    pixels = width * height;
    image = (float*)malloc((size_t)pixels * sizeof(float));
    work = (float*)malloc((size_t)pixels * sizeof(float));
    peak_r = (int*)malloc((size_t)pixels * sizeof(int));
    peak_c = (int*)malloc((size_t)pixels * sizeof(int));
    peak_v = (double*)malloc((size_t)pixels * sizeof(double));
    out_r = (double*)malloc((size_t)pixels * sizeof(double));
    out_c = (double*)malloc((size_t)pixels * sizeof(double));
    if (!image || !work || !peak_r || !peak_c || !peak_v || !out_r || !out_c)
        goto done;
    gray_to_f32(gray, image, pixels);
    if (sigma > 0.0) {
        gauss_blur_f32(image, work, width, height, gauss_ksize(sigma), sigma);
        memcpy(image, work, (size_t)pixels * sizeof(float));
    }
    if (height >= 3 && width >= 3) {
        for (y = 1; y < height - 1; y++) {
            for (x = 1; x < width - 1; x++) {
                float center = image[y * width + x];
                float curve_row = image[(y + 1) * width + x] - 2.0f * center + image[(y - 1) * width + x];
                float curve_col = image[y * width + (x + 1)] - 2.0f * center + image[y * width + (x - 1)];
                double coeff[6];
                double quad_x, quad_y, cross, linear_x, linear_y, disc;
                double shift_x = 0.0;
                double shift_y = 0.0;
                double strength;
                if (!(curve_row * curve_col < 0.0f))
                    continue;
                if (domain && !domain[y * width + x])
                    continue;
                facet_coeff(image, width, y, x, coeff);
                quad_x = coeff[0];
                quad_y = coeff[1];
                cross = coeff[2];
                linear_x = coeff[3];
                linear_y = coeff[4];
                disc = 4.0 * quad_x * quad_y - cross * cross;
                if (!(fabs(disc) > 1e-6))
                    continue;
                shift_x = (cross * linear_y - 2.0 * quad_y * linear_x) / disc;
                shift_y = (cross * linear_x - 2.0 * quad_x * linear_y) / disc;
                strength = fabs(quad_x * quad_y);
                if (!(quad_x * quad_y < 0.0) || !(strength >= threshold) || !(fabs(shift_x) <= 0.5) || !(fabs(shift_y) <= 0.5))
                    continue;
                peak_r[npeak] = y;
                peak_c[npeak] = x;
                peak_v[npeak] = strength;
                out_r[npeak] = (double)y + clip_shift(shift_y, 0.5);
                out_c[npeak] = (double)x + clip_shift(shift_x, 0.5);
                npeak++;
            }
        }
    }
    /* 先依掃描次序收下，再依強度排序；位移已寫進 out_*，排序時要一起搬。 */
    for (i = 1; i < npeak; i++) {
        int rr = peak_r[i];
        int cc = peak_c[i];
        double vv = peak_v[i];
        double orow = out_r[i];
        double ocol = out_c[i];
        int j = i;
        while (j > 0 && peak_v[j - 1] < vv) {
            peak_r[j] = peak_r[j - 1];
            peak_c[j] = peak_c[j - 1];
            peak_v[j] = peak_v[j - 1];
            out_r[j] = out_r[j - 1];
            out_c[j] = out_c[j - 1];
            j--;
        }
        peak_r[j] = rr;
        peak_c[j] = cc;
        peak_v[j] = vv;
        out_r[j] = orow;
        out_c[j] = ocol;
    }
    code = write_points(out_r, out_c, npeak, rows, columns, capacity, written);
done:
    free(image);
    free(work);
    free(peak_r);
    free(peak_c);
    free(peak_v);
    free(out_r);
    free(out_c);
    return code;
}

static int quantize_gray(uint8_t value, int bins)
{
    float scaled32 = (float)value * (float)(bins - 1);
    double scaled = (double)scaled32 / 255.0;
    int level = bankers_int(scaled);
    if (level < 0)
        return 0;
    if (level > bins - 1)
        return bins - 1;
    return level;
}

/* 灰階共生矩陣特徵。只算一個方向，矩陣不正規化成對稱，空區域或沒有配對時四個值都是 0。 */
int vizion_cooc_feature_image(
    const uint8_t* gray, const uint8_t* mask, int width, int height,
    int bins, int drow, int dcol,
    double* energy, double* correlation, double* homogeneity, double* contrast)
{
    int* levels = 0;
    double* matrix = 0;
    int pixels;
    int y, x;
    int row0, row1, col0, col1;
    double total = 0.0;
    double energy_v = 0.0, contrast_v = 0.0, homo_v = 0.0;
    double mean_row = 0.0, mean_col = 0.0, std_row = 0.0, std_col = 0.0, cov = 0.0;
    int i, j;
    int code = -1;
    if (!gray || !mask || !energy || !correlation || !homogeneity || !contrast || !canvas_ok(width, height))
        return -1;
    if (bins < 2 || bins > 32)
        return -1;
    if (!((drow == 0 && dcol == 1) || (drow == 1 && dcol == 1) || (drow == 1 && dcol == 0) || (drow == 1 && dcol == -1)))
        return -1;
    pixels = width * height;
    levels = (int*)malloc((size_t)pixels * sizeof(int));
    matrix = (double*)malloc((size_t)bins * (size_t)bins * sizeof(double));
    if (!levels || !matrix)
        goto done;
    memset(matrix, 0, (size_t)bins * (size_t)bins * sizeof(double));
    for (i = 0; i < pixels; i++)
        levels[i] = quantize_gray(gray[i], bins);
    row0 = drow < 0 ? -drow : 0;
    row1 = height - (drow > 0 ? drow : 0);
    col0 = dcol < 0 ? -dcol : 0;
    col1 = width - (dcol > 0 ? dcol : 0);
    for (y = row0; y < row1; y++) {
        for (x = col0; x < col1; x++) {
            int yb = y + drow;
            int xb = x + dcol;
            if (!mask[y * width + x] || !mask[yb * width + xb])
                continue;
            matrix[levels[y * width + x] * bins + levels[yb * width + xb]] += 1.0;
            total += 1.0;
        }
    }
    if (total <= 0.0) {
        *energy = 0.0;
        *correlation = 0.0;
        *homogeneity = 0.0;
        *contrast = 0.0;
        code = 0;
        goto done;
    }
    for (i = 0; i < bins; i++) {
        for (j = 0; j < bins; j++) {
            double p = matrix[i * bins + j] / total;
            int delta = i - j;
            energy_v += p * p;
            contrast_v += (double)(delta * delta) * p;
            homo_v += p / (1.0 + (double)(delta < 0 ? -delta : delta));
            mean_row += (double)i * p;
            mean_col += (double)j * p;
        }
    }
    for (i = 0; i < bins; i++) {
        for (j = 0; j < bins; j++) {
            double p = matrix[i * bins + j] / total;
            std_row += ((double)i - mean_row) * ((double)i - mean_row) * p;
            std_col += ((double)j - mean_col) * ((double)j - mean_col) * p;
            cov += ((double)i - mean_row) * ((double)j - mean_col) * p;
        }
    }
    std_row = sqrt(std_row);
    std_col = sqrt(std_col);
    *energy = energy_v;
    *homogeneity = homo_v;
    *contrast = contrast_v;
    *correlation = (std_row < 1e-12 || std_col < 1e-12) ? 0.0 : cov / (std_row * std_col);
    code = 0;
done:
    free(levels);
    free(matrix);
    return code;
}

/* 灰階分布的熵。只累加非零格子，底數 2；要自然對數時再乘 ln(2)。空區域回 0。 */
int vizion_entropy_gray(const uint8_t* gray, const uint8_t* mask, int pixels, int natural, double* entropy)
{
    int counts[256];
    int i;
    int total = 0;
    double value = 0.0;
    if (!gray || !mask || !entropy || pixels < 0 || (natural != 0 && natural != 1))
        return -1;
    memset(counts, 0, sizeof(counts));
    for (i = 0; i < pixels; i++) {
        if (mask[i]) {
            counts[gray[i]]++;
            total++;
        }
    }
    if (total == 0) {
        *entropy = 0.0;
        return 0;
    }
    for (i = 0; i < 256; i++) {
        if (counts[i] > 0) {
            double p = (double)counts[i] / (double)total;
            value -= p * (log(p) / log(2.0));
        }
    }
    if (natural)
        value *= log(2.0);
    *entropy = value;
    return 0;
}

static void lstsq_centered(const double* rows, const double* cols, const double* values, int n, double center_row, double center_col, double mean, double* alpha, double* beta)
{
    double aa = 0.0, ab = 0.0, bb = 0.0, ay = 0.0, by = 0.0;
    double trace, disc, l1, l2, rcond;
    int i;
    *alpha = 0.0;
    *beta = 0.0;
    if (n <= 0)
        return;
    for (i = 0; i < n; i++) {
        double ar = rows[i] - center_row;
        double ac = cols[i] - center_col;
        double v = values[i] - mean;
        aa += ar * ar;
        ab += ar * ac;
        bb += ac * ac;
        ay += ar * v;
        by += ac * v;
    }
    trace = aa + bb;
    disc = sqrt(fmax(0.0, (aa - bb) * (aa - bb) + 4.0 * ab * ab));
    l1 = 0.5 * (trace + disc);
    l2 = 0.5 * (trace - disc);
    rcond = (double)(n > 2 ? n : 2) * 2.220446049250313e-16;
    if (l1 <= 0.0)
        return;
    if (l2 > rcond * l1) {
        double det = aa * bb - ab * ab;
        *alpha = (bb * ay - ab * by) / det;
        *beta = (aa * by - ab * ay) / det;
        return;
    }
    /* 秩 1：取最小範數解，對齊 numpy.linalg.lstsq。 */
    {
        double vx, vy, denom, scale;
        if (fabs(ab) > 0.0 || fabs(aa - l1) > fabs(bb - l1)) {
            vx = l1 - bb;
            vy = ab;
            if (fabs(vx) + fabs(vy) == 0.0) {
                vx = ab;
                vy = l1 - aa;
            }
        } else {
            vx = ab;
            vy = l1 - aa;
        }
        denom = vx * vx + vy * vy;
        if (denom <= 0.0)
            return;
        scale = (vx * ay + vy * by) / (l1 * denom);
        *alpha = scale * vx;
        *beta = scale * vy;
    }
}

/* 用平面配區域裡的灰階。重心是面積中心，空區域五個平面量與偏差都是 0。 */
int vizion_gray_plane(
    const uint8_t* gray, const uint8_t* mask, int width, int height,
    double* mrow, double* mcol, double* alpha, double* beta, double* mean, double* deviation)
{
    double* rows = 0;
    double* cols = 0;
    double* values = 0;
    int pixels;
    int y, x, n = 0;
    double sum_r = 0.0, sum_c = 0.0, sum_v = 0.0;
    double center_row, center_col, mean_v, alpha_v, beta_v, acc = 0.0;
    int i;
    int code = -1;
    if (!gray || !mask || !mrow || !mcol || !alpha || !beta || !mean || !deviation || !canvas_ok(width, height))
        return -1;
    pixels = width * height;
    rows = (double*)malloc((size_t)pixels * sizeof(double));
    cols = (double*)malloc((size_t)pixels * sizeof(double));
    values = (double*)malloc((size_t)pixels * sizeof(double));
    if (!rows || !cols || !values)
        goto done;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (!mask[y * width + x])
                continue;
            rows[n] = (double)y;
            cols[n] = (double)x;
            values[n] = (double)gray[y * width + x];
            sum_r += rows[n];
            sum_c += cols[n];
            sum_v += values[n];
            n++;
        }
    }
    if (n == 0) {
        *mrow = 0.0;
        *mcol = 0.0;
        *alpha = 0.0;
        *beta = 0.0;
        *mean = 0.0;
        *deviation = 0.0;
        code = 0;
        goto done;
    }
    center_row = sum_r / (double)n;
    center_col = sum_c / (double)n;
    mean_v = sum_v / (double)n;
    lstsq_centered(rows, cols, values, n, center_row, center_col, mean_v, &alpha_v, &beta_v);
    for (i = 0; i < n; i++) {
        double residual = values[i] - mean_v - alpha_v * (rows[i] - center_row) - beta_v * (cols[i] - center_col);
        acc += residual * residual;
    }
    *mrow = center_row;
    *mcol = center_col;
    *alpha = alpha_v;
    *beta = beta_v;
    *mean = mean_v;
    *deviation = sqrt(acc / (double)n);
    code = 0;
done:
    free(rows);
    free(cols);
    free(values);
    return code;
}

/* 灰階加權面積與重心。Area 是灰階總和；總和不大於 0 時列與行回 0。 */
int vizion_area_center_gray(
    const uint8_t* gray, const uint8_t* mask, int width, int height,
    double* area, double* row, double* column)
{
    int y, x;
    double total = 0.0;
    double sum_r = 0.0;
    double sum_c = 0.0;
    int any = 0;
    if (!gray || !mask || !area || !row || !column || !canvas_ok(width, height))
        return -1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double value;
            if (!mask[y * width + x])
                continue;
            any = 1;
            value = (double)gray[y * width + x];
            total += value;
            sum_r += (double)y * value;
            sum_c += (double)x * value;
        }
    }
    *area = total;
    if (!any || total <= 0.0) {
        *row = 0.0;
        *column = 0.0;
        return 0;
    }
    *row = sum_r / total;
    *column = sum_c / total;
    return 0;
}

int vizion_feature_more_selftest(void)
{
    uint8_t square[40 * 40];
    uint8_t flat[16 * 16];
    uint8_t peak[48 * 48];
    uint8_t plane[8 * 8];
    uint8_t full[8 * 8];
    uint8_t empty[8 * 8];
    uint8_t saddle[21 * 21];
    uint8_t binary[2 * 4];
    uint8_t binary_mask[2 * 4];
    double rows[64];
    double cols[64];
    int written = 0;
    double energy, correlation, homogeneity, contrast;
    double entropy;
    double mrow, mcol, alpha, beta, mean, deviation;
    double area, grow, gcol;
    int y, x;
    memset(square, 0, sizeof(square));
    for (y = 10; y < 30; y++)
        for (x = 10; x < 30; x++)
            square[y * 40 + x] = 200;
    if (vizion_points_foerstner(square, 0, 40, 40, 1.5, 0.05, rows, cols, 64, &written) != 0 || written != 4)
        return 1;
    {
        int found = 0;
        int i;
        for (i = 0; i < written; i++) {
            if (fabs(rows[i] - 28.814343084202854) < 1e-6 && fabs(cols[i] - 28.814343111520923) < 1e-6)
                found = 1;
        }
        if (!found)
            return 2;
    }
    memset(flat, 0, sizeof(flat));
    if (vizion_points_foerstner(flat, 0, 16, 16, 1.0, 0.1, rows, cols, 64, &written) != 0 || written != 0)
        return 3;
    memset(peak, 0, sizeof(peak));
    peak[20 * 48 + 30] = 200;
    peak[20 * 48 + 31] = 100;
    if (vizion_local_extrema_sub_pix(peak, 0, 48, 48, 0, 1.0, 5.0, 1, rows, cols, 64, &written) != 0 || written != 1)
        return 4;
    if (fabs(rows[0] - 20.0) > 1e-12 || fabs(cols[0] - 30.166666666666668) > 1e-9)
        return 5;
    if (vizion_local_extrema_sub_pix(peak, 0, 48, 48, 1, 3.0, 5.0, 1, rows, cols, 64, &written) != 0 || written != 1)
        return 6;
    if (fabs(cols[0] - 30.33298435807228) > 1e-6)
        return 7;
    memset(binary, 0, sizeof(binary));
    binary[2] = 255;
    binary[3] = 255;
    binary[6] = 255;
    binary[7] = 255;
    memset(binary_mask, 255, sizeof(binary_mask));
    if (vizion_entropy_gray(binary, binary_mask, 8, 0, &entropy) != 0 || fabs(entropy - 1.0) > 1e-15)
        return 8;
    if (vizion_entropy_gray(binary, binary_mask, 8, 1, &entropy) != 0 || fabs(entropy - 0.6931471805599453) > 1e-15)
        return 9;
    memset(empty, 0, sizeof(empty));
    if (vizion_entropy_gray(binary, empty, 8, 0, &entropy) != 0 || entropy != 0.0)
        return 10;
    for (y = 0; y < 8; y++)
        for (x = 0; x < 8; x++) {
            plane[y * 8 + x] = (uint8_t)(10 + 2 * y + 3 * x);
            full[y * 8 + x] = 255;
        }
    if (vizion_gray_plane(plane, full, 8, 8, &mrow, &mcol, &alpha, &beta, &mean, &deviation) != 0)
        return 11;
    if (fabs(mrow - 3.5) > 1e-12 || fabs(mcol - 3.5) > 1e-12 || fabs(alpha - 2.0) > 1e-12 || fabs(beta - 3.0) > 1e-12 || fabs(mean - 27.5) > 1e-12)
        return 12;
    if (deviation > 1e-12)
        return 13;
    if (vizion_area_center_gray(plane, full, 8, 8, &area, &grow, &gcol) != 0 || fabs(area - 1760.0) > 1e-12)
        return 14;
    if (fabs(grow - 3.881818181818182) > 1e-12 || fabs(gcol - 4.072727272727272) > 1e-12)
        return 15;
    memset(plane, 0, sizeof(plane));
    if (vizion_area_center_gray(plane, full, 8, 8, &area, &grow, &gcol) != 0 || area != 0.0 || grow != 0.0 || gcol != 0.0)
        return 16;
    for (y = 0; y < 8; y++)
        for (x = 0; x < 8; x++)
            plane[y * 8 + x] = (uint8_t)(10 + 2 * y + 3 * x);
    if (vizion_cooc_feature_image(plane, full, 8, 8, 8, 0, 1, &energy, &correlation, &homogeneity, &contrast) != 0)
        return 17;
    if (fabs(energy - 0.6906887755102039) > 1e-12 || fabs(correlation - 0.6715507368448513) > 1e-12)
        return 18;
    if (fabs(homogeneity - 0.9553571428571428) > 1e-12 || fabs(contrast - 0.08928571428571429) > 1e-12)
        return 19;
    memset(plane, 40, sizeof(plane));
    if (vizion_cooc_feature_image(plane, full, 8, 8, 8, 0, 1, &energy, &correlation, &homogeneity, &contrast) != 0)
        return 20;
    if (energy != 1.0 || correlation != 0.0 || homogeneity != 1.0 || contrast != 0.0)
        return 21;
    if (vizion_cooc_feature_image(plane, empty, 8, 8, 8, 0, 1, &energy, &correlation, &homogeneity, &contrast) != 0)
        return 22;
    if (energy != 0.0 || correlation != 0.0 || homogeneity != 0.0 || contrast != 0.0)
        return 23;
    for (y = 0; y < 21; y++)
        for (x = 0; x < 21; x++) {
            int value = 128 + (x - 10) * (x - 10) - (y - 10) * (y - 10);
            if (value < 0) value = 0;
            if (value > 255) value = 255;
            saddle[y * 21 + x] = (uint8_t)value;
        }
    if (vizion_saddle_points_sub_pix(saddle, 0, 21, 21, 0.0, 0.2, rows, cols, 64, &written) != 0 || written < 1)
        return 24;
    if (fabs(rows[0] - 10.0) > 1e-9 || fabs(cols[0] - 10.0) > 1e-9)
        return 25;
    memset(flat, 80, sizeof(flat));
    if (vizion_saddle_points_sub_pix(flat, 0, 16, 16, 0.0, 0.2, rows, cols, 64, &written) != 0 || written != 0)
        return 26;
    return 0;
}
