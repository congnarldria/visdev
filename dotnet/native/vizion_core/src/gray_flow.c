#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Farneback 光流：金字塔、多項式展開、矩陣更新與盒濾波固定走純量。 */

#ifndef NAN
#define NAN (0.0 / 0.0)
#endif

#define FLOW_POLY_N 5
#define FLOW_WIN 21
#define FLOW_ITERS 3
#define FLOW_LEVELS 3
#define FLOW_MIN_SIZE 32
#define FLOW_BORDER 5

static const float flow_border_weight[FLOW_BORDER] = {0.14f, 0.14f, 0.4472f, 0.4472f, 0.4472f};

typedef struct flow_level {
    int width;
    int height;
    float* prev;
    float* next;
    float* r0;
    float* r1;
    float* mat;
    float* flow;
} flow_level;

/* 判斷數值是不是有限值，NaN 與無限大都算無效。 */
static int flow_finite(double value)
{
    return value == value && value <= 1.0e300 && value >= -1.0e300;
}

/* 依 OpenCV 的四捨六入五成雙，把浮點數收成整數。 */
static int flow_round_even_i(double value)
{
    double truncated;
    double frac;
    int whole;
    if (!flow_finite(value))
        return 0;
    if (value >= 2147483647.0)
        return 2147483647;
    if (value <= -2147483648.0)
        return -2147483647 - 1;
    truncated = floor(value);
    frac = value - truncated;
    whole = (int)truncated;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    if ((whole & 1) == 0)
        return whole;
    return whole + 1;
}

/* 取不大於該浮點數的整數，對應 OpenCV 的 cvFloor。 */
static int flow_floor_i(float value)
{
    int whole = (int)value;
    if ((float)whole > value)
        whole -= 1;
    return whole;
}

/* 以邊界反射且不重複邊緣像素的方式，把座標折回影像內。 */
static int flow_reflect101(int p, int n)
{
    if (n <= 1)
        return 0;
    while (p < 0 || p >= n) {
        if (p < 0)
            p = -p;
        else
            p = 2 * (n - 1) - p;
    }
    return p;
}

/* 把座標轉成無號數，方便用溢位判斷是否落在範圍外。 */
static uint32_t flow_u32(int value)
{
    return (uint32_t)value;
}

/* 檢查寬高與通道相乘後不會溢位，並寫回所需位元組數。 */
static int flow_mul_ok(int width, int height, int channels, size_t* bytes)
{
    size_t pixels;
    if (width < 1 || height < 1 || channels < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    pixels = (size_t)width * (size_t)height;
    if (pixels > ((size_t)-1) / (size_t)channels)
        return 0;
    *bytes = pixels * (size_t)channels;
    return 1;
}

/* 配置並清成零；數量溢位或配置失敗時回傳空指標。 */
static void* flow_alloc(size_t count, size_t size)
{
    if (count == 0 || size == 0)
        return NULL;
    if (count > ((size_t)-1) / size)
        return NULL;
    return calloc(count, size);
}

/* 產生 OpenCV 5 的一維高斯核，sigma 不大於 0 時改用固定小核。 */
static void flow_gauss_kernel(int n, double sigma, float* kernel)
{
    int i;
    int n2;
    double scale2;
    double sum;
    double mul;
    double values[64];
    if (n < 1 || n > 63 || (n & 1) == 0) {
        kernel[0] = 1.f;
        return;
    }
    if (sigma <= 0.0) {
        if (n == 1) {
            kernel[0] = 1.f;
            return;
        }
        if (n == 3) {
            kernel[0] = 0.25f;
            kernel[1] = 0.5f;
            kernel[2] = 0.25f;
            return;
        }
        if (n == 5) {
            kernel[0] = 0.0625f;
            kernel[1] = 0.25f;
            kernel[2] = 0.375f;
            kernel[3] = 0.25f;
            kernel[4] = 0.0625f;
            return;
        }
        if (n == 7) {
            kernel[0] = 0.03125f;
            kernel[1] = 0.109375f;
            kernel[2] = 0.21875f;
            kernel[3] = 0.28125f;
            kernel[4] = 0.21875f;
            kernel[5] = 0.109375f;
            kernel[6] = 0.03125f;
            return;
        }
        if (n == 9) {
            kernel[0] = 4.f / 256.f;
            kernel[1] = 13.f / 256.f;
            kernel[2] = 30.f / 256.f;
            kernel[3] = 51.f / 256.f;
            kernel[4] = 60.f / 256.f;
            kernel[5] = 51.f / 256.f;
            kernel[6] = 30.f / 256.f;
            kernel[7] = 13.f / 256.f;
            kernel[8] = 4.f / 256.f;
            return;
        }
        sigma = ((n - 1) * 0.5 - 1.0) * 0.3 + 0.8;
    }
    scale2 = -0.125 / (sigma * sigma);
    n2 = (n - 1) / 2;
    sum = 0.0;
    for (i = 0; i < n2; i++) {
        int x = 1 - n + i * 2;
        values[i] = exp(scale2 * (double)(x * x));
        sum += values[i];
    }
    sum = sum * 2.0 + 1.0;
    mul = 1.0 / sum;
    for (i = 0; i < n2; i++) {
        kernel[i] = (float)(values[i] * mul);
        kernel[n - 1 - i] = kernel[i];
    }
    kernel[n2] = (float)mul;
}

/* 以反射邊界做可分離高斯平滑，累加順序對齊 OpenCV 5。 */
static void flow_gaussian_blur(const float* src, float* dst, float* tmp, int width, int height, int ksize, double sigma)
{
    float kernel[64];
    int radius = ksize / 2;
    int x;
    int y;
    int t;
    flow_gauss_kernel(ksize, sigma, kernel);
    for (y = 0; y < height; y++) {
        const float* row = src + (size_t)y * (size_t)width;
        float* out = tmp + (size_t)y * (size_t)width;
        for (x = 0; x < width; x++) {
            float sum;
            if (ksize <= 5) {
                sum = row[x] * kernel[radius];
                for (t = 1; t <= radius; t++) {
                    float pair = row[flow_reflect101(x - t, width)] + row[flow_reflect101(x + t, width)];
                    sum = sum + kernel[radius + t] * pair;
                }
            } else {
                sum = kernel[0] * row[flow_reflect101(x - radius, width)];
                for (t = 1; t < ksize; t++)
                    sum = sum + kernel[t] * row[flow_reflect101(x - radius + t, width)];
            }
            out[x] = sum;
        }
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            float sum;
            if (ksize == 3) {
                float pair = tmp[(size_t)flow_reflect101(y - 1, height) * (size_t)width + (size_t)x]
                    + tmp[(size_t)flow_reflect101(y + 1, height) * (size_t)width + (size_t)x];
                sum = pair * kernel[2] + tmp[(size_t)y * (size_t)width + (size_t)x] * kernel[1];
            } else {
                sum = kernel[radius] * tmp[(size_t)y * (size_t)width + (size_t)x];
                for (t = 1; t <= radius; t++) {
                    float pair = tmp[(size_t)flow_reflect101(y - t, height) * (size_t)width + (size_t)x]
                        + tmp[(size_t)flow_reflect101(y + t, height) * (size_t)width + (size_t)x];
                    sum = sum + kernel[radius + t] * pair;
                }
            }
            dst[(size_t)y * (size_t)width + (size_t)x] = sum;
        }
    }
}

/* 依 OpenCV INTER_LINEAR 的半像素公式縮放單通道浮點圖。 */
static int flow_resize_linear(const float* src, int sw, int sh, float* dst, int dw, int dh)
{
    double scale_x;
    double scale_y;
    int dx;
    int dy;
    int xmin = 0;
    int xmax = dw;
    int* xofs;
    float* alpha;
    float* buf0;
    float* buf1;
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t)sw * (size_t)sh * sizeof(float));
        return 0;
    }
    xofs = (int*)flow_alloc((size_t)dw, sizeof(int));
    alpha = (float*)flow_alloc((size_t)dw * 2u, sizeof(float));
    buf0 = (float*)flow_alloc((size_t)dw, sizeof(float));
    buf1 = (float*)flow_alloc((size_t)dw, sizeof(float));
    if (xofs == NULL || alpha == NULL || buf0 == NULL || buf1 == NULL) {
        free(xofs);
        free(alpha);
        free(buf0);
        free(buf1);
        return -1;
    }
    scale_x = (double)sw / (double)dw;
    scale_y = (double)sh / (double)dh;
    for (dx = 0; dx < dw; dx++) {
        float fx = (float)(((double)dx + 0.5) * scale_x - 0.5);
        int sx = flow_floor_i(fx);
        fx = fx - (float)sx;
        if (sx < 0) {
            xmin = dx + 1;
            fx = 0.f;
            sx = 0;
        }
        if (sx + 1 >= sw) {
            if (dx < xmax)
                xmax = dx;
            if (sx >= sw - 1) {
                fx = 0.f;
                sx = sw - 1;
            }
        }
        xofs[dx] = sx;
        alpha[dx * 2] = 1.f - fx;
        alpha[dx * 2 + 1] = fx;
    }
    for (dy = 0; dy < dh; dy++) {
        float fy = (float)(((double)dy + 0.5) * scale_y - 0.5);
        int sy = flow_floor_i(fy);
        float b0;
        float b1;
        int k;
        fy = fy - (float)sy;
        if (sy < 0) {
            fy = 0.f;
            sy = 0;
        }
        if (sy >= sh - 1) {
            fy = 0.f;
            sy = sh - 1;
        }
        b0 = 1.f - fy;
        b1 = fy;
        for (k = 0; k < 2; k++) {
            int ssy = sy + k;
            const float* row;
            float* buf = k == 0 ? buf0 : buf1;
            if (ssy < 0)
                ssy = 0;
            if (ssy >= sh)
                ssy = sh - 1;
            row = src + (size_t)ssy * (size_t)sw;
            for (dx = 0; dx < dw; dx++) {
                int sx = xofs[dx];
                if (dx < xmin || dx >= xmax)
                    buf[dx] = row[sx];
                else
                    buf[dx] = row[sx] * alpha[dx * 2] + row[sx + 1] * alpha[dx * 2 + 1];
            }
        }
        for (dx = 0; dx < dw; dx++)
            dst[(size_t)dy * (size_t)dw + (size_t)dx] = buf0[dx] * b0 + buf1[dx] * b1;
    }
    free(xofs);
    free(alpha);
    free(buf0);
    free(buf1);
    return 0;
}

/* 用部分主元高斯消去求 6x6 矩陣的逆，供多項式展開使用。 */
static int flow_invert6(double g[6][6], double inv[6][6])
{
    double a[6][12];
    int i;
    int j;
    int k;
    for (i = 0; i < 6; i++) {
        for (j = 0; j < 6; j++) {
            a[i][j] = g[i][j];
            a[i][j + 6] = i == j ? 1.0 : 0.0;
        }
    }
    for (i = 0; i < 6; i++) {
        int pivot = i;
        double best = fabs(a[i][i]);
        for (k = i + 1; k < 6; k++) {
            double mag = fabs(a[k][i]);
            if (mag > best) {
                best = mag;
                pivot = k;
            }
        }
        if (best < 1.0e-18)
            return 0;
        if (pivot != i) {
            for (j = 0; j < 12; j++) {
                double tmp = a[i][j];
                a[i][j] = a[pivot][j];
                a[pivot][j] = tmp;
            }
        }
        {
            double diag = a[i][i];
            for (j = 0; j < 12; j++)
                a[i][j] /= diag;
        }
        for (k = 0; k < 6; k++) {
            double factor;
            if (k == i)
                continue;
            factor = a[k][i];
            for (j = 0; j < 12; j++)
                a[k][j] -= factor * a[i][j];
        }
    }
    for (i = 0; i < 6; i++) {
        for (j = 0; j < 6; j++)
            inv[i][j] = a[i][j + 6];
    }
    return 1;
}

/* 準備 Farneback 多項式展開的高斯權重與正規方程逆矩陣。 */
static int flow_prepare_gaussian(int n, double sigma, float* g, float* xg, float* xxg,
    double* ig11, double* ig03, double* ig33, double* ig55)
{
    int x;
    int y;
    double sum = 0.0;
    double matrix[6][6];
    double inv[6][6];
    if (sigma < (double)1.1920928955078125e-07)
        sigma = (double)n * 0.3;
    for (x = -n; x <= n; x++) {
        g[x + n] = (float)exp(-(double)(x * x) / (2.0 * sigma * sigma));
        sum += (double)g[x + n];
    }
    sum = 1.0 / sum;
    for (x = -n; x <= n; x++) {
        g[x + n] = (float)((double)g[x + n] * sum);
        xg[x + n] = (float)x * g[x + n];
        xxg[x + n] = (float)(x * x) * g[x + n];
    }
    memset(matrix, 0, sizeof(matrix));
    for (y = -n; y <= n; y++) {
        for (x = -n; x <= n; x++) {
            float gyx = g[y + n] * g[x + n];
            matrix[0][0] += (double)gyx;
            matrix[1][1] += (double)(gyx * (float)x * (float)x);
            matrix[3][3] += (double)(gyx * (float)x * (float)x * (float)x * (float)x);
            matrix[5][5] += (double)(gyx * (float)x * (float)x * (float)y * (float)y);
        }
    }
    matrix[2][2] = matrix[0][3] = matrix[0][4] = matrix[3][0] = matrix[4][0] = matrix[1][1];
    matrix[4][4] = matrix[3][3];
    matrix[3][4] = matrix[4][3] = matrix[5][5];
    if (!flow_invert6(matrix, inv))
        return 0;
    *ig11 = inv[1][1];
    *ig03 = inv[0][3];
    *ig33 = inv[3][3];
    *ig55 = inv[5][5];
    return 1;
}

/* 對每個像素做二次多項式展開，輸出五個係數。 */
static int flow_poly_exp(const float* src, float* dst, int width, int height, int n, double sigma)
{
    float g[FLOW_POLY_N * 2 + 1];
    float xg[FLOW_POLY_N * 2 + 1];
    float xxg[FLOW_POLY_N * 2 + 1];
    double ig11, ig03, ig33, ig55;
    float* row;
    float* buf;
    int y;
    int x;
    int k;
    if (!flow_prepare_gaussian(n, sigma, g, xg, xxg, &ig11, &ig03, &ig33, &ig55))
        return 0;
    row = (float*)flow_alloc((size_t)width * 3u, sizeof(float));
    buf = (float*)flow_alloc((size_t)(width + n * 2) * 3u, sizeof(float));
    if (row == NULL || buf == NULL) {
        free(row);
        free(buf);
        return 0;
    }
    for (y = 0; y < height; y++) {
        float g0 = g[n];
        int base = n * 3;
        for (x = 0; x < width; x++) {
            row[x * 3] = src[(size_t)y * (size_t)width + (size_t)x] * g0;
            row[x * 3 + 1] = 0.f;
            row[x * 3 + 2] = 0.f;
        }
        for (k = 1; k <= n; k++) {
            const float* s0 = src + (size_t)(y - k < 0 ? 0 : y - k) * (size_t)width;
            const float* s1 = src + (size_t)(y + k >= height ? height - 1 : y + k) * (size_t)width;
            float gk = g[n + k];
            float g1 = xg[n + k];
            float g2 = xxg[n + k];
            for (x = 0; x < width; x++) {
                float p = s0[x] + s1[x];
                row[x * 3] = row[x * 3] + gk * p;
                row[x * 3 + 1] = row[x * 3 + 1] + g1 * (s1[x] - s0[x]);
                row[x * 3 + 2] = row[x * 3 + 2] + g2 * p;
            }
        }
        memcpy(buf + base, row, (size_t)width * 3u * sizeof(float));
        for (x = 0; x < n * 3; x++) {
            buf[base - 1 - x] = buf[base + 2 - x];
            buf[base + width * 3 + x] = buf[base + width * 3 + x - 3];
        }
        for (x = 0; x < width; x++) {
            double b1, b2, b3, b4, b5, b6;
            float* out = dst + ((size_t)y * (size_t)width + (size_t)x) * 5u;
            g0 = g[n];
            b1 = (double)(buf[base + x * 3] * g0);
            b2 = 0.0;
            b3 = (double)(buf[base + x * 3 + 1] * g0);
            b4 = 0.0;
            b5 = (double)(buf[base + x * 3 + 2] * g0);
            b6 = 0.0;
            for (k = 1; k <= n; k++) {
                double tg = (double)(buf[base + (x + k) * 3] + buf[base + (x - k) * 3]);
                g0 = g[n + k];
                b1 += tg * (double)g0;
                b4 += tg * (double)xxg[n + k];
                /* 加減先留在 float，乘完再加進 double，和 OpenCV 的 Farneback 相同。 */
                b2 += (double)((buf[base + (x + k) * 3] - buf[base + (x - k) * 3]) * xg[n + k]);
                b3 += (double)((buf[base + (x + k) * 3 + 1] + buf[base + (x - k) * 3 + 1]) * g0);
                b6 += (double)((buf[base + (x + k) * 3 + 1] - buf[base + (x - k) * 3 + 1]) * xg[n + k]);
                b5 += (double)((buf[base + (x + k) * 3 + 2] + buf[base + (x - k) * 3 + 2]) * g0);
            }
            out[1] = (float)(b2 * ig11);
            out[0] = (float)(b3 * ig11);
            out[3] = (float)(b1 * ig03 + b4 * ig33);
            out[2] = (float)(b1 * ig03 + b5 * ig33);
            out[4] = (float)(b6 * ig55);
        }
    }
    free(row);
    free(buf);
    return 1;
}

/* 依目前位移對兩張多項式圖做雙線性取樣，累加成 2x2 方程。 */
static void flow_update_matrices(const float* r0, const float* r1, const float* flow, float* mat,
    int width, int height, int y0, int y1)
{
    int x;
    int y;
    for (y = y0; y < y1; y++) {
        for (x = 0; x < width; x++) {
            size_t pixel = (size_t)y * (size_t)width + (size_t)x;
            float dx = flow[pixel * 2u];
            float dy = flow[pixel * 2u + 1u];
            float fx = (float)x + dx;
            float fy = (float)y + dy;
            int x1 = flow_floor_i(fx);
            int y1i = flow_floor_i(fy);
            float r2, r3, r4, r5, r6;
            const float* base0 = r0 + pixel * 5u;
            fx = fx - (float)x1;
            fy = fy - (float)y1i;
            if (flow_u32(x1) < flow_u32(width - 1) && flow_u32(y1i) < flow_u32(height - 1)) {
                const float* ptr = r1 + ((size_t)y1i * (size_t)width + (size_t)x1) * 5u;
                size_t step = (size_t)width * 5u;
                float a00 = (1.f - fx) * (1.f - fy);
                float a01 = fx * (1.f - fy);
                float a10 = (1.f - fx) * fy;
                float a11 = fx * fy;
                r2 = a00 * ptr[0] + a01 * ptr[5] + a10 * ptr[step] + a11 * ptr[step + 5u];
                r3 = a00 * ptr[1] + a01 * ptr[6] + a10 * ptr[step + 1u] + a11 * ptr[step + 6u];
                r4 = a00 * ptr[2] + a01 * ptr[7] + a10 * ptr[step + 2u] + a11 * ptr[step + 7u];
                r5 = a00 * ptr[3] + a01 * ptr[8] + a10 * ptr[step + 3u] + a11 * ptr[step + 8u];
                r6 = a00 * ptr[4] + a01 * ptr[9] + a10 * ptr[step + 4u] + a11 * ptr[step + 9u];
                r4 = (base0[2] + r4) * 0.5f;
                r5 = (base0[3] + r5) * 0.5f;
                r6 = (base0[4] + r6) * 0.25f;
            } else {
                r2 = 0.f;
                r3 = 0.f;
                r4 = base0[2];
                r5 = base0[3];
                r6 = base0[4] * 0.5f;
            }
            r2 = (base0[0] - r2) * 0.5f;
            r3 = (base0[1] - r3) * 0.5f;
            r2 += r4 * dy + r6 * dx;
            r3 += r6 * dy + r5 * dx;
            if (flow_u32(x - FLOW_BORDER) >= flow_u32(width - FLOW_BORDER * 2)
                || flow_u32(y - FLOW_BORDER) >= flow_u32(height - FLOW_BORDER * 2)) {
                float scale = x < FLOW_BORDER ? flow_border_weight[x] : 1.f;
                scale = scale * (x >= width - FLOW_BORDER ? flow_border_weight[width - x - 1] : 1.f);
                scale = scale * (y < FLOW_BORDER ? flow_border_weight[y] : 1.f);
                scale = scale * (y >= height - FLOW_BORDER ? flow_border_weight[height - y - 1] : 1.f);
                r2 *= scale;
                r3 *= scale;
                r4 *= scale;
                r5 *= scale;
                r6 *= scale;
            }
            {
                float* out = mat + pixel * 5u;
                out[0] = r4 * r4 + r6 * r6;
                out[1] = (r4 + r5) * r6;
                out[2] = r5 * r5 + r6 * r6;
                out[3] = r4 * r2 + r6 * r3;
                out[4] = r6 * r2 + r5 * r3;
            }
        }
    }
}

/* 對方程做盒濾波後解出位移，並在迭代中途分段更新矩陣。 */
static int flow_update_blur(const float* r0, const float* r1, float* flow, float* mat,
    int width, int height, int block, int update)
{
    int m = block / 2;
    int y0 = 0;
    int min_stripe = (1 << 10) / width;
    double scale = 1.0 / ((double)block * (double)block);
    double* raw;
    double* vsum;
    int x;
    int y;
    if (min_stripe < block)
        min_stripe = block;
    raw = (double*)flow_alloc((size_t)(width + m * 2 + 2) * 5u, sizeof(double));
    if (raw == NULL)
        return -1;
    vsum = raw + (m + 1) * 5;
    for (x = 0; x < width * 5; x++)
        vsum[x] = (double)(mat[x] * (float)(m + 2));
    for (y = 1; y < m; y++) {
        const float* row = mat + (size_t)(y < height ? y : height - 1) * (size_t)width * 5u;
        for (x = 0; x < width * 5; x++)
            vsum[x] += (double)row[x];
    }
    for (y = 0; y < height; y++) {
        const float* row0 = mat + (size_t)(y - m - 1 > 0 ? y - m - 1 : 0) * (size_t)width * 5u;
        const float* row1 = mat + (size_t)(y + m < height - 1 ? y + m : height - 1) * (size_t)width * 5u;
        double g11, g12, g22, h1, h2;
        int y1;
        for (x = 0; x < width * 5; x++)
            vsum[x] += (double)(row1[x] - row0[x]);
        for (x = 0; x < (m + 1) * 5; x++) {
            vsum[-1 - x] = vsum[4 - x];
            vsum[width * 5 + x] = vsum[width * 5 + x - 5];
        }
        g11 = vsum[0] * (double)(m + 2);
        g12 = vsum[1] * (double)(m + 2);
        g22 = vsum[2] * (double)(m + 2);
        h1 = vsum[3] * (double)(m + 2);
        h2 = vsum[4] * (double)(m + 2);
        for (x = 1; x < m; x++) {
            g11 += vsum[x * 5];
            g12 += vsum[x * 5 + 1];
            g22 += vsum[x * 5 + 2];
            h1 += vsum[x * 5 + 3];
            h2 += vsum[x * 5 + 4];
        }
        for (x = 0; x < width; x++) {
            double g11s, g12s, g22s, h1s, h2s, idet;
            g11 += vsum[(x + m) * 5] - vsum[(x - m) * 5 - 5];
            g12 += vsum[(x + m) * 5 + 1] - vsum[(x - m) * 5 - 4];
            g22 += vsum[(x + m) * 5 + 2] - vsum[(x - m) * 5 - 3];
            h1 += vsum[(x + m) * 5 + 3] - vsum[(x - m) * 5 - 2];
            h2 += vsum[(x + m) * 5 + 4] - vsum[(x - m) * 5 - 1];
            g11s = g11 * scale;
            g12s = g12 * scale;
            g22s = g22 * scale;
            h1s = h1 * scale;
            h2s = h2 * scale;
            idet = 1.0 / (g11s * g22s - g12s * g12s + 1.0e-3);
            flow[((size_t)y * (size_t)width + (size_t)x) * 2u] = (float)((g11s * h2s - g12s * h1s) * idet);
            flow[((size_t)y * (size_t)width + (size_t)x) * 2u + 1u] = (float)((g22s * h1s - g12s * h2s) * idet);
        }
        y1 = y == height - 1 ? height : y - block;
        if (update && (y1 == height || y1 >= y0 + min_stripe)) {
            if (y1 > y0)
                flow_update_matrices(r0, r1, flow, mat, width, height, y0, y1);
            y0 = y1;
        }
    }
    free(raw);
    return 0;
}

/* 釋放單一金字塔層配置的影像、係數、矩陣與位移。 */
static void flow_free_level(flow_level* level)
{
    free(level->prev);
    free(level->next);
    free(level->r0);
    free(level->r1);
    free(level->mat);
    free(level->flow);
    memset(level, 0, sizeof(*level));
}

/* 由粗到細跑 Farneback 金字塔，得到與影像同尺寸的位移場。 */
static int flow_compute(const uint8_t* first, const uint8_t* second, float* flow_xy, int width, int height)
{
    size_t pixels;
    float* full0;
    float* full1;
    float* blur0;
    float* blur1;
    float* tmp;
    float* prev_flow = NULL;
    int prev_w = 0;
    int prev_h = 0;
    int levels = FLOW_LEVELS;
    int k;
    int i;
    double scale;
    size_t index;
    if (!flow_mul_ok(width, height, 1, &pixels))
        return -1;
    full0 = (float*)flow_alloc(pixels, sizeof(float));
    full1 = (float*)flow_alloc(pixels, sizeof(float));
    blur0 = (float*)flow_alloc(pixels, sizeof(float));
    blur1 = (float*)flow_alloc(pixels, sizeof(float));
    tmp = (float*)flow_alloc(pixels, sizeof(float));
    if (full0 == NULL || full1 == NULL || blur0 == NULL || blur1 == NULL || tmp == NULL) {
        free(full0);
        free(full1);
        free(blur0);
        free(blur1);
        free(tmp);
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        full0[index] = (float)first[index];
        full1[index] = (float)second[index];
    }
    scale = 1.0;
    for (k = 0; k < FLOW_LEVELS; k++) {
        scale *= 0.5;
        if ((double)width * scale < (double)FLOW_MIN_SIZE || (double)height * scale < (double)FLOW_MIN_SIZE)
            break;
    }
    levels = k;
    for (k = levels; k >= 0; k--) {
        int smooth;
        int level_w;
        int level_h;
        double sigma;
        size_t level_pixels;
        flow_level level;
        memset(&level, 0, sizeof(level));
        scale = 1.0;
        for (i = 0; i < k; i++)
            scale *= 0.5;
        sigma = (1.0 / scale - 1.0) * 0.5;
        smooth = flow_round_even_i(sigma * 5.0) | 1;
        if (smooth < 3)
            smooth = 3;
        level_w = flow_round_even_i((double)width * scale);
        level_h = flow_round_even_i((double)height * scale);
        if (level_w < 1)
            level_w = 1;
        if (level_h < 1)
            level_h = 1;
        if (!flow_mul_ok(level_w, level_h, 1, &level_pixels)) {
            free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
            return -1;
        }
        level.width = level_w;
        level.height = level_h;
        level.prev = (float*)flow_alloc(level_pixels, sizeof(float));
        level.next = (float*)flow_alloc(level_pixels, sizeof(float));
        level.r0 = (float*)flow_alloc(level_pixels * 5u, sizeof(float));
        level.r1 = (float*)flow_alloc(level_pixels * 5u, sizeof(float));
        level.mat = (float*)flow_alloc(level_pixels * 5u, sizeof(float));
        level.flow = (float*)flow_alloc(level_pixels * 2u, sizeof(float));
        if (level.prev == NULL || level.next == NULL || level.r0 == NULL || level.r1 == NULL
            || level.mat == NULL || level.flow == NULL) {
            flow_free_level(&level);
            free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
            return -1;
        }
        if (prev_flow == NULL) {
            memset(level.flow, 0, level_pixels * 2u * sizeof(float));
        } else {
            float* plane_x = (float*)flow_alloc((size_t)prev_w * (size_t)prev_h, sizeof(float));
            float* plane_y = (float*)flow_alloc((size_t)prev_w * (size_t)prev_h, sizeof(float));
            float* up_x = (float*)flow_alloc(level_pixels, sizeof(float));
            float* up_y = (float*)flow_alloc(level_pixels, sizeof(float));
            if (plane_x == NULL || plane_y == NULL || up_x == NULL || up_y == NULL) {
                free(plane_x); free(plane_y); free(up_x); free(up_y);
                flow_free_level(&level);
                free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
                return -1;
            }
            for (index = 0; index < (size_t)prev_w * (size_t)prev_h; index++) {
                plane_x[index] = prev_flow[index * 2u];
                plane_y[index] = prev_flow[index * 2u + 1u];
            }
            if (flow_resize_linear(plane_x, prev_w, prev_h, up_x, level_w, level_h) != 0
                || flow_resize_linear(plane_y, prev_w, prev_h, up_y, level_w, level_h) != 0) {
                free(plane_x); free(plane_y); free(up_x); free(up_y);
                flow_free_level(&level);
                free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
                return -1;
            }
            for (index = 0; index < level_pixels; index++) {
                level.flow[index * 2u] = up_x[index] * 2.f;
                level.flow[index * 2u + 1u] = up_y[index] * 2.f;
            }
            free(plane_x); free(plane_y); free(up_x); free(up_y);
        }
        flow_gaussian_blur(full0, blur0, tmp, width, height, smooth, sigma);
        flow_gaussian_blur(full1, blur1, tmp, width, height, smooth, sigma);
        if (flow_resize_linear(blur0, width, height, level.prev, level_w, level_h) != 0
            || flow_resize_linear(blur1, width, height, level.next, level_w, level_h) != 0
            || !flow_poly_exp(level.prev, level.r0, level_w, level_h, FLOW_POLY_N, 1.2)
            || !flow_poly_exp(level.next, level.r1, level_w, level_h, FLOW_POLY_N, 1.2)) {
            flow_free_level(&level);
            free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
            return -1;
        }
        flow_update_matrices(level.r0, level.r1, level.flow, level.mat, level_w, level_h, 0, level_h);
        for (i = 0; i < FLOW_ITERS; i++) {
            if (flow_update_blur(level.r0, level.r1, level.flow, level.mat, level_w, level_h, FLOW_WIN, i < FLOW_ITERS - 1) != 0) {
                flow_free_level(&level);
                free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
                return -1;
            }
        }
        free(prev_flow);
        prev_flow = level.flow;
        prev_w = level_w;
        prev_h = level_h;
        level.flow = NULL;
        flow_free_level(&level);
    }
    if (prev_flow == NULL || prev_w != width || prev_h != height) {
        free(full0); free(full1); free(blur0); free(blur1); free(tmp); free(prev_flow);
        return -1;
    }
    memcpy(flow_xy, prev_flow, pixels * 2u * sizeof(float));
    free(prev_flow);
    free(full0);
    free(full1);
    free(blur0);
    free(blur1);
    free(tmp);
    return 0;
}

/* 把像素位移收成 8 位元，128 代表沒動，超出範圍就截斷。 */
static uint8_t flow_encode(float displacement, double scale)
{
    double value;
    int rounded;
    if (!flow_finite((double)displacement) || !flow_finite(scale) || scale <= 0.0)
        return 0;
    value = 128.0 + (double)displacement / scale;
    if (!flow_finite(value))
        return value > 0.0 ? 255 : 0;
    rounded = flow_round_even_i(value);
    if (rounded < 0)
        return 0;
    if (rounded > 255)
        return 255;
    return (uint8_t)rounded;
}

/* 以 OpenCV 5 Farneback 估計兩張灰階圖的稠密位移，flow_xy 交錯存放行位移與列位移。 */
VIZION_EXPORT int VIZION_CALL vizion_farneback_flow(
    const uint8_t* first, const uint8_t* second, float* flow_xy, int width, int height)
{
    if (first == NULL || second == NULL || flow_xy == NULL)
        return -1;
    return flow_compute(first, second, flow_xy, width, height);
}

/* 把 Farneback 位移收成 8 位元：128 代表沒動，列與行分開輸出。 */
VIZION_EXPORT int VIZION_CALL vizion_optical_flow_mg(
    const uint8_t* first, const uint8_t* second, uint8_t* row_flow, uint8_t* col_flow,
    int width, int height, double scale)
{
    size_t pixels;
    float* flow;
    size_t index;
    if (first == NULL || second == NULL || row_flow == NULL || col_flow == NULL)
        return -1;
    if (!flow_finite(scale) || scale <= 0.0)
        return -1;
    if (!flow_mul_ok(width, height, 1, &pixels))
        return -1;
    flow = (float*)flow_alloc(pixels * 2u, sizeof(float));
    if (flow == NULL)
        return -1;
    if (flow_compute(first, second, flow, width, height) != 0) {
        free(flow);
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        col_flow[index] = flow_encode(flow[index * 2u], scale);
        row_flow[index] = flow_encode(flow[index * 2u + 1u], scale);
    }
    free(flow);
    return 0;
}

/* 檢查空指標、無效尺寸、相同圖零位移與範例圓點平移。 */
VIZION_EXPORT int VIZION_CALL vizion_optical_flow_selftest(void)
{
    uint8_t first[80 * 64];
    uint8_t second[80 * 64];
    uint8_t row[80 * 64];
    uint8_t col[80 * 64];
    float flow[80 * 64 * 2];
    int x;
    int y;
    int index;
    if (vizion_optical_flow_mg(NULL, first, row, col, 8, 8, 1.0) == 0)
        return 1;
    if (vizion_optical_flow_mg(first, second, row, col, 0, 8, 1.0) == 0)
        return 2;
    if (vizion_optical_flow_mg(first, second, row, col, 8, 8, 0.0) == 0)
        return 3;
    if (vizion_optical_flow_mg(first, second, row, col, 8, 8, NAN) == 0)
        return 4;
    if (vizion_optical_flow_mg(first, second, row, col, 8, 8, -1.0) == 0)
        return 16;
    if (vizion_optical_flow_mg(first, second, row, col, 8, 8, INFINITY) == 0)
        return 17;
    if (vizion_farneback_flow(first, second, NULL, 8, 8) == 0)
        return 18;
    for (y = 0; y < 64; y++) {
        for (x = 0; x < 64; x++) {
            int dx = x - 32;
            int dy = y - 32;
            first[y * 64 + x] = (dx * dx + dy * dy <= 16 * 16) ? 220 : 20;
        }
    }
    if (vizion_farneback_flow(first, first, flow, 64, 64) != 0)
        return 5;
    for (index = 0; index < 64 * 64; index++) {
        if (flow[index * 2] != 0.f || flow[index * 2 + 1] != 0.f)
            return 6;
    }
    if (vizion_optical_flow_mg(first, first, row, col, 64, 64, 1.0) != 0)
        return 7;
    for (index = 0; index < 64 * 64; index++) {
        if (row[index] != 128 || col[index] != 128)
            return 8;
    }
    for (y = 0; y < 60; y++) {
        for (x = 0; x < 80; x++) {
            int dx = x - 30;
            int dy = y - 30;
            first[y * 80 + x] = (dx * dx + dy * dy <= 16 * 16) ? 220 : 20;
            second[y * 80 + x] = 20;
        }
    }
    for (y = 0; y < 60; y++) {
        for (x = 0; x < 80; x++) {
            int sx = x - 4;
            if (sx >= 0)
                second[y * 80 + x] = first[y * 80 + sx];
        }
    }
    if (vizion_optical_flow_mg(first, second, row, col, 80, 60, 1.0) != 0)
        return 9;
    if (col[30 * 80 + 30] < 131 || col[30 * 80 + 30] > 133)
        return 10;
    if (row[30 * 80 + 30] < 127 || row[30 * 80 + 30] > 129)
        return 11;
    {
        uint8_t tiny_a[8 * 8];
        uint8_t tiny_b[8 * 8];
        uint8_t tiny_row[8 * 8];
        uint8_t tiny_col[8 * 8];
        for (index = 0; index < 64; index++) {
            tiny_a[index] = 40;
            tiny_b[index] = 40;
        }
        if (vizion_optical_flow_mg(tiny_a, tiny_b, tiny_row, tiny_col, 8, 8, 1.0) != 0)
            return 12;
        for (index = 0; index < 64; index++) {
            if (tiny_row[index] != 128 || tiny_col[index] != 128)
                return 13;
        }
    }
    {
        uint8_t flat[40 * 40];
        uint8_t flat_row[40 * 40];
        uint8_t flat_col[40 * 40];
        memset(flat, 90, sizeof(flat));
        if (vizion_optical_flow_mg(flat, flat, flat_row, flat_col, 40, 40, 1.0) != 0)
            return 14;
        memset(flat, 0, sizeof(flat));
        if (vizion_optical_flow_mg(flat, flat, flat_row, flat_col, 40, 40, 1.0) != 0)
            return 15;
    }
    return 0;
}
