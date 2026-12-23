#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 66 批特徵：二維直方圖、Harris 回應、內插讀灰階、範圍／量化直方圖與灰階等效橢圓。
   像素掃描與 Sobel／box 加總走純量，對齊 Python／OpenCV 的 float32 中間值與捨入。
   x86 由 CMake 加上 -msse2 -mfpmath=sse，避免 x87 擴展精度把導數與回應算歪。 */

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

static int reflect101(int index, int length)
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

static double bankers(double value)
{
    double sign = value < 0.0 ? -1.0 : 1.0;
    double mag = fabs(value);
    double bas = floor(mag);
    double frac = mag - bas;
    double rounded;
    if (frac > 0.5)
        rounded = bas + 1.0;
    else if (frac < 0.5)
        rounded = bas;
    else
        rounded = (((long long)bas) & 1) ? bas + 1.0 : bas;
    return sign * rounded;
}

static float as_f32(double value)
{
    return (float)value;
}

/* 兩張同尺寸灰階圖在定義域交集上累加 256×256 計數，超過 255 記成 255。 */
int vizion_histo_2dim(
    const uint8_t* gray1, const uint8_t* gray2,
    const uint8_t* domain1, const uint8_t* domain2,
    int width, int height, uint8_t* histo)
{
    int pixels;
    int index;
    int* counts;
    if (!gray1 || !gray2 || !histo || !canvas_ok(width, height))
        return -1;
    pixels = width * height;
    counts = (int*)calloc(256 * 256, sizeof(int));
    if (!counts)
        return -1;
    for (index = 0; index < pixels; index++) {
        if (domain1 && !domain1[index])
            continue;
        if (domain2 && !domain2[index])
            continue;
        counts[(int)gray1[index] * 256 + (int)gray2[index]]++;
    }
    for (index = 0; index < 256 * 256; index++)
        histo[index] = counts[index] > 255 ? 255 : (uint8_t)counts[index];
    free(counts);
    return 0;
}

static void sep_filter(const float* src, int width, int height, const float* kx, int nx, const float* ky, int ny, float* dst, float* tmp)
{
    int y;
    int x;
    int k;
    int rx = nx / 2;
    int ry = ny / 2;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (k = 0; k < nx; k++)
                sum += (double)src[y * width + reflect101(x + k - rx, width)] * (double)kx[k];
            tmp[y * width + x] = as_f32(sum);
        }
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (k = 0; k < ny; k++)
                sum += (double)tmp[reflect101(y + k - ry, height) * width + x] * (double)ky[k];
            dst[y * width + x] = as_f32(sum);
        }
    }
}

static void box_sum(const float* src, int width, int height, int block, float* dst)
{
    int y;
    int x;
    int yy;
    int xx;
    int radius = block / 2;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double sum = 0.0;
            for (yy = -radius; yy <= radius; yy++) {
                for (xx = -radius; xx <= radius; xx++)
                    sum += (double)src[reflect101(y + yy, height) * width + reflect101(x + xx, width)];
            }
            dst[y * width + x] = as_f32(sum);
        }
    }
}

/* OpenCV 5 cornerHarris：ksize 3 的 Sobel 乘 1/(4*block*255)，box 加總後算 det-k*trace^2，再映射到 128 附近。 */
int vizion_corner_response(const uint8_t* gray, int width, int height, int block, double weight, double scale, uint8_t* out)
{
    int pixels;
    int index;
    float* src = 0;
    float* dx = 0;
    float* dy = 0;
    float* tmp = 0;
    float* xx = 0;
    float* xy = 0;
    float* yy = 0;
    float* box_x = 0;
    float* box_y = 0;
    float* box_xy = 0;
    float kx[3];
    float ky[3];
    float sx[3];
    float sy[3];
    double sobel_scale;
    int code = -1;
    if (!gray || !out || !canvas_ok(width, height))
        return -1;
    if (block != 3 && block != 5 && block != 7)
        return -1;
    if (!finite_d(weight) || weight < 0.0 || !finite_d(scale) || scale <= 0.0)
        return -1;
    pixels = width * height;
    src = (float*)malloc((size_t)pixels * sizeof(float));
    dx = (float*)malloc((size_t)pixels * sizeof(float));
    dy = (float*)malloc((size_t)pixels * sizeof(float));
    tmp = (float*)malloc((size_t)pixels * sizeof(float));
    xx = (float*)malloc((size_t)pixels * sizeof(float));
    xy = (float*)malloc((size_t)pixels * sizeof(float));
    yy = (float*)malloc((size_t)pixels * sizeof(float));
    box_x = (float*)malloc((size_t)pixels * sizeof(float));
    box_y = (float*)malloc((size_t)pixels * sizeof(float));
    box_xy = (float*)malloc((size_t)pixels * sizeof(float));
    if (!src || !dx || !dy || !tmp || !xx || !xy || !yy || !box_x || !box_y || !box_xy)
        goto done;
    for (index = 0; index < pixels; index++)
        src[index] = (float)gray[index];
    sobel_scale = 1.0 / ((double)(1 << 2) * (double)block * 255.0);
    kx[0] = as_f32(-sobel_scale);
    kx[1] = 0.0f;
    kx[2] = as_f32(sobel_scale);
    ky[0] = 1.0f;
    ky[1] = 2.0f;
    ky[2] = 1.0f;
    sx[0] = 1.0f;
    sx[1] = 2.0f;
    sx[2] = 1.0f;
    sy[0] = as_f32(-sobel_scale);
    sy[1] = 0.0f;
    sy[2] = as_f32(sobel_scale);
    sep_filter(src, width, height, kx, 3, ky, 3, dx, tmp);
    sep_filter(src, width, height, sx, 3, sy, 3, dy, tmp);
    for (index = 0; index < pixels; index++) {
        xx[index] = as_f32((double)dx[index] * (double)dx[index]);
        xy[index] = as_f32((double)dx[index] * (double)dy[index]);
        yy[index] = as_f32((double)dy[index] * (double)dy[index]);
    }
    box_sum(xx, width, height, block, box_x);
    box_sum(xy, width, height, block, box_xy);
    box_sum(yy, width, height, block, box_y);
    for (index = 0; index < pixels; index++) {
        float a = box_x[index];
        float b = box_xy[index];
        float c = box_y[index];
        float response = as_f32((double)a * (double)c - (double)b * (double)b - weight * ((double)a + (double)c) * ((double)a + (double)c));
        double mapped = bankers(128.0 + (double)response / scale);
        if (mapped < 0.0)
            mapped = 0.0;
        if (mapped > 255.0)
            mapped = 255.0;
        out[index] = (uint8_t)mapped;
    }
    code = 0;
done:
    free(src);
    free(dx);
    free(dy);
    free(tmp);
    free(xx);
    free(xy);
    free(yy);
    free(box_x);
    free(box_y);
    free(box_xy);
    return code;
}

static double cubic_weight(double offset)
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

static int clamp_i(int value, int low, int high)
{
    if (value < low)
        return low;
    if (value > high)
        return high;
    return value;
}

static double sample_plane(const uint8_t* plane, int width, int height, double row, double column, int mode)
{
    if (mode == 1) {
        int rr = (int)floor(row + 0.5);
        int cc = (int)floor(column + 0.5);
        return (double)plane[rr * width + cc];
    }
    if (mode == 2) {
        int row0 = (int)floor(row);
        int col0 = (int)floor(column);
        double total = 0.0;
        int ro;
        int co;
        for (ro = -1; ro <= 2; ro++) {
            double rw = cubic_weight((double)ro - (row - (double)row0));
            int ri = clamp_i(row0 + ro, 0, height - 1);
            for (co = -1; co <= 2; co++) {
                double cw = cubic_weight((double)co - (column - (double)col0));
                int ci = clamp_i(col0 + co, 0, width - 1);
                total += (double)plane[ri * width + ci] * rw * cw;
            }
        }
        return total;
    }
    {
        int row0 = (int)floor(row);
        int col0 = (int)floor(column);
        int row1 = row0 + 1 < height ? row0 + 1 : height - 1;
        int col1 = col0 + 1 < width ? col0 + 1 : width - 1;
        double dr = row - (double)row0;
        double dc = column - (double)col0;
        double top = (double)plane[row0 * width + col0] * (1.0 - dc) + (double)plane[row0 * width + col1] * dc;
        double bottom = (double)plane[row1 * width + col0] * (1.0 - dc) + (double)plane[row1 * width + col1] * dc;
        return top * (1.0 - dr) + bottom * dr;
    }
}

/* 依 bilinear／nearest／bicubic 讀灰階；彩色輸出紅、綠、藍。越界回 2。 */
int vizion_get_grayval_interpolated(
    const uint8_t* pixels, int width, int height, int channels,
    const double* rows, const double* columns, int count, int mode,
    double* out, int capacity, int* written)
{
    int index;
    int need;
    if (!pixels || !rows || !columns || !out || !written || count < 1 || !canvas_ok(width, height))
        return -1;
    if (channels != 1 && channels != 3)
        return -1;
    if (mode < 0 || mode > 2)
        return -1;
    need = channels == 3 ? count * 3 : count;
    if (capacity < need)
        return -1;
    for (index = 0; index < count; index++) {
        double row = rows[index];
        double column = columns[index];
        if (!finite_d(row) || !finite_d(column))
            return -1;
        if (mode == 1) {
            int rr = (int)floor(row + 0.5);
            int cc = (int)floor(column + 0.5);
            if (rr < 0 || cc < 0 || rr >= height || cc >= width)
                return 2;
        } else if (row < 0.0 || column < 0.0 || row > (double)(height - 1) || column > (double)(width - 1)) {
            return 2;
        }
    }
    if (channels == 1) {
        for (index = 0; index < count; index++)
            out[index] = sample_plane(pixels, width, height, rows[index], columns[index], mode);
    } else {
        int y;
        int x;
        int plane = width * height;
        uint8_t* reds = (uint8_t*)malloc((size_t)plane * 3);
        if (!reds)
            return -1;
        for (y = 0; y < height; y++) {
            for (x = 0; x < width; x++) {
                int src = (y * width + x) * 3;
                int dst = y * width + x;
                reds[dst] = pixels[src + 2];
                reds[plane + dst] = pixels[src + 1];
                reds[plane * 2 + dst] = pixels[src];
            }
        }
        for (index = 0; index < count; index++) {
            out[index * 3] = sample_plane(reds, width, height, rows[index], columns[index], mode);
            out[index * 3 + 1] = sample_plane(reds + plane, width, height, rows[index], columns[index], mode);
            out[index * 3 + 2] = sample_plane(reds + plane * 2, width, height, rows[index], columns[index], mode);
        }
        free(reds);
    }
    *written = need;
    return 0;
}

/* 只統計落在 [Min, Max] 的灰階；最後一格含 Max，範圍外的值略過。 */
int vizion_gray_histo_range(const uint8_t* gray, const uint8_t* mask, int pixels, double low, double high, int bins, int* counts)
{
    int index;
    double width;
    if (!gray || !mask || !counts || pixels < 0 || bins < 1 || !finite_d(low) || !finite_d(high) || high <= low)
        return -1;
    memset(counts, 0, (size_t)bins * sizeof(int));
    width = (high - low) / (double)bins;
    if (!(width > 0.0))
        return -1;
    for (index = 0; index < pixels; index++) {
        double value;
        int bin;
        if (!mask[index])
            continue;
        value = (double)gray[index];
        if (value < low || value > high)
            continue;
        if (value == high)
            bin = bins - 1;
        else {
            bin = (int)floor((value - low) / width);
            if (bin < 0)
                bin = 0;
            if (bin >= bins)
                bin = bins - 1;
        }
        counts[bin]++;
    }
    return 0;
}

/* Quantization 階合成一格，索引是灰階整除步長，格數是 ceil(256/step)。 */
int vizion_gray_histo_abs(const uint8_t* gray, const uint8_t* mask, int pixels, int step, int* counts, int* bin_count)
{
    int bins;
    int index;
    if (!gray || !mask || !counts || !bin_count || pixels < 0 || step < 1 || step > 256)
        return -1;
    bins = (256 + step - 1) / step;
    memset(counts, 0, (size_t)bins * sizeof(int));
    for (index = 0; index < pixels; index++) {
        if (!mask[index])
            continue;
        counts[gray[index] / step]++;
    }
    *bin_count = bins;
    return 0;
}

static void gray_ellipse(double total, double mu20, double mu02, double mu11, double* ra, double* rb, double* phi)
{
    double spread;
    double major;
    double minor;
    if (total <= 0.0) {
        *ra = 0.0;
        *rb = 0.0;
        *phi = 0.0;
        return;
    }
    spread = hypot(mu20 - mu02, 2.0 * mu11);
    major = (mu20 + mu02 + spread) / total;
    minor = (mu20 + mu02 - spread) / total;
    if (major < 0.0)
        major = 0.0;
    if (minor < 0.0)
        minor = 0.0;
    *ra = sqrt(2.0 * major);
    *rb = sqrt(2.0 * minor);
    *phi = (mu20 + mu02 < 1e-6) ? 0.0 : 0.5 * atan2(2.0 * mu11, mu20 - mu02);
}

/* 區域內灰階當權重，用二階中心矩求等效橢圓；總灰階為 0 時三個輸出都是 0。 */
int vizion_elliptic_axis_gray(const uint8_t* gray, const uint8_t* mask, int width, int height, double* ra, double* rb, double* phi)
{
    int y;
    int x;
    double total = 0.0;
    double sum_row = 0.0;
    double sum_col = 0.0;
    double mean_row;
    double mean_col;
    double mu20 = 0.0;
    double mu02 = 0.0;
    double mu11 = 0.0;
    if (!gray || !mask || !ra || !rb || !phi || !canvas_ok(width, height))
        return -1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int index = y * width + x;
            double weight;
            if (!mask[index])
                continue;
            weight = (double)gray[index];
            total += weight;
            sum_row += weight * (double)y;
            sum_col += weight * (double)x;
        }
    }
    if (total <= 0.0) {
        *ra = 0.0;
        *rb = 0.0;
        *phi = 0.0;
        return 0;
    }
    mean_row = sum_row / total;
    mean_col = sum_col / total;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            int index = y * width + x;
            double weight;
            double drow;
            double dcol;
            if (!mask[index])
                continue;
            weight = (double)gray[index];
            drow = (double)y - mean_row;
            dcol = (double)x - mean_col;
            mu20 += weight * dcol * dcol;
            mu02 += weight * drow * drow;
            mu11 += weight * drow * dcol;
        }
    }
    gray_ellipse(total, mu20, mu02, mu11, ra, rb, phi);
    return 0;
}

int vizion_feature_stats_selftest(void)
{
    uint8_t gray1[16];
    uint8_t gray2[16];
    uint8_t histo[256 * 256];
    uint8_t corner[32 * 32];
    uint8_t square[32 * 32];
    uint8_t flat[16 * 16];
    uint8_t flat_out[16 * 16];
    double rows[1] = {1.0};
    double cols[1] = {1.5};
    double sampled[1];
    int written = 0;
    int counts[8];
    int bins = 0;
    double ra, rb, phi;
    uint8_t mask[16];
    uint8_t ramp[16];
    int i;
    int y;
    int x;
    for (i = 0; i < 16; i++) {
        gray1[i] = (uint8_t)(i * 3);
        gray2[i] = (uint8_t)(i * 3);
        mask[i] = 255;
        ramp[i] = (uint8_t)(10 + i);
    }
    if (vizion_histo_2dim(gray1, gray2, 0, 0, 4, 4, histo) != 0)
        return 1;
    if (histo[0] != 1 || histo[3 * 256 + 3] != 1)
        return 2;
    memset(square, 0, sizeof(square));
    for (y = 8; y < 24; y++) {
        for (x = 8; x < 24; x++)
            square[y * 32 + x] = 200;
    }
    if (vizion_corner_response(square, 32, 32, 3, 0.04, 0.001, corner) != 0)
        return 3;
    if (corner[8 * 32 + 8] <= 128)
        return 4;
    memset(flat, 40, sizeof(flat));
    if (vizion_corner_response(flat, 16, 16, 3, 0.04, 0.001, flat_out) != 0)
        return 5;
    for (i = 0; i < 16 * 16; i++) {
        if (flat_out[i] != 128)
            return 6;
    }
    ramp[1 * 4 + 1] = 0;
    ramp[1 * 4 + 2] = 200;
    if (vizion_get_grayval_interpolated(ramp, 4, 4, 1, rows, cols, 1, 0, sampled, 1, &written) != 0 || written != 1)
        return 7;
    if (fabs(sampled[0] - 100.0) > 1e-12)
        return 8;
    if (vizion_get_grayval_interpolated(ramp, 4, 4, 1, rows, cols, 1, 1, sampled, 1, &written) != 0 || sampled[0] != 200.0)
        return 9;
    rows[0] = -0.1;
    if (vizion_get_grayval_interpolated(ramp, 4, 4, 1, rows, cols, 1, 0, sampled, 1, &written) != 2)
        return 10;
    if (vizion_gray_histo_range(ramp, mask, 16, 0.0, 255.0, 4, counts) != 0)
        return 11;
    if (vizion_gray_histo_abs(ramp, mask, 16, 2, counts, &bins) != 0 || bins != 128)
        return 12;
    if (vizion_elliptic_axis_gray(ramp, mask, 4, 4, &ra, &rb, &phi) != 0 || !(ra > 0.0))
        return 13;
    memset(ramp, 0, sizeof(ramp));
    if (vizion_elliptic_axis_gray(ramp, mask, 4, 4, &ra, &rb, &phi) != 0 || ra != 0.0 || rb != 0.0 || phi != 0.0)
        return 14;
    return 0;
}
