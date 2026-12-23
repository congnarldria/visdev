#include "vizion_core.h"
#include "image_geom_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 影像幾何：鏡像、旋轉、縮放與 2x3 仿射。旋轉與縮放的最近鄰、雙線性對齊 OpenCV 5 的 8 位元路徑；三次用 Keys 核。取樣座標依像素而變，雙線性與三次固定走純量，才能和參考的固定點與浮點捨入一致。 */

static int finite_positive_size(int width, int height, int channels)
{
    return width >= 1 && height >= 1 && channels >= 1 && channels <= 4;
}

static int cv_round_half_up(float value)
{
    if (value >= 0.0f)
        return (int)floorf(value + 0.5f);
    return (int)ceilf(value - 0.5f);
}

static short sat_short(float value)
{
    int rounded = cv_round_half_up(value);
    if (rounded < -32768)
        return -32768;
    if (rounded > 32767)
        return 32767;
    return (short)rounded;
}

static uint8_t sat_byte_round(float value)
{
    int rounded = cv_round_half_up(value);
    if (rounded < 0)
        return 0;
    if (rounded > 255)
        return 255;
    return (uint8_t)rounded;
}

static double round_even(double value)
{
    double sign = value < 0.0 ? -1.0 : 1.0;
    double absolute = fabs(value);
    double base = floor(absolute);
    double diff = absolute - base;
    double whole = base;
    if (diff > 0.5)
        whole = base + 1.0;
    else if (diff == 0.5)
        whole = fmod(base, 2.0) == 0.0 ? base : base + 1.0;
    return sign * whole;
}

static double tidy_mat(double value)
{
    if (isfinite(value) && fabs(value - round_even(value)) < 1e-8)
        return round_even(value);
    return value;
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

static void sample_keys(
    const uint8_t* src, int width, int height, int channels,
    double row, double col, int constant_border, double* out)
{
    int channel;
    int row0 = (int)floor(row);
    int col0 = (int)floor(col);
    for (channel = 0; channel < channels; channel++)
        out[channel] = 0.0;
    for (int row_offset = -1; row_offset <= 2; row_offset++) {
        double row_weight = cubic_weight((double)row_offset - (row - (double)row0));
        int raw_row = row0 + row_offset;
        int row_index = raw_row < 0 ? 0 : (raw_row >= height ? height - 1 : raw_row);
        for (int col_offset = -1; col_offset <= 2; col_offset++) {
            double col_weight = cubic_weight((double)col_offset - (col - (double)col0));
            int raw_col = col0 + col_offset;
            int col_index = raw_col < 0 ? 0 : (raw_col >= width ? width - 1 : raw_col);
            double weight = row_weight * col_weight;
            const uint8_t* pixel;
            if (constant_border && (raw_row < 0 || raw_row >= height || raw_col < 0 || raw_col >= width))
                weight = 0.0;
            pixel = src + ((size_t)row_index * (size_t)width + (size_t)col_index) * (size_t)channels;
            for (channel = 0; channel < channels; channel++)
                out[channel] += (double)pixel[channel] * weight;
        }
    }
}

static void mirror_scalar(const uint8_t* src, uint8_t* dst, int width, int height, int channels, int mode)
{
    int row, column, channel;
    if (mode == 2) {
        for (row = 0; row < height; row++) {
            for (column = 0; column < width; column++) {
                const uint8_t* from = src + ((size_t)row * (size_t)width + (size_t)column) * (size_t)channels;
                uint8_t* to = dst + ((size_t)column * (size_t)height + (size_t)row) * (size_t)channels;
                for (channel = 0; channel < channels; channel++)
                    to[channel] = from[channel];
            }
        }
        return;
    }
    for (row = 0; row < height; row++) {
        int source_row = mode == 0 ? height - 1 - row : row;
        for (column = 0; column < width; column++) {
            int source_column = mode == 1 ? width - 1 - column : column;
            const uint8_t* from = src + ((size_t)source_row * (size_t)width + (size_t)source_column) * (size_t)channels;
            uint8_t* to = dst + ((size_t)row * (size_t)width + (size_t)column) * (size_t)channels;
            for (channel = 0; channel < channels; channel++)
                to[channel] = from[channel];
        }
    }
}

/* 依 row、column 或 diagonal 鏡像 8 位元影像。灰階上下與左右走 SSE2 或 AVX2，轉置與多通道因像素步長固定走純量。 */
int vizion_mirror_image(
    const uint8_t* src, int width, int height, int channels, int mode, uint8_t* dst)
{
    int flags;
    if (!src || !dst || !finite_positive_size(width, height, channels) || mode < 0 || mode > 2)
        return -1;
    if (channels == 1 && mode != 2) {
        flags = vizion_cpu_flags();
        if (flags & VIZION_CPU_SELECTED_AVX2)
            vizion_mirror_gray_avx2(src, dst, width, height, mode);
        else if (flags & VIZION_CPU_SELECTED_SSE2)
            vizion_mirror_gray_sse2(src, dst, width, height, mode);
        else
            mirror_scalar(src, dst, width, height, channels, mode);
        return 0;
    }
    mirror_scalar(src, dst, width, height, channels, mode);
    return 0;
}

static void invert_affine(const double* matrix, float* inverse)
{
    double det = matrix[0] * matrix[4] - matrix[1] * matrix[3];
    double scale = det != 0.0 ? 1.0 / det : 0.0;
    double a11 = matrix[4] * scale;
    double a12 = -matrix[1] * scale;
    double a21 = -matrix[3] * scale;
    double a22 = matrix[0] * scale;
    inverse[0] = (float)a11;
    inverse[1] = (float)a12;
    inverse[2] = (float)(-a11 * matrix[2] - a12 * matrix[5]);
    inverse[3] = (float)a21;
    inverse[4] = (float)a22;
    inverse[5] = (float)(-a21 * matrix[2] - a22 * matrix[5]);
}

static void warp_nearest(
    const uint8_t* src, int width, int height, int channels, const float* inverse, uint8_t* dst)
{
    int row, column, channel;
    for (row = 0; row < height; row++) {
        for (column = 0; column < width; column++) {
            float sx = (float)column * inverse[0] + (float)row * inverse[1] + inverse[2];
            float sy = (float)column * inverse[3] + (float)row * inverse[4] + inverse[5];
            int ix = (int)rint((double)sx);
            int iy = (int)rint((double)sy);
            uint8_t* to = dst + ((size_t)row * (size_t)width + (size_t)column) * (size_t)channels;
            if (ix < 0 || iy < 0 || ix >= width || iy >= height) {
                for (channel = 0; channel < channels; channel++)
                    to[channel] = 0;
            } else {
                const uint8_t* from = src + ((size_t)iy * (size_t)width + (size_t)ix) * (size_t)channels;
                for (channel = 0; channel < channels; channel++)
                    to[channel] = from[channel];
            }
        }
    }
}

static void warp_linear(
    const uint8_t* src, int width, int height, int channels, const float* inverse, uint8_t* dst)
{
    int row, column, channel;
    for (row = 0; row < height; row++) {
        for (column = 0; column < width; column++) {
            float sx = (float)column * inverse[0] + (float)row * inverse[1] + inverse[2];
            float sy = (float)column * inverse[3] + (float)row * inverse[4] + inverse[5];
            int x0 = (int)floorf(sx);
            int y0 = (int)floorf(sy);
            float ax = sx - (float)x0;
            float ay = sy - (float)y0;
            uint8_t* to = dst + ((size_t)row * (size_t)width + (size_t)column) * (size_t)channels;
            for (channel = 0; channel < channels; channel++) {
                float acc = 0.0f;
                int dy, dx;
                for (dy = 0; dy <= 1; dy++) {
                    float wy = dy ? ay : 1.0f - ay;
                    for (dx = 0; dx <= 1; dx++) {
                        float wx = dx ? ax : 1.0f - ax;
                        int yy = y0 + dy;
                        int xx = x0 + dx;
                        if (yy >= 0 && xx >= 0 && yy < height && xx < width) {
                            const uint8_t* from = src + ((size_t)yy * (size_t)width + (size_t)xx) * (size_t)channels;
                            acc += wy * wx * (float)from[channel];
                        }
                    }
                }
                to[channel] = sat_byte_round(acc);
            }
        }
    }
}

static void warp_cubic(
    const uint8_t* src, int width, int height, int channels, const double* matrix, uint8_t* dst)
{
    double det = matrix[0] * matrix[4] - matrix[1] * matrix[3];
    double inverse[4];
    int row, column, channel;
    double sampled[4];
    if (fabs(det) < 1e-12) {
        memset(dst, 0, (size_t)width * (size_t)height * (size_t)channels);
        return;
    }
    inverse[0] = matrix[4] / det;
    inverse[1] = -matrix[1] / det;
    inverse[2] = -matrix[3] / det;
    inverse[3] = matrix[0] / det;
    for (row = 0; row < height; row++) {
        for (column = 0; column < width; column++) {
            double delta_col = (double)column - matrix[2];
            double delta_row = (double)row - matrix[5];
            double src_col = inverse[0] * delta_col + inverse[1] * delta_row;
            double src_row = inverse[2] * delta_col + inverse[3] * delta_row;
            uint8_t* to = dst + ((size_t)row * (size_t)width + (size_t)column) * (size_t)channels;
            sample_keys(src, width, height, channels, src_row, src_col, 1, sampled);
            for (channel = 0; channel < channels; channel++) {
                double rounded = round_even(sampled[channel]);
                if (rounded < 0.0)
                    rounded = 0.0;
                if (rounded > 255.0)
                    rounded = 255.0;
                to[channel] = (uint8_t)rounded;
            }
        }
    }
}

/* 繞影像中心旋轉。正角度逆時針，畫布不變，圖外補 0。interp 0 最近鄰，1 雙線性，2 Keys 三次。 */
int vizion_rotate_image(
    const uint8_t* src, int width, int height, int channels, double phi, int interp, uint8_t* dst)
{
    double degrees, angle, alpha, beta, cx, cy;
    double matrix[6];
    float inverse[6];
    if (!src || !dst || !finite_positive_size(width, height, channels) || !isfinite(phi) || interp < 0 || interp > 2)
        return -1;
    degrees = phi * 180.0 / 3.14159265358979323846;
    angle = degrees * 3.14159265358979323846 / 180.0;
    alpha = cos(angle);
    beta = sin(angle);
    cx = (double)width / 2.0;
    cy = (double)height / 2.0;
    matrix[0] = alpha;
    matrix[1] = beta;
    matrix[2] = (1.0 - alpha) * cx - beta * cy;
    matrix[3] = -beta;
    matrix[4] = alpha;
    matrix[5] = beta * cx + (1.0 - alpha) * cy;
    if (interp == 2) {
        warp_cubic(src, width, height, channels, matrix, dst);
        return 0;
    }
    invert_affine(matrix, inverse);
    if (interp == 0)
        warp_nearest(src, width, height, channels, inverse, dst);
    else
        warp_linear(src, width, height, channels, inverse, dst);
    return 0;
}

static void resize_nearest(
    const uint8_t* src, int src_width, int src_height, int channels,
    uint8_t* dst, int dst_width, int dst_height)
{
    double ifx = 1.0 / ((double)dst_width / (double)src_width);
    double ify = 1.0 / ((double)dst_height / (double)src_height);
    int row, column, channel;
    for (row = 0; row < dst_height; row++) {
        int sy = (int)floor((double)row * ify);
        if (sy > src_height - 1)
            sy = src_height - 1;
        for (column = 0; column < dst_width; column++) {
            int sx = (int)floor((double)column * ifx);
            const uint8_t* from;
            uint8_t* to;
            if (sx > src_width - 1)
                sx = src_width - 1;
            from = src + ((size_t)sy * (size_t)src_width + (size_t)sx) * (size_t)channels;
            to = dst + ((size_t)row * (size_t)dst_width + (size_t)column) * (size_t)channels;
            for (channel = 0; channel < channels; channel++)
                to[channel] = from[channel];
        }
    }
}

static void resize_area2(
    const uint8_t* src, int src_width, int src_height, int channels,
    uint8_t* dst, int dst_width, int dst_height)
{
    int row, column, channel;
    for (row = 0; row < dst_height; row++) {
        for (column = 0; column < dst_width; column++) {
            for (channel = 0; channel < channels; channel++) {
                int sum =
                    src[((size_t)(row * 2) * (size_t)src_width + (size_t)(column * 2)) * (size_t)channels + (size_t)channel] +
                    src[((size_t)(row * 2) * (size_t)src_width + (size_t)(column * 2 + 1)) * (size_t)channels + (size_t)channel] +
                    src[((size_t)(row * 2 + 1) * (size_t)src_width + (size_t)(column * 2)) * (size_t)channels + (size_t)channel] +
                    src[((size_t)(row * 2 + 1) * (size_t)src_width + (size_t)(column * 2 + 1)) * (size_t)channels + (size_t)channel];
                dst[((size_t)row * (size_t)dst_width + (size_t)column) * (size_t)channels + (size_t)channel] =
                    sat_byte_round((float)sum * 0.25f);
            }
        }
    }
}

static int resize_linear(
    const uint8_t* src, int src_width, int src_height, int channels,
    uint8_t* dst, int dst_width, int dst_height)
{
    double scale_x = (double)src_width / (double)dst_width;
    double scale_y = (double)src_height / (double)dst_height;
    int width = dst_width * channels;
    int* xofs;
    short* ialpha;
    int* row0;
    int* row1;
    int xmax = dst_width;
    int dx, dy, index;
    if (fabs(scale_x - 2.0) < 2.3e-16 && fabs(scale_y - 2.0) < 2.3e-16 && dst_width * 2 == src_width && dst_height * 2 == src_height) {
        resize_area2(src, src_width, src_height, channels, dst, dst_width, dst_height);
        return 0;
    }
    xofs = (int*)malloc((size_t)width * sizeof(int));
    ialpha = (short*)malloc((size_t)width * 2u * sizeof(short));
    row0 = (int*)malloc((size_t)width * sizeof(int));
    row1 = (int*)malloc((size_t)width * sizeof(int));
    if (!xofs || !ialpha || !row0 || !row1) {
        free(xofs);
        free(ialpha);
        free(row0);
        free(row1);
        return -1;
    }
    for (dx = 0; dx < dst_width; dx++) {
        float fx = (float)(((double)dx + 0.5) * scale_x - 0.5);
        int sx = (int)floorf(fx);
        int channel;
        fx = fx - (float)sx;
        if (sx < 0) {
            fx = 0.0f;
            sx = 0;
        }
        if (sx + 1 >= src_width) {
            if (dx < xmax)
                xmax = dx;
            if (sx >= src_width - 1) {
                fx = 0.0f;
                sx = src_width - 1;
            }
        }
        for (channel = 0; channel < channels; channel++) {
            int slot = dx * channels + channel;
            xofs[slot] = sx * channels + channel;
            ialpha[slot * 2] = sat_short((1.0f - fx) * 2048.0f);
            ialpha[slot * 2 + 1] = sat_short(fx * 2048.0f);
        }
    }
    for (dy = 0; dy < dst_height; dy++) {
        float fy = (float)(((double)dy + 0.5) * scale_y - 0.5);
        int sy = (int)floorf(fy);
        short b0, b1;
        int sy1;
        fy = fy - (float)sy;
        b0 = sat_short((1.0f - fy) * 2048.0f);
        b1 = sat_short(fy * 2048.0f);
        sy1 = sy + 1;
        if (sy < 0)
            sy = 0;
        if (sy > src_height - 1)
            sy = src_height - 1;
        if (sy1 < 0)
            sy1 = 0;
        if (sy1 > src_height - 1)
            sy1 = src_height - 1;
        for (index = 0; index < width; index++) {
            int sx = xofs[index];
            const uint8_t* line0 = src + (size_t)sy * (size_t)src_width * (size_t)channels;
            const uint8_t* line1 = src + (size_t)sy1 * (size_t)src_width * (size_t)channels;
            if (index < xmax * channels) {
                int sx1 = sx + channels;
                if (sx1 >= src_width * channels)
                    sx1 = sx;
                row0[index] = (int)line0[sx] * (int)ialpha[index * 2] + (int)line0[sx1] * (int)ialpha[index * 2 + 1];
                row1[index] = (int)line1[sx] * (int)ialpha[index * 2] + (int)line1[sx1] * (int)ialpha[index * 2 + 1];
            } else {
                row0[index] = (int)line0[sx] * 2048;
                row1[index] = (int)line1[sx] * 2048;
            }
        }
        for (index = 0; index < width; index++) {
            int value = ((b0 * (row0[index] >> 4)) >> 16) + ((b1 * (row1[index] >> 4)) >> 16);
            dst[(size_t)dy * (size_t)width + (size_t)index] = (uint8_t)((value + 2) >> 2);
        }
    }
    free(xofs);
    free(ialpha);
    free(row0);
    free(row1);
    return 0;
}

static void resize_cubic(
    const uint8_t* src, int src_width, int src_height, int channels,
    uint8_t* dst, int dst_width, int dst_height)
{
    int row, column, channel;
    double sampled[4];
    for (row = 0; row < dst_height; row++) {
        double src_row = ((double)row + 0.5) * (double)src_height / (double)dst_height - 0.5;
        for (column = 0; column < dst_width; column++) {
            double src_col = ((double)column + 0.5) * (double)src_width / (double)dst_width - 0.5;
            uint8_t* to = dst + ((size_t)row * (size_t)dst_width + (size_t)column) * (size_t)channels;
            sample_keys(src, src_width, src_height, channels, src_row, src_col, 0, sampled);
            for (channel = 0; channel < channels; channel++) {
                double rounded = round_even(sampled[channel]);
                if (rounded < 0.0)
                    rounded = 0.0;
                if (rounded > 255.0)
                    rounded = 255.0;
                to[channel] = (uint8_t)rounded;
            }
        }
    }
}

/* 把 8 位元影像縮到指定寬高。interp 0 最近鄰，1 雙線性，2 Keys 三次。 */
int vizion_zoom_image(
    const uint8_t* src, int src_width, int src_height, int channels,
    int dst_width, int dst_height, int interp, uint8_t* dst)
{
    if (!src || !dst || !finite_positive_size(src_width, src_height, channels) || dst_width < 1 || dst_height < 1 || interp < 0 || interp > 2)
        return -1;
    if (interp == 0)
        resize_nearest(src, src_width, src_height, channels, dst, dst_width, dst_height);
    else if (interp == 1) {
        if (resize_linear(src, src_width, src_height, channels, dst, dst_width, dst_height) != 0)
            return -1;
    }
    else
        resize_cubic(src, src_width, src_height, channels, dst, dst_width, dst_height);
    return 0;
}

/* 寫出單位仿射的 6 個數，列在前、行在後。 */
int vizion_hom_mat2d_identity(double* out6)
{
    if (!out6)
        return -1;
    out6[0] = 1.0;
    out6[1] = 0.0;
    out6[2] = 0.0;
    out6[3] = 0.0;
    out6[4] = 1.0;
    out6[5] = 0.0;
    return 0;
}

/* 全域平移：Tx 加在列，Ty 加在行。6 個數或 9 個數並忽略最後一列。 */
int vizion_hom_mat2d_translate(const double* matrix, int count, double tx, double ty, double* out6)
{
    double packed[6];
    int index;
    if (!matrix || !out6 || !isfinite(tx) || !isfinite(ty))
        return -1;
    if (count == 9)
        count = 6;
    if (count != 6)
        return -1;
    for (index = 0; index < 6; index++) {
        if (!isfinite(matrix[index]))
            return -1;
        packed[index] = matrix[index];
    }
    packed[2] += tx;
    packed[5] += ty;
    for (index = 0; index < 6; index++)
        out6[index] = tidy_mat(packed[index]);
    return 0;
}

/* 讀成 3×3 齊次矩陣。6 個數，或 9 個數並忽略最後一列。 */
static int hom_load(const double* matrix, int count, double out[9])
{
    int index;
    if (!matrix)
        return -1;
    if (count == 9)
        count = 6;
    if (count != 6)
        return -1;
    for (index = 0; index < 6; index++)
        out[index] = matrix[index];
    out[6] = 0.0;
    out[7] = 0.0;
    out[8] = 1.0;
    return 0;
}

/* 3×3 相乘，順序與列優先的矩陣乘法相同。 */
static void hom_mul(const double left[9], const double right[9], double out[9])
{
    int row, col, k;
    double sum[9];
    for (row = 0; row < 3; row++) {
        for (col = 0; col < 3; col++) {
            double acc = 0.0;
            for (k = 0; k < 3; k++)
                acc += left[row * 3 + k] * right[k * 3 + col];
            sum[row * 3 + col] = acc;
        }
    }
    for (row = 0; row < 9; row++)
        out[row] = sum[row];
}

/* 把前兩列收成 6 個數，接近整數的值依取偶數捨入。 */
static void hom_store(const double matrix[9], double* out6)
{
    int index;
    for (index = 0; index < 6; index++)
        out6[index] = tidy_mat(matrix[index]);
}

/* 先移到原點，套上線性部分，再移回固定點。local 為 1 時右乘，否則左乘。 */
static int hom_around(const double* matrix, int count, const double linear[9], double px, double py, int local, double* out6)
{
    double base[9], to_origin[9], back[9], piece[9], mid[9], result[9];
    if (!out6 || hom_load(matrix, count, base) != 0)
        return -1;
    to_origin[0] = 1.0; to_origin[1] = 0.0; to_origin[2] = -px;
    to_origin[3] = 0.0; to_origin[4] = 1.0; to_origin[5] = -py;
    to_origin[6] = 0.0; to_origin[7] = 0.0; to_origin[8] = 1.0;
    back[0] = 1.0; back[1] = 0.0; back[2] = px;
    back[3] = 0.0; back[4] = 1.0; back[5] = py;
    back[6] = 0.0; back[7] = 0.0; back[8] = 1.0;
    hom_mul(linear, to_origin, mid);
    hom_mul(back, mid, piece);
    if (local)
        hom_mul(base, piece, result);
    else
        hom_mul(piece, base, result);
    hom_store(result, out6);
    return 0;
}

/* 3×3 行列式，用來判斷反矩陣是否存在。 */
static double hom_det3(const double matrix[9])
{
    return matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7])
        - matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6])
        + matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
}

/* 局部平移：先平移，再做原來的矩陣。影像上 x 是列、y 是行。 */
int vizion_hom_mat2d_translate_local(const double* matrix, int count, double tx, double ty, double* out6)
{
    double base[9], shift[9], result[9];
    if (!out6 || hom_load(matrix, count, base) != 0)
        return -1;
    shift[0] = 1.0; shift[1] = 0.0; shift[2] = tx;
    shift[3] = 0.0; shift[4] = 1.0; shift[5] = ty;
    shift[6] = 0.0; shift[7] = 0.0; shift[8] = 1.0;
    hom_mul(base, shift, result);
    hom_store(result, out6);
    return 0;
}

/* 繞固定點旋轉。正角度在 x 向右、y 向下時是逆時針。 */
int vizion_hom_mat2d_rotate(const double* matrix, int count, double phi, double px, double py, int local, double* out6)
{
    double linear[9];
    double cosine = cos(phi);
    double sine = sin(phi);
    if (local != 0 && local != 1)
        return -1;
    linear[0] = cosine; linear[1] = -sine; linear[2] = 0.0;
    linear[3] = sine; linear[4] = cosine; linear[5] = 0.0;
    linear[6] = 0.0; linear[7] = 0.0; linear[8] = 1.0;
    return hom_around(matrix, count, linear, px, py, local, out6);
}

/* 繞固定點縮放。Sx 作用在列、Sy 作用在行。任一倍率為 0 就失敗。 */
int vizion_hom_mat2d_scale(const double* matrix, int count, double sx, double sy, double px, double py, int local, double* out6)
{
    double linear[9];
    if ((local != 0 && local != 1) || sx == 0.0 || sy == 0.0)
        return -1;
    linear[0] = sx; linear[1] = 0.0; linear[2] = 0.0;
    linear[3] = 0.0; linear[4] = sy; linear[5] = 0.0;
    linear[6] = 0.0; linear[7] = 0.0; linear[8] = 1.0;
    return hom_around(matrix, count, linear, px, py, local, out6);
}

/* 全域剪切。axis 0 讓行加上 tan(theta) 乘上相對列；axis 1 反過來。 */
int vizion_hom_mat2d_slant(const double* matrix, int count, double theta, int axis, double px, double py, double* out6)
{
    double linear[9];
    double shear = tan(theta);
    if (axis != 0 && axis != 1)
        return -1;
    linear[0] = 1.0; linear[1] = 0.0; linear[2] = 0.0;
    linear[3] = 0.0; linear[4] = 1.0; linear[5] = 0.0;
    linear[6] = 0.0; linear[7] = 0.0; linear[8] = 1.0;
    if (axis == 0)
        linear[3] = shear;
    else
        linear[1] = shear;
    return hom_around(matrix, count, linear, px, py, 0, out6);
}

/* 兩個矩陣相乘。點的新座標是左邊乘右邊再乘點。 */
int vizion_hom_mat2d_compose(const double* left, int left_count, const double* right, int right_count, double* out6)
{
    double a[9], b[9], result[9];
    if (!out6 || hom_load(left, left_count, a) != 0 || hom_load(right, right_count, b) != 0)
        return -1;
    hom_mul(a, b, result);
    hom_store(result, out6);
    return 0;
}

/* 仿射反矩陣。行列式是有限數且絕對值小於 1e-12 時回傳 -2。 */
int vizion_hom_mat2d_invert(const double* matrix, int count, double* out6)
{
    double base[9], inverse[9];
    double det;
    if (!out6 || hom_load(matrix, count, base) != 0)
        return -1;
    det = hom_det3(base);
    if (isfinite(det) && fabs(det) < 1e-12)
        return -2;
    inverse[0] = (base[4] * base[8] - base[5] * base[7]) / det;
    inverse[1] = (base[2] * base[7] - base[1] * base[8]) / det;
    inverse[2] = (base[1] * base[5] - base[2] * base[4]) / det;
    inverse[3] = (base[5] * base[6] - base[3] * base[8]) / det;
    inverse[4] = (base[0] * base[8] - base[2] * base[6]) / det;
    inverse[5] = (base[2] * base[3] - base[0] * base[5]) / det;
    inverse[6] = (base[3] * base[7] - base[4] * base[6]) / det;
    inverse[7] = (base[1] * base[6] - base[0] * base[7]) / det;
    inverse[8] = (base[0] * base[4] - base[1] * base[3]) / det;
    hom_store(inverse, out6);
    return 0;
}

/* 左上 2×2 的行列式。負值表示有翻轉。 */
int vizion_hom_mat2d_determinant(const double* matrix, int count, double* determinant)
{
    double base[9];
    if (!determinant || hom_load(matrix, count, base) != 0)
        return -1;
    *determinant = tidy_mat(base[0] * base[4] - base[1] * base[3]);
    return 0;
}

/* 用矩陣轉換點。新列 = a·列 + b·行 + c，新行 = d·列 + e·行 + f。 */
int vizion_affine_trans_pixel(
    const double* matrix, int count,
    const double* rows, int row_count, const double* cols, int col_count,
    double* out_rows, double* out_cols)
{
    double base[9];
    int index, count_pts;
    if (hom_load(matrix, count, base) != 0 || row_count < 0 || col_count < 0)
        return -1;
    if (row_count > 0 && !rows)
        return -1;
    if (col_count > 0 && !cols)
        return -1;
    count_pts = row_count < col_count ? row_count : col_count;
    if (count_pts > 0 && (!out_rows || !out_cols))
        return -1;
    for (index = 0; index < count_pts; index++) {
        double row = rows[index];
        double col = cols[index];
        out_rows[index] = tidy_mat(base[0] * row + base[1] * col + base[2]);
        out_cols[index] = tidy_mat(base[3] * row + base[4] * col + base[5]);
    }
    return count_pts;
}

/* 幾何自我檢查：鏡像、半像素三次縮放、單位矩陣與平移。 */
int vizion_image_geom_selftest(void)
{
    uint8_t src[6] = {1, 2, 3, 4, 5, 6};
    uint8_t dst[6];
    uint8_t dot[16];
    uint8_t zoomed[24];
    double ident[6];
    double moved[6];
    int index;
    if (vizion_mirror_image(src, 3, 2, 1, 1, dst) != 0 || dst[0] != 3 || dst[2] != 1 || dst[3] != 6 || dst[5] != 4)
        return 1;
    if (vizion_mirror_image(src, 3, 2, 1, 0, dst) != 0 || dst[0] != 4 || dst[5] != 3)
        return 2;
    if (vizion_mirror_image(src, 3, 2, 1, 2, dst) != 0 || dst[0] != 1 || dst[1] != 4 || dst[2] != 2)
        return 3;
    memset(dot, 0, sizeof(dot));
    dot[1 * 4 + 1] = 200;
    if (vizion_zoom_image(dot, 4, 4, 1, 6, 4, 2, zoomed) != 0 || zoomed[1 * 6 + 1] != 112)
        return 4;
    if (vizion_zoom_image(dot, 4, 4, 1, 6, 4, 1, zoomed) != 0 || zoomed[1 * 6 + 1] != 100)
        return 5;
    if (vizion_hom_mat2d_identity(ident) != 0 || ident[0] != 1.0 || ident[4] != 1.0 || ident[2] != 0.0)
        return 6;
    if (vizion_hom_mat2d_translate(ident, 6, 0.0, -0.5, moved) != 0 || moved[2] != 0.0 || moved[5] != -0.5)
        return 7;
    if (vizion_hom_mat2d_translate(ident, 5, 1.0, 0.0, moved) == 0)
        return 8;
    for (index = 0; index < 6; index++) {
        if (!isfinite(moved[index]) && index == 0)
            return 9;
    }
    {
        double rot[6];
        double local[6];
        double spun[6];
        double scaled[6];
        double slanted[6];
        double composed[6];
        double inverted[6];
        double det = 0.0;
        double row = 0.0, col = 0.0;
        double singular[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (vizion_hom_mat2d_rotate(ident, 6, 1.5707963267948966, 0.0, 0.0, 0, rot) != 0 || rot[0] != 0.0 || rot[1] != -1.0 || rot[3] != 1.0)
            return 10;
        if (vizion_hom_mat2d_translate_local(rot, 6, 5.0, 0.0, local) != 0 || local[2] != 0.0 || local[5] != 5.0)
            return 11;
        if (vizion_hom_mat2d_rotate(ident, 6, 1.5707963267948966, 10.0, 20.0, 0, spun) != 0 || spun[2] != 30.0 || spun[5] != 10.0)
            return 12;
        if (vizion_hom_mat2d_scale(ident, 6, 0.0, 1.0, 0.0, 0.0, 0, scaled) == 0)
            return 13;
        if (vizion_hom_mat2d_scale(ident, 6, 2.0, 3.0, 4.0, 5.0, 0, scaled) != 0 || scaled[0] != 2.0 || scaled[2] != -4.0 || scaled[4] != 3.0 || scaled[5] != -10.0)
            return 14;
        if (vizion_hom_mat2d_slant(ident, 6, 0.0, 0, 0.0, 0.0, slanted) != 0 || slanted[0] != 1.0 || slanted[3] != 0.0)
            return 15;
        if (vizion_hom_mat2d_compose(ident, 6, rot, 6, composed) != 0 || composed[1] != -1.0 || composed[3] != 1.0)
            return 16;
        if (vizion_hom_mat2d_invert(rot, 6, inverted) != 0 || inverted[1] != 1.0 || inverted[3] != -1.0)
            return 17;
        if (vizion_hom_mat2d_invert(singular, 6, inverted) != -2)
            return 18;
        if (vizion_hom_mat2d_determinant(ident, 6, &det) != 0 || det != 1.0)
            return 19;
        if (vizion_affine_trans_pixel(rot, 6, &(double){0.0}, 1, &(double){10.0}, 1, &row, &col) != 1 || row != -10.0 || col != 0.0)
            return 20;
        if (vizion_hom_mat2d_rotate(ident, 5, 0.0, 0.0, 0.0, 0, spun) == 0)
            return 21;
    }
    {
        double qx = 0.0, qy = 0.0;
        double reflected[6];
        double fitted[6];
        double proj[9];
        double px[3] = {0.0, 0.0, 10.0};
        double py[3] = {0.0, 10.0, 0.0};
        double qx3[3] = {5.0, 5.0, 15.0};
        double qy3[3] = {3.0, 13.0, 3.0};
        if (vizion_affine_trans_point_2d(ident, 6, &(double){10.0}, 1, &(double){20.0}, 1, &qx, &qy) != 1 || qx != 10.0 || qy != 20.0)
            return 22;
        if (vizion_hom_mat2d_reflect(ident, 6, 0.0, 0.0, 10.0, 0.0, reflected) != 0 || reflected[4] != -1.0)
            return 23;
        if (vizion_hom_mat2d_reflect(ident, 6, 1.0, 1.0, 1.0, 1.0, reflected) != -2)
            return 24;
        if (vizion_vector_to_hom_mat2d(px, py, qx3, qy3, 3, fitted) != 0 || fitted[2] != 5.0 || fitted[5] != 3.0)
            return 25;
        if (vizion_projective_trans_pixel(ident, 6, &(double){10.0}, 1, &(double){20.0}, 1, &qx, &qy) != 1 || qx != 10.0)
            return 26;
        {
            double sx[4] = {0.0, 0.0, 20.0, 20.0};
            double sy[4] = {0.0, 30.0, 30.0, 0.0};
            double sw[4] = {1.0, 1.0, 1.0, 1.0};
            double dx[4] = {7.0, 7.0, 27.0, 27.0};
            double dy[4] = {5.0, 35.0, 35.0, 5.0};
            if (vizion_hom_vector_to_proj_hom_mat2d(sx, sy, sw, dx, dy, sw, 4, proj) != 0 || proj[2] != 7.0 || proj[5] != 5.0)
                return 27;
        }
    }
    {
        double sx = 0.0, sy = 0.0, phi = 0.0, theta = 0.0, tx = 0.0, ty = 0.0;
        double ident6[6] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
        double rigid[6];
        double pose[7];
        double converted[7];
        uint8_t src[4] = {1, 2, 3, 4};
        uint8_t shifted[4];
        uint8_t padded[9];
        uint8_t tiled[16];
        int out_w = 0, out_h = 0;
        if (vizion_hom_mat2d_to_affine_par(ident6, 6, &sx, &sy, &phi, &theta, &tx, &ty) != 0 || sx != 1.0 || sy != 1.0)
            return 28;
        if (vizion_hom_mat2d_to_affine_par((double[]){1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, 6, &sx, &sy, &phi, &theta, &tx, &ty) != -2)
            return 29;
        if (vizion_shift_image(src, 2, 2, 1, 1, 0, shifted) != 0 || shifted[0] != 3 || shifted[2] != 1)
            return 30;
        if (vizion_pad_image(src, 2, 2, 1, 1, 0, 0, 0, 9, 0, padded, 9, &out_w, &out_h) != 0 || out_w != 2 || out_h != 3 || padded[0] != 9 || padded[2] != 1)
            return 31;
        if (vizion_pad_image(src, 2, 2, 1, 2, 0, 0, 0, 0, 1, padded, 9, &out_w, &out_h) != -2)
            return 32;
        if (vizion_tile_images_offset(src, 2, 2, 1, 1, 1, 0, 0, 1, 1, 4, 4, tiled) != 0 || tiled[0] != 0 || tiled[1 * 4 + 1] != 1)
            return 33;
        if (vizion_vector_angle_to_rigid(10.0, 0.0, 0.0, 0.0, 10.0, 1.5707963267948966, rigid) != 0 || rigid[1] != -1.0 || rigid[3] != 1.0)
            return 34;
        if (vizion_create_pose(1.0, 2.0, 3.0, 0.2, -0.3, 0.4, 0, 0, 0, pose) != 0 || pose[0] != 1.0 || pose[6] != 0.0)
            return 35;
        if (vizion_convert_pose_type(pose, 7, 1, 0, 0, converted) != 0 || converted[6] != 1.0)
            return 36;
        if (vizion_convert_pose_type(converted, 7, 0, 0, 0, pose) != -2)
            return 37;
    }
    {
        double ident[12];
        double moved[12];
        double spun[12];
        double composed[12];
        double inverted[12];
        double pose[7];
        double back[7];
        double flipped[7];
        double joined[7];
        double qx[2], qy[2], qz[2];
        double px[2] = {1.0, 2.0};
        double py[2] = {0.0, 0.0};
        double pz[2] = {0.0, 0.0};
        double singular[12] = {0};
        if (vizion_hom_mat3d_identity(ident) != 0 || ident[0] != 1.0 || ident[5] != 1.0 || ident[10] != 1.0 || ident[3] != 0.0)
            return 38;
        if (vizion_hom_mat3d_translate(ident, 12, 1.0, 2.0, 3.0, moved) != 0 || moved[3] != 1.0 || moved[7] != 2.0 || moved[11] != 3.0)
            return 39;
        if (vizion_hom_mat3d_rotate(ident, 12, 1.5707963267948966, 2, 0.0, 0.0, 0.0, spun) != 0 || spun[1] != -1.0 || spun[4] != 1.0)
            return 40;
        if (vizion_hom_mat3d_compose(spun, 12, moved, 12, composed) != 0 || composed[3] != -2.0 || composed[7] != 1.0)
            return 41;
        if (vizion_hom_mat3d_invert(moved, 12, inverted) != 0 || inverted[3] != -1.0 || inverted[7] != -2.0 || inverted[11] != -3.0)
            return 42;
        if (vizion_hom_mat3d_invert(singular, 12, inverted) != -2)
            return 43;
        if (vizion_create_pose(1.0, 2.0, 3.0, 0.2, -0.3, 0.4, 0, 0, 0, pose) != 0)
            return 44;
        if (vizion_pose_to_hom_mat3d(pose, 7, moved) != 0 || vizion_hom_mat3d_to_pose(moved, 12, back) != 0 || back[0] != 1.0 || back[6] != 0.0)
            return 45;
        if (vizion_pose_invert(pose, 7, flipped) != 0 || vizion_pose_compose(pose, 7, flipped, 7, joined) != 0 || joined[0] != 0.0 || joined[3] != 0.0)
            return 46;
        if (vizion_affine_trans_point_3d(spun, 12, px, py, pz, 2, qx, qy, qz) != 0 || qx[0] != 0.0 || qy[0] != 1.0 || qx[1] != 0.0 || qy[1] != 2.0)
            return 47;
        if (vizion_hom_mat3d_to_pose((double[]){2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}, 12, back) != -2)
            return 48;
    }
    {
        double quat[4];
        double composed[4];
        double inverted[4];
        double conjugated[4];
        double normalized[4];
        double hom[12];
        double pose[7];
        double back_quat[4];
        double qx[1], qy[1], qz[1];
        double px[1] = {1.0};
        double py[1] = {0.0};
        double pz[1] = {0.0};
        double zero_axis[4];
        uint8_t src[64];
        uint8_t polar[32];
        uint8_t restored[64];
        int row, col;
        if (vizion_axis_angle_to_quat(0.0, 0.0, 1.0, 1.5707963267948966, quat) != 0
            || quat[0] != 0.0 || quat[1] != 0.0 || fabs(quat[2] - 0.7071067811865475) > 1e-15
            || fabs(quat[3] - 0.7071067811865476) > 1e-15)
            return 49;
        if (vizion_axis_angle_to_quat(0.0, 0.0, 0.0, 1.0, zero_axis) != -2)
            return 50;
        if (vizion_axis_angle_to_quat(0.0, 0.0, 1.0, 0.0, quat) != 0 || quat[3] != 1.0)
            return 51;
        if (vizion_axis_angle_to_quat(0.0, 0.0, 1.0, 3.141592653589793, quat) != 0 || quat[2] != 1.0 || quat[3] != 0.0)
            return 52;
        if (vizion_axis_angle_to_quat(0.0, 0.0, 1.0, 1.5707963267948966, quat) != 0)
            return 53;
        if (vizion_quat_compose(quat, 4, quat, 4, composed) != 0 || fabs(composed[2] - 1.0) > 1e-15)
            return 54;
        if (vizion_quat_conjugate(quat, 4, conjugated) != 0 || conjugated[2] >= 0.0)
            return 55;
        if (vizion_quat_normalize((double[]){0.0, 0.0, 2.0, 2.0}, 4, normalized) != 0
            || fabs(normalized[2] - 0.7071067811865475) > 1e-15)
            return 56;
        if (vizion_quat_normalize((double[]){0.0, 0.0, 0.0, 0.0}, 4, normalized) != -2)
            return 57;
        if (vizion_quat_invert((double[]){0.0, 0.0, 2.0, 2.0}, 4, inverted) != 0 || inverted[2] >= 0.0)
            return 58;
        if (vizion_quat_invert((double[]){0.0, 0.0, 0.0, 0.0}, 4, inverted) != -2)
            return 59;
        if (vizion_quat_to_hom_mat3d(quat, 4, hom) != 0 || hom[1] != -1.0 || hom[4] != 1.0 || hom[3] != 0.0)
            return 60;
        if (vizion_quat_to_pose(quat, 4, pose) != 0 || pose[0] != 0.0 || fabs(pose[5] - 1.5707963267948966) > 1e-12 || pose[6] != 0.0)
            return 61;
        if (vizion_pose_to_quat((double[]){9.0, 8.0, 7.0, 0.0, 0.0, 1.5707963267948966, 0.0}, 7, back_quat) != 0
            || fabs(back_quat[2] - quat[2]) > 1e-12)
            return 62;
        if (vizion_quat_rotate_point(quat, 4, px, py, pz, 1, qx, qy, qz) != 0 || qx[0] != 0.0 || qy[0] != 1.0)
            return 63;
        if (vizion_quat_to_pose((double[]){-quat[0], -quat[1], -quat[2], -quat[3]}, 4, pose) != 0
            || fabs(pose[5] - 1.5707963267948966) > 1e-12)
            return 64;
        memset(src, 0, sizeof(src));
        for (row = 3; row < 6; row++) {
            for (col = 3; col < 6; col++)
                src[row * 8 + col] = 255;
        }
        if (vizion_polar_trans_region(src, 8, 8, 4.0, 4.0, 0.0, 6.283185307179586, 0.0, 4.0, 8, 4, polar) != 0)
            return 65;
        if (polar[0] != 255 || polar[16] != 0 || polar[17] != 255 || polar[24] != 0)
            return 66;
        if (vizion_polar_trans_region_inv(polar, 8, 4, 4.0, 4.0, 0.0, 6.283185307179586, 0.0, 4.0, 8, 8, restored) != 0)
            return 67;
        if (restored[3 * 8 + 3] != 255 || restored[0] != 0)
            return 68;
        if (vizion_polar_trans_region_inv(polar, 8, 4, 4.0, 4.0, 0.0, 0.0, 0.0, 4.0, 8, 8, restored) != -2)
            return 69;
    }
    return 0;
}
