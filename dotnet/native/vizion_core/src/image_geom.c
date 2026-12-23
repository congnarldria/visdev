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
    return 0;
}
