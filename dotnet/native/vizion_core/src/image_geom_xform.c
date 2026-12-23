#include "vizion_core.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 仿射／投影／極座標取樣與點對擬合。最近鄰與雙線性對齊 OpenCV 5 的 8 位元路徑；仿射三次用 Keys a=-0.5，極座標與投影三次用 OpenCV a=-0.75。取樣座標依像素而變，固定走純量。 */

static int finite_size(int width, int height, int channels)
{
    return width >= 1 && height >= 1 && channels >= 1 && channels <= 4;
}

static double round_even(double value);

static uint8_t sat_byte_even(float value)
{
    double rounded = round_even((double)value);
    if (rounded < 0.0)
        return 0;
    if (rounded > 255.0)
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

static double keys_half(double offset)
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

static double keys_opencv(double offset)
{
    double span = fabs(offset);
    double square = span * span;
    double cube = square * span;
    if (span <= 1.0)
        return 1.25 * cube - 2.25 * square + 1.0;
    if (span < 2.0)
        return -0.75 * cube + 3.75 * square - 6.0 * span + 3.0;
    return 0.0;
}

static void sample_cubic(
    const uint8_t* src, int width, int height, int channels,
    double row, double col, int opencv_kernel, double* out)
{
    int channel;
    int row0 = (int)floor(row);
    int col0 = (int)floor(col);
    for (channel = 0; channel < channels; channel++)
        out[channel] = 0.0;
    for (int row_offset = -1; row_offset <= 2; row_offset++) {
        double row_weight = opencv_kernel
            ? keys_opencv((double)row_offset - (row - (double)row0))
            : keys_half((double)row_offset - (row - (double)row0));
        int raw_row = row0 + row_offset;
        int row_index = raw_row < 0 ? 0 : (raw_row >= height ? height - 1 : raw_row);
        for (int col_offset = -1; col_offset <= 2; col_offset++) {
            double col_weight = opencv_kernel
                ? keys_opencv((double)col_offset - (col - (double)col0))
                : keys_half((double)col_offset - (col - (double)col0));
            int raw_col = col0 + col_offset;
            int col_index = raw_col < 0 ? 0 : (raw_col >= width ? width - 1 : raw_col);
            double weight = row_weight * col_weight;
            const uint8_t* pixel;
            if (raw_row < 0 || raw_row >= height || raw_col < 0 || raw_col >= width)
                weight = 0.0;
            pixel = src + ((size_t)row_index * (size_t)width + (size_t)col_index) * (size_t)channels;
            for (channel = 0; channel < channels; channel++)
                out[channel] += (double)pixel[channel] * weight;
        }
    }
}

static uint8_t sample_nearest(const uint8_t* src, int width, int height, int channels, int channel, double col, double row)
{
    int ix = (int)rint(col);
    int iy = (int)rint(row);
    if (ix < 0 || iy < 0 || ix >= width || iy >= height)
        return 0;
    return src[((size_t)iy * (size_t)width + (size_t)ix) * (size_t)channels + (size_t)channel];
}

static uint8_t sample_linear(const uint8_t* src, int width, int height, int channels, int channel, double col, double row)
{
    float sx = (float)col;
    float sy = (float)row;
    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    float ax = sx - (float)x0;
    float ay = sy - (float)y0;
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
    return sat_byte_even(acc);
}

static void write_cubic_pixel(uint8_t* to, int channels, const double* sampled)
{
    int channel;
    for (channel = 0; channel < channels; channel++) {
        double rounded = round_even(sampled[channel]);
        if (rounded < 0.0)
            rounded = 0.0;
        if (rounded > 255.0)
            rounded = 255.0;
        to[channel] = (uint8_t)rounded;
    }
}

static int hom_load6(const double* matrix, int count, double out[6])
{
    int index;
    if (!matrix)
        return -1;
    if (count == 9)
        count = 6;
    if (count != 6)
        return -1;
    for (index = 0; index < 6; index++) {
        if (!isfinite(matrix[index]))
            return -1;
        out[index] = matrix[index];
    }
    return 0;
}

static int proj_load(const double* matrix, int count, double out[9])
{
    int index;
    if (!matrix)
        return -1;
    if (count == 6) {
        for (index = 0; index < 6; index++)
            out[index] = matrix[index];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 1.0;
        return 0;
    }
    if (count != 9)
        return -1;
    for (index = 0; index < 9; index++)
        out[index] = matrix[index];
    return 0;
}

static void hom_to_opencv(const double hom[6], double opencv[6])
{
    opencv[0] = hom[4];
    opencv[1] = hom[3];
    opencv[2] = hom[5];
    opencv[3] = hom[1];
    opencv[4] = hom[0];
    opencv[5] = hom[2];
}

static void proj_to_opencv(const double hom[9], double opencv[9])
{
    opencv[0] = hom[4];
    opencv[1] = hom[3];
    opencv[2] = hom[5];
    opencv[3] = hom[1];
    opencv[4] = hom[0];
    opencv[5] = hom[2];
    opencv[6] = hom[7];
    opencv[7] = hom[6];
    opencv[8] = hom[8];
}

static int invert3(const double m[9], double inv[9])
{
    double det = m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (!isfinite(det) || fabs(det) < 1e-12)
        return -1;
    inv[0] = (m[4] * m[8] - m[5] * m[7]) / det;
    inv[1] = (m[2] * m[7] - m[1] * m[8]) / det;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) / det;
    inv[3] = (m[5] * m[6] - m[3] * m[8]) / det;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) / det;
    inv[5] = (m[2] * m[3] - m[0] * m[5]) / det;
    inv[6] = (m[3] * m[7] - m[4] * m[6]) / det;
    inv[7] = (m[1] * m[6] - m[0] * m[7]) / det;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) / det;
    return 0;
}

static void invert_affine_f(const double* matrix, float* inverse)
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

static int apply_hom_point(const double hom[6], double row, double col, double* out_row, double* out_col)
{
    *out_row = hom[0] * row + hom[1] * col + hom[2];
    *out_col = hom[3] * row + hom[4] * col + hom[5];
    return 0;
}

static int apply_proj_point(const double hom[9], double row, double col, double* out_row, double* out_col)
{
    double weight = hom[6] * row + hom[7] * col + hom[8];
    if (fabs(weight) < 1e-12)
        return -2;
    *out_row = (hom[0] * row + hom[1] * col + hom[2]) / weight;
    *out_col = (hom[3] * row + hom[4] * col + hom[5]) / weight;
    return 0;
}

static int adapt_affine_size(const double hom[6], int width, int height, int* out_w, int* out_h, double shifted[6])
{
    double rows[4], cols[4];
    double min_row, min_col, max_row, max_col;
    int index;
    const double corner_r[4] = {0.0, 0.0, (double)(height - 1), (double)(height - 1)};
    const double corner_c[4] = {0.0, (double)(width - 1), 0.0, (double)(width - 1)};
    for (index = 0; index < 4; index++)
        apply_hom_point(hom, corner_r[index], corner_c[index], &rows[index], &cols[index]);
    min_row = max_row = rows[0];
    min_col = max_col = cols[0];
    for (index = 1; index < 4; index++) {
        if (rows[index] < min_row) min_row = rows[index];
        if (rows[index] > max_row) max_row = rows[index];
        if (cols[index] < min_col) min_col = cols[index];
        if (cols[index] > max_col) max_col = cols[index];
    }
    *out_h = (int)floor(max_row - min_row) + 1;
    *out_w = (int)floor(max_col - min_col) + 1;
    if (*out_h < 1) *out_h = 1;
    if (*out_w < 1) *out_w = 1;
    shifted[0] = hom[0];
    shifted[1] = hom[1];
    shifted[2] = hom[2] - min_row;
    shifted[3] = hom[3];
    shifted[4] = hom[4];
    shifted[5] = hom[5] - min_col;
    return 0;
}

static int adapt_proj_size(const double hom[9], int width, int height, int* out_w, int* out_h, double shifted[9])
{
    double rows[4], cols[4];
    double min_row, min_col, max_row, max_col;
    int index;
    const double corner_r[4] = {0.0, 0.0, (double)(height - 1), (double)(height - 1)};
    const double corner_c[4] = {0.0, (double)(width - 1), 0.0, (double)(width - 1)};
    for (index = 0; index < 4; index++) {
        if (apply_proj_point(hom, corner_r[index], corner_c[index], &rows[index], &cols[index]) != 0)
            return -2;
    }
    min_row = max_row = rows[0];
    min_col = max_col = cols[0];
    for (index = 1; index < 4; index++) {
        if (rows[index] < min_row) min_row = rows[index];
        if (rows[index] > max_row) max_row = rows[index];
        if (cols[index] < min_col) min_col = cols[index];
        if (cols[index] > max_col) max_col = cols[index];
    }
    *out_h = (int)floor(max_row - min_row) + 1;
    *out_w = (int)floor(max_col - min_col) + 1;
    if (*out_h < 1) *out_h = 1;
    if (*out_w < 1) *out_w = 1;
    shifted[0] = hom[0] - min_row * hom[6];
    shifted[1] = hom[1] - min_row * hom[7];
    shifted[2] = hom[2] - min_row * hom[8];
    shifted[3] = hom[3] - min_col * hom[6];
    shifted[4] = hom[4] - min_col * hom[7];
    shifted[5] = hom[5] - min_col * hom[8];
    shifted[6] = hom[6];
    shifted[7] = hom[7];
    shifted[8] = hom[8];
    return 0;
}

static int warp_affine_pixels(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double hom[6], int interp, uint8_t* dst, int dst_w, int dst_h)
{
    double opencv[6];
    float inverse[6];
    int row, column, channel;
    double sampled[4];
    hom_to_opencv(hom, opencv);
    if (interp == 2) {
        double det = opencv[0] * opencv[4] - opencv[1] * opencv[3];
        double inv00, inv01, inv10, inv11;
        if (fabs(det) < 1e-12)
            return -2;
        inv00 = opencv[4] / det;
        inv01 = -opencv[1] / det;
        inv10 = -opencv[3] / det;
        inv11 = opencv[0] / det;
        for (row = 0; row < dst_h; row++) {
            for (column = 0; column < dst_w; column++) {
                double delta_col = (double)column - opencv[2];
                double delta_row = (double)row - opencv[5];
                double src_col = inv00 * delta_col + inv01 * delta_row;
                double src_row = inv10 * delta_col + inv11 * delta_row;
                uint8_t* to = dst + ((size_t)row * (size_t)dst_w + (size_t)column) * (size_t)channels;
                sample_cubic(src, src_w, src_h, channels, src_row, src_col, 0, sampled);
                write_cubic_pixel(to, channels, sampled);
            }
        }
        return 0;
    }
    invert_affine_f(opencv, inverse);
    for (row = 0; row < dst_h; row++) {
        for (column = 0; column < dst_w; column++) {
            float sx = (float)column * inverse[0] + (float)row * inverse[1] + inverse[2];
            float sy = (float)column * inverse[3] + (float)row * inverse[4] + inverse[5];
            uint8_t* to = dst + ((size_t)row * (size_t)dst_w + (size_t)column) * (size_t)channels;
            for (channel = 0; channel < channels; channel++) {
                if (interp == 0)
                    to[channel] = sample_nearest(src, src_w, src_h, channels, channel, sx, sy);
                else
                    to[channel] = sample_linear(src, src_w, src_h, channels, channel, sx, sy);
            }
        }
    }
    return 0;
}

static int warp_proj_pixels(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double hom[9], int interp, uint8_t* dst, int dst_w, int dst_h)
{
    double opencv[9], inverse[9];
    int row, column, channel;
    double sampled[4];
    proj_to_opencv(hom, opencv);
    if (invert3(opencv, inverse) != 0)
        return -2;
    for (row = 0; row < dst_h; row++) {
        for (column = 0; column < dst_w; column++) {
            double weight = inverse[6] * (double)column + inverse[7] * (double)row + inverse[8];
            double src_col, src_row;
            uint8_t* to = dst + ((size_t)row * (size_t)dst_w + (size_t)column) * (size_t)channels;
            if (fabs(weight) < 1e-12) {
                for (channel = 0; channel < channels; channel++)
                    to[channel] = 0;
                continue;
            }
            src_col = (inverse[0] * (double)column + inverse[1] * (double)row + inverse[2]) / weight;
            src_row = (inverse[3] * (double)column + inverse[4] * (double)row + inverse[5]) / weight;
            if (interp == 2) {
                sample_cubic(src, src_w, src_h, channels, src_row, src_col, 1, sampled);
                write_cubic_pixel(to, channels, sampled);
            } else {
                for (channel = 0; channel < channels; channel++) {
                    if (interp == 0)
                        to[channel] = sample_nearest(src, src_w, src_h, channels, channel, src_col, src_row);
                    else
                        to[channel] = sample_linear(src, src_w, src_h, channels, channel, src_col, src_row);
                }
            }
        }
    }
    return 0;
}

/* 用矩陣轉換點。和 affine_trans_pixel 同一套：新列 = a·列 + b·行 + c。 */
int vizion_affine_trans_point_2d(
    const double* matrix, int count,
    const double* px, int px_count, const double* py, int py_count,
    double* qx, double* qy)
{
    return vizion_affine_trans_pixel(matrix, count, px, px_count, py, py_count, qx, qy);
}

/* 用投影矩陣轉換像素。6 個數補成仿射。權重絕對值小於 1e-12 時回傳 -2。 */
int vizion_projective_trans_pixel(
    const double* matrix, int count,
    const double* rows, int row_count, const double* cols, int col_count,
    double* out_rows, double* out_cols)
{
    double hom[9];
    int index, count_pts;
    if (proj_load(matrix, count, hom) != 0 || row_count < 0 || col_count < 0)
        return -1;
    if (row_count > 0 && !rows)
        return -1;
    if (col_count > 0 && !cols)
        return -1;
    count_pts = row_count < col_count ? row_count : col_count;
    if (count_pts > 0 && (!out_rows || !out_cols))
        return -1;
    for (index = 0; index < count_pts; index++) {
        double row, col;
        if (apply_proj_point(hom, rows[index], cols[index], &row, &col) != 0)
            return -2;
        out_rows[index] = tidy_mat(row);
        out_cols[index] = tidy_mat(col);
    }
    return count_pts;
}

/* 對過兩點的軸做鏡射，再左乘原本的矩陣。兩點重合回傳 -2。 */
int vizion_hom_mat2d_reflect(
    const double* matrix, int count, double px, double py, double qx, double qy, double* out6)
{
    double base[9], linear[9], to_origin[9], back[9], piece[9], mid[9], result[9];
    double drow = qx - px;
    double dcol = qy - py;
    double phi, cosine, sine;
    int index;
    if (!out6 || !isfinite(px) || !isfinite(py) || !isfinite(qx) || !isfinite(qy))
        return -1;
    if (hypot(drow, dcol) < 1e-9)
        return -2;
    if (!matrix)
        return -1;
    if (count == 9)
        count = 6;
    if (count != 6)
        return -1;
    for (index = 0; index < 6; index++)
        base[index] = matrix[index];
    base[6] = 0.0;
    base[7] = 0.0;
    base[8] = 1.0;
    phi = atan2(dcol, drow);
    cosine = cos(phi);
    sine = sin(phi);
    /* R(phi) * diag(1,-1) * R(-phi) */
    linear[0] = cosine * cosine - sine * sine;
    linear[1] = 2.0 * cosine * sine;
    linear[2] = 0.0;
    linear[3] = 2.0 * cosine * sine;
    linear[4] = sine * sine - cosine * cosine;
    linear[5] = 0.0;
    linear[6] = 0.0;
    linear[7] = 0.0;
    linear[8] = 1.0;
    to_origin[0] = 1.0; to_origin[1] = 0.0; to_origin[2] = -px;
    to_origin[3] = 0.0; to_origin[4] = 1.0; to_origin[5] = -py;
    to_origin[6] = 0.0; to_origin[7] = 0.0; to_origin[8] = 1.0;
    back[0] = 1.0; back[1] = 0.0; back[2] = px;
    back[3] = 0.0; back[4] = 1.0; back[5] = py;
    back[6] = 0.0; back[7] = 0.0; back[8] = 1.0;
    /* piece = back * linear * to_origin, then piece * base */
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            double acc = 0.0;
            for (int k = 0; k < 3; k++)
                acc += linear[row * 3 + k] * to_origin[k * 3 + col];
            mid[row * 3 + col] = acc;
        }
    }
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            double acc = 0.0;
            for (int k = 0; k < 3; k++)
                acc += back[row * 3 + k] * mid[k * 3 + col];
            piece[row * 3 + col] = acc;
        }
    }
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            double acc = 0.0;
            for (int k = 0; k < 3; k++)
                acc += piece[row * 3 + k] * base[k * 3 + col];
            result[row * 3 + col] = acc;
        }
    }
    for (index = 0; index < 6; index++)
        out6[index] = tidy_mat(result[index]);
    return 0;
}

/* 用仿射矩陣轉換影像。adapt 為 1 時加大畫布。dst 為 NULL 時只寫出寬高。三次退化回傳 -2。 */
int vizion_affine_trans_image(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double* matrix, int count, int interp, int adapt,
    uint8_t* dst, int dst_capacity, int* out_w, int* out_h)
{
    double hom[6], used[6];
    int width, height, need;
    if (!src || !out_w || !out_h || !finite_size(src_w, src_h, channels) || interp < 0 || interp > 2)
        return -1;
    if (hom_load6(matrix, count, hom) != 0)
        return -1;
    width = src_w;
    height = src_h;
    memcpy(used, hom, sizeof(used));
    if (adapt)
        adapt_affine_size(hom, src_w, src_h, &width, &height, used);
    *out_w = width;
    *out_h = height;
    if (!dst)
        return 0;
    need = width * height * channels;
    if (dst_capacity < need)
        return -1;
    return warp_affine_pixels(src, src_w, src_h, channels, used, interp, dst, width, height);
}

/* 用投影矩陣轉換影像。adapt 為 1 時加大畫布。角點權重為 0 或矩陣不能反轉時回傳 -2。 */
int vizion_projective_trans_image(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double* matrix, int count, int interp, int adapt,
    uint8_t* dst, int dst_capacity, int* out_w, int* out_h)
{
    double hom[9], used[9];
    int width, height, need, code;
    if (!src || !out_w || !out_h || !finite_size(src_w, src_h, channels) || interp < 0 || interp > 2)
        return -1;
    if (proj_load(matrix, count, hom) != 0)
        return -1;
    width = src_w;
    height = src_h;
    memcpy(used, hom, sizeof(used));
    if (adapt) {
        code = adapt_proj_size(hom, src_w, src_h, &width, &height, used);
        if (code != 0)
            return code;
    }
    *out_w = width;
    *out_h = height;
    if (!dst)
        return 0;
    need = width * height * channels;
    if (dst_capacity < need)
        return -1;
    return warp_proj_pixels(src, src_w, src_h, channels, used, interp, dst, width, height);
}

static float linspace_open(double start, double stop, int count, int index)
{
    double step = (stop - start) / (double)count;
    return (float)(start + step * (double)index);
}

/* 把環形區域展開成長方形。寬是角度取樣，高是半徑取樣。角度與半徑用 endpoint=False 的 float32 等分。 */
int vizion_polar_trans_image_ext(
    const uint8_t* src, int src_w, int src_h, int channels,
    double row, double column, double angle_start, double angle_end,
    double radius_start, double radius_end, int width, int height, int interp,
    uint8_t* dst)
{
    int out_row, out_col, channel;
    double sampled[4];
    if (!src || !dst || !finite_size(src_w, src_h, channels) || width < 1 || height < 1 || interp < 0 || interp > 2)
        return -1;
    if (!isfinite(row) || !isfinite(column) || !isfinite(angle_start) || !isfinite(angle_end) || !isfinite(radius_start) || !isfinite(radius_end))
        return -1;
    for (out_row = 0; out_row < height; out_row++) {
        float radius = linspace_open(radius_start, radius_end, height, out_row);
        for (out_col = 0; out_col < width; out_col++) {
            float angle = linspace_open(angle_start, angle_end, width, out_col);
            float map_x = (float)(column + (double)(radius * cosf(angle)));
            float map_y = (float)(row + (double)(radius * sinf(angle)));
            uint8_t* to = dst + ((size_t)out_row * (size_t)width + (size_t)out_col) * (size_t)channels;
            if (interp == 2) {
                sample_cubic(src, src_w, src_h, channels, map_y, map_x, 1, sampled);
                write_cubic_pixel(to, channels, sampled);
            } else {
                for (channel = 0; channel < channels; channel++) {
                    if (interp == 0)
                        to[channel] = sample_nearest(src, src_w, src_h, channels, channel, map_x, map_y);
                    else
                        to[channel] = sample_linear(src, src_w, src_h, channels, channel, map_x, map_y);
                }
            }
        }
    }
    return 0;
}

static int solve_linear(double* a, double* b, int n)
{
    int i, j, k, pivot;
    for (i = 0; i < n; i++) {
        pivot = i;
        for (j = i + 1; j < n; j++) {
            if (fabs(a[j * n + i]) > fabs(a[pivot * n + i]))
                pivot = j;
        }
        if (fabs(a[pivot * n + i]) < 1e-10)
            return -1;
        if (pivot != i) {
            for (k = i; k < n; k++) {
                double tmp = a[i * n + k];
                a[i * n + k] = a[pivot * n + k];
                a[pivot * n + k] = tmp;
            }
            {
                double tmp = b[i];
                b[i] = b[pivot];
                b[pivot] = tmp;
            }
        }
        for (j = i + 1; j < n; j++) {
            double factor = a[j * n + i] / a[i * n + i];
            for (k = i; k < n; k++)
                a[j * n + k] -= factor * a[i * n + k];
            b[j] -= factor * b[i];
        }
    }
    for (i = n - 1; i >= 0; i--) {
        double acc = b[i];
        for (k = i + 1; k < n; k++)
            acc -= a[i * n + k] * b[k];
        b[i] = acc / a[i * n + i];
    }
    return 0;
}

/* 單邊 Jacobi：把 m×n 矩陣的行正交化，得到右奇異向量。 */
static int jacobi_svd_vt(const double* src, int rows, int cols, double* vt)
{
    double* a = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    double* v = (double*)malloc((size_t)cols * (size_t)cols * sizeof(double));
    int iter, p, q, i, changed;
    if (!a || !v || cols > 16) {
        free(a);
        free(v);
        return -1;
    }
    memcpy(a, src, (size_t)rows * (size_t)cols * sizeof(double));
    for (i = 0; i < cols * cols; i++)
        v[i] = 0.0;
    for (i = 0; i < cols; i++)
        v[i * cols + i] = 1.0;
    for (iter = 0; iter < 80; iter++) {
        changed = 0;
        for (p = 0; p < cols - 1; p++) {
            for (q = p + 1; q < cols; q++) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                double tau, t, c, s;
                for (i = 0; i < rows; i++) {
                    double ap = a[i * cols + p];
                    double aq = a[i * cols + q];
                    app += ap * ap;
                    aqq += aq * aq;
                    apq += ap * aq;
                }
                if (fabs(apq) <= 1e-15 * sqrt(app * aqq + 1e-30))
                    continue;
                changed = 1;
                tau = (aqq - app) / (2.0 * apq);
                t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                c = 1.0 / sqrt(1.0 + t * t);
                s = t * c;
                for (i = 0; i < rows; i++) {
                    double ap = a[i * cols + p];
                    double aq = a[i * cols + q];
                    a[i * cols + p] = c * ap - s * aq;
                    a[i * cols + q] = s * ap + c * aq;
                }
                for (i = 0; i < cols; i++) {
                    double vp = v[i * cols + p];
                    double vq = v[i * cols + q];
                    v[i * cols + p] = c * vp - s * vq;
                    v[i * cols + q] = s * vp + c * vq;
                }
            }
        }
        if (!changed)
            break;
    }
    {
        double norms[16];
        int order[16];
        for (p = 0; p < cols; p++) {
            double acc = 0.0;
            for (i = 0; i < rows; i++)
                acc += a[i * cols + p] * a[i * cols + p];
            norms[p] = acc;
            order[p] = p;
        }
        for (p = 0; p < cols; p++) {
            for (q = p + 1; q < cols; q++) {
                if (norms[order[q]] > norms[order[p]]) {
                    int tmp = order[p];
                    order[p] = order[q];
                    order[q] = tmp;
                }
            }
        }
        for (p = 0; p < cols; p++) {
            for (q = 0; q < cols; q++)
                vt[p * cols + q] = v[q * cols + order[p]];
        }
    }
    free(a);
    free(v);
    return 0;
}

static int lstsq(const double* design, const double* target, int rows, int cols, double* solution)
{
    double* ata;
    double* atb;
    int i, j, k;
    if (rows < cols)
        return -1;
    ata = (double*)calloc((size_t)cols * (size_t)cols, sizeof(double));
    atb = (double*)calloc((size_t)cols, sizeof(double));
    if (!ata || !atb) {
        free(ata);
        free(atb);
        return -1;
    }
    for (i = 0; i < cols; i++) {
        for (j = 0; j < cols; j++) {
            double acc = 0.0;
            for (k = 0; k < rows; k++)
                acc += design[k * cols + i] * design[k * cols + j];
            ata[i * cols + j] = acc;
        }
        {
            double acc = 0.0;
            for (k = 0; k < rows; k++)
                acc += design[k * cols + i] * target[k];
            atb[i] = acc;
        }
    }
    {
        double* ata_copy = (double*)malloc((size_t)cols * (size_t)cols * sizeof(double));
        double* atb_copy = (double*)malloc((size_t)cols * sizeof(double));
        if (!ata_copy || !atb_copy) {
            free(ata_copy);
            free(atb_copy);
            free(ata);
            free(atb);
            return -1;
        }
        memcpy(ata_copy, ata, (size_t)cols * (size_t)cols * sizeof(double));
        memcpy(atb_copy, atb, (size_t)cols * sizeof(double));
        if (solve_linear(ata_copy, atb_copy, cols) == 0) {
            memcpy(solution, atb_copy, (size_t)cols * sizeof(double));
            free(ata_copy);
            free(atb_copy);
            free(ata);
            free(atb);
            return 0;
        }
        free(ata_copy);
        free(atb_copy);
    }
    /* 秩不足時對法方程做對稱 Jacobi，丟掉過小的特徵值，得到最小範數解。 */
    {
        double* vec = (double*)calloc((size_t)cols * (size_t)cols, sizeof(double));
        double* work = (double*)malloc((size_t)cols * (size_t)cols * sizeof(double));
        double eval[16];
        double max_eval = 0.0;
        if (!vec || !work || cols > 16) {
            free(vec);
            free(work);
            free(ata);
            free(atb);
            return -1;
        }
        memcpy(work, ata, (size_t)cols * (size_t)cols * sizeof(double));
        for (i = 0; i < cols; i++)
            vec[i * cols + i] = 1.0;
        for (int iter = 0; iter < 64; iter++) {
            int changed = 0;
            for (int p = 0; p < cols - 1; p++) {
                for (int q = p + 1; q < cols; q++) {
                    double apq = work[p * cols + q];
                    double app = work[p * cols + p];
                    double aqq = work[q * cols + q];
                    double tau, t, c, s;
                    if (fabs(apq) <= 1e-15 * (fabs(app) + fabs(aqq) + 1e-30))
                        continue;
                    changed = 1;
                    tau = (aqq - app) / (2.0 * apq);
                    t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                    c = 1.0 / sqrt(1.0 + t * t);
                    s = t * c;
                    for (k = 0; k < cols; k++) {
                        if (k == p || k == q)
                            continue;
                        {
                            double wkp = work[k * cols + p];
                            double wkq = work[k * cols + q];
                            work[k * cols + p] = work[p * cols + k] = c * wkp - s * wkq;
                            work[k * cols + q] = work[q * cols + k] = s * wkp + c * wkq;
                        }
                    }
                    work[p * cols + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                    work[q * cols + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                    work[p * cols + q] = work[q * cols + p] = 0.0;
                    for (k = 0; k < cols; k++) {
                        double vkp = vec[k * cols + p];
                        double vkq = vec[k * cols + q];
                        vec[k * cols + p] = c * vkp - s * vkq;
                        vec[k * cols + q] = s * vkp + c * vkq;
                    }
                }
            }
            if (!changed)
                break;
        }
        for (j = 0; j < cols; j++) {
            eval[j] = work[j * cols + j];
            if (eval[j] > max_eval)
                max_eval = eval[j];
        }
        for (j = 0; j < cols; j++)
            solution[j] = 0.0;
        for (j = 0; j < cols; j++) {
            double proj = 0.0;
            if (eval[j] <= 1e-12 * (max_eval + 1e-30))
                continue;
            for (k = 0; k < cols; k++)
                proj += vec[k * cols + j] * atb[k];
            proj /= eval[j];
            for (k = 0; k < cols; k++)
                solution[k] += proj * vec[k * cols + j];
        }
        free(vec);
        free(work);
        free(ata);
        free(atb);
        return 0;
    }
}

static int fit_affine(const double* src, const double* dst, int count, double out[6])
{
    double* design = (double*)calloc((size_t)count * 2u * 6u, sizeof(double));
    double* target = (double*)malloc((size_t)count * 2u * sizeof(double));
    double solved[6];
    int index;
    if (!design || !target) {
        free(design);
        free(target);
        return -1;
    }
    for (index = 0; index < count; index++) {
        double row = src[index * 2];
        double col = src[index * 2 + 1];
        design[(index * 2) * 6 + 0] = row;
        design[(index * 2) * 6 + 1] = col;
        design[(index * 2) * 6 + 2] = 1.0;
        design[(index * 2 + 1) * 6 + 3] = row;
        design[(index * 2 + 1) * 6 + 4] = col;
        design[(index * 2 + 1) * 6 + 5] = 1.0;
        target[index * 2] = dst[index * 2];
        target[index * 2 + 1] = dst[index * 2 + 1];
    }
    if (lstsq(design, target, count * 2, 6, solved) != 0) {
        free(design);
        free(target);
        return -1;
    }
    for (index = 0; index < 6; index++)
        out[index] = solved[index];
    free(design);
    free(target);
    return 0;
}

static int fit_similarity(const double* src, const double* dst, int count, double out[6])
{
    double* design = (double*)calloc((size_t)count * 2u * 4u, sizeof(double));
    double* target = (double*)malloc((size_t)count * 2u * sizeof(double));
    double solved[4];
    int index;
    if (!design || !target) {
        free(design);
        free(target);
        return -1;
    }
    for (index = 0; index < count; index++) {
        double row = src[index * 2];
        double col = src[index * 2 + 1];
        design[(index * 2) * 4 + 0] = row;
        design[(index * 2) * 4 + 1] = -col;
        design[(index * 2) * 4 + 2] = 1.0;
        design[(index * 2 + 1) * 4 + 0] = col;
        design[(index * 2 + 1) * 4 + 1] = row;
        design[(index * 2 + 1) * 4 + 3] = 1.0;
        target[index * 2] = dst[index * 2];
        target[index * 2 + 1] = dst[index * 2 + 1];
    }
    if (lstsq(design, target, count * 2, 4, solved) != 0) {
        free(design);
        free(target);
        return -1;
    }
    out[0] = solved[0];
    out[1] = -solved[1];
    out[2] = solved[2];
    out[3] = solved[1];
    out[4] = solved[0];
    out[5] = solved[3];
    free(design);
    free(target);
    return 0;
}

static void svd2(double a00, double a01, double a10, double a11, double u[4], double vt[4])
{
    double ata00 = a00 * a00 + a10 * a10;
    double ata01 = a00 * a01 + a10 * a11;
    double ata11 = a01 * a01 + a11 * a11;
    double trace = ata00 + ata11;
    double det = ata00 * ata11 - ata01 * ata01;
    double disc = sqrt(fmax(0.0, trace * trace * 0.25 - det));
    double l0 = trace * 0.5 + disc;
    double l1 = trace * 0.5 - disc;
    double v00, v10, v01, v11, n0, n1;
    if (fabs(ata01) > 1e-18) {
        v00 = l0 - ata11;
        v10 = ata01;
    } else if (ata00 >= ata11) {
        v00 = 1.0;
        v10 = 0.0;
    } else {
        v00 = 0.0;
        v10 = 1.0;
    }
    n0 = hypot(v00, v10);
    if (n0 < 1e-18) {
        v00 = 1.0;
        v10 = 0.0;
        n0 = 1.0;
    }
    v00 /= n0;
    v10 /= n0;
    v01 = -v10;
    v11 = v00;
    vt[0] = v00;
    vt[1] = v10;
    vt[2] = v01;
    vt[3] = v11;
    n0 = sqrt(fmax(0.0, l0));
    n1 = sqrt(fmax(0.0, l1));
    if (n0 > 1e-15) {
        u[0] = (a00 * v00 + a01 * v10) / n0;
        u[2] = (a10 * v00 + a11 * v10) / n0;
    } else {
        u[0] = 1.0;
        u[2] = 0.0;
    }
    if (n1 > 1e-15) {
        u[1] = (a00 * v01 + a01 * v11) / n1;
        u[3] = (a10 * v01 + a11 * v11) / n1;
    } else {
        u[1] = -u[2];
        u[3] = u[0];
    }
}

static int fit_rigid(const double* src, const double* dst, int count, double out[6])
{
    double src_r = 0.0, src_c = 0.0, dst_r = 0.0, dst_c = 0.0;
    double cov[4] = {0.0, 0.0, 0.0, 0.0};
    double u[4], vt[4], rotation[4];
    int index;
    for (index = 0; index < count; index++) {
        src_r += src[index * 2];
        src_c += src[index * 2 + 1];
        dst_r += dst[index * 2];
        dst_c += dst[index * 2 + 1];
    }
    src_r /= count;
    src_c /= count;
    dst_r /= count;
    dst_c /= count;
    for (index = 0; index < count; index++) {
        double sr = src[index * 2] - src_r;
        double sc = src[index * 2 + 1] - src_c;
        double dr = dst[index * 2] - dst_r;
        double dc = dst[index * 2 + 1] - dst_c;
        cov[0] += sr * dr;
        cov[1] += sr * dc;
        cov[2] += sc * dr;
        cov[3] += sc * dc;
    }
    svd2(cov[0], cov[1], cov[2], cov[3], u, vt);
    rotation[0] = vt[0] * u[0] + vt[2] * u[1];
    rotation[1] = vt[0] * u[2] + vt[2] * u[3];
    rotation[2] = vt[1] * u[0] + vt[3] * u[1];
    rotation[3] = vt[1] * u[2] + vt[3] * u[3];
    if (rotation[0] * rotation[3] - rotation[1] * rotation[2] < 0.0) {
        vt[2] = -vt[2];
        vt[3] = -vt[3];
        rotation[0] = vt[0] * u[0] + vt[2] * u[1];
        rotation[1] = vt[0] * u[2] + vt[2] * u[3];
        rotation[2] = vt[1] * u[0] + vt[3] * u[1];
        rotation[3] = vt[1] * u[2] + vt[3] * u[3];
    }
    out[0] = rotation[0];
    out[1] = rotation[1];
    out[2] = dst_r - (rotation[0] * src_r + rotation[1] * src_c);
    out[3] = rotation[2];
    out[4] = rotation[3];
    out[5] = dst_c - (rotation[2] * src_r + rotation[3] * src_c);
    return 0;
}

static double median_copy(double* values, int count)
{
    int i, j;
    for (i = 1; i < count; i++) {
        double key = values[i];
        j = i - 1;
        while (j >= 0 && values[j] > key) {
            values[j + 1] = values[j];
            j--;
        }
        values[j + 1] = key;
    }
    if (count % 2)
        return values[count / 2];
    return 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

static int robust_affine_like(
    const double* src_in, const double* dst_in, int count, int minimum,
    int (*fit)(const double*, const double*, int, double*), double out[6])
{
    double* src = (double*)malloc((size_t)count * 2u * sizeof(double));
    double* dst = (double*)malloc((size_t)count * 2u * sizeof(double));
    double matrix[6];
    int turn, kept, index;
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    memcpy(src, src_in, (size_t)count * 2u * sizeof(double));
    memcpy(dst, dst_in, (size_t)count * 2u * sizeof(double));
    if (fit(src, dst, count, matrix) != 0) {
        free(src);
        free(dst);
        return -1;
    }
    if (count > minimum) {
        for (turn = 0; turn < 3; turn++) {
            double* error = (double*)malloc((size_t)count * sizeof(double));
            double* sorted = (double*)malloc((size_t)count * sizeof(double));
            double median, limit;
            int all_kept = 1;
            if (!error || !sorted) {
                free(error);
                free(sorted);
                free(src);
                free(dst);
                return -1;
            }
            for (index = 0; index < count; index++) {
                double row = matrix[0] * src[index * 2] + matrix[1] * src[index * 2 + 1] + matrix[2];
                double col = matrix[3] * src[index * 2] + matrix[4] * src[index * 2 + 1] + matrix[5];
                error[index] = hypot(row - dst[index * 2], col - dst[index * 2 + 1]);
                sorted[index] = error[index];
            }
            median = median_copy(sorted, count);
            limit = median > 0.4 ? 2.5 * median : 1.0;
            kept = 0;
            for (index = 0; index < count; index++) {
                if (error[index] <= limit + 1e-9)
                    kept++;
                else
                    all_kept = 0;
            }
            free(sorted);
            if (kept < minimum || all_kept) {
                free(error);
                break;
            }
            {
                int write = 0;
                for (index = 0; index < count; index++) {
                    if (error[index] <= limit + 1e-9) {
                        src[write * 2] = src[index * 2];
                        src[write * 2 + 1] = src[index * 2 + 1];
                        dst[write * 2] = dst[index * 2];
                        dst[write * 2 + 1] = dst[index * 2 + 1];
                        write++;
                    }
                }
                count = write;
            }
            free(error);
            if (fit(src, dst, count, matrix) != 0) {
                free(src);
                free(dst);
                return -1;
            }
        }
    }
    for (index = 0; index < 6; index++)
        out[index] = tidy_mat(matrix[index]);
    free(src);
    free(dst);
    return 0;
}

static int pack_pairs(
    const double* px, const double* py, const double* qx, const double* qy, int count,
    double** src, double** dst)
{
    int index;
    if (count < 1 || !px || !py || !qx || !qy)
        return -1;
    *src = (double*)malloc((size_t)count * 2u * sizeof(double));
    *dst = (double*)malloc((size_t)count * 2u * sizeof(double));
    if (!*src || !*dst) {
        free(*src);
        free(*dst);
        *src = NULL;
        *dst = NULL;
        return -1;
    }
    for (index = 0; index < count; index++) {
        (*src)[index * 2] = px[index];
        (*src)[index * 2 + 1] = py[index];
        (*dst)[index * 2] = qx[index];
        (*dst)[index * 2 + 1] = qy[index];
    }
    return 0;
}

/* 點對最小平方估計仿射。超過三點時丟掉殘差明顯偏大的點再擬合。 */
int vizion_vector_to_hom_mat2d(
    const double* px, const double* py, const double* qx, const double* qy, int count, double* out6)
{
    double* src = NULL;
    double* dst = NULL;
    int code;
    if (!out6 || count < 3)
        return -1;
    if (pack_pairs(px, py, qx, qy, count, &src, &dst) != 0)
        return -1;
    code = robust_affine_like(src, dst, count, 3, fit_affine, out6);
    free(src);
    free(dst);
    return code;
}

/* 點對估計相似變換：旋轉加等比縮放，不含剪切與鏡射。 */
int vizion_vector_to_similarity(
    const double* px, const double* py, const double* qx, const double* qy, int count, double* out6)
{
    double* src = NULL;
    double* dst = NULL;
    int code;
    if (!out6 || count < 2)
        return -1;
    if (pack_pairs(px, py, qx, qy, count, &src, &dst) != 0)
        return -1;
    code = robust_affine_like(src, dst, count, 2, fit_similarity, out6);
    free(src);
    free(dst);
    return code;
}

/* 點對估計剛體：只留旋轉與平移。反射會被改成行列式為正的旋轉。 */
int vizion_vector_to_rigid(
    const double* px, const double* py, const double* qx, const double* qy, int count, double* out6)
{
    double* src = NULL;
    double* dst = NULL;
    int code;
    if (!out6 || count < 2)
        return -1;
    if (pack_pairs(px, py, qx, qy, count, &src, &dst) != 0)
        return -1;
    code = robust_affine_like(src, dst, count, 2, fit_rigid, out6);
    free(src);
    free(dst);
    return code;
}

static int perspective4(const float* src, const float* dst, double mapped[9])
{
    double a[64];
    double b[8];
    int i;
    memset(a, 0, sizeof(a));
    for (i = 0; i < 4; i++) {
        double x = src[i * 2];
        double y = src[i * 2 + 1];
        double u = dst[i * 2];
        double v = dst[i * 2 + 1];
        a[(i * 2) * 8 + 0] = x;
        a[(i * 2) * 8 + 1] = y;
        a[(i * 2) * 8 + 2] = 1.0;
        a[(i * 2) * 8 + 6] = -x * u;
        a[(i * 2) * 8 + 7] = -y * u;
        b[i * 2] = u;
        a[(i * 2 + 1) * 8 + 3] = x;
        a[(i * 2 + 1) * 8 + 4] = y;
        a[(i * 2 + 1) * 8 + 5] = 1.0;
        a[(i * 2 + 1) * 8 + 6] = -x * v;
        a[(i * 2 + 1) * 8 + 7] = -y * v;
        b[i * 2 + 1] = v;
    }
    if (solve_linear(a, b, 8) != 0)
        return -1;
    mapped[0] = b[0];
    mapped[1] = b[1];
    mapped[2] = b[2];
    mapped[3] = b[3];
    mapped[4] = b[4];
    mapped[5] = b[5];
    mapped[6] = b[6];
    mapped[7] = b[7];
    mapped[8] = 1.0;
    return 0;
}

static void hartley(const float* pts, int count, double t[9], float* out)
{
    double cx = 0.0, cy = 0.0, dist = 0.0, scale;
    int i;
    for (i = 0; i < count; i++) {
        cx += pts[i * 2];
        cy += pts[i * 2 + 1];
    }
    cx /= count;
    cy /= count;
    for (i = 0; i < count; i++)
        dist += hypot(pts[i * 2] - cx, pts[i * 2 + 1] - cy);
    dist /= count;
    scale = dist > 1e-12 ? 1.4142135623730951 / dist : 1.0;
    t[0] = scale; t[1] = 0.0; t[2] = -scale * cx;
    t[3] = 0.0; t[4] = scale; t[5] = -scale * cy;
    t[6] = 0.0; t[7] = 0.0; t[8] = 1.0;
    for (i = 0; i < count; i++) {
        out[i * 2] = (float)(scale * (pts[i * 2] - cx));
        out[i * 2 + 1] = (float)(scale * (pts[i * 2 + 1] - cy));
    }
}

static void mul3(const double left[9], const double right[9], double out[9])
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
    memcpy(out, sum, sizeof(sum));
}

static int find_homography(const float* src, const float* dst, int count, double mapped[9])
{
    float* ns = (float*)malloc((size_t)count * 2u * sizeof(float));
    float* nd = (float*)malloc((size_t)count * 2u * sizeof(float));
    double ts[9], td[9], td_inv[9];
    double* design;
    double vt[81];
    double hn[9], mid[9];
    int i;
    if (!ns || !nd) {
        free(ns);
        free(nd);
        return -1;
    }
    hartley(src, count, ts, ns);
    hartley(dst, count, td, nd);
    design = (double*)calloc((size_t)count * 2u * 9u, sizeof(double));
    if (!design) {
        free(ns);
        free(nd);
        return -1;
    }
    for (i = 0; i < count; i++) {
        double x = ns[i * 2];
        double y = ns[i * 2 + 1];
        double u = nd[i * 2];
        double v = nd[i * 2 + 1];
        design[(i * 2) * 9 + 0] = -x;
        design[(i * 2) * 9 + 1] = -y;
        design[(i * 2) * 9 + 2] = -1.0;
        design[(i * 2) * 9 + 6] = u * x;
        design[(i * 2) * 9 + 7] = u * y;
        design[(i * 2) * 9 + 8] = u;
        design[(i * 2 + 1) * 9 + 3] = -x;
        design[(i * 2 + 1) * 9 + 4] = -y;
        design[(i * 2 + 1) * 9 + 5] = -1.0;
        design[(i * 2 + 1) * 9 + 6] = v * x;
        design[(i * 2 + 1) * 9 + 7] = v * y;
        design[(i * 2 + 1) * 9 + 8] = v;
    }
    if (jacobi_svd_vt(design, count * 2, 9, vt) != 0 || invert3(td, td_inv) != 0) {
        free(ns);
        free(nd);
        free(design);
        return -1;
    }
    for (i = 0; i < 9; i++)
        hn[i] = vt[8 * 9 + i];
    if (fabs(hn[8]) > 1e-15) {
        for (i = 0; i < 9; i++)
            hn[i] /= hn[8];
    }
    mul3(td_inv, hn, mid);
    mul3(mid, ts, mapped);
    if (fabs(mapped[8]) > 1e-15) {
        for (i = 0; i < 9; i++)
            mapped[i] /= mapped[8];
    }
    free(ns);
    free(nd);
    free(design);
    return 0;
}

static int perspective_fit(const float* src, const float* dst, int count, double mapped[9])
{
    if (count == 4 && perspective4(src, dst, mapped) == 0)
        return 0;
    return find_homography(src, dst, count, mapped);
}

static void proj_error(const double mapped[9], const float* src, const float* dst, int count, double* error)
{
    int i;
    for (i = 0; i < count; i++) {
        double x = src[i * 2];
        double y = src[i * 2 + 1];
        double w = mapped[6] * x + mapped[7] * y + mapped[8];
        if (fabs(w) < 1e-12) {
            error[i] = INFINITY;
            continue;
        }
        {
            double u = (mapped[0] * x + mapped[1] * y + mapped[2]) / w;
            double v = (mapped[3] * x + mapped[4] * y + mapped[5]) / w;
            error[i] = hypot(u - dst[i * 2], v - dst[i * 2 + 1]);
        }
    }
}

static int next_combination(int* idx, int n, int k)
{
    int i = k - 1;
    while (i >= 0 && idx[i] == n - k + i)
        i--;
    if (i < 0)
        return 0;
    idx[i]++;
    for (i = i + 1; i < k; i++)
        idx[i] = idx[i - 1] + 1;
    return 1;
}

/* NumPy default_rng(0) 的 PCG64。超過 12 點時，參考實作用它抽 80 組四點。 */
typedef struct {
    uint64_t state_hi;
    uint64_t state_lo;
    uint64_t inc_hi;
    uint64_t inc_lo;
    int has_u32;
    uint32_t held_u32;
} pcg64_state;

static void mul64(uint64_t left, uint64_t right, uint64_t* hi, uint64_t* lo)
{
    uint64_t left0 = (uint32_t)left;
    uint64_t left1 = left >> 32;
    uint64_t right0 = (uint32_t)right;
    uint64_t right1 = right >> 32;
    uint64_t low = left0 * right0;
    uint64_t mid1 = left0 * right1;
    uint64_t mid2 = left1 * right0;
    uint64_t high = left1 * right1;
    uint64_t mid = (low >> 32) + (uint32_t)mid1 + (uint32_t)mid2;
    *lo = (low & 0xffffffffULL) | (mid << 32);
    *hi = high + (mid1 >> 32) + (mid2 >> 32) + (mid >> 32);
}

static void pcg64_seed0(pcg64_state* rng)
{
    rng->state_hi = 0x1aa1b5345996452dULL;
    rng->state_lo = 0x09585eb7a69561e3ULL;
    rng->inc_hi = 0x418ddadb3af71a82ULL;
    rng->inc_lo = 0x588133bc447873a9ULL;
    rng->has_u32 = 0;
    rng->held_u32 = 0;
}

static uint64_t pcg64_next64(pcg64_state* rng)
{
    uint64_t low_high, low_low, mid_a_high, mid_a_low, mid_b_high, mid_b_low;
    uint64_t next_lo, next_hi, mixed, rotated;
    unsigned rot;
    mul64(rng->state_lo, 0x4385df649fccf645ULL, &low_high, &low_low);
    mul64(rng->state_lo, 0x2360ed051fc65da4ULL, &mid_a_high, &mid_a_low);
    mul64(rng->state_hi, 0x4385df649fccf645ULL, &mid_b_high, &mid_b_low);
    next_lo = low_low + rng->inc_lo;
    next_hi = low_high + mid_a_low + mid_b_low + rng->inc_hi + (next_lo < low_low ? 1ULL : 0ULL);
    rng->state_lo = next_lo;
    rng->state_hi = next_hi;
    mixed = rng->state_hi ^ rng->state_lo;
    rot = (unsigned)(rng->state_hi >> 58);
    rotated = (mixed >> rot) | (mixed << ((0u - rot) & 63u));
    return rotated;
}

static uint32_t pcg64_next32(pcg64_state* rng)
{
    uint64_t raw;
    if (rng->has_u32) {
        rng->has_u32 = 0;
        return rng->held_u32;
    }
    raw = pcg64_next64(rng);
    rng->held_u32 = (uint32_t)(raw >> 32);
    rng->has_u32 = 1;
    return (uint32_t)raw;
}

static uint32_t pcg64_bounded(pcg64_state* rng, uint32_t inclusive)
{
    uint32_t range, leftover, threshold;
    uint64_t scaled;
    if (inclusive == 0)
        return 0;
    range = inclusive + 1u;
    scaled = (uint64_t)pcg64_next32(rng) * (uint64_t)range;
    leftover = (uint32_t)scaled;
    if (leftover < range) {
        threshold = (0xffffffffu - inclusive) % range;
        while (leftover < threshold) {
            scaled = (uint64_t)pcg64_next32(rng) * (uint64_t)range;
            leftover = (uint32_t)scaled;
        }
    }
    return (uint32_t)(scaled >> 32);
}

/* 與 NumPy Generator.choice(..., 4, replace=False) 相同：Floyd 抽樣後再洗牌。 */
static void numpy_choice4(pcg64_state* rng, int count, int idx[4])
{
    int seen[4];
    int slot, step, pick, swap, found;
    for (slot = 0; slot < 4; slot++) {
        int value = (int)pcg64_bounded(rng, (uint32_t)(count - 4 + slot));
        found = 0;
        for (step = 0; step < slot; step++) {
            if (seen[step] == value)
                found = 1;
        }
        if (!found) {
            seen[slot] = value;
            idx[slot] = value;
        } else {
            seen[slot] = count - 4 + slot;
            idx[slot] = count - 4 + slot;
        }
    }
    for (slot = 3; slot >= 1; slot--) {
        pick = (int)pcg64_bounded(rng, (uint32_t)slot);
        swap = idx[pick];
        idx[pick] = idx[slot];
        idx[slot] = swap;
    }
}

static void opencv_to_hom(const double mapped[9], double out9[9])
{
    out9[0] = mapped[4];
    out9[1] = mapped[3];
    out9[2] = mapped[5];
    out9[3] = mapped[1];
    out9[4] = mapped[0];
    out9[5] = mapped[2];
    out9[6] = mapped[7];
    out9[7] = mapped[6];
    out9[8] = mapped[8];
}

/* 由點對估計 3×3 投影。剛好四點直接解；五到十二點枚舉四點子集；更多點用固定種子抽 80 組。失敗回傳 -2。 */
int vizion_hom_vector_to_proj_hom_mat2d(
    const double* px, const double* py, const double* pw,
    const double* qx, const double* qy, const double* qw,
    int count, double* out9)
{
    float* src;
    float* dst;
    double mapped[9], packed[9];
    int index;
    if (!out9 || !px || !py || !pw || !qx || !qy || !qw || count < 4)
        return -1;
    src = (float*)malloc((size_t)count * 2u * sizeof(float));
    dst = (float*)malloc((size_t)count * 2u * sizeof(float));
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    for (index = 0; index < count; index++) {
        if (fabs(pw[index]) < 1e-12 || fabs(qw[index]) < 1e-12) {
            free(src);
            free(dst);
            return -1;
        }
        src[index * 2] = (float)(py[index] / pw[index]);
        src[index * 2 + 1] = (float)(px[index] / pw[index]);
        dst[index * 2] = (float)(qy[index] / qw[index]);
        dst[index * 2 + 1] = (float)(qx[index] / qw[index]);
    }
    if (count <= 4) {
        if (perspective_fit(src, dst, count, mapped) != 0) {
            free(src);
            free(dst);
            return -2;
        }
    } else {
        double best_score = INFINITY;
        double* best_error = (double*)malloc((size_t)count * sizeof(double));
        double* error = (double*)malloc((size_t)count * sizeof(double));
        double* sorted = (double*)malloc((size_t)count * sizeof(double));
        int have = 0;
        int idx[4] = {0, 1, 2, 3};
        int sample = 0;
        int more = 1;
        pcg64_state rng;
        if (!best_error || !error || !sorted) {
            free(best_error);
            free(error);
            free(sorted);
            free(src);
            free(dst);
            return -1;
        }
        if (count > 12)
            pcg64_seed0(&rng);
        while (more) {
            float cs[8], cd[8];
            double trial[9];
            double score;
            int k;
            if (count > 12)
                numpy_choice4(&rng, count, idx);
            for (k = 0; k < 4; k++) {
                cs[k * 2] = src[idx[k] * 2];
                cs[k * 2 + 1] = src[idx[k] * 2 + 1];
                cd[k * 2] = dst[idx[k] * 2];
                cd[k * 2 + 1] = dst[idx[k] * 2 + 1];
            }
            if (perspective_fit(cs, cd, 4, trial) == 0) {
                proj_error(trial, src, dst, count, error);
                memcpy(sorted, error, (size_t)count * sizeof(double));
                score = median_copy(sorted, count);
                if (score < best_score) {
                    best_score = score;
                    memcpy(best_error, error, (size_t)count * sizeof(double));
                    have = 1;
                }
            }
            if (count > 12) {
                sample++;
                more = sample < 80;
            } else {
                more = next_combination(idx, count, 4);
            }
        }
        if (!have) {
            free(best_error);
            free(error);
            free(sorted);
            free(src);
            free(dst);
            return -2;
        }
        {
            double limit = best_score > 0.4 ? 2.5 * best_score : 1.0;
            int kept = 0;
            int* keep = (int*)malloc((size_t)count * sizeof(int));
            if (!keep) {
                free(best_error);
                free(error);
                free(sorted);
                free(src);
                free(dst);
                return -1;
            }
            for (index = 0; index < count; index++) {
                keep[index] = best_error[index] <= limit + 1e-9;
                kept += keep[index];
            }
            if (kept < 4) {
                for (index = 0; index < count; index++)
                    keep[index] = 0;
                for (kept = 0; kept < 4; kept++) {
                    int best = -1;
                    for (index = 0; index < count; index++) {
                        if (keep[index])
                            continue;
                        if (best < 0 || best_error[index] < best_error[best])
                            best = index;
                    }
                    keep[best] = 1;
                }
                kept = 4;
            }
            {
                float* ks = (float*)malloc((size_t)kept * 2u * sizeof(float));
                float* kd = (float*)malloc((size_t)kept * 2u * sizeof(float));
                int write = 0;
                if (!ks || !kd) {
                    free(ks);
                    free(kd);
                    free(keep);
                    free(best_error);
                    free(error);
                    free(sorted);
                    free(src);
                    free(dst);
                    return -1;
                }
                for (index = 0; index < count; index++) {
                    if (!keep[index])
                        continue;
                    ks[write * 2] = src[index * 2];
                    ks[write * 2 + 1] = src[index * 2 + 1];
                    kd[write * 2] = dst[index * 2];
                    kd[write * 2 + 1] = dst[index * 2 + 1];
                    write++;
                }
                if (perspective_fit(ks, kd, write, mapped) != 0) {
                    free(ks);
                    free(kd);
                    free(keep);
                    free(best_error);
                    free(error);
                    free(sorted);
                    free(src);
                    free(dst);
                    return -2;
                }
                free(ks);
                free(kd);
            }
            free(keep);
        }
        free(best_error);
        free(error);
        free(sorted);
    }
    opencv_to_hom(mapped, packed);
    for (index = 0; index < 9; index++)
        out9[index] = tidy_mat(packed[index]);
    free(src);
    free(dst);
    return 0;
}
