#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 厚度、中線與距離帶。距離與中線走純量，避免浮點次序和捨入漂移。 */

static int vizion_canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    return 1;
}

static int vizion_runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

static int vizion_metric_ok(int metric)
{
    return metric >= 0 && metric <= 2;
}

static int vizion_finite_bound(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

static void vizion_fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    memset(mask, 0, (size_t)width * (size_t)height);
    if (count <= 0)
        return;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if ((unsigned)row >= (unsigned)height || length <= 0)
            continue;
        if (start < 0) {
            if (length <= -start)
                continue;
            length += start;
            start = 0;
        }
        if (start >= width)
            continue;
        if (length > width - start)
            length = width - start;
        for (step = 0; step < length; step++)
            mask[(size_t)row * (size_t)width + start + step] = 255;
    }
}

static int vizion_mask_area(const uint8_t* mask, int pixels)
{
    int index;
    int area = 0;
    for (index = 0; index < pixels; index++) {
        if (mask[index])
            area++;
    }
    return area;
}

static int vizion_copy_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

/* numpy 的 round：剛好 0.5 時取偶數，再截到 0..255。 */
static uint8_t vizion_thick_byte(float value)
{
    float floor_value;
    float frac;
    int whole;
    if (!(value > 0.0f))
        return 0;
    if (value >= 255.0f)
        return 255;
    floor_value = floorf(value);
    frac = value - floor_value;
    whole = (int)floor_value;
    if (frac > 0.5f)
        whole++;
    else if (frac == 0.5f && (whole & 1))
        whole++;
    if (whole < 0)
        return 0;
    if (whole > 255)
        return 255;
    return (uint8_t)whole;
}

static void vizion_dt_city(float* dist, int width, int height)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col > 0 && dist[(size_t)row * (size_t)width + col - 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col - 1] + 1.0f;
            if (row > 0 && dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f < value)
                value = dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f;
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col + 1 < width && dist[(size_t)row * (size_t)width + col + 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col + 1] + 1.0f;
            if (row + 1 < height && dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f < value)
                value = dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f;
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

static void vizion_dt_chess(float* dist, int width, int height)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col > 0 && dist[(size_t)row * (size_t)width + col - 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col - 1] + 1.0f;
            if (row > 0) {
                if (dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f < value)
                    value = dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f;
                if (col > 0 && dist[(size_t)(row - 1) * (size_t)width + col - 1] + 1.0f < value)
                    value = dist[(size_t)(row - 1) * (size_t)width + col - 1] + 1.0f;
                if (col + 1 < width && dist[(size_t)(row - 1) * (size_t)width + col + 1] + 1.0f < value)
                    value = dist[(size_t)(row - 1) * (size_t)width + col + 1] + 1.0f;
            }
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col + 1 < width && dist[(size_t)row * (size_t)width + col + 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col + 1] + 1.0f;
            if (row + 1 < height) {
                if (dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f < value)
                    value = dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f;
                if (col + 1 < width && dist[(size_t)(row + 1) * (size_t)width + col + 1] + 1.0f < value)
                    value = dist[(size_t)(row + 1) * (size_t)width + col + 1] + 1.0f;
                if (col > 0 && dist[(size_t)(row + 1) * (size_t)width + col - 1] + 1.0f < value)
                    value = dist[(size_t)(row + 1) * (size_t)width + col - 1] + 1.0f;
            }
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

static float vizion_chamfer_take(const float* dist, int width, int height, int row, int column, float value, float step)
{
    float candidate;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return value;
    candidate = dist[(size_t)row * (size_t)width + column] + step;
    return candidate < value ? candidate : value;
}

/* 和 cv2.distanceTransform(..., DIST_L2, 5) 相同的 5×5 權重。 */
static void vizion_dt_euclid5(float* dist, int width, int height)
{
    const float orthogonal = 1.0f;
    const float diagonal = 1.4f;
    const float knight = 2.1969f;
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            value = vizion_chamfer_take(dist, width, height, row, col - 1, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row, col - 2, value, orthogonal + orthogonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col - 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col + 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col - 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row - 1, col + 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row - 2, col - 1, value, knight);
            value = vizion_chamfer_take(dist, width, height, row - 2, col + 1, value, knight);
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            value = vizion_chamfer_take(dist, width, height, row, col + 1, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row, col + 2, value, orthogonal + orthogonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col + 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col - 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col + 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row + 1, col - 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row + 2, col + 1, value, knight);
            value = vizion_chamfer_take(dist, width, height, row + 2, col - 1, value, knight);
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

/* 前景到最近背景的距離。沒有背景時維持 FLT_MAX，和 OpenCV 相同。圖外不算背景。 */
static int vizion_thick_distance(const uint8_t* mask, int width, int height, int metric, float* dist)
{
    int pixels = width * height;
    int index;
    for (index = 0; index < pixels; index++)
        dist[index] = mask[index] ? FLT_MAX : 0.0f;
    if (metric == 0)
        vizion_dt_chess(dist, width, height);
    else if (metric == 1)
        vizion_dt_city(dist, width, height);
    else
        vizion_dt_euclid5(dist, width, height);
    return 0;
}

static int vizion_prepare(const int* rows, const int* columns, const int* lengths, int count, int width, int height, int metric, uint8_t** mask, float** dist)
{
    int pixels;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count) || !vizion_metric_ok(metric))
        return -1;
    pixels = width * height;
    *mask = (uint8_t*)malloc((size_t)pixels);
    *dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!*mask || !*dist) {
        free(*mask);
        free(*dist);
        *mask = 0;
        *dist = 0;
        return -1;
    }
    vizion_fill_mask(*mask, width, height, rows, columns, lengths, count);
    if (vizion_mask_area(*mask, pixels) == 0) {
        free(*mask);
        free(*dist);
        *mask = 0;
        *dist = 0;
        return -1;
    }
    vizion_thick_distance(*mask, width, height, metric, *dist);
    return 0;
}

static float vizion_neighbor(const float* dist, int width, int height, int row, int column)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return -1.0f;
    return dist[(size_t)row * (size_t)width + column];
}

/* 中線是距離大於 0、且不比八鄰居小的像素。沒有中線時改留最大值。 */
static int vizion_ridge_mask(const float* dist, int width, int height, uint8_t* ridge)
{
    int row;
    int col;
    int found = 0;
    float peak = 0.0f;
    int pixels = width * height;
    memset(ridge, 0, (size_t)pixels);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            int drow;
            int dcol;
            int keep;
            if (!(value > 0.0f))
                continue;
            if (value > peak)
                peak = value;
            keep = 1;
            for (drow = -1; drow <= 1 && keep; drow++) {
                for (dcol = -1; dcol <= 1; dcol++) {
                    if (drow == 0 && dcol == 0)
                        continue;
                    if (value < vizion_neighbor(dist, width, height, row + drow, col + dcol)) {
                        keep = 0;
                        break;
                    }
                }
            }
            if (keep) {
                ridge[(size_t)row * (size_t)width + col] = 255;
                found = 1;
            }
        }
    }
    if (!found) {
        for (row = 0; row < pixels; row++) {
            if (dist[row] >= peak)
                ridge[row] = 255;
        }
    }
    return 0;
}

static void vizion_first_peak(const float* dist, int width, int height, int* row, int* column, float* value)
{
    int index;
    int best = 0;
    int pixels = width * height;
    for (index = 1; index < pixels; index++) {
        if (dist[index] > dist[best])
            best = index;
    }
    *row = best / width;
    *column = best % width;
    *value = dist[best];
}

static int vizion_first_neck(const float* dist, const uint8_t* ridge, int width, int height, int* row, int* column, float* value)
{
    int index;
    int pixels = width * height;
    int found = 0;
    float best = 0.0f;
    for (index = 0; index < pixels; index++) {
        if (!ridge[index])
            continue;
        if (!found || dist[index] < best) {
            found = 1;
            best = dist[index];
            *row = index / width;
            *column = index % width;
            *value = best;
        }
    }
    return found ? 0 : -1;
}

/* 把到區域外的距離畫成灰階，超過 255 截掉。 */
int vizion_thickness_image(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, uint8_t* dst)
{
    uint8_t* mask = 0;
    float* dist = 0;
    int index;
    int pixels;
    if (!dst)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    pixels = width * height;
    for (index = 0; index < pixels; index++)
        dst[index] = vizion_thick_byte(dist[index]);
    free(mask);
    free(dist);
    return 0;
}

/* 離邊界最遠的點。一樣遠時留掃描順序最先的那一點。 */
int vizion_thickness_peak(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, int* row, int* column, double* distance)
{
    uint8_t* mask = 0;
    float* dist = 0;
    float value;
    if (!row || !column || !distance)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    vizion_first_peak(dist, width, height, row, column, &value);
    *distance = (double)value;
    free(mask);
    free(dist);
    return 0;
}

/* 中線上距離最小的點。一樣細時留掃描順序最先的那一點。 */
int vizion_thickness_neck(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, int* row, int* column, double* distance)
{
    uint8_t* mask = 0;
    float* dist = 0;
    uint8_t* ridge = 0;
    float value;
    int code = -1;
    if (!row || !column || !distance)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    ridge = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!ridge)
        goto done;
    vizion_ridge_mask(dist, width, height, ridge);
    if (vizion_first_neck(dist, ridge, width, height, row, column, &value) != 0)
        goto done;
    *distance = (double)value;
    code = 0;
done:
    free(mask);
    free(dist);
    free(ridge);
    return code;
}

/* 只平均中線上的距離，累加用 float32 以對上 numpy。 */
int vizion_thickness_mean(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, double* mean)
{
    uint8_t* mask = 0;
    float* dist = 0;
    uint8_t* ridge = 0;
    int index;
    int pixels;
    int total = 0;
    float sum = 0.0f;
    int code = -1;
    if (!mean)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    pixels = width * height;
    ridge = (uint8_t*)malloc((size_t)pixels);
    if (!ridge)
        goto done;
    vizion_ridge_mask(dist, width, height, ridge);
    for (index = 0; index < pixels; index++) {
        if (!ridge[index])
            continue;
        sum += dist[index];
        total++;
    }
    if (total <= 0)
        goto done;
    *mean = (double)(sum / (float)total);
    code = 0;
done:
    free(mask);
    free(dist);
    free(ridge);
    return code;
}

/* 最細處距離除以最厚處距離。最厚為 0 時回傳 0。 */
int vizion_neck_ratio(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, double* ratio)
{
    uint8_t* mask = 0;
    float* dist = 0;
    uint8_t* ridge = 0;
    int peak_row;
    int peak_col;
    int neck_row;
    int neck_col;
    float peak;
    float neck;
    int code = -1;
    if (!ratio)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    ridge = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!ridge)
        goto done;
    vizion_ridge_mask(dist, width, height, ridge);
    vizion_first_peak(dist, width, height, &peak_row, &peak_col, &peak);
    if (vizion_first_neck(dist, ridge, width, height, &neck_row, &neck_col, &neck) != 0)
        goto done;
    *ratio = peak != 0.0f ? (double)(neck / peak) : 0.0;
    code = 0;
done:
    free(mask);
    free(dist);
    free(ridge);
    return code;
}

/* 前景距離總和，累加用 float32。 */
int vizion_thickness_sum(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, double* sum)
{
    uint8_t* mask = 0;
    float* dist = 0;
    int index;
    int pixels;
    float total = 0.0f;
    if (!sum)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    pixels = width * height;
    for (index = 0; index < pixels; index++) {
        if (dist[index] > 0.0f)
            total += dist[index];
    }
    *sum = (double)total;
    free(mask);
    free(dist);
    return 0;
}

/* 留下距離落在上下限之間的像素。上下限含在內，寫反了會對調。 */
int vizion_band_thickness(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double low, double high, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    float* dist = 0;
    uint8_t* band = 0;
    int index;
    int pixels;
    double floor_value;
    double ceiling;
    int code = -1;
    if (!written || !vizion_finite_bound(low) || !vizion_finite_bound(high))
        return -1;
    if (capacity < 0)
        return -1;
    if (vizion_prepare(rows, columns, lengths, count, width, height, metric, &mask, &dist) != 0)
        return -1;
    floor_value = low <= high ? low : high;
    ceiling = low <= high ? high : low;
    pixels = width * height;
    band = (uint8_t*)malloc((size_t)pixels);
    if (!band)
        goto done;
    for (index = 0; index < pixels; index++) {
        double value = (double)dist[index];
        band[index] = (value >= floor_value && value <= ceiling) ? 255 : 0;
    }
    code = vizion_copy_runs(band, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(mask);
    free(dist);
    free(band);
    return code;
}

/* 自測厚度影像、最遠點、細腰、距離帶與空區域。 */
int vizion_region_thick_selftest(void)
{
    int rows[5] = {2, 3, 4, 5, 6};
    int cols[5] = {2, 2, 2, 2, 2};
    int lens[5] = {5, 5, 5, 5, 5};
    uint8_t image[8 * 8];
    int row;
    int column;
    double distance;
    double mean;
    double ratio;
    double sum;
    int out_rows[32];
    int out_cols[32];
    int out_lens[32];
    int written;
    int full_rows[4] = {0, 1, 2, 3};
    int full_cols[4] = {0, 0, 0, 0};
    int full_lens[4] = {4, 4, 4, 4};
    if (vizion_thickness_image(rows, cols, lens, 5, 8, 8, 0, image) != 0)
        return 1;
    if (image[4 * 8 + 4] != 3 || image[2 * 8 + 2] != 1 || image[0] != 0)
        return 2;
    if (vizion_thickness_peak(rows, cols, lens, 5, 8, 8, 0, &row, &column, &distance) != 0 || row != 4 || column != 4 || distance != 3.0)
        return 3;
    if (vizion_thickness_neck(rows, cols, lens, 5, 8, 8, 0, &row, &column, &distance) != 0 || distance != 3.0)
        return 4;
    if (vizion_thickness_mean(rows, cols, lens, 5, 8, 8, 0, &mean) != 0 || mean != 3.0)
        return 5;
    if (vizion_neck_ratio(rows, cols, lens, 5, 8, 8, 0, &ratio) != 0 || ratio != 1.0)
        return 6;
    if (vizion_thickness_sum(rows, cols, lens, 5, 8, 8, 0, &sum) != 0 || sum != 35.0)
        return 7;
    if (vizion_band_thickness(rows, cols, lens, 5, 8, 8, 3.0, 3.0, 0, out_rows, out_cols, out_lens, 32, &written) != 0 || written != 1)
        return 8;
    if (out_rows[0] != 4 || out_cols[0] != 4 || out_lens[0] != 1)
        return 9;
    if (vizion_thickness_image(0, 0, 0, 0, 8, 8, 0, image) == 0)
        return 10;
    if (vizion_thickness_peak(rows, cols, lens, 5, 8, 8, 3, &row, &column, &distance) == 0)
        return 11;
    if (vizion_thickness_image(full_rows, full_cols, full_lens, 4, 4, 4, 0, image) != 0 || image[0] != 255)
        return 12;
    if (vizion_band_thickness(rows, cols, lens, 5, 8, 8, 5.0, 2.0, 0, out_rows, out_cols, out_lens, 32, &written) != 0 || written < 1)
        return 13;
    return 0;
}
