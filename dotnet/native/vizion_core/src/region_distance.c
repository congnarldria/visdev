#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 物件距離、最近點、中心與朝向邊。距離與掃描走純量，避免浮點次序漂移。 */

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
    int need = 0;
    int code = vizion_threshold_runs(mask, width, height, 1, 255, 0, 0, 0, 0, &need);
    if (code != 0)
        return code;
    if (!rows || !columns || !lengths) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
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

static void vizion_run_dt(float* dist, int width, int height, int metric)
{
    if (metric == 0)
        vizion_dt_chess(dist, width, height);
    else if (metric == 1)
        vizion_dt_city(dist, width, height);
    else
        vizion_dt_euclid5(dist, width, height);
}

static int vizion_toward(const uint8_t* other, int width, int height, int metric, float* dist)
{
    int pixels = width * height;
    int index;
    for (index = 0; index < pixels; index++)
        dist[index] = other[index] ? 0.0f : FLT_MAX;
    vizion_run_dt(dist, width, height, metric);
    return 0;
}

static int vizion_prepare_pair(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    uint8_t** left, uint8_t** right, float** dist)
{
    int pixels;
    if (!vizion_canvas_ok(width, height) || !vizion_metric_ok(metric)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    *left = (uint8_t*)malloc((size_t)pixels);
    *right = (uint8_t*)malloc((size_t)pixels);
    *dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!*left || !*right || !*dist) {
        free(*left);
        free(*right);
        free(*dist);
        *left = 0;
        *right = 0;
        *dist = 0;
        return -1;
    }
    vizion_fill_mask(*left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(*right, width, height, rows2, columns2, lengths2, count2);
    if (vizion_mask_area(*left, pixels) == 0 || vizion_mask_area(*right, pixels) == 0) {
        free(*left);
        free(*right);
        free(*dist);
        *left = 0;
        *right = 0;
        *dist = 0;
        return -1;
    }
    vizion_toward(*right, width, height, metric, *dist);
    return 0;
}

static void vizion_pick_on(const float* dist, const uint8_t* mask, int width, int height, int far, int* row, int* column, double* distance)
{
    int pixels = width * height;
    int index;
    int best = -1;
    for (index = 0; index < pixels; index++) {
        if (!mask[index])
            continue;
        if (best < 0)
            best = index;
        else if (far) {
            if (dist[index] > dist[best])
                best = index;
        } else if (dist[index] < dist[best])
            best = index;
    }
    *row = best / width;
    *column = best % width;
    *distance = dist[best];
}

static int vizion_nearest_on(const uint8_t* other, int width, int height, int metric, int row, int column, int* hit_row, int* hit_column)
{
    float* dist;
    int pixels = width * height;
    int index;
    double unused;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return -1;
    dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!dist)
        return -1;
    for (index = 0; index < pixels; index++)
        dist[index] = FLT_MAX;
    dist[(size_t)row * (size_t)width + column] = 0.0f;
    vizion_run_dt(dist, width, height, metric);
    vizion_pick_on(dist, other, width, height, 0, hit_row, hit_column, &unused);
    free(dist);
    return 0;
}

static int vizion_center_of(const uint8_t* mask, int width, int height, double* row, double* column)
{
    int pixels = width * height;
    int index;
    double sum_row = 0.0;
    double sum_col = 0.0;
    int area = 0;
    for (index = 0; index < pixels; index++) {
        if (!mask[index])
            continue;
        sum_row += index / width;
        sum_col += index % width;
        area++;
    }
    if (area == 0)
        return -1;
    *row = sum_row / area;
    *column = sum_col / area;
    return 0;
}

static double vizion_center_delta(int metric, double drow, double dcol)
{
    if (metric == 0)
        return fabs(drow) > fabs(dcol) ? fabs(drow) : fabs(dcol);
    if (metric == 1)
        return fabs(drow) + fabs(dcol);
    return hypot(drow, dcol);
}

/* 第一組到第二組的最近距離。重疊是 0。 */
int vizion_distance_objects(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* distance)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    float* dist = 0;
    int row;
    int column;
    if (!distance)
        return -1;
    if (vizion_prepare_pair(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &left, &right, &dist) != 0)
        return -1;
    vizion_pick_on(dist, left, width, height, 0, &row, &column, distance);
    free(left);
    free(right);
    free(dist);
    return 0;
}

/* 第一組裡離第二組最遠的距離。 */
int vizion_distance_objects_far(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* distance)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    float* dist = 0;
    int row;
    int column;
    if (!distance)
        return -1;
    if (vizion_prepare_pair(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &left, &right, &dist) != 0)
        return -1;
    vizion_pick_on(dist, left, width, height, 1, &row, &column, distance);
    free(left);
    free(right);
    free(dist);
    return 0;
}

/* 兩組最接近的像素。一樣近時留列最小、再來行最小。 */
int vizion_nearest_object_point(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* row1, int* column1, int* row2, int* column2, double* distance)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    float* dist = 0;
    int code = -1;
    if (!row1 || !column1 || !row2 || !column2 || !distance)
        return -1;
    if (vizion_prepare_pair(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &left, &right, &dist) != 0)
        return -1;
    vizion_pick_on(dist, left, width, height, 0, row1, column1, distance);
    if (vizion_nearest_on(right, width, height, metric, *row1, *column1, row2, column2) == 0)
        code = 0;
    free(left);
    free(right);
    free(dist);
    return code;
}

/* 第一組裡離第二組最遠的像素，並回報第二組上最近的點。 */
int vizion_farthest_object_point(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* row1, int* column1, int* row2, int* column2, double* distance)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    float* dist = 0;
    int code = -1;
    if (!row1 || !column1 || !row2 || !column2 || !distance)
        return -1;
    if (vizion_prepare_pair(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &left, &right, &dist) != 0)
        return -1;
    vizion_pick_on(dist, left, width, height, 1, row1, column1, distance);
    if (vizion_nearest_on(right, width, height, metric, *row1, *column1, row2, column2) == 0)
        code = 0;
    free(left);
    free(right);
    free(dist);
    return code;
}

/* 第二組中心減第一組中心。中心是像素座標的平均。 */
int vizion_centroid_offset(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, double* row, double* column)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    int pixels;
    double row1;
    double col1;
    double row2;
    double col2;
    int code = -1;
    if (!row || !column || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    if (!left || !right)
        goto done;
    vizion_fill_mask(left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(right, width, height, rows2, columns2, lengths2, count2);
    if (vizion_center_of(left, width, height, &row1, &col1) != 0 || vizion_center_of(right, width, height, &row2, &col2) != 0)
        goto done;
    *row = row2 - row1;
    *column = col2 - col1;
    code = 0;
done:
    free(left);
    free(right);
    return code;
}

/* 兩個中心依指定距離的間隔。euclidean 用直角距離，不用距離轉換。 */
int vizion_centroid_distance(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* distance)
{
    double row;
    double column;
    if (!distance || !vizion_metric_ok(metric))
        return -1;
    if (vizion_centroid_offset(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, &row, &column) != 0)
        return -1;
    *distance = vizion_center_delta(metric, row, column);
    return 0;
}

/* 留下第一組裡距離等於最近距離的像素。 */
int vizion_facing_region(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    uint8_t* edge = 0;
    float* dist = 0;
    int pixels;
    int index;
    int row;
    int column;
    double limit;
    int code = -1;
    if (!written)
        return -1;
    if (vizion_prepare_pair(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &left, &right, &dist) != 0)
        return -1;
    pixels = width * height;
    edge = (uint8_t*)malloc((size_t)pixels);
    if (!edge)
        goto done;
    vizion_pick_on(dist, left, width, height, 0, &row, &column, &limit);
    for (index = 0; index < pixels; index++)
        edge[index] = (left[index] && (double)dist[index] <= limit + 1.0e-6) ? 255 : 0;
    code = vizion_copy_runs(edge, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(left);
    free(right);
    free(dist);
    free(edge);
    return code;
}

/* 自測最近距離、最遠距離、最近點、中心與朝向邊。 */
int vizion_region_distance_selftest(void)
{
    int left_rows[10] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    int left_cols[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int left_lens[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int right_rows[10] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    int right_cols[10] = {30, 30, 30, 30, 30, 30, 30, 30, 30, 30};
    int right_lens[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int touch_rows[5] = {40, 41, 42, 43, 44};
    int touch_cols[5] = {10, 10, 10, 10, 10};
    int touch_lens[5] = {5, 5, 5, 5, 5};
    int touch2_cols[5] = {15, 15, 15, 15, 15};
    int over_rows[5] = {50, 51, 52, 53, 54};
    int over_cols[5] = {40, 40, 40, 40, 40};
    int over_lens[5] = {10, 10, 10, 10, 10};
    int over2_cols[5] = {45, 45, 45, 45, 45};
    double distance;
    double row;
    double column;
    int row1;
    int column1;
    int row2;
    int column2;
    int out_rows[16];
    int out_cols[16];
    int out_lens[16];
    int written;
    if (vizion_distance_objects(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, &distance) != 0 || distance != 11.0)
        return 1;
    if (vizion_distance_objects_far(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, &distance) != 0 || distance != 20.0)
        return 2;
    if (vizion_distance_objects(touch_rows, touch_cols, touch_lens, 5, touch_rows, touch2_cols, touch_lens, 5, 80, 60, 0, &distance) != 0 || distance != 1.0)
        return 3;
    if (vizion_distance_objects(over_rows, over_cols, over_lens, 5, over_rows, over2_cols, over_lens, 5, 80, 60, 0, &distance) != 0 || distance != 0.0)
        return 4;
    if (vizion_nearest_object_point(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, &row1, &column1, &row2, &column2, &distance) != 0)
        return 5;
    if (row1 != 10 || column1 != 19 || row2 != 10 || column2 != 30 || distance != 11.0)
        return 6;
    if (vizion_farthest_object_point(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, &row1, &column1, &row2, &column2, &distance) != 0)
        return 7;
    if (row1 != 10 || column1 != 10 || distance != 20.0)
        return 8;
    if (vizion_centroid_offset(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, &row, &column) != 0 || row != 0.0 || column != 20.0)
        return 9;
    if (vizion_centroid_distance(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, &distance) != 0 || distance != 20.0)
        return 10;
    if (vizion_facing_region(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, out_rows, out_cols, out_lens, 16, &written) != 0 || written != 10)
        return 11;
    if (out_rows[0] != 10 || out_cols[0] != 19 || out_lens[0] != 1)
        return 12;
    if (vizion_distance_objects(0, 0, 0, 0, right_rows, right_cols, right_lens, 10, 80, 60, 0, &distance) == 0)
        return 13;
    if (vizion_distance_objects(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 3, &distance) == 0)
        return 14;
    if (vizion_distance_objects(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, 0) == 0)
        return 15;
    if (vizion_facing_region(left_rows, left_cols, left_lens, 10, right_rows, right_cols, right_lens, 10, 80, 60, 0, out_rows, out_cols, out_lens, 16, 0) == 0)
        return 16;
    return 0;
}
