#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 物件方向、側邊與空隙。距離與掃描走純量，避免浮點次序漂移。 */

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

static void vizion_toward(const uint8_t* other, int width, int height, int metric, float* dist)
{
    int pixels = width * height;
    int index;
    for (index = 0; index < pixels; index++)
        dist[index] = other[index] ? 0.0f : FLT_MAX;
    vizion_run_dt(dist, width, height, metric);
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

static int vizion_prepare_masks(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, uint8_t** left, uint8_t** right)
{
    int pixels;
    if (!vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    *left = (uint8_t*)malloc((size_t)pixels);
    *right = (uint8_t*)malloc((size_t)pixels);
    if (!*left || !*right) {
        free(*left);
        free(*right);
        *left = 0;
        *right = 0;
        return -1;
    }
    vizion_fill_mask(*left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(*right, width, height, rows2, columns2, lengths2, count2);
    if (vizion_mask_area(*left, pixels) == 0 || vizion_mask_area(*right, pixels) == 0) {
        free(*left);
        free(*right);
        *left = 0;
        *right = 0;
        return -1;
    }
    return 0;
}

static double vizion_bearing(double drow, double dcol)
{
    double deg;
    if (fabs(drow) < 1.0e-9 && fabs(dcol) < 1.0e-9)
        return 0.0;
    deg = atan2(drow, dcol) * (180.0 / 3.14159265358979323846);
    if (deg < 0.0)
        deg += 360.0;
    return deg;
}

static int vizion_gap_build(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    uint8_t** gap, double* separation)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    float* dist = 0;
    float* back = 0;
    int pixels;
    int index;
    double nearest = DBL_MAX;
    if (!vizion_metric_ok(metric))
        return -1;
    if (vizion_prepare_masks(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, &left, &right) != 0)
        return -1;
    pixels = width * height;
    dist = (float*)malloc((size_t)pixels * sizeof(float));
    back = (float*)malloc((size_t)pixels * sizeof(float));
    *gap = (uint8_t*)malloc((size_t)pixels);
    if (!dist || !back || !*gap) {
        free(left);
        free(right);
        free(dist);
        free(back);
        free(*gap);
        *gap = 0;
        return -1;
    }
    vizion_toward(right, width, height, metric, dist);
    vizion_toward(left, width, height, metric, back);
    for (index = 0; index < pixels; index++) {
        if (left[index] && (double)dist[index] < nearest)
            nearest = dist[index];
    }
    if (nearest == DBL_MAX) {
        free(left);
        free(right);
        free(dist);
        free(back);
        free(*gap);
        *gap = 0;
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        int open = !left[index] && !right[index];
        (*gap)[index] = (open && (double)back[index] + (double)dist[index] <= nearest + 1.0e-6) ? 255 : 0;
    }
    *separation = nearest;
    free(left);
    free(right);
    free(dist);
    free(back);
    return 0;
}

/* 物件中心相對參考中心的方位角。0 度朝右，順時針往下。 */
int vizion_region_angle(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, double* angle)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    double row1;
    double col1;
    double row2;
    double col2;
    int code = -1;
    if (!angle)
        return -1;
    if (vizion_prepare_masks(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, &left, &right) != 0)
        return -1;
    if (vizion_center_of(left, width, height, &row1, &col1) == 0 && vizion_center_of(right, width, height, &row2, &col2) == 0) {
        *angle = vizion_bearing(row1 - row2, col1 - col2);
        code = 0;
    }
    free(left);
    free(right);
    return code;
}

/* 用中心比較物件是否落在參考的指定一側。對齊的不算。 */
int vizion_select_side(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int side, int* keep)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    double row1;
    double col1;
    double row2;
    double col2;
    int code = -1;
    if (!keep || side < 0 || side > 3)
        return -1;
    if (vizion_prepare_masks(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, &left, &right) != 0)
        return -1;
    if (vizion_center_of(left, width, height, &row1, &col1) == 0 && vizion_center_of(right, width, height, &row2, &col2) == 0) {
        if (side == 0)
            *keep = col1 > col2;
        else if (side == 1)
            *keep = col1 < col2;
        else if (side == 2)
            *keep = row1 > row2;
        else
            *keep = row1 < row2;
        code = 0;
    }
    free(left);
    free(right);
    return code;
}

/* 留下兩邊都不在、而且到兩邊距離加起來等於分隔距離的像素。 */
int vizion_gap_region(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* gap = 0;
    double separation;
    int code;
    if (!written)
        return -1;
    if (vizion_gap_build(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &gap, &separation) != 0)
        return -1;
    code = vizion_copy_runs(gap, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(gap);
    return code;
}

/* 空隙的像素數。碰到或重疊是 0。 */
int vizion_gap_area(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* area)
{
    uint8_t* gap = 0;
    double separation;
    if (!area)
        return -1;
    if (vizion_gap_build(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &gap, &separation) != 0)
        return -1;
    *area = (double)vizion_mask_area(gap, width * height);
    free(gap);
    return 0;
}

/* 最近距離減 1。碰到或重疊是 0。 */
int vizion_gap_width(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* width_out)
{
    uint8_t* gap = 0;
    double separation;
    if (!width_out)
        return -1;
    if (vizion_gap_build(rows1, columns1, lengths1, count1, rows2, columns2, lengths2, count2, width, height, metric, &gap, &separation) != 0)
        return -1;
    *width_out = separation > 1.0 ? separation - 1.0 : 0.0;
    free(gap);
    return 0;
}

/* 自測方位角、側邊與空隙。 */
int vizion_region_side_selftest(void)
{
    int ref_rows[10] = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    int ref_cols[10] = {30, 30, 30, 30, 30, 30, 30, 30, 30, 30};
    int ref_lens[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int right_rows[10] = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    int right_cols[10] = {50, 50, 50, 50, 50, 50, 50, 50, 50, 50};
    int right_lens[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int left_rows[10] = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
    int left_cols[10] = {22, 22, 22, 22, 22, 22, 22, 22, 22, 22};
    int left_lens[10] = {5, 5, 5, 5, 5, 5, 5, 5, 5, 5};
    int below_rows[5] = {48, 49, 50, 51, 52};
    int below_cols[5] = {30, 30, 30, 30, 30};
    int below_lens[5] = {10, 10, 10, 10, 10};
    int above_rows[5] = {14, 15, 16, 17, 18};
    int above_cols[5] = {30, 30, 30, 30, 30};
    int above_lens[5] = {10, 10, 10, 10, 10};
    int touch_rows[4] = {5, 6, 7, 8};
    int touch_cols[4] = {2, 2, 2, 2};
    int touch_lens[4] = {4, 4, 4, 4};
    int touch2_cols[4] = {6, 6, 6, 6};
    int point_row = 1;
    int point_col = 1;
    int point_len = 1;
    int point2_row = 4;
    int point2_col = 5;
    double angle;
    double area;
    double width;
    int keep;
    int out_rows[16];
    int out_cols[16];
    int out_lens[16];
    int written;
    if (vizion_region_angle(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, &angle) != 0 || angle != 0.0)
        return 1;
    if (vizion_region_angle(left_rows, left_cols, left_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, &angle) != 0 || angle != 180.0)
        return 2;
    if (vizion_region_angle(below_rows, below_cols, below_lens, 5, ref_rows, ref_cols, ref_lens, 10, 80, 60, &angle) != 0 || angle != 90.0)
        return 3;
    if (vizion_region_angle(above_rows, above_cols, above_lens, 5, ref_rows, ref_cols, ref_lens, 10, 80, 60, &angle) != 0 || angle != 270.0)
        return 4;
    if (vizion_region_angle(ref_rows, ref_cols, ref_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, &angle) != 0 || angle != 0.0)
        return 5;
    if (vizion_select_side(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 0, &keep) != 0 || keep != 1)
        return 6;
    if (vizion_select_side(left_rows, left_cols, left_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 0, &keep) != 0 || keep != 0)
        return 7;
    if (vizion_select_side(above_rows, above_cols, above_lens, 5, ref_rows, ref_cols, ref_lens, 10, 80, 60, 3, &keep) != 0 || keep != 1)
        return 8;
    if (vizion_gap_area(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 1, &area) != 0 || area != 100.0)
        return 9;
    if (vizion_gap_width(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 1, &width) != 0 || width != 10.0)
        return 10;
    if (vizion_gap_region(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 1, out_rows, out_cols, out_lens, 16, &written) != 0 || written != 10)
        return 11;
    if (out_rows[0] != 30 || out_cols[0] != 40 || out_lens[0] != 10)
        return 12;
    if (vizion_gap_area(touch_rows, touch_cols, touch_lens, 4, touch_rows, touch2_cols, touch_lens, 4, 20, 20, 1, &area) != 0 || area != 0.0)
        return 13;
    if (vizion_gap_width(touch_rows, touch_cols, touch_lens, 4, touch_rows, touch2_cols, touch_lens, 4, 20, 20, 1, &width) != 0 || width != 0.0)
        return 14;
    if (vizion_gap_region(touch_rows, touch_cols, touch_lens, 4, touch_rows, touch2_cols, touch_lens, 4, 20, 20, 1, out_rows, out_cols, out_lens, 16, &written) != 0 || written != 0)
        return 15;
    if (vizion_gap_width(&point_row, &point_col, &point_len, 1, &point2_row, &point2_col, &point_len, 1, 8, 8, 2, &width) != 0)
        return 16;
    if (fabs(width - 3.996899604797363) > 1.0e-5)
        return 17;
    if (vizion_region_angle(0, 0, 0, 0, ref_rows, ref_cols, ref_lens, 10, 80, 60, &angle) == 0)
        return 18;
    if (vizion_select_side(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 4, &keep) == 0)
        return 19;
    if (vizion_gap_area(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 3, &area) == 0)
        return 20;
    if (vizion_gap_region(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 1, out_rows, out_cols, out_lens, 16, 0) == 0)
        return 21;
    if (vizion_region_angle(right_rows, right_cols, right_lens, 10, ref_rows, ref_cols, ref_lens, 10, 80, 60, 0) == 0)
        return 22;
    return 0;
}
