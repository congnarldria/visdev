#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 69–70 批：亮度重心偏移、半邊切開、內外圈灰階與最弱邊緣點。
   加權矩與 3×3 形態學走純量，對齊 Python／OpenCV 的逐點次序與預設邊界。
   x86 由 CMake 加上 -msse2 -mfpmath=sse，避免 x87 擴展精度把重心算歪。 */

enum {
    VIZION_SIDE_CENTER = 0,
    VIZION_SIDE_RIGHT = 1,
    VIZION_SIDE_LEFT = 2,
    VIZION_SIDE_BELOW = 3,
    VIZION_SIDE_ABOVE = 4
};

static int canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    return 1;
}

static int runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

static void fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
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
            mask[(size_t)row * (size_t)width + (size_t)(start + step)] = 255;
    }
}

static int mask_to_runs(
    const uint8_t* mask, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    int row;
    int written = 0;
    if (!out_count)
        return -1;
    *out_count = 0;
    if (!mask || capacity < 0)
        return -1;
    for (row = 0; row < height; row++) {
        int column = 0;
        while (column < width) {
            int start;
            while (column < width && !mask[(size_t)row * (size_t)width + (size_t)column])
                column++;
            start = column;
            while (column < width && mask[(size_t)row * (size_t)width + (size_t)column])
                column++;
            if (column > start) {
                if (written >= capacity || !out_rows || !out_columns || !out_lengths)
                    return -1;
                out_rows[written] = row;
                out_columns[written] = start;
                out_lengths[written] = column - start;
                written++;
            }
        }
    }
    *out_count = written;
    return 0;
}

static double bearing_deg(double drow, double dcol)
{
    double deg;
    if (fabs(drow) < 1e-9 && fabs(dcol) < 1e-9)
        return 0.0;
    deg = atan2(drow, dcol) * (180.0 / 3.14159265358979323846);
    if (deg < 0.0)
        deg += 360.0;
    return deg;
}

static void gray_balance(
    double drow, double dcol,
    double row1, double col1, double row2, double col2,
    double grow, double gcol,
    double* distance, double* balance, int* side)
{
    double dist = hypot(drow, dcol);
    double unit_row;
    double unit_col;
    double limits[2];
    int nlimit = 0;
    double reach;
    double value;
    *distance = dist;
    if (dist < 1e-9) {
        *balance = 1.0;
        *side = VIZION_SIDE_CENTER;
        return;
    }
    if (fabs(drow) > fabs(dcol))
        *side = drow > 0.0 ? VIZION_SIDE_BELOW : VIZION_SIDE_ABOVE;
    else if (fabs(dcol) > fabs(drow))
        *side = dcol > 0.0 ? VIZION_SIDE_RIGHT : VIZION_SIDE_LEFT;
    else
        *side = drow > 0.0 ? VIZION_SIDE_BELOW : VIZION_SIDE_ABOVE;
    unit_row = drow / dist;
    unit_col = dcol / dist;
    if (unit_row > 1e-12)
        limits[nlimit++] = (row2 - grow) / unit_row;
    else if (unit_row < -1e-12)
        limits[nlimit++] = (row1 - grow) / unit_row;
    if (unit_col > 1e-12)
        limits[nlimit++] = (col2 - gcol) / unit_col;
    else if (unit_col < -1e-12)
        limits[nlimit++] = (col1 - gcol) / unit_col;
    if (nlimit == 0)
        reach = dist;
    else if (nlimit == 1)
        reach = limits[0];
    else
        reach = limits[0] < limits[1] ? limits[0] : limits[1];
    value = reach > 1e-12 ? 1.0 - dist / reach : 0.0;
    if (value < 0.0)
        value = 0.0;
    if (value > 1.0)
        value = 1.0;
    *balance = value;
}

/* 亮度重心相對形狀中心的偏移、距離、方向、側邊與平衡。全黑當成在正中間。空物件回 1。 */
int vizion_gray_facts(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* drow, double* dcol, double* distance, double* balance, double* phi,
    int* side, double* grow, double* gcol)
{
    uint8_t* mask = 0;
    double mass = 0.0;
    double sum_r = 0.0;
    double sum_c = 0.0;
    double bright = 0.0;
    double bright_r = 0.0;
    double bright_c = 0.0;
    double geo_row = 0.0;
    double geo_col = 0.0;
    double delta_row = 0.0;
    double delta_col = 0.0;
    int row1 = height;
    int col1 = width;
    int row2 = -1;
    int col2 = -1;
    int y;
    int x;
    if (!drow || !dcol || !distance || !balance || !phi || !side || !grow || !gcol)
        return -1;
    *drow = 0.0;
    *dcol = 0.0;
    *distance = 0.0;
    *balance = 1.0;
    *phi = 0.0;
    *side = VIZION_SIDE_CENTER;
    *grow = 0.0;
    *gcol = 0.0;
    if (!gray || !canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t at = (size_t)y * (size_t)width + (size_t)x;
            double value;
            if (!mask[at])
                continue;
            mass += 1.0;
            sum_r += (double)y;
            sum_c += (double)x;
            value = (double)gray[at];
            bright += value;
            bright_r += value * (double)y;
            bright_c += value * (double)x;
            if (y < row1)
                row1 = y;
            if (y > row2)
                row2 = y;
            if (x < col1)
                col1 = x;
            if (x > col2)
                col2 = x;
        }
    }
    if (mass <= 0.0) {
        free(mask);
        return 1;
    }
    geo_row = sum_r / mass;
    geo_col = sum_c / mass;
    if (bright > 1e-9) {
        delta_row = bright_r / bright - geo_row;
        delta_col = bright_c / bright - geo_col;
    }
    *grow = geo_row;
    *gcol = geo_col;
    *drow = delta_row;
    *dcol = delta_col;
    gray_balance(
        delta_row, delta_col,
        (double)row1, (double)col1, (double)row2, (double)col2,
        geo_row, geo_col, distance, balance, side);
    *phi = bearing_deg(delta_row, delta_col);
    free(mask);
    return 0;
}

static int opposite_side(int side)
{
    if (side == VIZION_SIDE_RIGHT)
        return VIZION_SIDE_LEFT;
    if (side == VIZION_SIDE_LEFT)
        return VIZION_SIDE_RIGHT;
    if (side == VIZION_SIDE_BELOW)
        return VIZION_SIDE_ABOVE;
    if (side == VIZION_SIDE_ABOVE)
        return VIZION_SIDE_BELOW;
    return VIZION_SIDE_CENTER;
}

/* 用形狀中心切開，留下偏亮或偏暗的那一側。亮度在中間時留下整個物件。空物件回 1。 */
int vizion_gray_half(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int dark,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* mask = 0;
    uint8_t* half = 0;
    double drow, dcol, distance, balance, phi, grow, gcol;
    int side = 0;
    int code;
    int y;
    int x;
    if (!out_count)
        return -1;
    *out_count = 0;
    if (dark != 0 && dark != 1)
        return -1;
    code = vizion_gray_facts(
        gray, rows, columns, lengths, count, width, height,
        &drow, &dcol, &distance, &balance, &phi, &side, &grow, &gcol);
    if (code != 0)
        return code;
    if (dark)
        side = opposite_side(side);
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    half = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask || !half) {
        free(mask);
        free(half);
        return -1;
    }
    fill_mask(mask, width, height, rows, columns, lengths, count);
    if (side == VIZION_SIDE_CENTER) {
        memcpy(half, mask, (size_t)width * (size_t)height);
    } else {
        for (y = 0; y < height; y++) {
            for (x = 0; x < width; x++) {
                size_t at = (size_t)y * (size_t)width + (size_t)x;
                int keep = 0;
                if (!mask[at])
                    continue;
                if (side == VIZION_SIDE_RIGHT)
                    keep = (double)x > gcol;
                else if (side == VIZION_SIDE_LEFT)
                    keep = (double)x < gcol;
                else if (side == VIZION_SIDE_BELOW)
                    keep = (double)y > grow;
                else
                    keep = (double)y < grow;
                if (keep)
                    half[at] = 255;
            }
        }
    }
    code = mask_to_runs(half, width, height, out_rows, out_columns, out_lengths, capacity, out_count);
    free(mask);
    free(half);
    return code;
}

/* 3×3 侵蝕。圖外略過，對齊 OpenCV 預設把圖外當前景。逐點純量，不開 SIMD。 */
static int sample_erode(const uint8_t* mask, int width, int height, int y, int x)
{
    int dy;
    int dx;
    for (dy = -1; dy <= 1; dy++) {
        for (dx = -1; dx <= 1; dx++) {
            int ny = y + dy;
            int nx = x + dx;
            if ((unsigned)ny >= (unsigned)height || (unsigned)nx >= (unsigned)width)
                continue;
            if (!mask[(size_t)ny * (size_t)width + (size_t)nx])
                return 0;
        }
    }
    return 255;
}

/* 3×3 膨脹。圖外略過，對齊 OpenCV 預設把圖外當背景。逐點純量，不開 SIMD。 */
static int sample_dilate(const uint8_t* mask, int width, int height, int y, int x)
{
    int dy;
    int dx;
    for (dy = -1; dy <= 1; dy++) {
        for (dx = -1; dx <= 1; dx++) {
            int ny = y + dy;
            int nx = x + dx;
            if ((unsigned)ny >= (unsigned)height || (unsigned)nx >= (unsigned)width)
                continue;
            if (mask[(size_t)ny * (size_t)width + (size_t)nx])
                return 255;
        }
    }
    return 0;
}

enum {
    VIZION_SPOT_ABOVE = 0,
    VIZION_SPOT_BELOW = 1,
    VIZION_SPOT_LEFT = 2,
    VIZION_SPOT_RIGHT = 3
};

/* 內圈是物件最外一像素，外圈是貼在外面的一像素。對齊 OpenCV 3×3 預設邊界。 */
static int edge_prepare(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    uint8_t** mask_out, uint8_t* inner, uint8_t* outer,
    double* inner_mean, double* outer_mean)
{
    uint8_t* mask = 0;
    double inner_sum = 0.0;
    double outer_sum = 0.0;
    double object_sum = 0.0;
    int inner_n = 0;
    int outer_n = 0;
    int object_n = 0;
    int y;
    int x;
    if (mask_out)
        *mask_out = 0;
    if (!gray || !canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    if (inner)
        memset(inner, 0, (size_t)width * (size_t)height);
    if (outer)
        memset(outer, 0, (size_t)width * (size_t)height);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t at = (size_t)y * (size_t)width + (size_t)x;
            int eroded;
            int dilated;
            if (mask[at]) {
                object_sum += (double)gray[at];
                object_n++;
            }
            eroded = sample_erode(mask, width, height, y, x);
            dilated = sample_dilate(mask, width, height, y, x);
            if (mask[at] && eroded == 0) {
                inner_sum += (double)gray[at];
                inner_n++;
                if (inner)
                    inner[at] = 255;
            }
            if (!mask[at] && dilated != 0) {
                outer_sum += (double)gray[at];
                outer_n++;
                if (outer)
                    outer[at] = 255;
            }
        }
    }
    if (object_n == 0) {
        free(mask);
        return 1;
    }
    if (outer_n == 0) {
        free(mask);
        return 2;
    }
    if (inner_mean)
        *inner_mean = inner_n > 0 ? inner_sum / (double)inner_n : object_sum / (double)object_n;
    if (outer_mean)
        *outer_mean = outer_sum / (double)outer_n;
    if (mask_out)
        *mask_out = mask;
    else
        free(mask);
    return 0;
}

/* 內圈平均與外圈平均。空物件回 1。貼滿影像沒有外圈回 2。 */
int vizion_edge_means(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* inner_mean, double* outer_mean)
{
    if (!inner_mean || !outer_mean)
        return -1;
    *inner_mean = 0.0;
    *outer_mean = 0.0;
    return edge_prepare(
        gray, rows, columns, lengths, count, width, height,
        0, 0, 0, inner_mean, outer_mean);
}

/* 內圈平均減外圈平均。空物件回 1。貼滿影像沒有外圈回 2。 */
int vizion_edge_contrast(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* contrast)
{
    double inner_mean = 0.0;
    double outer_mean = 0.0;
    int code;
    if (!contrast)
        return -1;
    *contrast = 0.0;
    code = vizion_edge_means(gray, rows, columns, lengths, count, width, height, &inner_mean, &outer_mean);
    if (code != 0)
        return code;
    *contrast = inner_mean - outer_mean;
    return 0;
}

/* 內外圈灰階差的絕對值。 */
int vizion_edge_abs(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* contrast)
{
    double value = 0.0;
    int code = vizion_edge_contrast(gray, rows, columns, lengths, count, width, height, &value);
    if (!contrast)
        return -1;
    *contrast = 0.0;
    if (code != 0)
        return code;
    *contrast = fabs(value);
    return 0;
}

/* 取出內圈或外圈行程。which 0 內圈、1 外圈。空物件回 1。貼滿影像回 2。 */
int vizion_edge_ring(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int which,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* inner = 0;
    uint8_t* outer = 0;
    const uint8_t* ring;
    int code;
    if (!out_count)
        return -1;
    *out_count = 0;
    if ((which != 0 && which != 1) || !canvas_ok(width, height))
        return -1;
    inner = (uint8_t*)malloc((size_t)width * (size_t)height);
    outer = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!inner || !outer) {
        free(inner);
        free(outer);
        return -1;
    }
    code = edge_prepare(
        gray, rows, columns, lengths, count, width, height,
        0, inner, outer, 0, 0);
    if (code != 0) {
        free(inner);
        free(outer);
        return code;
    }
    ring = which == 0 ? inner : outer;
    code = mask_to_runs(ring, width, height, out_rows, out_columns, out_lengths, capacity, out_count);
    free(inner);
    free(outer);
    return code;
}

/* 最弱內圈點：四鄰外側取絕對差最小者，同分先上、下、左、右；點的同分取列小再行小。 */
int vizion_edge_spot(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* signed_diff, double* floor, double* row, double* column, int* side)
{
    uint8_t* mask = 0;
    uint8_t* inner = 0;
    static const int step_r[4] = { -1, 1, 0, 0 };
    static const int step_c[4] = { 0, 0, -1, 1 };
    double best_floor = 0.0;
    double best_signed = 0.0;
    int best_row = 0;
    int best_col = 0;
    int best_side = 0;
    int found = 0;
    int y;
    int x;
    int code;
    if (!signed_diff || !floor || !row || !column || !side)
        return -1;
    *signed_diff = 0.0;
    *floor = 0.0;
    *row = 0.0;
    *column = 0.0;
    *side = VIZION_SPOT_ABOVE;
    if (!canvas_ok(width, height))
        return -1;
    inner = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!inner)
        return -1;
    code = edge_prepare(
        gray, rows, columns, lengths, count, width, height,
        &mask, inner, 0, 0, 0);
    if (code != 0) {
        free(inner);
        return code;
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t at = (size_t)y * (size_t)width + (size_t)x;
            double local_signed = 0.0;
            double local_floor = 0.0;
            int local_side = 0;
            int have = 0;
            int dir;
            if (!inner[at])
                continue;
            for (dir = 0; dir < 4; dir++) {
                int ny = y + step_r[dir];
                int nx = x + step_c[dir];
                double signed_one;
                double abs_one;
                if ((unsigned)ny >= (unsigned)height || (unsigned)nx >= (unsigned)width)
                    continue;
                if (mask[(size_t)ny * (size_t)width + (size_t)nx])
                    continue;
                signed_one = (double)gray[at] - (double)gray[(size_t)ny * (size_t)width + (size_t)nx];
                abs_one = fabs(signed_one);
                if (!have || abs_one < local_floor) {
                    local_signed = signed_one;
                    local_floor = abs_one;
                    local_side = dir;
                    have = 1;
                }
            }
            if (!have)
                continue;
            if (!found || local_floor < best_floor) {
                best_floor = local_floor;
                best_signed = local_signed;
                best_row = y;
                best_col = x;
                best_side = local_side;
                found = 1;
            }
        }
    }
    free(mask);
    free(inner);
    if (!found)
        return 2;
    *signed_diff = best_signed;
    *floor = best_floor;
    *row = (double)best_row;
    *column = (double)best_col;
    *side = best_side;
    return 0;
}

int vizion_feature_gray_selftest(void)
{
    uint8_t gray[80 * 60];
    int right_r[20];
    int right_c[20];
    int right_l[20];
    int flat_r[10];
    int flat_c[10];
    int flat_l[10];
    int top_r[20];
    int top_c[20];
    int top_l[20];
    int sharp_r[20];
    int sharp_c[20];
    int sharp_l[20];
    int full_r[8];
    int full_c[8];
    int full_l[8];
    int half_r[64];
    int half_c[64];
    int half_l[64];
    int half_n = 0;
    int y;
    int n;
    double drow, dcol, distance, balance, phi, grow, gcol, contrast;
    int side;
    memset(gray, 0, sizeof(gray));
    for (y = 10; y <= 29; y++) {
        int x;
        for (x = 10; x <= 19; x++)
            gray[y * 80 + x] = 50;
        for (x = 20; x <= 29; x++)
            gray[y * 80 + x] = 200;
        for (x = 40; x <= 59; x++)
            gray[y * 80 + x] = 100;
    }
    for (y = 40; y <= 49; y++) {
        int x;
        for (x = 40; x <= 59; x++)
            gray[y * 80 + x] = 200;
    }
    for (y = 50; y <= 59; y++) {
        int x;
        for (x = 40; x <= 59; x++)
            gray[y * 80 + x] = 50;
    }
    for (n = 0; n < 20; n++) {
        right_r[n] = 10 + n;
        right_c[n] = 10;
        right_l[n] = 20;
        top_r[n] = 40 + n;
        top_c[n] = 40;
        top_l[n] = 20;
        sharp_r[n] = 10 + n;
        sharp_c[n] = 10;
        sharp_l[n] = 20;
    }
    for (n = 0; n < 10; n++) {
        flat_r[n] = 10 + n;
        flat_c[n] = 40;
        flat_l[n] = 20;
    }
    if (vizion_gray_facts(gray, right_r, right_c, right_l, 20, 80, 60, &drow, &dcol, &distance, &balance, &phi, &side, &grow, &gcol) != 0)
        return 1;
    if (fabs(drow) > 1e-12 || fabs(dcol - 3.0) > 1e-12 || fabs(distance - 3.0) > 1e-12)
        return 2;
    if (side != VIZION_SIDE_RIGHT || fabs(phi) > 1e-12)
        return 3;
    if (fabs(balance - (1.0 - 3.0 / 9.5)) > 1e-12)
        return 4;
    if (vizion_gray_facts(gray, flat_r, flat_c, flat_l, 10, 80, 60, &drow, &dcol, &distance, &balance, &phi, &side, &grow, &gcol) != 0)
        return 5;
    if (distance != 0.0 || side != VIZION_SIDE_CENTER || balance != 1.0 || phi != 0.0)
        return 6;
    if (vizion_gray_facts(gray, top_r, top_c, top_l, 20, 80, 60, &drow, &dcol, &distance, &balance, &phi, &side, &grow, &gcol) != 0)
        return 7;
    if (fabs(drow + 3.0) > 1e-12 || fabs(dcol) > 1e-12 || side != VIZION_SIDE_ABOVE || fabs(phi - 270.0) > 1e-12)
        return 8;
    if (vizion_gray_half(gray, right_r, right_c, right_l, 20, 80, 60, 0, half_r, half_c, half_l, 64, &half_n) != 0)
        return 9;
    if (half_n != 20 || half_c[0] != 20 || half_l[0] != 10)
        return 10;
    if (vizion_gray_half(gray, right_r, right_c, right_l, 20, 80, 60, 1, half_r, half_c, half_l, 64, &half_n) != 0)
        return 11;
    if (half_n != 20 || half_c[0] != 10 || half_l[0] != 10)
        return 12;
    memset(gray, 0, sizeof(gray));
    for (y = 10; y <= 29; y++) {
        int x;
        for (x = 10; x <= 29; x++)
            gray[y * 80 + x] = 200;
    }
    if (vizion_edge_contrast(gray, sharp_r, sharp_c, sharp_l, 20, 80, 60, &contrast) != 0 || fabs(contrast - 200.0) > 1e-12)
        return 13;
    if (vizion_edge_abs(gray, sharp_r, sharp_c, sharp_l, 20, 80, 60, &contrast) != 0 || fabs(contrast - 200.0) > 1e-12)
        return 14;
    if (vizion_gray_facts(gray, 0, 0, 0, 0, 80, 60, &drow, &dcol, &distance, &balance, &phi, &side, &grow, &gcol) != 1)
        return 15;
    for (n = 0; n < 8; n++) {
        full_r[n] = n;
        full_c[n] = 0;
        full_l[n] = 8;
    }
    if (vizion_edge_contrast(gray, full_r, full_c, full_l, 8, 8, 8, &contrast) != 2)
        return 16;
    memset(gray, 0, 64);
    if (vizion_gray_facts(gray, full_r, full_c, full_l, 8, 8, 8, &drow, &dcol, &distance, &balance, &phi, &side, &grow, &gcol) != 0)
        return 17;
    if (drow != 0.0 || dcol != 0.0 || side != VIZION_SIDE_CENTER)
        return 18;
    {
        double inner_mean = 0.0;
        double outer_mean = 0.0;
        double signed_diff = 0.0;
        double floor = 0.0;
        double spot_row = 0.0;
        double spot_col = 0.0;
        int spot_side = 0;
        int ring_n = 0;
        int ring_r[128];
        int ring_c[128];
        int ring_l[128];
        int gap_r[20];
        int gap_c[20];
        int gap_l[20];
        memset(gray, 0, sizeof(gray));
        for (y = 10; y <= 29; y++) {
            int x;
            for (x = 10; x <= 29; x++)
                gray[y * 80 + x] = 200;
        }
        if (vizion_edge_means(gray, sharp_r, sharp_c, sharp_l, 20, 80, 60, &inner_mean, &outer_mean) != 0)
            return 19;
        if (fabs(inner_mean - 200.0) > 1e-12 || fabs(outer_mean) > 1e-12)
            return 20;
        if (vizion_edge_ring(gray, sharp_r, sharp_c, sharp_l, 20, 80, 60, 0, ring_r, ring_c, ring_l, 128, &ring_n) != 0)
            return 21;
        if (ring_n != 38)
            return 22;
        if (vizion_edge_ring(gray, sharp_r, sharp_c, sharp_l, 20, 80, 60, 1, ring_r, ring_c, ring_l, 128, &ring_n) != 0)
            return 23;
        if (ring_n != 42)
            return 24;
        memset(gray, 0, sizeof(gray));
        for (y = 15; y <= 34; y++) {
            int x;
            for (x = 15; x <= 34; x++)
                gray[y * 80 + x] = 200;
        }
        for (y = 20; y <= 24; y++)
            gray[y * 80 + 35] = 210;
        for (n = 0; n < 20; n++) {
            gap_r[n] = 15 + n;
            gap_c[n] = 15;
            gap_l[n] = 20;
        }
        if (vizion_edge_spot(gray, gap_r, gap_c, gap_l, 20, 80, 60, &signed_diff, &floor, &spot_row, &spot_col, &spot_side) != 0)
            return 25;
        if (fabs(signed_diff + 10.0) > 1e-12 || fabs(floor - 10.0) > 1e-12)
            return 26;
        if (fabs(spot_row - 20.0) > 1e-12 || fabs(spot_col - 34.0) > 1e-12 || spot_side != VIZION_SPOT_RIGHT)
            return 27;
        if (vizion_edge_spot(gray, full_r, full_c, full_l, 8, 8, 8, &signed_diff, &floor, &spot_row, &spot_col, &spot_side) != 2)
            return 28;
        if (vizion_edge_means(gray, 0, 0, 0, 0, 80, 60, &inner_mean, &outer_mean) != 1)
            return 29;
    }
    return 0;
}
