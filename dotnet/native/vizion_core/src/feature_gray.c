#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 69–73 批：亮度重心偏移、半邊切開、內外圈灰階、最弱邊緣點、弱點、頻帶、亮暗極值、峰值、眾數、長軸與中央矩。
   加權矩、3×3 形態學、逐點掃描、長軸投影與 256 格直方圖走純量，對齊 Python／OpenCV 的逐點次序與預設邊界。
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

/* 內圈四鄰強度。同分先上、下、左、右；最弱點同分取列小再行小。weak 非空時記下強度 <= limit+1e-9 的點。 */
static int edge_spot_scan(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* signed_diff, double* floor, double* row, double* column, int* side,
    int use_limit, double limit, uint8_t* weak, int* weak_n)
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
    int weak_count = 0;
    int y;
    int x;
    int code;
    if (!canvas_ok(width, height))
        return -1;
    inner = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!inner)
        return -1;
    if (weak)
        memset(weak, 0, (size_t)width * (size_t)height);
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
            if (use_limit && local_floor <= limit + 1e-9) {
                weak_count++;
                if (weak)
                    weak[at] = 255;
            }
        }
    }
    free(mask);
    free(inner);
    if (!found)
        return 2;
    if (signed_diff)
        *signed_diff = best_signed;
    if (floor)
        *floor = best_floor;
    if (row)
        *row = (double)best_row;
    if (column)
        *column = (double)best_col;
    if (side)
        *side = best_side;
    if (weak_n)
        *weak_n = weak_count;
    return 0;
}

/* 最弱內圈點：四鄰外側取絕對差最小者，同分先上、下、左、右；點的同分取列小再行小。 */
int vizion_edge_spot(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* signed_diff, double* floor, double* row, double* column, int* side)
{
    if (!signed_diff || !floor || !row || !column || !side)
        return -1;
    *signed_diff = 0.0;
    *floor = 0.0;
    *row = 0.0;
    *column = 0.0;
    *side = VIZION_SPOT_ABOVE;
    return edge_spot_scan(
        gray, rows, columns, lengths, count, width, height,
        signed_diff, floor, row, column, side, 0, 0.0, 0, 0);
}

/* 弱點個數與最弱強度。強度 <= limit+1e-9 才算。沒有外側回 2。out_count 可空，只回個數。 */
int vizion_edge_weak(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double limit,
    double* weak_count, double* floor,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* weak = 0;
    int weak_n = 0;
    int code;
    if (!weak_count || !floor)
        return -1;
    *weak_count = 0.0;
    *floor = 0.0;
    if (out_count)
        *out_count = 0;
    if (!canvas_ok(width, height))
        return -1;
    if (out_rows && out_columns && out_lengths && out_count) {
        weak = (uint8_t*)malloc((size_t)width * (size_t)height);
        if (!weak)
            return -1;
    }
    code = edge_spot_scan(
        gray, rows, columns, lengths, count, width, height,
        0, floor, 0, 0, 0, 1, limit, weak, &weak_n);
    if (code != 0) {
        free(weak);
        return code;
    }
    *weak_count = (double)weak_n;
    if (weak) {
        code = mask_to_runs(weak, width, height, out_rows, out_columns, out_lengths, capacity, out_count);
        free(weak);
        return code;
    }
    return 0;
}

static void band_order(double* low, double* high)
{
    if (*low > *high) {
        double swap = *low;
        *low = *high;
        *high = swap;
    }
}

/* 閉區間 [low, high] 的像素數與物件面積。寫反了會對調。空物件回 1。逐點純量。 */
int vizion_band_count(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double low, double high,
    double* band_count, double* area)
{
    uint8_t* mask = 0;
    int y;
    int x;
    int hit = 0;
    int object_n = 0;
    if (!band_count || !area)
        return -1;
    *band_count = 0.0;
    *area = 0.0;
    if (!gray || !canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    band_order(&low, &high);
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
            object_n++;
            value = (double)gray[at];
            if (value >= low && value <= high)
                hit++;
        }
    }
    free(mask);
    if (object_n == 0)
        return 1;
    *band_count = (double)hit;
    *area = (double)object_n;
    return 0;
}

/* 留下閉區間內的像素行程。沒有合格像素時段數是 0。空物件回 1。 */
int vizion_band_region(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double low, double high,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* mask = 0;
    uint8_t* kept = 0;
    int y;
    int x;
    int object_n = 0;
    int code;
    if (!out_count)
        return -1;
    *out_count = 0;
    if (!gray || !canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    band_order(&low, &high);
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    kept = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !kept) {
        free(mask);
        free(kept);
        return -1;
    }
    fill_mask(mask, width, height, rows, columns, lengths, count);
    memset(kept, 0, (size_t)width * (size_t)height);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t at = (size_t)y * (size_t)width + (size_t)x;
            double value;
            if (!mask[at])
                continue;
            object_n++;
            value = (double)gray[at];
            if (value >= low && value <= high)
                kept[at] = 255;
        }
    }
    free(mask);
    if (object_n == 0) {
        free(kept);
        return 1;
    }
    code = mask_to_runs(kept, width, height, out_rows, out_columns, out_lengths, capacity, out_count);
    free(kept);
    return code;
}

/* 最亮或最暗點。bright 1 亮、0 暗。同分取列小再行小。空物件回 1。逐點純量。 */
int vizion_gray_extreme(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int bright,
    double* row, double* column, double* value)
{
    uint8_t* mask = 0;
    int y;
    int x;
    int found = 0;
    int best_row = 0;
    int best_col = 0;
    int best_value = 0;
    if (!row || !column || !value)
        return -1;
    *row = 0.0;
    *column = 0.0;
    *value = 0.0;
    if ((bright != 0 && bright != 1) || !gray || !canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t at = (size_t)y * (size_t)width + (size_t)x;
            int sample;
            if (!mask[at])
                continue;
            sample = gray[at];
            if (!found || (bright ? sample > best_value : sample < best_value)) {
                best_value = sample;
                best_row = y;
                best_col = x;
                found = 1;
            }
        }
    }
    free(mask);
    if (!found)
        return 1;
    *row = (double)best_row;
    *column = (double)best_col;
    *value = (double)best_value;
    return 0;
}

static int object_hist(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, uint8_t* mask, int* hist, int* area)
{
    double relative[256];
    int index;
    int total = 0;
    if (!gray || !mask || !hist || !area || !canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    if (vizion_gray_histo(gray, mask, 0, width, height, hist, relative) != 0)
        return -1;
    for (index = 0; index < 256; index++)
        total += hist[index];
    if (total == 0)
        return 1;
    *area = total;
    return 0;
}

static void hist_span(const int* hist, int* low, int* high)
{
    int index;
    *low = 0;
    *high = 0;
    for (index = 0; index < 256; index++) {
        if (hist[index]) {
            *low = index;
            break;
        }
    }
    for (index = 255; index >= 0; index--) {
        if (hist[index]) {
            *high = index;
            break;
        }
    }
}

static void hist_modes(const int* hist, int* mode, int* count, int* second, int* second_count)
{
    int index;
    int best = 0;
    int next = -1;
    int next_n = 0;
    for (index = 1; index < 256; index++) {
        if (hist[index] > hist[best])
            best = index;
    }
    *mode = best;
    *count = hist[best];
    for (index = 0; index < 256; index++) {
        if (index == best)
            continue;
        if (hist[index] > next_n) {
            next_n = hist[index];
            next = index;
        }
    }
    if (next_n == 0) {
        *second = best;
        *second_count = 0;
    } else {
        *second = next;
        *second_count = next_n;
    }
}

static int keep_gray(
    const uint8_t* gray, const uint8_t* mask, int width, int height, int value,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* kept;
    int y;
    int x;
    int code;
    kept = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!kept)
        return -1;
    memset(kept, 0, (size_t)width * (size_t)height);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t at = (size_t)y * (size_t)width + (size_t)x;
            if (mask[at] && gray[at] == (uint8_t)value)
                kept[at] = 255;
        }
    }
    code = mask_to_runs(kept, width, height, out_rows, out_columns, out_lengths, capacity, out_count);
    free(kept);
    return code;
}

/* 物件最小與最大灰階。空物件回 1。直方圖走既有 256 格純量統計。 */
int vizion_region_gray_span(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* low, double* high)
{
    uint8_t* mask = 0;
    int hist[256];
    int area = 0;
    int low_i = 0;
    int high_i = 0;
    int code;
    if (!low || !high)
        return -1;
    *low = 0.0;
    *high = 0.0;
    if (!canvas_ok(width, height))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    code = object_hist(gray, rows, columns, lengths, count, width, height, mask, hist, &area);
    free(mask);
    if (code != 0)
        return code;
    hist_span(hist, &low_i, &high_i);
    *low = (double)low_i;
    *high = (double)high_i;
    return 0;
}

/* 留下等於物件最大灰階的像素。一樣亮的點全部留下。空物件回 1。 */
int vizion_peak_region(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* mask = 0;
    int hist[256];
    int area = 0;
    int low_i = 0;
    int high_i = 0;
    int code;
    if (!out_count)
        return -1;
    *out_count = 0;
    if (!canvas_ok(width, height))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    code = object_hist(gray, rows, columns, lengths, count, width, height, mask, hist, &area);
    if (code != 0) {
        free(mask);
        return code;
    }
    hist_span(hist, &low_i, &high_i);
    code = keep_gray(gray, mask, width, height, high_i, out_rows, out_columns, out_lengths, capacity, out_count);
    free(mask);
    return code;
}

/* 眾數與次眾數。同分留較小灰階。只有一種時 second=mode、second_count=0。空物件回 1。 */
int vizion_gray_modes(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* mode, double* mode_count, double* second, double* second_count, double* area)
{
    uint8_t* mask = 0;
    int hist[256];
    int object_n = 0;
    int mode_i = 0;
    int count_i = 0;
    int second_i = 0;
    int second_n = 0;
    int code;
    if (!mode || !mode_count || !second || !second_count || !area)
        return -1;
    *mode = 0.0;
    *mode_count = 0.0;
    *second = 0.0;
    *second_count = 0.0;
    *area = 0.0;
    if (!canvas_ok(width, height))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    code = object_hist(gray, rows, columns, lengths, count, width, height, mask, hist, &object_n);
    free(mask);
    if (code != 0)
        return code;
    hist_modes(hist, &mode_i, &count_i, &second_i, &second_n);
    *mode = (double)mode_i;
    *mode_count = (double)count_i;
    *second = (double)second_i;
    *second_count = (double)second_n;
    *area = (double)object_n;
    return 0;
}

/* 留下等於眾數的像素。同分留較暗的那一種。空物件回 1。 */
int vizion_mode_region(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* mask = 0;
    int hist[256];
    int area = 0;
    int mode_i = 0;
    int count_i = 0;
    int second_i = 0;
    int second_n = 0;
    int code;
    if (!out_count)
        return -1;
    *out_count = 0;
    if (!canvas_ok(width, height))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    code = object_hist(gray, rows, columns, lengths, count, width, height, mask, hist, &area);
    if (code != 0) {
        free(mask);
        return code;
    }
    hist_modes(hist, &mode_i, &count_i, &second_i, &second_n);
    code = keep_gray(gray, mask, width, height, mode_i, out_rows, out_columns, out_lengths, capacity, out_count);
    free(mask);
    return code;
}

/* 長軸角度、重心與投影用的二階矩，直接取 vizion_region_features 的列、行與 Phi。 */
static int axis_pose(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* row, double* column, double* phi)
{
    double feat[33];
    if (!row || !column || !phi)
        return -1;
    if (vizion_region_features(rows, columns, lengths, count, width, height, feat) != 0)
        return -1;
    if (feat[0] <= 0.0)
        return 1;
    *row = feat[1];
    *column = feat[2];
    *phi = feat[13];
    return 0;
}

/* 掃過物件像素，量長軸與短軸的投影跨距，並挑出兩端最靠近軸線的像素。 */
static int axis_scan(
    const uint8_t* mask, int width, int height,
    double row, double column, double phi,
    double* major, double* minor,
    int* row1, int* column1, int* row2, int* column2,
    uint8_t* spine)
{
    double cosine = cos(phi);
    double sine = sin(phi);
    double center_across = -column * sine + row * cosine;
    double along_min = 0.0, along_max = 0.0, across_min = 0.0, across_max = 0.0, dist_min = 0.0;
    int found = 0;
    int y, x;
    int end_row[2];
    int end_col[2];
    int pass;
    if (!mask || !major || !minor)
        return -1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            double along, across, dist;
            if (!mask[(size_t)y * (size_t)width + (size_t)x])
                continue;
            along = (double)x * cosine + (double)y * sine;
            across = -(double)x * sine + (double)y * cosine;
            dist = fabs(across - center_across);
            if (!found) {
                along_min = along_max = along;
                across_min = across_max = across;
                dist_min = dist;
                found = 1;
            } else {
                if (along < along_min) along_min = along;
                if (along > along_max) along_max = along;
                if (across < across_min) across_min = across;
                if (across > across_max) across_max = across;
                if (dist < dist_min) dist_min = dist;
            }
        }
    }
    if (!found)
        return 1;
    *major = along_max - along_min + 1.0;
    *minor = across_max - across_min + 1.0;
    if (row1 && column1 && row2 && column2) {
        for (pass = 0; pass < 2; pass++) {
            double target = pass == 0 ? along_min : along_max;
            int have = 0;
            double best_dist = 0.0;
            int best_row = 0, best_col = 0;
            for (y = 0; y < height; y++) {
                for (x = 0; x < width; x++) {
                    double along, across, dist;
                    if (!mask[(size_t)y * (size_t)width + (size_t)x])
                        continue;
                    along = (double)x * cosine + (double)y * sine;
                    if (fabs(along - target) > 1e-6)
                        continue;
                    across = -(double)x * sine + (double)y * cosine;
                    dist = fabs(across - center_across);
                    if (!have || dist < best_dist || (dist == best_dist && (y < best_row || (y == best_row && x < best_col)))) {
                        have = 1;
                        best_dist = dist;
                        best_row = y;
                        best_col = x;
                    }
                }
            }
            if (!have)
                return -1;
            end_row[pass] = best_row;
            end_col[pass] = best_col;
        }
        if (end_row[1] < end_row[0] || (end_row[1] == end_row[0] && end_col[1] < end_col[0])) {
            int swap_row = end_row[0];
            int swap_col = end_col[0];
            end_row[0] = end_row[1];
            end_col[0] = end_col[1];
            end_row[1] = swap_row;
            end_col[1] = swap_col;
        }
        *row1 = end_row[0];
        *column1 = end_col[0];
        *row2 = end_row[1];
        *column2 = end_col[1];
    }
    if (spine) {
        memset(spine, 0, (size_t)width * (size_t)height);
        for (y = 0; y < height; y++) {
            for (x = 0; x < width; x++) {
                double across, dist;
                if (!mask[(size_t)y * (size_t)width + (size_t)x])
                    continue;
                across = -(double)x * sine + (double)y * cosine;
                dist = fabs(across - center_across);
                if (dist <= dist_min + 1e-6)
                    spine[(size_t)y * (size_t)width + (size_t)x] = 255;
            }
        }
    }
    return 0;
}

/* 長軸角度、投影長度與兩端像素。角度與 orientation_region 相同，長度是跨距加 1。空物件回 1。 */
int vizion_axis_facts(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* phi, double* major, double* minor,
    int* row1, int* column1, int* row2, int* column2)
{
    uint8_t* mask = 0;
    double row = 0.0, column = 0.0, angle = 0.0;
    int code;
    if (!phi || !major || !minor || !row1 || !column1 || !row2 || !column2)
        return -1;
    *phi = 0.0;
    *major = 0.0;
    *minor = 0.0;
    *row1 = 0;
    *column1 = 0;
    *row2 = 0;
    *column2 = 0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    code = axis_pose(rows, columns, lengths, count, width, height, &row, &column, &angle);
    if (code != 0)
        return code;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    code = axis_scan(mask, width, height, row, column, angle, major, minor, row1, column1, row2, column2, 0);
    free(mask);
    if (code == 0)
        *phi = angle;
    return code;
}

/* 留下離長軸最近的那一層像素。正方形會留下中間兩列。空物件回 1。 */
int vizion_axis_region(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count)
{
    uint8_t* mask = 0;
    uint8_t* spine = 0;
    double row = 0.0, column = 0.0, angle = 0.0, major = 0.0, minor = 0.0;
    int code;
    if (!out_count)
        return -1;
    *out_count = 0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    code = axis_pose(rows, columns, lengths, count, width, height, &row, &column, &angle);
    if (code != 0)
        return code;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    spine = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !spine) {
        free(mask);
        free(spine);
        return -1;
    }
    fill_mask(mask, width, height, rows, columns, lengths, count);
    code = axis_scan(mask, width, height, row, column, angle, &major, &minor, 0, 0, 0, 0, spine);
    if (code == 0)
        code = mask_to_runs(spine, width, height, out_rows, out_columns, out_lengths, capacity, out_count);
    free(mask);
    free(spine);
    return code;
}

/* 中央二階矩：Mu20 是行散布，Mu02 是列散布，Mu11 是交叉項。空物件回 1。 */
int vizion_moments_region_central(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* mu20, double* mu02, double* mu11)
{
    double m11 = 0.0, m20 = 0.0, m02 = 0.0;
    double feat[33];
    if (!mu20 || !mu02 || !mu11)
        return -1;
    *mu20 = 0.0;
    *mu02 = 0.0;
    *mu11 = 0.0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    if (vizion_region_features(rows, columns, lengths, count, width, height, feat) != 0)
        return -1;
    if (feat[0] <= 0.0)
        return 1;
    if (vizion_moments_region_2nd(rows, columns, lengths, count, width, height, &m11, &m20, &m02) != 0)
        return -1;
    *mu20 = m02;
    *mu02 = m20;
    *mu11 = m11;
    return 0;
}

/* 二階不變矩：I1 是 μ20＋μ02，I2 是 (μ20−μ02)²＋4μ11²。空物件兩個值都是 0。 */
int vizion_moments_region_2nd_invar(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* i1, double* i2)
{
    double m11 = 0.0, m20 = 0.0, m02 = 0.0;
    double feat[33];
    if (!i1 || !i2)
        return -1;
    *i1 = 0.0;
    *i2 = 0.0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    if (vizion_region_features(rows, columns, lengths, count, width, height, feat) != 0)
        return -1;
    if (feat[0] <= 0.0)
        return 0;
    if (vizion_moments_region_2nd(rows, columns, lengths, count, width, height, &m11, &m20, &m02) != 0)
        return -1;
    *i1 = m02 + m20;
    *i2 = (m02 - m20) * (m02 - m20) + 4.0 * m11 * m11;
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
        {
            double weak_n = 0.0;
            double weak_floor = 0.0;
            int weak_runs = 0;
            int weak_r[128];
            int weak_c[128];
            int weak_l[128];
            if (vizion_edge_weak(gray, gap_r, gap_c, gap_l, 20, 80, 60, 30.0, &weak_n, &weak_floor, weak_r, weak_c, weak_l, 128, &weak_runs) != 0)
                return 30;
            if (fabs(weak_n - 5.0) > 1e-12 || fabs(weak_floor - 10.0) > 1e-12 || weak_runs != 5)
                return 31;
            if (vizion_edge_weak(gray, gap_r, gap_c, gap_l, 20, 80, 60, 9.0, &weak_n, &weak_floor, 0, 0, 0, 0, 0) != 0)
                return 32;
            if (weak_n != 0.0)
                return 33;
            if (vizion_edge_weak(gray, full_r, full_c, full_l, 8, 8, 8, 30.0, &weak_n, &weak_floor, 0, 0, 0, 0, 0) != 2)
                return 34;
        }
        {
            uint8_t band[80 * 60];
            int band_r[10];
            int band_c[10];
            int band_l[10];
            double hit = 0.0;
            double area = 0.0;
            double point_row = 0.0;
            double point_col = 0.0;
            double point_gray = 0.0;
            int band_runs = 0;
            int band_or[32];
            int band_oc[32];
            int band_ol[32];
            double span_low = 0.0;
            double span_high = 0.0;
            double mode = 0.0;
            double mode_n = 0.0;
            double second = 0.0;
            double second_n = 0.0;
            double mode_area = 0.0;
            memset(band, 0, sizeof(band));
            for (y = 10; y <= 19; y++) {
                int x;
                for (x = 10; x <= 19; x++)
                    band[y * 80 + x] = 40;
                for (x = 20; x <= 29; x++)
                    band[y * 80 + x] = 180;
            }
            for (n = 0; n < 10; n++) {
                band_r[n] = 10 + n;
                band_c[n] = 10;
                band_l[n] = 20;
            }
            if (vizion_band_count(band, band_r, band_c, band_l, 10, 80, 60, 100.0, 255.0, &hit, &area) != 0)
                return 35;
            if (fabs(hit - 100.0) > 1e-12 || fabs(area - 200.0) > 1e-12)
                return 36;
            if (vizion_band_count(band, band_r, band_c, band_l, 10, 80, 60, 255.0, 100.0, &hit, &area) != 0)
                return 37;
            if (fabs(hit - 100.0) > 1e-12)
                return 38;
            if (vizion_band_region(band, band_r, band_c, band_l, 10, 80, 60, 100.0, 255.0, band_or, band_oc, band_ol, 32, &band_runs) != 0)
                return 39;
            if (band_runs != 10 || band_oc[0] != 20 || band_ol[0] != 10)
                return 40;
            if (vizion_gray_extreme(band, band_r, band_c, band_l, 10, 80, 60, 1, &point_row, &point_col, &point_gray) != 0)
                return 41;
            if (fabs(point_row - 10.0) > 1e-12 || fabs(point_col - 20.0) > 1e-12 || fabs(point_gray - 180.0) > 1e-12)
                return 42;
            if (vizion_gray_extreme(band, band_r, band_c, band_l, 10, 80, 60, 0, &point_row, &point_col, &point_gray) != 0)
                return 43;
            if (fabs(point_row - 10.0) > 1e-12 || fabs(point_col - 10.0) > 1e-12 || fabs(point_gray - 40.0) > 1e-12)
                return 44;
            if (vizion_band_count(band, 0, 0, 0, 0, 80, 60, 0.0, 255.0, &hit, &area) != 1)
                return 45;
            if (vizion_region_gray_span(band, band_r, band_c, band_l, 10, 80, 60, &span_low, &span_high) != 0)
                return 46;
            if (fabs(span_low - 40.0) > 1e-12 || fabs(span_high - 180.0) > 1e-12)
                return 47;
            if (vizion_peak_region(band, band_r, band_c, band_l, 10, 80, 60, band_or, band_oc, band_ol, 32, &band_runs) != 0)
                return 48;
            if (band_runs != 10 || band_oc[0] != 20 || band_ol[0] != 10)
                return 49;
            if (vizion_gray_modes(band, band_r, band_c, band_l, 10, 80, 60, &mode, &mode_n, &second, &second_n, &mode_area) != 0)
                return 50;
            if (fabs(mode - 40.0) > 1e-12 || fabs(mode_n - 100.0) > 1e-12)
                return 51;
            if (fabs(second - 180.0) > 1e-12 || fabs(second_n - 100.0) > 1e-12 || fabs(mode_area - 200.0) > 1e-12)
                return 52;
            if (vizion_mode_region(band, band_r, band_c, band_l, 10, 80, 60, band_or, band_oc, band_ol, 32, &band_runs) != 0)
                return 53;
            if (band_runs != 10 || band_oc[0] != 10 || band_ol[0] != 10)
                return 54;
            if (vizion_gray_modes(band, 0, 0, 0, 0, 80, 60, &mode, &mode_n, &second, &second_n, &mode_area) != 1)
                return 55;
        }
        {
            int wide_r[5] = {10, 11, 12, 13, 14};
            int wide_c[5] = {10, 10, 10, 10, 10};
            int wide_l[5] = {20, 20, 20, 20, 20};
            int tall_r[20];
            int tall_c[20];
            int tall_l[20];
            int square_r[10];
            int square_c[10];
            int square_l[10];
            int pixel_r[1] = {3};
            int pixel_c[1] = {3};
            int pixel_l[1] = {1};
            int line_r[1] = {2};
            int line_c[1] = {1};
            int line_l[1] = {10};
            int block_r[2] = {1, 2};
            int block_c[2] = {1, 1};
            int block_l[2] = {2, 2};
            int tilt_r[19] = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
            int tilt_c[19] = {51, 50, 50, 49, 49, 48, 48, 49, 51, 53, 55, 56, 58, 60, 62, 63, 65, 67, 69};
            int tilt_l[19] = {1, 4, 6, 9, 10, 13, 15, 16, 15, 15, 15, 16, 15, 13, 10, 9, 6, 4, 1};
            double phi = 0.0, major = 0.0, minor = 0.0;
            int row1 = 0, column1 = 0, row2 = 0, column2 = 0;
            int spine_r[32];
            int spine_c[32];
            int spine_l[32];
            int spine_n = 0;
            double mu20 = 0.0, mu02 = 0.0, mu11 = 0.0;
            double i1 = 0.0, i2 = 0.0;
            for (n = 0; n < 20; n++) {
                tall_r[n] = 10 + n;
                tall_c[n] = 50;
                tall_l[n] = 5;
            }
            for (n = 0; n < 10; n++) {
                square_r[n] = 4 + n;
                square_c[n] = 4;
                square_l[n] = 10;
            }
            if (vizion_axis_facts(wide_r, wide_c, wide_l, 5, 80, 60, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 0)
                return 56;
            if (fabs(phi) > 1e-12 || fabs(major - 20.0) > 1e-12 || fabs(minor - 5.0) > 1e-12)
                return 57;
            if (row1 != 12 || column1 != 10 || row2 != 12 || column2 != 29)
                return 58;
            if (vizion_axis_region(wide_r, wide_c, wide_l, 5, 80, 60, spine_r, spine_c, spine_l, 32, &spine_n) != 0)
                return 59;
            if (spine_n != 1 || spine_r[0] != 12 || spine_c[0] != 10 || spine_l[0] != 20)
                return 60;
            if (vizion_axis_facts(tall_r, tall_c, tall_l, 20, 80, 60, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 0)
                return 61;
            if (fabs(phi - 1.5707963267948966) > 1e-12 || fabs(major - 20.0) > 1e-12 || fabs(minor - 5.0) > 1e-12)
                return 62;
            if (row1 != 10 || column1 != 52 || row2 != 29 || column2 != 52)
                return 63;
            if (vizion_axis_facts(square_r, square_c, square_l, 10, 20, 20, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 0)
                return 64;
            if (fabs(phi) > 1e-12 || fabs(major - 10.0) > 1e-12 || fabs(minor - 10.0) > 1e-12)
                return 65;
            if (row1 != 8 || column1 != 4 || row2 != 8 || column2 != 13)
                return 66;
            if (vizion_axis_region(square_r, square_c, square_l, 10, 20, 20, spine_r, spine_c, spine_l, 32, &spine_n) != 0)
                return 67;
            if (spine_n != 2 || spine_r[0] != 8 || spine_r[1] != 9 || spine_l[0] != 10 || spine_l[1] != 10)
                return 68;
            if (vizion_axis_facts(pixel_r, pixel_c, pixel_l, 1, 8, 8, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 0)
                return 69;
            if (fabs(phi) > 1e-12 || fabs(major - 1.0) > 1e-12 || fabs(minor - 1.0) > 1e-12)
                return 70;
            if (row1 != 3 || column1 != 3 || row2 != 3 || column2 != 3)
                return 71;
            if (vizion_axis_facts(line_r, line_c, line_l, 1, 12, 8, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 0)
                return 72;
            if (fabs(phi) > 1e-12 || fabs(major - 10.0) > 1e-12 || fabs(minor - 1.0) > 1e-12)
                return 73;
            if (row1 != 2 || column1 != 1 || row2 != 2 || column2 != 10)
                return 74;
            if (vizion_axis_facts(tilt_r, tilt_c, tilt_l, 19, 80, 60, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 0)
                return 75;
            if (fabs(phi - 0.517887199575716) > 1e-12 || fabs(major - 26.298069033812887) > 1e-9)
                return 76;
            if (fabs(minor - 8.456131597523353) > 1e-9)
                return 77;
            if (row1 != 22 || column1 != 50 || row2 != 38 || column2 != 70)
                return 78;
            if (vizion_axis_facts(0, 0, 0, 0, 8, 8, &phi, &major, &minor, &row1, &column1, &row2, &column2) != 1)
                return 79;
            if (vizion_moments_region_central(block_r, block_c, block_l, 2, 8, 8, &mu20, &mu02, &mu11) != 0)
                return 80;
            if (fabs(mu20 - 1.0) > 1e-12 || fabs(mu02 - 1.0) > 1e-12 || fabs(mu11) > 1e-12)
                return 81;
            if (vizion_moments_region_2nd_invar(block_r, block_c, block_l, 2, 8, 8, &i1, &i2) != 0)
                return 82;
            if (fabs(i1 - 2.0) > 1e-12 || fabs(i2) > 1e-12)
                return 83;
            if (vizion_moments_region_central(pixel_r, pixel_c, pixel_l, 1, 8, 8, &mu20, &mu02, &mu11) != 0)
                return 84;
            if (fabs(mu20) > 1e-12 || fabs(mu02) > 1e-12 || fabs(mu11) > 1e-12)
                return 85;
            if (vizion_moments_region_central(0, 0, 0, 0, 8, 8, &mu20, &mu02, &mu11) != 1)
                return 86;
            if (vizion_moments_region_2nd_invar(0, 0, 0, 0, 8, 8, &i1, &i2) != 0 || i1 != 0.0 || i2 != 0.0)
                return 87;
        }
    }
    return 0;
}
