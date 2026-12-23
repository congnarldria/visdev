#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 68 批：中心三次矩、孔洞像素面積、特徵穩定排序與百分位。
   沒有可向量化的像素濾波；矩與洪水填充走純量，對齊 Python／OpenCV 的逐點次序。
   x86 由 CMake 加上 -msse2 -mfpmath=sse，避免 x87 擴展精度把三次矩算歪。 */

static int canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    if (width > INT_MAX - 2 || height > INT_MAX - 2)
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

/* 中心三次矩：M21=mu12、M12=mu21、M03=mu30、M30=mu03。空區域四個值都是 0。 */
int vizion_moments_region_3rd(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* m21, double* m12, double* m03, double* m30)
{
    uint8_t* mask = 0;
    double mass = 0.0;
    double sum_r = 0.0;
    double sum_c = 0.0;
    double row = 0.0;
    double column = 0.0;
    double mu12 = 0.0;
    double mu21 = 0.0;
    double mu30 = 0.0;
    double mu03 = 0.0;
    int y;
    int x;
    if (!m21 || !m12 || !m03 || !m30)
        return -1;
    *m21 = 0.0;
    *m12 = 0.0;
    *m03 = 0.0;
    *m30 = 0.0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    fill_mask(mask, width, height, rows, columns, lengths, count);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (!mask[(size_t)y * (size_t)width + (size_t)x])
                continue;
            mass += 1.0;
            sum_r += (double)y;
            sum_c += (double)x;
        }
    }
    if (mass > 0.0) {
        row = sum_r / mass;
        column = sum_c / mass;
        for (y = 0; y < height; y++) {
            for (x = 0; x < width; x++) {
                double dy;
                double dx;
                if (!mask[(size_t)y * (size_t)width + (size_t)x])
                    continue;
                dy = (double)y - row;
                dx = (double)x - column;
                mu12 += dx * dy * dy;
                mu21 += dx * dx * dy;
                mu30 += dx * dx * dx;
                mu03 += dy * dy * dy;
            }
        }
    }
    *m21 = mu12;
    *m12 = mu21;
    *m03 = mu30;
    *m30 = mu03;
    free(mask);
    return 0;
}

/* 孔洞像素數：外圈補一圈背景，從角落做 4 連通洪水填充，剩下的背景就是不碰邊緣的孔。 */
int vizion_area_holes(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* area)
{
    uint8_t* mask = 0;
    uint8_t* padded = 0;
    int* stack_r = 0;
    int* stack_c = 0;
    int pad_w;
    int pad_h;
    int pad_n;
    int top = 0;
    int holes = 0;
    int y;
    int x;
    static const int dy[4] = {-1, 0, 1, 0};
    static const int dx[4] = {0, 1, 0, -1};
    if (!area)
        return -1;
    *area = 0.0;
    if (!canvas_ok(width, height) || !runs_ok(rows, columns, lengths, count))
        return -1;
    pad_w = width + 2;
    pad_h = height + 2;
    if (pad_w > INT_MAX / pad_h)
        return -1;
    pad_n = pad_w * pad_h;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    padded = (uint8_t*)calloc((size_t)pad_n, 1);
    stack_r = (int*)malloc((size_t)pad_n * sizeof(int));
    stack_c = (int*)malloc((size_t)pad_n * sizeof(int));
    if (!mask || !padded || !stack_r || !stack_c) {
        free(mask);
        free(padded);
        free(stack_r);
        free(stack_c);
        return -1;
    }
    fill_mask(mask, width, height, rows, columns, lengths, count);
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++)
            padded[(size_t)(y + 1) * (size_t)pad_w + (size_t)(x + 1)] = mask[(size_t)y * (size_t)width + (size_t)x];
    }
    stack_r[top] = 0;
    stack_c[top] = 0;
    top++;
    padded[0] = 128;
    while (top > 0) {
        int cr;
        int cc;
        int k;
        top--;
        cr = stack_r[top];
        cc = stack_c[top];
        for (k = 0; k < 4; k++) {
            int nr = cr + dy[k];
            int nc = cc + dx[k];
            size_t at;
            if ((unsigned)nr >= (unsigned)pad_h || (unsigned)nc >= (unsigned)pad_w)
                continue;
            at = (size_t)nr * (size_t)pad_w + (size_t)nc;
            if (padded[at] != 0)
                continue;
            padded[at] = 128;
            stack_r[top] = nr;
            stack_c[top] = nc;
            top++;
        }
    }
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (padded[(size_t)(y + 1) * (size_t)pad_w + (size_t)(x + 1)] == 0)
                holes++;
        }
    }
    *area = (double)holes;
    free(mask);
    free(padded);
    free(stack_r);
    free(stack_c);
    return 0;
}

/* NaN 排在最後，對齊 numpy 的 stable argsort。兩邊都是 NaN 時維持原來次序。 */
static int feature_after(double left, double key, int order)
{
    int left_nan = left != left;
    int key_nan = key != key;
    if (left_nan || key_nan) {
        if (left_nan && key_nan)
            return 0;
        return left_nan;
    }
    if (order == 0)
        return left > key;
    return left < key;
}

/* 穩定排序：order 0 由小到大，1 由大到小。一樣大時維持原來的次序。NaN 排在最後。indexes 寫 0 起算的原來編號。 */
int vizion_feature_order(const double* values, int count, int order, int* indexes)
{
    int i;
    if (count < 0)
        return -1;
    if (count == 0)
        return 1;
    if (!values || !indexes)
        return -1;
    if (order != 0 && order != 1)
        return -1;
    for (i = 0; i < count; i++)
        indexes[i] = i;
    for (i = 1; i < count; i++) {
        int key = indexes[i];
        int j = i - 1;
        while (j >= 0) {
            if (!feature_after(values[indexes[j]], values[key], order))
                break;
            indexes[j + 1] = indexes[j];
            j--;
        }
        indexes[j + 1] = key;
    }
    return 0;
}

/* numpy 預設 linear 百分位：位置是 (n-1)*percent/100，再在相鄰兩值之間內插。 */
int vizion_feature_percentile(const double* values, int count, double percent, double* cutoff)
{
    double* sorted = 0;
    double virtual_index;
    int lo;
    int i;
    int j;
    if (!cutoff)
        return -1;
    *cutoff = 0.0;
    if (count < 1 || !values)
        return -1;
    if (!(percent >= 0.0) || percent > 100.0)
        return -1;
    for (i = 0; i < count; i++) {
        if (values[i] != values[i]) {
            *cutoff = values[i];
            return 0;
        }
    }
    sorted = (double*)malloc((size_t)count * sizeof(double));
    if (!sorted)
        return -1;
    memcpy(sorted, values, (size_t)count * sizeof(double));
    for (i = 1; i < count; i++) {
        double key = sorted[i];
        j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }
    virtual_index = (double)(count - 1) * (percent / 100.0);
    lo = (int)floor(virtual_index);
    if (lo < 0)
        lo = 0;
    if (lo >= count - 1)
        *cutoff = sorted[count - 1];
    else {
        double gamma = virtual_index - (double)lo;
        *cutoff = sorted[lo] + gamma * (sorted[lo + 1] - sorted[lo]);
    }
    free(sorted);
    return 0;
}

int vizion_feature_rank_selftest(void)
{
    int square_r[4] = {4, 5, 6, 7};
    int square_c[4] = {4, 4, 4, 4};
    int square_l[4] = {4, 4, 4, 4};
    int pixel_r[1] = {3};
    int pixel_c[1] = {4};
    int pixel_l[1] = {1};
    int hole_r[22];
    int hole_c[22];
    int hole_l[22];
    int n = 0;
    int y;
    double m21, m12, m03, m30, area, cutoff;
    double values[4] = {8.0, 20.0, 8.0, 9.0};
    int indexes[4];
    if (vizion_moments_region_3rd(square_r, square_c, square_l, 4, 20, 20, &m21, &m12, &m03, &m30) != 0)
        return 1;
    if (m21 != 0.0 || m12 != 0.0 || m03 != 0.0 || m30 != 0.0)
        return 2;
    if (vizion_moments_region_3rd(0, 0, 0, 0, 20, 20, &m21, &m12, &m03, &m30) != 0)
        return 3;
    if (m21 != 0.0 || m30 != 0.0)
        return 4;
    if (vizion_moments_region_3rd(pixel_r, pixel_c, pixel_l, 1, 20, 20, &m21, &m12, &m03, &m30) != 0)
        return 5;
    if (m21 != 0.0 || m12 != 0.0 || m03 != 0.0 || m30 != 0.0)
        return 6;
    if (vizion_area_holes(0, 0, 0, 0, 20, 20, &area) != 0 || area != 0.0)
        return 7;
    if (vizion_area_holes(square_r, square_c, square_l, 4, 20, 20, &area) != 0 || area != 0.0)
        return 8;
    for (y = 2; y < 18; y++) {
        if (y >= 6 && y < 12) {
            hole_r[n] = y;
            hole_c[n] = 2;
            hole_l[n] = 4;
            n++;
            hole_r[n] = y;
            hole_c[n] = 12;
            hole_l[n] = 6;
            n++;
        } else {
            hole_r[n] = y;
            hole_c[n] = 2;
            hole_l[n] = 16;
            n++;
        }
    }
    if (vizion_area_holes(hole_r, hole_c, hole_l, n, 20, 20, &area) != 0 || area != 36.0)
        return 9;
    if (vizion_feature_order(values, 4, 1, indexes) != 0)
        return 10;
    if (indexes[0] != 1 || indexes[1] != 3 || indexes[2] != 0 || indexes[3] != 2)
        return 11;
    if (vizion_feature_order(values, 4, 0, indexes) != 0)
        return 12;
    if (indexes[0] != 0 || indexes[1] != 2 || indexes[2] != 3 || indexes[3] != 1)
        return 13;
    if (vizion_feature_percentile(values, 4, 50.0, &cutoff) != 0 || fabs(cutoff - 8.5) > 1e-12)
        return 14;
    if (vizion_feature_percentile(values, 4, 75.0, &cutoff) != 0 || fabs(cutoff - 11.75) > 1e-12)
        return 15;
    if (vizion_feature_percentile(values, 1, 50.0, &cutoff) != 0 || cutoff != 8.0)
        return 16;
    {
        double nan_values[4];
        nan_values[0] = 1.0;
        nan_values[1] = 0.0 / 0.0;
        nan_values[2] = 2.0;
        nan_values[3] = 1.0;
        if (vizion_feature_order(nan_values, 4, 0, indexes) != 0)
            return 17;
        if (indexes[0] != 0 || indexes[1] != 3 || indexes[2] != 2 || indexes[3] != 1)
            return 18;
        if (vizion_feature_order(nan_values, 4, 1, indexes) != 0)
            return 19;
        if (indexes[0] != 2 || indexes[1] != 0 || indexes[2] != 3 || indexes[3] != 1)
            return 20;
        if (vizion_feature_percentile(nan_values, 4, 50.0, &cutoff) != 0 || cutoff == cutoff)
            return 21;
        nan_values[1] = 3.0;
        nan_values[3] = 0.0 / 0.0;
        if (vizion_feature_percentile(nan_values, 4, 50.0, &cutoff) != 0 || cutoff == cutoff)
            return 22;
    }
    return 0;
}
