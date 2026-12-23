#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 多邊形近似、扇形填色、包含判斷、標籤與方位挑選。近似與橢圓掃描走純量，避免頂點次序和捨入漂移。 */

enum { XY_SHIFT = 16, XY_ONE = 1 << XY_SHIFT };

typedef struct {
    int64_t x;
    int64_t y;
} VizionPt64;

typedef struct VizionPolyEdge {
    int y0;
    int y1;
    int64_t x;
    int64_t dx;
    struct VizionPolyEdge* next;
} VizionPolyEdge;

typedef struct {
    int start;
    int end;
} VizionSlice;

static const float vizion_sin_table[451] = {
    0.0000000f, 0.0174524f, 0.0348995f, 0.0523360f, 0.0697565f, 0.0871557f,
    0.1045285f, 0.1218693f, 0.1391731f, 0.1564345f, 0.1736482f, 0.1908090f,
    0.2079117f, 0.2249511f, 0.2419219f, 0.2588190f, 0.2756374f, 0.2923717f,
    0.3090170f, 0.3255682f, 0.3420201f, 0.3583679f, 0.3746066f, 0.3907311f,
    0.4067366f, 0.4226183f, 0.4383711f, 0.4539905f, 0.4694716f, 0.4848096f,
    0.5000000f, 0.5150381f, 0.5299193f, 0.5446390f, 0.5591929f, 0.5735764f,
    0.5877853f, 0.6018150f, 0.6156615f, 0.6293204f, 0.6427876f, 0.6560590f,
    0.6691306f, 0.6819984f, 0.6946584f, 0.7071068f, 0.7193398f, 0.7313537f,
    0.7431448f, 0.7547096f, 0.7660444f, 0.7771460f, 0.7880108f, 0.7986355f,
    0.8090170f, 0.8191520f, 0.8290376f, 0.8386706f, 0.8480481f, 0.8571673f,
    0.8660254f, 0.8746197f, 0.8829476f, 0.8910065f, 0.8987940f, 0.9063078f,
    0.9135455f, 0.9205049f, 0.9271839f, 0.9335804f, 0.9396926f, 0.9455186f,
    0.9510565f, 0.9563048f, 0.9612617f, 0.9659258f, 0.9702957f, 0.9743701f,
    0.9781476f, 0.9816272f, 0.9848078f, 0.9876883f, 0.9902681f, 0.9925462f,
    0.9945219f, 0.9961947f, 0.9975641f, 0.9986295f, 0.9993908f, 0.9998477f,
    1.0000000f, 0.9998477f, 0.9993908f, 0.9986295f, 0.9975641f, 0.9961947f,
    0.9945219f, 0.9925462f, 0.9902681f, 0.9876883f, 0.9848078f, 0.9816272f,
    0.9781476f, 0.9743701f, 0.9702957f, 0.9659258f, 0.9612617f, 0.9563048f,
    0.9510565f, 0.9455186f, 0.9396926f, 0.9335804f, 0.9271839f, 0.9205049f,
    0.9135455f, 0.9063078f, 0.8987940f, 0.8910065f, 0.8829476f, 0.8746197f,
    0.8660254f, 0.8571673f, 0.8480481f, 0.8386706f, 0.8290376f, 0.8191520f,
    0.8090170f, 0.7986355f, 0.7880108f, 0.7771460f, 0.7660444f, 0.7547096f,
    0.7431448f, 0.7313537f, 0.7193398f, 0.7071068f, 0.6946584f, 0.6819984f,
    0.6691306f, 0.6560590f, 0.6427876f, 0.6293204f, 0.6156615f, 0.6018150f,
    0.5877853f, 0.5735764f, 0.5591929f, 0.5446390f, 0.5299193f, 0.5150381f,
    0.5000000f, 0.4848096f, 0.4694716f, 0.4539905f, 0.4383711f, 0.4226183f,
    0.4067366f, 0.3907311f, 0.3746066f, 0.3583679f, 0.3420201f, 0.3255682f,
    0.3090170f, 0.2923717f, 0.2756374f, 0.2588190f, 0.2419219f, 0.2249511f,
    0.2079117f, 0.1908090f, 0.1736482f, 0.1564345f, 0.1391731f, 0.1218693f,
    0.1045285f, 0.0871557f, 0.0697565f, 0.0523360f, 0.0348995f, 0.0174524f,
    0.0000000f, -0.0174524f, -0.0348995f, -0.0523360f, -0.0697565f, -0.0871557f,
    -0.1045285f, -0.1218693f, -0.1391731f, -0.1564345f, -0.1736482f, -0.1908090f,
    -0.2079117f, -0.2249511f, -0.2419219f, -0.2588190f, -0.2756374f, -0.2923717f,
    -0.3090170f, -0.3255682f, -0.3420201f, -0.3583679f, -0.3746066f, -0.3907311f,
    -0.4067366f, -0.4226183f, -0.4383711f, -0.4539905f, -0.4694716f, -0.4848096f,
    -0.5000000f, -0.5150381f, -0.5299193f, -0.5446390f, -0.5591929f, -0.5735764f,
    -0.5877853f, -0.6018150f, -0.6156615f, -0.6293204f, -0.6427876f, -0.6560590f,
    -0.6691306f, -0.6819984f, -0.6946584f, -0.7071068f, -0.7193398f, -0.7313537f,
    -0.7431448f, -0.7547096f, -0.7660444f, -0.7771460f, -0.7880108f, -0.7986355f,
    -0.8090170f, -0.8191520f, -0.8290376f, -0.8386706f, -0.8480481f, -0.8571673f,
    -0.8660254f, -0.8746197f, -0.8829476f, -0.8910065f, -0.8987940f, -0.9063078f,
    -0.9135455f, -0.9205049f, -0.9271839f, -0.9335804f, -0.9396926f, -0.9455186f,
    -0.9510565f, -0.9563048f, -0.9612617f, -0.9659258f, -0.9702957f, -0.9743701f,
    -0.9781476f, -0.9816272f, -0.9848078f, -0.9876883f, -0.9902681f, -0.9925462f,
    -0.9945219f, -0.9961947f, -0.9975641f, -0.9986295f, -0.9993908f, -0.9998477f,
    -1.0000000f, -0.9998477f, -0.9993908f, -0.9986295f, -0.9975641f, -0.9961947f,
    -0.9945219f, -0.9925462f, -0.9902681f, -0.9876883f, -0.9848078f, -0.9816272f,
    -0.9781476f, -0.9743701f, -0.9702957f, -0.9659258f, -0.9612617f, -0.9563048f,
    -0.9510565f, -0.9455186f, -0.9396926f, -0.9335804f, -0.9271839f, -0.9205049f,
    -0.9135455f, -0.9063078f, -0.8987940f, -0.8910065f, -0.8829476f, -0.8746197f,
    -0.8660254f, -0.8571673f, -0.8480481f, -0.8386706f, -0.8290376f, -0.8191520f,
    -0.8090170f, -0.7986355f, -0.7880108f, -0.7771460f, -0.7660444f, -0.7547096f,
    -0.7431448f, -0.7313537f, -0.7193398f, -0.7071068f, -0.6946584f, -0.6819984f,
    -0.6691306f, -0.6560590f, -0.6427876f, -0.6293204f, -0.6156615f, -0.6018150f,
    -0.5877853f, -0.5735764f, -0.5591929f, -0.5446390f, -0.5299193f, -0.5150381f,
    -0.5000000f, -0.4848096f, -0.4694716f, -0.4539905f, -0.4383711f, -0.4226183f,
    -0.4067366f, -0.3907311f, -0.3746066f, -0.3583679f, -0.3420201f, -0.3255682f,
    -0.3090170f, -0.2923717f, -0.2756374f, -0.2588190f, -0.2419219f, -0.2249511f,
    -0.2079117f, -0.1908090f, -0.1736482f, -0.1564345f, -0.1391731f, -0.1218693f,
    -0.1045285f, -0.0871557f, -0.0697565f, -0.0523360f, -0.0348995f, -0.0174524f,
    -0.0000000f, 0.0174524f, 0.0348995f, 0.0523360f, 0.0697565f, 0.0871557f,
    0.1045285f, 0.1218693f, 0.1391731f, 0.1564345f, 0.1736482f, 0.1908090f,
    0.2079117f, 0.2249511f, 0.2419219f, 0.2588190f, 0.2756374f, 0.2923717f,
    0.3090170f, 0.3255682f, 0.3420201f, 0.3583679f, 0.3746066f, 0.3907311f,
    0.4067366f, 0.4226183f, 0.4383711f, 0.4539905f, 0.4694716f, 0.4848096f,
    0.5000000f, 0.5150381f, 0.5299193f, 0.5446390f, 0.5591929f, 0.5735764f,
    0.5877853f, 0.6018150f, 0.6156615f, 0.6293204f, 0.6427876f, 0.6560590f,
    0.6691306f, 0.6819984f, 0.6946584f, 0.7071068f, 0.7193398f, 0.7313537f,
    0.7431448f, 0.7547096f, 0.7660444f, 0.7771460f, 0.7880108f, 0.7986355f,
    0.8090170f, 0.8191520f, 0.8290376f, 0.8386706f, 0.8480481f, 0.8571673f,
    0.8660254f, 0.8746197f, 0.8829476f, 0.8910065f, 0.8987940f, 0.9063078f,
    0.9135455f, 0.9205049f, 0.9271839f, 0.9335804f, 0.9396926f, 0.9455186f,
    0.9510565f, 0.9563048f, 0.9612617f, 0.9659258f, 0.9702957f, 0.9743701f,
    0.9781476f, 0.9816272f, 0.9848078f, 0.9876883f, 0.9902681f, 0.9925462f,
    0.9945219f, 0.9961947f, 0.9975641f, 0.9986295f, 0.9993908f, 0.9998477f,
    1.0000000f
};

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

static int vizion_finite(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

/* Python 3 的 round：剛好 0.5 時取偶數。 */
static int vizion_round_even_int(double value)
{
    double base;
    double frac;
    int whole;
    if (!vizion_finite(value) || value > (double)INT_MAX - 1.0 || value < (double)INT_MIN + 1.0)
        return INT_MIN;
    if (value >= 0.0) {
        base = floor(value);
        frac = value - base;
        whole = (int)base;
        if (frac > 0.5)
            return whole + 1;
        if (frac < 0.5)
            return whole;
        return (whole & 1) ? whole + 1 : whole;
    }
    base = ceil(value);
    frac = base - value;
    whole = (int)base;
    if (frac > 0.5)
        return whole - 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole - 1 : whole;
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

/* OpenCV 5 approxPolyDP：閉合輪廓先找遠點，再用線段距離做 Douglas-Peucker。 */
static int vizion_approx_poly_dp(const int* src_x, const int* src_y, int count0, int* dst_x, int* dst_y, int closed0, double eps)
{
    int init_iters = 3;
    VizionSlice slice;
    VizionSlice right_slice;
    int start_x = -1000000;
    int start_y = -1000000;
    int end_x = 0;
    int end_y = 0;
    int pt_x = 0;
    int pt_y = 0;
    int i = 0;
    int j;
    int pos = 0;
    int wpos;
    int count = count0;
    int new_count = 0;
    int is_closed = closed0;
    int le_eps = 0;
    int top = 0;
    int stacksz;
    VizionSlice* stack;
    if (count == 0)
        return 0;
    stacksz = count > 8 ? count : 8;
    stack = (VizionSlice*)malloc((size_t)stacksz * sizeof(VizionSlice));
    if (!stack)
        return -1;
    slice.start = 0;
    slice.end = 0;
    right_slice.start = 0;
    right_slice.end = 0;
    eps *= eps;
    if (!is_closed) {
        right_slice.start = count;
        end_x = src_x[0];
        end_y = src_y[0];
        start_x = src_x[count - 1];
        start_y = src_y[count - 1];
        if (start_x != end_x || start_y != end_y) {
            slice.start = 0;
            slice.end = count - 1;
            if (top >= stacksz) {
                stacksz = stacksz * 3 / 2;
                stack = (VizionSlice*)realloc(stack, (size_t)stacksz * sizeof(VizionSlice));
                if (!stack)
                    return -1;
            }
            stack[top++] = slice;
        } else {
            is_closed = 1;
            init_iters = 1;
        }
    }
    if (is_closed) {
        right_slice.start = 0;
        for (i = 0; i < init_iters; i++) {
            double dist;
            double max_dist = 0;
            pos = (pos + right_slice.start) % count;
            start_x = src_x[pos];
            start_y = src_y[pos];
            if (++pos >= count)
                pos = 0;
            for (j = 1; j < count; j++) {
                double dx;
                double dy;
                pt_x = src_x[pos];
                pt_y = src_y[pos];
                if (++pos >= count)
                    pos = 0;
                dx = pt_x - start_x;
                dy = pt_y - start_y;
                dist = dx * dx + dy * dy;
                if (dist > max_dist) {
                    max_dist = dist;
                    right_slice.start = j;
                }
            }
            le_eps = max_dist <= eps;
        }
        if (!le_eps) {
            right_slice.end = slice.start = pos % count;
            slice.end = right_slice.start = (right_slice.start + slice.start) % count;
            if (top + 2 > stacksz) {
                stacksz = stacksz * 3 / 2 + 2;
                stack = (VizionSlice*)realloc(stack, (size_t)stacksz * sizeof(VizionSlice));
                if (!stack)
                    return -1;
            }
            stack[top++] = right_slice;
            stack[top++] = slice;
        } else {
            dst_x[new_count] = start_x;
            dst_y[new_count] = start_y;
            new_count++;
        }
    }
    while (top > 0) {
        slice = stack[--top];
        end_x = src_x[slice.end];
        end_y = src_y[slice.end];
        pos = slice.start;
        start_x = src_x[pos];
        start_y = src_y[pos];
        if (++pos >= count)
            pos = 0;
        if (pos != slice.end) {
            double dx;
            double dy;
            double max_dist = 0;
            double segment_len_2;
            dx = end_x - start_x;
            dy = end_y - start_y;
            segment_len_2 = dx * dx + dy * dy;
            if (dx == 0 && dy == 0) {
                free(stack);
                return -1;
            }
            while (pos != slice.end) {
                double projection;
                double dist_mul;
                pt_x = src_x[pos];
                pt_y = src_y[pos];
                if (++pos >= count)
                    pos = 0;
                projection = ((double)(pt_x - start_x) * dx + (double)(pt_y - start_y) * dy);
                if (projection < 0) {
                    dist_mul = ((double)(pt_x - start_x) * (pt_x - start_x) + (double)(pt_y - start_y) * (pt_y - start_y)) * segment_len_2;
                } else if (projection > segment_len_2) {
                    dist_mul = ((double)(pt_x - end_x) * (pt_x - end_x) + (double)(pt_y - end_y) * (pt_y - end_y)) * segment_len_2;
                } else {
                    double dist = ((double)(pt_y - start_y) * dx - (double)(pt_x - start_x) * dy);
                    dist_mul = dist * dist;
                }
                if (dist_mul > max_dist) {
                    max_dist = dist_mul;
                    right_slice.start = (pos + count - 1) % count;
                }
            }
            le_eps = max_dist <= eps * segment_len_2;
        } else {
            le_eps = 1;
            start_x = src_x[slice.start];
            start_y = src_y[slice.start];
        }
        if (le_eps) {
            dst_x[new_count] = start_x;
            dst_y[new_count] = start_y;
            new_count++;
        } else {
            right_slice.end = slice.end;
            slice.end = right_slice.start;
            if (top + 2 > stacksz) {
                VizionSlice* grown;
                stacksz = stacksz * 3 / 2 + 2;
                grown = (VizionSlice*)realloc(stack, (size_t)stacksz * sizeof(VizionSlice));
                if (!grown) {
                    free(stack);
                    return -1;
                }
                stack = grown;
            }
            stack[top++] = right_slice;
            stack[top++] = slice;
        }
    }
    if (!is_closed) {
        dst_x[new_count] = src_x[count - 1];
        dst_y[new_count] = src_y[count - 1];
        new_count++;
    }
    is_closed = closed0;
    count = new_count;
    pos = is_closed ? count - 1 : 0;
    start_x = dst_x[pos];
    start_y = dst_y[pos];
    if (++pos >= count)
        pos = 0;
    wpos = pos;
    pt_x = dst_x[pos];
    pt_y = dst_y[pos];
    if (++pos >= count)
        pos = 0;
    for (i = !is_closed; i < count - !is_closed && new_count > 2; i++) {
        double dx;
        double dy;
        double dist;
        double successive;
        end_x = dst_x[pos];
        end_y = dst_y[pos];
        if (++pos >= count)
            pos = 0;
        dx = end_x - start_x;
        dy = end_y - start_y;
        dist = fabs((double)(pt_x - start_x) * dy - (double)(pt_y - start_y) * dx);
        successive = (double)(pt_x - start_x) * (end_x - pt_x) + (double)(pt_y - start_y) * (end_y - pt_y);
        if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0 && dy != 0 && successive >= 0) {
            new_count--;
            dst_x[wpos] = start_x = end_x;
            dst_y[wpos] = start_y = end_y;
            if (++wpos >= count)
                wpos = 0;
            pt_x = dst_x[pos];
            pt_y = dst_y[pos];
            if (++pos >= count)
                pos = 0;
            i++;
            continue;
        }
        dst_x[wpos] = start_x = pt_x;
        dst_y[wpos] = start_y = pt_y;
        if (++wpos >= count)
            wpos = 0;
        pt_x = end_x;
        pt_y = end_y;
    }
    if (!is_closed) {
        dst_x[wpos] = pt_x;
        dst_y[wpos] = pt_y;
    }
    free(stack);
    return new_count;
}

static int vizion_clip_line64(int64_t width, int64_t height, int64_t* x1, int64_t* y1, int64_t* x2, int64_t* y2)
{
    int c1;
    int c2;
    int64_t right = width - 1;
    int64_t bottom = height - 1;
    if (width <= 0 || height <= 0)
        return 0;
    c1 = (*x1 < 0) + (*x1 > right) * 2 + (*y1 < 0) * 4 + (*y1 > bottom) * 8;
    c2 = (*x2 < 0) + (*x2 > right) * 2 + (*y2 < 0) * 4 + (*y2 > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        int64_t a;
        if (c1 & 12) {
            a = c1 < 8 ? 0 : bottom;
            *x1 += (int64_t)((double)(a - *y1) * (*x2 - *x1) / (*y2 - *y1));
            *y1 = a;
            c1 = (*x1 < 0) + (*x1 > right) * 2;
        }
        if (c2 & 12) {
            a = c2 < 8 ? 0 : bottom;
            *x2 += (int64_t)((double)(a - *y2) * (*x2 - *x1) / (*y2 - *y1));
            *y2 = a;
            c2 = (*x2 < 0) + (*x2 > right) * 2;
        }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) {
                a = c1 == 1 ? 0 : right;
                *y1 += (int64_t)((double)(a - *x1) * (*y2 - *y1) / (*x2 - *x1));
                *x1 = a;
                c1 = 0;
            }
            if (c2) {
                a = c2 == 1 ? 0 : right;
                *y2 += (int64_t)((double)(a - *x2) * (*y2 - *y1) / (*x2 - *x1));
                *x2 = a;
                c2 = 0;
            }
        }
    }
    return (c1 | c2) == 0;
}

static int vizion_clip_line(int width, int height, int* x1, int* y1, int* x2, int* y2)
{
    int64_t ax = *x1;
    int64_t ay = *y1;
    int64_t bx = *x2;
    int64_t by = *y2;
    int inside = vizion_clip_line64(width, height, &ax, &ay, &bx, &by);
    *x1 = (int)ax;
    *y1 = (int)ay;
    *x2 = (int)bx;
    *y2 = (int)by;
    return inside;
}

static void vizion_plot(uint8_t* img, int width, int height, int x, int y)
{
    if ((unsigned)x < (unsigned)width && (unsigned)y < (unsigned)height)
        img[(size_t)y * (size_t)width + x] = 255;
}

/* OpenCV LINE_8：八連通、由左往右的 Bresenham。 */
static void vizion_draw_line(uint8_t* img, int width, int height, int x1, int y1, int x2, int y2)
{
    int pt1x = x1;
    int pt1y = y1;
    int pt2x = x2;
    int pt2y = y2;
    int delta_x = 1;
    int delta_y = 1;
    int dx;
    int dy;
    int vert;
    int err;
    int plusDelta;
    int minusDelta;
    int minusShift;
    int plusShift;
    int minusStep;
    int plusStep;
    int count;
    int i;
    int px;
    int py;
    if ((unsigned)pt1x >= (unsigned)width || (unsigned)pt2x >= (unsigned)width
        || (unsigned)pt1y >= (unsigned)height || (unsigned)pt2y >= (unsigned)height) {
        if (!vizion_clip_line(width, height, &pt1x, &pt1y, &pt2x, &pt2y))
            return;
    }
    dx = pt2x - pt1x;
    dy = pt2y - pt1y;
    if (dx < 0) {
        dx = -dx;
        dy = -dy;
        pt1x = pt2x;
        pt1y = pt2y;
    }
    if (dy < 0) {
        dy = -dy;
        delta_y = -1;
    }
    vert = dy > dx;
    if (vert) {
        int swap = dx;
        dx = dy;
        dy = swap;
        swap = delta_x;
        delta_x = delta_y;
        delta_y = swap;
    }
    err = dx - (dy + dy);
    plusDelta = dx + dx;
    minusDelta = -(dy + dy);
    minusShift = delta_x;
    plusShift = 0;
    minusStep = 0;
    plusStep = delta_y;
    count = dx + 1;
    if (vert) {
        int swap = plusStep;
        plusStep = plusShift;
        plusShift = swap;
        swap = minusStep;
        minusStep = minusShift;
        minusShift = swap;
    }
    px = pt1x;
    py = pt1y;
    for (i = 0; i < count; i++) {
        int mask;
        vizion_plot(img, width, height, px, py);
        mask = err < 0 ? -1 : 0;
        err += minusDelta + (plusDelta & mask);
        px += minusShift + (plusShift & mask);
        py += minusStep + (plusStep & mask);
    }
}

/* OpenCV Line2：固定小數點線段，給凸多邊形描邊。 */
static void vizion_draw_line2(uint8_t* img, int width, int height, int64_t x1, int64_t y1, int64_t x2, int64_t y2)
{
    int64_t dx;
    int64_t dy;
    int ecount;
    int64_t ax;
    int64_t ay;
    int64_t i;
    int64_t j;
    int64_t x_step;
    int64_t y_step;
    int64_t size_w = ((int64_t)width) << XY_SHIFT;
    int64_t size_h = ((int64_t)height) << XY_SHIFT;
    if (!vizion_clip_line64(size_w, size_h, &x1, &y1, &x2, &y2))
        return;
    dx = x2 - x1;
    dy = y2 - y1;
    j = dx < 0 ? -1 : 0;
    ax = (dx ^ j) - j;
    i = dy < 0 ? -1 : 0;
    ay = (dy ^ i) - i;
    if (ax > ay) {
        dy = (dy ^ j) - j;
        x1 ^= x2 & j;
        x2 ^= x1 & j;
        x1 ^= x2 & j;
        y1 ^= y2 & j;
        y2 ^= y1 & j;
        y1 ^= y2 & j;
        x_step = XY_ONE;
        y_step = dy * (1 << XY_SHIFT) / (ax | 1);
        ecount = (int)((x2 - x1) >> XY_SHIFT);
    } else {
        dx = (dx ^ i) - i;
        x1 ^= x2 & i;
        x2 ^= x1 & i;
        x1 ^= x2 & i;
        y1 ^= y2 & i;
        y2 ^= y1 & i;
        y1 ^= y2 & i;
        x_step = dx * (1 << XY_SHIFT) / (ay | 1);
        y_step = XY_ONE;
        ecount = (int)((y2 - y1) >> XY_SHIFT);
    }
    x1 += (XY_ONE >> 1);
    y1 += (XY_ONE >> 1);
    vizion_plot(img, width, height, (int)((x2 + (XY_ONE >> 1)) >> XY_SHIFT), (int)((y2 + (XY_ONE >> 1)) >> XY_SHIFT));
    if (ax > ay) {
        x1 >>= XY_SHIFT;
        while (ecount >= 0) {
            vizion_plot(img, width, height, (int)x1, (int)(y1 >> XY_SHIFT));
            x1++;
            y1 += y_step;
            ecount--;
        }
    } else {
        y1 >>= XY_SHIFT;
        while (ecount >= 0) {
            vizion_plot(img, width, height, (int)(x1 >> XY_SHIFT), (int)y1);
            x1 += x_step;
            y1++;
            ecount--;
        }
    }
}

static void vizion_sincos(int angle, float* cosval, float* sinval)
{
    angle += (angle < 0 ? 360 : 0);
    if (angle < 0)
        angle = 0;
    if (angle > 450)
        angle = 450;
    *sinval = vizion_sin_table[angle];
    *cosval = vizion_sin_table[450 - angle];
}

/* OpenCV ellipse2Poly：用正弦表取樣橢圓弧。 */
static int vizion_ellipse2poly(double center_x, double center_y, double axes_w, double axes_h, int angle, int arc_start, int arc_end, int delta, double* out_x, double* out_y, int capacity)
{
    float alpha;
    float beta;
    int i;
    int n = 0;
    while (angle < 0)
        angle += 360;
    while (angle > 360)
        angle -= 360;
    if (arc_start > arc_end) {
        i = arc_start;
        arc_start = arc_end;
        arc_end = i;
    }
    while (arc_start < 0) {
        arc_start += 360;
        arc_end += 360;
    }
    while (arc_end > 360) {
        arc_end -= 360;
        arc_start -= 360;
    }
    if (arc_end - arc_start > 360) {
        arc_start = 0;
        arc_end = 360;
    }
    vizion_sincos(angle, &alpha, &beta);
    for (i = arc_start; i < arc_end + delta; i += delta) {
        double x;
        double y;
        int sample = i;
        if (sample > arc_end)
            sample = arc_end;
        if (sample < 0)
            sample += 360;
        if (sample < 0)
            sample = 0;
        if (sample > 360)
            sample = 360;
        x = axes_w * vizion_sin_table[450 - sample];
        y = axes_h * vizion_sin_table[sample];
        if (n >= capacity)
            return -1;
        out_x[n] = center_x + x * alpha - y * beta;
        out_y[n] = center_y + x * beta + y * alpha;
        n++;
    }
    if (n == 0)
        return -1;
    if (n == 1) {
        if (capacity < 2)
            return -1;
        out_x[0] = center_x;
        out_y[0] = center_y;
        out_x[1] = center_x;
        out_y[1] = center_y;
        n = 2;
    }
    return n;
}

/* OpenCV FillConvexPoly：完整橢圓用凸多邊形掃描填滿。 */
static void vizion_fill_convex_poly(uint8_t* img, int width, int height, const VizionPt64* v, int npts, int shift)
{
    struct {
        int idx;
        int di;
        int64_t x;
        int64_t dx;
        int ye;
    } edge[2];
    int delta = 1 << shift >> 1;
    int i;
    int y;
    int imin = 0;
    int edges = npts;
    int64_t xmin;
    int64_t xmax;
    int64_t ymin;
    int64_t ymax;
    VizionPt64 p0;
    int delta1 = XY_ONE >> 1;
    int delta2 = XY_ONE >> 1;
    if (npts <= 0)
        return;
    p0 = v[npts - 1];
    p0.x <<= XY_SHIFT - shift;
    p0.y <<= XY_SHIFT - shift;
    xmin = xmax = v[0].x;
    ymin = ymax = v[0].y;
    for (i = 0; i < npts; i++) {
        VizionPt64 p = v[i];
        if (p.y < ymin) {
            ymin = p.y;
            imin = i;
        }
        if (p.y > ymax)
            ymax = p.y;
        if (p.x > xmax)
            xmax = p.x;
        if (p.x < xmin)
            xmin = p.x;
        p.x <<= XY_SHIFT - shift;
        p.y <<= XY_SHIFT - shift;
        if (shift == 0) {
            vizion_draw_line(img, width, height, (int)(p0.x >> XY_SHIFT), (int)(p0.y >> XY_SHIFT), (int)(p.x >> XY_SHIFT), (int)(p.y >> XY_SHIFT));
        } else {
            vizion_draw_line2(img, width, height, p0.x, p0.y, p.x, p.y);
        }
        p0 = p;
    }
    xmin = (xmin + delta) >> shift;
    xmax = (xmax + delta) >> shift;
    ymin = (ymin + delta) >> shift;
    ymax = (ymax + delta) >> shift;
    if (npts < 3 || (int)xmax < 0 || (int)ymax < 0 || (int)xmin >= width || (int)ymin >= height)
        return;
    if (ymax > height - 1)
        ymax = height - 1;
    edge[0].idx = edge[1].idx = imin;
    edge[0].ye = edge[1].ye = y = (int)ymin;
    edge[0].di = 1;
    edge[1].di = npts - 1;
    edge[0].x = edge[1].x = -XY_ONE;
    edge[0].dx = edge[1].dx = 0;
    do {
        for (i = 0; i < 2; i++) {
            if (y >= edge[i].ye) {
                int idx0 = edge[i].idx;
                int di = edge[i].di;
                int idx = idx0 + di;
                int ty = 0;
                if (idx >= npts)
                    idx -= npts;
                for (; edges-- > 0;) {
                    ty = (int)((v[idx].y + delta) >> shift);
                    if (ty > y) {
                        int64_t xs = v[idx0].x;
                        int64_t xe = v[idx].x;
                        if (shift != XY_SHIFT) {
                            xs <<= XY_SHIFT - shift;
                            xe <<= XY_SHIFT - shift;
                        }
                        edge[i].ye = ty;
                        edge[i].dx = ((xe - xs) * 2 + ((int64_t)ty - y)) / (2 * ((int64_t)ty - y));
                        edge[i].x = xs;
                        edge[i].idx = idx;
                        break;
                    }
                    idx0 = idx;
                    idx += di;
                    if (idx >= npts)
                        idx -= npts;
                }
            }
        }
        if (edges < 0)
            break;
        if (y >= 0) {
            int left = 0;
            int right = 1;
            int xx1;
            int xx2;
            if (edge[0].x > edge[1].x) {
                left = 1;
                right = 0;
            }
            xx1 = (int)((edge[left].x + delta1) >> XY_SHIFT);
            xx2 = (int)((edge[right].x + delta2) >> XY_SHIFT);
            if (xx2 >= 0 && xx1 < width) {
                int x;
                if (xx1 < 0)
                    xx1 = 0;
                if (xx2 >= width)
                    xx2 = width - 1;
                for (x = xx1; x <= xx2; x++)
                    img[(size_t)y * (size_t)width + x] = 255;
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
    } while (++y <= (int)ymax);
}

static int vizion_cmp_edges(const void* left, const void* right)
{
    const VizionPolyEdge* e1 = (const VizionPolyEdge*)left;
    const VizionPolyEdge* e2 = (const VizionPolyEdge*)right;
    if (e1->y0 != e2->y0)
        return e1->y0 < e2->y0 ? -1 : 1;
    if (e1->x != e2->x)
        return e1->x < e2->x ? -1 : 1;
    if (e1->dx != e2->dx)
        return e1->dx < e2->dx ? -1 : 1;
    return 0;
}

/* OpenCV 5 CollectPolyEdges：先描邊，再依裁切後的端點建立掃描邊。 */
static int vizion_collect_poly_edges(uint8_t* img, int width, int height, const VizionPt64* v, int count, VizionPolyEdge* edges, int* edge_count, int shift)
{
    int i;
    int delta = (1 << shift) >> 1;
    VizionPt64 pt0 = v[count - 1];
    VizionPt64 pt1;
    int n = 0;
    pt0.x = pt0.x << (XY_SHIFT - shift);
    pt0.y = (pt0.y + delta) >> shift;
    for (i = 0; i < count; i++) {
        VizionPt64 t0;
        VizionPt64 t1;
        VizionPt64 pt0c;
        VizionPt64 pt1c;
        VizionPolyEdge edge;
        pt1 = v[i];
        pt1.x = pt1.x << (XY_SHIFT - shift);
        pt1.y = (pt1.y + delta) >> shift;
        pt0c = pt0;
        pt1c = pt1;
        t0.y = pt0.y;
        t1.y = pt1.y;
        t0.x = (pt0.x + (XY_ONE >> 1)) >> XY_SHIFT;
        t1.x = (pt1.x + (XY_ONE >> 1)) >> XY_SHIFT;
        vizion_draw_line(img, width, height, (int)t0.x, (int)t0.y, (int)t1.x, (int)t1.y);
        if ((unsigned)t0.x >= (unsigned)width || (unsigned)t1.x >= (unsigned)width
            || (unsigned)t0.y >= (unsigned)height || (unsigned)t1.y >= (unsigned)height) {
            int x0 = (int)t0.x;
            int y0 = (int)t0.y;
            int x1 = (int)t1.x;
            int y1 = (int)t1.y;
            vizion_clip_line(width, height, &x0, &y0, &x1, &y1);
            t0.x = x0;
            t0.y = y0;
            t1.x = x1;
            t1.y = y1;
            if (t0.y != t1.y) {
                pt0c.y = t0.y;
                pt1c.y = t1.y;
            }
        }
        pt0c.x = t0.x << XY_SHIFT;
        pt1c.x = t1.x << XY_SHIFT;
        if (pt0.y != pt1.y) {
            edge.dx = (pt1c.x - pt0c.x) / (pt1c.y - pt0c.y);
            if (pt0.y < pt1.y) {
                edge.y0 = (int)pt0.y;
                edge.y1 = (int)pt1.y;
                edge.x = pt0c.x + (pt0.y - pt0c.y) * edge.dx;
            } else {
                edge.y0 = (int)pt1.y;
                edge.y1 = (int)pt0.y;
                edge.x = pt1c.x + (pt1.y - pt1c.y) * edge.dx;
            }
            edge.next = 0;
            if (edge.y0 < edge.y1)
                edges[n++] = edge;
        }
        pt0 = pt1;
    }
    *edge_count = n;
    return 0;
}

/* OpenCV 5 FillEdgeCollection：偶奇掃描，左端加上 XY_ONE-1 再右移。 */
static void vizion_fill_edge_collection(uint8_t* img, int width, int height, VizionPolyEdge* edges, int total)
{
    VizionPolyEdge tmp;
    int i;
    int y;
    VizionPolyEdge* e;
    int y_max = INT_MIN;
    int y_min = INT_MAX;
    int64_t x_max = (int64_t)0xFFFFFFFFFFFFFFFFull;
    int64_t x_min = 0x7FFFFFFFFFFFFFFFll;
    int delta = XY_ONE - 1;
    if (total < 2)
        return;
    for (i = 0; i < total; i++) {
        int64_t x1 = edges[i].x + (edges[i].y1 - edges[i].y0) * edges[i].dx;
        if (edges[i].y0 < y_min)
            y_min = edges[i].y0;
        if (edges[i].y1 > y_max)
            y_max = edges[i].y1;
        if (edges[i].x < x_min)
            x_min = edges[i].x;
        if (edges[i].x > x_max)
            x_max = edges[i].x;
        if (x1 < x_min)
            x_min = x1;
        if (x1 > x_max)
            x_max = x1;
    }
    if (y_max < 0 || y_min >= height || x_max < 0 || x_min >= ((int64_t)width << XY_SHIFT))
        return;
    qsort(edges, (size_t)total, sizeof(VizionPolyEdge), vizion_cmp_edges);
    tmp.y0 = INT_MAX;
    tmp.y1 = 0;
    tmp.x = 0;
    tmp.dx = 0;
    tmp.next = 0;
    edges[total] = tmp;
    i = 0;
    e = &edges[i];
    if (y_max > height)
        y_max = height;
    for (y = e->y0; y < y_max; y++) {
        VizionPolyEdge* last;
        VizionPolyEdge* prelast;
        VizionPolyEdge* keep_prelast;
        int draw = 0;
        int clipline = y < 0;
        prelast = &tmp;
        last = tmp.next;
        while (last || e->y0 == y) {
            if (last && last->y1 == y) {
                prelast->next = last->next;
                last = last->next;
                continue;
            }
            keep_prelast = prelast;
            if (last && (e->y0 > y || last->x < e->x)) {
                prelast = last;
                last = last->next;
            } else if (i < total) {
                prelast->next = e;
                e->next = last;
                prelast = e;
                e = &edges[++i];
            } else {
                break;
            }
            if (draw) {
                if (!clipline) {
                    int x1;
                    int x2;
                    if (keep_prelast->x > prelast->x) {
                        x1 = (int)((prelast->x + delta) >> XY_SHIFT);
                        x2 = (int)(keep_prelast->x >> XY_SHIFT);
                    } else {
                        x1 = (int)((keep_prelast->x + delta) >> XY_SHIFT);
                        x2 = (int)(prelast->x >> XY_SHIFT);
                    }
                    if (x1 < width && x2 >= 0) {
                        int x;
                        if (x1 < 0)
                            x1 = 0;
                        if (x2 >= width)
                            x2 = width - 1;
                        for (x = x1; x <= x2; x++)
                            img[(size_t)y * (size_t)width + x] = 255;
                    }
                }
                keep_prelast->x += keep_prelast->dx;
                prelast->x += prelast->dx;
            }
            draw ^= 1;
        }
        keep_prelast = 0;
        do {
            VizionPolyEdge* last_exchange = 0;
            prelast = &tmp;
            last = tmp.next;
            while (last != keep_prelast && last->next != 0) {
                VizionPolyEdge* te = last->next;
                if (last->x > te->x) {
                    prelast->next = te;
                    last->next = te->next;
                    te->next = last;
                    prelast = te;
                    last_exchange = prelast;
                } else {
                    prelast = last;
                    last = te;
                }
            }
            if (last_exchange == 0)
                break;
            keep_prelast = last_exchange;
        } while (keep_prelast != tmp.next && keep_prelast != &tmp);
    }
}

/* OpenCV EllipseEx：完整橢圓走凸包填色，部分弧加上圓心後做多邊形掃描。 */
static int vizion_ellipse_ex(uint8_t* img, int width, int height, int64_t center_x, int64_t center_y, int64_t axes_w, int64_t axes_h, int angle, int arc_start, int arc_end)
{
    int64_t max_axis;
    int delta;
    int sample_cap;
    double* raw_x;
    double* raw_y;
    VizionPt64* pts;
    int raw_n;
    int n = 0;
    int i;
    VizionPt64 prev;
    if (axes_w < 0)
        axes_w = -axes_w;
    if (axes_h < 0)
        axes_h = -axes_h;
    max_axis = axes_w > axes_h ? axes_w : axes_h;
    delta = (int)((max_axis + (XY_ONE >> 1)) >> XY_SHIFT);
    delta = delta < 3 ? 90 : delta < 10 ? 30 : delta < 15 ? 18 : 5;
    sample_cap = 360 / (delta > 0 ? delta : 1) + 8;
    raw_x = (double*)malloc((size_t)sample_cap * sizeof(double));
    raw_y = (double*)malloc((size_t)sample_cap * sizeof(double));
    pts = (VizionPt64*)malloc((size_t)(sample_cap + 2) * sizeof(VizionPt64));
    if (!raw_x || !raw_y || !pts) {
        free(raw_x);
        free(raw_y);
        free(pts);
        return -1;
    }
    raw_n = vizion_ellipse2poly((double)center_x, (double)center_y, (double)axes_w, (double)axes_h, angle, arc_start, arc_end, delta, raw_x, raw_y, sample_cap);
    if (raw_n < 0) {
        free(raw_x);
        free(raw_y);
        free(pts);
        return -1;
    }
    prev.x = (int64_t)0xFFFFFFFFFFFFFFFFull;
    prev.y = (int64_t)0xFFFFFFFFFFFFFFFFull;
    for (i = 0; i < raw_n; i++) {
        VizionPt64 pt;
        pt.x = ((int64_t)vizion_round_even_int(raw_x[i] / (double)XY_ONE)) << XY_SHIFT;
        pt.y = ((int64_t)vizion_round_even_int(raw_y[i] / (double)XY_ONE)) << XY_SHIFT;
        pt.x += vizion_round_even_int(raw_x[i] - (double)pt.x);
        pt.y += vizion_round_even_int(raw_y[i] - (double)pt.y);
        if (pt.x != prev.x || pt.y != prev.y) {
            pts[n++] = pt;
            prev = pt;
        }
    }
    if (n <= 1) {
        pts[0].x = center_x;
        pts[0].y = center_y;
        pts[1] = pts[0];
        n = 2;
    }
    if (arc_end - arc_start >= 360) {
        vizion_fill_convex_poly(img, width, height, pts, n, XY_SHIFT);
    } else {
        VizionPolyEdge* edges;
        int edge_count = 0;
        pts[n].x = center_x;
        pts[n].y = center_y;
        n++;
        edges = (VizionPolyEdge*)malloc((size_t)(n + 1) * sizeof(VizionPolyEdge));
        if (!edges) {
            free(raw_x);
            free(raw_y);
            free(pts);
            return -1;
        }
        vizion_collect_poly_edges(img, width, height, pts, n, edges, &edge_count, XY_SHIFT);
        vizion_fill_edge_collection(img, width, height, edges, edge_count);
        free(edges);
    }
    free(raw_x);
    free(raw_y);
    free(pts);
    return 0;
}

static void vizion_fill_disk(uint8_t* mask, int width, int height, int row, int column, int radius)
{
    int64_t radius_sq = (int64_t)radius * (int64_t)radius;
    int r;
    for (r = -radius; r <= radius; r++) {
        int y = row + r;
        int x;
        if ((unsigned)y >= (unsigned)height)
            continue;
        for (x = -radius; x <= radius; x++) {
            int c = column + x;
            if ((unsigned)c < (unsigned)width && (int64_t)r * r + (int64_t)x * x <= radius_sq)
                mask[(size_t)y * (size_t)width + c] = 255;
        }
    }
}

static int vizion_angle_sweep(double start, double end, double* sweep)
{
    double value;
    if (!vizion_finite(start) || !vizion_finite(end))
        return -1;
    value = end - start;
    if (!vizion_finite(value))
        return -1;
    while (value < 0)
        value += 2.0 * 3.14159265358979323846;
    while (value > 2.0 * 3.14159265358979323846)
        value -= 2.0 * 3.14159265358979323846;
    *sweep = value;
    return 0;
}

/* 把最大外輪廓收成多邊形，點序和 OpenCV approxPolyDP 相同。 */
int vizion_region_polygon(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double tolerance,
    int* out_rows, int* out_columns, int capacity, int* written)
{
    int* contour_rows = 0;
    int* contour_cols = 0;
    int* approx_rows = 0;
    int* approx_cols = 0;
    int contour_n = 0;
    int approx_n;
    int code;
    int i;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (!vizion_finite(tolerance) || tolerance < 0.0)
        return -1;
    if (capacity < 0)
        return -1;
    code = vizion_region_contour(rows, columns, lengths, count, width, height, 0, 0, 0, &contour_n);
    if (code != 0)
        return code;
    if (contour_n == 0) {
        *written = 0;
        return 0;
    }
    contour_rows = (int*)malloc((size_t)contour_n * sizeof(int));
    contour_cols = (int*)malloc((size_t)contour_n * sizeof(int));
    approx_rows = (int*)malloc((size_t)contour_n * sizeof(int));
    approx_cols = (int*)malloc((size_t)contour_n * sizeof(int));
    if (!contour_rows || !contour_cols || !approx_rows || !approx_cols) {
        free(contour_rows);
        free(contour_cols);
        free(approx_rows);
        free(approx_cols);
        return -1;
    }
    code = vizion_region_contour(rows, columns, lengths, count, width, height, contour_rows, contour_cols, contour_n, &contour_n);
    if (code != 0) {
        free(contour_rows);
        free(contour_cols);
        free(approx_rows);
        free(approx_cols);
        return code;
    }
    approx_n = vizion_approx_poly_dp(contour_cols, contour_rows, contour_n, approx_cols, approx_rows, 1, tolerance);
    if (approx_n < 0) {
        free(contour_rows);
        free(contour_cols);
        free(approx_rows);
        free(approx_cols);
        return -1;
    }
    if (!out_rows || !out_columns) {
        *written = approx_n;
        free(contour_rows);
        free(contour_cols);
        free(approx_rows);
        free(approx_cols);
        return 0;
    }
    if (capacity < approx_n) {
        free(contour_rows);
        free(contour_cols);
        free(approx_rows);
        free(approx_cols);
        return -2;
    }
    for (i = 0; i < approx_n; i++) {
        out_rows[i] = approx_rows[i];
        out_columns[i] = approx_cols[i];
    }
    *written = approx_n;
    free(contour_rows);
    free(contour_cols);
    free(approx_rows);
    free(approx_cols);
    return 0;
}

/* 依 OpenCV 圓或橢圓掃描畫扇形，角度是弳度，0 朝右、正向順時針。 */
int vizion_region_gen_circle_sector(
    double row, double column, double radius, double start_angle, double end_angle,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int center_row;
    int center_col;
    int size;
    double sweep;
    int code;
    if (!written || !vizion_canvas_ok(width, height))
        return -1;
    center_row = vizion_round_even_int(row);
    center_col = vizion_round_even_int(column);
    size = vizion_round_even_int(radius);
    if (center_row == INT_MIN || center_col == INT_MIN || size == INT_MIN)
        return -1;
    if (size < 0)
        return -1;
    if (vizion_angle_sweep(start_angle, end_angle, &sweep) != 0)
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    if (sweep > 1e-8) {
        if (size == 0 || sweep >= 2.0 * 3.14159265358979323846 - 1e-6) {
            vizion_fill_disk(mask, width, height, center_row, center_col, size);
        } else {
            int start_deg = vizion_round_even_int(start_angle * 180.0 / 3.14159265358979323846);
            int end_deg = vizion_round_even_int((start_angle + sweep) * 180.0 / 3.14159265358979323846);
            if (start_deg == INT_MIN || end_deg == INT_MIN) {
                free(mask);
                return -1;
            }
            if (vizion_ellipse_ex(mask, width, height, ((int64_t)center_col) << XY_SHIFT, ((int64_t)center_row) << XY_SHIFT,
                    ((int64_t)size) << XY_SHIFT, ((int64_t)size) << XY_SHIFT, 0, start_deg, end_deg) != 0) {
                free(mask);
                return -1;
            }
        }
    }
    code = vizion_copy_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 橢圓扇形用 OpenCV ellipse 掃描，整圈也不改走圓。 */
int vizion_region_gen_ellipse_sector(
    double row, double column, double phi, double radius1, double radius2, double start_angle, double end_angle,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int center_row;
    int center_col;
    int axes1;
    int axes2;
    int angle;
    double sweep;
    int start_deg;
    int end_deg;
    int code;
    if (!written || !vizion_canvas_ok(width, height))
        return -1;
    if (!vizion_finite(radius1) || !vizion_finite(radius2) || radius1 <= 0.0 || radius2 <= 0.0)
        return -1;
    if (!vizion_finite(phi))
        return -1;
    center_row = vizion_round_even_int(row);
    center_col = vizion_round_even_int(column);
    axes1 = vizion_round_even_int(radius1);
    axes2 = vizion_round_even_int(radius2);
    angle = vizion_round_even_int(phi * 180.0 / 3.14159265358979323846);
    if (center_row == INT_MIN || center_col == INT_MIN || axes1 == INT_MIN || axes2 == INT_MIN || angle == INT_MIN)
        return -1;
    if (axes1 < 1)
        axes1 = 1;
    if (axes2 < 1)
        axes2 = 1;
    if (vizion_angle_sweep(start_angle, end_angle, &sweep) != 0)
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    if (sweep > 1e-8) {
        if (sweep >= 2.0 * 3.14159265358979323846 - 1e-6) {
            start_deg = 0;
            end_deg = 360;
        } else {
            start_deg = vizion_round_even_int(start_angle * 180.0 / 3.14159265358979323846);
            end_deg = vizion_round_even_int((start_angle + sweep) * 180.0 / 3.14159265358979323846);
            if (start_deg == INT_MIN || end_deg == INT_MIN) {
                free(mask);
                return -1;
            }
        }
        if (vizion_ellipse_ex(mask, width, height, ((int64_t)center_col) << XY_SHIFT, ((int64_t)center_row) << XY_SHIFT,
                ((int64_t)axes1) << XY_SHIFT, ((int64_t)axes2) << XY_SHIFT, angle, start_deg, end_deg) != 0) {
            free(mask);
            return -1;
        }
    }
    code = vizion_copy_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 合成後檢查第一個區域是否完全落在第二個裡面。空區域算被包含。 */
int vizion_region_subset(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* subset)
{
    uint8_t* first;
    uint8_t* second;
    int pixels;
    int index;
    if (!subset || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows1, columns1, lengths1, count1) || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    first = (uint8_t*)malloc((size_t)pixels);
    second = (uint8_t*)malloc((size_t)pixels);
    if (!first || !second) {
        free(first);
        free(second);
        return -1;
    }
    vizion_fill_mask(first, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(second, width, height, rows2, columns2, lengths2, count2);
    *subset = 1;
    for (index = 0; index < pixels; index++) {
        if (first[index] && !second[index]) {
            *subset = 0;
            break;
        }
    }
    free(first);
    free(second);
    return 0;
}

/* 合成後比較兩個區域的像素是否完全相同。 */
int vizion_region_equal(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* equal)
{
    uint8_t* first;
    uint8_t* second;
    int pixels;
    if (!equal || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows1, columns1, lengths1, count1) || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    first = (uint8_t*)malloc((size_t)pixels);
    second = (uint8_t*)malloc((size_t)pixels);
    if (!first || !second) {
        free(first);
        free(second);
        return -1;
    }
    vizion_fill_mask(first, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(second, width, height, rows2, columns2, lengths2, count2);
    *equal = memcmp(first, second, (size_t)pixels) == 0;
    free(first);
    free(second);
    return 0;
}

/* 把一個物件塗成指定標籤，後面的物件會蓋掉重疊處。 */
int vizion_region_paint_label(
    uint8_t* labels, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count, int label)
{
    int index;
    if (!labels || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (label < 1 || label > 255)
        return -1;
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
            labels[(size_t)row * (size_t)width + start + step] = (uint8_t)label;
    }
    return 0;
}

/* 每個非零灰階收成一個物件，依灰階由小到大。 */
int vizion_label_to_region(
    const uint8_t* gray, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths,
    int* out_offsets, int* out_counts,
    int run_capacity, int object_capacity,
    int* written, int* objects)
{
    int present[256];
    int value;
    int object_n = 0;
    int run_n = 0;
    uint8_t* mask;
    if (!written || !objects || !gray || !vizion_canvas_ok(width, height))
        return -1;
    memset(present, 0, sizeof(present));
    for (value = 0; value < width * height; value++) {
        if (gray[value])
            present[gray[value]] = 1;
    }
    for (value = 1; value < 256; value++) {
        if (present[value])
            object_n++;
    }
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    for (value = 1; value < 256; value++) {
        int index;
        int need = 0;
        if (!present[value])
            continue;
        for (index = 0; index < width * height; index++)
            mask[index] = gray[index] == (uint8_t)value ? 255 : 0;
        if (vizion_threshold_runs(mask, width, height, 1, 255, 0, 0, 0, 0, &need) != 0) {
            free(mask);
            return -1;
        }
        run_n += need;
    }
    if (!out_rows || !out_columns || !out_lengths || !out_offsets || !out_counts) {
        *written = run_n;
        *objects = object_n;
        free(mask);
        return 0;
    }
    if (run_capacity < run_n || object_capacity < object_n) {
        free(mask);
        return -2;
    }
    run_n = 0;
    object_n = 0;
    for (value = 1; value < 256; value++) {
        int index;
        int need = 0;
        if (!present[value])
            continue;
        for (index = 0; index < width * height; index++)
            mask[index] = gray[index] == (uint8_t)value ? 255 : 0;
        if (vizion_threshold_runs(mask, width, height, 1, 255, out_rows + run_n, out_columns + run_n, out_lengths + run_n, run_capacity - run_n, &need) != 0) {
            free(mask);
            return -1;
        }
        out_offsets[object_n] = run_n;
        out_counts[object_n] = need;
        run_n += need;
        object_n++;
    }
    *written = run_n;
    *objects = object_n;
    free(mask);
    return 0;
}

/* 軸對齊外接框。空區域回傳失敗。 */
int vizion_region_box(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* row1, int* column1, int* row2, int* column2)
{
    uint8_t* mask;
    int row;
    int col;
    int found = 0;
    if (!row1 || !column1 || !row2 || !column2 || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    *row1 = height;
    *column1 = width;
    *row2 = -1;
    *column2 = -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            found = 1;
            if (row < *row1)
                *row1 = row;
            if (row > *row2)
                *row2 = row;
            if (col < *column1)
                *column1 = col;
            if (col > *column2)
                *column2 = col;
        }
    }
    free(mask);
    return found ? 0 : -1;
}

/* 外接框方位：邊貼著不算。direction 0 left、1 right、2 above、3 below。 */
int vizion_spatial_hit(
    int row1, int column1, int row2, int column2,
    int ref_row1, int ref_column1, int ref_row2, int ref_column2,
    int direction, int* hit)
{
    if (!hit || direction < 0 || direction > 3)
        return -1;
    if (direction == 0)
        *hit = column2 < ref_column1;
    else if (direction == 1)
        *hit = column1 > ref_column2;
    else if (direction == 2)
        *hit = row2 < ref_row1;
    else
        *hit = row1 > ref_row2;
    return 0;
}

/* 自測多邊形頂點、扇形面積、包含、標籤與方位邊界。 */
int vizion_region_sector_selftest(void)
{
    int rows[6] = {2, 3, 4, 5, 6, 7};
    int cols[6] = {2, 2, 2, 2, 2, 2};
    int lens[6] = {6, 6, 6, 6, 6, 6};
    int out_rows[64];
    int out_cols[64];
    int out_lens[64];
    int written;
    int subset;
    int equal;
    int hit;
    int row1;
    int col1;
    int row2;
    int col2;
    uint8_t labels[16];
    int offsets[4];
    int counts[4];
    int objects;
    /* 6×6 方塊近似後應只剩四個角。 */
    if (vizion_region_polygon(rows, cols, lens, 6, 12, 12, 2.0, out_rows, out_cols, 64, &written) != 0 || written != 4)
        return 1;
    if (out_rows[0] != 2 || out_cols[0] != 2 || out_rows[1] != 7 || out_cols[1] != 2
        || out_rows[2] != 7 || out_cols[2] != 7 || out_rows[3] != 2 || out_cols[3] != 7)
        return 2;
    if (vizion_region_polygon(rows, cols, lens, 6, 12, 12, -1.0, out_rows, out_cols, 64, &written) == 0)
        return 3;
    if (vizion_region_polygon(0, 0, 0, 0, 8, 8, 1.0, out_rows, out_cols, 64, &written) != 0 || written != 0)
        return 4;
    if (vizion_region_gen_circle_sector(20, 20, 10, 0.0, 1.5707963267948966, 48, 48, out_rows, out_cols, out_lens, 64, &written) != 0)
        return 5;
    {
        uint8_t mask[48 * 48];
        int area;
        memset(mask, 0, sizeof(mask));
        vizion_fill_mask(mask, 48, 48, out_rows, out_cols, out_lens, written);
        area = vizion_mask_area(mask, 48 * 48);
        if (area != 98 || !mask[20 * 48 + 20] || !mask[20 * 48 + 30] || !mask[30 * 48 + 20] || mask[20 * 48 + 10] || mask[10 * 48 + 20])
            return 6;
    }
    if (vizion_region_gen_circle_sector(20, 20, 10, 0.0, 0.0, 48, 48, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 0)
        return 7;
    if (vizion_region_gen_circle_sector(20, 20, -1, 0.0, 1.0, 48, 48, out_rows, out_cols, out_lens, 64, &written) == 0)
        return 8;
    if (vizion_region_gen_circle_sector(20, 20, 10, 0.0, 6.283185307179586, 48, 48, out_rows, out_cols, out_lens, 64, &written) != 0)
        return 9;
    {
        uint8_t mask[48 * 48];
        vizion_fill_mask(mask, 48, 48, out_rows, out_cols, out_lens, written);
        if (vizion_mask_area(mask, 48 * 48) != 317)
            return 10;
    }
    if (vizion_region_gen_circle_sector(20, 20, 10, 6.1086523819801535, 0.3490658503988659, 48, 48, out_rows, out_cols, out_lens, 64, &written) != 0)
        return 21;
    {
        uint8_t mask[48 * 48];
        vizion_fill_mask(mask, 48, 48, out_rows, out_cols, out_lens, written);
        if (vizion_mask_area(mask, 48 * 48) != 38)
            return 22;
    }
    if (vizion_region_gen_ellipse_sector(20, 20, 0.0, 16, 8, 0.0, 1.5707963267948966, 48, 48, out_rows, out_cols, out_lens, 64, &written) != 0)
        return 11;
    {
        uint8_t mask[48 * 48];
        vizion_fill_mask(mask, 48, 48, out_rows, out_cols, out_lens, written);
        if (vizion_mask_area(mask, 48 * 48) != 124 || !mask[20 * 48 + 36] || !mask[28 * 48 + 20])
            return 12;
    }
    if (vizion_region_subset(rows, cols, lens, 6, rows, cols, lens, 6, 12, 12, &subset) != 0 || subset != 1)
        return 13;
    if (vizion_region_equal(rows, cols, lens, 6, rows, cols, lens, 6, 12, 12, &equal) != 0 || equal != 1)
        return 14;
    if (vizion_region_subset(0, 0, 0, 0, rows, cols, lens, 6, 12, 12, &subset) != 0 || subset != 1)
        return 15;
    memset(labels, 0, sizeof(labels));
    labels[0] = 2;
    labels[5] = 2;
    labels[10] = 1;
    if (vizion_label_to_region(labels, 4, 4, out_rows, out_cols, out_lens, offsets, counts, 16, 4, &written, &objects) != 0 || objects != 2)
        return 17;
    if (counts[0] < 1 || labels[10] != 1)
        return 17;
    if (vizion_region_box(rows, cols, lens, 6, 12, 12, &row1, &col1, &row2, &col2) != 0 || row1 != 2 || col1 != 2 || row2 != 7 || col2 != 7)
        return 18;
    if (vizion_spatial_hit(2, 0, 4, 1, 2, 2, 4, 4, 0, &hit) != 0 || hit != 1)
        return 19;
    if (vizion_spatial_hit(2, 0, 4, 2, 2, 2, 4, 4, 0, &hit) != 0 || hit != 0)
        return 20;
    return 0;
}
