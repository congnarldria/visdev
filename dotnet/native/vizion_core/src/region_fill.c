#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 點測試、OpenCV 5 多邊形填色、輪廓填滿、去雜點與無限直線。掃描與填色走純量。 */

#define VIZION_XY_SHIFT 16
#define VIZION_XY_ONE (1 << VIZION_XY_SHIFT)

typedef struct vizion_poly_edge {
    int y0;
    int y1;
    int64_t x;
    int64_t dx;
    int next;
} vizion_poly_edge;

/* 畫布寬高至少 1，且像素數不能讓整數溢位。 */
static int vizion_canvas_ok(int width, int height)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    return 1;
}

/* 行程個數合法時，非空行程必須帶齊列、行與長度。 */
static int vizion_runs_ok(const int* rows, const int* columns, const int* lengths, int count)
{
    if (count < 0)
        return 0;
    if (count == 0)
        return 1;
    return rows && columns && lengths;
}

/* 物件或輪廓行程必須首尾相接，總段數要剛好等於打包長度。 */
static int vizion_pack_ok(const int* offsets, const int* counts, int objects, int run_count)
{
    int index;
    int cursor = 0;
    if (!offsets || !counts || objects < 1)
        return 0;
    for (index = 0; index < objects; index++) {
        if (counts[index] < 0 || offsets[index] != cursor)
            return 0;
        if (counts[index] > run_count - cursor)
            return 0;
        cursor += counts[index];
    }
    return cursor == run_count;
}

/* 有限數字才能參與座標與角度。 */
static int vizion_finite(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

/* Python round：剛好一半時取偶數。 */
static int vizion_round_even(double value, int* out)
{
    double base;
    double frac;
    long long whole;
    if (!out || !vizion_finite(value))
        return -1;
    if (value > (double)INT_MAX - 1.0 || value < (double)INT_MIN + 1.0)
        return -1;
    base = floor(value);
    frac = value - base;
    whole = (long long)base;
    if (frac > 0.5)
        whole += 1;
    else if (frac == 0.5 && (whole % 2 != 0))
        whole += 1;
    if (whole > INT_MAX || whole < INT_MIN)
        return -1;
    *out = (int)whole;
    return 0;
}

/* 把行程塗成 0/255 遮罩，越界的列與行先裁掉。 */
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

/* 遮罩收成水平行程。 */
static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

/* Cohen–Sutherland 裁線，交點用向零取整，與 OpenCV 5 相同。 */
static int vizion_clip_line(int width, int height, int* x1, int* y1, int* x2, int* y2)
{
    int c1;
    int c2;
    int64_t right;
    int64_t bottom;
    int64_t px1;
    int64_t py1;
    int64_t px2;
    int64_t py2;
    if (!x1 || !y1 || !x2 || !y2 || width <= 0 || height <= 0)
        return 0;
    right = (int64_t)width - 1;
    bottom = (int64_t)height - 1;
    px1 = *x1;
    py1 = *y1;
    px2 = *x2;
    py2 = *y2;
    c1 = (px1 < 0) + (px1 > right) * 2 + (py1 < 0) * 4 + (py1 > bottom) * 8;
    c2 = (px2 < 0) + (px2 > right) * 2 + (py2 < 0) * 4 + (py2 > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        int64_t a;
        if (c1 & 12) {
            a = c1 < 8 ? 0 : bottom;
            if (py2 == py1)
                return 0;
            px1 += (int64_t)((double)(a - py1) * (double)(px2 - px1) / (double)(py2 - py1));
            py1 = a;
            c1 = (px1 < 0) + (px1 > right) * 2;
        }
        if (c2 & 12) {
            a = c2 < 8 ? 0 : bottom;
            if (py2 == py1)
                return 0;
            px2 += (int64_t)((double)(a - py2) * (double)(px2 - px1) / (double)(py2 - py1));
            py2 = a;
            c2 = (px2 < 0) + (px2 > right) * 2;
        }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) {
                a = c1 == 1 ? 0 : right;
                if (px2 == px1)
                    return 0;
                py1 += (int64_t)((double)(a - px1) * (double)(py2 - py1) / (double)(px2 - px1));
                px1 = a;
            }
            if (c2) {
                a = c2 == 1 ? 0 : right;
                if (px2 == px1)
                    return 0;
                py2 += (int64_t)((double)(a - px2) * (double)(py2 - py1) / (double)(px2 - px1));
                px2 = a;
            }
        }
        c1 = (px1 < 0) + (px1 > right) * 2 + (py1 < 0) * 4 + (py1 > bottom) * 8;
        c2 = (px2 < 0) + (px2 > right) * 2 + (py2 < 0) * 4 + (py2 > bottom) * 8;
    }
    *x1 = (int)px1;
    *y1 = (int)py1;
    *x2 = (int)px2;
    *y2 = (int)py2;
    return (c1 | c2) == 0;
}

/* 八連通畫線，端點在畫布外時先裁切。 */
static void vizion_draw_line(uint8_t* mask, int width, int height, int x1, int y1, int x2, int y2)
{
    int delta_x = 1;
    int delta_y = 1;
    int dx;
    int dy;
    int vert;
    int err;
    int plus_delta;
    int minus_delta;
    int minus_shift;
    int plus_shift;
    int minus_step;
    int plus_step;
    int count;
    int step;
    int x;
    int y;
    if ((unsigned)x1 >= (unsigned)width || (unsigned)y1 >= (unsigned)height
        || (unsigned)x2 >= (unsigned)width || (unsigned)y2 >= (unsigned)height) {
        if (!vizion_clip_line(width, height, &x1, &y1, &x2, &y2))
            return;
    }
    dx = x2 - x1;
    dy = y2 - y1;
    if (dx < 0) {
        dx = -dx;
        dy = -dy;
        x1 = x2;
        y1 = y2;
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
    plus_delta = dx + dx;
    minus_delta = -(dy + dy);
    minus_shift = delta_x;
    plus_shift = 0;
    minus_step = 0;
    plus_step = delta_y;
    count = dx + 1;
    if (vert) {
        int swap = plus_step;
        plus_step = plus_shift;
        plus_shift = swap;
        swap = minus_step;
        minus_step = minus_shift;
        minus_shift = swap;
    }
    x = x1;
    y = y1;
    for (step = 0; step < count; step++) {
        int mask_bit;
        if ((unsigned)x < (unsigned)width && (unsigned)y < (unsigned)height)
            mask[(size_t)y * (size_t)width + x] = 255;
        mask_bit = err < 0 ? -1 : 0;
        err += minus_delta + (plus_delta & mask_bit);
        x += minus_shift + (plus_shift & mask_bit);
        y += minus_step + (plus_step & mask_bit);
    }
}

/* 依 y0、x、dx 排序邊，供掃描線使用。 */
static int vizion_edge_less(const vizion_poly_edge* left, const vizion_poly_edge* right)
{
    if (left->y0 != right->y0)
        return left->y0 < right->y0;
    if (left->x != right->x)
        return left->x < right->x;
    return left->dx < right->dx;
}

/* 對邊做穩定的插入排序，避免依賴平台 qsort。 */
static void vizion_sort_edges(vizion_poly_edge* edges, int count)
{
    int i;
    for (i = 1; i < count; i++) {
        vizion_poly_edge key = edges[i];
        int j = i - 1;
        while (j >= 0 && vizion_edge_less(&key, &edges[j])) {
            edges[j + 1] = edges[j];
            j--;
        }
        edges[j + 1] = key;
    }
}

/* 用 OpenCV 5 fillPoly 的掃描線把整數頂點填進遮罩。 */
static int vizion_fill_poly_mask(uint8_t* mask, int width, int height, const int* cols, const int* rows, int count)
{
    vizion_poly_edge* edges;
    int edge_count = 0;
    int index;
    int64_t pt0x;
    int pt0y;
    int y_min;
    int y_max;
    int64_t x_min;
    int64_t x_max;
    int y;
    int cursor;
    int head;
    int delta;
    if (count < 3 || !cols || !rows || !mask)
        return -1;
    edges = (vizion_poly_edge*)malloc((size_t)(count + 1) * sizeof(vizion_poly_edge));
    if (!edges)
        return -1;
    pt0x = (int64_t)cols[count - 1] << VIZION_XY_SHIFT;
    pt0y = rows[count - 1];
    for (index = 0; index < count; index++) {
        int64_t pt1x = (int64_t)cols[index] << VIZION_XY_SHIFT;
        int pt1y = rows[index];
        int t0x = (int)((pt0x + (VIZION_XY_ONE >> 1)) >> VIZION_XY_SHIFT);
        int t1x = (int)((pt1x + (VIZION_XY_ONE >> 1)) >> VIZION_XY_SHIFT);
        int t0y = pt0y;
        int t1y = pt1y;
        int64_t pt0cx = pt0x;
        int pt0cy = pt0y;
        int64_t pt1cx = pt1x;
        int pt1cy = pt1y;
        vizion_draw_line(mask, width, height, t0x, t0y, t1x, t1y);
        if ((unsigned)t0x >= (unsigned)width || (unsigned)t1x >= (unsigned)width
            || (unsigned)t0y >= (unsigned)height || (unsigned)t1y >= (unsigned)height) {
            vizion_clip_line(width, height, &t0x, &t0y, &t1x, &t1y);
            if (t0y != t1y) {
                pt0cy = t0y;
                pt1cy = t1y;
            }
        }
        pt0cx = (int64_t)t0x << VIZION_XY_SHIFT;
        pt1cx = (int64_t)t1x << VIZION_XY_SHIFT;
        if (pt0y != pt1y) {
            int64_t dx = (pt1cx - pt0cx) / (pt1cy - pt0cy);
            vizion_poly_edge* edge = &edges[edge_count++];
            if (pt0y < pt1y) {
                edge->y0 = pt0y;
                edge->y1 = pt1y;
                edge->x = pt0cx + (int64_t)(pt0y - pt0cy) * dx;
            } else {
                edge->y0 = pt1y;
                edge->y1 = pt0y;
                edge->x = pt1cx + (int64_t)(pt1y - pt1cy) * dx;
            }
            edge->dx = dx;
            edge->next = -1;
        }
        pt0x = pt1x;
        pt0y = pt1y;
    }
    if (edge_count < 2) {
        free(edges);
        return 0;
    }
    y_min = edges[0].y0;
    y_max = edges[0].y1;
    x_min = edges[0].x;
    x_max = edges[0].x;
    for (index = 0; index < edge_count; index++) {
        int64_t x1 = edges[index].x + (int64_t)(edges[index].y1 - edges[index].y0) * edges[index].dx;
        if (edges[index].y0 < y_min)
            y_min = edges[index].y0;
        if (edges[index].y1 > y_max)
            y_max = edges[index].y1;
        if (edges[index].x < x_min)
            x_min = edges[index].x;
        if (edges[index].x > x_max)
            x_max = edges[index].x;
        if (x1 < x_min)
            x_min = x1;
        if (x1 > x_max)
            x_max = x1;
    }
    if (y_max < 0 || y_min >= height || x_max < 0 || x_min >= ((int64_t)width << VIZION_XY_SHIFT)) {
        free(edges);
        return 0;
    }
    vizion_sort_edges(edges, edge_count);
    edges[edge_count].y0 = INT_MAX;
    edges[edge_count].y1 = 0;
    edges[edge_count].x = 0;
    edges[edge_count].dx = 0;
    edges[edge_count].next = -1;
    cursor = 0;
    head = -1;
    delta = VIZION_XY_ONE - 1;
    if (y_max > height)
        y_max = height;
    y = edges[0].y0;
    while (y < y_max) {
        int draw = 0;
        int clipline = y < 0;
        int prelast = -2;
        int last = head;
        while (last >= 0 || edges[cursor].y0 == y) {
            int keep_prelast;
            if (last >= 0 && edges[last].y1 == y) {
                if (prelast == -2)
                    head = edges[last].next;
                else
                    edges[prelast].next = edges[last].next;
                last = edges[last].next;
                continue;
            }
            keep_prelast = prelast;
            if (last >= 0 && (edges[cursor].y0 > y || edges[last].x < edges[cursor].x)) {
                prelast = last;
                last = edges[last].next;
            } else if (cursor < edge_count) {
                edges[cursor].next = last;
                if (prelast == -2)
                    head = cursor;
                else
                    edges[prelast].next = cursor;
                prelast = cursor;
                cursor++;
            } else {
                break;
            }
            if (draw) {
                if (!clipline && keep_prelast >= 0) {
                    int x1;
                    int x2;
                    if (edges[keep_prelast].x > edges[prelast].x) {
                        x1 = (int)((edges[prelast].x + delta) >> VIZION_XY_SHIFT);
                        x2 = (int)(edges[keep_prelast].x >> VIZION_XY_SHIFT);
                    } else {
                        x1 = (int)((edges[keep_prelast].x + delta) >> VIZION_XY_SHIFT);
                        x2 = (int)(edges[prelast].x >> VIZION_XY_SHIFT);
                    }
                    if (x1 < width && x2 >= 0) {
                        int col;
                        if (x1 < 0)
                            x1 = 0;
                        if (x2 >= width)
                            x2 = width - 1;
                        for (col = x1; col <= x2; col++)
                            mask[(size_t)y * (size_t)width + col] = 255;
                    }
                }
                if (keep_prelast >= 0)
                    edges[keep_prelast].x += edges[keep_prelast].dx;
                edges[prelast].x += edges[prelast].dx;
            }
            draw ^= 1;
        }
        {
            int keep = -3;
            for (;;) {
                int exchange = -1;
                prelast = -2;
                last = head;
                while (last != keep && last >= 0 && edges[last].next >= 0) {
                    int next = edges[last].next;
                    if (edges[last].x > edges[next].x) {
                        edges[last].next = edges[next].next;
                        edges[next].next = last;
                        if (prelast == -2)
                            head = next;
                        else
                            edges[prelast].next = next;
                        prelast = next;
                        exchange = prelast;
                    } else {
                        prelast = last;
                        last = next;
                    }
                }
                if (exchange < 0)
                    break;
                keep = exchange;
                if (keep == head || keep == -2)
                    break;
            }
        }
        y++;
    }
    free(edges);
    return 0;
}

/* 把多個物件的行程收成一塊輸出。空物件略過。 */
static int vizion_pack_masks(
    uint8_t** masks, int objects, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    int index;
    int cursor = 0;
    int kept = 0;
    int writing = out_rows && out_columns && out_lengths;
    if (!written || !pieces)
        return -1;
    *written = 0;
    *pieces = 0;
    for (index = 0; index < objects; index++) {
        int need = 0;
        int code = vizion_mask_runs(masks[index], width, height, 0, 0, 0, 0, &need);
        if (code != 0)
            return code;
        if (need < 1)
            continue;
        if (writing) {
            if (need > capacity - cursor)
                return -2;
            code = vizion_mask_runs(masks[index], width, height,
                out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
            if (code != 0)
                return code;
        }
        if (out_offsets && out_counts) {
            if (kept >= piece_cap)
                return -2;
            out_offsets[kept] = cursor;
            out_counts[kept] = need;
        }
        cursor += need;
        kept++;
    }
    *written = cursor;
    *pieces = kept;
    return 0;
}

/* 多個物件先聯集，再測試四捨五入後的點。越界寫 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_test_points_union(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, const int* query_rows, const int* query_cols, int query_count, int* flags)
{
    uint8_t* mask;
    int* union_rows;
    int* union_cols;
    int* union_lens;
    int union_count = 0;
    int index;
    int code;
    if (!flags || query_count < 1 || !query_rows || !query_cols)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    memset(mask, 0, (size_t)width * (size_t)height);
    for (index = 0; index < objects; index++) {
        uint8_t* piece = (uint8_t*)malloc((size_t)width * (size_t)height);
        if (!piece) {
            free(mask);
            return -1;
        }
        vizion_fill_mask(piece, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        {
            int pixel;
            int total = width * height;
            for (pixel = 0; pixel < total; pixel++) {
                if (piece[pixel])
                    mask[pixel] = 255;
            }
        }
        free(piece);
    }
    code = vizion_mask_runs(mask, width, height, 0, 0, 0, 0, &union_count);
    if (code != 0) {
        free(mask);
        return code;
    }
    if (union_count == 0) {
        free(mask);
        for (index = 0; index < query_count; index++)
            flags[index] = 0;
        return 0;
    }
    union_rows = (int*)malloc((size_t)union_count * sizeof(int));
    union_cols = (int*)malloc((size_t)union_count * sizeof(int));
    union_lens = (int*)malloc((size_t)union_count * sizeof(int));
    if (!union_rows || !union_cols || !union_lens) {
        free(union_rows);
        free(union_cols);
        free(union_lens);
        free(mask);
        return -1;
    }
    code = vizion_mask_runs(mask, width, height, union_rows, union_cols, union_lens, union_count, &union_count);
    free(mask);
    if (code == 0)
        code = vizion_region_test_points(union_rows, union_cols, union_lens, union_count, width, height, query_rows, query_cols, query_count, flags);
    free(union_rows);
    free(union_cols);
    free(union_lens);
    return code;
}

/* 依 OpenCV 5 把已四捨五入的多邊形填成區域。 */
VIZION_EXPORT int VIZION_CALL vizion_region_fill_poly_cv(
    const double* rows, const double* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    int* irows;
    int* icols;
    int index;
    int code;
    if (!written || !rows || !columns || count < 3 || !vizion_canvas_ok(width, height))
        return -1;
    irows = (int*)malloc((size_t)count * sizeof(int));
    icols = (int*)malloc((size_t)count * sizeof(int));
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!irows || !icols || !mask) {
        free(irows);
        free(icols);
        free(mask);
        return -1;
    }
    for (index = 0; index < count; index++) {
        if (vizion_round_even(rows[index], &irows[index]) != 0 || vizion_round_even(columns[index], &icols[index]) != 0) {
            free(irows);
            free(icols);
            free(mask);
            return -1;
        }
    }
    memset(mask, 0, (size_t)width * (size_t)height);
    code = vizion_fill_poly_mask(mask, width, height, icols, irows, count);
    free(irows);
    free(icols);
    if (code != 0) {
        free(mask);
        return code;
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 每條輪廓各自填滿。少於三點或填完是空的就略過。 */
VIZION_EXPORT int VIZION_CALL vizion_region_fill_poly_xld(
    const double* rows, const double* columns, int point_count,
    const int* offsets, const int* counts, int contours,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    uint8_t** masks;
    int index;
    int code = 0;
    if (!written || !pieces || !vizion_canvas_ok(width, height))
        return -1;
    if (point_count < 0 || contours < 1 || !rows || !columns)
        return -1;
    if (!vizion_pack_ok(offsets, counts, contours, point_count))
        return -1;
    masks = (uint8_t**)calloc((size_t)contours, sizeof(uint8_t*));
    if (!masks)
        return -1;
    for (index = 0; index < contours; index++) {
        int count = counts[index];
        int start = offsets[index];
        int* irows;
        int* icols;
        int kept = 0;
        int step;
        masks[index] = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
        if (!masks[index]) {
            code = -1;
            break;
        }
        if (count < 2)
            continue;
        irows = (int*)malloc((size_t)count * sizeof(int));
        icols = (int*)malloc((size_t)count * sizeof(int));
        if (!irows || !icols) {
            free(irows);
            free(icols);
            code = -1;
            break;
        }
        for (step = 0; step < count; step++) {
            if (vizion_round_even(rows[start + step], &irows[step]) != 0
                || vizion_round_even(columns[start + step], &icols[step]) != 0) {
                free(irows);
                free(icols);
                code = -1;
                break;
            }
        }
        if (code != 0)
            break;
        if (count >= 2
            && fabs(rows[start] - rows[start + count - 1]) < 1e-9
            && fabs(columns[start] - columns[start + count - 1]) < 1e-9)
            count--;
        if (count >= 3)
            code = vizion_fill_poly_mask(masks[index], width, height, icols, irows, count);
        free(irows);
        free(icols);
        if (code != 0)
            break;
        for (step = 0; step < width * height; step++) {
            if (masks[index][step]) {
                kept = 1;
                break;
            }
        }
        if (!kept)
            memset(masks[index], 0, (size_t)width * (size_t)height);
    }
    if (code == 0)
        code = vizion_pack_masks(masks, contours, width, height, out_rows, out_columns, out_lengths, capacity, written,
            out_offsets, out_counts, piece_cap, pieces);
    for (index = 0; index < contours; index++)
        free(masks[index]);
    free(masks);
    return code;
}

/* 去掉沒有鄰居的像素。mode 0 是 n_4，1 是 n_8。空物件丟掉。 */
VIZION_EXPORT int VIZION_CALL vizion_region_remove_noise(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    uint8_t** masks;
    int index;
    int code = 0;
    if (!written || !pieces || (mode != 0 && mode != 1))
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    masks = (uint8_t**)calloc((size_t)objects, sizeof(uint8_t*));
    if (!masks)
        return -1;
    for (index = 0; index < objects; index++) {
        uint8_t* src;
        int row;
        int col;
        masks[index] = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
        src = (uint8_t*)malloc((size_t)width * (size_t)height);
        if (!masks[index] || !src) {
            free(src);
            code = -1;
            break;
        }
        vizion_fill_mask(src, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        for (row = 0; row < height; row++) {
            for (col = 0; col < width; col++) {
                int neighbors = 0;
                int drow;
                int dcol;
                if (!src[(size_t)row * (size_t)width + col])
                    continue;
                for (drow = -1; drow <= 1; drow++) {
                    for (dcol = -1; dcol <= 1; dcol++) {
                        int nr = row + drow;
                        int nc = col + dcol;
                        if (drow == 0 && dcol == 0)
                            continue;
                        if (mode == 0 && drow != 0 && dcol != 0)
                            continue;
                        if ((unsigned)nr >= (unsigned)height || (unsigned)nc >= (unsigned)width)
                            continue;
                        if (src[(size_t)nr * (size_t)width + nc])
                            neighbors++;
                    }
                }
                if (neighbors >= 1)
                    masks[index][(size_t)row * (size_t)width + col] = 255;
            }
        }
        free(src);
    }
    if (code == 0)
        code = vizion_pack_masks(masks, objects, width, height, out_rows, out_columns, out_lengths, capacity, written,
            out_offsets, out_counts, piece_cap, pieces);
    for (index = 0; index < objects; index++)
        free(masks[index]);
    free(masks);
    return code;
}

/* 行×cos(Phi)＋列×sin(Phi) 與 Distance 的差不超過 0.5 的像素留下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_hline(
    double phi, double distance, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask;
    double cosine;
    double sine;
    int row;
    int col;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_finite(phi) || !vizion_finite(distance))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    cosine = cos(phi);
    sine = sin(phi);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double signed_dist = (double)col * cosine + (double)row * sine - distance;
            mask[(size_t)row * (size_t)width + col] = fabs(signed_dist) <= 0.5 ? 255 : 0;
        }
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 核對點測試、填色、輪廓、去雜點與直線的邊界。 */
VIZION_EXPORT int VIZION_CALL vizion_region_fill_selftest(void)
{
    int rows[4] = {1, 2, 3, 4};
    int cols[4] = {1, 1, 1, 1};
    int lens[4] = {5, 5, 5, 5};
    int offsets[1] = {0};
    int counts[1] = {4};
    int query_rows[3] = {2, 5, -1};
    int query_cols[3] = {3, 5, 0};
    int flags[3];
    double poly_rows[4] = {1.0, 1.0, 4.0, 4.0};
    double poly_cols[4] = {1.0, 5.0, 5.0, 1.0};
    int out_rows[64];
    int out_cols[64];
    int out_lens[64];
    int written = 0;
    int pieces = 0;
    int out_offsets[4];
    int out_counts[4];
    if (vizion_region_test_points_union(rows, cols, lens, 4, offsets, counts, 1, 8, 8, query_rows, query_cols, 3, flags) != 0)
        return 1;
    if (flags[0] != 1 || flags[1] != 0 || flags[2] != 0)
        return 2;
    if (vizion_region_test_points_union(rows, cols, lens, 4, offsets, counts, 1, 8, 8, 0, query_cols, 3, flags) == 0)
        return 3;
    if (vizion_region_fill_poly_cv(poly_rows, poly_cols, 4, 640, 480, 0, 0, 0, 0, &written) != 0 || written != 4)
        return 4;
    if (vizion_region_fill_poly_cv(poly_rows, poly_cols, 4, 640, 480, out_rows, out_cols, out_lens, written, &written) != 0)
        return 5;
    if (written != 4 || out_rows[0] != 1 || out_cols[0] != 1 || out_lens[0] != 5 || out_rows[3] != 4)
        return 6;
    {
        double half_rows[4] = {1.5, 1.5, 4.5, 4.5};
        double half_cols[4] = {1.5, 4.5, 4.5, 1.5};
        if (vizion_region_fill_poly_cv(half_rows, half_cols, 4, 16, 16, out_rows, out_cols, out_lens, 64, &written) != 0)
            return 7;
        if (written != 3 || out_rows[0] != 2 || out_cols[0] != 2 || out_lens[0] != 3)
            return 8;
    }
    if (vizion_region_fill_poly_cv(poly_rows, poly_cols, 2, 8, 8, out_rows, out_cols, out_lens, 64, &written) == 0)
        return 9;
    if (vizion_region_fill_poly_cv(0, poly_cols, 4, 8, 8, out_rows, out_cols, out_lens, 64, &written) == 0)
        return 10;
    {
        double box_rows[5] = {0, 0, 4, 4, 0};
        double box_cols[5] = {0, 4, 4, 0, 0};
        int box_offsets[1] = {0};
        int box_counts[1] = {5};
        if (vizion_region_fill_poly_xld(box_rows, box_cols, 5, box_offsets, box_counts, 1, 5, 5,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 11;
        if (pieces != 1)
            return 12;
        if (vizion_region_fill_poly_xld(box_rows, box_cols, 5, box_offsets, box_counts, 1, 5, 5,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 13;
        if (pieces != 1 || out_counts[0] != 5 || out_lens[0] != 5)
            return 14;
    }
    {
        double short_rows[2] = {0, 1};
        double short_cols[2] = {0, 1};
        int short_offsets[1] = {0};
        int short_counts[1] = {2};
        if (vizion_region_fill_poly_xld(short_rows, short_cols, 2, short_offsets, short_counts, 1, 5, 5,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 15;
        if (pieces != 0 || written != 0)
            return 16;
    }
    {
        int noise_rows[5] = {0, 3, 3, 4, 4};
        int noise_cols[5] = {0, 3, 4, 3, 4};
        int noise_lens[5] = {1, 1, 1, 1, 1};
        int noise_offsets[1] = {0};
        int noise_counts[1] = {5};
        if (vizion_region_remove_noise(noise_rows, noise_cols, noise_lens, 5, noise_offsets, noise_counts, 1, 6, 6, 0,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 17;
        if (pieces != 1)
            return 18;
        if (vizion_region_remove_noise(noise_rows, noise_cols, noise_lens, 5, noise_offsets, noise_counts, 1, 6, 6, 0,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 19;
        if (written != 2 || out_rows[0] != 3 || out_lens[0] != 2 || out_rows[1] != 4)
            return 20;
        if (vizion_region_remove_noise(noise_rows, noise_cols, noise_lens, 5, noise_offsets, noise_counts, 1, 6, 6, 2,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 1, &pieces) == 0)
            return 21;
    }
    {
        int diag_rows[2] = {1, 2};
        int diag_cols[2] = {1, 2};
        int diag_lens[2] = {1, 1};
        int diag_offsets[1] = {0};
        int diag_counts[1] = {2};
        if (vizion_region_remove_noise(diag_rows, diag_cols, diag_lens, 2, diag_offsets, diag_counts, 1, 5, 5, 0,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 22;
        if (pieces != 0)
            return 23;
        if (vizion_region_remove_noise(diag_rows, diag_cols, diag_lens, 2, diag_offsets, diag_counts, 1, 5, 5, 1,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 24;
        if (pieces != 1 || written != 2)
            return 25;
    }
    if (vizion_region_gen_hline(1.5707963267948966, 2.0, 4, 5, 0, 0, 0, 0, &written) != 0 || written != 1)
        return 26;
    if (vizion_region_gen_hline(1.5707963267948966, 2.0, 4, 5, out_rows, out_cols, out_lens, written, &written) != 0)
        return 27;
    if (written != 1 || out_rows[0] != 2 || out_cols[0] != 0 || out_lens[0] != 4)
        return 28;
    if (vizion_region_gen_hline(0.0, 1.0, 4, 5, out_rows, out_cols, out_lens, 64, &written) != 0 || written != 5)
        return 29;
    if (vizion_region_gen_hline(0.0, 1.0, 0, 5, out_rows, out_cols, out_lens, 64, &written) == 0)
        return 30;
    if (vizion_region_fill_poly_cv(poly_rows, poly_cols, 4, 8, 8, out_rows, out_cols, out_lens, 0, &written) == 0)
        return 31;
    if (vizion_region_remove_noise(rows, cols, lens, 4, offsets, counts, 1, 8, 8, 0,
            out_rows, out_cols, out_lens, 0, &written, out_offsets, out_counts, 0, &pieces) == 0)
        return 32;
    {
        double nan_rows[3] = {0.0, 1.0, 0.0};
        double nan_cols[3] = {0.0, 0.0, 1.0};
        nan_rows[1] = 0.0 / 0.0;
        if (vizion_region_fill_poly_cv(nan_rows, nan_cols, 3, 8, 8, out_rows, out_cols, out_lens, 64, &written) == 0)
            return 33;
    }
    if (vizion_region_gen_hline(0.0, 0.0 / 0.0, 4, 5, out_rows, out_cols, out_lens, 64, &written) == 0)
        return 34;
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        if (vizion_region_remove_noise(0, 0, 0, 0, empty_offsets, empty_counts, 1, 4, 4, 0,
                out_rows, out_cols, out_lens, 64, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 35;
        if (pieces != 0)
            return 36;
    }
    return 0;
}
