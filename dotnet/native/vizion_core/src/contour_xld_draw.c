#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 輪廓轉區域：點先銀行家捨入，再依 OpenCV 的 fillPoly 與 polylines 畫到遮罩。 */

#define VIZION_XY_SHIFT 16
#define VIZION_XY_ONE (1 << VIZION_XY_SHIFT)

typedef struct {
    int y0;
    int y1;
    int64_t x;
    int64_t dx;
    int next;
} VizionEdge;

/* 銀行家捨入。 */
static int vizion_draw_round(double value)
{
    double base = floor(value);
    double frac = value - base;
    int whole = (int)base;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

/* 首尾距離小於 1.5 且至少 3 點視為閉合。 */
static int vizion_draw_closed(const double* cols, const double* rows, int n)
{
    if (n < 3)
        return 0;
    return hypot(cols[0] - cols[n - 1], rows[0] - rows[n - 1]) < 1.5;
}

/* 把線段剪進影像。完全在外回 0。 */
static int vizion_clip_line(int width, int height, int* x1, int* y1, int* x2, int* y2)
{
    int64_t right = width - 1;
    int64_t bottom = height - 1;
    int64_t ax = *x1, ay = *y1, bx = *x2, by = *y2;
    int c1, c2;
    if (width <= 0 || height <= 0)
        return 0;
    c1 = (ax < 0) + (ax > right) * 2 + (ay < 0) * 4 + (ay > bottom) * 8;
    c2 = (bx < 0) + (bx > right) * 2 + (by < 0) * 4 + (by > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        int64_t a;
        if (c1 & 12) {
            a = c1 < 8 ? 0 : bottom;
            ax += (int64_t)((double)(a - ay) * (double)(bx - ax) / (double)(by - ay));
            ay = a;
            c1 = (ax < 0) + (ax > right) * 2;
        }
        if (c2 & 12) {
            a = c2 < 8 ? 0 : bottom;
            bx += (int64_t)((double)(a - by) * (double)(bx - ax) / (double)(by - ay));
            by = a;
            c2 = (bx < 0) + (bx > right) * 2;
        }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) {
                a = c1 == 1 ? 0 : right;
                ay += (int64_t)((double)(a - ax) * (double)(by - ay) / (double)(bx - ax));
                ax = a;
            }
            if (c2) {
                a = c2 == 1 ? 0 : right;
                by += (int64_t)((double)(a - bx) * (double)(by - ay) / (double)(bx - ax));
                bx = a;
            }
        }
    }
    *x1 = (int)ax;
    *y1 = (int)ay;
    *x2 = (int)bx;
    *y2 = (int)by;
    return (c1 | c2) == 0;
}

/* 8 連通線段，走向對齊 OpenCV LineIterator。 */
static void vizion_draw_line(uint8_t* mask, int width, int height, int x1, int y1, int x2, int y2)
{
    int dx, dy, delta_x = 1, delta_y = 1, vert, err, plus_delta, minus_delta, plus_step, minus_step, plus_shift, minus_shift, count, i;
    int x = x1, y = y1;
    if ((unsigned)x1 >= (unsigned)width || (unsigned)x2 >= (unsigned)width || (unsigned)y1 >= (unsigned)height || (unsigned)y2 >= (unsigned)height) {
        if (!vizion_clip_line(width, height, &x1, &y1, &x2, &y2))
            return;
        x = x1;
        y = y1;
    }
    dx = x2 - x1;
    dy = y2 - y1;
    if (dx < 0) {
        dx = -dx;
        dy = -dy;
        x = x2;
        y = y2;
    }
    if (dy < 0) {
        dy = -dy;
        delta_y = -1;
    }
    vert = dy > dx;
    if (vert) {
        int tmp = dx;
        dx = dy;
        dy = tmp;
        tmp = delta_x;
        delta_x = delta_y;
        delta_y = tmp;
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
        int tmp = plus_step;
        plus_step = plus_shift;
        plus_shift = tmp;
        tmp = minus_step;
        minus_step = minus_shift;
        minus_shift = tmp;
    }
    for (i = 0; i < count; i++) {
        if ((unsigned)x < (unsigned)width && (unsigned)y < (unsigned)height)
            mask[y * width + x] = 255;
        int mask_step = err < 0 ? -1 : 0;
        err += minus_delta + (plus_delta & mask_step);
        x += minus_shift + (plus_shift & mask_step);
        y += minus_step + (plus_step & mask_step);
    }
}

/* 折線。closed 非 0 時把尾點接回起點。 */
static void vizion_draw_polyline(uint8_t* mask, int width, int height, const int* xs, const int* ys, int n, int closed)
{
    int i;
    int start = closed ? n - 1 : 0;
    int x0, y0;
    if (n <= 0)
        return;
    x0 = xs[start];
    y0 = ys[start];
    for (i = closed ? 0 : 1; i < n; i++) {
        vizion_draw_line(mask, width, height, x0, y0, xs[i], ys[i]);
        x0 = xs[i];
        y0 = ys[i];
    }
}

/* 收集多邊形邊，並先畫出邊界。 */
static int vizion_collect_edges(uint8_t* mask, int width, int height, const int* xs, const int* ys, int n, VizionEdge* edges, int* edge_count, int edge_cap)
{
    int i;
    int64_t pt0x = xs[n - 1];
    int64_t pt0y = ys[n - 1];
    pt0x <<= VIZION_XY_SHIFT;
    for (i = 0; i < n; i++) {
        int64_t pt1x = ((int64_t)xs[i]) << VIZION_XY_SHIFT;
        int64_t pt1y = ys[i];
        int t0x = (int)((pt0x + (VIZION_XY_ONE >> 1)) >> VIZION_XY_SHIFT);
        int t0y = (int)pt0y;
        int t1x = (int)((pt1x + (VIZION_XY_ONE >> 1)) >> VIZION_XY_SHIFT);
        int t1y = (int)pt1y;
        int64_t pt0cx = pt0x;
        int64_t pt0cy = pt0y;
        int64_t pt1cx = pt1x;
        int64_t pt1cy = pt1y;
        vizion_draw_line(mask, width, height, t0x, t0y, t1x, t1y);
        if ((unsigned)t0x >= (unsigned)width || (unsigned)t1x >= (unsigned)width || (unsigned)t0y >= (unsigned)height || (unsigned)t1y >= (unsigned)height) {
            vizion_clip_line(width, height, &t0x, &t0y, &t1x, &t1y);
            if (t0y != t1y) {
                pt0cy = t0y;
                pt1cy = t1y;
            }
        }
        pt0cx = ((int64_t)t0x) << VIZION_XY_SHIFT;
        pt1cx = ((int64_t)t1x) << VIZION_XY_SHIFT;
        if (pt0y != pt1y) {
            VizionEdge edge;
            if (*edge_count >= edge_cap)
                return -1;
            edge.dx = (pt1cx - pt0cx) / (pt1cy - pt0cy);
            if (pt0y < pt1y) {
                edge.y0 = (int)pt0y;
                edge.y1 = (int)pt1y;
                edge.x = pt0cx + (pt0y - pt0cy) * edge.dx;
            } else {
                edge.y0 = (int)pt1y;
                edge.y1 = (int)pt0y;
                edge.x = pt1cx + (pt1y - pt1cy) * edge.dx;
            }
            edge.next = -1;
            edges[(*edge_count)++] = edge;
        }
        pt0x = pt1x;
        pt0y = pt1y;
    }
    return 0;
}

static int vizion_edge_less(const VizionEdge* a, const VizionEdge* b)
{
    if (a->y0 != b->y0)
        return a->y0 < b->y0;
    if (a->x != b->x)
        return a->x < b->x;
    return a->dx < b->dx;
}

/* 依掃描線填滿多邊形內部。 */
static void vizion_fill_edges(uint8_t* mask, int width, int height, VizionEdge* edges, int total)
{
    int i, y;
    int y_max = INT_MIN, y_min = INT_MAX;
    int64_t x_max = (int64_t)0xFFFFFFFFFFFFFFFFull;
    int64_t x_min = (int64_t)0x7FFFFFFFFFFFFFFFull;
    int delta = VIZION_XY_ONE - 1;
    VizionEdge tmp;
    int head;
    if (total < 2)
        return;
    for (i = 0; i < total; i++) {
        int64_t x1 = edges[i].x + (edges[i].y1 - edges[i].y0) * edges[i].dx;
        if (edges[i].y0 < y_min) y_min = edges[i].y0;
        if (edges[i].y1 > y_max) y_max = edges[i].y1;
        if (edges[i].x < x_min) x_min = edges[i].x;
        if (edges[i].x > x_max) x_max = edges[i].x;
        if (x1 < x_min) x_min = x1;
        if (x1 > x_max) x_max = x1;
    }
    if (y_max < 0 || y_min >= height || x_max < 0 || x_min >= ((int64_t)width << VIZION_XY_SHIFT))
        return;
    for (i = 1; i < total; i++) {
        VizionEdge key = edges[i];
        int j = i;
        while (j > 0 && vizion_edge_less(&key, &edges[j - 1])) {
            edges[j] = edges[j - 1];
            j--;
        }
        edges[j] = key;
    }
    tmp.y0 = INT_MAX;
    tmp.y1 = 0;
    tmp.x = 0;
    tmp.dx = 0;
    tmp.next = -1;
    edges[total] = tmp;
    i = 0;
    head = -1;
    if (y_max > height)
        y_max = height;
    for (y = edges[0].y0; y < y_max; y++) {
        int prelast = total;
        int last = head;
        int keep = total;
        int draw = 0;
        int clipline = y < 0;
        while (last >= 0 || (i < total && edges[i].y0 == y)) {
            if (last >= 0 && edges[last].y1 == y) {
                edges[prelast].next = edges[last].next;
                last = edges[last].next;
                continue;
            }
            keep = prelast;
            if (last >= 0 && (i >= total || edges[i].y0 > y || edges[last].x < edges[i].x)) {
                prelast = last;
                last = edges[last].next;
            } else if (i < total) {
                edges[prelast].next = i;
                edges[i].next = last;
                prelast = i;
                i++;
            } else {
                break;
            }
            if (draw) {
                if (!clipline) {
                    int x1, x2;
                    if (edges[keep].x > edges[prelast].x) {
                        x1 = (int)((edges[prelast].x + delta) >> VIZION_XY_SHIFT);
                        x2 = (int)(edges[keep].x >> VIZION_XY_SHIFT);
                    } else {
                        x1 = (int)((edges[keep].x + delta) >> VIZION_XY_SHIFT);
                        x2 = (int)(edges[prelast].x >> VIZION_XY_SHIFT);
                    }
                    if (x1 < width && x2 >= 0) {
                        int x;
                        if (x1 < 0) x1 = 0;
                        if (x2 >= width) x2 = width - 1;
                        for (x = x1; x <= x2; x++)
                            mask[y * width + x] = 255;
                    }
                }
                edges[keep].x += edges[keep].dx;
                edges[prelast].x += edges[prelast].dx;
            }
            draw ^= 1;
        }
        head = edges[total].next;
        {
            int keep_ex = -1;
            for (;;) {
                int pre = total;
                int cur = edges[total].next;
                int swapped = -1;
                while (cur >= 0 && cur != keep_ex && edges[cur].next >= 0) {
                    int nxt = edges[cur].next;
                    if (edges[cur].x > edges[nxt].x) {
                        edges[pre].next = nxt;
                        edges[cur].next = edges[nxt].next;
                        edges[nxt].next = cur;
                        pre = nxt;
                        swapped = pre;
                    } else {
                        pre = cur;
                        cur = nxt;
                    }
                }
                if (swapped < 0)
                    break;
                keep_ex = swapped;
            }
        }
        head = edges[total].next;
    }
}

/* 填滿一條輪廓。 */
static void vizion_fill_poly(uint8_t* mask, int width, int height, const int* xs, const int* ys, int n)
{
    VizionEdge* edges;
    int edge_count = 0;
    if (n <= 0)
        return;
    edges = (VizionEdge*)malloc((size_t)(n + 1) * sizeof(VizionEdge));
    if (!edges)
        return;
    if (vizion_collect_edges(mask, width, height, xs, ys, n, edges, &edge_count, n) == 0)
        vizion_fill_edges(mask, width, height, edges, edge_count);
    free(edges);
}

/* 輪廓轉區域。mode 0 filled、1 margin。masks 依留下的輪廓各放一張 width*height。 */
int vizion_gen_region_contour_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, int mode,
    int* width, int* height, uint8_t* masks, int* kept, int mask_capacity, int* kept_count)
{
    int chain;
    int at = 0;
    int box_w = 1;
    int box_h = 1;
    int kept_n = 0;
    int query = masks == NULL;
    if (!chain_len || chain_count < 0 || !width || !height || !kept_count)
        return -1;
    if (mode != 0 && mode != 1)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int i;
        if (n < 0)
            return -1;
        for (i = 0; i < n; i++) {
            int cw = (int)ceil(cols[at + i]) + 1;
            int ch = (int)ceil(rows[at + i]) + 1;
            if (cw > box_w) box_w = cw;
            if (ch > box_h) box_h = ch;
        }
        at += n;
    }
    *width = box_w;
    *height = box_h;
    at = 0;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int* xs;
        int* ys;
        uint8_t* mask;
        int i;
        int nonzero = 0;
        if (n < 2) {
            at += n;
            continue;
        }
        xs = (int*)malloc((size_t)n * sizeof(int));
        ys = (int*)malloc((size_t)n * sizeof(int));
        mask = (uint8_t*)calloc((size_t)box_w * (size_t)box_h, 1);
        if (!xs || !ys || !mask) {
            free(xs);
            free(ys);
            free(mask);
            return -1;
        }
        for (i = 0; i < n; i++) {
            xs[i] = vizion_draw_round(cols[at + i]);
            ys[i] = vizion_draw_round(rows[at + i]);
        }
        if (mode == 1)
            vizion_draw_polyline(mask, box_w, box_h, xs, ys, n, vizion_draw_closed(cols + at, rows + at, n));
        else if (n < 3)
            vizion_draw_polyline(mask, box_w, box_h, xs, ys, n, 0);
        else
            vizion_fill_poly(mask, box_w, box_h, xs, ys, n);
        for (i = 0; i < box_w * box_h; i++) {
            if (mask[i]) {
                nonzero = 1;
                break;
            }
        }
        if (nonzero) {
            if (!query) {
                if (kept_n >= mask_capacity) {
                    free(xs);
                    free(ys);
                    free(mask);
                    return -2;
                }
                memcpy(masks + (size_t)kept_n * (size_t)box_w * (size_t)box_h, mask, (size_t)box_w * (size_t)box_h);
                if (kept)
                    kept[kept_n] = chain;
            }
            kept_n++;
        }
        free(xs);
        free(ys);
        free(mask);
        at += n;
    }
    *kept_count = kept_n;
    return 0;
}
