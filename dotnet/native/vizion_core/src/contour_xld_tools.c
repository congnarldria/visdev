#include "vizion_core.h"
#include "contour_xld_internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 輪廓工具：分段、篩選、平滑、閉合、排序、轉區域、長度、面積質心、十字與 Sobel 方向。點序是欄、列，語意對齊 Python 參考。 */

#define VIZION_XY_SHIFT 16
#define VIZION_XY_ONE (1 << VIZION_XY_SHIFT)
#define VIZION_PI 3.14159265358979323846

typedef struct {
    double col;
    double row;
} VizionPt;

typedef struct {
    int y0;
    int y1;
    int64_t x;
    int64_t dx;
    int next;
} VizionPolyEdge;

/* 銀行家捨入，對齊 numpy.round 與 Python round。 */
static int vizion_round_even(double value)
{
    double base;
    double frac;
    int whole;
    if (!isfinite(value) || value > (double)INT_MAX - 1.0 || value < (double)INT_MIN + 1.0)
        return 0;
    base = floor(value);
    frac = value - base;
    whole = (int)base;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

/* 首尾距離小於 1.5 且至少 3 點視為閉合。 */
static int vizion_closed_poly(const double* cols, const double* rows, int n)
{
    double dc;
    double dr;
    if (n < 3)
        return 0;
    dc = cols[0] - cols[n - 1];
    dr = rows[0] - rows[n - 1];
    return hypot(dc, dr) < 1.5;
}

/* 兩點距離。 */
static double vizion_dist(double c0, double r0, double c1, double r1)
{
    return hypot(c1 - c0, r1 - r0);
}

/* 單位方向，長度 0 時改用 1。 */
static void vizion_unit(double c0, double r0, double c1, double r1, double* uc, double* ur)
{
    double dc = c1 - c0;
    double dr = r1 - r0;
    double len = hypot(dc, dr);
    if (len == 0.0)
        len = 1.0;
    *uc = dc / len;
    *ur = dr / len;
}

/* 兩單位向量夾角。 */
static double vizion_turn(double c0, double r0, double c1, double r1, double c2, double r2)
{
    double ic, ir, oc, o_r, dot;
    vizion_unit(c0, r0, c1, r1, &ic, &ir);
    vizion_unit(c1, r1, c2, r2, &oc, &o_r);
    dot = ic * oc + ir * o_r;
    if (dot > 1.0)
        dot = 1.0;
    if (dot < -1.0)
        dot = -1.0;
    return acos(dot);
}

/* OpenCV approxPolyDP 的 float32 路徑。回傳點數，失敗 -1。 */
static int vizion_approx_poly(
    const float* cols, const float* rows, int count0, int closed0, double eps,
    float* out_c, float* out_r)
{
    int* stack_s;
    int* stack_e;
    int stack_cap;
    int top = 0;
    int count = count0;
    int is_closed = closed0;
    int init_iters = 3;
    int slice_s = 0;
    int slice_e = 0;
    int right_s = 0;
    int right_e = 0;
    int i;
    int j;
    int pos = 0;
    int wpos;
    int new_count = 0;
    int le_eps = 0;
    float start_c = -1000000.f;
    float start_r = -1000000.f;
    float end_c = 0.f;
    float end_r = 0.f;
    float pt_c;
    float pt_r;
    if (count == 0)
        return 0;
    if (eps < 0.0 || !(eps < 1e30))
        return -1;
    stack_cap = count > 8 ? count : 8;
    stack_s = (int*)malloc((size_t)stack_cap * sizeof(int));
    stack_e = (int*)malloc((size_t)stack_cap * sizeof(int));
    if (!stack_s || !stack_e) {
        free(stack_s);
        free(stack_e);
        return -1;
    }
    eps *= eps;
    if (!is_closed) {
        right_s = count;
        end_c = cols[0];
        end_r = rows[0];
        start_c = cols[count - 1];
        start_r = rows[count - 1];
        if (start_c != end_c || start_r != end_r) {
            slice_s = 0;
            slice_e = count - 1;
            stack_s[top] = slice_s;
            stack_e[top] = slice_e;
            top++;
        } else {
            is_closed = 1;
            init_iters = 1;
        }
    }
    if (is_closed) {
        right_s = 0;
        for (i = 0; i < init_iters; i++) {
            double max_dist = 0.0;
            pos = (pos + right_s) % count;
            start_c = cols[pos];
            start_r = rows[pos];
            if (++pos >= count)
                pos = 0;
            for (j = 1; j < count; j++) {
                double dx;
                double dy;
                double dist;
                pt_c = cols[pos];
                pt_r = rows[pos];
                if (++pos >= count)
                    pos = 0;
                dx = (double)pt_c - (double)start_c;
                dy = (double)pt_r - (double)start_r;
                dist = dx * dx + dy * dy;
                if (dist > max_dist) {
                    max_dist = dist;
                    right_s = j;
                }
            }
            le_eps = max_dist <= eps;
        }
        if (!le_eps) {
            right_e = slice_s = pos % count;
            slice_e = right_s = (right_s + slice_s) % count;
            if (top + 2 > stack_cap) {
                stack_cap = stack_cap * 3 / 2 + 4;
                stack_s = (int*)realloc(stack_s, (size_t)stack_cap * sizeof(int));
                stack_e = (int*)realloc(stack_e, (size_t)stack_cap * sizeof(int));
                if (!stack_s || !stack_e) {
                    free(stack_s);
                    free(stack_e);
                    return -1;
                }
            }
            stack_s[top] = right_s;
            stack_e[top] = right_e;
            top++;
            stack_s[top] = slice_s;
            stack_e[top] = slice_e;
            top++;
        } else {
            out_c[new_count] = start_c;
            out_r[new_count] = start_r;
            new_count++;
        }
    }
    while (top > 0) {
        double max_metric = 0.0;
        top--;
        slice_s = stack_s[top];
        slice_e = stack_e[top];
        end_c = cols[slice_e];
        end_r = rows[slice_e];
        pos = slice_s;
        start_c = cols[pos];
        start_r = rows[pos];
        if (++pos >= count)
            pos = 0;
        if (pos != slice_e) {
            double dx = (double)end_c - (double)start_c;
            double dy = (double)end_r - (double)start_r;
            double segment_len_2 = dx * dx + dy * dy;
            if (dx == 0.0 && dy == 0.0) {
                free(stack_s);
                free(stack_e);
                return -1;
            }
            while (pos != slice_e) {
                double projection;
                double metric;
                pt_c = cols[pos];
                pt_r = rows[pos];
                if (++pos >= count)
                    pos = 0;
                projection = ((double)pt_c - (double)start_c) * dx + ((double)pt_r - (double)start_r) * dy;
                if (projection < 0.0) {
                    double px = (double)pt_c - (double)start_c;
                    double py = (double)pt_r - (double)start_r;
                    metric = (px * px + py * py) * segment_len_2;
                } else if (projection > segment_len_2) {
                    double px = (double)pt_c - (double)end_c;
                    double py = (double)pt_r - (double)end_r;
                    metric = (px * px + py * py) * segment_len_2;
                } else {
                    double dist = ((double)pt_r - (double)start_r) * dx - ((double)pt_c - (double)start_c) * dy;
                    metric = dist * dist;
                }
                if (metric > max_metric) {
                    max_metric = metric;
                    right_s = (pos + count - 1) % count;
                }
            }
            le_eps = max_metric <= eps * segment_len_2;
        } else {
            le_eps = 1;
            start_c = cols[slice_s];
            start_r = rows[slice_s];
        }
        if (le_eps) {
            out_c[new_count] = start_c;
            out_r[new_count] = start_r;
            new_count++;
        } else {
            if (top + 2 > stack_cap) {
                int* ns;
                int* ne;
                stack_cap = stack_cap * 3 / 2 + 4;
                ns = (int*)realloc(stack_s, (size_t)stack_cap * sizeof(int));
                ne = (int*)realloc(stack_e, (size_t)stack_cap * sizeof(int));
                if (!ns || !ne) {
                    free(ns ? ns : stack_s);
                    free(ne ? ne : stack_e);
                    return -1;
                }
                stack_s = ns;
                stack_e = ne;
            }
            right_e = slice_e;
            slice_e = right_s;
            stack_s[top] = right_s;
            stack_e[top] = right_e;
            top++;
            stack_s[top] = slice_s;
            stack_e[top] = slice_e;
            top++;
        }
    }
    if (!is_closed) {
        out_c[new_count] = cols[count - 1];
        out_r[new_count] = rows[count - 1];
        new_count++;
    }
    is_closed = closed0;
    count = new_count;
    pos = is_closed ? count - 1 : 0;
    start_c = out_c[pos];
    start_r = out_r[pos];
    if (++pos >= count)
        pos = 0;
    wpos = pos;
    pt_c = out_c[pos];
    pt_r = out_r[pos];
    if (++pos >= count)
        pos = 0;
    for (i = !is_closed; i < count - !is_closed && new_count > 2; i++) {
        double dx;
        double dy;
        double dist;
        double successive;
        end_c = out_c[pos];
        end_r = out_r[pos];
        if (++pos >= count)
            pos = 0;
        dx = (double)end_c - (double)start_c;
        dy = (double)end_r - (double)start_r;
        dist = fabs(((double)pt_c - (double)start_c) * dy - ((double)pt_r - (double)start_r) * dx);
        successive = ((double)pt_c - (double)start_c) * ((double)end_c - (double)pt_c)
            + ((double)pt_r - (double)start_r) * ((double)end_r - (double)pt_r);
        if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0.0 && dy != 0.0 && successive >= 0.0) {
            new_count--;
            out_c[wpos] = start_c = end_c;
            out_r[wpos] = start_r = end_r;
            if (++wpos >= count)
                wpos = 0;
            pt_c = out_c[pos];
            pt_r = out_r[pos];
            if (++pos >= count)
                pos = 0;
            i++;
            continue;
        }
        out_c[wpos] = start_c = pt_c;
        out_r[wpos] = start_r = pt_r;
        if (++wpos >= count)
            wpos = 0;
        pt_c = end_c;
        pt_r = end_r;
    }
    if (!is_closed)
        out_c[wpos] = pt_c, out_r[wpos] = pt_r;
    free(stack_s);
    free(stack_e);
    return new_count;
}

/* lines：多邊形近似後，每一邊變成兩點線段。 */
static int vizion_segment_lines(
    const double* cols, const double* rows, int n, double epsilon,
    double* piece_c, double* piece_r, int* piece_n, int piece_cap, int* pieces)
{
    float* fc;
    float* fr;
    float* ac;
    float* ar;
    int closed;
    int approx_n;
    int span;
    int i;
    int made = 0;
    double eps = epsilon > 0.2 ? epsilon : 0.2;
    if (n < 1) {
        *pieces = 0;
        return 0;
    }
    fc = (float*)malloc((size_t)n * sizeof(float));
    fr = (float*)malloc((size_t)n * sizeof(float));
    ac = (float*)malloc((size_t)n * sizeof(float));
    ar = (float*)malloc((size_t)n * sizeof(float));
    if (!fc || !fr || !ac || !ar) {
        free(fc);
        free(fr);
        free(ac);
        free(ar);
        return -1;
    }
    for (i = 0; i < n; i++) {
        fc[i] = (float)cols[i];
        fr[i] = (float)rows[i];
    }
    closed = vizion_closed_poly(cols, rows, n);
    approx_n = vizion_approx_poly(fc, fr, n, closed, eps, ac, ar);
    free(fc);
    free(fr);
    if (approx_n < 0) {
        free(ac);
        free(ar);
        return -1;
    }
    span = closed ? approx_n : approx_n - 1;
    if (span < 0)
        span = 0;
    for (i = 0; i < span; i++) {
        int j = (i + 1) % approx_n;
        double sc = (double)ac[i];
        double sr = (double)ar[i];
        double ec = (double)ac[j];
        double er = (double)ar[j];
        if (vizion_dist(sc, sr, ec, er) < 0.5)
            continue;
        if (made >= piece_cap) {
            free(ac);
            free(ar);
            return -2;
        }
        piece_c[made * 2] = sc;
        piece_r[made * 2] = sr;
        piece_c[made * 2 + 1] = ec;
        piece_r[made * 2 + 1] = er;
        piece_n[made] = 2;
        made++;
    }
    free(ac);
    free(ar);
    if (made == 0) {
        if (piece_cap < 1)
            return -2;
        for (i = 0; i < n; i++) {
            piece_c[i] = cols[i];
            piece_r[i] = rows[i];
        }
        piece_n[0] = n;
        made = 1;
    }
    *pieces = made;
    return 0;
}

/* angle：轉角達到門檻就切開，轉角點同時屬於前後兩段。 */
static int vizion_segment_angle(
    const double* cols, const double* rows, int n, double threshold,
    double* piece_c, double* piece_r, int* piece_off, int* piece_n, int piece_cap, int point_cap, int* pieces)
{
    int closed;
    int work;
    int* cuts;
    int cut_n = 0;
    int* ordered;
    int order_n = 0;
    int i;
    int made = 0;
    int used = 0;
    if (n < 3) {
        if (piece_cap < 1 || n > point_cap)
            return -2;
        for (i = 0; i < n; i++) {
            piece_c[i] = cols[i];
            piece_r[i] = rows[i];
        }
        piece_n[0] = n;
        piece_off[0] = 0;
        *pieces = n >= 2 ? 1 : 0;
        return 0;
    }
    closed = vizion_closed_poly(cols, rows, n);
    work = closed ? n - 1 : n;
    cuts = (int*)malloc((size_t)work * sizeof(int));
    ordered = (int*)malloc((size_t)(work + 3) * sizeof(int));
    if (!cuts || !ordered) {
        free(cuts);
        free(ordered);
        return -1;
    }
    for (i = 0; i < work; i++) {
        double angle;
        if (!closed && (i == 0 || i == work - 1))
            continue;
        angle = vizion_turn(
            cols[(i - 1 + work) % work], rows[(i - 1 + work) % work],
            cols[i], rows[i],
            cols[(i + 1) % work], rows[(i + 1) % work]);
        if (angle >= threshold)
            cuts[cut_n++] = i;
    }
    if (cut_n == 0) {
        free(cuts);
        free(ordered);
        if (piece_cap < 1 || n > point_cap)
            return -2;
        for (i = 0; i < n; i++) {
            piece_c[i] = cols[i];
            piece_r[i] = rows[i];
        }
        piece_n[0] = n;
        piece_off[0] = 0;
        *pieces = 1;
        return 0;
    }
    if (!closed) {
        ordered[order_n++] = 0;
        for (i = 0; i < cut_n; i++)
            ordered[order_n++] = cuts[i];
        ordered[order_n++] = work - 1;
    } else {
        for (i = 0; i < cut_n; i++)
            ordered[order_n++] = cuts[i];
        ordered[order_n++] = cuts[0] + work;
    }
    {
        int seen_n = 0;
        int* seen = ordered;
        for (i = 0; i < order_n; i++) {
            if (seen_n == 0 || seen[seen_n - 1] != ordered[i])
                seen[seen_n++] = ordered[i];
        }
        order_n = seen_n;
    }
    for (i = 0; i + 1 < order_n; i++) {
        int start = ordered[i];
        int end = ordered[i + 1];
        int len = end - start + 1;
        int k;
        double length = 0.0;
        if (made >= piece_cap || used + len > point_cap) {
            free(cuts);
            free(ordered);
            return -2;
        }
        for (k = 0; k < len; k++) {
            int idx = (start + k) % work;
            piece_c[used + k] = cols[idx];
            piece_r[used + k] = rows[idx];
            if (k > 0)
                length += vizion_dist(piece_c[used + k - 1], piece_r[used + k - 1], piece_c[used + k], piece_r[used + k]);
        }
        if (length >= 1.0 && len >= 2) {
            piece_off[made] = used;
            piece_n[made] = len;
            used += len;
            made++;
        }
    }
    free(cuts);
    free(ordered);
    if (made == 0) {
        if (piece_cap < 1 || n > point_cap)
            return -2;
        for (i = 0; i < n; i++) {
            piece_c[i] = cols[i];
            piece_r[i] = rows[i];
        }
        piece_n[0] = n;
        piece_off[0] = 0;
        made = 1;
    }
    *pieces = made;
    return 0;
}

/* 把輪廓截成多段。mode 0 是 lines，1 是 angle。 */
int vizion_segment_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int mode, double max_dist,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity,
    int* point_count, int* out_chain_count)
{
    int chain;
    int at = 0;
    int points = 0;
    int chains = 0;
    int query = out_cols == NULL;
    if (!chain_len || chain_count < 0 || !point_count || !out_chain_count)
        return -1;
    if (mode != 0 && mode != 1)
        return -1;
    if (chain_count > 0 && (!cols || !rows))
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int pieces = 0;
        int code;
        int i;
        double* pc;
        double* pr;
        int* pn;
        int* po;
        int piece_cap;
        int point_cap;
        if (n < 0)
            return -1;
        piece_cap = n + 4;
        point_cap = mode == 0 ? piece_cap * 2 : (n + 2) * (n + 2);
        if (point_cap < n)
            point_cap = n;
        pc = (double*)malloc((size_t)point_cap * sizeof(double));
        pr = (double*)malloc((size_t)point_cap * sizeof(double));
        pn = (int*)malloc((size_t)piece_cap * sizeof(int));
        po = (int*)malloc((size_t)piece_cap * sizeof(int));
        if (!pc || !pr || !pn || !po) {
            free(pc);
            free(pr);
            free(pn);
            free(po);
            return -1;
        }
        if (mode == 0)
            code = vizion_segment_lines(cols + at, rows + at, n, max_dist, pc, pr, pn, piece_cap, &pieces);
        else
            code = vizion_segment_angle(cols + at, rows + at, n, max_dist, pc, pr, po, pn, piece_cap, point_cap, &pieces);
        if (code != 0) {
            free(pc);
            free(pr);
            free(pn);
            free(po);
            return code;
        }
        for (i = 0; i < pieces; i++) {
            int off = mode == 0 ? i * 2 : po[i];
            int len = pn[i];
            if (len < 2)
                continue;
            if (!query) {
                if (chains >= chain_capacity || points + len > point_capacity) {
                    free(pc);
                    free(pr);
                    free(pn);
                    free(po);
                    return -2;
                }
                memcpy(out_cols + points, pc + off, (size_t)len * sizeof(double));
                memcpy(out_rows + points, pr + off, (size_t)len * sizeof(double));
                out_chain_len[chains] = len;
            }
            points += len;
            chains++;
        }
        free(pc);
        free(pr);
        free(pn);
        free(po);
        at += n;
    }
    *point_count = points;
    *out_chain_count = chains;
    return 0;
}

/* 高斯窗平滑。偶數窗寬收成下一個奇數，小於 3 收成 3。 */
static int vizion_smooth_one(const double* cols, const double* rows, int n, int width, double* out_c, double* out_r, int* out_n)
{
    int closed;
    int work;
    int half;
    int i;
    int k;
    double sigma;
    double* weights;
    if (width < 3)
        width = 3;
    if ((width & 1) == 0)
        width += 1;
    half = width / 2;
    closed = vizion_closed_poly(cols, rows, n);
    work = closed ? n - 1 : n;
    if (work < 3) {
        for (i = 0; i < n; i++) {
            out_c[i] = cols[i];
            out_r[i] = rows[i];
        }
        *out_n = n;
        return 0;
    }
    sigma = half / 2.0;
    if (sigma < 1e-6)
        sigma = 1e-6;
    weights = (double*)malloc((size_t)width * sizeof(double));
    if (!weights)
        return -1;
    for (k = 0; k < width; k++) {
        double offset = (double)(k - half);
        weights[k] = exp(-0.5 * (offset / sigma) * (offset / sigma));
    }
    for (i = 0; i < work; i++) {
        double acc_c = 0.0;
        double acc_r = 0.0;
        double acc_w = 0.0;
        for (k = 0; k < width; k++) {
            int pos = i + (k - half);
            double pc;
            double pr;
            if (closed) {
                int idx = pos % work;
                if (idx < 0)
                    idx += work;
                pc = cols[idx];
                pr = rows[idx];
            } else if (pos < 0) {
                int mirror = -pos;
                if (mirror > work - 1)
                    mirror = work - 1;
                pc = 2.0 * cols[0] - cols[mirror];
                pr = 2.0 * rows[0] - rows[mirror];
            } else if (pos >= work) {
                int mirror = 2 * (work - 1) - pos;
                if (mirror < 0)
                    mirror = 0;
                pc = 2.0 * cols[work - 1] - cols[mirror];
                pr = 2.0 * rows[work - 1] - rows[mirror];
            } else {
                pc = cols[pos];
                pr = rows[pos];
            }
            acc_c += weights[k] * pc;
            acc_r += weights[k] * pr;
            acc_w += weights[k];
        }
        out_c[i] = acc_c / acc_w;
        out_r[i] = acc_r / acc_w;
    }
    free(weights);
    if (closed) {
        out_c[work] = out_c[0];
        out_r[work] = out_r[0];
        *out_n = work + 1;
    } else {
        *out_n = work;
    }
    return 0;
}

/* 平滑每一條輪廓。少於 2 點的結果丟掉。 */
int vizion_smooth_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, int num_points,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count)
{
    int chain;
    int at = 0;
    int points = 0;
    int chains = 0;
    int query = out_cols == NULL;
    if (!chain_len || chain_count < 0 || !point_count || !out_chain_count)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int out_n = 0;
        double* sc;
        double* sr;
        int cap;
        if (n < 0)
            return -1;
        cap = n + 2;
        sc = (double*)malloc((size_t)cap * sizeof(double));
        sr = (double*)malloc((size_t)cap * sizeof(double));
        if (!sc || !sr) {
            free(sc);
            free(sr);
            return -1;
        }
        if (vizion_smooth_one(cols + at, rows + at, n, num_points, sc, sr, &out_n) != 0) {
            free(sc);
            free(sr);
            return -1;
        }
        if (out_n >= 2) {
            if (!query) {
                if (chains >= chain_capacity || points + out_n > point_capacity) {
                    free(sc);
                    free(sr);
                    return -2;
                }
                memcpy(out_cols + points, sc, (size_t)out_n * sizeof(double));
                memcpy(out_rows + points, sr, (size_t)out_n * sizeof(double));
                out_chain_len[chains] = out_n;
            }
            points += out_n;
            chains++;
        }
        free(sc);
        free(sr);
        at += n;
    }
    *point_count = points;
    *out_chain_count = chains;
    return 0;
}

/* 未閉合且至少 2 點時，把起點補到最後。已閉合不重複加點。 */
int vizion_close_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count)
{
    int chain;
    int at = 0;
    int points = 0;
    int chains = 0;
    int query = out_cols == NULL;
    if (!chain_len || chain_count < 0 || !point_count || !out_chain_count)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int add = n >= 2 && !vizion_closed_poly(cols + at, rows + at, n);
        int out_n = n + add;
        int i;
        if (n < 0)
            return -1;
        if (out_n >= 2) {
            if (!query) {
                if (chains >= chain_capacity || points + out_n > point_capacity)
                    return -2;
                for (i = 0; i < n; i++) {
                    out_cols[points + i] = cols[at + i];
                    out_rows[points + i] = rows[at + i];
                }
                if (add) {
                    out_cols[points + n] = cols[at];
                    out_rows[points + n] = rows[at];
                }
                out_chain_len[chains] = out_n;
            }
            points += out_n;
            chains++;
        }
        at += n;
    }
    *point_count = points;
    *out_chain_count = chains;
    return 0;
}

/* 依中心排序。同分保留原來順序。少於 2 點的輪廓略過。 */
int vizion_sort_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int character, int ascending, int by_column,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count)
{
    int chain;
    int at = 0;
    int kept = 0;
    int i;
    int j;
    int* index;
    int* offset;
    double* key0;
    double* key1;
    int points = 0;
    int query = out_cols == NULL;
    if (!chain_len || chain_count < 0 || !point_count || !out_chain_count)
        return -1;
    index = (int*)malloc((size_t)(chain_count > 0 ? chain_count : 1) * sizeof(int));
    offset = (int*)malloc((size_t)(chain_count > 0 ? chain_count : 1) * sizeof(int));
    key0 = (double*)malloc((size_t)(chain_count > 0 ? chain_count : 1) * sizeof(double));
    key1 = (double*)malloc((size_t)(chain_count > 0 ? chain_count : 1) * sizeof(double));
    if (!index || !offset || !key0 || !key1) {
        free(index);
        free(offset);
        free(key0);
        free(key1);
        return -1;
    }
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double sum_c = 0.0;
        double sum_r = 0.0;
        int k;
        if (n < 0) {
            free(index);
            free(offset);
            free(key0);
            free(key1);
            return -1;
        }
        if (n >= 2) {
            for (k = 0; k < n; k++) {
                sum_c += cols[at + k];
                sum_r += rows[at + k];
            }
            index[kept] = chain;
            offset[kept] = at;
            if (character || !by_column) {
                key0[kept] = sum_r / (double)n;
                key1[kept] = sum_c / (double)n;
            } else {
                key0[kept] = sum_c / (double)n;
                key1[kept] = sum_r / (double)n;
            }
            kept++;
        }
        at += n;
    }
    for (i = 1; i < kept; i++) {
        int id = index[i];
        int off = offset[i];
        double a = key0[i];
        double b = key1[i];
        j = i;
        while (j > 0) {
            int better;
            if (ascending)
                better = a < key0[j - 1] || (a == key0[j - 1] && b < key1[j - 1]);
            else
                better = a > key0[j - 1] || (a == key0[j - 1] && b > key1[j - 1]);
            if (!better)
                break;
            index[j] = index[j - 1];
            offset[j] = offset[j - 1];
            key0[j] = key0[j - 1];
            key1[j] = key1[j - 1];
            j--;
        }
        index[j] = id;
        offset[j] = off;
        key0[j] = a;
        key1[j] = b;
    }
    for (i = 0; i < kept; i++) {
        int n = chain_len[index[i]];
        if (!query) {
            if (i >= chain_capacity || points + n > point_capacity) {
                free(index);
                free(offset);
                free(key0);
                free(key1);
                return -2;
            }
            memcpy(out_cols + points, cols + offset[i], (size_t)n * sizeof(double));
            memcpy(out_rows + points, rows + offset[i], (size_t)n * sizeof(double));
            out_chain_len[i] = n;
        }
        points += n;
    }
    free(index);
    free(offset);
    free(key0);
    free(key1);
    *point_count = points;
    *out_chain_count = kept;
    return 0;
}

/* 每條輪廓的折線長度。開放輪廓不把尾點接回起點。 */
int vizion_length_xld(const double* cols, const double* rows, const int* chain_len, int chain_count, double* lengths)
{
    int chain;
    int at = 0;
    if (!chain_len || chain_count < 0 || (chain_count > 0 && (!cols || !rows || !lengths)))
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double length = 0.0;
        int i;
        if (n < 0)
            return -1;
        for (i = 1; i < n; i++)
            length += vizion_dist(cols[at + i - 1], rows[at + i - 1], cols[at + i], rows[at + i]);
        lengths[chain] = length;
        at += n;
    }
    return 0;
}

/* 依 Size 與 Angle 產生十字。每個中心先畫主軸，再畫垂直軸。 */
int vizion_gen_cross_contour_xld(
    const double* rows, const double* cols, int count, double size, double angle,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count)
{
    double half = size / 2.0;
    double dx = cos(angle) * half;
    double dy = sin(angle) * half;
    double px = -sin(angle) * half;
    double py = cos(angle) * half;
    int i;
    int query = out_cols == NULL;
    if (count < 0 || !point_count || !out_chain_count)
        return -1;
    if (count > 0 && (!rows || !cols))
        return -1;
    if (!query && (chain_capacity < count * 2 || point_capacity < count * 4))
        return -2;
    for (i = 0; i < count; i++) {
        double r = rows[i];
        double c = cols[i];
        if (!query) {
            out_cols[i * 4] = c - dx;
            out_rows[i * 4] = r - dy;
            out_cols[i * 4 + 1] = c + dx;
            out_rows[i * 4 + 1] = r + dy;
            out_cols[i * 4 + 2] = c - px;
            out_rows[i * 4 + 2] = r - py;
            out_cols[i * 4 + 3] = c + px;
            out_rows[i * 4 + 3] = r + py;
            out_chain_len[i * 2] = 2;
            out_chain_len[i * 2 + 1] = 2;
        }
    }
    *point_count = count * 4;
    *out_chain_count = count * 2;
    return 0;
}

/* 振幅截成 0..255。 */
static uint8_t vizion_tools_clip(float value)
{
    if (value < 0.f)
        return 0;
    if (value > 255.f)
        return 255;
    return (uint8_t)value;
}

/* 方向編成 0..255。朝右是 128，零梯度也是 128。 */
static uint8_t vizion_dir_byte(float dx, float dy)
{
    double angle = atan2((double)dy, (double)dx);
    double scaled = (angle + VIZION_PI) / (2.0 * VIZION_PI) * 255.0;
    int rounded = vizion_round_even(scaled);
    if (rounded < 0)
        rounded = 0;
    if (rounded > 255)
        rounded = 255;
    return (uint8_t)rounded;
}

/* 純量 Sobel 方向，振幅和 sobel_amp 同一套梯度。 */
int vizion_sobel_dir_scalar(const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* amp, uint8_t* dir)
{
    float* dx;
    float* dy;
    int count;
    int i;
    if (!gray || !amp || !dir || width < 1 || height < 1 || size < 1 || (size % 2) == 0 || size > 31)
        return -1;
    count = width * height;
    dx = (float*)malloc((size_t)count * sizeof(float));
    dy = (float*)malloc((size_t)count * sizeof(float));
    if (!dx || !dy) {
        free(dx);
        free(dy);
        return -1;
    }
    if (vizion_sobel_grad(gray, width, height, size, dx, dy) != 0) {
        free(dx);
        free(dy);
        return -1;
    }
    for (i = 0; i < count; i++) {
        float mag = sum_sqrt ? sqrtf(dx[i] * dx[i] + dy[i] * dy[i]) : fabsf(dx[i]) + fabsf(dy[i]);
        amp[i] = vizion_tools_clip(mag);
        dir[i] = vizion_dir_byte(dx[i], dy[i]);
    }
    free(dx);
    free(dy);
    return 0;
}

/* Sobel 振幅與方向。振幅走既有 SIMD，方向用同一組梯度。 */
int vizion_sobel_dir(const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* amp, uint8_t* dir)
{
    float* dx;
    float* dy;
    int count;
    int i;
    if (!gray || !amp || !dir || width < 1 || height < 1 || size < 1 || (size % 2) == 0 || size > 31)
        return -1;
    if (vizion_sobel_amp(gray, width, height, size, sum_sqrt, amp) != 0)
        return -1;
    count = width * height;
    dx = (float*)malloc((size_t)count * sizeof(float));
    dy = (float*)malloc((size_t)count * sizeof(float));
    if (!dx || !dy) {
        free(dx);
        free(dy);
        return -1;
    }
    if (vizion_sobel_grad(gray, width, height, size, dx, dy) != 0) {
        free(dx);
        free(dy);
        return -1;
    }
    for (i = 0; i < count; i++)
        dir[i] = vizion_dir_byte(dx[i], dy[i]);
    free(dx);
    free(dy);
    return 0;
}
