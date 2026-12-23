#include "vizion_core.h"
#include "contour_xld_internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 輪廓：Sobel 振幅、區域轉 XLD、橢圓／矩形擬合、輪廓合併。擬合與合併的點序、角度和 Python 參考相同。 */

/* SSE2 振幅入口，實作在 contour_xld_sse2.c。 */
int vizion_sobel_amp_sse2(const float* dx, const float* dy, int count, int sum_sqrt, uint8_t* out);
/* AVX2 振幅入口，實作在 contour_xld_avx2.c。 */
int vizion_sobel_amp_avx2(const float* dx, const float* dy, int count, int sum_sqrt, uint8_t* out);

static const int k_chain_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int k_chain_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

/* 邊界鏡射且不重複邊緣像素，對齊 OpenCV REFLECT_101。 */
static int vizion_reflect101(int position, int length)
{
    if ((unsigned)position < (unsigned)length)
        return position;
    if (length <= 1)
        return 0;
    do {
        if (position < 0)
            position = -position;
        else
            position = (length - 1) - (position - (length - 1));
    } while ((unsigned)position >= (unsigned)length);
    return position;
}

/* 依核大小與微分階數產生可分離 Sobel 核；Size 為 1 時微分軸改用 3。 */
static void vizion_sobel_kernels(int ksize, int dx, int dy, float* kx, int* kxn, float* ky, int* kyn)
{
    int ksize_x = ksize;
    int ksize_y = ksize;
    int ker[34];
    int i;
    int j;
    int k;
    if (ksize_x == 1 && dx > 0)
        ksize_x = 3;
    if (ksize_y == 1 && dy > 0)
        ksize_y = 3;
    *kxn = ksize_x;
    *kyn = ksize_y;
    for (k = 0; k < 2; k++) {
        float* kernel = k == 0 ? kx : ky;
        int order = k == 0 ? dx : dy;
        int size = k == 0 ? ksize_x : ksize_y;
        if (size == 1) {
            ker[0] = 1;
        } else if (size == 3) {
            if (order == 0) {
                ker[0] = 1;
                ker[1] = 2;
                ker[2] = 1;
            } else if (order == 1) {
                ker[0] = -1;
                ker[1] = 0;
                ker[2] = 1;
            } else {
                ker[0] = 1;
                ker[1] = -2;
                ker[2] = 1;
            }
        } else {
            int oldval;
            int newval;
            ker[0] = 1;
            for (i = 0; i < size; i++)
                ker[i + 1] = 0;
            for (i = 0; i < size - order - 1; i++) {
                oldval = ker[0];
                for (j = 1; j <= size; j++) {
                    newval = ker[j] + ker[j - 1];
                    ker[j - 1] = oldval;
                    oldval = newval;
                }
            }
            for (i = 0; i < order; i++) {
                oldval = -ker[0];
                for (j = 1; j <= size; j++) {
                    newval = ker[j - 1] - ker[j];
                    ker[j - 1] = oldval;
                    oldval = newval;
                }
            }
        }
        for (i = 0; i < size; i++)
            kernel[i] = (float)ker[i];
    }
}

/* 判斷一維核是否左右對稱。 */
static int vizion_kernel_symmetric(const float* kernel, int n)
{
    int i;
    for (i = 0; i < n; i++) {
        if (kernel[i] != kernel[n - 1 - i])
            return 0;
    }
    return 1;
}

/* 判斷一維核是否左右反對稱。 */
static int vizion_kernel_antisymmetric(const float* kernel, int n)
{
    int i;
    for (i = 0; i < n; i++) {
        if (kernel[i] != -kernel[n - 1 - i])
            return 0;
    }
    return 1;
}

/* 直向濾波對齊 OpenCV 的對稱／反對稱欄濾波：成對相加減，角點的導數因此剛好是 0。 */
static float vizion_sobel_column(const float* mid, int width, int height, int row, int col, const float* ky, int kyn)
{
    int ay = kyn / 2;
    int k;
    if (kyn == 1)
        return mid[(size_t)row * (size_t)width + col];
    if (vizion_kernel_symmetric(ky, kyn)) {
        int yy = vizion_reflect101(row, height);
        float sum = ky[ay] * mid[(size_t)yy * (size_t)width + col];
        for (k = 1; k <= ay; k++) {
            int up = vizion_reflect101(row - k, height);
            int down = vizion_reflect101(row + k, height);
            sum += ky[ay + k] * (mid[(size_t)down * (size_t)width + col] + mid[(size_t)up * (size_t)width + col]);
        }
        return sum;
    }
    if (vizion_kernel_antisymmetric(ky, kyn)) {
        float sum = 0.f;
        for (k = 1; k <= ay; k++) {
            int up = vizion_reflect101(row - k, height);
            int down = vizion_reflect101(row + k, height);
            sum += ky[ay + k] * (mid[(size_t)down * (size_t)width + col] - mid[(size_t)up * (size_t)width + col]);
        }
        return sum;
    }
    {
        float sum = 0.f;
        for (k = 0; k < kyn; k++) {
            int yy = vizion_reflect101(row + k - ay, height);
            sum += ky[k] * mid[(size_t)yy * (size_t)width + col];
        }
        return sum;
    }
}

/* 先橫向再直向做可分離 Sobel，中間結果用單精度。 */
static int vizion_sep_sobel(
    const uint8_t* gray, int width, int height,
    const float* kx, int kxn, const float* ky, int kyn, float* dst)
{
    float* mid;
    int row;
    int col;
    int k;
    int ax = kxn / 2;
    mid = (float*)malloc((size_t)width * (size_t)height * sizeof(float));
    if (!mid)
        return -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float sum = 0.f;
            for (k = 0; k < kxn; k++) {
                int xx = vizion_reflect101(col + k - ax, width);
                sum += kx[k] * (float)gray[(size_t)row * (size_t)width + xx];
            }
            mid[(size_t)row * (size_t)width + col] = sum;
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++)
            dst[(size_t)row * (size_t)width + col] = vizion_sobel_column(mid, width, height, row, col, ky, kyn);
    }
    free(mid);
    return 0;
}

/* 振幅小於 0 記成 0，大於 255 記成 255，其餘直接截成整數。 */
static uint8_t vizion_clip_u8(float value)
{
    if (value < 0.f)
        return 0;
    if (value > 255.f)
        return 255;
    return (uint8_t)value;
}

/* 振幅是單精度平方和的正確捨入平方根。 */
static float vizion_sobel_magnitude(float dx, float dy)
{
    return sqrtf(dx * dx + dy * dy);
}

/* 可分離 Sobel 梯度，邊界 REFLECT_101，和 sobel_amp 同一套核。 */
int vizion_sobel_grad(const uint8_t* gray, int width, int height, int size, float* dx, float* dy)
{
    float kx[32];
    float ky[32];
    int kxn = 0;
    int kyn = 0;
    if (!gray || !dx || !dy || width < 1 || height < 1 || size < 1 || (size % 2) == 0 || size > 31)
        return -1;
    vizion_sobel_kernels(size, 1, 0, kx, &kxn, ky, &kyn);
    if (vizion_sep_sobel(gray, width, height, kx, kxn, ky, kyn, dx) != 0)
        return -1;
    vizion_sobel_kernels(size, 0, 1, kx, &kxn, ky, &kyn);
    if (vizion_sep_sobel(gray, width, height, kx, kxn, ky, kyn, dy) != 0)
        return -1;
    return 0;
}

/* 純量 Sobel 振幅，用來和 SIMD 路徑逐像素比對。 */
int vizion_sobel_amp_scalar(const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* out)
{
    float* dx;
    float* dy;
    int count;
    int i;
    if (!gray || !out || width < 1 || height < 1 || size < 1 || (size % 2) == 0 || size > 31)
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
        float mag;
        if (sum_sqrt)
            mag = vizion_sobel_magnitude(dx[i], dy[i]);
        else
            mag = fabsf(dx[i]) + fabsf(dy[i]);
        out[i] = vizion_clip_u8(mag);
    }
    free(dx);
    free(dy);
    return 0;
}

/* Sobel 振幅：可分離核對齊 OpenCV，邊界 REFLECT_101，輸出截成 8 位元。 */
int vizion_sobel_amp(const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* out)
{
    float* dx;
    float* dy;
    int count;
    int flags;
    int i;
    if (!gray || !out || width < 1 || height < 1 || size < 1 || (size % 2) == 0 || size > 31)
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
    flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2) {
        if (vizion_sobel_amp_avx2(dx, dy, count, sum_sqrt, out) == 0) {
            free(dx);
            free(dy);
            return 0;
        }
    }
    if (flags & VIZION_CPU_SELECTED_SSE2) {
        if (vizion_sobel_amp_sse2(dx, dy, count, sum_sqrt, out) == 0) {
            free(dx);
            free(dy);
            return 0;
        }
    }
    for (i = 0; i < count; i++) {
        float mag;
        if (sum_sqrt)
            mag = vizion_sobel_magnitude(dx[i], dy[i]);
        else
            mag = fabsf(dx[i]) + fabsf(dy[i]);
        out[i] = vizion_clip_u8(mag);
    }
    free(dx);
    free(dy);
    return 0;
}

typedef struct {
    int parent;
    int first_child;
    int prev;
    int next;
    int ctable_next;
    int is_hole;
    int origin_x;
    int origin_y;
    int brect_x;
    int brect_y;
    int brect_w;
    int brect_h;
    int pt0;
    int npts;
} vizion_cnode;

typedef struct {
    double* cols;
    double* rows;
    int* chain_len;
    int point_cap;
    int chain_cap;
    int points;
    int chains;
    int overflow;
} vizion_xld_out;

/* 把八連通方向換成影像緩衝區的位移。 */
static int vizion_delta(int s, int step)
{
    int dir = s & 7;
    return k_chain_dx[dir] + k_chain_dy[dir] * step;
}

/* 沿區域邊界追一條輪廓，點是整數像素座標。 */
static int vizion_fetch_xld(
    signed char* img, int step, int x, int y, int is_hole, signed char nbd,
    double* cols, double* rows, int cap, int* npts,
    int* brect_x, int* brect_y, int* brect_w, int* brect_h)
{
    signed char* i0 = img + y * step + x;
    signed char* i1;
    signed char* i3;
    signed char* i4 = 0;
    int s_end = is_hole ? 0 : 4;
    int s = s_end;
    int px = x - 1;
    int py = y - 1;
    int minx = px;
    int miny = py;
    int maxx = px;
    int maxy = py;
    int guard = 0;
    int limit = step * 8 + 16;
    int count = 0;
    do {
        s = (s - 1) & 7;
        i1 = i0 + vizion_delta(s, step);
    } while (*i1 == 0 && s != s_end);
    if (s == s_end) {
        *i0 = (signed char)(nbd | (signed char)0x80);
        if (count >= cap)
            return -2;
        cols[count] = (double)px;
        rows[count] = (double)py;
        count++;
    } else {
        int prev_s = s ^ 4;
        i3 = i0;
        for (;;) {
            if (++guard > limit)
                return -1;
            s_end = s;
            if (s > 15)
                s = 15;
            while (s < 15) {
                s++;
                i4 = i3 + vizion_delta(s, step);
                if (*i4 != 0)
                    break;
            }
            s &= 7;
            if ((unsigned)(s - 1) < (unsigned)s_end)
                *i3 = (signed char)(nbd | (signed char)0x80);
            else if (*i3 == 1)
                *i3 = nbd;
            if (s != prev_s || 1) {
                if (count >= cap)
                    return -2;
                cols[count] = (double)px;
                rows[count] = (double)py;
                count++;
            }
            if (s != prev_s) {
                if (px < minx)
                    minx = px;
                else if (px > maxx)
                    maxx = px;
                if (py < miny)
                    miny = py;
                else if (py > maxy)
                    maxy = py;
            }
            prev_s = s;
            px += k_chain_dx[s];
            py += k_chain_dy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    }
    *npts = count;
    *brect_x = minx;
    *brect_y = miny;
    *brect_w = maxx - minx + 1;
    *brect_h = maxy - miny + 1;
    return 0;
}

/* 重走一條已標記輪廓，判斷指定像素是否在這條邊界上。 */
static int vizion_trace_hit(
    const signed char* img, int step, int start_x, int start_y, int is_hole, int end_x, int end_y)
{
    const signed char* i0 = img + start_y * step + start_x;
    const signed char* stop = img + end_y * step + end_x;
    const signed char* i1;
    const signed char* i3;
    const signed char* i4 = 0;
    int s_end = is_hole ? 0 : 4;
    int s = s_end;
    do {
        s = (s - 1) & 7;
        i1 = i0 + vizion_delta(s, step);
    } while (*i1 == 0 && s != s_end);
    i3 = i0;
    if (s != s_end) {
        for (;;) {
            const signed char* i5;
            int t;
            s = s > 15 ? 15 : s;
            while (s < 15) {
                s++;
                i4 = i3 + vizion_delta(s, step);
                if (*i4 != 0)
                    break;
            }
            if (i3 == stop) {
                if ((*i3 & (signed char)0x80) == 0)
                    return 1;
                t = s;
                for (;;) {
                    t = (t - 1) & 7;
                    i5 = i3 + vizion_delta(t, step);
                    if (*i5 != 0)
                        break;
                    if (t == 0)
                        return 1;
                }
            }
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    } else {
        return i3 == stop;
    }
    return 0;
}

/* 走到同一層最後一個兄弟節點。 */
static int vizion_last_sibling(const vizion_cnode* nodes, int e)
{
    if (e < 0)
        return -1;
    while (nodes[e].next != -1)
        e = nodes[e].next;
    return e;
}

/* 把新輪廓掛到父節點的孩子清單最前面。 */
static void vizion_add_child(vizion_cnode* nodes, int parent, int child)
{
    nodes[child].parent = parent;
    nodes[child].prev = -1;
    nodes[child].next = nodes[parent].first_child;
    if (nodes[parent].first_child != -1)
        nodes[nodes[parent].first_child].prev = child;
    nodes[parent].first_child = child;
}

/* 依外框與邊界追蹤找出這條輪廓的父輪廓。 */
static int vizion_find_parent(
    signed char* img, int step, vizion_cnode* nodes, int* ctable,
    int last_x, int last_y, int y, int lval, int par)
{
    int res = par;
    int cur = ctable[lval & 127];
    while (cur != -1) {
        if ((last_x - nodes[cur].brect_x) < nodes[cur].brect_w &&
            (last_y - nodes[cur].brect_y) < nodes[cur].brect_h) {
            if (res != -1) {
                if (vizion_trace_hit(img, step, nodes[res].origin_x, nodes[res].origin_y, nodes[res].is_hole, last_x, y))
                    break;
            }
            res = cur;
        }
        cur = nodes[cur].ctable_next;
    }
    return res;
}

/* 依 Suzuki 階層輸出輪廓，少於 2 點的丟掉。 */
static int vizion_emit_tree(const vizion_cnode* nodes, int node_count, const double* cols, const double* rows, vizion_xld_out* out)
{
    int* stack;
    int top = 0;
    int i;
    if (node_count <= 1)
        return 0;
    stack = (int*)malloc((size_t)node_count * sizeof(int));
    if (!stack)
        return -1;
    stack[top++] = 0;
    while (top > 0) {
        int idx = stack[--top];
        int cur;
        if (idx != 0) {
            int n = nodes[idx].npts;
            if (n >= 2) {
                if (out->chains >= out->chain_cap || out->points + n > out->point_cap) {
                    out->overflow = 1;
                } else {
                    for (i = 0; i < n; i++) {
                        out->cols[out->points + i] = cols[nodes[idx].pt0 + i];
                        out->rows[out->points + i] = rows[nodes[idx].pt0 + i];
                    }
                    out->chain_len[out->chains] = n;
                    out->points += n;
                    out->chains++;
                }
            } else if (out->cols == 0) {
                /* 少於 2 點的輪廓丟掉，和 Python 相同。 */
            }
            if (n < 2 && out->cols == 0) {
                /* 容量探測也不計入短輪廓。 */
            }
        }
        cur = vizion_last_sibling(nodes, nodes[idx].first_child);
        while (cur != -1) {
            if (top >= node_count) {
                free(stack);
                return -1;
            }
            stack[top++] = cur;
            cur = nodes[cur].prev;
        }
    }
    free(stack);
    return out->overflow ? -2 : 0;
}

/* 掃描區域並追出 border 或 border_holes 輪廓。 */
static int vizion_scan_contours(const uint8_t* mask, int width, int height, int mode, vizion_xld_out* out)
{
    signed char* img = 0;
    vizion_cnode* nodes = 0;
    double* cols = 0;
    double* rows = 0;
    int* ctable = 0;
    int pad_w = width + 2;
    int pad_h = height + 2;
    int step = pad_w;
    int cap_pts;
    int cap_nodes;
    int node_count = 1;
    int pt_count = 0;
    int y;
    int x;
    int prev;
    int p;
    int last_x = 0;
    int last_y = 1;
    signed char nbd = 2;
    int simple = mode == 0;
    int code = -1;
    int i;
    if (width < 1 || height < 1 || pad_w > INT_MAX / pad_h)
        return -1;
    cap_pts = width * height * 4 + 16;
    cap_nodes = width * height + 8;
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    nodes = (vizion_cnode*)calloc((size_t)cap_nodes, sizeof(vizion_cnode));
    cols = (double*)malloc((size_t)cap_pts * sizeof(double));
    rows = (double*)malloc((size_t)cap_pts * sizeof(double));
    ctable = (int*)malloc(128 * sizeof(int));
    if (!img || !nodes || !cols || !rows || !ctable)
        goto done;
    for (i = 0; i < 128; i++)
        ctable[i] = -1;
    nodes[0].parent = -1;
    nodes[0].first_child = -1;
    nodes[0].prev = -1;
    nodes[0].next = -1;
    nodes[0].is_hole = 1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (mask[(size_t)y * (size_t)width + x])
                img[(y + 1) * step + (x + 1)] = 1;
        }
    }
    for (y = 1; y <= height; y++) {
        prev = 0;
        x = 1;
        last_y = y;
        last_x = 0;
        while (x <= width) {
            int is_hole = 0;
            int start_x;
            int npts = 0;
            int parent = 0;
            signed char nbd_now;
            p = img[y * step + x];
            if (p == prev) {
                x++;
                continue;
            }
            if (!(prev == 0 && p == 1)) {
                if (p != 0 || prev < 1) {
                    prev = p;
                    if (prev & ~1)
                        last_x = x, last_y = y;
                    x++;
                    continue;
                }
                if (prev & ~1)
                    last_x = x - 1, last_y = y;
                is_hole = 1;
            }
            if (simple && (is_hole || img[last_y * step + last_x] > 0)) {
                prev = p;
                if (prev & ~1)
                    last_x = x, last_y = y;
                x++;
                continue;
            }
            if (simple || (!is_hole) || last_x <= 0) {
                parent = 0;
            } else {
                int lval = img[last_y * step + last_x] & 0x7F;
                parent = vizion_find_parent(img, step, nodes, ctable, last_x, last_y, y, lval, -1);
                if (parent < 0)
                    parent = 0;
                if (nodes[parent].is_hole == is_hole) {
                    if (nodes[parent].parent != -1)
                        parent = nodes[parent].parent;
                    else
                        parent = 0;
                }
            }
            last_y = y;
            last_x = x - (is_hole ? 1 : 0);
            start_x = last_x;
            if (node_count >= cap_nodes)
                goto done;
            nbd_now = simple ? 2 : nbd;
            if (!simple) {
                nbd = (signed char)((nbd + 1) & 0x7F);
                if (nbd == 0)
                    nbd = (signed char)(1 | 2);
            }
            if (vizion_fetch_xld(img, step, start_x, y, is_hole, nbd_now, cols + pt_count, rows + pt_count, cap_pts - pt_count, &npts,
                    &nodes[node_count].brect_x, &nodes[node_count].brect_y, &nodes[node_count].brect_w, &nodes[node_count].brect_h) != 0)
                goto done;
            nodes[node_count].is_hole = is_hole;
            nodes[node_count].origin_x = start_x;
            nodes[node_count].origin_y = y;
            nodes[node_count].pt0 = pt_count;
            nodes[node_count].npts = npts;
            nodes[node_count].parent = -1;
            nodes[node_count].first_child = -1;
            nodes[node_count].prev = -1;
            nodes[node_count].next = -1;
            nodes[node_count].ctable_next = -1;
            if (!simple) {
                int lval = nbd_now & 0x7F;
                nodes[node_count].ctable_next = ctable[lval];
                ctable[lval] = node_count;
            }
            vizion_add_child(nodes, parent, node_count);
            pt_count += npts;
            node_count++;
            prev = img[y * step + x];
            x = x + 1;
        }
    }
    if (!out->cols || !out->rows || !out->chain_len) {
        out->points = 0;
        out->chains = 0;
        /* 先數需要的容量。 */
        {
            vizion_xld_out probe = *out;
            probe.cols = (double*)1;
            probe.rows = (double*)1;
            probe.chain_len = (int*)1;
            probe.point_cap = INT_MAX / 4;
            probe.chain_cap = INT_MAX / 4;
            probe.points = 0;
            probe.chains = 0;
            probe.overflow = 0;
            /* 不能真的寫入假指標，改走計數。 */
            (void)probe;
        }
        {
            int* stack = (int*)malloc((size_t)node_count * sizeof(int));
            int top = 0;
            if (!stack)
                goto done;
            stack[top++] = 0;
            while (top > 0) {
                int idx = stack[--top];
                int cur;
                if (idx != 0 && nodes[idx].npts >= 2) {
                    out->points += nodes[idx].npts;
                    out->chains += 1;
                }
                cur = vizion_last_sibling(nodes, nodes[idx].first_child);
                while (cur != -1) {
                    stack[top++] = cur;
                    cur = nodes[cur].prev;
                }
            }
            free(stack);
        }
        code = 0;
        goto done;
    }
    code = vizion_emit_tree(nodes, node_count, cols, rows, out);
done:
    free(img);
    free(nodes);
    free(cols);
    free(rows);
    free(ctable);
    return code;
}

typedef struct {
    int key_c;
    int key_r;
    int* ends_c;
    int* ends_r;
    int nend;
    int cap;
    int used;
} vizion_link;

/* 在半像素邊的起點表裡找同一個點。 */
static int vizion_link_find(vizion_link* links, int nlink, int c, int r)
{
    int i;
    for (i = 0; i < nlink; i++) {
        if (links[i].used && links[i].key_c == c && links[i].key_r == r)
            return i;
    }
    return -1;
}

/* 把一條半像素邊加進起點的出邊清單。 */
static int vizion_link_add(vizion_link** links, int* nlink, int* cap, int c, int r, int ec, int er)
{
    int idx = vizion_link_find(*links, *nlink, c, r);
    if (idx < 0) {
        if (*nlink >= *cap) {
            int ncap = *cap * 2 + 8;
            vizion_link* grown = (vizion_link*)realloc(*links, (size_t)ncap * sizeof(vizion_link));
            if (!grown)
                return -1;
            *links = grown;
            *cap = ncap;
        }
        idx = *nlink;
        (*nlink)++;
        (*links)[idx].key_c = c;
        (*links)[idx].key_r = r;
        (*links)[idx].ends_c = 0;
        (*links)[idx].ends_r = 0;
        (*links)[idx].nend = 0;
        (*links)[idx].cap = 0;
        (*links)[idx].used = 1;
    }
    if ((*links)[idx].nend >= (*links)[idx].cap) {
        int ncap = (*links)[idx].cap * 2 + 4;
        int* nc = (int*)realloc((*links)[idx].ends_c, (size_t)ncap * sizeof(int));
        int* nr = (int*)realloc((*links)[idx].ends_r, (size_t)ncap * sizeof(int));
        if (!nc || !nr) {
            free(nc);
            free(nr);
            return -1;
        }
        (*links)[idx].ends_c = nc;
        (*links)[idx].ends_r = nr;
        (*links)[idx].cap = ncap;
    }
    (*links)[idx].ends_c[(*links)[idx].nend] = ec;
    (*links)[idx].ends_r[(*links)[idx].nend] = er;
    (*links)[idx].nend++;
    return 0;
}

/* 半像素點先比行、再比列，決定走邊順序。 */
static int vizion_pair_less(int c0, int r0, int c1, int r1)
{
    if (c0 != c1)
        return c0 < c1;
    return r0 < r1;
}

/* 沿區域與背景之間的邊走出閉合圈，座標除以 2 得到半像素。 */
static int vizion_center_lines(const uint8_t* mask, int width, int height, vizion_xld_out* out)
{
    vizion_link* links = 0;
    int nlink = 0;
    int cap = 0;
    int row;
    int col;
    int i;
    int code = -1;
    int any = 0;
    for (i = 0; i < width * height; i++) {
        if (mask[i]) {
            any = 1;
            break;
        }
    }
    if (!any) {
        out->points = 0;
        out->chains = 0;
        return 0;
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int left;
            int up;
            int right;
            int down;
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            left = col == 0 || !mask[(size_t)row * (size_t)width + (col - 1)];
            up = row == 0 || !mask[(size_t)(row - 1) * (size_t)width + col];
            right = col + 1 == width || !mask[(size_t)row * (size_t)width + (col + 1)];
            down = row + 1 == height || !mask[(size_t)(row + 1) * (size_t)width + col];
            if (left) {
                int c0 = (int)lround((col - 0.5) * 2.0);
                int r0 = (int)lround((row + 0.5) * 2.0);
                int c1 = (int)lround((col - 0.5) * 2.0);
                int r1 = (int)lround((row - 0.5) * 2.0);
                if (vizion_link_add(&links, &nlink, &cap, c0, r0, c1, r1) != 0)
                    goto done;
            }
            if (up) {
                int c0 = (int)lround((col - 0.5) * 2.0);
                int r0 = (int)lround((row - 0.5) * 2.0);
                int c1 = (int)lround((col + 0.5) * 2.0);
                int r1 = (int)lround((row - 0.5) * 2.0);
                if (vizion_link_add(&links, &nlink, &cap, c0, r0, c1, r1) != 0)
                    goto done;
            }
            if (right) {
                int c0 = (int)lround((col + 0.5) * 2.0);
                int r0 = (int)lround((row - 0.5) * 2.0);
                int c1 = (int)lround((col + 0.5) * 2.0);
                int r1 = (int)lround((row + 0.5) * 2.0);
                if (vizion_link_add(&links, &nlink, &cap, c0, r0, c1, r1) != 0)
                    goto done;
            }
            if (down) {
                int c0 = (int)lround((col + 0.5) * 2.0);
                int r0 = (int)lround((row + 0.5) * 2.0);
                int c1 = (int)lround((col - 0.5) * 2.0);
                int r1 = (int)lround((row + 0.5) * 2.0);
                if (vizion_link_add(&links, &nlink, &cap, c0, r0, c1, r1) != 0)
                    goto done;
            }
        }
    }
    while (nlink > 0) {
        int start = -1;
        int nxt_c;
        int nxt_r;
        int start_c;
        int start_r;
        int* loop_c;
        int* loop_r;
        int nloop = 0;
        int loop_cap = 16;
        int idx;
        int e;
        double area = 0.0;
        for (i = 0; i < nlink; i++) {
            if (!links[i].used || links[i].nend <= 0)
                continue;
            if (start < 0 || vizion_pair_less(links[i].key_c, links[i].key_r, links[start].key_c, links[start].key_r))
                start = i;
        }
        if (start < 0)
            break;
        start_c = links[start].key_c;
        start_r = links[start].key_r;
        e = 0;
        for (i = 1; i < links[start].nend; i++) {
            if (vizion_pair_less(links[start].ends_c[i], links[start].ends_r[i], links[start].ends_c[e], links[start].ends_r[e]))
                e = i;
        }
        nxt_c = links[start].ends_c[e];
        nxt_r = links[start].ends_r[e];
        links[start].ends_c[e] = links[start].ends_c[links[start].nend - 1];
        links[start].ends_r[e] = links[start].ends_r[links[start].nend - 1];
        links[start].nend--;
        if (links[start].nend == 0)
            links[start].used = 0;
        loop_c = (int*)malloc((size_t)loop_cap * sizeof(int));
        loop_r = (int*)malloc((size_t)loop_cap * sizeof(int));
        if (!loop_c || !loop_r) {
            free(loop_c);
            free(loop_r);
            goto done;
        }
        loop_c[nloop] = start_c;
        loop_r[nloop] = start_r;
        nloop++;
        loop_c[nloop] = nxt_c;
        loop_r[nloop] = nxt_r;
        nloop++;
        while (!(nxt_c == start_c && nxt_r == start_r)) {
            idx = vizion_link_find(links, nlink, nxt_c, nxt_r);
            if (idx < 0 || links[idx].nend <= 0)
                break;
            e = 0;
            for (i = 1; i < links[idx].nend; i++) {
                if (vizion_pair_less(links[idx].ends_c[i], links[idx].ends_r[i], links[idx].ends_c[e], links[idx].ends_r[e]))
                    e = i;
            }
            nxt_c = links[idx].ends_c[e];
            nxt_r = links[idx].ends_r[e];
            links[idx].ends_c[e] = links[idx].ends_c[links[idx].nend - 1];
            links[idx].ends_r[e] = links[idx].ends_r[links[idx].nend - 1];
            links[idx].nend--;
            if (links[idx].nend == 0)
                links[idx].used = 0;
            if (nloop >= loop_cap) {
                int ncap = loop_cap * 2;
                int* gc = (int*)realloc(loop_c, (size_t)ncap * sizeof(int));
                int* gr = (int*)realloc(loop_r, (size_t)ncap * sizeof(int));
                if (!gc || !gr) {
                    free(gc ? gc : loop_c);
                    free(gr ? gr : loop_r);
                    goto done;
                }
                loop_c = gc;
                loop_r = gr;
                loop_cap = ncap;
            }
            loop_c[nloop] = nxt_c;
            loop_r[nloop] = nxt_r;
            nloop++;
        }
        if (!(loop_c[nloop - 1] == start_c && loop_r[nloop - 1] == start_r) || nloop < 5) {
            free(loop_c);
            free(loop_r);
            continue;
        }
        for (i = 0; i < nloop - 1; i++)
            area += (double)loop_c[i] * (double)loop_r[i + 1] - (double)loop_c[i + 1] * (double)loop_r[i];
        if (area <= 0.0) {
            free(loop_c);
            free(loop_r);
            continue;
        }
        if (!out->cols || !out->rows || !out->chain_len) {
            out->points += nloop;
            out->chains += 1;
        } else if (out->chains >= out->chain_cap || out->points + nloop > out->point_cap) {
            free(loop_c);
            free(loop_r);
            code = -2;
            goto done;
        } else {
            for (i = 0; i < nloop; i++) {
                out->cols[out->points + i] = loop_c[i] / 2.0;
                out->rows[out->points + i] = loop_r[i] / 2.0;
            }
            out->chain_len[out->chains] = nloop;
            out->points += nloop;
            out->chains++;
        }
        free(loop_c);
        free(loop_r);
    }
    code = 0;
done:
    if (links) {
        for (i = 0; i < nlink; i++) {
            free(links[i].ends_c);
            free(links[i].ends_r);
        }
        /* nlink may have been left as original allocated count; free all allocated slots */
    }
    if (links) {
        /* realloc grew to cap, but nlink is current count; free remaining unused by walking cap? we only allocated nlink entries that were initialized. */
        for (i = 0; i < nlink; i++) {
            /* already freed above if we iterate nlink after loop; after while nlink still old count */
        }
    }
    /* The first free loop used nlink after compaction was NOT done, so nlink is still the allocated used count. Good. */
    free(links);
    return code;
}

/* 區域轉輪廓。mode 0 是 border，1 是 border_holes，2 是 center。少於 2 點的輪廓丟掉。 */
int vizion_contour_region_xld(
    const uint8_t* mask, int width, int height, int mode,
    double* cols, double* rows, int* chain_len,
    int point_capacity, int chain_capacity,
    int* point_count, int* chain_count)
{
    vizion_xld_out out;
    int code;
    if (!mask || !point_count || !chain_count || width < 1 || height < 1)
        return -1;
    if (mode < 0 || mode > 2)
        return -1;
    if (point_capacity < 0 || chain_capacity < 0)
        return -1;
    out.cols = cols;
    out.rows = rows;
    out.chain_len = chain_len;
    out.point_cap = point_capacity;
    out.chain_cap = chain_capacity;
    out.points = 0;
    out.chains = 0;
    out.overflow = 0;
    if (mode == 2)
        code = vizion_center_lines(mask, width, height, &out);
    else
        code = vizion_scan_contours(mask, width, height, mode, &out);
    *point_count = out.points;
    *chain_count = out.chains;
    return code;
}

typedef struct {
    uint64_t state_hi;
    uint64_t state_lo;
    uint64_t inc_hi;
    uint64_t inc_lo;
    int has_u32;
    uint32_t uinteger;
} vizion_pcg64;

/* 兩個 64 位元整數相乘，拆成高 64 位與低 64 位。 */
static void vizion_mul64(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo)
{
#if defined(__SIZEOF_INT128__)
    __uint128_t p = (__uint128_t)a * (__uint128_t)b;
    *lo = (uint64_t)p;
    *hi = (uint64_t)(p >> 64);
#else
    uint64_t a0 = (uint32_t)a;
    uint64_t a1 = a >> 32;
    uint64_t b0 = (uint32_t)b;
    uint64_t b1 = b >> 32;
    uint64_t p0 = a0 * b0;
    uint64_t p1 = a0 * b1;
    uint64_t p2 = a1 * b0;
    uint64_t p3 = a1 * b1;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    *lo = (p0 & 0xffffffffULL) | (mid << 32);
    *hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
}

/* 兩個 128 位元整數相加。 */
static void vizion_add128(uint64_t* hi, uint64_t* lo, uint64_t bhi, uint64_t blo)
{
    uint64_t sum = *lo + blo;
    uint64_t carry = sum < *lo;
    *lo = sum;
    *hi = *hi + bhi + carry;
}

/* 128 位元整數相乘，只留低 128 位。 */
static void vizion_mul128(uint64_t ahi, uint64_t alo, uint64_t bhi, uint64_t blo, uint64_t* hi, uint64_t* lo)
{
    uint64_t h;
    uint64_t l;
    uint64_t t;
    vizion_mul64(alo, blo, &h, &l);
    t = h;
    *lo = l;
    *hi = ahi * blo + alo * bhi + t;
}

/* 64 位元整數向右旋轉。 */
static uint64_t vizion_rotr64(uint64_t value, unsigned rot)
{
    rot &= 63u;
    if (rot == 0)
        return value;
    return (value >> rot) | (value << (64u - rot));
}

/* numpy SeedSequence 的雜湊混合。 */
static uint32_t vizion_hashmix(uint32_t value, uint32_t* hash_const)
{
    value ^= hash_const[0];
    hash_const[0] *= 0x931e8875u;
    value *= hash_const[0];
    value ^= value >> 16;
    return value;
}

/* numpy SeedSequence 的 32 位元混合。 */
static uint32_t vizion_mix32(uint32_t x, uint32_t y)
{
    uint32_t result = 0xca01f9ddu * x - 0x4973f715u * y;
    result ^= result >> 16;
    return result;
}

/* 用種子 0 產生 numpy default_rng 的初始狀態。 */
static void vizion_seedseq0(uint64_t out4[4])
{
    uint32_t pool[4];
    uint32_t hash_const = 0x43b0d7e5u;
    uint32_t hash_b = 0x8b51f9ddu;
    uint32_t state[8];
    int i;
    int src;
    int dst;
    pool[0] = vizion_hashmix(0, &hash_const);
    for (i = 1; i < 4; i++)
        pool[i] = vizion_hashmix(0, &hash_const);
    for (src = 0; src < 4; src++) {
        for (dst = 0; dst < 4; dst++) {
            if (src != dst)
                pool[dst] = vizion_mix32(pool[dst], vizion_hashmix(pool[src], &hash_const));
        }
    }
    for (i = 0; i < 8; i++) {
        uint32_t data_val = pool[i % 4];
        data_val ^= hash_b;
        hash_b *= 0x58f38dedu;
        data_val *= hash_b;
        data_val ^= data_val >> 16;
        state[i] = data_val;
    }
    for (i = 0; i < 4; i++)
        out4[i] = (uint64_t)state[i * 2] | ((uint64_t)state[i * 2 + 1] << 32);
}

/* PCG64 前進一步。 */
static void vizion_pcg_step(vizion_pcg64* rng)
{
    uint64_t hi;
    uint64_t lo;
    vizion_mul128(rng->state_hi, rng->state_lo, 2549297995355413924ULL, 4865540595714422341ULL, &hi, &lo);
    vizion_add128(&hi, &lo, rng->inc_hi, rng->inc_lo);
    rng->state_hi = hi;
    rng->state_lo = lo;
}

/* 用 numpy default_rng(0) 的方式初始化 PCG64。 */
static void vizion_pcg_seed0(vizion_pcg64* rng)
{
    uint64_t seed[4];
    vizion_seedseq0(seed);
    rng->state_hi = 0;
    rng->state_lo = 0;
    rng->inc_hi = (seed[2] << 1) | (seed[3] >> 63);
    rng->inc_lo = (seed[3] << 1) | 1u;
    rng->has_u32 = 0;
    rng->uinteger = 0;
    vizion_pcg_step(rng);
    vizion_add128(&rng->state_hi, &rng->state_lo, seed[0], seed[1]);
    vizion_pcg_step(rng);
}

/* 取出下一個 64 位元亂數。 */
static uint64_t vizion_pcg_next64(vizion_pcg64* rng)
{
    uint64_t out;
    vizion_pcg_step(rng);
    out = vizion_rotr64(rng->state_hi ^ rng->state_lo, (unsigned)(rng->state_hi >> 58));
    return out;
}

/* 取出下一個 32 位元亂數，一次 64 位元拆成兩次。 */
static uint32_t vizion_pcg_next32(vizion_pcg64* rng)
{
    uint64_t next;
    if (rng->has_u32) {
        rng->has_u32 = 0;
        return rng->uinteger;
    }
    next = vizion_pcg_next64(rng);
    rng->has_u32 = 1;
    rng->uinteger = (uint32_t)(next >> 32);
    return (uint32_t)(next & 0xffffffffu);
}

/* 產生 0 到 inclusive 的均勻整數，對齊 numpy。 */
static uint64_t vizion_bounded(vizion_pcg64* rng, uint64_t inclusive)
{
    uint32_t rng32;
    uint32_t excl;
    uint64_t m;
    uint32_t leftover;
    if (inclusive == 0)
        return 0;
    rng32 = (uint32_t)inclusive;
    excl = rng32 + 1u;
    m = (uint64_t)vizion_pcg_next32(rng) * (uint64_t)excl;
    leftover = (uint32_t)m;
    if (leftover < excl) {
        uint32_t threshold = (0xffffffffu - rng32) % excl;
        while (leftover < threshold) {
            m = (uint64_t)vizion_pcg_next32(rng) * (uint64_t)excl;
            leftover = (uint32_t)m;
        }
    }
    return m >> 32;
}

/* 把集合大小擴成 2 的冪減一，供雜湊定位。 */
static uint64_t vizion_gen_mask(uint64_t size)
{
    uint64_t mask = size;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    return mask;
}

/* 不放回抽出 size 個索引，順序對齊 numpy Generator.choice。 */
static int vizion_choice(vizion_pcg64* rng, int pop, int size, int* idx)
{
    uint64_t set_size;
    uint64_t mask;
    uint64_t* hash_set;
    int j;
    int i;
    if (size > pop || size < 0 || pop <= 0)
        return -1;
    set_size = (uint64_t)(1.2 * size);
    mask = vizion_gen_mask(set_size);
    set_size = 1 + mask;
    hash_set = (uint64_t*)malloc((size_t)set_size * sizeof(uint64_t));
    if (!hash_set)
        return -1;
    for (i = 0; i < (int)set_size; i++)
        hash_set[i] = ~(uint64_t)0;
    for (j = pop - size; j < pop; j++) {
        uint64_t val = vizion_bounded(rng, (uint64_t)j);
        uint64_t loc = val & mask;
        while (hash_set[loc] != ~(uint64_t)0 && hash_set[loc] != val)
            loc = (loc + 1) & mask;
        if (hash_set[loc] == ~(uint64_t)0) {
            hash_set[loc] = val;
            idx[j - pop + size] = (int)val;
        } else {
            loc = (uint64_t)j & mask;
            while (hash_set[loc] != ~(uint64_t)0)
                loc = (loc + 1) & mask;
            hash_set[loc] = (uint64_t)j;
            idx[j - pop + size] = j;
        }
    }
    for (i = size - 1; i >= 1; i--) {
        int k = (int)vizion_bounded(rng, (uint64_t)i);
        int tmp = idx[k];
        idx[k] = idx[i];
        idx[i] = tmp;
    }
    free(hash_set);
    return 0;
}

/* OpenCV 單邊 Jacobi 的薄 SVD。列數小於 25 時，cv2.solve 走的就是這條路徑。 */
static int vizion_jacobi_svd(const double* src, int rows, int cols, double* at, double* w, double* vt)
{
    double ww[8];
    int iter;
    int i;
    int j;
    int k;
    int max_iter;
    const double eps = 2.2204460492503131e-16 * 10.0;
    const double minval = 2.2250738585072014e-308;
    if (cols > 8 || cols < 1 || rows < cols)
        return -1;
    max_iter = rows > 30 ? rows : 30;
    for (i = 0; i < cols; i++) {
        double sd = 0.0;
        for (k = 0; k < rows; k++) {
            at[i * rows + k] = src[k * cols + i];
            sd += at[i * rows + k] * at[i * rows + k];
        }
        ww[i] = sd;
        for (k = 0; k < cols; k++)
            vt[i * cols + k] = 0.0;
        vt[i * cols + i] = 1.0;
    }
    for (iter = 0; iter < max_iter; iter++) {
        int changed = 0;
        for (i = 0; i < cols - 1; i++) {
            for (j = i + 1; j < cols; j++) {
                double a = ww[i];
                double b = ww[j];
                double p = 0.0;
                double beta;
                double gamma;
                double c;
                double s;
                for (k = 0; k < rows; k++)
                    p += at[i * rows + k] * at[j * rows + k];
                if (fabs(p) <= eps * sqrt(a * b))
                    continue;
                p *= 2.0;
                beta = a - b;
                gamma = hypot(p, beta);
                if (beta < 0.0) {
                    double delta = (gamma - beta) * 0.5;
                    s = sqrt(delta / gamma);
                    c = p / (gamma * s * 2.0);
                } else {
                    c = sqrt((gamma + beta) / (gamma * 2.0));
                    s = p / (gamma * c * 2.0);
                }
                a = 0.0;
                b = 0.0;
                for (k = 0; k < rows; k++) {
                    double t0 = c * at[i * rows + k] + s * at[j * rows + k];
                    double t1 = -s * at[i * rows + k] + c * at[j * rows + k];
                    at[i * rows + k] = t0;
                    at[j * rows + k] = t1;
                    a += t0 * t0;
                    b += t1 * t1;
                }
                ww[i] = a;
                ww[j] = b;
                changed = 1;
                for (k = 0; k < cols; k++) {
                    double t0 = c * vt[i * cols + k] + s * vt[j * cols + k];
                    double t1 = -s * vt[i * cols + k] + c * vt[j * cols + k];
                    vt[i * cols + k] = t0;
                    vt[j * cols + k] = t1;
                }
            }
        }
        if (!changed)
            break;
    }
    for (i = 0; i < cols; i++) {
        double sd = 0.0;
        for (k = 0; k < rows; k++)
            sd += at[i * rows + k] * at[i * rows + k];
        ww[i] = sqrt(sd);
    }
    for (i = 0; i < cols - 1; i++) {
        int best = i;
        for (k = i + 1; k < cols; k++) {
            if (ww[best] < ww[k])
                best = k;
        }
        if (best != i) {
            double tmp = ww[i];
            ww[i] = ww[best];
            ww[best] = tmp;
            for (k = 0; k < rows; k++) {
                double t = at[i * rows + k];
                at[i * rows + k] = at[best * rows + k];
                at[best * rows + k] = t;
            }
            for (k = 0; k < cols; k++) {
                double t = vt[i * cols + k];
                vt[i * cols + k] = vt[best * cols + k];
                vt[best * cols + k] = t;
            }
        }
    }
    for (i = 0; i < cols; i++)
        w[i] = ww[i];
    {
        uint64_t rng = 0x12345678u;
        for (i = 0; i < cols; i++) {
            double sd = ww[i];
            int ii;
            for (ii = 0; ii < 100 && sd <= minval; ii++) {
                double val0 = 1.0 / (double)rows;
                double asum;
                for (k = 0; k < rows; k++) {
                    unsigned bits;
                    rng = (uint64_t)(unsigned)rng * 4164903690u + (unsigned)(rng >> 32);
                    bits = (unsigned)rng;
                    at[i * rows + k] = (bits & 256u) != 0 ? val0 : -val0;
                }
                for (iter = 0; iter < 2; iter++) {
                    for (j = 0; j < i; j++) {
                        sd = 0.0;
                        for (k = 0; k < rows; k++)
                            sd += at[i * rows + k] * at[j * rows + k];
                        asum = 0.0;
                        for (k = 0; k < rows; k++) {
                            double t = at[i * rows + k] - sd * at[j * rows + k];
                            at[i * rows + k] = t;
                            asum += fabs(t);
                        }
                        asum = asum > eps * 100.0 ? 1.0 / asum : 0.0;
                        for (k = 0; k < rows; k++)
                            at[i * rows + k] *= asum;
                    }
                }
                sd = 0.0;
                for (k = 0; k < rows; k++)
                    sd += at[i * rows + k] * at[i * rows + k];
                sd = sqrt(sd);
            }
            {
                double scale = sd > minval ? 1.0 / sd : 0.0;
                for (k = 0; k < rows; k++)
                    at[i * rows + k] *= scale;
            }
        }
    }
    return 0;
}

/* 這份 OpenCV 滾輪的 theRNG，預設狀態 0xffffffff，橢圓擬合的擾動跟它同一條序列。 */
static uint64_t vizion_cv_rng_state = 0xffffffffu;

/* 產生下一個 32 位元，乘數與進位和 OpenCV RNG::next 相同。 */
static unsigned vizion_cv_rng_next(void)
{
    vizion_cv_rng_state = (uint64_t)(unsigned)vizion_cv_rng_state * 4164903690u + (unsigned)(vizion_cv_rng_state >> 32);
    return (unsigned)vizion_cv_rng_state;
}

/* 均勻值落在 [a, b)，先把 32 位元轉成單精度再乘 2^-32。 */
static float vizion_cv_rng_uniform(float a, float b)
{
    float unit = (float)vizion_cv_rng_next() * 2.3283064365386962890625e-10f;
    return unit * (b - a) + a;
}

/* 這份 OpenCV 的 getOfs：先抽到的均勻值加在列，後抽到的加在欄。eps 為 0 仍要消耗亂數。 */
void vizion_cv_ellipse_ofs(float eps, float* dcol, float* drow)
{
    float first = vizion_cv_rng_uniform(-eps, eps);
    float second = vizion_cv_rng_uniform(-eps, eps);
    *drow = first;
    *dcol = second;
}

/* 解開最小平方，並交回最大與最小奇異值，給橢圓的病態判斷用。回代門檻與 OpenCV SVBkSb 相同。 */
static int vizion_svd_solve_w(const double* a, int rows, int cols, const double* b, double* x, double* w0, double* wlast)
{
    double* at;
    double* w;
    double* vt;
    double threshold = 0.0;
    int i;
    int j;
    at = (double*)malloc((size_t)rows * (size_t)cols * sizeof(double));
    w = (double*)malloc((size_t)cols * sizeof(double));
    vt = (double*)malloc((size_t)cols * (size_t)cols * sizeof(double));
    if (!at || !w || !vt) {
        free(at);
        free(w);
        free(vt);
        return -1;
    }
    if (vizion_jacobi_svd(a, rows, cols, at, w, vt) != 0) {
        free(at);
        free(w);
        free(vt);
        return -1;
    }
    if (w0)
        *w0 = w[0];
    if (wlast)
        *wlast = w[cols - 1];
    for (i = 0; i < cols; i++) {
        threshold += w[i];
        x[i] = 0.0;
    }
    threshold *= 2.2204460492503131e-16 * 2.0;
    for (i = 0; i < cols; i++) {
        double wi = w[i];
        double s = 0.0;
        if (fabs(wi) <= threshold)
            continue;
        wi = 1.0 / wi;
        for (j = 0; j < rows; j++)
            s += at[i * rows + j] * b[j];
        s *= wi;
        for (j = 0; j < cols; j++)
            x[j] = x[j] + s * vt[i * cols + j];
    }
    free(at);
    free(w);
    free(vt);
    return 0;
}

/* 用 SVD 解最小平方，過小的奇異值當成 0。 */
static int vizion_svd_solve(const double* a, int rows, int cols, const double* b, double* x)
{
    return vizion_svd_solve_w(a, rows, cols, b, x, 0, 0);
}

/* 解 2×2 線性方程。 */
static int vizion_solve2(double a00, double a01, double a10, double a11, double b0, double b1, double* x0, double* x1)
{
    double a[4] = {a00, a01, a10, a11};
    double b[2] = {b0, b1};
    double x[2];
    if (vizion_svd_solve(a, 2, 2, b, x) != 0)
        return -1;
    *x0 = x[0];
    *x1 = x[1];
    return 0;
}

/* 點先收成 float32，再用和 OpenCV fitEllipse 相同的代數擬合。 */
static int vizion_fit_ellipse_raw(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle)
{
    float* px;
    float* py;
    double* a;
    double* b;
    double gfp[5];
    double rp[5];
    float cx = 0.f;
    float cy = 0.f;
    double s = 0.0;
    double scale;
    int i;
    if (n < 5)
        return -2;
    px = (float*)malloc((size_t)n * sizeof(float));
    py = (float*)malloc((size_t)n * sizeof(float));
    a = (double*)malloc((size_t)n * 5 * sizeof(double));
    b = (double*)malloc((size_t)n * sizeof(double));
    if (!px || !py || !a || !b) {
        free(px);
        free(py);
        free(a);
        free(b);
        return -1;
    }
    for (i = 0; i < n; i++) {
        px[i] = (float)cols[i];
        py[i] = (float)rows[i];
        cx += px[i];
        cy += py[i];
    }
    cx /= (float)n;
    cy /= (float)n;
    for (i = 0; i < n; i++)
        s += fabs((double)(px[i] - cx)) + fabs((double)(py[i] - cy));
    scale = 100.0 / (s > 1.19209290e-7 ? s : 1.19209290e-7);
    for (i = 0; i < n; i++) {
        double x = ((double)px[i] - (double)cx) * scale;
        double y = ((double)py[i] - (double)cy) * scale;
        b[i] = 10000.0;
        a[i * 5] = -x * x;
        a[i * 5 + 1] = -y * y;
        a[i * 5 + 2] = -x * y;
        a[i * 5 + 3] = x;
        a[i * 5 + 4] = y;
    }
    {
        double w0 = 0.0;
        double wlast = 0.0;
        if (vizion_svd_solve_w(a, n, 5, b, gfp, &w0, &wlast) != 0) {
            free(px);
            free(py);
            free(a);
            free(b);
            return -2;
        }
        /* 最小奇異值相對最大奇異值過小就視為病態，依 OpenCV 用亂數把點輕輕推開再擬合一次。 */
        if (w0 * 1.19209290e-7 > wlast) {
            float eps = (float)(s / ((double)n * 2.0) * 1e-3);
            for (i = 0; i < n; i++) {
                float dcol;
                float drow;
                vizion_cv_ellipse_ofs(eps, &dcol, &drow);
                px[i] = px[i] + dcol;
                py[i] = py[i] + drow;
            }
            for (i = 0; i < n; i++) {
                double x = ((double)px[i] - (double)cx) * scale;
                double y = ((double)py[i] - (double)cy) * scale;
                b[i] = 10000.0;
                a[i * 5] = -x * x;
                a[i * 5 + 1] = -y * y;
                a[i * 5 + 2] = -x * y;
                a[i * 5 + 3] = x;
                a[i * 5 + 4] = y;
            }
            if (vizion_svd_solve(a, n, 5, b, gfp) != 0) {
                free(px);
                free(py);
                free(a);
                free(b);
                return -2;
            }
        }
    }
    {
        double A00 = 2.0 * gfp[0];
        double A01 = gfp[2];
        double A11 = 2.0 * gfp[1];
        if (vizion_solve2(A00, A01, A01, A11, gfp[3], gfp[4], &rp[0], &rp[1]) != 0) {
            free(px);
            free(py);
            free(a);
            free(b);
            return -2;
        }
    }
    for (i = 0; i < n; i++) {
        double x = ((double)px[i] - (double)cx) * scale;
        double y = ((double)py[i] - (double)cy) * scale;
        b[i] = 1.0;
        a[i * 3] = (x - rp[0]) * (x - rp[0]);
        a[i * 3 + 1] = (y - rp[1]) * (y - rp[1]);
        a[i * 3 + 2] = (x - rp[0]) * (y - rp[1]);
    }
    if (vizion_svd_solve(a, n, 3, b, gfp) != 0) {
        free(px);
        free(py);
        free(a);
        free(b);
        return -2;
    }
    rp[4] = -0.5 * atan2(gfp[2], gfp[1] - gfp[0]);
    {
        double t;
        if (fabs(gfp[2]) > 1e-8)
            t = gfp[2] / sin(-2.0 * rp[4]);
        else
            t = gfp[1] - gfp[0];
        rp[2] = fabs(gfp[0] + gfp[1] - t);
        if (rp[2] > 1e-8)
            rp[2] = sqrt(2.0 / rp[2]);
        rp[3] = fabs(gfp[0] + gfp[1] + t);
        if (rp[3] > 1e-8)
            rp[3] = sqrt(2.0 / rp[3]);
    }
    *col = (double)((float)(rp[0] / scale) + cx);
    *row = (double)((float)(rp[1] / scale) + cy);
    *width = (double)(float)(rp[2] * 2.0 / scale);
    *height = (double)(float)(rp[3] * 2.0 / scale);
    *angle = 0.0;
    if (*width > *height) {
        double tmp = *width;
        *width = *height;
        *height = tmp;
        *angle = (double)(float)(90.0 + rp[4] * 180.0 / 3.14159265358979323846);
    }
    if (*angle < -180.0)
        *angle += 360.0;
    if (*angle > 360.0)
        *angle -= 360.0;
    free(px);
    free(py);
    free(a);
    free(b);
    if (!(*width > 0.0) || !(*height > 0.0))
        return -2;
    return 0;
}

/* 計算每個點到橢圓的射線誤差。 */
static void vizion_ellipse_error(const double* cols, const double* rows, int n, double col, double row, double width, double height, double angle, double* err)
{
    double major = width / 2.0 > 1e-6 ? width / 2.0 : 1e-6;
    double minor = height / 2.0 > 1e-6 ? height / 2.0 : 1e-6;
    double radians = angle * 3.14159265358979323846 / 180.0;
    double cosine = cos(radians);
    double sine = sin(radians);
    int i;
    for (i = 0; i < n; i++) {
        double dx = cols[i] - col;
        double dy = rows[i] - row;
        double along = dx * cosine + dy * sine;
        double across = -dx * sine + dy * cosine;
        double radius = sqrt(along * along + across * across);
        double span = sqrt(minor * along * minor * along + major * across * major * across);
        double on = major < minor ? major : minor;
        if (span > 1e-9)
            on = (major * minor) * radius / span;
        err[i] = fabs(radius - on);
    }
}

/* 複製後排序，取中位數。 */
static double vizion_median_copy(const double* values, int n)
{
    double* copy = (double*)malloc((size_t)n * sizeof(double));
    double mid;
    int i;
    int j;
    if (!copy)
        return 0.0;
    memcpy(copy, values, (size_t)n * sizeof(double));
    for (i = 1; i < n; i++) {
        double key = copy[i];
        j = i;
        while (j > 0 && copy[j - 1] > key) {
            copy[j] = copy[j - 1];
            j--;
        }
        copy[j] = key;
    }
    if (n % 2)
        mid = copy[n / 2];
    else
        mid = 0.5 * (copy[n / 2 - 1] + copy[n / 2]);
    free(copy);
    return mid;
}

/* 先擬合橢圓；誤差大時用固定種子抽樣，再丟掉飛點重擬。 */
static int vizion_fit_ellipse_robust(const double* cols, const double* rows, int n, double* row, double* col, double* phi, double* radius1, double* radius2)
{
    double ecol;
    double erow;
    double width;
    double height;
    double angle;
    double* err;
    double best_score;
    double max_err = 0.0;
    int i;
    if (n < 5)
        return -2;
    if (vizion_xld_fit_ellipse_cv(cols, rows, n, &ecol, &erow, &width, &height, &angle) != 0)
        return -2;
    err = (double*)malloc((size_t)n * sizeof(double));
    if (!err)
        return -1;
    vizion_ellipse_error(cols, rows, n, ecol, erow, width, height, angle, err);
    for (i = 0; i < n; i++) {
        if (err[i] > max_err)
            max_err = err[i];
    }
    if (n >= 6 && max_err > 1.0) {
        vizion_pcg64 rng;
        double best_col = ecol;
        double best_row = erow;
        double best_w = width;
        double best_h = height;
        double best_a = angle;
        double* best_err = (double*)malloc((size_t)n * sizeof(double));
        int turn;
        if (!best_err) {
            free(err);
            return -1;
        }
        memcpy(best_err, err, (size_t)n * sizeof(double));
        best_score = vizion_median_copy(err, n);
        vizion_pcg_seed0(&rng);
        for (turn = 0; turn < 48; turn++) {
            int index[6];
            double tc[6];
            double tr[6];
            double tcol, trow, tw, th, ta;
            double* trial_err;
            double score;
            int k;
            if (vizion_choice(&rng, n, 6, index) != 0)
                continue;
            for (k = 0; k < 6; k++) {
                tc[k] = cols[index[k]];
                tr[k] = rows[index[k]];
            }
            if (vizion_fit_ellipse_raw(tc, tr, 6, &tcol, &trow, &tw, &th, &ta) != 0)
                continue;
            trial_err = (double*)malloc((size_t)n * sizeof(double));
            if (!trial_err)
                continue;
            vizion_ellipse_error(cols, rows, n, tcol, trow, tw, th, ta, trial_err);
            score = vizion_median_copy(trial_err, n);
            if (score < best_score) {
                best_col = tcol;
                best_row = trow;
                best_w = tw;
                best_h = th;
                best_a = ta;
                memcpy(best_err, trial_err, (size_t)n * sizeof(double));
                best_score = score;
            }
            free(trial_err);
        }
        {
            double limit = best_score > 0.4 ? 2.5 * best_score : 1.0;
            int keep_n = 0;
            int all = 1;
            double* kc;
            double* kr;
            for (i = 0; i < n; i++) {
                if (best_err[i] <= limit + 1e-9)
                    keep_n++;
                else
                    all = 0;
            }
            if (keep_n >= 5 && !all) {
                kc = (double*)malloc((size_t)keep_n * sizeof(double));
                kr = (double*)malloc((size_t)keep_n * sizeof(double));
                if (kc && kr) {
                    int w = 0;
                    for (i = 0; i < n; i++) {
                        if (best_err[i] <= limit + 1e-9) {
                            kc[w] = cols[i];
                            kr[w] = rows[i];
                            w++;
                        }
                    }
                    if (vizion_xld_fit_ellipse_cv(kc, kr, keep_n, &ecol, &erow, &width, &height, &angle) != 0) {
                        ecol = best_col;
                        erow = best_row;
                        width = best_w;
                        height = best_h;
                        angle = best_a;
                    }
                } else {
                    ecol = best_col;
                    erow = best_row;
                    width = best_w;
                    height = best_h;
                    angle = best_a;
                }
                free(kc);
                free(kr);
            } else {
                ecol = best_col;
                erow = best_row;
                width = best_w;
                height = best_h;
                angle = best_a;
            }
        }
        free(best_err);
    }
    free(err);
    if (width >= height) {
        *phi = angle * 3.14159265358979323846 / 180.0;
        *radius1 = width / 2.0;
        *radius2 = height / 2.0;
    } else {
        *phi = (angle + 90.0) * 3.14159265358979323846 / 180.0;
        *radius1 = height / 2.0;
        *radius2 = width / 2.0;
    }
    *row = erow;
    *col = ecol;
    return 0;
}

/* 橢圓擬合：點先收成 float32，再走和 Python 相同的穩健丟點。 */
int vizion_fit_ellipse_xld(
    const double* cols, const double* rows, int count,
    double* row, double* col, double* phi, double* radius1, double* radius2)
{
    if (!cols || !rows || !row || !col || !phi || !radius1 || !radius2)
        return -1;
    return vizion_fit_ellipse_robust(cols, rows, count, row, col, phi, radius1, radius2);
}

/* 單精度點先比行、再比列。 */
static int vizion_float_less(float c0, float r0, float c1, float r1)
{
    if (c0 != c1)
        return c0 < c1;
    return r0 < r1;
}

/* 單精度凸包，順序對齊 OpenCV。 */
static int vizion_float_hull(const float* cols, const float* rows, int count, float* hull_c, float* hull_r)
{
    int* order;
    int* stack;
    int index;
    int top = 0;
    int lower;
    if (count <= 0)
        return 0;
    if (count == 1) {
        hull_c[0] = cols[0];
        hull_r[0] = rows[0];
        return 1;
    }
    order = (int*)malloc((size_t)count * sizeof(int));
    stack = (int*)malloc((size_t)(count * 2 + 1) * sizeof(int));
    if (!order || !stack) {
        free(order);
        free(stack);
        return -1;
    }
    for (index = 0; index < count; index++)
        order[index] = index;
    for (index = 1; index < count; index++) {
        int key = order[index];
        int cursor = index;
        while (cursor > 0 && vizion_float_less(cols[key], rows[key], cols[order[cursor - 1]], rows[order[cursor - 1]])) {
            order[cursor] = order[cursor - 1];
            cursor--;
        }
        order[cursor] = key;
    }
    for (index = 0; index < count; index++) {
        int id = order[index];
        if (index > 0 && cols[id] == cols[order[index - 1]] && rows[id] == rows[order[index - 1]])
            continue;
        while (top >= 2) {
            double cross = ((double)cols[stack[top - 1]] - (double)cols[stack[top - 2]]) * ((double)rows[id] - (double)rows[stack[top - 2]])
                - ((double)rows[stack[top - 1]] - (double)rows[stack[top - 2]]) * ((double)cols[id] - (double)cols[stack[top - 2]]);
            if (cross > 0.0)
                break;
            top--;
        }
        stack[top++] = id;
    }
    lower = top + 1;
    for (index = count - 2; index >= 0; index--) {
        int id = order[index];
        if (cols[id] == cols[order[index + 1]] && rows[id] == rows[order[index + 1]])
            continue;
        while (top >= lower) {
            double cross = ((double)cols[stack[top - 1]] - (double)cols[stack[top - 2]]) * ((double)rows[id] - (double)rows[stack[top - 2]])
                - ((double)rows[stack[top - 1]] - (double)rows[stack[top - 2]]) * ((double)cols[id] - (double)cols[stack[top - 2]]);
            if (cross > 0.0)
                break;
            top--;
        }
        stack[top++] = id;
    }
    if (top > 1)
        top--;
    for (index = 0; index < top; index++) {
        hull_c[index] = cols[stack[index]];
        hull_r[index] = rows[stack[index]];
    }
    free(order);
    free(stack);
    return top;
}

/* 向量逆時針轉 90 度。 */
static void vizion_rot90_ccw(float x, float y, float* ox, float* oy)
{
    *ox = -y;
    *oy = x;
}

/* 向量順時針轉 90 度。 */
static void vizion_rot90_cw(float x, float y, float* ox, float* oy)
{
    *ox = y;
    *oy = -x;
}

/* 在旋轉卡尺的四個方向裡找出最靠右的那一個。 */
static int vizion_first_right(float x1, float y1, float x2, float y2)
{
    float tx;
    float ty;
    vizion_rot90_cw(x1, y1, &tx, &ty);
    return tx * x2 + ty * y2 < 0.0f;
}

/* 旋轉卡尺求最小面積外接矩形的一角與兩邊。 */
static int vizion_calipers(const float* hx, const float* hy, int n, float* out6)
{
    float minarea = 3.402823466e+38f;
    float* inv_len;
    float* vx;
    float* vy;
    int left = 0, bottom = 0, right = 0, top = 0;
    int seq[4];
    float rot_x[4], rot_y[4];
    float orientation = 1.0f;
    float base_a;
    float base_b = 0.0f;
    float left_x, right_x, top_y, bottom_y;
    int i, k;
    int buf_left = 0, buf_bottom = 0;
    float buf_a = 0.f, buf_b = 0.f, buf_w = 0.f, buf_h = 0.f;
    if (n < 3)
        return -1;
    inv_len = (float*)malloc((size_t)n * sizeof(float));
    vx = (float*)malloc((size_t)n * sizeof(float));
    vy = (float*)malloc((size_t)n * sizeof(float));
    if (!inv_len || !vx || !vy) {
        free(inv_len);
        free(vx);
        free(vy);
        return -1;
    }
    left_x = right_x = hx[0];
    top_y = bottom_y = hy[0];
    for (i = 0; i < n; i++) {
        int next = i + 1 < n ? i + 1 : 0;
        double dx, dy;
        if (hx[i] < left_x)
            left_x = hx[i], left = i;
        if (hx[i] > right_x)
            right_x = hx[i], right = i;
        if (hy[i] > top_y)
            top_y = hy[i], top = i;
        if (hy[i] < bottom_y)
            bottom_y = hy[i], bottom = i;
        dx = (double)hx[next] - (double)hx[i];
        dy = (double)hy[next] - (double)hy[i];
        vx[i] = (float)dx;
        vy[i] = (float)dy;
        inv_len[i] = (float)(1.0 / sqrt(dx * dx + dy * dy));
    }
    base_a = orientation;
    seq[0] = bottom;
    seq[1] = right;
    seq[2] = top;
    seq[3] = left;
    for (k = 0; k < n; k++) {
        int main_element = 0;
        int pindex;
        float lead_x, lead_y, width, height, area, dx, dy;
        rot_x[0] = vx[seq[0]];
        rot_y[0] = vy[seq[0]];
        vizion_rot90_cw(vx[seq[1]], vy[seq[1]], &rot_x[1], &rot_y[1]);
        rot_x[2] = -vx[seq[2]];
        rot_y[2] = -vy[seq[2]];
        vizion_rot90_ccw(vx[seq[3]], vy[seq[3]], &rot_x[3], &rot_y[3]);
        for (i = 1; i < 4; i++) {
            if (vizion_first_right(rot_x[i], rot_y[i], rot_x[main_element], rot_y[main_element]))
                main_element = i;
        }
        pindex = seq[main_element];
        lead_x = vx[pindex] * inv_len[pindex];
        lead_y = vy[pindex] * inv_len[pindex];
        if (main_element == 0) {
            base_a = lead_x;
            base_b = lead_y;
        } else if (main_element == 1) {
            base_a = lead_y;
            base_b = -lead_x;
        } else if (main_element == 2) {
            base_a = -lead_x;
            base_b = -lead_y;
        } else {
            base_a = -lead_y;
            base_b = lead_x;
        }
        seq[main_element] += 1;
        if (seq[main_element] == n)
            seq[main_element] = 0;
        dx = hx[seq[1]] - hx[seq[3]];
        dy = hy[seq[1]] - hy[seq[3]];
        width = dx * base_a + dy * base_b;
        dx = hx[seq[2]] - hx[seq[0]];
        dy = hy[seq[2]] - hy[seq[0]];
        height = -dx * base_b + dy * base_a;
        area = width * height;
        if (area <= minarea) {
            minarea = area;
            buf_left = seq[3];
            buf_a = base_a;
            buf_w = width;
            buf_b = base_b;
            buf_h = height;
            buf_bottom = seq[0];
        }
    }
    {
        float a1 = buf_a, b1 = buf_b, a2 = -buf_b, b2 = buf_a;
        float c1 = a1 * hx[buf_left] + hy[buf_left] * b1;
        float c2 = a2 * hx[buf_bottom] + hy[buf_bottom] * b2;
        float idet = 1.0f / (a1 * b2 - a2 * b1);
        out6[0] = (c1 * b2 - c2 * b1) * idet;
        out6[1] = (a1 * c2 - a2 * c1) * idet;
        out6[2] = a1 * buf_w;
        out6[3] = b1 * buf_w;
        out6[4] = a2 * buf_h;
        out6[5] = b2 * buf_h;
    }
    free(inv_len);
    free(vx);
    free(vy);
    return 0;
}

/* 點先收成 float32，再求最小外接矩形。 */
static int vizion_min_area_rect_f(const double* cols, const double* rows, int count, double* cx, double* cy, double* width, double* height, double* angle)
{
    float* fc;
    float* fr;
    float* hc;
    float* hr;
    int n;
    int i;
    double ang = -3.14159265358979323846 / 2.0;
    if (count <= 0)
        return -1;
    fc = (float*)malloc((size_t)count * sizeof(float));
    fr = (float*)malloc((size_t)count * sizeof(float));
    hc = (float*)malloc((size_t)count * sizeof(float));
    hr = (float*)malloc((size_t)count * sizeof(float));
    if (!fc || !fr || !hc || !hr) {
        free(fc);
        free(fr);
        free(hc);
        free(hr);
        return -1;
    }
    for (i = 0; i < count; i++) {
        fc[i] = (float)cols[i];
        fr[i] = (float)rows[i];
    }
    n = vizion_float_hull(fc, fr, count, hc, hr);
    if (n < 1) {
        free(fc);
        free(fr);
        free(hc);
        free(hr);
        return -1;
    }
    if (n >= 3) {
        double area2 = 0.0;
        for (i = 0; i < n; i++) {
            int j = i + 1 == n ? 0 : i + 1;
            area2 += (double)hc[i] * (double)hr[j] - (double)hc[j] * (double)hr[i];
        }
        if (area2 < 0.0) {
            for (i = 0; i < n / 2; i++) {
                float tc = hc[i], tr = hr[i];
                hc[i] = hc[n - 1 - i];
                hr[i] = hr[n - 1 - i];
                hc[n - 1 - i] = tc;
                hr[n - 1 - i] = tr;
            }
        }
    }
    *cx = (double)hc[0];
    *cy = (double)hr[0];
    *width = 0.0;
    *height = 0.0;
    if (n > 2) {
        float out6[6];
        if (vizion_calipers(hc, hr, n, out6) != 0) {
            free(fc);
            free(fr);
            free(hc);
            free(hr);
            return -1;
        }
        *cx = (double)(out6[0] + (out6[2] + out6[4]) * 0.5f);
        *cy = (double)(out6[1] + (out6[3] + out6[5]) * 0.5f);
        *width = (double)(float)sqrt((double)out6[4] * out6[4] + (double)out6[5] * out6[5]);
        *height = (double)(float)sqrt((double)out6[2] * out6[2] + (double)out6[3] * out6[3]);
        if (out6[2] == 0.0f && out6[3] > 0.0f) {
            double tmp = *width;
            *width = *height;
            *height = tmp;
        } else {
            ang = -atan2((double)out6[2], (double)out6[3]);
        }
    } else if (n == 2) {
        double dx = (double)hc[0] - (double)hc[1];
        double dy = (double)hr[0] - (double)hr[1];
        *cx = (double)((hc[0] + hc[1]) * 0.5f);
        *cy = (double)((hr[0] + hr[1]) * 0.5f);
        *width = 0.0;
        *height = (double)(float)sqrt(dx * dx + dy * dy);
        if (dx == 0.0) {
            double tmp = *width;
            *width = *height;
            *height = tmp;
        } else if (dy < 0.0) {
            ang = atan2(dy, dx);
            {
                double tmp = *width;
                *width = *height;
                *height = tmp;
            }
        } else if (dy > 0.0) {
            ang = -atan2(dx, dy);
        }
    }
    *angle = (double)(float)(ang * 180.0 / 3.14159265358979323846);
    free(fc);
    free(fr);
    free(hc);
    free(hr);
    return 0;
}

/* 把最小外接矩形收成中心、長邊方向和兩個半長。 */
static void vizion_rect_from_points(const double* cols, const double* rows, int n, double* row, double* col, double* phi, double* half1, double* half2)
{
    double cx, cy, width, height, angle;
    vizion_min_area_rect_f(cols, rows, n, &cx, &cy, &width, &height, &angle);
    if (width >= height) {
        *phi = angle * 3.14159265358979323846 / 180.0;
        *half1 = width / 2.0;
        *half2 = height / 2.0;
    } else {
        *phi = (angle + 90.0) * 3.14159265358979323846 / 180.0;
        *half1 = height / 2.0;
        *half2 = width / 2.0;
    }
    *row = cy;
    *col = cx;
}

/* 計算每個點到矩形邊界的距離。 */
static void vizion_rect_error(const double* cols, const double* rows, int n, double row, double col, double phi, double half1, double half2, double* err)
{
    double cosine = cos(phi);
    double sine = sin(phi);
    int i;
    for (i = 0; i < n; i++) {
        double dx = cols[i] - col;
        double dy = rows[i] - row;
        double along = dx * cosine + dy * sine;
        double across = -dx * sine + dy * cosine;
        double outside_along = fabs(along) - (half1 > 0.0 ? half1 : 0.0);
        double outside_across = fabs(across) - (half2 > 0.0 ? half2 : 0.0);
        double outside = sqrt((outside_along > 0.0 ? outside_along : 0.0) * (outside_along > 0.0 ? outside_along : 0.0)
            + (outside_across > 0.0 ? outside_across : 0.0) * (outside_across > 0.0 ? outside_across : 0.0));
        double inside_max = outside_along > outside_across ? outside_along : outside_across;
        double inside = inside_max < 0.0 ? inside_max : 0.0;
        err[i] = fabs(outside + inside);
    }
}

/* 先求最小外接矩形；誤差大時用固定種子抽樣，再丟掉飛點重擬。 */
static int vizion_fit_rect_robust(const double* cols, const double* rows, int n, double* row, double* col, double* phi, double* length1, double* length2)
{
    double* err;
    double max_err = 0.0;
    int i;
    if (n < 3)
        return -2;
    vizion_rect_from_points(cols, rows, n, row, col, phi, length1, length2);
    if (n < 8)
        return 0;
    err = (double*)malloc((size_t)n * sizeof(double));
    if (!err)
        return -1;
    vizion_rect_error(cols, rows, n, *row, *col, *phi, *length1, *length2, err);
    for (i = 0; i < n; i++) {
        if (err[i] > max_err)
            max_err = err[i];
    }
    if (max_err > 1.0) {
        vizion_pcg64 rng;
        double best_row = *row, best_col = *col, best_phi = *phi, best_l1 = *length1, best_l2 = *length2;
        double* best_err = (double*)malloc((size_t)n * sizeof(double));
        double best_score, best_total = 0.0;
        int turn;
        if (!best_err) {
            free(err);
            return -1;
        }
        memcpy(best_err, err, (size_t)n * sizeof(double));
        best_score = vizion_median_copy(err, n);
        for (i = 0; i < n; i++)
            best_total += err[i];
        vizion_pcg_seed0(&rng);
        for (turn = 0; turn < 48; turn++) {
            int index[8];
            double tc[8], tr[8];
            double trow, tcol, tphi, tl1, tl2;
            double* trial_err;
            double score, total = 0.0;
            int k;
            if (vizion_choice(&rng, n, 8, index) != 0)
                continue;
            for (k = 0; k < 8; k++) {
                tc[k] = cols[index[k]];
                tr[k] = rows[index[k]];
            }
            vizion_rect_from_points(tc, tr, 8, &trow, &tcol, &tphi, &tl1, &tl2);
            if (tl1 < 1.0 || tl2 < 1.0)
                continue;
            trial_err = (double*)malloc((size_t)n * sizeof(double));
            if (!trial_err)
                continue;
            vizion_rect_error(cols, rows, n, trow, tcol, tphi, tl1, tl2, trial_err);
            score = vizion_median_copy(trial_err, n);
            for (k = 0; k < n; k++)
                total += trial_err[k];
            if (score < best_score - 1e-9 || (fabs(score - best_score) <= 1e-9 && total < best_total - 1e-6)) {
                best_row = trow;
                best_col = tcol;
                best_phi = tphi;
                best_l1 = tl1;
                best_l2 = tl2;
                memcpy(best_err, trial_err, (size_t)n * sizeof(double));
                best_score = score;
                best_total = total;
            }
            free(trial_err);
        }
        {
            double limit = best_score > 0.4 ? 2.5 * best_score : 1.0;
            int keep_n = 0;
            int all = 1;
            for (i = 0; i < n; i++) {
                if (best_err[i] <= limit + 1e-9)
                    keep_n++;
                else
                    all = 0;
            }
            if (keep_n >= 3 && !all) {
                double* kc = (double*)malloc((size_t)keep_n * sizeof(double));
                double* kr = (double*)malloc((size_t)keep_n * sizeof(double));
                if (kc && kr) {
                    int w = 0;
                    for (i = 0; i < n; i++) {
                        if (best_err[i] <= limit + 1e-9) {
                            kc[w] = cols[i];
                            kr[w] = rows[i];
                            w++;
                        }
                    }
                    vizion_rect_from_points(kc, kr, keep_n, row, col, phi, length1, length2);
                } else {
                    *row = best_row;
                    *col = best_col;
                    *phi = best_phi;
                    *length1 = best_l1;
                    *length2 = best_l2;
                }
                free(kc);
                free(kr);
            } else {
                *row = best_row;
                *col = best_col;
                *phi = best_phi;
                *length1 = best_l1;
                *length2 = best_l2;
            }
        }
        free(best_err);
    }
    free(err);
    return 0;
}

/* 最小外接矩形：點先收成 float32，再依中位誤差丟掉飛點。 */
int vizion_fit_rectangle2_xld(
    const double* cols, const double* rows, int count,
    double* row, double* col, double* phi, double* length1, double* length2)
{
    if (!cols || !rows || !row || !col || !phi || !length1 || !length2)
        return -1;
    return vizion_fit_rect_robust(cols, rows, count, row, col, phi, length1, length2);
}

/* 至少 3 點且首尾距離小於 1.5 就視為閉合。 */
static int vizion_closed_poly(const double* cols, const double* rows, int n)
{
    double dx, dy;
    if (n < 3)
        return 0;
    dx = cols[0] - cols[n - 1];
    dy = rows[0] - rows[n - 1];
    return sqrt(dx * dx + dy * dy) < 1.5;
}

/* 兩點方向的單位向量；重合時長度當成 1。 */
static void vizion_unit(double c0, double r0, double c1, double r1, double* uc, double* ur)
{
    double dx = c1 - c0;
    double dy = r1 - r0;
    double length = sqrt(dx * dx + dy * dy);
    if (length == 0.0)
        length = 1.0;
    *uc = dx / length;
    *ur = dy / length;
}

/* 兩個單位向量的夾角，點積先夾在 -1 到 1。 */
static double vizion_angle_of(double c0, double r0, double c1, double r1)
{
    double dot = c0 * c1 + r0 * r1;
    if (dot > 1.0)
        dot = 1.0;
    if (dot < -1.0)
        dot = -1.0;
    return acos(dot);
}

/* 端點夠近且方向差夠小才能接；共線時空隙方向也要一致。 */
static int vizion_junction(
    const double* tc, const double* tr, int tn,
    const double* hc, const double* hr, int hn,
    double max_dist, double max_angle, int collinear)
{
    double dist, leave_c, leave_r, enter_c, enter_r;
    dist = sqrt((tc[tn - 1] - hc[0]) * (tc[tn - 1] - hc[0]) + (tr[tn - 1] - hr[0]) * (tr[tn - 1] - hr[0]));
    if (dist > max_dist)
        return 0;
    if (tn < 2 || hn < 2)
        return 1;
    vizion_unit(tc[tn - 2], tr[tn - 2], tc[tn - 1], tr[tn - 1], &leave_c, &leave_r);
    vizion_unit(hc[0], hr[0], hc[1], hr[1], &enter_c, &enter_r);
    if (vizion_angle_of(leave_c, leave_r, enter_c, enter_r) > max_angle)
        return 0;
    if (collinear && dist > 1e-3) {
        double gap_c, gap_r;
        vizion_unit(tc[tn - 1], tr[tn - 1], hc[0], hr[0], &gap_c, &gap_r);
        if (vizion_angle_of(leave_c, leave_r, gap_c, gap_r) > max_angle || vizion_angle_of(gap_c, gap_r, enter_c, enter_r) > max_angle)
            return 0;
    }
    return 1;
}

typedef struct {
    double* cols;
    double* rows;
    int n;
} vizion_chain;

/* 釋放一條輪廓鏈的點座標。 */
static void vizion_chain_free(vizion_chain* chain)
{
    free(chain->cols);
    free(chain->rows);
    chain->cols = 0;
    chain->rows = 0;
    chain->n = 0;
}

/* 複製一條輪廓鏈，必要時反轉方向。 */
static int vizion_chain_copy(vizion_chain* dst, const double* cols, const double* rows, int n, int reverse)
{
    int i;
    dst->cols = (double*)malloc((size_t)n * sizeof(double));
    dst->rows = (double*)malloc((size_t)n * sizeof(double));
    if (!dst->cols || !dst->rows) {
        vizion_chain_free(dst);
        return -1;
    }
    for (i = 0; i < n; i++) {
        int src = reverse ? n - 1 - i : i;
        dst->cols[i] = cols[src];
        dst->rows[i] = rows[src];
    }
    dst->n = n;
    return 0;
}

/* 端點靠近就合併。閉合輪廓留下，結果先閉合再開放。 */
int vizion_union_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double max_dist, double max_angle, int collinear,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity,
    int* point_count, int* out_chain_count)
{
    vizion_chain* open = 0;
    vizion_chain* closed = 0;
    int nopen = 0;
    int nclosed = 0;
    int offset = 0;
    int i;
    int code = -1;
    if (!chain_len || !point_count || !out_chain_count || chain_count < 0)
        return -1;
    open = (vizion_chain*)calloc((size_t)(chain_count + 1), sizeof(vizion_chain));
    closed = (vizion_chain*)calloc((size_t)(chain_count + 1), sizeof(vizion_chain));
    if (!open || !closed)
        goto done;
    for (i = 0; i < chain_count; i++) {
        int n = chain_len[i];
        if (n < 2) {
            offset += n;
            continue;
        }
        if (vizion_closed_poly(cols + offset, rows + offset, n)) {
            if (vizion_chain_copy(&closed[nclosed], cols + offset, rows + offset, n, 0) != 0)
                goto done;
            nclosed++;
        } else {
            if (vizion_chain_copy(&open[nopen], cols + offset, rows + offset, n, 0) != 0)
                goto done;
            nopen++;
        }
        offset += n;
    }
    while (nopen > 1) {
        int best_i = -1, best_j = -1, best_rev_l = 0, best_rev_r = 0;
        double best_dist = 0.0;
        int left, right, opt;
        for (left = 0; left < nopen; left++) {
            for (right = 0; right < nopen; right++) {
                if (left == right)
                    continue;
                for (opt = 0; opt < 4; opt++) {
                    vizion_chain tail, head;
                    int rev_l = opt >= 2;
                    int rev_r = opt & 1;
                    if (vizion_chain_copy(&tail, open[left].cols, open[left].rows, open[left].n, rev_l) != 0)
                        goto done;
                    if (vizion_chain_copy(&head, open[right].cols, open[right].rows, open[right].n, rev_r) != 0) {
                        vizion_chain_free(&tail);
                        goto done;
                    }
                    if (vizion_junction(tail.cols, tail.rows, tail.n, head.cols, head.rows, head.n, max_dist, max_angle, collinear)) {
                        double dist = sqrt((tail.cols[tail.n - 1] - head.cols[0]) * (tail.cols[tail.n - 1] - head.cols[0])
                            + (tail.rows[tail.n - 1] - head.rows[0]) * (tail.rows[tail.n - 1] - head.rows[0]));
                        if (best_i < 0 || dist < best_dist) {
                            best_dist = dist;
                            best_i = left;
                            best_j = right;
                            best_rev_l = rev_l;
                            best_rev_r = rev_r;
                        }
                    }
                    vizion_chain_free(&tail);
                    vizion_chain_free(&head);
                }
            }
        }
        if (best_i < 0)
            break;
        {
            vizion_chain tail, head, merged;
            int drop = best_dist < 0.5;
            int nmerged;
            int w = 0;
            int k;
            vizion_chain* next_open;
            if (vizion_chain_copy(&tail, open[best_i].cols, open[best_i].rows, open[best_i].n, best_rev_l) != 0)
                goto done;
            if (vizion_chain_copy(&head, open[best_j].cols, open[best_j].rows, open[best_j].n, best_rev_r) != 0) {
                vizion_chain_free(&tail);
                goto done;
            }
            nmerged = tail.n + head.n - (drop ? 1 : 0);
            merged.cols = (double*)malloc((size_t)nmerged * sizeof(double));
            merged.rows = (double*)malloc((size_t)nmerged * sizeof(double));
            if (!merged.cols || !merged.rows) {
                vizion_chain_free(&tail);
                vizion_chain_free(&head);
                vizion_chain_free(&merged);
                goto done;
            }
            for (k = 0; k < tail.n; k++) {
                merged.cols[w] = tail.cols[k];
                merged.rows[w] = tail.rows[k];
                w++;
            }
            for (k = drop ? 1 : 0; k < head.n; k++) {
                merged.cols[w] = head.cols[k];
                merged.rows[w] = head.rows[k];
                w++;
            }
            merged.n = nmerged;
            next_open = (vizion_chain*)calloc((size_t)(nopen + 1), sizeof(vizion_chain));
            if (!next_open) {
                vizion_chain_free(&tail);
                vizion_chain_free(&head);
                vizion_chain_free(&merged);
                goto done;
            }
            w = 0;
            for (k = 0; k < nopen; k++) {
                if (k == best_i || k == best_j)
                    continue;
                next_open[w++] = open[k];
                open[k].cols = 0;
                open[k].rows = 0;
            }
            vizion_chain_free(&open[best_i]);
            vizion_chain_free(&open[best_j]);
            vizion_chain_free(&tail);
            vizion_chain_free(&head);
            if (vizion_closed_poly(merged.cols, merged.rows, merged.n)) {
                closed[nclosed++] = merged;
            } else {
                next_open[w++] = merged;
            }
            free(open);
            open = next_open;
            nopen = w;
        }
    }
    {
        int points = 0;
        int chains = nclosed + nopen;
        int c;
        for (c = 0; c < nclosed; c++)
            points += closed[c].n;
        for (c = 0; c < nopen; c++)
            points += open[c].n;
        *point_count = points;
        *out_chain_count = chains;
        if (!out_cols || !out_rows || !out_chain_len) {
            code = 0;
            goto done;
        }
        if (points > point_capacity || chains > chain_capacity) {
            code = -2;
            goto done;
        }
        points = 0;
        chains = 0;
        for (c = 0; c < nclosed; c++) {
            memcpy(out_cols + points, closed[c].cols, (size_t)closed[c].n * sizeof(double));
            memcpy(out_rows + points, closed[c].rows, (size_t)closed[c].n * sizeof(double));
            out_chain_len[chains++] = closed[c].n;
            points += closed[c].n;
        }
        for (c = 0; c < nopen; c++) {
            memcpy(out_cols + points, open[c].cols, (size_t)open[c].n * sizeof(double));
            memcpy(out_rows + points, open[c].rows, (size_t)open[c].n * sizeof(double));
            out_chain_len[chains++] = open[c].n;
            points += open[c].n;
        }
    }
    code = 0;
done:
    if (open) {
        for (i = 0; i < nopen; i++)
            vizion_chain_free(&open[i]);
        free(open);
    }
    if (closed) {
        for (i = 0; i < nclosed; i++)
            vizion_chain_free(&closed[i]);
        free(closed);
    }
    return code;
}

/* OpenCV fitEllipseNoDirect：點先收成 float32。 */
int vizion_xld_fit_ellipse_raw(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle)
{
    return vizion_fit_ellipse_raw(cols, rows, n, col, row, width, height, angle);
}

/* 剛好 5 點走 Direct，其餘走 NoDirect，和 cv2.fitEllipse 相同。 */
int vizion_xld_fit_ellipse_cv(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle)
{
    if (n == 5)
        return vizion_xld_fit_ellipse_direct(cols, rows, n, col, row, width, height, angle);
    return vizion_xld_fit_ellipse_raw(cols, rows, n, col, row, width, height, angle);
}

/* 單精度凸包，順序對齊 OpenCV。回傳頂點數。 */
int vizion_xld_float_hull(const float* cols, const float* rows, int count, float* hull_c, float* hull_r)
{
    return vizion_float_hull(cols, rows, count, hull_c, hull_r);
}

/* 最小外接矩形。angle 是度。 */
int vizion_xld_min_area_rect(const double* cols, const double* rows, int count, double* cx, double* cy, double* width, double* height, double* angle)
{
    return vizion_min_area_rect_f(cols, rows, count, cx, cy, width, height, angle);
}

/* 輪廓自我檢查：Sobel、區域轉輪廓、亂數抽樣、橢圓擬合與合併。 */
int vizion_contour_xld_selftest(void)
{
    uint8_t gray[8 * 12];
    uint8_t amp[8 * 12];
    uint8_t scalar[8 * 12];
    uint8_t mask[40 * 40];
    double cols[512];
    double rows[512];
    int chain_len[16];
    int points = 0;
    int chains = 0;
    int i;
    int row;
    int col;
    vizion_pcg64 rng;
    int idx[6];
    double erow, ecol, phi, r1, r2;
    double ellipse_c[36];
    double ellipse_r[36];
    memset(gray, 0, sizeof(gray));
    for (row = 0; row < 8; row++) {
        for (col = 6; col < 12; col++)
            gray[row * 12 + col] = 200;
    }
    if (vizion_sobel_amp_scalar(gray, 12, 8, 3, 0, scalar) != 0)
        return 1;
    if (vizion_sobel_amp(gray, 12, 8, 3, 0, amp) != 0)
        return 2;
    for (i = 0; i < 8 * 12; i++) {
        if (amp[i] != scalar[i])
            return 3;
    }
    if (amp[3 * 12 + 6] != 255)
        return 4;
    memset(mask, 0, sizeof(mask));
    for (row = 10; row < 30; row++) {
        for (col = 10; col < 30; col++)
            mask[row * 40 + col] = 255;
    }
    if (vizion_contour_region_xld(mask, 40, 40, 0, cols, rows, chain_len, 512, 16, &points, &chains) != 0)
        return 5;
    if (chains != 1 || chain_len[0] != 76 || cols[0] != 10.0 || rows[0] != 10.0)
        return 6;
    if (vizion_contour_region_xld(mask, 40, 40, 2, cols, rows, chain_len, 512, 16, &points, &chains) != 0)
        return 7;
    if (chains != 1 || cols[0] != 9.5 || rows[0] != 9.5)
        return 8;
    vizion_pcg_seed0(&rng);
    if (vizion_choice(&rng, 20, 6, idx) != 0)
        return 9;
    if (idx[0] != 4 || idx[1] != 10 || idx[2] != 8 || idx[3] != 5 || idx[4] != 0 || idx[5] != 12)
        return 10;
    for (i = 0; i < 36; i++) {
        double a = 2.0 * 3.14159265358979323846 * i / 36.0;
        ellipse_c[i] = 90.0 + 40.0 * cos(a);
        ellipse_r[i] = 80.0 + 18.0 * sin(a);
    }
    if (vizion_fit_ellipse_xld(ellipse_c, ellipse_r, 36, &erow, &ecol, &phi, &r1, &r2) != 0)
        return 11;
    if (fabs(erow - 80.0) > 0.05 || fabs(ecol - 90.0) > 0.05 || fabs(r1 - 40.0) > 0.2 || fabs(r2 - 18.0) > 0.2)
        return 12;
    {
        double gap_c[4] = {0, 10, 14, 24};
        double gap_r[4] = {0, 0, 0, 0};
        int gap_len[2] = {2, 2};
        double oc[8];
        double orow[8];
        int olen[4];
        int op = 0, oc_n = 0;
        if (vizion_union_contours_xld(gap_c, gap_r, gap_len, 2, 8, 0.5, 0, oc, orow, olen, 8, 4, &op, &oc_n) != 0)
            return 13;
        if (oc_n != 1 || oc[0] != 0.0 || oc[olen[0] - 1] != 24.0)
            return 14;
    }
    {
        double diag_c[2] = {0, 20};
        double diag_r[2] = {0, 20};
        int diag_len[1] = {2};
        double closed_c[8];
        double closed_r[8];
        int closed_len[2];
        int closed_pts = 0, closed_n = 0;
        double length = 0.0;
        if (vizion_close_contours_xld(diag_c, diag_r, diag_len, 1, closed_c, closed_r, closed_len, 8, 2, &closed_pts, &closed_n) != 0)
            return 15;
        if (closed_n != 1 || closed_len[0] != 3 || closed_c[2] != 0.0 || closed_r[2] != 0.0)
            return 16;
        if (vizion_length_xld(diag_c, diag_r, diag_len, 1, &length) != 0)
            return 17;
        if (fabs(length - 20.0 * sqrt(2.0)) > 1e-12)
            return 18;
    }
    {
        double row = 10.0, col = 20.0;
        double cross_c[8];
        double cross_r[8];
        int cross_len[4];
        int cross_pts = 0, cross_n = 0;
        if (vizion_gen_cross_contour_xld(&row, &col, 1, 16.0, 0.0, cross_c, cross_r, cross_len, 8, 4, &cross_pts, &cross_n) != 0)
            return 19;
        if (cross_n != 2 || cross_len[0] != 2 || cross_c[0] != 12.0 || cross_r[0] != 10.0 || cross_c[1] != 28.0 || cross_r[1] != 10.0)
            return 20;
        if (cross_c[2] != 20.0 || cross_r[2] != 2.0 || cross_c[3] != 20.0 || cross_r[3] != 18.0)
            return 21;
    }
    {
        uint8_t flat[16];
        uint8_t amp[16];
        uint8_t dir[16];
        uint8_t amp_s[16];
        uint8_t dir_s[16];
        memset(flat, 40, sizeof(flat));
        if (vizion_sobel_dir(flat, 4, 4, 3, 1, amp, dir) != 0)
            return 22;
        if (vizion_sobel_dir_scalar(flat, 4, 4, 3, 1, amp_s, dir_s) != 0)
            return 23;
        for (i = 0; i < 16; i++) {
            if (amp[i] != 0 || dir[i] != 128 || amp_s[i] != amp[i] || dir_s[i] != dir[i])
                return 24;
        }
    }
    {
        double box_c[5] = {10, 40, 40, 10, 10};
        double box_r[5] = {10, 10, 40, 40, 10};
        int box_len[1] = {5};
        double area = 0.0, crow = 0.0, ccol = 0.0;
        if (vizion_area_center_xld(box_c, box_r, box_len, 1, &area, &crow, &ccol) != 0)
            return 25;
        if (fabs(area - 900.0) > 1e-9 || fabs(crow - 25.0) > 1e-9 || fabs(ccol - 25.0) > 1e-9)
            return 26;
    }
    return 0;
}
