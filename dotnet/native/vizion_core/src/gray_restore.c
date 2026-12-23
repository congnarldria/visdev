#include "vizion_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef INFINITY
#define INFINITY (1.0/0.0)
#endif

/* 加上通道、色彩還原、Bayer 內插、Telea 修補與雙邊濾波。浮點累加固定走純量，避免捨入次序改變。 */

extern int vizion_reflect101(int position, int length);

/* 寬高至少 1，像素數不可讓後續配置溢位。 */
static int gray_pixels(int width, int height, int* count)
{
    if (width < 1 || height < 1 || width > 100000 || height > 100000)
        return -1;
    if (height > 0 && width > 2000000000 / height)
        return -1;
    *count = width * height;
    return 0;
}

/* 四捨六入五成雙，對齊 OpenCV 的 cvRound。 */
static int gray_round_even(double value)
{
    double floor_value = floor(value);
    double frac = value - floor_value;
    int whole = (int)floor_value;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

/* 先依五成雙捨入，再夾到 0 到 255。 */
static uint8_t gray_sat_round(float value)
{
    int rounded = gray_round_even((double)value);
    if (rounded < 0)
        return 0;
    if (rounded > 255)
        return 255;
    return (uint8_t)rounded;
}

/* 固定點右移前先加一半，對齊 OpenCV 的 CV_DESCALE。 */
static int gray_descale(int value, int shift)
{
    return (value + (1 << (shift - 1))) >> shift;
}

/* 標準差必須是有限正數，NaN 與 Inf 都拒絕。 */
static int gray_finite_positive(double value)
{
    return isfinite(value) && value > 0.0;
}

/* 把同尺寸灰階接到影像後面。灰階變兩通道，三通道變四通道。 */
int vizion_append_channel(
    const uint8_t* base, int base_channels, const uint8_t* extra,
    uint8_t* dst, int width, int height)
{
    int count;
    int index;
    if (!base || !extra || !dst || gray_pixels(width, height, &count) != 0)
        return -1;
    if (base_channels != 1 && base_channels != 3)
        return -1;
    for (index = 0; index < count; index++) {
        int channel;
        for (channel = 0; channel < base_channels; channel++)
            dst[index * (base_channels + 1) + channel] = base[index * base_channels + channel];
        dst[index * (base_channels + 1) + base_channels] = extra[index];
    }
    return 0;
}

/* OpenCV 8 位元 HSV 反轉換，H 以 0 到 180 計。 */
static void gray_hsv_rgb(uint8_t hue, uint8_t sat, uint8_t val, uint8_t* red, uint8_t* green, uint8_t* blue)
{
    float hscale = 6.f / 180.f;
    float h = (float)hue;
    float s = (float)sat * (1.0f / 255.0f);
    float v = (float)val * (1.0f / 255.0f);
    float b;
    float g;
    float r;
    if (s == 0.f) {
        b = g = r = v;
    } else {
        static const int sector_data[6][3] = {
            {1, 3, 0}, {1, 0, 2}, {3, 0, 1}, {0, 2, 1}, {0, 1, 3}, {2, 1, 0}
        };
        float tab[4];
        int sector;
        h *= hscale;
        sector = (int)floorf(h);
        h -= (float)sector;
        sector %= 6;
        if (sector < 0)
            sector += 6;
        tab[0] = v;
        tab[1] = v * (1.f - s);
        tab[2] = v * (1.f - s * h);
        tab[3] = v * (1.f - s * (1.f - h));
        b = tab[sector_data[sector][0]];
        g = tab[sector_data[sector][1]];
        r = tab[sector_data[sector][2]];
    }
    *blue = gray_sat_round(b * 255.f);
    *green = gray_sat_round(g * 255.f);
    *red = gray_sat_round(r * 255.f);
}

/* 整數結果夾到 0 到 255。 */
static uint8_t gray_clip_int(int value)
{
    if (value < 0)
        return 0;
    if (value > 255)
        return 255;
    return (uint8_t)value;
}

/* OpenCV 全範圍 BT.601 整數 YUV 反轉換。 */
static void gray_yuv_rgb(uint8_t y, uint8_t u, uint8_t v, uint8_t* red, uint8_t* green, uint8_t* blue)
{
    int yy = y;
    int uu = (int)u - 128;
    int vv = (int)v - 128;
    *blue = gray_clip_int(yy + gray_descale(uu * 33292, 14));
    *green = gray_clip_int(yy + gray_descale(uu * -6472 + vv * -9519, 14));
    *red = gray_clip_int(yy + gray_descale(vv * 18678, 14));
}

static unsigned short gray_lab_yf[512];
static int gray_lab_ab[16384 * 9 / 4];
static unsigned short gray_lab_inv[4096];
static int gray_lab_ready;

/* 建立 OpenCV 5 位元精確 LAB 反轉換用的查表。 */
static void gray_lab_init(void)
{
    int i;
    if (gray_lab_ready)
        return;
    for (i = 0; i < 256; i++) {
        int y;
        int ify;
        if (i <= 20) {
            y = gray_round_even((double)i * 16384.0 * 20.0 * 9.0 / (17.0 * 29.0 * 29.0 * 29.0));
            ify = gray_round_even(16384.0 * (16.0 / 116.0 + (double)i * 5.0 / (3.0 * 17.0 * 29.0)));
        } else {
            double fy = (double)i * 100.0 * 16384.0 / (255.0 * 116.0) + 16.0 * 16384.0 / 116.0;
            ify = gray_round_even(fy);
            y = gray_round_even(fy * fy * fy / (16384.0 * 16384.0));
        }
        gray_lab_yf[i * 2] = (unsigned short)y;
        gray_lab_yf[i * 2 + 1] = (unsigned short)ify;
    }
    for (i = -8145; i < 16384 * 9 / 4 - 8145; i++) {
        int v;
        if (i <= 3390)
            v = i * 108 / 841 - (16384 * 16 / 116) * 108 / 841;
        else
            v = i * i / 16384 * i / 16384;
        gray_lab_ab[i + 8145] = v;
    }
    for (i = 0; i < 4096; i++) {
        double x = (double)i / 4096.0;
        double y = x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
        int rounded = gray_round_even(255.0 * y);
        if (rounded < 0)
            rounded = 0;
        if (rounded > 255)
            rounded = 255;
        gray_lab_inv[i] = (unsigned short)rounded;
    }
    gray_lab_ready = 1;
}

/* 線性通道先夾到查表範圍，再做 sRGB 反伽瑪。 */
static uint8_t gray_lab_channel(int value)
{
    if (value < 0)
        value = 0;
    if (value > 4095)
        value = 4095;
    return (uint8_t)gray_lab_inv[value];
}

/* OpenCV 5 整數 LAB 反轉換，輸出紅、綠、藍。 */
static void gray_lab_rgb(uint8_t lightness, uint8_t aa, uint8_t bb, uint8_t* red, uint8_t* green, uint8_t* blue)
{
    static const int coeffs[9] = {217, -836, 4715, -3773, 7684, 185, 12615, -6296, -2223};
    int y = gray_lab_yf[lightness * 2];
    int ify = gray_lab_yf[lightness * 2 + 1];
    int adiv = ((5 * (int)aa * 53687 + (1 << 7)) >> 13) - 128 * 16384 / 500;
    int bdiv = (((int)bb * 41943 + (1 << 4)) >> 9) - 128 * 16384 / 200 + 1;
    int ix = ify + adiv + 8145;
    int iz = ify - bdiv + 8145;
    int x;
    int z;
    int bo;
    int go;
    int ro;
    if (ix < 0)
        ix = 0;
    if (iz < 0)
        iz = 0;
    if (ix >= 16384 * 9 / 4)
        ix = 16384 * 9 / 4 - 1;
    if (iz >= 16384 * 9 / 4)
        iz = 16384 * 9 / 4 - 1;
    x = gray_lab_ab[ix];
    z = gray_lab_ab[iz];
    bo = gray_descale(coeffs[0] * x + coeffs[1] * y + coeffs[2] * z, 14);
    go = gray_descale(coeffs[3] * x + coeffs[4] * y + coeffs[5] * z, 14);
    ro = gray_descale(coeffs[6] * x + coeffs[7] * y + coeffs[8] * z, 14);
    *blue = gray_lab_channel(bo);
    *green = gray_lab_channel(go);
    *red = gray_lab_channel(ro);
}

/* 三張灰階依 hsv、lab 或 yuv 轉回紅、綠、藍。space：0 hsv、1 lab、2 yuv。 */
int vizion_trans_to_rgb(
    const uint8_t* first, const uint8_t* second, const uint8_t* third,
    uint8_t* red, uint8_t* green, uint8_t* blue, int count, int space)
{
    int index;
    if (!first || !second || !third || !red || !green || !blue || count < 1 || space < 0 || space > 2)
        return -1;
    if (space == 1)
        gray_lab_init();
    for (index = 0; index < count; index++) {
        if (space == 0)
            gray_hsv_rgb(first[index], second[index], third[index], &red[index], &green[index], &blue[index]);
        else if (space == 1)
            gray_lab_rgb(first[index], second[index], third[index], &red[index], &green[index], &blue[index]);
        else
            gray_yuv_rgb(first[index], second[index], third[index], &red[index], &green[index], &blue[index]);
    }
    return 0;
}

/* 把像素排列名稱換成 OpenCV 雙線性內插的藍通道方向與起始綠點。 */
static int gray_bayer_code(int kind, int* blue, int* start_green)
{
    /* kind：0 bayer_rg、1 bayer_gr、2 bayer_bg、3 bayer_gb。名稱是像素排列。 */
    if (kind == 0) {
        *blue = -1;
        *start_green = 0;
        return 0;
    }
    if (kind == 1) {
        *blue = -1;
        *start_green = 1;
        return 0;
    }
    if (kind == 2) {
        *blue = 1;
        *start_green = 0;
        return 0;
    }
    if (kind == 3) {
        *blue = 1;
        *start_green = 1;
        return 0;
    }
    return -1;
}

/* Bayer 雙線性內插。輸出是 BGR。高或寬不超過 2 時，OpenCV 把結果填 0。 */
int vizion_cfa_to_rgb(const uint8_t* src, uint8_t* dst, int width, int height, int kind)
{
    int count;
    int blue;
    int start_green;
    int inner_w;
    int inner_h;
    int row;
    if (!src || !dst || gray_pixels(width, height, &count) != 0)
        return -1;
    if (gray_bayer_code(kind, &blue, &start_green) != 0)
        return -1;
    memset(dst, 0, (size_t)count * 3u);
    inner_w = width - 2;
    inner_h = height - 2;
    if (inner_h > 0 && inner_w > 0) {
        for (row = 0; row < inner_h; row++) {
            const uint8_t* bayer = src + row * width;
            uint8_t* out = dst + ((row + 1) * width + 1) * 3 + 1;
            const uint8_t* end = bayer + inner_w;
            int green = start_green;
            int blue_sign = blue;
            int t0;
            int t1;
            if (row & 1) {
                blue_sign = -blue_sign;
                green = !green;
            }
            if (green) {
                t0 = (bayer[1] + bayer[width * 2 + 1] + 1) >> 1;
                t1 = (bayer[width] + bayer[width + 2] + 1) >> 1;
                out[-blue_sign] = (uint8_t)t0;
                out[0] = bayer[width + 1];
                out[blue_sign] = (uint8_t)t1;
                bayer++;
                out += 3;
            }
            if (blue_sign > 0) {
                for (; bayer <= end - 2; bayer += 2, out += 6) {
                    t0 = (bayer[0] + bayer[2] + bayer[width * 2] + bayer[width * 2 + 2] + 2) >> 2;
                    t1 = (bayer[1] + bayer[width] + bayer[width + 2] + bayer[width * 2 + 1] + 2) >> 2;
                    out[-1] = (uint8_t)t0;
                    out[0] = (uint8_t)t1;
                    out[1] = bayer[width + 1];
                    t0 = (bayer[2] + bayer[width * 2 + 2] + 1) >> 1;
                    t1 = (bayer[width + 1] + bayer[width + 3] + 1) >> 1;
                    out[2] = (uint8_t)t0;
                    out[3] = bayer[width + 2];
                    out[4] = (uint8_t)t1;
                }
            } else {
                for (; bayer <= end - 2; bayer += 2, out += 6) {
                    t0 = (bayer[0] + bayer[2] + bayer[width * 2] + bayer[width * 2 + 2] + 2) >> 2;
                    t1 = (bayer[1] + bayer[width] + bayer[width + 2] + bayer[width * 2 + 1] + 2) >> 2;
                    out[1] = (uint8_t)t0;
                    out[0] = (uint8_t)t1;
                    out[-1] = bayer[width + 1];
                    t0 = (bayer[2] + bayer[width * 2 + 2] + 1) >> 1;
                    t1 = (bayer[width + 1] + bayer[width + 3] + 1) >> 1;
                    out[4] = (uint8_t)t0;
                    out[3] = bayer[width + 2];
                    out[2] = (uint8_t)t1;
                }
            }
            if (bayer < end) {
                t0 = (bayer[0] + bayer[2] + bayer[width * 2] + bayer[width * 2 + 2] + 2) >> 2;
                t1 = (bayer[1] + bayer[width] + bayer[width + 2] + bayer[width * 2 + 1] + 2) >> 2;
                out[-blue_sign] = (uint8_t)t0;
                out[0] = (uint8_t)t1;
                out[blue_sign] = bayer[width + 1];
                out += 3;
            }
            {
                uint8_t* row_dst = dst + ((row + 1) * width + 1) * 3 + 1;
                row_dst[-4] = row_dst[-1];
                row_dst[-3] = row_dst[0];
                row_dst[-2] = row_dst[1];
                row_dst[inner_w * 3 - 1] = row_dst[inner_w * 3 - 4];
                row_dst[inner_w * 3] = row_dst[inner_w * 3 - 3];
                row_dst[inner_w * 3 + 1] = row_dst[inner_w * 3 - 2];
            }
        }
    }
    if (height > 2) {
        memcpy(dst, dst + width * 3, (size_t)width * 3u);
        memcpy(dst + (height - 1) * width * 3, dst + (height - 2) * width * 3, (size_t)width * 3u);
    }
    return 0;
}

enum { TELEA_KNOWN = 0, TELEA_BAND = 1, TELEA_INSIDE = 2, TELEA_CHANGE = 3 };

typedef struct {
    float t;
    int order;
    int i;
    int j;
} gray_heap_item;

typedef struct {
    gray_heap_item* items;
    int count;
    int capacity;
    int next_order;
} gray_heap;

/* 距離小的先出；距離相同時先插入的先出。 */
static int gray_heap_less(const gray_heap_item* left, const gray_heap_item* right)
{
    if (left->t < right->t)
        return 1;
    if (left->t > right->t)
        return 0;
    return left->order < right->order;
}

/* 把像素推進最小堆，容量不夠回 -1。 */
static int gray_heap_push(gray_heap* heap, int i, int j, float t)
{
    int index;
    gray_heap_item item;
    if (heap->count >= heap->capacity)
        return -1;
    item.t = t;
    item.order = heap->next_order++;
    item.i = i;
    item.j = j;
    index = heap->count++;
    heap->items[index] = item;
    while (index > 0) {
        int parent = (index - 1) / 2;
        gray_heap_item swap;
        if (!gray_heap_less(&heap->items[index], &heap->items[parent]))
            break;
        swap = heap->items[index];
        heap->items[index] = heap->items[parent];
        heap->items[parent] = swap;
        index = parent;
    }
    return 0;
}

/* 取出目前距離最小的像素，空堆回 0。 */
static int gray_heap_pop(gray_heap* heap, int* i, int* j)
{
    int index = 0;
    if (heap->count < 1)
        return 0;
    *i = heap->items[0].i;
    *j = heap->items[0].j;
    heap->count--;
    heap->items[0] = heap->items[heap->count];
    while (1) {
        int left = index * 2 + 1;
        int right = left + 1;
        int best = index;
        gray_heap_item swap;
        if (left < heap->count && gray_heap_less(&heap->items[left], &heap->items[best]))
            best = left;
        if (right < heap->count && gray_heap_less(&heap->items[right], &heap->items[best]))
            best = right;
        if (best == index)
            break;
        swap = heap->items[index];
        heap->items[index] = heap->items[best];
        heap->items[best] = swap;
        index = best;
    }
    return 1;
}

/* 快速推進法在兩個鄰點上解到達時間。 */
static float gray_fmm_solve(int i1, int j1, int i2, int j2, const uint8_t* flags, const float* dist, int cols)
{
    double a11 = dist[i1 * cols + j1];
    double a22 = dist[i2 * cols + j2];
    double m12 = a11 < a22 ? a11 : a22;
    double sol;
    if (flags[i1 * cols + j1] != TELEA_INSIDE) {
        if (flags[i2 * cols + j2] != TELEA_INSIDE) {
            if (fabs(a11 - a22) >= 1.0)
                sol = 1.0 + m12;
            else
                sol = (a11 + a22 + sqrt(2.0 - (a11 - a22) * (a11 - a22))) * 0.5;
        } else {
            sol = 1.0 + a11;
        }
    } else if (flags[i2 * cols + j2] != TELEA_INSIDE) {
        sol = 1.0 + a22;
    } else {
        sol = 1.0 + m12;
    }
    return (float)sol;
}

/* 四組鄰點解裡取最小到達時間。 */
static float gray_fmm_min4(int i, int j, const uint8_t* flags, const float* dist, int cols)
{
    float a = gray_fmm_solve(i - 1, j, i, j - 1, flags, dist, cols);
    float b = gray_fmm_solve(i + 1, j, i, j - 1, flags, dist, cols);
    float c = gray_fmm_solve(i - 1, j, i, j + 1, flags, dist, cols);
    float d = gray_fmm_solve(i + 1, j, i, j + 1, flags, dist, cols);
    float best = a < b ? a : b;
    float other = c < d ? c : d;
    return best < other ? best : other;
}

/* 把座標夾在影像內，避免梯度取樣越界。 */
static int gray_clamp_index(int value, int limit)
{
    if (value < 0)
        return 0;
    if (value >= limit)
        return limit - 1;
    return value;
}

/* Telea 的 uchar 捨入是對 sat+0.5 做五成雙。 */
static uint8_t gray_telea_round(float value)
{
    int rounded = gray_round_even((double)value + 0.5);
    if (rounded < 0)
        return 0;
    if (rounded > 255)
        return 255;
    return (uint8_t)rounded;
}

/* 用已知鄰域的加權平均與正規化梯度補上一個通道。 */
static void gray_telea_fill(
    uint8_t* image, int width, int height, int channels, int channel,
    const uint8_t* flags, const float* dist, int rows, int cols,
    int i, int j, int radius, int color)
{
    float gx;
    float gy;
    float ia = 0.f;
    float jx = 0.f;
    float jy = 0.f;
    float sum = 1.0e-20f;
    int k;
    int l;
    if (flags[i * cols + j + 1] != TELEA_INSIDE) {
        if (flags[i * cols + j - 1] != TELEA_INSIDE)
            gx = (dist[i * cols + j + 1] - dist[i * cols + j - 1]) * 0.5f;
        else
            gx = dist[i * cols + j + 1] - dist[i * cols + j];
    } else if (flags[i * cols + j - 1] != TELEA_INSIDE) {
        gx = dist[i * cols + j] - dist[i * cols + j - 1];
    } else {
        gx = 0.f;
    }
    if (flags[(i + 1) * cols + j] != TELEA_INSIDE) {
        if (flags[(i - 1) * cols + j] != TELEA_INSIDE)
            gy = (dist[(i + 1) * cols + j] - dist[(i - 1) * cols + j]) * 0.5f;
        else
            gy = dist[(i + 1) * cols + j] - dist[i * cols + j];
    } else if (flags[(i - 1) * cols + j] != TELEA_INSIDE) {
        gy = dist[i * cols + j] - dist[(i - 1) * cols + j];
    } else {
        gy = 0.f;
    }
    for (k = i - radius; k <= i + radius; k++) {
        int km = k - 1 + (k == 1);
        int kp = k - 1 - (k == rows - 2);
        km = gray_clamp_index(km, height);
        kp = gray_clamp_index(kp, height);
        for (l = j - radius; l <= j + radius; l++) {
            int lm = l - 1 + (l == 1);
            int lp = l - 1 - (l == cols - 2);
            float rx;
            float ry;
            float length;
            float dst_w;
            float lev;
            float dir;
            float weight;
            float gix;
            float giy;
            lm = gray_clamp_index(lm, width);
            lp = gray_clamp_index(lp, width);
            if (!(k > 0 && l > 0 && k < rows - 1 && l < cols - 1))
                continue;
            if (flags[k * cols + l] == TELEA_INSIDE)
                continue;
            if ((l - j) * (l - j) + (k - i) * (k - i) > radius * radius)
                continue;
            ry = (float)(i - k);
            rx = (float)(j - l);
            length = rx * rx + ry * ry;
            if (length <= 0.f)
                continue;
            if (color)
                dst_w = (float)(1.0 / ((double)length * sqrt((double)length)));
            else
                dst_w = (float)(1.0 / ((double)length * sqrt((double)length)));
            lev = (float)(1.0 / (1.0 + fabs((double)(dist[k * cols + l] - dist[i * cols + j]))));
            dir = rx * gx + ry * gy;
            if (fabsf(dir) <= 0.01f)
                dir = 0.000001f;
            weight = fabsf(dst_w * lev * dir);
            if (flags[k * cols + l + 1] != TELEA_INSIDE) {
                if (flags[k * cols + l - 1] != TELEA_INSIDE)
                    gix = ((float)image[(km * width + gray_clamp_index(lp + 1, width)) * channels + channel]
                        - (float)image[(km * width + gray_clamp_index(lm - 1, width)) * channels + channel]) * 2.f;
                else
                    gix = (float)image[(km * width + gray_clamp_index(lp + 1, width)) * channels + channel]
                        - (float)image[(km * width + lm) * channels + channel];
            } else if (flags[k * cols + l - 1] != TELEA_INSIDE) {
                gix = (float)image[(km * width + lp) * channels + channel]
                    - (float)image[(km * width + gray_clamp_index(lm - 1, width)) * channels + channel];
            } else {
                gix = 0.f;
            }
            if (flags[(k + 1) * cols + l] != TELEA_INSIDE) {
                if (flags[(k - 1) * cols + l] != TELEA_INSIDE)
                    giy = ((float)image[(gray_clamp_index(kp + 1, height) * width + lm) * channels + channel]
                        - (float)image[(gray_clamp_index(km - 1, height) * width + lm) * channels + channel]) * 2.f;
                else
                    giy = (float)image[(gray_clamp_index(kp + 1, height) * width + lm) * channels + channel]
                        - (float)image[(km * width + lm) * channels + channel];
            } else if (flags[(k - 1) * cols + l] != TELEA_INSIDE) {
                giy = (float)image[(kp * width + lm) * channels + channel]
                    - (float)image[(gray_clamp_index(km - 1, height) * width + lm) * channels + channel];
            } else {
                giy = 0.f;
            }
            ia += weight * (float)image[((k - 1) * width + (l - 1)) * channels + channel];
            jx -= weight * (gix * rx);
            jy -= weight * (giy * ry);
            sum += weight;
        }
    }
    {
        float sat = ia / sum + (jx + jy) / ((float)sqrt((double)(jx * jx + jy * jy)) + 1.0e-20f);
        image[((i - 1) * width + (j - 1)) * channels + channel] = gray_telea_round(sat);
    }
}

/* 四連通膨脹，用來找出洞緣的已知帶。 */
static void gray_cross_dilate(const uint8_t* src, uint8_t* dst, int rows, int cols)
{
    int i;
    int j;
    memset(dst, 0, (size_t)rows * (size_t)cols);
    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            if (!src[i * cols + j])
                continue;
            dst[i * cols + j] = 1;
            if (i > 0)
                dst[(i - 1) * cols + j] = 1;
            if (i + 1 < rows)
                dst[(i + 1) * cols + j] = 1;
            if (j > 0)
                dst[i * cols + j - 1] = 1;
            if (j + 1 < cols)
                dst[i * cols + j + 1] = 1;
        }
    }
}

/* 方形膨脹，用來標出距離場要推進的已知環。 */
static void gray_rect_dilate(const uint8_t* src, uint8_t* dst, int rows, int cols, int radius)
{
    int i;
    int j;
    memset(dst, 0, (size_t)rows * (size_t)cols);
    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            int y;
            int x;
            if (!src[i * cols + j])
                continue;
            for (y = i - radius; y <= i + radius; y++) {
                if (y < 0 || y >= rows)
                    continue;
                for (x = j - radius; x <= j + radius; x++) {
                    if (x < 0 || x >= cols)
                        continue;
                    dst[y * cols + x] = 1;
                }
            }
        }
    }
}

/* 用 OpenCV Telea 由外向內補洞。半徑固定 3。空遮罩時呼叫端直接複製。 */
int vizion_telea_inpaint(
    const uint8_t* src, const uint8_t* mask, uint8_t* dst,
    int width, int height, int channels, int radius)
{
    int count;
    int rows;
    int cols;
    int padded;
    int i;
    int j;
    int channel;
    uint8_t* flags = NULL;
    uint8_t* band = NULL;
    uint8_t* ring = NULL;
    uint8_t* dilated = NULL;
    float* dist = NULL;
    gray_heap heap;
    gray_heap outer;
    int any = 0;
    if (!src || !mask || !dst || gray_pixels(width, height, &count) != 0)
        return -1;
    if (channels != 1 && channels != 3)
        return -1;
    if (radius < 1)
        radius = 1;
    if (radius > 100)
        radius = 100;
    memcpy(dst, src, (size_t)count * (size_t)channels);
    rows = height + 2;
    cols = width + 2;
    if (rows < height || cols < width)
        return -1;
    if (cols > 0 && rows > 2000000000 / cols)
        return -1;
    padded = rows * cols;
    if (padded > 2000000000 / 8)
        return -1;
    flags = (uint8_t*)calloc((size_t)padded, 1);
    band = (uint8_t*)calloc((size_t)padded, 1);
    ring = (uint8_t*)calloc((size_t)padded, 1);
    dilated = (uint8_t*)calloc((size_t)padded, 1);
    dist = (float*)malloc((size_t)padded * sizeof(float));
    heap.items = (gray_heap_item*)malloc((size_t)padded * 8u * sizeof(gray_heap_item));
    outer.items = (gray_heap_item*)malloc((size_t)padded * 8u * sizeof(gray_heap_item));
    if (!flags || !band || !ring || !dilated || !dist || !heap.items || !outer.items) {
        free(flags);
        free(band);
        free(ring);
        free(dilated);
        free(dist);
        free(heap.items);
        free(outer.items);
        return -1;
    }
    for (i = 0; i < padded; i++)
        dist[i] = 1.0e6f;
    for (i = 0; i < height; i++) {
        for (j = 0; j < width; j++) {
            if (mask[i * width + j]) {
                flags[(i + 1) * cols + (j + 1)] = TELEA_INSIDE;
                any = 1;
            }
        }
    }
    if (!any) {
        free(flags);
        free(band);
        free(ring);
        free(dilated);
        free(dist);
        free(heap.items);
        free(outer.items);
        return 0;
    }
    gray_cross_dilate(flags, dilated, rows, cols);
    for (i = 0; i < padded; i++)
        band[i] = (uint8_t)(dilated[i] && !flags[i]);
    for (j = 0; j < cols; j++) {
        band[j] = 0;
        band[(rows - 1) * cols + j] = 0;
    }
    for (i = 0; i < rows; i++) {
        band[i * cols] = 0;
        band[i * cols + cols - 1] = 0;
    }
    heap.count = 0;
    heap.capacity = padded * 8;
    heap.next_order = 0;
    outer.count = 0;
    outer.capacity = padded * 8;
    outer.next_order = 0;
    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            if (band[i * cols + j]) {
                if (gray_heap_push(&heap, i, j, 0.f) != 0 || gray_heap_push(&outer, i, j, 0.f) != 0) {
                    free(flags);
                    free(band);
                    free(ring);
                    free(dilated);
                    free(dist);
                    free(heap.items);
                    free(outer.items);
                    return -1;
                }
                dist[i * cols + j] = 0.f;
            }
        }
    }
    gray_rect_dilate(flags, dilated, rows, cols, radius);
    for (i = 0; i < padded; i++)
        ring[i] = (uint8_t)(dilated[i] && !flags[i] && !band[i]);
    for (j = 0; j < cols; j++) {
        ring[j] = 0;
        ring[(rows - 1) * cols + j] = 0;
    }
    for (i = 0; i < rows; i++) {
        ring[i * cols] = 0;
        ring[i * cols + cols - 1] = 0;
    }
    for (i = 0; i < padded; i++) {
        if (ring[i])
            ring[i] = TELEA_INSIDE;
    }
    while (gray_heap_pop(&outer, &i, &j)) {
        int q;
        ring[i * cols + j] = TELEA_CHANGE;
        for (q = 0; q < 4; q++) {
            int ni = i + (q == 0 ? -1 : q == 2 ? 1 : 0);
            int nj = j + (q == 1 ? -1 : q == 3 ? 1 : 0);
            if (ni <= 0 || nj <= 0 || ni > rows - 1 || nj > cols - 1)
                continue;
            if (ring[ni * cols + nj] == TELEA_INSIDE) {
                float step = gray_fmm_min4(ni, nj, ring, dist, cols);
                dist[ni * cols + nj] = step;
                ring[ni * cols + nj] = TELEA_BAND;
                if (gray_heap_push(&outer, ni, nj, step) != 0) {
                    free(flags);
                    free(band);
                    free(ring);
                    free(dilated);
                    free(dist);
                    free(heap.items);
                    free(outer.items);
                    return -1;
                }
            }
        }
    }
    for (i = 0; i < padded; i++) {
        if (ring[i] == TELEA_CHANGE)
            dist[i] = -dist[i];
    }
    while (gray_heap_pop(&heap, &i, &j)) {
        int q;
        flags[i * cols + j] = TELEA_KNOWN;
        for (q = 0; q < 4; q++) {
            int ni = i + (q == 0 ? -1 : q == 2 ? 1 : 0);
            int nj = j + (q == 1 ? -1 : q == 3 ? 1 : 0);
            float step;
            if (ni <= 0 || nj <= 0 || ni > rows - 1 || nj > cols - 1)
                continue;
            if (flags[ni * cols + nj] != TELEA_INSIDE)
                continue;
            step = gray_fmm_min4(ni, nj, flags, dist, cols);
            dist[ni * cols + nj] = step;
            for (channel = 0; channel < channels; channel++)
                gray_telea_fill(dst, width, height, channels, channel, flags, dist, rows, cols, ni, nj, radius, channels == 3);
            flags[ni * cols + nj] = TELEA_BAND;
            if (gray_heap_push(&heap, ni, nj, step) != 0) {
                free(flags);
                free(band);
                free(ring);
                free(dilated);
                free(dist);
                free(heap.items);
                free(outer.items);
                return -1;
            }
        }
    }
    free(flags);
    free(band);
    free(ring);
    free(dilated);
    free(dist);
    free(heap.items);
    free(outer.items);
    return 0;
}

/* 雙邊濾波。d 由空間標準差決定，邊界 REFLECT_101。彩色用三通道差的絕對值和。 */
int vizion_bilateral(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma_spatial, double sigma_range)
{
    int count;
    int radius;
    int diameter;
    int maxk = 0;
    int row;
    int col;
    int channel;
    int i;
    int j;
    uint8_t* temp = NULL;
    float* space_weight = NULL;
    int* space_ofs = NULL;
    float* color_weight = NULL;
    float color_coeff;
    float space_coeff;
    int temp_w;
    int temp_h;
    if (!src || !dst || gray_pixels(width, height, &count) != 0)
        return -1;
    if (channels != 1 && channels != 3)
        return -1;
    if (!gray_finite_positive(sigma_spatial) || !gray_finite_positive(sigma_range))
        return -1;
    if (sigma_range <= 1e-6 || sigma_spatial <= 1e-6) {
        memcpy(dst, src, (size_t)count * (size_t)channels);
        return 0;
    }
    if (sigma_spatial > 1000000.0)
        return -1;
    radius = gray_round_even(sigma_spatial * 1.5);
    if (radius < 1)
        radius = 1;
    if (radius > 1000000)
        return -1;
    diameter = radius * 2 + 1;
    if (width > 2000000000 - radius * 2 || height > 2000000000 - radius * 2)
        return -1;
    temp_w = width + radius * 2;
    temp_h = height + radius * 2;
    if (temp_h > 0 && temp_w > 2000000000 / temp_h)
        return -1;
    if (channels > 0 && temp_w * temp_h > 2000000000 / channels)
        return -1;
    temp = (uint8_t*)malloc((size_t)temp_w * (size_t)temp_h * (size_t)channels);
    space_weight = (float*)malloc((size_t)diameter * (size_t)diameter * sizeof(float));
    space_ofs = (int*)malloc((size_t)diameter * (size_t)diameter * sizeof(int));
    color_weight = (float*)malloc((size_t)channels * 256u * sizeof(float));
    if (!temp || !space_weight || !space_ofs || !color_weight) {
        free(temp);
        free(space_weight);
        free(space_ofs);
        free(color_weight);
        return -1;
    }
    for (row = 0; row < temp_h; row++) {
        int src_row = vizion_reflect101(row - radius, height);
        for (col = 0; col < temp_w; col++) {
            int src_col = vizion_reflect101(col - radius, width);
            for (channel = 0; channel < channels; channel++)
                temp[(row * temp_w + col) * channels + channel] = src[(src_row * width + src_col) * channels + channel];
        }
    }
    color_coeff = (float)(-0.5 / (sigma_range * sigma_range));
    space_coeff = (float)(-0.5 / (sigma_spatial * sigma_spatial));
    for (i = 0; i < channels * 256; i++)
        color_weight[i] = (float)exp((double)i * (double)i * (double)color_coeff);
    for (i = -radius; i <= radius; i++) {
        for (j = -radius; j <= radius; j++) {
            double r = sqrt((double)i * (double)i + (double)j * (double)j);
            if (r > (double)radius)
                continue;
            space_weight[maxk] = (float)exp(r * r * (double)space_coeff);
            space_ofs[maxk] = (i * temp_w + j) * channels;
            maxk++;
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            const uint8_t* center = temp + ((row + radius) * temp_w + (col + radius)) * channels;
            if (channels == 1) {
                float wsum = 0.f;
                float sum = 0.f;
                int k;
                for (k = 0; k < maxk; k++) {
                    uint8_t value = center[space_ofs[k]];
                    float weight = space_weight[k] * color_weight[abs((int)value - (int)center[0])];
                    wsum += weight;
                    sum += (float)value * weight;
                }
                dst[row * width + col] = gray_sat_round(sum / wsum);
            } else {
                float wsum = 0.f;
                float sum_b = 0.f;
                float sum_g = 0.f;
                float sum_r = 0.f;
                int k;
                for (k = 0; k < maxk; k++) {
                    const uint8_t* sample = center + space_ofs[k];
                    int diff = abs((int)sample[0] - (int)center[0])
                        + abs((int)sample[1] - (int)center[1])
                        + abs((int)sample[2] - (int)center[2]);
                    float weight = space_weight[k] * color_weight[diff];
                    wsum += weight;
                    sum_b += (float)sample[0] * weight;
                    sum_g += (float)sample[1] * weight;
                    sum_r += (float)sample[2] * weight;
                }
                wsum = 1.f / wsum;
                dst[(row * width + col) * 3] = gray_sat_round(sum_b * wsum);
                dst[(row * width + col) * 3 + 1] = gray_sat_round(sum_g * wsum);
                dst[(row * width + col) * 3 + 2] = gray_sat_round(sum_r * wsum);
            }
        }
    }
    free(temp);
    free(space_weight);
    free(space_ofs);
    free(color_weight);
    return 0;
}

/* 兩段位元組是否完全相同。 */
static int gray_same(const uint8_t* left, const uint8_t* right, int count)
{
    int index;
    for (index = 0; index < count; index++) {
        if (left[index] != right[index])
            return 0;
    }
    return 1;
}

/* 檢查空指標、已知色彩值、平坦雙邊濾波，以及 Telea 會改寫洞內像素。 */
int vizion_gray_restore_selftest(void)
{
    uint8_t red = 0, green = 0, blue = 0;
    uint8_t hue = 0, sat = 255, val = 255;
    uint8_t y = 76, u = 91, v = 255;
    uint8_t lab_l = 100, lab_a = 140, lab_b = 160;
    uint8_t flat[16];
    uint8_t mask[16];
    uint8_t filled[16];
    uint8_t filtered[16];
    uint8_t bayer[16];
    uint8_t color[48];
    int index;
    if (vizion_append_channel(NULL, 1, flat, filled, 4, 4) == 0)
        return 1;
    if (vizion_trans_to_rgb(&hue, &sat, &val, &red, &green, &blue, 1, 0) != 0 || red != 255 || green != 0 || blue != 0)
        return 2;
    if (vizion_trans_to_rgb(&y, &u, &v, &red, &green, &blue, 1, 2) != 0 || red != 221 || green != 17 || blue != 1)
        return 3;
    if (vizion_trans_to_rgb(&lab_l, &lab_a, &lab_b, &red, &green, &blue, 1, 1) != 0 || red != 124 || green != 84 || blue != 40)
        return 4;
    if (vizion_bilateral(flat, filtered, 4, 4, 1, 0.0, 1.0) == 0)
        return 5;
    if (vizion_bilateral(flat, filtered, 4, 4, 1, NAN, 1.0) == 0)
        return 6;
    for (index = 0; index < 16; index++) {
        flat[index] = 80;
        mask[index] = 0;
        bayer[index] = (uint8_t)(index * 7);
    }
    if (vizion_bilateral(flat, filtered, 4, 4, 1, 3.0, 20.0) != 0)
        return 7;
    for (index = 0; index < 16; index++) {
        if (filtered[index] != 80)
            return 8;
    }
    mask[5] = 255;
    mask[6] = 255;
    mask[9] = 255;
    mask[10] = 255;
    flat[5] = 0;
    if (vizion_telea_inpaint(flat, mask, filled, 4, 4, 1, 3) != 0)
        return 9;
    if (filled[0] != 80 || filled[5] == 0)
        return 10;
    if (vizion_cfa_to_rgb(bayer, color, 4, 4, 0) != 0)
        return 11;
    if (vizion_cfa_to_rgb(bayer, color, 4, 4, 9) == 0)
        return 12;
    if (vizion_telea_inpaint(flat, mask, filled, 0, 4, 1, 3) == 0)
        return 13;
    if (vizion_cfa_to_rgb(bayer, color, 2, 2, 0) != 0)
        return 14;
    for (index = 0; index < 12; index++) {
        if (color[index] != 0)
            return 15;
    }
    if (vizion_bilateral(flat, filtered, 4, 4, 1, INFINITY, 1.0) == 0)
        return 16;
    if (vizion_append_channel(flat, 2, flat, filled, 4, 4) == 0)
        return 17;
    (void)gray_same;
    return 0;
}
