#include "vizion_core.h"

#include <stdlib.h>
#include <string.h>

/* 頂帽是原圖減去開運算，底帽是閉運算減去原圖。圖外不參與最小最大。骨架用十字細化，灰階留在骨架上。 */

int vizion_gray_rect(const uint8_t* src, uint8_t* dst, int width, int height, int mask_height, int mask_width, int dilate);
int vizion_gray_ellipse(const uint8_t* src, uint8_t* dst, int width, int height, int radius, int dilate);
void vizion_sub_sat_sse2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_sub_sat_avx2(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count);
void vizion_plane_minmax_sse2(
    const uint8_t* pad, int pad_width, uint8_t* dst, int width, int height,
    const uint8_t* kernel, int kernel_height, int kernel_width, int dilate);

static void vizion_sub_sat_scalar(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int i;
    for (i = 0; i < count; i++)
        dst[i] = left[i] > right[i] ? (uint8_t)(left[i] - right[i]) : 0;
}

static void vizion_sub_sat(const uint8_t* left, const uint8_t* right, uint8_t* dst, int count)
{
    int flags = vizion_cpu_flags();
    if (flags & VIZION_CPU_SELECTED_AVX2)
        vizion_sub_sat_avx2(left, right, dst, count);
    else if (flags & VIZION_CPU_SELECTED_SSE2)
        vizion_sub_sat_sse2(left, right, dst, count);
    else
        vizion_sub_sat_scalar(left, right, dst, count);
}

static uint8_t* vizion_hat_pad(const uint8_t* src, int width, int height, int kernel_height, int kernel_width, uint8_t border, int* pad_width)
{
    int anchor_y = kernel_height / 2;
    int anchor_x = kernel_width / 2;
    int pad_h = height + kernel_height - 1;
    int pad_w = width + kernel_width - 1;
    uint8_t* pad = (uint8_t*)malloc((size_t)pad_w * (size_t)pad_h);
    int row;
    if (!pad)
        return 0;
    memset(pad, border, (size_t)pad_w * (size_t)pad_h);
    for (row = 0; row < height; row++)
        memcpy(pad + ((size_t)row + (size_t)anchor_y) * (size_t)pad_w + anchor_x, src + (size_t)row * (size_t)width, (size_t)width);
    *pad_width = pad_w;
    return pad;
}

static void vizion_hat_minmax_scalar(
    const uint8_t* pad, int pad_width, uint8_t* dst, int width, int height,
    const uint8_t* kernel, int kernel_height, int kernel_width, int dilate)
{
    int ky;
    int kx;
    int row;
    int col;
    memset(dst, dilate ? 0 : 255, (size_t)width * (size_t)height);
    for (ky = 0; ky < kernel_height; ky++) {
        for (kx = 0; kx < kernel_width; kx++) {
            if (!kernel[ky * kernel_width + kx])
                continue;
            for (row = 0; row < height; row++) {
                const uint8_t* line = pad + ((size_t)row + (size_t)ky) * (size_t)pad_width + kx;
                uint8_t* out = dst + (size_t)row * (size_t)width;
                for (col = 0; col < width; col++) {
                    uint8_t sample = line[col];
                    if (dilate) {
                        if (sample > out[col])
                            out[col] = sample;
                    } else if (sample < out[col]) {
                        out[col] = sample;
                    }
                }
            }
        }
    }
}

static void vizion_hat_minmax_avx2(
    const uint8_t* pad, int pad_width, uint8_t* dst, int width, int height,
    const uint8_t* kernel, int kernel_height, int kernel_width, int dilate)
{
    /* AVX2 機器上也走 SSE2 的 16 位元組最小最大，結果相同。 */
    vizion_plane_minmax_sse2(pad, pad_width, dst, width, height, kernel, kernel_height, kernel_width, dilate);
}

static int vizion_hat_plane(
    const uint8_t* src, uint8_t* dst, int width, int height,
    const uint8_t* kernel, int kernel_height, int kernel_width, int dilate)
{
    int pad_width = 0;
    uint8_t* pad = vizion_hat_pad(src, width, height, kernel_height, kernel_width, dilate ? 0 : 255, &pad_width);
    int flags;
    if (!pad)
        return -1;
    flags = vizion_cpu_flags();
    if (flags & (VIZION_CPU_SELECTED_AVX2 | VIZION_CPU_SELECTED_SSE2))
        vizion_hat_minmax_avx2(pad, pad_width, dst, width, height, kernel, kernel_height, kernel_width, dilate);
    else
        vizion_hat_minmax_scalar(pad, pad_width, dst, width, height, kernel, kernel_height, kernel_width, dilate);
    free(pad);
    return 0;
}

static int vizion_hat_kernel(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    const uint8_t* kernel, int kernel_height, int kernel_width, int mode)
{
    int count = width * height;
    uint8_t* first;
    uint8_t* second;
    uint8_t* third;
    int channel;
    if (!src || !dst || !kernel || width < 1 || height < 1 || (channels != 1 && channels != 3))
        return -1;
    if (kernel_height < 1 || kernel_width < 1 || mode < 0 || mode > 3)
        return -1;
    first = (uint8_t*)malloc((size_t)count * 3);
    if (!first)
        return -1;
    second = first + count;
    third = second + count;
    for (channel = 0; channel < channels; channel++) {
        int i;
        int code = 0;
        for (i = 0; i < count; i++)
            first[i] = src[(size_t)i * (size_t)channels + channel];
        if (mode == 2) {
            code = vizion_hat_plane(first, second, width, height, kernel, kernel_height, kernel_width, 0);
            if (code == 0)
                code = vizion_hat_plane(second, third, width, height, kernel, kernel_height, kernel_width, 1);
        } else if (mode == 3) {
            code = vizion_hat_plane(first, second, width, height, kernel, kernel_height, kernel_width, 1);
            if (code == 0)
                code = vizion_hat_plane(second, third, width, height, kernel, kernel_height, kernel_width, 0);
        } else {
            code = vizion_hat_plane(first, third, width, height, kernel, kernel_height, kernel_width, mode == 0);
        }
        if (code != 0) {
            free(first);
            return code;
        }
        for (i = 0; i < count; i++)
            dst[(size_t)i * (size_t)channels + channel] = third[i];
    }
    free(first);
    return 0;
}

/* bothat 為 0 是頂帽，為 1 是底帽。結構元素是二值核，原點在外框中心。 */
int vizion_gray_hat(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    const uint8_t* kernel, int kernel_height, int kernel_width, int bothat)
{
    int count;
    uint8_t* morph;
    if (!src || !dst || !kernel || width < 1 || height < 1 || (channels != 1 && channels != 3))
        return -1;
    count = width * height * channels;
    morph = (uint8_t*)malloc((size_t)count);
    if (!morph)
        return -1;
    if (vizion_hat_kernel(src, morph, width, height, channels, kernel, kernel_height, kernel_width, bothat ? 3 : 2) != 0) {
        free(morph);
        return -1;
    }
    if (bothat)
        vizion_sub_sat(morph, src, dst, count);
    else
        vizion_sub_sat(src, morph, dst, count);
    free(morph);
    return 0;
}

/* 正方形開運算或閉運算後的頂帽、底帽。邊長要是正奇數。 */
int vizion_gray_spot(const uint8_t* src, uint8_t* dst, int width, int height, int size, int black)
{
    uint8_t* morph;
    uint8_t* mid;
    int pixels;
    if (!src || !dst || width < 1 || height < 1 || size < 1 || (size & 1) == 0)
        return -1;
    pixels = width * height;
    morph = (uint8_t*)malloc((size_t)pixels);
    mid = (uint8_t*)malloc((size_t)pixels);
    if (!morph || !mid) {
        free(morph);
        free(mid);
        return -1;
    }
    if (black) {
        if (vizion_gray_rect(src, mid, width, height, size, size, 1) != 0
            || vizion_gray_rect(mid, morph, width, height, size, size, 0) != 0) {
            free(morph);
            free(mid);
            return -1;
        }
        vizion_sub_sat(morph, src, dst, pixels);
    } else {
        if (vizion_gray_rect(src, mid, width, height, size, size, 0) != 0
            || vizion_gray_rect(mid, morph, width, height, size, size, 1) != 0) {
            free(morph);
            free(mid);
            return -1;
        }
        vizion_sub_sat(src, morph, dst, pixels);
    }
    free(morph);
    free(mid);
    return 0;
}

static int vizion_count_on(const uint8_t* mask, int count)
{
    int n = 0;
    int i;
    for (i = 0; i < count; i++) {
        if (mask[i])
            n++;
    }
    return n;
}

/* 大於 0 的像素當區域，十字細化後把原灰階留在骨架上。 */
int vizion_gray_skeleton(const uint8_t* src, uint8_t* dst, int width, int height)
{
    int pixels;
    uint8_t* work;
    uint8_t* skel;
    uint8_t* opened;
    uint8_t* eroded;
    uint8_t* mid;
    int i;
    if (!src || !dst || width < 1 || height < 1)
        return -1;
    pixels = width * height;
    work = (uint8_t*)malloc((size_t)pixels);
    skel = (uint8_t*)calloc((size_t)pixels, 1);
    opened = (uint8_t*)malloc((size_t)pixels);
    eroded = (uint8_t*)malloc((size_t)pixels);
    mid = (uint8_t*)malloc((size_t)pixels);
    if (!work || !skel || !opened || !eroded || !mid) {
        free(work);
        free(skel);
        free(opened);
        free(eroded);
        free(mid);
        return -1;
    }
    for (i = 0; i < pixels; i++)
        work[i] = src[i] > 0 ? 255 : 0;
    while (vizion_count_on(work, pixels)) {
        if (vizion_gray_ellipse(work, mid, width, height, 1, 0) != 0
            || vizion_gray_ellipse(mid, opened, width, height, 1, 1) != 0
            || vizion_gray_ellipse(work, eroded, width, height, 1, 0) != 0) {
            free(work);
            free(skel);
            free(opened);
            free(eroded);
            free(mid);
            return -1;
        }
        for (i = 0; i < pixels; i++) {
            uint8_t piece = work[i] > opened[i] ? (uint8_t)(work[i] - opened[i]) : 0;
            if (piece)
                skel[i] = 255;
        }
        if (vizion_count_on(eroded, pixels) == vizion_count_on(work, pixels))
            break;
        memcpy(work, eroded, (size_t)pixels);
    }
    for (i = 0; i < pixels; i++)
        dst[i] = skel[i] ? src[i] : 0;
    free(work);
    free(skel);
    free(opened);
    free(eroded);
    free(mid);
    return 0;
}

/* 把區域行程裡的灰階加總。定義域可為 NULL。 */
int vizion_spot_volume(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double* volume)
{
    double sum = 0;
    int index;
    if (!hat || !rows || !columns || !lengths || !volume || width < 1 || height < 1 || count < 0)
        return -1;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
        int step;
        if ((unsigned)row >= (unsigned)height)
            continue;
        if (start < 0) {
            length += start;
            start = 0;
        }
        if (start + length > width)
            length = width - start;
        for (step = 0; step < length; step++) {
            int col = start + step;
            if (domain && !domain[(size_t)row * (size_t)width + col])
                continue;
            sum += hat[(size_t)row * (size_t)width + col];
        }
    }
    *volume = sum;
    return 0;
}

int vizion_gray_hat_selftest(void)
{
    uint8_t src[25];
    uint8_t dst[25];
    uint8_t opened[25];
    uint8_t kernel[9];
    uint8_t band[25];
    uint8_t skel[25];
    int i;
    int flags = vizion_cpu_flags();
    uint8_t fast[25];
    memset(src, 40, sizeof(src));
    src[12] = 90;
    memset(kernel, 1, sizeof(kernel));
    if (vizion_gray_hat(src, dst, 5, 5, 1, kernel, 3, 3, 0) != 0)
        return 1;
    if (dst[12] != 50)
        return 2;
    if (dst[0] != 0)
        return 3;
    src[12] = 10;
    if (vizion_gray_hat(src, dst, 5, 5, 1, kernel, 3, 3, 1) != 0 || dst[12] != 30)
        return 4;
    memset(src, 40, sizeof(src));
    src[12] = 90;
    if (vizion_gray_spot(src, dst, 5, 5, 3, 0) != 0 || dst[12] != 50)
        return 5;
    if (vizion_gray_spot(src, dst, 5, 5, 4, 0) == 0)
        return 6;
    memset(band, 0, sizeof(band));
    for (i = 0; i < 5; i++) {
        band[5 + i] = 9;
        band[10 + i] = 9;
        band[15 + i] = 9;
    }
    if (vizion_gray_skeleton(band, skel, 5, 5) != 0)
        return 7;
    if (skel[12] != 9 || skel[7] != 0)
        return 8;
    if (vizion_gray_ellipse(src, opened, 5, 5, 1, 1) != 0)
        return 9;
    if ((flags & VIZION_CPU_SSE2) && vizion_gray_ellipse(src, fast, 5, 5, 1, 1) != 0)
        return 10;
    {
        int rows[1] = {2};
        int columns[1] = {2};
        int lengths[1] = {1};
        double volume = 0;
        memset(src, 40, sizeof(src));
        src[12] = 90;
        if (vizion_gray_spot(src, dst, 5, 5, 3, 0) != 0)
            return 11;
        if (vizion_spot_volume(dst, 5, 5, rows, columns, lengths, 1, 0, &volume) != 0 || volume != 50)
            return 12;
    }
    return 0;
}
