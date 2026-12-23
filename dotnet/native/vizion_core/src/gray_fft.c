#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 二維傅立葉、相位相關、循環相關與 Keys 三次平移固定走純量，關閉向量化與 FMA 收縮。 */

#ifndef NAN
#define NAN (0.0 / 0.0)
#endif

uint8_t grade_round_d(double value);

/* 判斷數值是不是有限值，NaN 與無限大都算無效。 */
static int fft_finite(double value)
{
    return value == value && value <= 1.0e300 && value >= -1.0e300;
}

/* 檢查寬高乘積不會溢位，並回傳像素數。 */
static int fft_mul_ok(int width, int height, size_t* pixels)
{
    if (width < 1 || height < 1)
        return 0;
    if (width > INT_MAX / height)
        return 0;
    *pixels = (size_t)width * (size_t)height;
    return 1;
}

/* 配置一塊會在失敗時回傳空指標的工作緩衝。 */
static void* fft_alloc(size_t count, size_t size)
{
    if (count == 0 || size == 0)
        return NULL;
    if (count > ((size_t)-1) / size)
        return NULL;
    return calloc(count, size);
}

/* 判斷長度是不是 2 的次方，方便走基 2 蝶形。 */
static int fft_pow2(int n)
{
    return n > 0 && (n & (n - 1)) == 0;
}

/* 把座標折回 0 到 size-1，對應循環相關的捲邊。 */
static int fft_wrap(int value, int size)
{
    int wrapped = value % size;
    if (wrapped < 0)
        wrapped += size;
    return wrapped;
}

/* 依四捨六入五成雙，把浮點數收成整數。 */
static int fft_round_even_i(double value)
{
    double truncated;
    double frac;
    int whole;
    if (!fft_finite(value))
        return 0;
    if (value >= 2147483647.0)
        return 2147483647;
    if (value <= -2147483648.0)
        return -2147483647 - 1;
    truncated = floor(value);
    frac = value - truncated;
    whole = (int)truncated;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    if ((whole & 1) == 0)
        return whole;
    return whole + 1;
}

/* 原地做基 2 正向傅立葉，蝶形與旋轉因子都用純量雙精度。 */
static void fft_radix2(double* re, double* im, int n)
{
    int i;
    int j;
    int bit;
    int len;
    double pi = acos(-1.0);
    j = 0;
    for (i = 1; i < n; i++) {
        bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            double ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    for (len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int start;
        for (start = 0; start < n; start += len) {
            for (j = 0; j < half; j++) {
                double theta = -2.0 * pi * (double)j / (double)len;
                double wr = cos(theta);
                double wi = sin(theta);
                int even = start + j;
                int odd = even + half;
                double tr = wr * re[odd] - wi * im[odd];
                double ti = wr * im[odd] + wi * re[odd];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;
            }
        }
    }
}

/* 基 2 反轉換：先共軛、再正向、再共軛並除以長度。 */
static void fft_radix2_inverse(double* re, double* im, int n)
{
    int i;
    double scale = 1.0 / (double)n;
    for (i = 0; i < n; i++)
        im[i] = -im[i];
    fft_radix2(re, im, n);
    for (i = 0; i < n; i++) {
        re[i] *= scale;
        im[i] = -im[i] * scale;
    }
}

/* 用 Bluestein 把任意長度的正向傅立葉化成 2 的次方卷積。 */
static int fft_bluestein(double* re, double* im, int n)
{
    int m = 1;
    int k;
    double pi = acos(-1.0);
    double* chirp_re;
    double* chirp_im;
    double* ar;
    double* ai;
    double* br;
    double* bi;
    long long period;
    if (n > (INT_MAX - 1) / 2)
        return -1;
    while (m < 2 * n - 1) {
        if (m > INT_MAX / 2)
            return -1;
        m <<= 1;
    }
    chirp_re = (double*)fft_alloc((size_t)n, sizeof(double));
    chirp_im = (double*)fft_alloc((size_t)n, sizeof(double));
    ar = (double*)fft_alloc((size_t)m, sizeof(double));
    ai = (double*)fft_alloc((size_t)m, sizeof(double));
    br = (double*)fft_alloc((size_t)m, sizeof(double));
    bi = (double*)fft_alloc((size_t)m, sizeof(double));
    if (chirp_re == NULL || chirp_im == NULL || ar == NULL || ai == NULL || br == NULL || bi == NULL) {
        free(chirp_re);
        free(chirp_im);
        free(ar);
        free(ai);
        free(br);
        free(bi);
        return -1;
    }
    period = 2LL * (long long)n;
    for (k = 0; k < n; k++) {
        long long square = (long long)k * (long long)k;
        long long reduced = square % period;
        double theta = -pi * (double)reduced / (double)n;
        chirp_re[k] = cos(theta);
        chirp_im[k] = sin(theta);
        ar[k] = re[k] * chirp_re[k] - im[k] * chirp_im[k];
        ai[k] = re[k] * chirp_im[k] + im[k] * chirp_re[k];
    }
    br[0] = chirp_re[0];
    bi[0] = -chirp_im[0];
    for (k = 1; k < n; k++) {
        br[k] = chirp_re[k];
        bi[k] = -chirp_im[k];
        br[m - k] = chirp_re[k];
        bi[m - k] = -chirp_im[k];
    }
    fft_radix2(ar, ai, m);
    fft_radix2(br, bi, m);
    for (k = 0; k < m; k++) {
        double tr = ar[k] * br[k] - ai[k] * bi[k];
        double ti = ar[k] * bi[k] + ai[k] * br[k];
        ar[k] = tr;
        ai[k] = ti;
    }
    fft_radix2_inverse(ar, ai, m);
    for (k = 0; k < n; k++) {
        re[k] = chirp_re[k] * ar[k] - chirp_im[k] * ai[k];
        im[k] = chirp_re[k] * ai[k] + chirp_im[k] * ar[k];
    }
    free(chirp_re);
    free(chirp_im);
    free(ar);
    free(ai);
    free(br);
    free(bi);
    return 0;
}

/* 一維正向傅立葉：長度 1 直接留下，2 的次方走蝶形，其餘走 Bluestein。 */
static int fft1_forward(double* re, double* im, int n)
{
    if (n == 1)
        return 0;
    if (fft_pow2(n)) {
        fft_radix2(re, im, n);
        return 0;
    }
    return fft_bluestein(re, im, n);
}

/* 二維正向傅立葉，先列後行，低頻留在左上角，不除以點數。 */
static int fft2_forward(double* re, double* im, int width, int height)
{
    int row;
    int col;
    double* col_re;
    double* col_im;
    for (row = 0; row < height; row++) {
        if (fft1_forward(re + row * width, im + row * width, width) != 0)
            return -1;
    }
    col_re = (double*)fft_alloc((size_t)height, sizeof(double));
    col_im = (double*)fft_alloc((size_t)height, sizeof(double));
    if (col_re == NULL || col_im == NULL) {
        free(col_re);
        free(col_im);
        return -1;
    }
    for (col = 0; col < width; col++) {
        for (row = 0; row < height; row++) {
            col_re[row] = re[row * width + col];
            col_im[row] = im[row * width + col];
        }
        if (fft1_forward(col_re, col_im, height) != 0) {
            free(col_re);
            free(col_im);
            return -1;
        }
        for (row = 0; row < height; row++) {
            re[row * width + col] = col_re[row];
            im[row * width + col] = col_im[row];
        }
    }
    free(col_re);
    free(col_im);
    return 0;
}

/* 二維反轉換：共軛、正向、再共軛並除以寬乘高。 */
static int fft2_inverse(double* re, double* im, int width, int height)
{
    size_t pixels;
    size_t index;
    double scale;
    if (!fft_mul_ok(width, height, &pixels))
        return -1;
    for (index = 0; index < pixels; index++)
        im[index] = -im[index];
    if (fft2_forward(re, im, width, height) != 0)
        return -1;
    scale = 1.0 / (double)pixels;
    for (index = 0; index < pixels; index++) {
        re[index] *= scale;
        im[index] = -im[index] * scale;
    }
    return 0;
}

/* Keys 三次核，a = -0.5，超出兩個像素權重為 0。 */
static double fft_cubic(double offset)
{
    double span = fabs(offset);
    double square = span * span;
    double cube = square * span;
    if (span <= 1.0)
        return 1.5 * cube - 2.5 * square + 1.0;
    if (span < 2.0)
        return -0.5 * cube + 2.5 * square - 4.0 * span + 2.0;
    return 0.0;
}

/* 用 16 點 Keys 三次取樣，影像外當 0。 */
static double fft_sample_cubic(
    const uint8_t* src, int width, int height, int channels, int channel, double src_row, double src_col)
{
    int row0 = (int)floor(src_row);
    int col0 = (int)floor(src_col);
    double row_frac = src_row - (double)row0;
    double col_frac = src_col - (double)col0;
    double total = 0.0;
    int row_offset;
    int col_offset;
    for (row_offset = -1; row_offset <= 2; row_offset++) {
        double row_weight = fft_cubic((double)row_offset - row_frac);
        int raw_row = row0 + row_offset;
        for (col_offset = -1; col_offset <= 2; col_offset++) {
            double col_weight = fft_cubic((double)col_offset - col_frac);
            int raw_col = col0 + col_offset;
            double weight = row_weight * col_weight;
            if (raw_row >= 0 && raw_row < height && raw_col >= 0 && raw_col < width)
                total += (double)src[(raw_row * width + raw_col) * channels + channel] * weight;
        }
    }
    return total;
}

/* Foroosh 次像素比例：看峰值旁邊比較大的那一側。 */
static double fft_fraction(double positive, double negative, double peak)
{
    if (positive >= negative) {
        double denom = peak + positive;
        return denom != 0.0 ? positive / denom : 0.0;
    } else {
        double denom = peak + negative;
        return denom != 0.0 ? -negative / denom : 0.0;
    }
}

/* 把整數峰值加上次像素零頭，捲回影像內；接近整數就收成整數。 */
static double fft_place(int index, double part, int size)
{
    double value = (double)index + part;
    double wrapped;
    double nearest;
    if (!fft_finite(value) || size < 1)
        return 0.0;
    wrapped = fmod(value, (double)size);
    if (wrapped < 0.0)
        wrapped += (double)size;
    nearest = (double)fft_round_even_i(wrapped);
    if (fabs(wrapped - nearest) < 1e-6)
        return (double)fft_wrap((int)nearest, size);
    return wrapped;
}

/* 對兩張同尺寸灰階做相位相關，回傳把第一張對到第二張要加的位移。 */
static int fft_phase_peak(
    const uint8_t* first, const uint8_t* second, int width, int height,
    double* row, double* column, double* score)
{
    size_t pixels;
    size_t index;
    double* first_re;
    double* first_im;
    double* second_re;
    double* second_im;
    int peak_row = 0;
    int peak_col = 0;
    double peak;
    double above;
    double below;
    double left;
    double right;
    double row_part;
    double col_part;
    if (!fft_mul_ok(width, height, &pixels))
        return -1;
    first_re = (double*)fft_alloc(pixels, sizeof(double));
    first_im = (double*)fft_alloc(pixels, sizeof(double));
    second_re = (double*)fft_alloc(pixels, sizeof(double));
    second_im = (double*)fft_alloc(pixels, sizeof(double));
    if (first_re == NULL || first_im == NULL || second_re == NULL || second_im == NULL) {
        free(first_re);
        free(first_im);
        free(second_re);
        free(second_im);
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        first_re[index] = (double)first[index];
        second_re[index] = (double)second[index];
    }
    if (fft2_forward(first_re, first_im, width, height) != 0
        || fft2_forward(second_re, second_im, width, height) != 0) {
        free(first_re);
        free(first_im);
        free(second_re);
        free(second_im);
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        double ar = second_re[index];
        double ai = second_im[index];
        double br = first_re[index];
        double bi = -first_im[index];
        double cr = ar * br - ai * bi;
        double ci = ar * bi + ai * br;
        double magnitude = hypot(cr, ci);
        if (magnitude > 1e-8) {
            first_re[index] = cr / magnitude;
            first_im[index] = ci / magnitude;
        } else {
            first_re[index] = 0.0;
            first_im[index] = 0.0;
        }
    }
    if (fft2_inverse(first_re, first_im, width, height) != 0) {
        free(first_re);
        free(first_im);
        free(second_re);
        free(second_im);
        return -1;
    }
    peak = first_re[0];
    for (index = 1; index < pixels; index++) {
        if (first_re[index] > peak) {
            peak = first_re[index];
            peak_row = (int)(index / (size_t)width);
            peak_col = (int)(index % (size_t)width);
        }
    }
    above = first_re[fft_wrap(peak_row - 1, height) * width + peak_col];
    below = first_re[fft_wrap(peak_row + 1, height) * width + peak_col];
    left = first_re[peak_row * width + fft_wrap(peak_col - 1, width)];
    right = first_re[peak_row * width + fft_wrap(peak_col + 1, width)];
    row_part = fft_fraction(below, above, peak);
    col_part = fft_fraction(right, left, peak);
    if (fabs(row_part) < 0.02)
        row_part = 0.0;
    if (fabs(col_part) < 0.02)
        col_part = 0.0;
    *row = fft_place(peak_row, row_part, height);
    *column = fft_place(peak_col, col_part, width);
    *score = peak;
    free(first_re);
    free(first_im);
    free(second_re);
    free(second_im);
    return 0;
}

/* 把灰階影像轉成複數頻譜，正向不除以點數，低頻在左上角。 */
VIZION_EXPORT int VIZION_CALL vizion_fft_image(
    const uint8_t* gray, double* real, double* imag, int width, int height)
{
    size_t pixels;
    size_t index;
    if (gray == NULL || real == NULL || imag == NULL)
        return -1;
    if (!fft_mul_ok(width, height, &pixels))
        return -1;
    for (index = 0; index < pixels; index++) {
        real[index] = (double)gray[index];
        imag[index] = 0.0;
    }
    return fft2_forward(real, imag, width, height);
}

/* 把複數頻譜反轉換成灰階，除以點數後四捨五入並裁到 0 到 255。 */
VIZION_EXPORT int VIZION_CALL vizion_fft_image_inv(
    const double* real, const double* imag, uint8_t* gray, int width, int height)
{
    size_t pixels;
    size_t index;
    double* work_re;
    double* work_im;
    if (real == NULL || imag == NULL || gray == NULL)
        return -1;
    if (!fft_mul_ok(width, height, &pixels))
        return -1;
    work_re = (double*)fft_alloc(pixels, sizeof(double));
    work_im = (double*)fft_alloc(pixels, sizeof(double));
    if (work_re == NULL || work_im == NULL) {
        free(work_re);
        free(work_im);
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        work_re[index] = fft_finite(real[index]) ? real[index] : 0.0;
        work_im[index] = fft_finite(imag[index]) ? imag[index] : 0.0;
    }
    if (fft2_inverse(work_re, work_im, width, height) != 0) {
        free(work_re);
        free(work_im);
        return -1;
    }
    for (index = 0; index < pixels; index++)
        gray[index] = grade_round_d(work_re[index]);
    free(work_re);
    free(work_im);
    return 0;
}

/* 相位相關找位移，沒有加窗，峰值用 Foroosh 比例收到次像素。 */
VIZION_EXPORT int VIZION_CALL vizion_phase_correlation(
    const uint8_t* first, const uint8_t* second, int width, int height,
    double* row, double* column, double* score)
{
    if (first == NULL || second == NULL || row == NULL || column == NULL || score == NULL)
        return -1;
    return fft_phase_peak(first, second, width, height, row, column, score);
}

/* 樣板放在左上角其餘補 0，用循環相關找最高分，平局取先出現的位置。 */
VIZION_EXPORT int VIZION_CALL vizion_locate_template(
    const uint8_t* image, int width, int height,
    const uint8_t* templ, int templ_width, int templ_height,
    int* row, int* column, double* score)
{
    int best_row = 0;
    int best_col = 0;
    long long best = 0;
    int have = 0;
    int y;
    int x;
    if (image == NULL || templ == NULL || row == NULL || column == NULL || score == NULL)
        return -1;
    if (width < 1 || height < 1 || templ_width < 1 || templ_height < 1)
        return -1;
    if (templ_height > height || templ_width > width)
        return -1;
    if (width > INT_MAX / height)
        return -1;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            long long acc = 0;
            int i;
            int j;
            for (i = 0; i < templ_height; i++) {
                int rr = y + i;
                if (rr >= height)
                    rr -= height;
                for (j = 0; j < templ_width; j++) {
                    int cc = x + j;
                    if (cc >= width)
                        cc -= width;
                    acc += (long long)templ[i * templ_width + j] * (long long)image[rr * width + cc];
                }
            }
            if (!have || acc > best) {
                best = acc;
                best_row = y;
                best_col = x;
                have = 1;
            }
        }
    }
    *row = best_row;
    *column = best_col;
    *score = (double)best;
    return 0;
}

/* 依列位移與行位移做 Keys 三次平移，影像外補 0，再四捨五入裁切。 */
VIZION_EXPORT int VIZION_CALL vizion_translate_cubic(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double row_shift, double col_shift)
{
    int row;
    int col;
    int channel;
    if (src == NULL || dst == NULL)
        return -1;
    if (width < 1 || height < 1 || channels < 1 || channels > 4)
        return -1;
    if (!fft_finite(row_shift) || !fft_finite(col_shift))
        return -1;
    if (width > INT_MAX / height || width * height > INT_MAX / channels)
        return -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            double src_row = (double)row + row_shift;
            double src_col = (double)col + col_shift;
            for (channel = 0; channel < channels; channel++) {
                double sampled = fft_sample_cubic(src, width, height, channels, channel, src_row, src_col);
                dst[(row * width + col) * channels + channel] = grade_round_d(sampled);
            }
        }
    }
    return 0;
}

/* 定義域用最近鄰平移，四捨六入五成雙，影像外當 0。 */
VIZION_EXPORT int VIZION_CALL vizion_translate_nearest(
    const uint8_t* src, uint8_t* dst, int width, int height, double row_shift, double col_shift)
{
    int row;
    int col;
    if (src == NULL || dst == NULL)
        return -1;
    if (width < 1 || height < 1)
        return -1;
    if (!fft_finite(row_shift) || !fft_finite(col_shift))
        return -1;
    if (width > INT_MAX / height)
        return -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int src_row = fft_round_even_i((double)row + row_shift);
            int src_col = fft_round_even_i((double)col + col_shift);
            if (src_row >= 0 && src_row < height && src_col >= 0 && src_col < width)
                dst[row * width + col] = src[src_row * width + src_col];
            else
                dst[row * width + col] = 0;
        }
    }
    return 0;
}

/* 檢查空指標、1x1、奇數尺寸、來回轉換、相位位移與樣板搜尋。 */
VIZION_EXPORT int VIZION_CALL vizion_fft_selftest(void)
{
    uint8_t one[1] = {40};
    uint8_t back[1];
    double real[1];
    double imag[1];
    uint8_t flat[80 * 60];
    uint8_t restored[80 * 60];
    double spec_re[80 * 60];
    double spec_im[80 * 60];
    uint8_t odd[5 * 5];
    uint8_t odd_back[5 * 5];
    double odd_re[5 * 5];
    double odd_im[5 * 5];
    uint8_t dots[32 * 32];
    uint8_t moved[32 * 32];
    uint8_t templ[4 * 4];
    double row;
    double column;
    double score;
    int match_row;
    int match_col;
    int index;
    int y;
    int x;
    if (vizion_fft_image(NULL, real, imag, 1, 1) == 0)
        return 1;
    if (vizion_fft_image(one, real, imag, 0, 1) == 0)
        return 2;
    if (vizion_fft_image_inv(NULL, imag, back, 1, 1) == 0)
        return 3;
    if (vizion_fft_image(one, real, imag, 1, 1) != 0)
        return 4;
    if (fabs(real[0] - 40.0) > 1e-12 || fabs(imag[0]) > 1e-12)
        return 5;
    if (vizion_fft_image_inv(real, imag, back, 1, 1) != 0 || back[0] != 40)
        return 6;
    memset(flat, 10, sizeof(flat));
    if (vizion_fft_image(flat, spec_re, spec_im, 80, 60) != 0)
        return 7;
    if (fabs(spec_re[0] - 48000.0) > 1e-6 || fabs(spec_im[0]) > 1e-6)
        return 8;
    if (fabs(spec_re[1]) > 1e-6 || fabs(spec_im[1]) > 1e-6)
        return 9;
    if (vizion_fft_image_inv(spec_re, spec_im, restored, 80, 60) != 0)
        return 10;
    for (index = 0; index < 80 * 60; index++) {
        if (restored[index] != 10)
            return 11;
    }
    for (index = 0; index < 25; index++)
        odd[index] = (uint8_t)(index * 7);
    if (vizion_fft_image(odd, odd_re, odd_im, 5, 5) != 0)
        return 12;
    if (vizion_fft_image_inv(odd_re, odd_im, odd_back, 5, 5) != 0)
        return 13;
    for (index = 0; index < 25; index++) {
        if (odd_back[index] != odd[index])
            return 14;
    }
    memset(dots, 0, sizeof(dots));
    memset(moved, 0, sizeof(moved));
    dots[10 * 32 + 12] = 255;
    moved[15 * 32 + 14] = 255;
    if (vizion_phase_correlation(dots, moved, 32, 32, &row, &column, &score) != 0)
        return 15;
    if (row != 5.0 || column != 2.0 || fabs(score - 1.0) > 1e-6)
        return 16;
    if (vizion_phase_correlation(dots, dots, 32, 32, &row, &column, &score) != 0)
        return 17;
    if (row != 0.0 || column != 0.0 || fabs(score - 1.0) > 1e-6)
        return 18;
    memset(flat, 0, 40);
    if (vizion_phase_correlation(flat, flat, 8, 5, &row, &column, &score) != 0)
        return 19;
    if (row != 0.0 || column != 0.0 || score != 0.0)
        return 20;
    memset(templ, 0, sizeof(templ));
    templ[2 * 4 + 3] = 255;
    if (vizion_locate_template(dots, 32, 32, templ, 4, 4, &match_row, &match_col, &score) != 0)
        return 21;
    if (match_row != 8 || match_col != 9 || fabs(score - 65025.0) > 1e-9)
        return 22;
    if (vizion_locate_template(dots, 32, 32, templ, 40, 4, &match_row, &match_col, &score) == 0)
        return 23;
    if (vizion_phase_correlation(NULL, moved, 32, 32, &row, &column, &score) == 0)
        return 24;
    {
        uint8_t src[4] = {10, 20, 30, 40};
        uint8_t dst[4];
        if (vizion_translate_cubic(src, dst, 2, 2, 1, 0.0, 0.0) != 0)
            return 25;
        if (dst[0] != 10 || dst[1] != 20 || dst[2] != 30 || dst[3] != 40)
            return 26;
        if (vizion_translate_cubic(src, dst, 2, 2, 1, NAN, 0.0) == 0)
            return 27;
    }
    {
        uint8_t mask[16];
        uint8_t warped[16];
        memset(mask, 0, sizeof(mask));
        mask[1 * 4 + 1] = 255;
        if (vizion_translate_nearest(mask, warped, 4, 4, 1.0, 1.0) != 0)
            return 28;
        if (warped[0 * 4 + 0] != 255)
            return 29;
        for (y = 0; y < 4; y++) {
            for (x = 0; x < 4; x++) {
                if ((y != 0 || x != 0) && warped[y * 4 + x] != 0)
                    return 30;
            }
        }
    }
    return 0;
}
