#include "vizion_core.h"
#include "contour_xld_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 第 76 批輪廓：邊緣圖、補邊、區域凸包，以及裁切、多邊形、仿射、圓／橢圓／矩形與平行輪廓。
   影像迴圈走純量，對齊這份 OpenCV 的固定點高斯、Canny 與雙線性取樣。幾何也走純量。
   x86 由 CMake 加上 -msse2 -mfpmath=sse，避免 x87 擴展精度。 */

#define MORE_PI 3.14159265358979323846

extern int vizion_ccl_bolelli(const uint8_t* mask, int width, int height, int connectivity, int32_t* labels, int* count);

typedef struct {
    double* cols;
    double* rows;
    int* lens;
    int point_cap;
    int chain_cap;
    int points;
    int chains;
    int count_only;
} more_sink;

/* 四捨五入到最近整數，剛好一半時取偶數，和 numpy.round、cvRound 相同。 */
static int more_bankers(double value)
{
    double base;
    double frac;
    int whole;
    if (!isfinite(value))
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

/* 邊界鏡射且不重複邊緣像素。 */
static int more_reflect101(int position, int length)
{
    int period;
    if ((unsigned)position < (unsigned)length)
        return position;
    if (length <= 1)
        return 0;
    period = length * 2 - 2;
    position %= period;
    if (position < 0)
        position += period;
    if (position >= length)
        position = period - position;
    return position;
}

/* 邊界複製最外側像素。 */
static int more_replicate(int position, int length)
{
    if (position < 0)
        return 0;
    if (position >= length)
        return length - 1;
    return position;
}

static uint16_t more_sat_u16(uint32_t value)
{
    return value > 65535u ? 65535u : (uint16_t)value;
}

static int more_sink_begin(more_sink* sink, double* cols, double* rows, int* lens, int point_cap, int chain_cap)
{
    sink->cols = cols;
    sink->rows = rows;
    sink->lens = lens;
    sink->point_cap = point_cap;
    sink->chain_cap = chain_cap;
    sink->points = 0;
    sink->chains = 0;
    sink->count_only = cols == 0 || rows == 0 || lens == 0;
    return 0;
}

/* 少於兩點的片段丟掉。容量不夠回 -1。 */
static int more_sink_add(more_sink* sink, const double* cols, const double* rows, int count)
{
    int i;
    if (count < 2)
        return 0;
    if (!sink->count_only) {
        if (sink->chains >= sink->chain_cap || sink->points + count > sink->point_cap)
            return -1;
        for (i = 0; i < count; i++) {
            sink->cols[sink->points + i] = cols[i];
            sink->rows[sink->points + i] = rows[i];
        }
        sink->lens[sink->chains] = count;
    }
    sink->points += count;
    sink->chains += 1;
    return 0;
}

static int more_sink_finish(const more_sink* sink, int* point_count, int* chain_count)
{
    if (!point_count || !chain_count)
        return -1;
    *point_count = sink->points;
    *chain_count = sink->chains;
    return 0;
}

/* 依 OpenCV 5 的誤差擴散，把高斯核收成總和 256 的固定點。 */
static int more_gauss_kernel(int n, double sigma, uint16_t* fixed)
{
    double values[16];
    double kernel[31];
    double scale2;
    double sum = 0.0;
    double mul;
    double err = 0.0;
    int n2;
    int i;
    int half_sum = 0;
    if (n < 1 || n > 31 || (n % 2) == 0 || !fixed)
        return -1;
    if (n == 1) {
        fixed[0] = 256;
        return 0;
    }
    scale2 = -0.125 / (sigma * sigma);
    n2 = (n - 1) / 2;
    for (i = 0; i < n2; i++) {
        int x = 1 - n + i * 2;
        values[i] = exp(scale2 * (double)(x * x));
        sum += values[i];
    }
    sum = sum * 2.0 + 1.0;
    mul = 1.0 / sum;
    for (i = 0; i < n2; i++) {
        kernel[i] = values[i] * mul;
        kernel[n - 1 - i] = kernel[i];
    }
    kernel[n2] = mul;
    for (i = 0; i < n2; i++) {
        double adj = kernel[i] * 256.0 + err;
        int v = more_bankers(adj);
        err = adj - (double)v;
        fixed[i] = (uint16_t)v;
        fixed[n - 1 - i] = (uint16_t)v;
        half_sum += v;
    }
    fixed[n2] = (uint16_t)(256 - 2 * half_sum);
    return 0;
}

/* 固定點可分離高斯。寬或高為 1 時，該方向核長改成 1，對齊 cv2.GaussianBlur。 */
static int more_gauss_blur(const uint8_t* src, int width, int height, double sigma, uint8_t* dst)
{
    uint16_t kx[31];
    uint16_t ky[31];
    uint16_t* mid;
    int kxlen;
    int kylen;
    int row;
    int col;
    int k;
    int ax;
    int ay;
    kxlen = more_bankers(sigma * 6.0) | 1;
    if (kxlen < 3)
        kxlen = 3;
    if (kxlen > 31)
        kxlen = 31;
    kylen = kxlen;
    if (height == 1)
        kylen = 1;
    if (width == 1)
        kxlen = 1;
    if (more_gauss_kernel(kxlen, sigma, kx) != 0 || more_gauss_kernel(kylen, sigma, ky) != 0)
        return -1;
    mid = (uint16_t*)malloc((size_t)width * (size_t)height * sizeof(uint16_t));
    if (!mid)
        return -1;
    ax = kxlen / 2;
    ay = kylen / 2;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            uint16_t acc = 0;
            for (k = 0; k < kxlen; k++) {
                int xx = more_reflect101(col + k - ax, width);
                uint32_t prod = (uint32_t)kx[k] * (uint32_t)src[(size_t)row * (size_t)width + xx];
                acc = more_sat_u16((uint32_t)acc + more_sat_u16(prod));
            }
            mid[(size_t)row * (size_t)width + col] = acc;
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            uint32_t acc = 0;
            uint32_t rounded;
            for (k = 0; k < kylen; k++) {
                int yy = more_reflect101(row + k - ay, height);
                uint32_t prod = (uint32_t)ky[k] * (uint32_t)mid[(size_t)yy * (size_t)width + col];
                if (acc > 0xffffffffu - prod)
                    acc = 0xffffffffu;
                else
                    acc += prod;
            }
            rounded = (acc + 32768u) >> 16;
            dst[(size_t)row * (size_t)width + col] = rounded > 255u ? 255 : (uint8_t)rounded;
        }
    }
    free(mid);
    return 0;
}

/* 方向收成 0..255。朝右是 128。 */
static uint8_t more_direction_byte(float dy, float dx)
{
    double angle = atan2((double)dy, (double)dx);
    int rounded = more_bankers((angle + MORE_PI) / (2.0 * MORE_PI) * 255.0);
    if (rounded < 0)
        return 0;
    if (rounded > 255)
        return 255;
    return (uint8_t)rounded;
}

/* 振幅小於 0 記 0，大於 255 記 255，其餘直接截成整數。 */
static uint8_t more_clip_u8(float value)
{
    if (value < 0.f)
        return 0;
    if (value > 255.f)
        return 255;
    return (uint8_t)value;
}

/* 雙線性取樣，圖外複製邊界，對齊 cv2.remap 的 INTER_LINEAR 與 BORDER_REPLICATE。 */
static float more_sample(const float* image, int width, int height, float col, float row)
{
    int x0 = (int)floorf(col);
    int y0 = (int)floorf(row);
    float ax = col - (float)x0;
    float ay = row - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    float v00;
    float v01;
    float v10;
    float v11;
    x0 = more_replicate(x0, width);
    x1 = more_replicate(x1, width);
    y0 = more_replicate(y0, height);
    y1 = more_replicate(y1, height);
    v00 = image[(size_t)y0 * (size_t)width + x0];
    v01 = image[(size_t)y0 * (size_t)width + x1];
    v10 = image[(size_t)y1 * (size_t)width + x0];
    v11 = image[(size_t)y1 * (size_t)width + x1];
    return (v00 * (1.f - ax) + v01 * ax) * (1.f - ay) + (v10 * (1.f - ax) + v11 * ax) * ay;
}

/* 沿梯度兩側取樣，兩側都不比自己大才留下。 */
static void more_suppress(const float* mag, const float* dx, const float* dy, int width, int height, uint8_t* ridge)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            size_t at = (size_t)row * (size_t)width + col;
            float angle = atan2f(dy[at], dx[at]);
            float ahead_c = (float)col + cosf(angle);
            float ahead_r = (float)row + sinf(angle);
            float behind_c = (float)col - cosf(angle);
            float behind_r = (float)row - sinf(angle);
            float ahead = more_sample(mag, width, height, ahead_c, ahead_r);
            float behind = more_sample(mag, width, height, behind_c, behind_r);
            ridge[at] = (mag[at] >= ahead && mag[at] >= behind) ? 255 : 0;
        }
    }
}

/* 8 連通分量裡，碰到種子的整塊留下。 */
static int more_keep_seeded(const uint8_t* allowed, const uint8_t* seed, int width, int height, uint8_t* out)
{
    int count_px = width * height;
    int32_t* labels;
    uint8_t* keep;
    int labels_n = 0;
    int i;
    int any = 0;
    for (i = 0; i < count_px; i++) {
        if (seed[i]) {
            any = 1;
            break;
        }
    }
    if (!any) {
        memset(out, 0, (size_t)count_px);
        return 0;
    }
    labels = (int32_t*)malloc((size_t)count_px * sizeof(int32_t));
    if (!labels)
        return -1;
    if (vizion_ccl_bolelli(allowed, width, height, 8, labels, &labels_n) != 0) {
        free(labels);
        return -1;
    }
    keep = (uint8_t*)calloc((size_t)labels_n + 1, 1);
    if (!keep) {
        free(labels);
        return -1;
    }
    for (i = 0; i < count_px; i++) {
        if (seed[i] && labels[i] > 0)
            keep[labels[i]] = 1;
    }
    for (i = 0; i < count_px; i++)
        out[i] = (labels[i] > 0 && keep[labels[i]]) ? 255 : 0;
    free(keep);
    free(labels);
    return 0;
}

/* Canny：3×3 Sobel、複製邊界、L1 振幅、遲滯。門檻先向下取整；這裡呼叫端已保證 High 不小於 Low。 */
static int more_canny(const uint8_t* src, int width, int height, double low, double high, uint8_t* edges)
{
    int16_t* dx;
    int16_t* dy;
    int32_t* mag;
    uint8_t* map;
    int* stack;
    int map_w = width + 2;
    int top = 0;
    int row;
    int col;
    int low_i = (int)floor(low);
    int high_i = (int)floor(high);
    size_t count = (size_t)width * (size_t)height;
    dx = (int16_t*)malloc(count * sizeof(int16_t));
    dy = (int16_t*)malloc(count * sizeof(int16_t));
    mag = (int32_t*)malloc(count * sizeof(int32_t));
    map = (uint8_t*)malloc((size_t)map_w * (size_t)(height + 2));
    stack = (int*)malloc(count * sizeof(int));
    if (!dx || !dy || !mag || !map || !stack) {
        free(dx);
        free(dy);
        free(mag);
        free(map);
        free(stack);
        return -1;
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int xm = more_replicate(col - 1, width);
            int xp = more_replicate(col + 1, width);
            int ym = more_replicate(row - 1, height);
            int yp = more_replicate(row + 1, height);
            int p00 = src[(size_t)ym * (size_t)width + xm];
            int p01 = src[(size_t)ym * (size_t)width + col];
            int p02 = src[(size_t)ym * (size_t)width + xp];
            int p10 = src[(size_t)row * (size_t)width + xm];
            int p12 = src[(size_t)row * (size_t)width + xp];
            int p20 = src[(size_t)yp * (size_t)width + xm];
            int p21 = src[(size_t)yp * (size_t)width + col];
            int p22 = src[(size_t)yp * (size_t)width + xp];
            size_t at = (size_t)row * (size_t)width + col;
            dx[at] = (int16_t)(-p00 - 2 * p10 - p20 + p02 + 2 * p12 + p22);
            dy[at] = (int16_t)(-p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22);
            mag[at] = abs((int)dx[at]) + abs((int)dy[at]);
        }
    }
    memset(map, 1, (size_t)map_w * (size_t)(height + 2));
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            size_t at = (size_t)row * (size_t)width + col;
            int m = mag[at];
            int xs;
            int ys;
            int ax;
            int ay;
            int tg22;
            int ok = 0;
            map[(size_t)(row + 1) * (size_t)map_w + (size_t)(col + 1)] = 1;
            if (m <= low_i)
                continue;
            xs = dx[at];
            ys = dy[at];
            ax = abs(xs);
            ay = abs(ys) << 15;
            tg22 = ax * 13573;
            if (ay < tg22) {
                int left = col > 0 ? mag[at - 1] : 0;
                int right = col + 1 < width ? mag[at + 1] : 0;
                ok = m > left && m >= right;
            } else {
                int tg67 = tg22 + (ax << 16);
                if (ay > tg67) {
                    int up = row > 0 ? mag[at - (size_t)width] : 0;
                    int down = row + 1 < height ? mag[at + (size_t)width] : 0;
                    ok = m > up && m >= down;
                } else {
                    int s = ((xs ^ ys) < 0) ? -1 : 1;
                    int up = 0;
                    int down = 0;
                    int uc = col - s;
                    int dc = col + s;
                    if (row > 0 && uc >= 0 && uc < width)
                        up = mag[at - (size_t)width - (size_t)s];
                    if (row + 1 < height && dc >= 0 && dc < width)
                        down = mag[at + (size_t)width + (size_t)s];
                    ok = m > up && m > down;
                }
            }
            if (!ok)
                continue;
            if (m > high_i) {
                map[(size_t)(row + 1) * (size_t)map_w + (size_t)(col + 1)] = 2;
                stack[top++] = (int)at;
            } else {
                map[(size_t)(row + 1) * (size_t)map_w + (size_t)(col + 1)] = 0;
            }
        }
    }
    while (top > 0) {
        int at = stack[--top];
        int y = at / width;
        int x = at - y * width;
        int oy;
        int ox;
        for (oy = -1; oy <= 1; oy++) {
            for (ox = -1; ox <= 1; ox++) {
                int yy = y + oy;
                int xx = x + ox;
                size_t slot;
                if ((oy == 0 && ox == 0) || yy < 0 || yy >= height || xx < 0 || xx >= width)
                    continue;
                slot = (size_t)(yy + 1) * (size_t)map_w + (size_t)(xx + 1);
                if (map[slot] == 0) {
                    map[slot] = 2;
                    stack[top++] = yy * width + xx;
                }
            }
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            size_t slot = (size_t)(row + 1) * (size_t)map_w + (size_t)(col + 1);
            edges[(size_t)row * (size_t)width + col] = map[slot] == 2 ? 255 : 0;
        }
    }
    free(dx);
    free(dy);
    free(mag);
    free(map);
    free(stack);
    return 0;
}

/* 先高斯平滑再抽邊緣。filter 0 是 canny、1 是 sobel。nms 0 是 none、1 是 nms。domain 可為 NULL。 */
int vizion_edges_image(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int filter, double alpha, int nms, double low, double high,
    uint8_t* amp, uint8_t* dir)
{
    uint8_t* smooth;
    uint8_t* edges;
    uint8_t* ridge;
    uint8_t* seed;
    float* dx;
    float* dy;
    float* mag;
    int count;
    int i;
    if (!gray || !amp || !dir || width < 1 || height < 1)
        return -1;
    if ((filter != 0 && filter != 1) || (nms != 0 && nms != 1) || !(alpha > 0.0))
        return -1;
    if ((filter == 0 || nms == 1) && high < low)
        return -1;
    count = width * height;
    smooth = (uint8_t*)malloc((size_t)count);
    edges = (uint8_t*)malloc((size_t)count);
    ridge = (uint8_t*)malloc((size_t)count);
    seed = (uint8_t*)malloc((size_t)count);
    dx = (float*)malloc((size_t)count * sizeof(float));
    dy = (float*)malloc((size_t)count * sizeof(float));
    mag = (float*)malloc((size_t)count * sizeof(float));
    if (!smooth || !edges || !ridge || !seed || !dx || !dy || !mag) {
        free(smooth);
        free(edges);
        free(ridge);
        free(seed);
        free(dx);
        free(dy);
        free(mag);
        return -1;
    }
    if (more_gauss_blur(gray, width, height, alpha, smooth) != 0
        || vizion_sobel_grad(smooth, width, height, 3, dx, dy) != 0) {
        free(smooth);
        free(edges);
        free(ridge);
        free(seed);
        free(dx);
        free(dy);
        free(mag);
        return -1;
    }
    for (i = 0; i < count; i++)
        mag[i] = sqrtf(dx[i] * dx[i] + dy[i] * dy[i]);
    if (filter == 0) {
        if (more_canny(smooth, width, height, low, high, edges) != 0) {
            free(smooth);
            free(edges);
            free(ridge);
            free(seed);
            free(dx);
            free(dy);
            free(mag);
            return -1;
        }
    } else if (nms == 0) {
        memset(edges, 255, (size_t)count);
    } else {
        more_suppress(mag, dx, dy, width, height, ridge);
        for (i = 0; i < count; i++) {
            int on = ridge[i] && mag[i] >= (float)low;
            ridge[i] = on ? 255 : 0;
            seed[i] = (on && mag[i] >= (float)high) ? 255 : 0;
        }
        if (more_keep_seeded(ridge, seed, width, height, edges) != 0) {
            free(smooth);
            free(edges);
            free(ridge);
            free(seed);
            free(dx);
            free(dy);
            free(mag);
            return -1;
        }
    }
    for (i = 0; i < count; i++) {
        int on = edges[i] && (!domain || domain[i]);
        if (on) {
            amp[i] = more_clip_u8(mag[i]);
            dir[i] = more_direction_byte(dy[i], dx[i]);
        } else {
            amp[i] = 0;
            dir[i] = 0;
        }
    }
    free(smooth);
    free(edges);
    free(ridge);
    free(seed);
    free(dx);
    free(dy);
    free(mag);
    return 0;
}

/* 梯度夠高且和原邊緣 8 連通的像素補進來。沒有種子時輸出全 0。 */
int vizion_close_edges(
    const uint8_t* edges, const uint8_t* gray, const uint8_t* domain,
    int width, int height, double min_amplitude, uint8_t* out)
{
    float* dx;
    float* dy;
    uint8_t* allowed;
    uint8_t* seed;
    int count;
    int i;
    if (!edges || !gray || !out || width < 1 || height < 1 || min_amplitude < 0.0)
        return -1;
    count = width * height;
    dx = (float*)malloc((size_t)count * sizeof(float));
    dy = (float*)malloc((size_t)count * sizeof(float));
    allowed = (uint8_t*)malloc((size_t)count);
    seed = (uint8_t*)malloc((size_t)count);
    if (!dx || !dy || !allowed || !seed) {
        free(dx);
        free(dy);
        free(allowed);
        free(seed);
        return -1;
    }
    if (vizion_sobel_grad(gray, width, height, 3, dx, dy) != 0) {
        free(dx);
        free(dy);
        free(allowed);
        free(seed);
        return -1;
    }
    for (i = 0; i < count; i++) {
        float mag = sqrtf(dx[i] * dx[i] + dy[i] * dy[i]);
        int ok = mag >= (float)min_amplitude && (!domain || domain[i]);
        allowed[i] = ok ? 255 : 0;
        seed[i] = (edges[i] && ok) ? 255 : 0;
    }
    i = more_keep_seeded(allowed, seed, width, height, out);
    free(dx);
    free(dy);
    free(allowed);
    free(seed);
    return i;
}

static int more_sign(double value)
{
    return (value > 0.0) - (value < 0.0);
}

/* 依欄、再依列排序，對齊 OpenCV CHullCmpPoints。 */
static int more_hull_less(const float* cols, const float* rows, int left, int right)
{
    if (cols[left] != cols[right])
        return cols[left] < cols[right];
    if (rows[left] != rows[right])
        return rows[left] < rows[right];
    return left < right;
}

static void more_hull_sort(const float* cols, const float* rows, int* order, int count)
{
    int i;
    for (i = 1; i < count; i++) {
        int key = order[i];
        int cursor = i;
        while (cursor > 0 && more_hull_less(cols, rows, key, order[cursor - 1])) {
            order[cursor] = order[cursor - 1];
            cursor--;
        }
        order[cursor] = key;
    }
}

/* OpenCV Sklansky_ 的單精度版本。向量先正規化再判斷轉折。 */
static int more_sklansky(const float* cols, const float* rows, const int* order, int start, int end, int* stack, int nsign, int sign2)
{
    int incr = end > start ? 1 : -1;
    int pprev = start;
    int pcur = pprev + incr;
    int pnext = pcur + incr;
    int stacksize = 3;
    if (start == end || (cols[order[start]] == cols[order[end]] && rows[order[start]] == rows[order[end]])) {
        stack[0] = start;
        return 1;
    }
    stack[0] = pprev;
    stack[1] = pcur;
    stack[2] = pnext;
    end += incr;
    while (pnext != end) {
        float cury = rows[order[pcur]];
        float nexty = rows[order[pnext]];
        float by = nexty - cury;
        if (more_sign(by) != nsign) {
            float ax = cols[order[pcur]] - cols[order[pprev]];
            float ay = cury - rows[order[pprev]];
            float bx = cols[order[pnext]] - cols[order[pcur]];
            float by2 = by;
            double na = sqrt((double)ax * ax + (double)ay * ay);
            double nb = sqrt((double)bx * bx + (double)by2 * by2);
            double convexity;
            if (na != 0.0) {
                ax = (float)(ax * (1.0 / na));
                ay = (float)(ay * (1.0 / na));
            } else {
                ax = 0.f;
                ay = 0.f;
            }
            if (nb != 0.0) {
                bx = (float)(bx * (1.0 / nb));
                by2 = (float)(by2 * (1.0 / nb));
            } else {
                bx = 0.f;
                by2 = 0.f;
            }
            convexity = (double)ay * bx - (double)ax * by2;
            if (more_sign(convexity) == sign2 && (ax != 0.f || ay != 0.f)) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack[stacksize] = pnext;
                stacksize++;
            } else if (pprev == start) {
                pcur = pnext;
                stack[1] = pcur;
                pnext += incr;
                stack[2] = pnext;
            } else {
                stack[stacksize - 2] = pnext;
                pcur = pprev;
                pprev = stack[stacksize - 4];
                stacksize--;
            }
        } else {
            pnext += incr;
            stack[stacksize - 1] = pnext;
        }
    }
    return stacksize - 1;
}

/* OpenCV convexHull，clockwise 為假，回傳點座標。 */
static int more_cv_hull(const float* cols, const float* rows, int count, float* hull_c, float* hull_r)
{
    int* order;
    int* stack;
    int* tl;
    int* tr;
    int* bl;
    int* br;
    int* hull;
    int miny = 0;
    int maxy = 0;
    int tl_count;
    int tr_count;
    int bl_count;
    int br_count;
    int nout = 0;
    int stop_idx;
    int i;
    if (count <= 0)
        return 0;
    order = (int*)malloc((size_t)count * sizeof(int));
    stack = (int*)malloc((size_t)(count * 4 + 8) * sizeof(int));
    hull = (int*)malloc((size_t)(count + 2) * sizeof(int));
    if (!order || !stack || !hull) {
        free(order);
        free(stack);
        free(hull);
        return -1;
    }
    for (i = 0; i < count; i++)
        order[i] = i;
    more_hull_sort(cols, rows, order, count);
    for (i = 1; i < count; i++) {
        if (rows[order[miny]] > rows[order[i]])
            miny = i;
        if (rows[order[maxy]] < rows[order[i]])
            maxy = i;
    }
    if (cols[order[0]] == cols[order[count - 1]] && rows[order[0]] == rows[order[count - 1]]) {
        hull[nout++] = order[0];
    } else {
        tl = stack;
        tl_count = more_sklansky(cols, rows, order, 0, maxy, tl, -1, 1);
        tr = stack + tl_count;
        tr_count = more_sklansky(cols, rows, order, count - 1, maxy, tr, -1, -1);
        {
            int* swap_stack = tl;
            int swap_count = tl_count;
            tl = tr;
            tl_count = tr_count;
            tr = swap_stack;
            tr_count = swap_count;
        }
        for (i = 0; i < tl_count - 1; i++)
            hull[nout++] = tl[i];
        for (i = tr_count - 1; i > 0; i--)
            hull[nout++] = tr[i];
        stop_idx = tr_count > 2 ? tr[1] : tl_count > 2 ? tl[tl_count - 2] : -1;
        bl = stack;
        bl_count = more_sklansky(cols, rows, order, 0, miny, bl, 1, -1);
        br = stack + bl_count;
        br_count = more_sklansky(cols, rows, order, count - 1, miny, br, 1, 1);
        if (stop_idx >= 0) {
            int check_idx = bl_count > 2 ? bl[1] : bl_count + br_count > 2 ? br[2 - bl_count] : -1;
            if (check_idx == stop_idx || (check_idx >= 0
                && cols[order[check_idx]] == cols[order[stop_idx]]
                && rows[order[check_idx]] == rows[order[stop_idx]])) {
                if (bl_count > 2)
                    bl_count = 2;
                if (br_count > 2)
                    br_count = 2;
            }
        }
        for (i = 0; i < bl_count - 1; i++)
            hull[nout++] = bl[i];
        for (i = br_count - 1; i > 0; i--)
            hull[nout++] = br[i];
        for (i = 0; i < nout; i++)
            hull[i] = order[hull[i]];
        if (nout >= 3) {
            int min_idx = 0;
            int max_idx = 0;
            int lt = 0;
            int broken = 0;
            for (i = 1; i < nout; i++) {
                lt += hull[i - 1] < hull[i];
                if (lt > 1 && lt <= i - 2) {
                    broken = 1;
                    break;
                }
                if (hull[i] < hull[min_idx])
                    min_idx = i;
                if (hull[i] > hull[max_idx])
                    max_idx = i;
            }
            if (!broken) {
                int mmdist = abs(max_idx - min_idx);
                if ((mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt >= nout - 2)) {
                    int ascending = (max_idx + 1) % nout == min_idx;
                    int i0 = ascending ? min_idx : max_idx;
                    int j = i0;
                    if (i0 > 0) {
                        for (i = 0; i < nout; i++) {
                            int curr = hull[j];
                            int next_j = j + 1 < nout ? j + 1 : 0;
                            int next = hull[next_j];
                            stack[i] = curr;
                            if (i < nout - 1 && (ascending != (curr < next)))
                                break;
                            j = next_j;
                        }
                        if (i == nout) {
                            for (i = 0; i < nout; i++)
                                hull[i] = stack[i];
                        }
                    }
                }
            }
        }
    }
    for (i = 0; i < nout; i++) {
        hull_c[i] = cols[hull[i]];
        hull_r[i] = rows[hull[i]];
    }
    free(order);
    free(stack);
    free(hull);
    return nout;
}

/* 前景少於 3 點就沒有凸包。頂點順序沿 OpenCV convexHull，不把起點再寫一次。cols 為 NULL 時只回傳點數。 */
int vizion_get_region_convex(
    const uint8_t* mask, int width, int height,
    double* cols, double* rows, int capacity, int* count)
{
    float* fc;
    float* fr;
    float* hc;
    float* hr;
    int n = 0;
    int hull_n;
    int row;
    int col;
    int i;
    if (!mask || !count || width < 1 || height < 1)
        return -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (mask[(size_t)row * (size_t)width + col])
                n++;
        }
    }
    if (n < 3) {
        *count = 0;
        return 0;
    }
    fc = (float*)malloc((size_t)n * sizeof(float));
    fr = (float*)malloc((size_t)n * sizeof(float));
    hc = (float*)malloc((size_t)n * sizeof(float));
    hr = (float*)malloc((size_t)n * sizeof(float));
    if (!fc || !fr || !hc || !hr) {
        free(fc);
        free(fr);
        free(hc);
        free(hr);
        return -1;
    }
    n = 0;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (mask[(size_t)row * (size_t)width + col]) {
                fc[n] = (float)col;
                fr[n] = (float)row;
                n++;
            }
        }
    }
    hull_n = more_cv_hull(fc, fr, n, hc, hr);
    free(fc);
    free(fr);
    if (hull_n < 0) {
        free(hc);
        free(hr);
        return -1;
    }
    *count = hull_n;
    if (!cols || !rows) {
        free(hc);
        free(hr);
        return 0;
    }
    if (capacity < hull_n) {
        free(hc);
        free(hr);
        return -1;
    }
    for (i = 0; i < hull_n; i++) {
        cols[i] = (double)hc[i];
        rows[i] = (double)hr[i];
    }
    free(hc);
    free(hr);
    return 0;
}

/* 閉區間矩形內的點留下。外側點把輪廓切開，少於兩點的片段丟掉。 */
int vizion_clip_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double row1, double col1, double row2, double col2,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    more_sink sink;
    double* piece_c;
    double* piece_r;
    int at = 0;
    int chain;
    int longest = 0;
    if (!chain_len || chain_count < 0 || !point_count || !chain_count_out)
        return -1;
    if (row2 < row1 || col2 < col1)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        if (chain_len[chain] < 0)
            return -1;
        if (chain_len[chain] > longest)
            longest = chain_len[chain];
        at += chain_len[chain];
    }
    if (at > 0 && (!cols || !rows))
        return -1;
    piece_c = (double*)malloc((size_t)(longest > 0 ? longest : 1) * sizeof(double));
    piece_r = (double*)malloc((size_t)(longest > 0 ? longest : 1) * sizeof(double));
    if (!piece_c || !piece_r) {
        free(piece_c);
        free(piece_r);
        return -1;
    }
    more_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    at = 0;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        int i;
        int run = 0;
        for (i = 0; i < n; i++) {
            double col = cols[at + i];
            double row = rows[at + i];
            int inside = row1 <= row && row <= row2 && col1 <= col && col <= col2;
            if (inside) {
                piece_c[run] = col;
                piece_r[run] = row;
                run++;
            } else {
                if (more_sink_add(&sink, piece_c, piece_r, run) != 0) {
                    free(piece_c);
                    free(piece_r);
                    return -1;
                }
                run = 0;
            }
        }
        if (more_sink_add(&sink, piece_c, piece_r, run) != 0) {
            free(piece_c);
            free(piece_r);
            return -1;
        }
        at += n;
    }
    free(piece_c);
    free(piece_r);
    return more_sink_finish(&sink, point_count, chain_count_out);
}

/* ramer 與 douglas 都走 Douglas-Peucker。首尾距離小於 1.5 視為閉合。 */
int vizion_gen_polygons_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, double alpha,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    more_sink sink;
    int at = 0;
    int chain;
    if (!chain_len || chain_count < 0 || !point_count || !chain_count_out || alpha < 0.0)
        return -1;
    more_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        float* fc;
        float* fr;
        float* ac;
        float* ar;
        double* oc;
        double* orow;
        int approx_n;
        int i;
        int closed;
        double dc;
        double dr;
        if (n < 0 || (n > 0 && (!cols || !rows)))
            return -1;
        if (n < 2) {
            at += n;
            continue;
        }
        fc = (float*)malloc((size_t)n * sizeof(float));
        fr = (float*)malloc((size_t)n * sizeof(float));
        ac = (float*)malloc((size_t)n * sizeof(float));
        ar = (float*)malloc((size_t)n * sizeof(float));
        oc = (double*)malloc((size_t)n * sizeof(double));
        orow = (double*)malloc((size_t)n * sizeof(double));
        if (!fc || !fr || !ac || !ar || !oc || !orow) {
            free(fc);
            free(fr);
            free(ac);
            free(ar);
            free(oc);
            free(orow);
            return -1;
        }
        for (i = 0; i < n; i++) {
            fc[i] = (float)cols[at + i];
            fr[i] = (float)rows[at + i];
        }
        dc = (double)fc[0] - (double)fc[n - 1];
        dr = (double)fr[0] - (double)fr[n - 1];
        closed = sqrt(dc * dc + dr * dr) < 1.5;
        approx_n = vizion_approx_poly(fc, fr, n, closed, alpha, ac, ar);
        if (approx_n < 0) {
            free(fc);
            free(fr);
            free(ac);
            free(ar);
            free(oc);
            free(orow);
            return -1;
        }
        for (i = 0; i < approx_n; i++) {
            oc[i] = (double)ac[i];
            orow[i] = (double)ar[i];
        }
        if (more_sink_add(&sink, oc, orow, approx_n) != 0) {
            free(fc);
            free(fr);
            free(ac);
            free(ar);
            free(oc);
            free(orow);
            return -1;
        }
        free(fc);
        free(fr);
        free(ac);
        free(ar);
        free(oc);
        free(orow);
        at += n;
    }
    return more_sink_finish(&sink, point_count, chain_count_out);
}

/* 矩陣的 x 是列、y 是行。轉換後少於兩點的輪廓丟掉。不把接近整數的座標收成整數。 */
int vizion_affine_trans_contour_xld(
    const double* matrix, int matrix_count,
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    more_sink sink;
    double hom[6];
    int at = 0;
    int chain;
    if (!matrix || !chain_len || chain_count < 0 || !point_count || !chain_count_out)
        return -1;
    if (matrix_count == 9)
        matrix_count = 6;
    if (matrix_count != 6)
        return -1;
    memcpy(hom, matrix, 6 * sizeof(double));
    more_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double* oc;
        double* orow;
        int i;
        if (n < 0 || (n > 0 && (!cols || !rows)))
            return -1;
        if (n < 2) {
            at += n;
            continue;
        }
        oc = (double*)malloc((size_t)n * sizeof(double));
        orow = (double*)malloc((size_t)n * sizeof(double));
        if (!oc || !orow) {
            free(oc);
            free(orow);
            return -1;
        }
        for (i = 0; i < n; i++) {
            double row = rows[at + i];
            double col = cols[at + i];
            orow[i] = hom[0] * row + hom[1] * col + hom[2];
            oc[i] = hom[3] * row + hom[4] * col + hom[5];
        }
        if (more_sink_add(&sink, oc, orow, n) != 0) {
            free(oc);
            free(orow);
            return -1;
        }
        free(oc);
        free(orow);
        at += n;
    }
    return more_sink_finish(&sink, point_count, chain_count_out);
}

/* 圓弧與橢圓弧共用取樣。結束角不大於起始角時繞過一圈。order 0 正向、1 反向。 */
static int more_arc(
    double row, double col, double radius1, double radius2, double phi,
    double start, double end, double resolution, int order,
    double* out_cols, double* out_rows, int capacity, int* count)
{
    double span;
    double cosine;
    double sine;
    int steps;
    int i;
    int n;
    if (!(radius1 > 0.0) || !(radius2 > 0.0) || !(resolution > 0.0) || (order != 0 && order != 1) || !count)
        return -1;
    span = end - start;
    while (span <= 1e-9)
        span += 2.0 * MORE_PI;
    steps = (int)ceil(fmax(radius1, radius2) * span / resolution);
    if (steps < 2)
        steps = 2;
    if (steps > 4096)
        steps = 4096;
    n = steps + 1;
    *count = n;
    if (!out_cols || !out_rows)
        return 0;
    if (capacity < n)
        return -1;
    cosine = cos(phi);
    sine = sin(phi);
    for (i = 0; i <= steps; i++) {
        double angle = (i == steps) ? start + span : start + span * (double)i / (double)steps;
        double ex = radius1 * cos(angle);
        double ey = radius2 * sin(angle);
        int slot = order == 1 ? steps - i : i;
        out_cols[slot] = col + ex * cosine - ey * sine;
        out_rows[slot] = row + ex * sine + ey * cosine;
    }
    return 0;
}

/* 圓或圓弧。角度 0 朝右，正角度在畫面上順時針。 */
int vizion_gen_circle_contour_xld(
    double row, double col, double radius, double start, double end, int order, double resolution,
    double* out_cols, double* out_rows, int capacity, int* count)
{
    return more_arc(row, col, radius, radius, 0.0, start, end, resolution, order, out_cols, out_rows, capacity, count);
}

/* 橢圓或橢圓弧。Phi 是第一軸角度。 */
int vizion_gen_ellipse_contour_xld(
    double row, double col, double phi, double radius1, double radius2,
    double start, double end, int order, double resolution,
    double* out_cols, double* out_rows, int capacity, int* count)
{
    return more_arc(row, col, radius1, radius2, phi, start, end, resolution, order, out_cols, out_rows, capacity, count);
}

/* 旋轉矩形，五個點閉合。Phi 0 時長邊水平。長度可以是 0，不能是負的。 */
int vizion_gen_rectangle2_contour_xld(
    double row, double col, double phi, double length1, double length2,
    double* out_cols, double* out_rows, int capacity, int* count)
{
    static const int sx[5] = {1, 1, -1, -1, 1};
    static const int sy[5] = {1, -1, -1, 1, 1};
    double cosine;
    double sine;
    int i;
    if (length1 < 0.0 || length2 < 0.0 || !count)
        return -1;
    *count = 5;
    if (!out_cols || !out_rows)
        return 0;
    if (capacity < 5)
        return -1;
    cosine = cos(phi);
    sine = sin(phi);
    for (i = 0; i < 5; i++) {
        double ex = (double)sx[i] * length1;
        double ey = (double)sy[i] * length2;
        out_cols[i] = col + ex * cosine - ey * sine;
        out_rows[i] = row + ex * sine + ey * cosine;
    }
    return 0;
}

/* 沿行進方向右側平移。正距離在右側。 */
static void more_right_offset(const double* cols, const double* rows, int n, double distance, double* out_c, double* out_r)
{
    int i;
    for (i = 0; i < n; i++) {
        double fc;
        double fr;
        double bc;
        double br;
        double dc;
        double dr;
        double norm;
        if (i + 1 < n) {
            fc = cols[i + 1] - cols[i];
            fr = rows[i + 1] - rows[i];
        } else {
            fc = cols[n - 1] - cols[n - 2];
            fr = rows[n - 1] - rows[n - 2];
        }
        if (i > 0) {
            bc = cols[i] - cols[i - 1];
            br = rows[i] - rows[i - 1];
        } else {
            bc = cols[1] - cols[0];
            br = rows[1] - rows[0];
        }
        dc = fc + bc;
        dr = fr + br;
        norm = hypot(dc, dr);
        if (norm < 1e-9)
            norm = 1e-9;
        out_c[i] = cols[i] + distance * (-dr) / norm;
        out_r[i] = rows[i] + distance * dc / norm;
    }
}

/* 先擬合直線，再沿整條線的右側法線平移。擬合方向退化時退回逐點法線。 */
static int more_regression_offset(const double* cols, const double* rows, int n, double distance, double* out_c, double* out_r)
{
    double row_begin;
    double col_begin;
    double row_end;
    double col_end;
    double dc;
    double dr;
    double travel_c;
    double travel_r;
    double length;
    int i;
    if (vizion_fit_line(cols, rows, n, &row_begin, &col_begin, &row_end, &col_end) != 0)
        return -1;
    dc = col_end - col_begin;
    dr = row_end - row_begin;
    travel_c = cols[n - 1] - cols[0];
    travel_r = rows[n - 1] - rows[0];
    if (hypot(travel_c, travel_r) < 1e-9 && n >= 3) {
        travel_c = cols[n / 2] - cols[0];
        travel_r = rows[n / 2] - rows[0];
    }
    if (dc * travel_c + dr * travel_r < 0.0) {
        dc = -dc;
        dr = -dr;
    }
    length = hypot(dc, dr);
    if (length < 1e-9) {
        more_right_offset(cols, rows, n, distance, out_c, out_r);
        return 0;
    }
    dc /= length;
    dr /= length;
    for (i = 0; i < n; i++) {
        out_c[i] = cols[i] + distance * (-dr);
        out_r[i] = rows[i] + distance * dc;
    }
    return 0;
}

/* mode 0 是 contour_normal，1 是 regression_normal。沒有可平移的輪廓回 -2。 */
int vizion_gen_parallel_contour_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int mode, double distance,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out)
{
    more_sink sink;
    int at = 0;
    int chain;
    if (!chain_len || chain_count < 0 || !point_count || !chain_count_out || (mode != 0 && mode != 1))
        return -1;
    more_sink_begin(&sink, out_cols, out_rows, out_chain_len, point_capacity, chain_capacity);
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        double* oc;
        double* orow;
        if (n < 0 || (n > 0 && (!cols || !rows)))
            return -1;
        if (n < 2) {
            at += n;
            continue;
        }
        oc = (double*)malloc((size_t)n * sizeof(double));
        orow = (double*)malloc((size_t)n * sizeof(double));
        if (!oc || !orow) {
            free(oc);
            free(orow);
            return -1;
        }
        if (mode == 1) {
            if (more_regression_offset(cols + at, rows + at, n, distance, oc, orow) != 0) {
                free(oc);
                free(orow);
                return -1;
            }
        } else {
            more_right_offset(cols + at, rows + at, n, distance, oc, orow);
        }
        if (more_sink_add(&sink, oc, orow, n) != 0) {
            free(oc);
            free(orow);
            return -1;
        }
        free(oc);
        free(orow);
        at += n;
    }
    if (sink.chains == 0)
        return -2;
    return more_sink_finish(&sink, point_count, chain_count_out);
}

/* 第 76 批自我檢查：裁切分段、圓弧點數、矩形閉合、平行平移、凸包與平坦邊緣。 */
int vizion_contour_more_selftest(void)
{
    double cols[8] = {0, 5, 10, 15, 20, 0, 0, 0};
    double rows[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int lens[1] = {5};
    double out_c[64];
    double out_r[64];
    int out_len[4];
    int points = 0;
    int chains = 0;
    uint8_t flat[16];
    uint8_t amp[16];
    uint8_t dir[16];
    uint8_t mask[16];
    int i;
    int hull_n = 0;
    if (vizion_clip_contours_xld(cols, rows, lens, 1, -1, 4, 1, 16, out_c, out_r, out_len, 64, 4, &points, &chains) != 0)
        return 1;
    if (chains != 1 || points != 3 || out_c[0] != 5.0 || out_c[2] != 15.0)
        return 2;
    if (vizion_gen_circle_contour_xld(10, 20, 8, 0, 0, 0, 1, out_c, out_r, 64, &points) != 0)
        return 3;
    if (points < 3 || fabs(out_c[0] - 28.0) > 1e-9 || fabs(out_r[0] - 10.0) > 1e-9)
        return 4;
    if (fabs(out_c[points - 1] - out_c[0]) > 1e-9 || fabs(out_r[points - 1] - out_r[0]) > 1e-9)
        return 5;
    if (vizion_gen_rectangle2_contour_xld(10, 20, 0, 4, 2, out_c, out_r, 64, &points) != 0 || points != 5)
        return 6;
    if (out_c[0] != 24.0 || out_r[0] != 12.0 || out_c[4] != out_c[0] || out_r[4] != out_r[0])
        return 7;
    {
        double pc[3] = {0, 10, 20};
        double pr[3] = {0, 0, 0};
        int pl[1] = {3};
        if (vizion_gen_parallel_contour_xld(pc, pr, pl, 1, 0, 2, out_c, out_r, out_len, 64, 4, &points, &chains) != 0)
            return 8;
        if (chains != 1 || fabs(out_r[1] - 2.0) > 1e-9 || fabs(out_c[1] - 10.0) > 1e-9)
            return 9;
    }
    memset(mask, 0, sizeof(mask));
    mask[1 * 4 + 1] = 255;
    mask[1 * 4 + 2] = 255;
    mask[2 * 4 + 1] = 255;
    mask[2 * 4 + 2] = 255;
    if (vizion_get_region_convex(mask, 4, 4, out_c, out_r, 64, &hull_n) != 0 || hull_n != 4)
        return 10;
    memset(flat, 40, sizeof(flat));
    if (vizion_edges_image(flat, 0, 4, 4, 1, 1.0, 0, 10, 30, amp, dir) != 0)
        return 11;
    for (i = 0; i < 16; i++) {
        if (amp[i] != 0)
            return 12;
    }
    memset(mask, 0, sizeof(mask));
    if (vizion_close_edges(mask, flat, 0, 4, 4, 20, amp) != 0)
        return 13;
    for (i = 0; i < 16; i++) {
        if (amp[i] != 0)
            return 14;
    }
    if (vizion_gen_parallel_contour_xld(cols, rows, lens, 0, 0, 1, out_c, out_r, out_len, 64, 4, &points, &chains) != -2)
        return 15;
    return 0;
}
