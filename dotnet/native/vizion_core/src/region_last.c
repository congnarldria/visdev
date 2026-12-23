#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 隨機區域、厚度、直方圖柱、矩形列、漢明刪點與鏈碼。亂數、矩與輪廓走純量。 */

typedef struct vizion_u128 {
    uint64_t high;
    uint64_t low;
} vizion_u128;

typedef struct vizion_pcg {
    vizion_u128 state;
    vizion_u128 inc;
    int has_uint32;
    uint32_t uinteger;
} vizion_pcg;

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

/* 物件行程必須首尾相接，總段數剛好等於打包長度。 */
static int vizion_pack_ok(const int* offsets, const int* counts, int objects, int run_count)
{
    int index;
    int cursor = 0;
    if (objects < 0 || run_count < 0)
        return 0;
    if (objects == 0)
        return run_count == 0;
    if (!offsets || !counts)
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

/* 有限數字才能參與百分比、倍率與座標。 */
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
    else if (frac < -0.5)
        whole -= 1;
    else if (frac == -0.5 && (whole % 2 != 0))
        whole -= 1;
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

static vizion_u128 vizion_add128(vizion_u128 a, vizion_u128 b)
{
    vizion_u128 result;
    result.low = a.low + b.low;
    result.high = a.high + b.high + (result.low < b.low);
    return result;
}

/* 64 位元相乘，高位與低位分開寫回。 */
static void vizion_mul64(uint64_t x, uint64_t y, uint64_t* high, uint64_t* low)
{
    uint64_t x0 = x & 0xffffffffULL;
    uint64_t x1 = x >> 32;
    uint64_t y0 = y & 0xffffffffULL;
    uint64_t y1 = y >> 32;
    uint64_t w0 = x0 * y0;
    uint64_t t = x1 * y0 + (w0 >> 32);
    uint64_t w1 = t & 0xffffffffULL;
    uint64_t w2 = t >> 32;
    w1 += x0 * y1;
    *low = x * y;
    *high = x1 * y1 + w2 + (w1 >> 32);
}

static vizion_u128 vizion_mul128(vizion_u128 a, vizion_u128 b)
{
    vizion_u128 result;
    uint64_t carry = a.high * b.low + a.low * b.high;
    vizion_mul64(a.low, b.low, &result.high, &result.low);
    result.high += carry;
    return result;
}

static uint64_t vizion_rotr64(uint64_t value, unsigned rot)
{
    return (value >> rot) | (value << ((0u - rot) & 63u));
}

/* PCG64 前進一步，乘數與 numpy 相同。 */
static void vizion_pcg_step(vizion_pcg* rng)
{
    vizion_u128 mult;
    mult.high = 2549297995355413924ULL;
    mult.low = 4865540595714422341ULL;
    rng->state = vizion_add128(vizion_mul128(rng->state, mult), rng->inc);
}

/* 用 SeedSequence 產出的兩個 128 位元值初始化 PCG64。 */
static void vizion_pcg_seed(vizion_pcg* rng, vizion_u128 initstate, vizion_u128 initseq)
{
    rng->state.high = 0;
    rng->state.low = 0;
    rng->inc.high = (initseq.high << 1) | (initseq.low >> 63);
    rng->inc.low = (initseq.low << 1) | 1;
    vizion_pcg_step(rng);
    rng->state = vizion_add128(rng->state, initstate);
    vizion_pcg_step(rng);
    rng->has_uint32 = 0;
    rng->uinteger = 0;
}

static uint64_t vizion_pcg_u64(vizion_pcg* rng)
{
    vizion_pcg_step(rng);
    return vizion_rotr64(rng->state.high ^ rng->state.low, (unsigned)(rng->state.high >> 58));
}

/* numpy 的 32 位元輸出先取低半，再取高半。 */
static uint32_t vizion_pcg_u32(vizion_pcg* rng)
{
    uint64_t next;
    if (rng->has_uint32) {
        rng->has_uint32 = 0;
        return rng->uinteger;
    }
    next = vizion_pcg_u64(rng);
    rng->has_uint32 = 1;
    rng->uinteger = (uint32_t)(next >> 32);
    return (uint32_t)(next & 0xffffffffu);
}

static uint32_t vizion_hashmix(uint32_t value, uint32_t* hash_const)
{
    value ^= *hash_const;
    *hash_const *= 0x931e8875u;
    value *= *hash_const;
    value ^= value >> 16;
    return value;
}

static uint32_t vizion_seed_mix(uint32_t x, uint32_t y)
{
    uint32_t result = 0xca01f9ddu * x - 0x4973f715u * y;
    result ^= result >> 16;
    return result;
}

/* 把非負種子拆成低位在前的 32 位元字，再混成 numpy SeedSequence 的池。 */
static void vizion_seed_pool(uint64_t seed, uint32_t pool[4])
{
    uint32_t entropy[2];
    int count = 0;
    uint32_t hash_const = 0x43b0d7e5u;
    int index;
    int src;
    int dst;
    if (seed == 0) {
        entropy[count++] = 0;
    } else {
        uint64_t value = seed;
        while (value > 0 && count < 2) {
            entropy[count++] = (uint32_t)(value & 0xffffffffu);
            value >>= 32;
        }
    }
    for (index = 0; index < 4; index++)
        pool[index] = vizion_hashmix(index < count ? entropy[index] : 0, &hash_const);
    for (src = 0; src < 4; src++) {
        for (dst = 0; dst < 4; dst++) {
            if (src != dst)
                pool[dst] = vizion_seed_mix(pool[dst], vizion_hashmix(pool[src], &hash_const));
        }
    }
}

/* 依小端序把八個 32 位元字收成 PCG64 的四個 64 位元種子。 */
static void vizion_seed_words(const uint32_t pool[4], uint64_t words[4])
{
    uint32_t raw[8];
    uint32_t hash_const = 0x8b51f9ddu;
    int index;
    for (index = 0; index < 8; index++) {
        uint32_t data = pool[index % 4];
        data ^= hash_const;
        hash_const *= 0x58f38dedu;
        data *= hash_const;
        data ^= data >> 16;
        raw[index] = data;
    }
    for (index = 0; index < 4; index++)
        words[index] = (uint64_t)raw[index * 2] | ((uint64_t)raw[index * 2 + 1] << 32);
}

/* numpy random_interval：遮罩拒絕抽樣，上界含在內。 */
static uint64_t vizion_random_interval(vizion_pcg* rng, uint64_t max)
{
    uint64_t mask;
    uint64_t value;
    if (max == 0)
        return 0;
    mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    if (max <= 0xffffffffULL) {
        do {
            value = (uint64_t)vizion_pcg_u32(rng) & mask;
        } while (value > max);
    } else {
        do {
            value = vizion_pcg_u64(rng) & mask;
        } while (value > max);
    }
    return value;
}

/* 依 numpy Generator.permutation 洗牌 0 到 n-1。 */
static int vizion_numpy_permutation(uint64_t seed, int n, int* order)
{
    uint32_t pool[4];
    uint64_t words[4];
    vizion_pcg rng;
    vizion_u128 initstate;
    vizion_u128 initseq;
    int index;
    if (n < 0 || (n > 0 && !order))
        return -1;
    for (index = 0; index < n; index++)
        order[index] = index;
    if (n <= 1)
        return 0;
    vizion_seed_pool(seed, pool);
    vizion_seed_words(pool, words);
    initstate.high = words[0];
    initstate.low = words[1];
    initseq.high = words[2];
    initseq.low = words[3];
    vizion_pcg_seed(&rng, initstate, initseq);
    for (index = n - 1; index >= 1; index--) {
        int other = (int)vizion_random_interval(&rng, (uint64_t)index);
        int tmp = order[index];
        order[index] = order[other];
        order[other] = tmp;
    }
    return 0;
}

/* 用寬、高、百分比決定的種子，依 numpy 排列挑出四捨五入後的像素數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_random(
    int width, int height, double percent,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    int* order = 0;
    int pixels;
    int count;
    int share_seed;
    uint64_t seed;
    int index;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_finite(percent))
        return -1;
    if (percent < 0.0 || percent > 100.0)
        return -1;
    if (capacity < 0)
        return -1;
    pixels = width * height;
    if (vizion_round_even((double)pixels * percent / 100.0, &count) != 0)
        return -1;
    if (count < 0)
        count = 0;
    if (count > pixels)
        count = pixels;
    mask = (uint8_t*)calloc((size_t)pixels, 1);
    if (!mask)
        return -1;
    if (count > 0) {
        if (vizion_round_even(percent * 1000.0, &share_seed) != 0) {
            free(mask);
            return -1;
        }
        seed = (uint64_t)width * 100000ULL + (uint64_t)height * 100ULL + (uint64_t)share_seed;
        order = (int*)malloc((size_t)pixels * sizeof(int));
        if (!order) {
            free(mask);
            return -1;
        }
        if (vizion_numpy_permutation(seed, pixels, order) != 0) {
            free(order);
            free(mask);
            return -1;
        }
        for (index = 0; index < count; index++) {
            int at = order[index];
            if (at >= 0 && at < pixels)
                mask[at] = 255;
        }
        free(order);
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

/* 等效橢圓長軸接近水平時量列跨距，接近垂直時量行跨距。空區域厚度是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_thickness(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* thickness)
{
    double m00 = 0.0;
    double m10 = 0.0;
    double m01 = 0.0;
    double m20 = 0.0;
    double m02 = 0.0;
    double m11 = 0.0;
    int min_row = INT_MAX;
    int max_row = INT_MIN;
    int min_col = INT_MAX;
    int max_col = INT_MIN;
    int index;
    int step;
    double phi;
    double pi = acos(-1.0);
    if (!thickness || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    for (index = 0; index < count; index++) {
        int row = rows[index];
        int start = columns[index];
        int length = lengths[index];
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
        for (step = 0; step < length; step++) {
            double col = (double)(start + step);
            double rr = (double)row;
            /* OpenCV moments 把 255 當權重，門檻與角度都依這個權重。 */
            m00 += 255.0;
            m10 += col * 255.0;
            m01 += rr * 255.0;
            m20 += col * col * 255.0;
            m02 += rr * rr * 255.0;
            m11 += col * rr * 255.0;
            if (row < min_row)
                min_row = row;
            if (row > max_row)
                max_row = row;
            if (start + step < min_col)
                min_col = start + step;
            if (start + step > max_col)
                max_col = start + step;
        }
    }
    if (m00 <= 0.0) {
        *thickness = 0;
        return 0;
    }
    {
        double mu20 = m20 - m10 * m10 / m00;
        double mu02 = m02 - m01 * m01 / m00;
        double mu11 = m11 - m10 * m01 / m00;
        if (mu20 + mu02 < 1e-6)
            phi = 0.0;
        else
            phi = 0.5 * atan2(2.0 * mu11, mu20 - mu02);
    }
    if (fabs(phi) <= pi / 4.0 || fabs(fabs(phi) - pi) <= pi / 4.0)
        *thickness = max_row - min_row + 1;
    else
        *thickness = max_col - min_col + 1;
    return 0;
}

/* 每一格從指定列往下畫成一像素寬的柱，高度是次數乘倍率後四捨五入。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_histo(
    const double* values, int count, double row, double column, double scale,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int* bins = 0;
    int* heights = 0;
    uint8_t* mask = 0;
    int origin_row;
    int origin_col;
    int tallest = 1;
    int width;
    int height;
    int index;
    int code;
    if (!out_width || !out_height || !written || !values || count < 1)
        return -1;
    if (!vizion_finite(row) || !vizion_finite(column) || !vizion_finite(scale) || scale <= 0.0)
        return -1;
    if (capacity < 0)
        return -1;
    if (vizion_round_even(row, &origin_row) != 0 || vizion_round_even(column, &origin_col) != 0)
        return -1;
    if (origin_row < 0 || origin_col < 0)
        return -1;
    bins = (int*)malloc((size_t)count * sizeof(int));
    heights = (int*)malloc((size_t)count * sizeof(int));
    if (!bins || !heights) {
        free(bins);
        free(heights);
        return -1;
    }
    for (index = 0; index < count; index++) {
        if (!vizion_finite(values[index]) || vizion_round_even(values[index], &bins[index]) != 0 || bins[index] < 0) {
            free(bins);
            free(heights);
            return -1;
        }
        if (vizion_round_even((double)bins[index] * scale, &heights[index]) != 0 || heights[index] < 0) {
            free(bins);
            free(heights);
            return -1;
        }
        if (heights[index] > tallest)
            tallest = heights[index];
    }
    if (origin_col > INT_MAX - count || origin_row > INT_MAX - tallest) {
        free(bins);
        free(heights);
        return -1;
    }
    width = origin_col + count;
    height = origin_row + tallest;
    if (!vizion_canvas_ok(width, height)) {
        free(bins);
        free(heights);
        return -1;
    }
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask) {
        free(bins);
        free(heights);
        return -1;
    }
    for (index = 0; index < count; index++) {
        int bar;
        int col = origin_col + index;
        for (bar = 0; bar < heights[index]; bar++)
            mask[(size_t)(origin_row + bar) * (size_t)width + col] = 255;
    }
    *out_width = width;
    *out_height = height;
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    free(bins);
    free(heights);
    return code;
}

/* 從左上角往右排出固定大小的矩形，彼此空一像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_random_rects(
    int wide, int tall, int count,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    long long total;
    int index;
    int cursor = 0;
    if (!out_width || !out_height || !written || !pieces)
        return -1;
    if (wide < 1 || tall < 1 || count < 1 || capacity < 0 || piece_cap < 0)
        return -1;
    total = (long long)count * (long long)wide + (long long)count - 1;
    if (total < 1 || total > INT_MAX)
        return -1;
    if (!vizion_canvas_ok((int)total, tall))
        return -1;
    *out_width = (int)total;
    *out_height = tall;
    *pieces = count;
    if (!out_rows || !out_columns || !out_lengths || !out_offsets || !out_counts) {
        if (tall > INT_MAX / count)
            return -1;
        *written = tall * count;
        return 0;
    }
    if (piece_cap < count || capacity < tall * count)
        return -2;
    for (index = 0; index < count; index++) {
        int row;
        int start = index * (wide + 1);
        out_offsets[index] = cursor;
        out_counts[index] = tall;
        for (row = 0; row < tall; row++) {
            out_rows[cursor] = row;
            out_columns[cursor] = start;
            out_lengths[cursor] = wide;
            cursor++;
        }
    }
    *written = cursor;
    return 0;
}

/* 聯集後依列優先關掉前面 Distance 個前景像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hamming_change(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int distance,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    int area = 0;
    int row;
    int col;
    int dropped = 0;
    int index;
    int code;
    if (!written || !vizion_canvas_ok(width, height) || distance < 0 || capacity < 0)
        return -1;
    if (!vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (objects > 1 && !vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    if (objects < 0)
        return -1;
    mask = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
    if (!mask)
        return -1;
    if (objects <= 1) {
        vizion_fill_mask(mask, width, height, rows, columns, lengths, run_count);
    } else {
        for (index = 0; index < objects; index++) {
            uint8_t* piece = (uint8_t*)calloc((size_t)width * (size_t)height, 1);
            int at;
            if (!piece) {
                free(mask);
                return -1;
            }
            vizion_fill_mask(piece, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
            for (at = 0; at < width * height; at++) {
                if (piece[at])
                    mask[at] = 255;
            }
            free(piece);
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (mask[(size_t)row * (size_t)width + col])
                area++;
        }
    }
    if (distance > area) {
        free(mask);
        return -1;
    }
    for (row = 0; row < height && dropped < distance; row++) {
        for (col = 0; col < width && dropped < distance; col++) {
            size_t at = (size_t)row * (size_t)width + col;
            if (mask[at]) {
                mask[at] = 0;
                dropped++;
            }
        }
    }
    code = vizion_mask_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
    free(mask);
    return code;
}

static const int vizion_chain_dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static const int vizion_chain_dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};

static int vizion_chain_delta(int s, int step)
{
    int dir = s & 7;
    return vizion_chain_dx[dir] + vizion_chain_dy[dir] * step;
}

static int vizion_chain_right(int s, int s_end)
{
    return ((unsigned)(s - 1) < (unsigned)s_end);
}

/* Suzuki 外框追蹤，點序對齊 OpenCV CHAIN_APPROX_NONE。 */
static int vizion_chain_fetch(
    signed char* img, int step, int x, int y,
    int* out_cols, int* out_rows, int* count, int capacity)
{
    signed char* i0 = img + y * step + x;
    signed char* i1;
    signed char* i3;
    signed char* i4 = 0;
    int s_end = 4;
    int s = 4;
    int px = x;
    int py = y;
    int guard = 0;
    int limit = step * 8 + 16;
    do {
        s = (s - 1) & 7;
        i1 = i0 + vizion_chain_delta(s, step);
    } while (*i1 == 0 && s != s_end);
    if (s == s_end) {
        *i0 = (signed char)(2 | -128);
        if (*count >= capacity)
            return -2;
        out_cols[*count] = x - 1;
        out_rows[*count] = y - 1;
        (*count)++;
        return 0;
    }
    i3 = i0;
    for (;;) {
        if (++guard > limit)
            return -1;
        s_end = s;
        if (s > 15)
            s = 15;
        while (s < 15) {
            s++;
            i4 = i3 + vizion_chain_delta(s, step);
            if (*i4 != 0)
                break;
        }
        s &= 7;
        if (vizion_chain_right(s, s_end))
            *i3 = (signed char)(2 | -128);
        else if (*i3 == 1)
            *i3 = 2;
        if (*count >= capacity)
            return -2;
        out_cols[*count] = px - 1;
        out_rows[*count] = py - 1;
        (*count)++;
        px += vizion_chain_dx[s];
        py += vizion_chain_dy[s];
        if (i4 == i0 && i3 == i1)
            break;
        i3 = i4;
        s = (s + 4) & 7;
    }
    return 0;
}

/* 相鄰兩點的位移換成 0 到 7 的鏈碼，0 朝右，之後順時針每 45 度加 1。 */
static int vizion_chain_code(int dcol, int drow, int* code)
{
    if (dcol == 1 && drow == 0)
        *code = 0;
    else if (dcol == 1 && drow == 1)
        *code = 1;
    else if (dcol == 0 && drow == 1)
        *code = 2;
    else if (dcol == -1 && drow == 1)
        *code = 3;
    else if (dcol == -1 && drow == 0)
        *code = 4;
    else if (dcol == -1 && drow == -1)
        *code = 5;
    else if (dcol == 0 && drow == -1)
        *code = 6;
    else if (dcol == 1 && drow == -1)
        *code = 7;
    else
        return -1;
    return 0;
}

/* 取 OpenCV 5 外輪廓清單的第一條，也就是掃描最後找到的那條，再收成鏈碼。 */
VIZION_EXPORT int VIZION_CALL vizion_region_chain(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* start_row, int* start_column, int* chain, int capacity, int* written)
{
    uint8_t* mask = 0;
    signed char* img = 0;
    int* cols_buf = 0;
    int* rows_buf = 0;
    int* best_cols = 0;
    int* best_rows = 0;
    int pad_w;
    int pad_h;
    int step;
    int y;
    int x;
    int prev;
    int p;
    int last_y;
    int last_x;
    int best_n = 0;
    int cap_pts;
    int code = -1;
    int i;
    if (!start_row || !start_column || !written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (capacity < 0)
        return -1;
    pad_w = width + 2;
    pad_h = height + 2;
    if (pad_w > INT_MAX / pad_h)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    img = (signed char*)calloc((size_t)pad_w * (size_t)pad_h, 1);
    cap_pts = width * height * 2 + 8;
    if (cap_pts < 16)
        cap_pts = 16;
    cols_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    rows_buf = (int*)malloc((size_t)cap_pts * sizeof(int));
    best_cols = (int*)malloc((size_t)cap_pts * sizeof(int));
    best_rows = (int*)malloc((size_t)cap_pts * sizeof(int));
    if (!mask || !img || !cols_buf || !rows_buf || !best_cols || !best_rows)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    step = pad_w;
    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            if (mask[(size_t)y * (size_t)width + x])
                img[(y + 1) * step + (x + 1)] = 1;
        }
    }
    last_y = 1;
    last_x = 0;
    for (y = 1; y <= height; y++) {
        prev = 0;
        x = 1;
        while (x <= width) {
            int n = 0;
            int is_hole = 0;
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
            if (is_hole || img[last_y * step + last_x] > 0) {
                prev = p;
                if (prev & ~1)
                    last_x = x, last_y = y;
                x++;
                continue;
            }
            last_y = y;
            last_x = x;
            code = vizion_chain_fetch(img, step, x, y, cols_buf, rows_buf, &n, cap_pts);
            if (code != 0)
                goto done;
            /* OpenCV 5 把後找到的外輪廓放在清單前面。 */
            best_n = n;
            memcpy(best_cols, cols_buf, (size_t)n * sizeof(int));
            memcpy(best_rows, rows_buf, (size_t)n * sizeof(int));
            prev = img[y * step + x];
            x++;
        }
        last_y = y + 1;
        last_x = 0;
    }
    if (best_n <= 0) {
        code = -3;
        goto done;
    }
    *start_row = best_rows[0];
    *start_column = best_cols[0];
    if (best_n < 2) {
        *written = 0;
        code = 0;
        goto done;
    }
    if (!chain) {
        *written = best_n;
        code = 0;
        goto done;
    }
    if (capacity < best_n) {
        code = -2;
        goto done;
    }
    for (i = 0; i < best_n; i++) {
        int next = i + 1 == best_n ? 0 : i + 1;
        int dcol = best_cols[next] - best_cols[i];
        int drow = best_rows[next] - best_rows[i];
        if (vizion_chain_code(dcol, drow, &chain[i]) != 0) {
            code = -4;
            goto done;
        }
    }
    *written = best_n;
    code = 0;
done:
    free(mask);
    free(img);
    free(cols_buf);
    free(rows_buf);
    free(best_cols);
    free(best_rows);
    return code;
}

/* 核對隨機排列、厚度、直方圖柱、矩形列、漢明刪點與鏈碼。 */
VIZION_EXPORT int VIZION_CALL vizion_region_last_selftest(void)
{
    int rows[64];
    int cols[64];
    int lens[64];
    int written = 0;
    int thickness = -1;
    int width = 0;
    int height = 0;
    int start_row = -1;
    int start_col = -1;
    int chain[16];
    int offsets[4];
    int counts[4];
    int pieces = 0;
    double histo[3] = {0.0, 0.0, 4.0};
    int rect_rows[3] = {0, 1, 2};
    int rect_cols[3] = {0, 0, 0};
    int rect_lens[3] = {5, 5, 5};
    int tall_rows[5] = {0, 1, 2, 3, 4};
    int tall_cols[5] = {0, 0, 0, 0, 0};
    int tall_lens[5] = {3, 3, 3, 3, 3};
    int block_rows[4] = {0, 1, 2, 3};
    int block_cols[4] = {0, 0, 0, 0};
    int block_lens[4] = {4, 4, 4, 4};
    int tiny_rows[2] = {0, 1};
    int tiny_cols[2] = {0, 0};
    int tiny_lens[2] = {2, 2};
    int pixel_rows[1] = {1};
    int pixel_cols[1] = {1};
    int pixel_lens[1] = {1};
    int chosen[25] = {71, 8, 31, 81, 65, 15, 96, 41, 20, 46, 29, 23, 82, 84, 38, 16, 90, 73, 88, 99, 86, 91, 4, 10, 76};
    uint8_t expect[100];
    int index;
    int area = 0;
    if (vizion_region_gen_random(10, 10, 25.0, rows, cols, lens, 64, &written) != 0)
        return 1;
    memset(expect, 0, sizeof(expect));
    for (index = 0; index < 25; index++)
        expect[chosen[index]] = 1;
    for (index = 0; index < written; index++) {
        int step;
        area += lens[index];
        for (step = 0; step < lens[index]; step++) {
            int at = rows[index] * 10 + cols[index] + step;
            if (at < 0 || at >= 100 || !expect[at])
                return 2;
            expect[at] = 2;
        }
    }
    if (area != 25)
        return 3;
    for (index = 0; index < 100; index++) {
        if (expect[index] == 1)
            return 4;
    }
    if (vizion_region_gen_random(10, 10, 0.0, rows, cols, lens, 64, &written) != 0 || written != 0)
        return 5;
    if (vizion_region_gen_random(0, 10, 25.0, rows, cols, lens, 64, &written) != -1)
        return 6;
    if (vizion_region_gen_random(10, 10, 101.0, rows, cols, lens, 64, &written) != -1)
        return 7;
    if (vizion_region_thickness(rect_rows, rect_cols, rect_lens, 3, 5, 3, &thickness) != 0 || thickness != 3)
        return 8;
    if (vizion_region_thickness(tall_rows, tall_cols, tall_lens, 5, 3, 5, &thickness) != 0 || thickness != 3)
        return 9;
    if (vizion_region_thickness(0, 0, 0, 0, 4, 4, &thickness) != 0 || thickness != 0)
        return 10;
    if (vizion_region_thickness(pixel_rows, pixel_cols, pixel_lens, 1, 3, 3, &thickness) != 0 || thickness != 1)
        return 11;
    if (vizion_region_gen_histo(histo, 3, 0.0, 0.0, 1.0, &width, &height, rows, cols, lens, 64, &written) != 0)
        return 12;
    area = 0;
    for (index = 0; index < written; index++)
        area += lens[index];
    if (width != 3 || height != 4 || area != 4)
        return 13;
    if (vizion_region_gen_histo(histo, 0, 0.0, 0.0, 1.0, &width, &height, rows, cols, lens, 64, &written) != -1)
        return 14;
    if (vizion_region_gen_random_rects(2, 2, 2, &width, &height, rows, cols, lens, 64, &written, offsets, counts, 4, &pieces) != 0)
        return 15;
    if (width != 5 || height != 2 || pieces != 2 || written != 4 || counts[0] != 2 || cols[2] != 3 || lens[0] != 2)
        return 16;
    if (vizion_region_hamming_change(block_rows, block_cols, block_lens, 4, 0, 0, 1, 4, 4, 3, rows, cols, lens, 64, &written) != 0)
        return 17;
    area = 0;
    for (index = 0; index < written; index++)
        area += lens[index];
    if (area != 13 || rows[0] != 0 || cols[0] != 3 || lens[0] != 1)
        return 18;
    if (vizion_region_hamming_change(block_rows, block_cols, block_lens, 4, 0, 0, 1, 4, 4, 17, rows, cols, lens, 64, &written) != -1)
        return 19;
    if (vizion_region_chain(tiny_rows, tiny_cols, tiny_lens, 2, 4, 4, &start_row, &start_col, chain, 16, &written) != 0)
        return 20;
    if (start_row != 0 || start_col != 0 || written != 4 || chain[0] != 2 || chain[1] != 0 || chain[2] != 6 || chain[3] != 4)
        return 21;
    if (vizion_region_chain(pixel_rows, pixel_cols, pixel_lens, 1, 3, 3, &start_row, &start_col, chain, 16, &written) != 0)
        return 22;
    if (start_row != 1 || start_col != 1 || written != 0)
        return 23;
    if (vizion_region_chain(0, 0, 0, 0, 4, 4, &start_row, &start_col, chain, 16, &written) != -3)
        return 24;
    if (vizion_region_chain(tiny_rows, tiny_cols, tiny_lens, 2, 4, 4, 0, &start_col, chain, 16, &written) != -1)
        return 25;
    return 0;
}
