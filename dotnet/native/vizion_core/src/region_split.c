#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 動態切開、對稱差、鄰居距離、短行程、孔洞。距離與切開走純量，避免捨入和掃描次序漂移。 */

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

static int vizion_mask_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static int vizion_copy_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    int need = 0;
    int code = vizion_mask_runs(mask, width, height, 0, 0, 0, 0, &need);
    if (code != 0)
        return code;
    if (!rows || !columns || !lengths) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    return vizion_mask_runs(mask, width, height, rows, columns, lengths, capacity, written);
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

static int vizion_mask_bounds(const uint8_t* mask, int width, int height, int* row1, int* col1, int* row2, int* col2)
{
    int row;
    int col;
    int found = 0;
    *row1 = height;
    *col1 = width;
    *row2 = -1;
    *col2 = -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (!mask[(size_t)row * (size_t)width + col])
                continue;
            if (row < *row1)
                *row1 = row;
            if (row > *row2)
                *row2 = row;
            if (col < *col1)
                *col1 = col;
            if (col > *col2)
                *col2 = col;
            found = 1;
        }
    }
    return found;
}

/* 和 cv2.distanceTransform(..., DIST_L2, 5) 相同的 5×5 權重。 */
static float vizion_chamfer_take(const float* dist, int width, int height, int row, int column, float value, float step)
{
    float candidate;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return value;
    candidate = dist[(size_t)row * (size_t)width + column] + step;
    return candidate < value ? candidate : value;
}

static void vizion_chamfer_l2_5(float* dist, int width, int height)
{
    const float orthogonal = 1.0f;
    const float diagonal = 1.4f;
    const float knight = 2.1969f;
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            value = vizion_chamfer_take(dist, width, height, row, col - 1, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row, col - 2, value, orthogonal + orthogonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col - 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col + 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row - 1, col - 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row - 1, col + 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row - 2, col - 1, value, knight);
            value = vizion_chamfer_take(dist, width, height, row - 2, col + 1, value, knight);
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            value = vizion_chamfer_take(dist, width, height, row, col + 1, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row, col + 2, value, orthogonal + orthogonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col, value, orthogonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col + 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col - 1, value, diagonal);
            value = vizion_chamfer_take(dist, width, height, row + 1, col + 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row + 1, col - 2, value, knight);
            value = vizion_chamfer_take(dist, width, height, row + 2, col + 1, value, knight);
            value = vizion_chamfer_take(dist, width, height, row + 2, col - 1, value, knight);
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

/* 沿著較長邊，在允許寬度裡找投影最小的位置切開。 */
int vizion_region_partition_dynamic(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double distance, double percent,
    int* out_rows, int* out_columns, int* out_lengths,
    int* out_offsets, int* out_counts,
    int run_capacity, int piece_capacity,
    int* written, int* pieces)
{
    uint8_t* mask = 0;
    uint8_t* piece = 0;
    int* projection = 0;
    int* temp_rows = 0;
    int* temp_cols = 0;
    int* temp_lens = 0;
    int pixels;
    int row1;
    int col1;
    int row2;
    int col2;
    int along_columns;
    int start;
    int end;
    int low;
    int high;
    int cursor;
    int guard;
    int limit;
    int piece_n = 0;
    int run_n = 0;
    int axis;
    int code = -1;
    if (!written || !pieces || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    if (!vizion_finite(distance) || !vizion_finite(percent) || distance < 1.0 || percent < 0.0 || percent > 100.0)
        return -1;
    *written = 0;
    *pieces = 0;
    if (count == 0)
        return 0;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    piece = (uint8_t*)malloc((size_t)pixels);
    projection = (int*)calloc((size_t)(width > height ? width : height), sizeof(int));
    temp_rows = (int*)malloc((size_t)pixels * sizeof(int));
    temp_cols = (int*)malloc((size_t)pixels * sizeof(int));
    temp_lens = (int*)malloc((size_t)pixels * sizeof(int));
    if (!mask || !piece || !projection || !temp_rows || !temp_cols || !temp_lens)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    if (!vizion_mask_bounds(mask, width, height, &row1, &col1, &row2, &col2)) {
        code = 0;
        goto done;
    }
    along_columns = (col2 - col1) >= (row2 - row1);
    start = along_columns ? col1 : row1;
    end = along_columns ? col2 : row2;
    if (along_columns) {
        int col;
        int row;
        for (col = 0; col < width; col++) {
            int sum = 0;
            for (row = 0; row < height; row++) {
                if (mask[(size_t)row * (size_t)width + col])
                    sum++;
            }
            projection[col] = sum;
        }
    } else {
        int row;
        int col;
        for (row = 0; row < height; row++) {
            int sum = 0;
            for (col = 0; col < width; col++) {
                if (mask[(size_t)row * (size_t)width + col])
                    sum++;
            }
            projection[row] = sum;
        }
    }
    low = vizion_round_even_int(distance * (1.0 - percent / 100.0));
    if (low < 1)
        low = 1;
    high = vizion_round_even_int(distance * (1.0 + percent / 100.0));
    if (high < low)
        high = low;
    cursor = start;
    limit = end - start + 2;
    for (guard = 0; guard < limit; guard++) {
        int begin;
        int finish;
        int window_a;
        int window_b;
        int cut;
        int best;
        int need;
        int index;
        if (cursor > end)
            break;
        if (end - cursor + 1 <= high) {
            begin = cursor;
            finish = end;
            cursor = end + 1;
        } else {
            window_a = cursor + low;
            if (window_a > end)
                window_a = end;
            window_b = cursor + high;
            if (window_b > end)
                window_b = end;
            if (window_a > window_b) {
                begin = cursor;
                finish = end;
                cursor = end + 1;
            } else {
                best = projection[window_a];
                cut = window_a;
                for (axis = window_a + 1; axis <= window_b; axis++) {
                    if (projection[axis] < best) {
                        best = projection[axis];
                        cut = axis;
                    }
                }
                if (cut <= cursor) {
                    begin = cursor;
                    finish = end;
                    cursor = end + 1;
                } else {
                    begin = cursor;
                    finish = cut - 1;
                    cursor = cut;
                    if (projection[cut] == 0) {
                        while (cursor <= end && projection[cursor] == 0)
                            cursor++;
                    }
                }
            }
        }
        memset(piece, 0, (size_t)pixels);
        if (along_columns) {
            int row;
            int col;
            for (row = 0; row < height; row++) {
                for (col = begin; col <= finish; col++) {
                    if ((unsigned)col < (unsigned)width)
                        piece[(size_t)row * (size_t)width + col] = mask[(size_t)row * (size_t)width + col];
                }
            }
        } else {
            int row;
            for (row = begin; row <= finish; row++) {
                if ((unsigned)row < (unsigned)height)
                    memcpy(piece + (size_t)row * (size_t)width, mask + (size_t)row * (size_t)width, (size_t)width);
            }
        }
        if (vizion_mask_runs(piece, width, height, temp_rows, temp_cols, temp_lens, pixels, &need) != 0)
            goto done;
        if (need <= 0)
            continue;
        if (out_rows && out_columns && out_lengths && out_offsets && out_counts) {
            if (piece_n >= piece_capacity || run_n > run_capacity - need) {
                code = -2;
                goto done;
            }
            out_offsets[piece_n] = run_n;
            out_counts[piece_n] = need;
            for (index = 0; index < need; index++) {
                out_rows[run_n + index] = temp_rows[index];
                out_columns[run_n + index] = temp_cols[index];
                out_lengths[run_n + index] = temp_lens[index];
            }
        }
        piece_n++;
        if (run_n > INT_MAX - need) {
            code = -1;
            goto done;
        }
        run_n += need;
        if (cursor > end)
            break;
    }
    if ((!out_rows || !out_columns || !out_lengths || !out_offsets || !out_counts) && (out_rows || out_columns || out_lengths || out_offsets || out_counts))
        return -1;
    *written = run_n;
    *pieces = piece_n;
    code = 0;
done:
    free(mask);
    free(piece);
    free(projection);
    free(temp_rows);
    free(temp_cols);
    free(temp_lens);
    return code;
}

/* 聯集後做互斥或，留下只屬於其中一邊的像素。 */
int vizion_region_symm_difference(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    uint8_t* out = 0;
    int pixels;
    int index;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height)
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    out = (uint8_t*)malloc((size_t)pixels);
    if (!left || !right || !out)
        goto done;
    vizion_fill_mask(left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(right, width, height, rows2, columns2, lengths2, count2);
    for (index = 0; index < pixels; index++)
        out[index] = ((left[index] != 0) ^ (right[index] != 0)) ? 255 : 0;
    code = vizion_copy_runs(out, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(left);
    free(right);
    free(out);
    return code;
}

/* 用 5×5 歐氏距離看兩個物件是否近到 MaxDistance。 */
int vizion_region_near(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, double max_distance, int* near)
{
    uint8_t* left = 0;
    uint8_t* right = 0;
    float* dist = 0;
    int pixels;
    int index;
    int seeds = 0;
    float best = 1.0e12f;
    int code = -1;
    if (!near || !vizion_canvas_ok(width, height) || !vizion_finite(max_distance) || max_distance < 0.0
        || !vizion_runs_ok(rows1, columns1, lengths1, count1)
        || !vizion_runs_ok(rows2, columns2, lengths2, count2))
        return -1;
    *near = 0;
    if (count1 == 0 || count2 == 0)
        return 0;
    pixels = width * height;
    left = (uint8_t*)malloc((size_t)pixels);
    right = (uint8_t*)malloc((size_t)pixels);
    dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!left || !right || !dist)
        goto done;
    vizion_fill_mask(left, width, height, rows1, columns1, lengths1, count1);
    vizion_fill_mask(right, width, height, rows2, columns2, lengths2, count2);
    if (vizion_mask_area(left, pixels) == 0 || vizion_mask_area(right, pixels) == 0) {
        code = 0;
        goto done;
    }
    for (index = 0; index < pixels; index++) {
        if (left[index]) {
            dist[index] = 0.0f;
            seeds++;
        } else {
            dist[index] = 1.0e6f;
        }
    }
    if (seeds == 0) {
        code = 0;
        goto done;
    }
    vizion_chamfer_l2_5(dist, width, height);
    for (index = 0; index < pixels; index++) {
        if (right[index] && dist[index] < best)
            best = dist[index];
    }
    *near = ((double)best <= max_distance + 1.0e-6) ? 1 : 0;
    code = 0;
done:
    free(left);
    free(right);
    free(dist);
    return code;
}

/* 每一列長度小於或等於上限的水平行程整段拿掉。 */
int vizion_region_eliminate_runs(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int elim_shorter,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mask = 0;
    uint8_t* out = 0;
    int pixels;
    int row;
    int col;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height) || elim_shorter < 0
        || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    out = (uint8_t*)malloc((size_t)pixels);
    if (!mask || !out)
        goto done;
    vizion_fill_mask(mask, width, height, rows, columns, lengths, count);
    memset(out, 0, (size_t)pixels);
    for (row = 0; row < height; row++) {
        col = 0;
        while (col < width) {
            int begin;
            int length;
            while (col < width && !mask[(size_t)row * (size_t)width + col])
                col++;
            begin = col;
            while (col < width && mask[(size_t)row * (size_t)width + col])
                col++;
            length = col - begin;
            if (length > elim_shorter) {
                int step;
                for (step = 0; step < length; step++)
                    out[(size_t)row * (size_t)width + begin + step] = 255;
            }
        }
    }
    code = vizion_copy_runs(out, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(mask);
    free(out);
    return code;
}

static int vizion_flood_exterior(uint8_t* mark, int width, int height)
{
    int* stack = 0;
    int pixels = width * height;
    int top = 0;
    int row;
    int col;
    int code = -1;
    stack = (int*)malloc((size_t)pixels * sizeof(int));
    if (!stack)
        return -1;
    for (col = 0; col < width; col++) {
        if (mark[col] == 0) {
            mark[col] = 128;
            stack[top++] = col;
        }
        if (height > 1 && mark[(size_t)(height - 1) * (size_t)width + col] == 0) {
            mark[(size_t)(height - 1) * (size_t)width + col] = 128;
            stack[top++] = (height - 1) * width + col;
        }
    }
    for (row = 1; row < height - 1; row++) {
        if (mark[(size_t)row * (size_t)width] == 0) {
            mark[(size_t)row * (size_t)width] = 128;
            stack[top++] = row * width;
        }
        if (width > 1 && mark[(size_t)row * (size_t)width + (width - 1)] == 0) {
            mark[(size_t)row * (size_t)width + (width - 1)] = 128;
            stack[top++] = row * width + (width - 1);
        }
    }
    while (top > 0) {
        int at = stack[--top];
        int r = at / width;
        int c = at - r * width;
        int n;
        const int dr[4] = {-1, 1, 0, 0};
        const int dc[4] = {0, 0, -1, 1};
        for (n = 0; n < 4; n++) {
            int rr = r + dr[n];
            int cc = c + dc[n];
            int next;
            if ((unsigned)rr >= (unsigned)height || (unsigned)cc >= (unsigned)width)
                continue;
            next = rr * width + cc;
            if (mark[next] != 0)
                continue;
            mark[next] = 128;
            if (top >= pixels) {
                free(stack);
                return -1;
            }
            stack[top++] = next;
        }
    }
    code = 0;
    free(stack);
    return code;
}

/* 四連通從邊緣灌水，沒被灌到的背景就是孔。碰到影像邊緣的缺口不算。 */
int vizion_region_holes(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    uint8_t* mark = 0;
    int pixels;
    int index;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, count))
        return -1;
    pixels = width * height;
    mark = (uint8_t*)malloc((size_t)pixels);
    if (!mark)
        return -1;
    vizion_fill_mask(mark, width, height, rows, columns, lengths, count);
    if (vizion_flood_exterior(mark, width, height) != 0)
        goto done;
    for (index = 0; index < pixels; index++)
        mark[index] = mark[index] == 0 ? 255 : 0;
    code = vizion_copy_runs(mark, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(mark);
    return code;
}

int vizion_region_split_selftest(void)
{
    int rows[4] = {5, 6, 7, 8};
    int cols[4] = {2, 2, 2, 2};
    int lens[4] = {16, 16, 16, 16};
    int out_rows[256];
    int out_cols[256];
    int out_lens[256];
    int offsets[16];
    int counts[16];
    int written;
    int pieces;
    int near;
    int i;
    uint8_t gap_mask[20 * 40];
    int gap_r[80];
    int gap_c[80];
    int gap_l[80];
    int gap_n = 0;
    /* 有缺口的橫條：切開後應停在空隙兩側。 */
    memset(gap_mask, 0, sizeof(gap_mask));
    for (i = 5; i <= 8; i++) {
        int col;
        for (col = 2; col <= 37; col++) {
            if (col < 18 || col > 20)
                gap_mask[i * 40 + col] = 255;
        }
    }
    for (i = 0; i < 20; i++) {
        int col = 0;
        while (col < 40) {
            int begin;
            while (col < 40 && !gap_mask[i * 40 + col])
                col++;
            begin = col;
            while (col < 40 && gap_mask[i * 40 + col])
                col++;
            if (col > begin) {
                gap_r[gap_n] = i;
                gap_c[gap_n] = begin;
                gap_l[gap_n] = col - begin;
                gap_n++;
            }
        }
    }
    if (vizion_region_partition_dynamic(gap_r, gap_c, gap_l, gap_n, 40, 20, 12.0, 40.0,
            out_rows, out_cols, out_lens, offsets, counts, 256, 16, &written, &pieces) != 0
        || pieces != 2)
        return 1;
    if (out_cols[offsets[0]] != 2 || out_cols[offsets[1]] != 21)
        return 2;
    if (vizion_region_partition_dynamic(0, 0, 0, 0, 8, 8, 5.0, 20.0,
            out_rows, out_cols, out_lens, offsets, counts, 256, 16, &written, &pieces) != 0
        || pieces != 0 || written != 0)
        return 3;
    if (vizion_region_partition_dynamic(rows, cols, lens, 4, 40, 20, 0.5, 20.0,
            0, 0, 0, 0, 0, 0, 0, &written, &pieces) == 0)
        return 4;
    {
        int sq_rows[11];
        int sq_cols[11];
        int sq_lens[11];
        int k;
        for (k = 0; k < 11; k++) {
            sq_rows[k] = 2 + k;
            sq_cols[k] = 2;
            sq_lens[k] = 11;
        }
        if (vizion_region_partition_dynamic(sq_rows, sq_cols, sq_lens, 11, 40, 20, 5.0, 20.0,
                out_rows, out_cols, out_lens, offsets, counts, 256, 16, &written, &pieces) != 0
            || pieces != 3)
            return 5;
        if (out_cols[offsets[0]] != 2 || out_cols[offsets[1]] != 6 || out_cols[offsets[2]] != 10)
            return 6;
    }
    {
        int left_r[3] = {1, 2, 3};
        int left_c[3] = {1, 1, 1};
        int left_l[3] = {3, 3, 3};
        int right_r[3] = {1, 2, 3};
        int right_c[3] = {2, 2, 2};
        int right_l[3] = {3, 3, 3};
        if (vizion_region_symm_difference(left_r, left_c, left_l, 3, right_r, right_c, right_l, 3,
                6, 6, out_rows, out_cols, out_lens, 256, &written) != 0)
            return 7;
        if (written != 6)
            return 8;
        if (vizion_region_symm_difference(left_r, left_c, left_l, 3, left_r, left_c, left_l, 3,
                6, 6, out_rows, out_cols, out_lens, 256, &written) != 0
            || written != 0)
            return 9;
    }
    {
        int a_r[3] = {2, 3, 4};
        int a_c[3] = {2, 2, 2};
        int a_l[3] = {3, 3, 3};
        int b_r[3] = {2, 3, 4};
        int b_c[3] = {6, 6, 6};
        int b_l[3] = {2, 2, 2};
        int d_r[1] = {5};
        int d_c[1] = {5};
        int d_l[1] = {1};
        if (vizion_region_near(a_r, a_c, a_l, 3, b_r, b_c, b_l, 3, 9, 9, 1.0, &near) != 0 || near != 0)
            return 10;
        if (vizion_region_near(a_r, a_c, a_l, 3, b_r, b_c, b_l, 3, 9, 9, 2.0, &near) != 0 || near != 1)
            return 11;
        if (vizion_region_near(a_r, a_c, a_l, 3, d_r, d_c, d_l, 1, 9, 9, 1.3, &near) != 0 || near != 0)
            return 12;
        if (vizion_region_near(a_r, a_c, a_l, 3, d_r, d_c, d_l, 1, 9, 9, 1.4, &near) != 0 || near != 1)
            return 13;
        if (vizion_region_near(a_r, a_c, a_l, 3, 0, 0, 0, 0, 9, 9, 5.0, &near) != 0 || near != 0)
            return 14;
        if (vizion_region_near(a_r, a_c, a_l, 3, b_r, b_c, b_l, 3, 9, 9, -1.0, &near) == 0)
            return 15;
    }
    {
        int run_r[4] = {1, 2, 3, 4};
        int run_c[4] = {1, 2, 0, 3};
        int run_l[4] = {7, 2, 1, 6};
        if (vizion_region_eliminate_runs(run_r, run_c, run_l, 4, 10, 6, 2, out_rows, out_cols, out_lens, 256, &written) != 0)
            return 16;
        if (written != 2 || out_rows[0] != 1 || out_lens[0] != 7 || out_rows[1] != 4 || out_lens[1] != 6)
            return 17;
        if (vizion_region_eliminate_runs(run_r, run_c, run_l, 4, 10, 6, -1, out_rows, out_cols, out_lens, 256, &written) == 0)
            return 18;
        if (vizion_region_eliminate_runs(0, 0, 0, 0, 10, 6, 2, out_rows, out_cols, out_lens, 256, &written) != 0 || written != 0)
            return 19;
    }
    {
        uint8_t ring[11 * 11];
        int ring_r[32];
        int ring_c[32];
        int ring_l[32];
        int ring_n = 0;
        int row;
        int col;
        memset(ring, 0, sizeof(ring));
        for (row = 2; row <= 8; row++) {
            for (col = 2; col <= 8; col++)
                ring[row * 11 + col] = 255;
        }
        for (row = 4; row <= 6; row++) {
            for (col = 4; col <= 6; col++)
                ring[row * 11 + col] = 0;
        }
        ring[3 * 11 + 3] = 0;
        for (row = 0; row < 11; row++) {
            col = 0;
            while (col < 11) {
                int begin;
                while (col < 11 && !ring[row * 11 + col])
                    col++;
                begin = col;
                while (col < 11 && ring[row * 11 + col])
                    col++;
                if (col > begin) {
                    ring_r[ring_n] = row;
                    ring_c[ring_n] = begin;
                    ring_l[ring_n] = col - begin;
                    ring_n++;
                }
            }
        }
        if (vizion_region_holes(ring_r, ring_c, ring_l, ring_n, 11, 11, out_rows, out_cols, out_lens, 256, &written) != 0)
            return 20;
        {
            int area = 0;
            for (i = 0; i < written; i++)
                area += out_lens[i];
            if (area != 10)
                return 21;
        }
        {
            uint8_t edge[8 * 8];
            int edge_r[16];
            int edge_c[16];
            int edge_l[16];
            int edge_n = 0;
            memset(edge, 0, sizeof(edge));
            for (row = 0; row < 5; row++) {
                for (col = 0; col < 5; col++)
                    edge[row * 8 + col] = 255;
            }
            edge[0 * 8 + 2] = 0;
            edge[0 * 8 + 3] = 0;
            edge[1 * 8 + 2] = 0;
            edge[1 * 8 + 3] = 0;
            for (row = 0; row < 8; row++) {
                col = 0;
                while (col < 8) {
                    int begin;
                    while (col < 8 && !edge[row * 8 + col])
                        col++;
                    begin = col;
                    while (col < 8 && edge[row * 8 + col])
                        col++;
                    if (col > begin) {
                        edge_r[edge_n] = row;
                        edge_c[edge_n] = begin;
                        edge_l[edge_n] = col - begin;
                        edge_n++;
                    }
                }
            }
            if (vizion_region_holes(edge_r, edge_c, edge_l, edge_n, 8, 8, out_rows, out_cols, out_lens, 256, &written) != 0
                || written != 0)
                return 22;
        }
    }
    return 0;
}
