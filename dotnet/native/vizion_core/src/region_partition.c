#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 最近物件地盤。距離與掃描走純量，避免浮點次序漂移。 */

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

static int vizion_metric_ok(int metric)
{
    return metric >= 0 && metric <= 2;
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

static int vizion_copy_runs(const uint8_t* mask, int width, int height, int* rows, int* columns, int* lengths, int capacity, int* written)
{
    int need = 0;
    int code = vizion_threshold_runs(mask, width, height, 1, 255, 0, 0, 0, 0, &need);
    if (code != 0)
        return code;
    if (!rows || !columns || !lengths) {
        *written = need;
        return 0;
    }
    if (capacity < need)
        return -2;
    return vizion_threshold_runs(mask, width, height, 1, 255, rows, columns, lengths, capacity, written);
}

static void vizion_dt_city(float* dist, int width, int height)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col > 0 && dist[(size_t)row * (size_t)width + col - 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col - 1] + 1.0f;
            if (row > 0 && dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f < value)
                value = dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f;
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col + 1 < width && dist[(size_t)row * (size_t)width + col + 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col + 1] + 1.0f;
            if (row + 1 < height && dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f < value)
                value = dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f;
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

static void vizion_dt_chess(float* dist, int width, int height)
{
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col > 0 && dist[(size_t)row * (size_t)width + col - 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col - 1] + 1.0f;
            if (row > 0) {
                if (dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f < value)
                    value = dist[(size_t)(row - 1) * (size_t)width + col] + 1.0f;
                if (col > 0 && dist[(size_t)(row - 1) * (size_t)width + col - 1] + 1.0f < value)
                    value = dist[(size_t)(row - 1) * (size_t)width + col - 1] + 1.0f;
                if (col + 1 < width && dist[(size_t)(row - 1) * (size_t)width + col + 1] + 1.0f < value)
                    value = dist[(size_t)(row - 1) * (size_t)width + col + 1] + 1.0f;
            }
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[(size_t)row * (size_t)width + col];
            if (col + 1 < width && dist[(size_t)row * (size_t)width + col + 1] + 1.0f < value)
                value = dist[(size_t)row * (size_t)width + col + 1] + 1.0f;
            if (row + 1 < height) {
                if (dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f < value)
                    value = dist[(size_t)(row + 1) * (size_t)width + col] + 1.0f;
                if (col + 1 < width && dist[(size_t)(row + 1) * (size_t)width + col + 1] + 1.0f < value)
                    value = dist[(size_t)(row + 1) * (size_t)width + col + 1] + 1.0f;
                if (col > 0 && dist[(size_t)(row + 1) * (size_t)width + col - 1] + 1.0f < value)
                    value = dist[(size_t)(row + 1) * (size_t)width + col - 1] + 1.0f;
            }
            dist[(size_t)row * (size_t)width + col] = value;
        }
    }
}

static float vizion_chamfer_take(const float* dist, int width, int height, int row, int column, float value, float step)
{
    float candidate;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return value;
    candidate = dist[(size_t)row * (size_t)width + column] + step;
    return candidate < value ? candidate : value;
}

/* 和 cv2.distanceTransform(..., DIST_L2, 5) 相同的 5×5 權重。 */
static void vizion_dt_euclid5(float* dist, int width, int height)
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

static void vizion_run_dt(float* dist, int width, int height, int metric)
{
    if (metric == 0)
        vizion_dt_chess(dist, width, height);
    else if (metric == 1)
        vizion_dt_city(dist, width, height);
    else
        vizion_dt_euclid5(dist, width, height);
}

static void vizion_toward(const uint8_t* other, int width, int height, int metric, float* dist)
{
    int pixels = width * height;
    int index;
    for (index = 0; index < pixels; index++)
        dist[index] = other[index] ? 0.0f : FLT_MAX;
    vizion_run_dt(dist, width, height, metric);
}


static int vizion_pack_ok(const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects)
{
    int index;
    if (objects < 1 || run_count < 0 || !offsets || !counts)
        return 0;
    if (!vizion_runs_ok(rows, columns, lengths, run_count))
        return 0;
    for (index = 0; index < objects; index++) {
        if (offsets[index] < 0 || counts[index] < 1)
            return 0;
        if (offsets[index] > run_count - counts[index])
            return 0;
    }
    return 1;
}

static int vizion_fill_object(uint8_t* mask, int width, int height,
    const int* rows, const int* columns, const int* lengths,
    const int* offsets, const int* counts, int object)
{
    vizion_fill_mask(mask, width, height, rows + offsets[object], columns + offsets[object], lengths + offsets[object], counts[object]);
    return vizion_mask_area(mask, width * height) > 0;
}

static int vizion_partition_maps(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    const int* domain_rows, const int* domain_columns, const int* domain_lengths, int domain_count,
    int* owner, float* best, uint8_t* ties)
{
    uint8_t* mask = 0;
    uint8_t* allowed = 0;
    float* dist = 0;
    float* local_best = 0;
    int pixels;
    int index;
    int object;
    int code = -1;
    if (!owner || !vizion_canvas_ok(width, height) || !vizion_metric_ok(metric)
        || !vizion_pack_ok(rows, columns, lengths, run_count, offsets, counts, objects))
        return -1;
    if (domain_count >= 0 && !vizion_runs_ok(domain_rows, domain_columns, domain_lengths, domain_count))
        return -1;
    pixels = width * height;
    mask = (uint8_t*)malloc((size_t)pixels);
    dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!best)
        local_best = (float*)malloc((size_t)pixels * sizeof(float));
    if (!mask || !dist || (!best && !local_best))
        goto done;
    if (!best)
        best = local_best;
    if (domain_count >= 0) {
        allowed = (uint8_t*)malloc((size_t)pixels);
        if (!allowed)
            goto done;
        vizion_fill_mask(allowed, width, height, domain_rows, domain_columns, domain_lengths, domain_count);
        if (vizion_mask_area(allowed, pixels) == 0)
            goto done;
    }
    for (index = 0; index < pixels; index++) {
        owner[index] = -1;
        best[index] = FLT_MAX;
        if (ties)
            ties[index] = 0;
    }
    for (object = 0; object < objects; object++) {
        if (!vizion_fill_object(mask, width, height, rows, columns, lengths, offsets, counts, object))
            goto done;
        vizion_toward(mask, width, height, metric, dist);
        for (index = 0; index < pixels; index++) {
            if (allowed && !allowed[index])
                continue;
            if (dist[index] < best[index]) {
                best[index] = dist[index];
                owner[index] = object;
            }
        }
    }
    if (ties) {
        int* hits = (int*)calloc((size_t)pixels, sizeof(int));
        if (!hits)
            goto done;
        for (object = 0; object < objects; object++) {
            if (!vizion_fill_object(mask, width, height, rows, columns, lengths, offsets, counts, object)) {
                free(hits);
                goto done;
            }
            vizion_toward(mask, width, height, metric, dist);
            for (index = 0; index < pixels; index++) {
                if (allowed && !allowed[index])
                    continue;
                if (fabs((double)dist[index] - (double)best[index]) <= 1.0e-6)
                    hits[index]++;
            }
        }
        for (index = 0; index < pixels; index++)
            ties[index] = hits[index] >= 2 ? 255 : 0;
        free(hits);
    }
    code = 0;
done:
    free(mask);
    free(dist);
    free(allowed);
    free(local_best);
    return code;
}

static void vizion_border_mask(const int* owner, int width, int height, uint8_t* mark)
{
    int row;
    int col;
    int pixels = width * height;
    memset(mark, 0, (size_t)pixels);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int here = owner[row * width + col];
            if (here < 0)
                continue;
            if (col + 1 < width) {
                int right = owner[row * width + col + 1];
                if (right >= 0 && right != here) {
                    mark[row * width + col] = 255;
                    mark[row * width + col + 1] = 255;
                }
            }
            if (row + 1 < height) {
                int down = owner[(row + 1) * width + col];
                if (down >= 0 && down != here) {
                    mark[row * width + col] = 255;
                    mark[(row + 1) * width + col] = 255;
                }
            }
        }
    }
}

/* 每個像素分給最近的物件。距離相同時算排前面的物件。範圍外是 -1。 */
int vizion_partition_owner(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    const int* domain_rows, const int* domain_columns, const int* domain_lengths, int domain_count,
    int* owner)
{
    return vizion_partition_maps(rows, columns, lengths, run_count, offsets, counts, objects,
        width, height, metric, domain_rows, domain_columns, domain_lengths, domain_count, owner, 0, 0);
}

/* 每個物件分到的像素數。沒分到是 0。 */
int vizion_partition_area(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, double* areas)
{
    int* owner = 0;
    int pixels;
    int index;
    int object;
    if (!areas || !vizion_canvas_ok(width, height))
        return -1;
    pixels = width * height;
    owner = (int*)malloc((size_t)pixels * sizeof(int));
    if (!owner)
        return -1;
    if (vizion_partition_owner(rows, columns, lengths, run_count, offsets, counts, objects,
            width, height, metric, 0, 0, 0, -1, owner) != 0) {
        free(owner);
        return -1;
    }
    for (object = 0; object < objects; object++)
        areas[object] = 0.0;
    for (index = 0; index < pixels; index++) {
        if (owner[index] >= 0 && owner[index] < objects)
            areas[owner[index]] += 1.0;
    }
    free(owner);
    return 0;
}

/* 把地盤畫成標籤影像。1 是第一個物件。超過 255 個物件會失敗。 */
int vizion_partition_label(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, uint8_t* labels)
{
    int* owner = 0;
    int pixels;
    int index;
    if (!labels || objects > 255 || !vizion_canvas_ok(width, height))
        return -1;
    pixels = width * height;
    owner = (int*)malloc((size_t)pixels * sizeof(int));
    if (!owner)
        return -1;
    if (vizion_partition_owner(rows, columns, lengths, run_count, offsets, counts, objects,
            width, height, metric, 0, 0, 0, -1, owner) != 0) {
        free(owner);
        return -1;
    }
    for (index = 0; index < pixels; index++)
        labels[index] = owner[index] >= 0 ? (uint8_t)(owner[index] + 1) : 0;
    free(owner);
    return 0;
}

/* 這個點分給第幾個物件。編號從 1 開始。 */
int vizion_owner_index(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, int row, int column, int* index)
{
    int* owner = 0;
    int pixels;
    if (!index || !vizion_canvas_ok(width, height))
        return -1;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return -1;
    pixels = width * height;
    owner = (int*)malloc((size_t)pixels * sizeof(int));
    if (!owner)
        return -1;
    if (vizion_partition_owner(rows, columns, lengths, run_count, offsets, counts, objects,
            width, height, metric, 0, 0, 0, -1, owner) != 0) {
        free(owner);
        return -1;
    }
    *index = owner[row * width + column] + 1;
    free(owner);
    return 0;
}

/* 留下指定物件的地盤。沒分到時行程數是 0。 */
int vizion_partition_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    const int* domain_rows, const int* domain_columns, const int* domain_lengths, int domain_count,
    int object,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int* owner = 0;
    uint8_t* mask = 0;
    int pixels;
    int index;
    int code = -1;
    if (!written || object < 0 || object >= objects || !vizion_canvas_ok(width, height))
        return -1;
    pixels = width * height;
    owner = (int*)malloc((size_t)pixels * sizeof(int));
    mask = (uint8_t*)malloc((size_t)pixels);
    if (!owner || !mask)
        goto done;
    if (vizion_partition_owner(rows, columns, lengths, run_count, offsets, counts, objects,
            width, height, metric, domain_rows, domain_columns, domain_lengths, domain_count, owner) != 0)
        goto done;
    for (index = 0; index < pixels; index++)
        mask[index] = owner[index] == object ? 255 : 0;
    code = vizion_copy_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(owner);
    free(mask);
    return code;
}

/* 留下指定物件地盤交界的那一層像素。 */
int vizion_partition_border_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, int object,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int* owner = 0;
    uint8_t* mark = 0;
    uint8_t* mask = 0;
    int pixels;
    int index;
    int code = -1;
    if (!written || object < 0 || object >= objects || !vizion_canvas_ok(width, height))
        return -1;
    pixels = width * height;
    owner = (int*)malloc((size_t)pixels * sizeof(int));
    mark = (uint8_t*)malloc((size_t)pixels);
    mask = (uint8_t*)malloc((size_t)pixels);
    if (!owner || !mark || !mask)
        goto done;
    if (vizion_partition_owner(rows, columns, lengths, run_count, offsets, counts, objects,
            width, height, metric, 0, 0, 0, -1, owner) != 0)
        goto done;
    vizion_border_mask(owner, width, height, mark);
    for (index = 0; index < pixels; index++)
        mask[index] = (mark[index] && owner[index] == object) ? 255 : 0;
    code = vizion_copy_runs(mask, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(owner);
    free(mark);
    free(mask);
    return code;
}

/* 留下兩個以上物件一樣近的像素。 */
int vizion_tie_region(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written)
{
    int* owner = 0;
    float* best = 0;
    uint8_t* ties = 0;
    int pixels;
    int code = -1;
    if (!written || !vizion_canvas_ok(width, height))
        return -1;
    pixels = width * height;
    owner = (int*)malloc((size_t)pixels * sizeof(int));
    best = (float*)malloc((size_t)pixels * sizeof(float));
    ties = (uint8_t*)malloc((size_t)pixels);
    if (!owner || !best || !ties)
        goto done;
    if (vizion_partition_maps(rows, columns, lengths, run_count, offsets, counts, objects,
            width, height, metric, 0, 0, 0, -1, owner, best, ties) != 0)
        goto done;
    code = vizion_copy_runs(ties, width, height, out_rows, out_columns, out_lengths, capacity, written);
done:
    free(owner);
    free(best);
    free(ties);
    return code;
}

/* 自測地盤面積、歸屬、交界與平手。 */
int vizion_region_partition_selftest(void)
{
    int left_rows[10] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    int left_cols[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int left_lens[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
    int right_cols[10] = {30, 30, 30, 30, 30, 30, 30, 30, 30, 30};
    int rows[20];
    int cols[20];
    int lens[20];
    int offsets[2] = {0, 10};
    int counts[2] = {10, 10};
    int strip_rows[60];
    int strip_cols[60];
    int strip_lens[60];
    int owner[80 * 60];
    double areas[2];
    uint8_t labels[80 * 60];
    int index;
    int written;
    int out_rows[80];
    int out_cols[80];
    int out_lens[80];
    int same_offsets[2] = {0, 10};
    int same_counts[2] = {10, 10};
    int same_rows[20];
    int same_cols[20];
    int same_lens[20];
    int i;
    for (i = 0; i < 10; i++) {
        rows[i] = left_rows[i];
        cols[i] = left_cols[i];
        lens[i] = left_lens[i];
        rows[10 + i] = left_rows[i];
        cols[10 + i] = right_cols[i];
        lens[10 + i] = left_lens[i];
        same_rows[i] = i;
        same_cols[i] = 0;
        same_lens[i] = 10;
        same_rows[10 + i] = i;
        same_cols[10 + i] = 0;
        same_lens[10 + i] = 10;
    }
    for (i = 0; i < 60; i++) {
        strip_rows[i] = i;
        strip_cols[i] = 20;
        strip_lens[i] = 10;
    }
    if (vizion_partition_area(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, areas) != 0 || areas[0] != 1500.0 || areas[1] != 3300.0)
        return 1;
    if (vizion_partition_owner(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 0, 0, 0, -1, owner) != 0)
        return 2;
    if (owner[14 * 80 + 24] != 0 || owner[14 * 80 + 25] != 1 || owner[0] != 0 || owner[59 * 80 + 79] != 1)
        return 3;
    if (vizion_owner_index(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 14, 24, &index) != 0 || index != 1)
        return 4;
    if (vizion_owner_index(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 14, 25, &index) != 0 || index != 2)
        return 5;
    if (vizion_partition_label(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, labels) != 0 || labels[14 * 80 + 24] != 1 || labels[14 * 80 + 25] != 2)
        return 6;
    if (vizion_partition_piece(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 0, 0, 0, -1, 0, out_rows, out_cols, out_lens, 80, &written) != 0 || written != 60)
        return 7;
    if (vizion_partition_border_piece(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 0, out_rows, out_cols, out_lens, 80, &written) != 0 || written != 60)
        return 8;
    if (out_cols[0] != 24 || out_lens[0] != 1)
        return 9;
    if (vizion_partition_owner(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, strip_rows, strip_cols, strip_lens, 60, owner) != 0)
        return 10;
    if (owner[14 * 80 + 14] != -1 || owner[14 * 80 + 22] != 0 || owner[14 * 80 + 27] != 1)
        return 11;
    if (vizion_partition_area(same_rows, same_cols, same_lens, 20, same_offsets, same_counts, 2, 20, 10, 1, areas) != 0 || areas[0] != 200.0 || areas[1] != 0.0)
        return 12;
    if (vizion_partition_piece(same_rows, same_cols, same_lens, 20, same_offsets, same_counts, 2, 20, 10, 1, 0, 0, 0, -1, 1, out_rows, out_cols, out_lens, 80, &written) != 0 || written != 0)
        return 13;
    {
        int dot_rows[2] = {40, 40};
        int dot_cols[2] = {10, 12};
        int dot_lens[2] = {1, 1};
        int dot_offsets[2] = {0, 1};
        int dot_counts[2] = {1, 1};
        if (vizion_tie_region(dot_rows, dot_cols, dot_lens, 2, dot_offsets, dot_counts, 2, 80, 60, 1, out_rows, out_cols, out_lens, 80, &written) != 0 || written != 60)
            return 14;
        if (out_cols[0] != 11 || out_lens[0] != 1)
            return 15;
    }
    if (vizion_partition_owner(0, 0, 0, 0, offsets, counts, 2, 80, 60, 1, 0, 0, 0, -1, owner) == 0)
        return 16;
    if (vizion_partition_area(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 3, areas) == 0)
        return 17;
    if (vizion_owner_index(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 60, 0, &index) == 0)
        return 18;
    if (vizion_partition_label(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, 0) == 0)
        return 19;
    if (vizion_tie_region(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, out_rows, out_cols, out_lens, 80, 0) == 0)
        return 20;
    if (vizion_partition_owner(rows, cols, lens, 20, offsets, counts, 2, 80, 60, 1, strip_rows, strip_cols, strip_lens, 0, owner) == 0)
        return 21;
    return 0;
}
