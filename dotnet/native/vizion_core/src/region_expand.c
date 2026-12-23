#include "vizion_core.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* 多物件區域往外長或拆重疊。image 用八鄰域，region 用曼哈頓距離分重疊。 */

#define VIZION_EXPAND_MAX 256

static void vizion_fill_mask(uint8_t* mask, int width, int height, const int* rows, const int* columns, const int* lengths, int count)
{
    int index;
    memset(mask, 0, (size_t)width * (size_t)height);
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
        for (step = 0; step < length; step++)
            mask[(size_t)row * (size_t)width + start + step] = 255;
    }
}

static void vizion_dilate8(uint8_t* mask, int width, int height)
{
    static const int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    uint8_t* next;
    int row;
    int col;
    int i;
    int pixels = width * height;
    next = (uint8_t*)malloc((size_t)pixels);
    if (!next)
        return;
    memcpy(next, mask, (size_t)pixels);
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            if (!mask[at])
                continue;
            for (i = 0; i < 8; i++) {
                int nr = row + dr[i];
                int nc = col + dc[i];
                if ((unsigned)nr < (unsigned)height && (unsigned)nc < (unsigned)width)
                    next[nr * width + nc] = 255;
            }
        }
    }
    memcpy(mask, next, (size_t)pixels);
    free(next);
}

static int vizion_emit_object_masks(
    const uint8_t* const* masks, int obj_n, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written, int* object_run_counts)
{
    int total = 0;
    int index;
    int code = 0;
    *written = 0;
    for (index = 0; index < obj_n; index++) {
        int count = 0;
        code = vizion_threshold_runs(masks[index], width, height, 1, 255, 0, 0, 0, 0, &count);
        if (code != 0)
            return code;
        if (object_run_counts)
            object_run_counts[index] = count;
        total += count;
    }
    *written = total;
    if (!out_rows)
        return 0;
    if (total > capacity)
        return -2;
    total = 0;
    for (index = 0; index < obj_n; index++) {
        int count = 0;
        code = vizion_threshold_runs(masks[index], width, height, 1, 255, 0, 0, 0, 0, &count);
        if (code != 0)
            return code;
        if (object_run_counts)
            object_run_counts[index] = count;
        code = vizion_threshold_runs(masks[index], width, height, 1, 255, out_rows + total, out_columns + total, out_lengths + total, count, &count);
        if (code != 0)
            return code;
        total += count;
    }
    return 0;
}

static void vizion_split_overlap(
    const uint8_t* const* masks, int obj_n, int width, int height, int steps, uint8_t** out_masks)
{
    int16_t* count;
    int16_t* owner;
    int* dist[VIZION_EXPAND_MAX];
    int pixels = width * height;
    int index;
    int row;
    int col;
    int i;
    int overlap = 0;
    count = (int16_t*)calloc((size_t)pixels, sizeof(int16_t));
    owner = (int16_t*)malloc((size_t)pixels * sizeof(int16_t));
    for (index = 0; index < obj_n; index++)
        dist[index] = (int*)malloc((size_t)pixels * sizeof(int));
    if (!count || !owner) {
        free(count);
        free(owner);
        for (index = 0; index < obj_n; index++)
            free(dist[index]);
        return;
    }
    for (index = 0; index < obj_n; index++) {
        int i;
        for (i = 0; i < pixels; i++)
            count[i] += masks[index][i] ? 1 : 0;
    }
    for (i = 0; i < pixels; i++)
        if (count[i] > 1)
            overlap = 1;
    for (index = 0; index < obj_n; index++) {
        int i;
        int queue[VIZION_EXPAND_MAX];
        int head = 0;
        int tail = 0;
        for (i = 0; i < pixels; i++)
            dist[index][i] = INT_MAX;
        for (row = 0; row < height; row++) {
            for (col = 0; col < width; col++) {
                int at = row * width + col;
                if (masks[index][at] && count[at] == 1) {
                    dist[index][at] = 0;
                    queue[tail++] = at;
                }
            }
        }
        while (head < tail) {
            static const int dr[4] = {-1, 1, 0, 0};
            static const int dc[4] = {0, 0, -1, 1};
            int at = queue[head++];
            int r = at / width;
            int c = at % width;
            int step;
            for (step = 0; step < 4; step++) {
                int nr = r + dr[step];
                int nc = c + dc[step];
                int nat;
                if ((unsigned)nr >= (unsigned)height || (unsigned)nc >= (unsigned)width)
                    continue;
                nat = nr * width + nc;
                if (dist[index][nat] > dist[index][at] + 1) {
                    dist[index][nat] = dist[index][at] + 1;
                    if (tail < VIZION_EXPAND_MAX)
                        queue[tail++] = nat;
                }
            }
        }
    }
    for (i = 0; i < pixels; i++)
        owner[i] = -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            if (count[at] == 1) {
                for (index = 0; index < obj_n; index++)
                    if (masks[index][at])
                        owner[at] = (int16_t)index;
            } else if (count[at] > 1 && steps > 0 && overlap) {
                int best = 0;
                int best_dist = INT_MAX;
                for (index = 0; index < obj_n; index++) {
                    if (!masks[index][at])
                        continue;
                    if (dist[index][at] < best_dist || (dist[index][at] == best_dist && index < best)) {
                        best_dist = dist[index][at];
                        best = index;
                    }
                }
                owner[at] = (int16_t)best;
            }
        }
    }
    for (index = 0; index < obj_n; index++) {
        int i;
        memset(out_masks[index], 0, (size_t)pixels);
        for (i = 0; i < pixels; i++) {
            if (owner[i] == index)
                out_masks[index][i] = 255;
            else if (steps <= 0 && masks[index][i] && count[i] == 1)
                out_masks[index][i] = 255;
        }
    }
    free(count);
    free(owner);
    for (index = 0; index < obj_n; index++)
        free(dist[index]);
}

int vizion_region_expand(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* object_offsets, const int* object_counts, int object_n,
    const int* forbid_rows, const int* forbid_columns, const int* forbid_lengths, int forbid_count,
    int width, int height, int iterations, int region_mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* object_run_counts)
{
    uint8_t* wall;
    uint8_t** masks;
    uint8_t** grown;
    int pixels;
    int step;
    int index;
    int code = 0;
    if (!rows || !columns || !lengths || !object_offsets || !object_counts || !written || width < 1 || height < 1)
        return -1;
    if (object_n < 1 || object_n > VIZION_EXPAND_MAX || iterations < 0)
        return -1;
    pixels = width * height;
    wall = (uint8_t*)malloc((size_t)pixels);
    masks = (uint8_t**)malloc((size_t)object_n * sizeof(uint8_t*));
    grown = (uint8_t**)malloc((size_t)object_n * sizeof(uint8_t*));
    if (!wall || !masks || !grown) {
        free(wall);
        free(masks);
        free(grown);
        return -1;
    }
    for (index = 0; index < object_n; index++) {
        masks[index] = (uint8_t*)calloc((size_t)pixels, 1);
        grown[index] = (uint8_t*)calloc((size_t)pixels, 1);
        if (!masks[index] || !grown[index]) {
            int cleanup;
            for (cleanup = 0; cleanup <= index; cleanup++) {
                free(masks[cleanup]);
                free(grown[cleanup]);
            }
            free(wall);
            free(masks);
            free(grown);
            return -1;
        }
        vizion_fill_mask(masks[index], width, height, rows + object_offsets[index], columns + object_offsets[index], lengths + object_offsets[index], object_counts[index]);
    }
    vizion_fill_mask(wall, width, height, forbid_rows, forbid_columns, forbid_lengths, forbid_count);
    if (region_mode) {
        vizion_split_overlap((const uint8_t* const*)masks, object_n, width, height, iterations, grown);
        code = vizion_emit_object_masks((const uint8_t* const*)grown, object_n, width, height, out_rows, out_columns, out_lengths, capacity, written, object_run_counts);
    } else {
        for (index = 0; index < object_n; index++)
            memcpy(grown[index], masks[index], (size_t)pixels);
        for (step = 0; step < iterations; step++) {
            uint8_t* occupied = (uint8_t*)calloc((size_t)pixels, 1);
            if (!occupied) {
                code = -1;
                break;
            }
            memcpy(occupied, wall, (size_t)pixels);
            for (index = 0; index < object_n; index++) {
                int i;
                for (i = 0; i < pixels; i++)
                    if (grown[index][i])
                        occupied[i] = 255;
            }
            for (index = 0; index < object_n; index++) {
                int i;
                memcpy(grown[index], masks[index], (size_t)pixels);
                vizion_dilate8(grown[index], width, height);
                for (i = 0; i < pixels; i++)
                    if (occupied[i] && !masks[index][i])
                        grown[index][i] = 0;
                memcpy(masks[index], grown[index], (size_t)pixels);
            }
            free(occupied);
        }
        if (code == 0)
            code = vizion_emit_object_masks((const uint8_t* const*)grown, object_n, width, height, out_rows, out_columns, out_lengths, capacity, written, object_run_counts);
    }
    for (index = 0; index < object_n; index++) {
        free(masks[index]);
        free(grown[index]);
    }
    free(wall);
    free(masks);
    free(grown);
    return code;
}

int vizion_region_expand_selftest(void)
{
    int rows[2] = {1, 1};
    int cols[2] = {0, 2};
    int lens[2] = {3, 3};
    int offsets[2] = {0, 1};
    int counts[2] = {1, 1};
    int out_rows[8];
    int out_cols[8];
    int out_lens[8];
    int written = 0;
    if (vizion_region_expand(rows, cols, lens, 2, offsets, counts, 2, 0, 0, 0, 0, 5, 4, 1, 1, out_rows, out_cols, out_lens, 8, &written, 0) != 0 || written < 1)
        return 1;
    return 0;
}