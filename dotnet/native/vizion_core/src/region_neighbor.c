#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 物件鄰居。距離、掃描與合併走純量，避免浮點次序漂移。 */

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

static int vizion_limit_ok(double limit)
{
    return limit >= 0.0 && limit <= 1e300;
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

static int vizion_pack_ok(const int* offsets, const int* counts, int objects, int run_count)
{
    int index;
    int cursor = 0;
    if (!offsets || !counts || objects < 2)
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

typedef struct vizion_neighbor_view {
    uint8_t* masks;
    float* fields;
    int objects;
    int pixels;
    size_t plane;
} vizion_neighbor_view;

static void vizion_neighbor_free(vizion_neighbor_view* view)
{
    if (!view)
        return;
    free(view->masks);
    free(view->fields);
    view->masks = 0;
    view->fields = 0;
}

static int vizion_neighbor_build(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, vizion_neighbor_view* view)
{
    int index;
    int pixels;
    size_t plane;
    size_t slab;
    if (!view)
        return -1;
    view->masks = 0;
    view->fields = 0;
    view->objects = objects;
    if (!vizion_canvas_ok(width, height) || !vizion_metric_ok(metric))
        return -1;
    if (!vizion_runs_ok(rows, columns, lengths, run_count) || !vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    pixels = width * height;
    plane = (size_t)pixels;
    if ((size_t)objects > ((size_t)-1) / plane)
        return -1;
    slab = plane * (size_t)objects;
    if (slab > ((size_t)-1) / sizeof(float))
        return -1;
    view->pixels = pixels;
    view->plane = plane;
    view->masks = (uint8_t*)malloc(slab);
    view->fields = (float*)malloc(slab * sizeof(float));
    if (!view->masks || !view->fields) {
        vizion_neighbor_free(view);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        uint8_t* mask = view->masks + (size_t)index * plane;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_mask_area(mask, pixels) < 1) {
            vizion_neighbor_free(view);
            return -1;
        }
        vizion_toward(mask, width, height, metric, view->fields + (size_t)index * plane);
    }
    return 0;
}

static float vizion_mask_min(const float* field, const uint8_t* mask, int pixels)
{
    int index;
    float best = FLT_MAX;
    int found = 0;
    for (index = 0; index < pixels; index++) {
        if (!mask[index])
            continue;
        if (!found || field[index] < best) {
            best = field[index];
            found = 1;
        }
    }
    return found ? best : FLT_MAX;
}

static void vizion_closest_sibling(const vizion_neighbor_view* view, int index, int width, int* other_out, int* row_out, int* col_out, double* value_out)
{
    int other;
    int best_index = 0;
    int best_row = 0;
    int best_col = 0;
    double best_value = 0.0;
    int have = 0;
    const uint8_t* mask = view->masks + (size_t)index * view->plane;
    for (other = 0; other < view->objects; other++) {
        const float* field;
        int pixel;
        int pick = -1;
        float pick_value = 0.0f;
        double value;
        if (other == index)
            continue;
        field = view->fields + (size_t)other * view->plane;
        for (pixel = 0; pixel < view->pixels; pixel++) {
            if (!mask[pixel])
                continue;
            if (pick < 0 || field[pixel] < pick_value) {
                pick = pixel;
                pick_value = field[pixel];
            }
        }
        value = (double)pick_value;
        if (!have || value < best_value - 1e-6 || (fabs(value - best_value) <= 1e-6 && other < best_index)) {
            have = 1;
            best_value = value;
            best_index = other;
            best_row = pick / width;
            best_col = pick - best_row * width;
        }
    }
    *other_out = best_index;
    *row_out = best_row;
    *col_out = best_col;
    *value_out = best_value;
}

/* 每個物件到最近另一個物件的距離、編號、最近點，以及在上限內有幾個鄰居。 */
int vizion_region_neighbors(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, double max_distance,
    double* distances, int* indexes, int* point_rows, int* point_columns, int* neighbor_counts)
{
    vizion_neighbor_view view;
    int index;
    int other;
    if (!distances || !indexes || !point_rows || !point_columns || !neighbor_counts)
        return -1;
    if (!vizion_limit_ok(max_distance))
        return -1;
    if (vizion_neighbor_build(rows, columns, lengths, run_count, offsets, counts, objects, width, height, metric, &view) != 0)
        return -1;
    for (index = 0; index < objects; index++) {
        int other_index;
        int row;
        int column;
        double value;
        int total = 0;
        const uint8_t* mask = view.masks + (size_t)index * view.plane;
        vizion_closest_sibling(&view, index, width, &other_index, &row, &column, &value);
        distances[index] = value;
        indexes[index] = other_index + 1;
        point_rows[index] = row;
        point_columns[index] = column;
        for (other = 0; other < objects; other++) {
            const float* field;
            if (other == index)
                continue;
            field = view.fields + (size_t)other * view.plane;
            if ((double)vizion_mask_min(field, mask, view.pixels) <= max_distance + 1e-6)
                total++;
        }
        neighbor_counts[index] = total;
    }
    vizion_neighbor_free(&view);
    return 0;
}

static int vizion_emit_pieces(
    uint8_t* pieces, int piece_count, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* offsets, int* counts, int piece_cap)
{
    int index;
    int cursor = 0;
    int writing = out_rows && out_columns && out_lengths;
    *written = 0;
    if (piece_count > 0 && offsets && counts && piece_cap < piece_count)
        return -2;
    for (index = 0; index < piece_count; index++) {
        int need = 0;
        int code = vizion_copy_runs(pieces + (size_t)index * (size_t)width * (size_t)height, width, height, 0, 0, 0, 0, &need);
        if (code != 0)
            return code;
        if (offsets)
            offsets[index] = cursor;
        if (counts)
            counts[index] = need;
        if (writing) {
            if (capacity < cursor + need)
                return -2;
            code = vizion_copy_runs(pieces + (size_t)index * (size_t)width * (size_t)height, width, height,
                out_rows + cursor, out_columns + cursor, out_lengths + cursor, capacity - cursor, &need);
            if (code != 0)
                return code;
        }
        cursor += need;
    }
    *written = cursor;
    if (writing && capacity < cursor)
        return -2;
    return 0;
}

/* 每個有碰到別人的物件，留下距離在上限內的那一層像素。 */
int vizion_region_contact(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double max_distance, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* piece_offsets, int* piece_counts, int piece_cap, int* piece_count)
{
    vizion_neighbor_view view;
    uint8_t* pieces = 0;
    int index;
    int other;
    int kept = 0;
    int code = -1;
    if (!written || !piece_count)
        return -1;
    if (capacity < 0 || piece_cap < 0 || !vizion_limit_ok(max_distance))
        return -1;
    if (vizion_neighbor_build(rows, columns, lengths, run_count, offsets, counts, objects, width, height, metric, &view) != 0)
        return -1;
    pieces = (uint8_t*)malloc((size_t)objects * view.plane);
    if (!pieces)
        goto done;
    for (index = 0; index < objects; index++) {
        const uint8_t* mask = view.masks + (size_t)index * view.plane;
        uint8_t* piece = pieces + (size_t)kept * view.plane;
        int pixel;
        int area = 0;
        memset(piece, 0, view.plane);
        for (pixel = 0; pixel < view.pixels; pixel++) {
            float best = FLT_MAX;
            if (!mask[pixel])
                continue;
            for (other = 0; other < objects; other++) {
                float value;
                if (other == index)
                    continue;
                value = view.fields[(size_t)other * view.plane + (size_t)pixel];
                if (value < best)
                    best = value;
            }
            if ((double)best <= max_distance + 1e-6) {
                piece[pixel] = 255;
                area++;
            }
        }
        if (area > 0)
            kept++;
    }
    *piece_count = kept;
    code = vizion_emit_pieces(pieces, kept, width, height, out_rows, out_columns, out_lengths, capacity, written, piece_offsets, piece_counts, piece_cap);
done:
    free(pieces);
    vizion_neighbor_free(&view);
    return code;
}

static int vizion_find_root(int* parent, int item)
{
    while (parent[item] != item) {
        parent[item] = parent[parent[item]];
        item = parent[item];
    }
    return item;
}

/* 距離在上限內的物件合成一塊。間接碰到也算。順序依原來最前面的那個。 */
int vizion_region_union_touching(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double max_distance, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* piece_offsets, int* piece_counts, int piece_cap, int* piece_count)
{
    vizion_neighbor_view view;
    uint8_t* pieces = 0;
    int* parent = 0;
    int* roots = 0;
    int index;
    int other;
    int kept = 0;
    int code = -1;
    if (!written || !piece_count)
        return -1;
    if (capacity < 0 || piece_cap < 0 || !vizion_limit_ok(max_distance))
        return -1;
    if (vizion_neighbor_build(rows, columns, lengths, run_count, offsets, counts, objects, width, height, metric, &view) != 0)
        return -1;
    parent = (int*)malloc((size_t)objects * sizeof(int));
    roots = (int*)malloc((size_t)objects * sizeof(int));
    pieces = (uint8_t*)malloc((size_t)objects * view.plane);
    if (!parent || !roots || !pieces)
        goto done;
    for (index = 0; index < objects; index++)
        parent[index] = index;
    for (index = 0; index < objects; index++) {
        const uint8_t* mask = view.masks + (size_t)index * view.plane;
        for (other = index + 1; other < objects; other++) {
            const float* field = view.fields + (size_t)other * view.plane;
            int left;
            int right;
            if ((double)vizion_mask_min(field, mask, view.pixels) > max_distance + 1e-6)
                continue;
            left = vizion_find_root(parent, index);
            right = vizion_find_root(parent, other);
            if (left == right)
                continue;
            if (left < right)
                parent[right] = left;
            else
                parent[left] = right;
        }
    }
    for (index = 0; index < objects; index++) {
        int root = vizion_find_root(parent, index);
        int slot = -1;
        int pixel;
        for (other = 0; other < kept; other++) {
            if (roots[other] == root) {
                slot = other;
                break;
            }
        }
        if (slot < 0) {
            slot = kept++;
            roots[slot] = root;
            memset(pieces + (size_t)slot * view.plane, 0, view.plane);
        }
        for (pixel = 0; pixel < view.pixels; pixel++) {
            if (view.masks[(size_t)index * view.plane + (size_t)pixel])
                pieces[(size_t)slot * view.plane + (size_t)pixel] = 255;
        }
    }
    *piece_count = kept;
    code = vizion_emit_pieces(pieces, kept, width, height, out_rows, out_columns, out_lengths, capacity, written, piece_offsets, piece_counts, piece_cap);
done:
    free(parent);
    free(roots);
    free(pieces);
    vizion_neighbor_free(&view);
    return code;
}

static int vizion_add_rect(int* rows, int* cols, int* lens, int* cursor, int row1, int col1, int row2, int col2)
{
    int row;
    for (row = row1; row <= row2; row++) {
        rows[*cursor] = row;
        cols[*cursor] = col1;
        lens[*cursor] = col2 - col1 + 1;
        *cursor += 1;
    }
    return 0;
}

int vizion_region_neighbor_selftest(void)
{
    int rows[40];
    int cols[40];
    int lens[40];
    int offsets[4];
    int counts[4];
    double distances[4];
    int indexes[4];
    int point_rows[4];
    int point_cols[4];
    int neighbor_counts[4];
    int cursor = 0;
    int written = 0;
    int pieces = 0;
    int out_rows[64];
    int out_cols[64];
    int out_lens[64];
    int piece_offsets[4];
    int piece_counts[4];
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 10, 19, 19);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 20, 19, 24);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 20, 20, 24, 24);
    counts[2] = cursor - offsets[2];
    offsets[3] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 40, 40, 44, 44);
    counts[3] = cursor - offsets[3];
    if (vizion_region_neighbors(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 0, 1.0, distances, indexes, point_rows, point_cols, neighbor_counts) != 0)
        return 1;
    if (distances[0] != 1.0 || distances[1] != 1.0 || distances[2] != 1.0 || distances[3] != 16.0)
        return 2;
    if (indexes[0] != 2 || indexes[1] != 1 || indexes[2] != 1 || indexes[3] != 3)
        return 3;
    if (point_rows[0] != 10 || point_cols[0] != 19 || point_rows[1] != 10 || point_cols[1] != 20)
        return 4;
    if (point_rows[3] != 40 || point_cols[3] != 40)
        return 5;
    if (neighbor_counts[0] != 2 || neighbor_counts[1] != 2 || neighbor_counts[2] != 2 || neighbor_counts[3] != 0)
        return 6;
    if (vizion_region_contact(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 1.0, 0, 0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0 || pieces != 3)
        return 7;
    if (vizion_region_contact(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 1.0, 0, out_rows, out_cols, out_lens, 64, &written, piece_offsets, piece_counts, 4, &pieces) != 0)
        return 8;
    {
        int area0 = 0;
        int area1 = 0;
        int area2 = 0;
        int i;
        if (pieces != 3)
            return 9;
        for (i = 0; i < piece_counts[0]; i++)
            area0 += out_lens[piece_offsets[0] + i];
        for (i = 0; i < piece_counts[1]; i++)
            area1 += out_lens[piece_offsets[1] + i];
        for (i = 0; i < piece_counts[2]; i++)
            area2 += out_lens[piece_offsets[2] + i];
        if (area0 != 10 || area1 != 14 || area2 != 5)
            return 9;
    }
    if (vizion_region_union_touching(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 1.0, 0, 0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0 || pieces != 2)
        return 10;
    if (vizion_region_union_touching(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 1.0, 0, out_rows, out_cols, out_lens, 64, &written, piece_offsets, piece_counts, 4, &pieces) != 0)
        return 11;
    if (pieces != 2 || written < 1)
        return 12;
    {
        int area = 0;
        int i;
        for (i = 0; i < piece_counts[0]; i++)
            area += out_lens[piece_offsets[0] + i];
        if (area != 175)
            return 13;
        area = 0;
        for (i = 0; i < piece_counts[1]; i++)
            area += out_lens[piece_offsets[1] + i];
        if (area != 25)
            return 14;
    }
    {
        int diag_rows[2] = {2, 3};
        int diag_cols[2] = {2, 3};
        int diag_lens[2] = {1, 1};
        int diag_offsets[2] = {0, 1};
        int diag_counts[2] = {1, 1};
        double diag_dist[2];
        int diag_index[2];
        int diag_prow[2];
        int diag_pcol[2];
        int diag_near[2];
        if (vizion_region_neighbors(diag_rows, diag_cols, diag_lens, 2, diag_offsets, diag_counts, 2, 10, 10, 0, 1.0, diag_dist, diag_index, diag_prow, diag_pcol, diag_near) != 0)
            return 15;
        if (diag_dist[0] != 1.0 || diag_near[0] != 1)
            return 16;
        if (vizion_region_neighbors(diag_rows, diag_cols, diag_lens, 2, diag_offsets, diag_counts, 2, 10, 10, 1, 1.0, diag_dist, diag_index, diag_prow, diag_pcol, diag_near) != 0)
            return 17;
        if (diag_dist[0] != 2.0 || diag_near[0] != 0)
            return 18;
        if (vizion_region_neighbors(diag_rows, diag_cols, diag_lens, 2, diag_offsets, diag_counts, 2, 10, 10, 1, 2.0, diag_dist, diag_index, diag_prow, diag_pcol, diag_near) != 0 || diag_near[0] != 1)
            return 19;
        if (vizion_region_neighbors(diag_rows, diag_cols, diag_lens, 2, diag_offsets, diag_counts, 2, 10, 10, 2, 1.0, diag_dist, diag_index, diag_prow, diag_pcol, diag_near) != 0)
            return 20;
        if (fabs(diag_dist[0] - 1.4) > 1e-5)
            return 21;
    }
    {
        int over_rows[10];
        int over_cols[10];
        int over_lens[10];
        int over_offsets[2] = {0, 5};
        int over_counts[2] = {5, 5};
        double over_dist[2];
        int over_index[2];
        int over_prow[2];
        int over_pcol[2];
        int over_near[2];
        int i;
        for (i = 0; i < 5; i++) {
            over_rows[i] = 2 + i;
            over_cols[i] = 2;
            over_lens[i] = 5;
            over_rows[5 + i] = 4 + i;
            over_cols[5 + i] = 4;
            over_lens[5 + i] = 5;
        }
        if (vizion_region_neighbors(over_rows, over_cols, over_lens, 10, over_offsets, over_counts, 2, 12, 12, 0, 0.0, over_dist, over_index, over_prow, over_pcol, over_near) != 0)
            return 22;
        if (over_dist[0] != 0.0 || over_prow[0] != 4 || over_pcol[0] != 4 || over_near[0] != 1)
            return 23;
    }
    {
        int tie_rows[3] = {4, 4, 4};
        int tie_cols[3] = {2, 6, 10};
        int tie_lens[3] = {1, 1, 1};
        int tie_offsets[3] = {0, 1, 2};
        int tie_counts[3] = {1, 1, 1};
        double tie_dist[3];
        int tie_index[3];
        int tie_prow[3];
        int tie_pcol[3];
        int tie_near[3];
        if (vizion_region_neighbors(tie_rows, tie_cols, tie_lens, 3, tie_offsets, tie_counts, 3, 20, 10, 0, 1.0, tie_dist, tie_index, tie_prow, tie_pcol, tie_near) != 0)
            return 24;
        if (tie_index[1] != 1 || tie_dist[1] != 4.0 || tie_prow[1] != 4 || tie_pcol[1] != 6)
            return 25;
    }
    {
        int one_offsets[1] = {0};
        int one_counts[1] = {10};
        if (vizion_region_neighbors(rows, cols, lens, 10, one_offsets, one_counts, 1, 80, 60, 0, 1.0, distances, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 26;
        if (vizion_region_neighbors(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 3, 1.0, distances, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 27;
        if (vizion_region_neighbors(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 0, -1.0, distances, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 28;
        if (vizion_region_neighbors(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 0, 1.0, 0, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 29;
        if (vizion_region_contact(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 1.0, 0, out_rows, out_cols, out_lens, 1, &written, piece_offsets, piece_counts, 4, &pieces) != -2)
            return 30;
        if (vizion_region_union_touching(rows, cols, lens, cursor, offsets, counts, 4, 0, 60, 1.0, 0, 0, 0, 0, 0, &written, 0, 0, 0, &pieces) == 0)
            return 31;
        if (vizion_region_contact(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, &pieces) == 0)
            return 32;
        if (vizion_region_neighbors(rows, cols, lens, cursor, offsets, counts, 4, 80, 60, 0, 0.0 / 0.0, distances, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 33;
        if (vizion_region_neighbors(rows, cols, lens, cursor, offsets, counts, 4, 2147483647, 2, 0, 1.0, distances, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 34;
    }
    {
        int empty_offsets[2] = {0, 0};
        int empty_counts[2] = {0, 10};
        if (vizion_region_neighbors(rows, cols, lens, 10, empty_offsets, empty_counts, 2, 80, 60, 0, 1.0, distances, indexes, point_rows, point_cols, neighbor_counts) == 0)
            return 35;
    }
    {
        int chain_rows[8];
        int chain_cols[8];
        int chain_lens[8];
        int chain_offsets[4] = {0, 2, 4, 6};
        int chain_counts[4] = {2, 2, 2, 2};
        int i;
        for (i = 0; i < 2; i++) {
            chain_rows[i] = 2 + i;
            chain_cols[i] = 2;
            chain_lens[i] = 4;
            chain_rows[2 + i] = 2 + i;
            chain_cols[2 + i] = 6;
            chain_lens[2 + i] = 4;
            chain_rows[4 + i] = 2 + i;
            chain_cols[4 + i] = 10;
            chain_lens[4 + i] = 4;
            chain_rows[6 + i] = 7 + i;
            chain_cols[6 + i] = 2;
            chain_lens[6 + i] = 4;
        }
        if (vizion_region_union_touching(chain_rows, chain_cols, chain_lens, 8, chain_offsets, chain_counts, 4, 20, 10, 1.0, 0, out_rows, out_cols, out_lens, 64, &written, piece_offsets, piece_counts, 4, &pieces) != 0)
            return 36;
        if (pieces != 2)
            return 37;
        {
            int area = 0;
            for (i = 0; i < piece_counts[0]; i++)
                area += out_lens[piece_offsets[0] + i];
            if (area != 24)
                return 38;
            area = 0;
            for (i = 0; i < piece_counts[1]; i++)
                area += out_lens[piece_offsets[1] + i];
            if (area != 8)
                return 39;
        }
    }
    {
        int over_rows[15];
        int over_cols[15];
        int over_lens[15];
        int over_offsets[3] = {0, 5, 10};
        int over_counts[3] = {5, 5, 5};
        double over_dist[3];
        int over_index[3];
        int over_prow[3];
        int over_pcol[3];
        int over_near[3];
        int i;
        for (i = 0; i < 5; i++) {
            over_rows[i] = 2 + i;
            over_cols[i] = 2;
            over_lens[i] = 5;
            over_rows[5 + i] = 4 + i;
            over_cols[5 + i] = 4;
            over_lens[5 + i] = 5;
            over_rows[10 + i] = 2 + i;
            over_cols[10 + i] = 7;
            over_lens[10 + i] = 2;
        }
        if (vizion_region_neighbors(over_rows, over_cols, over_lens, 15, over_offsets, over_counts, 3, 12, 12, 0, 0.0, over_dist, over_index, over_prow, over_pcol, over_near) != 0)
            return 40;
        if (over_near[0] != 1 || over_near[1] != 2 || over_near[2] != 1)
            return 41;
        if (vizion_region_contact(over_rows, over_cols, over_lens, 15, over_offsets, over_counts, 3, 12, 12, 0.0, 0, out_rows, out_cols, out_lens, 64, &written, piece_offsets, piece_counts, 4, &pieces) != 0)
            return 42;
        if (pieces != 3)
            return 43;
        {
            int area0 = 0;
            int area1 = 0;
            int area2 = 0;
            for (i = 0; i < piece_counts[0]; i++)
                area0 += out_lens[piece_offsets[0] + i];
            for (i = 0; i < piece_counts[1]; i++)
                area1 += out_lens[piece_offsets[1] + i];
            for (i = 0; i < piece_counts[2]; i++)
                area2 += out_lens[piece_offsets[2] + i];
            if (area0 != 9 || area1 != 15 || area2 != 6)
                return 44;
        }
    }
    return 0;
}
