#include "vizion_core.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 格子。重心、分列、中位數與捨入走純量，對齊 Python round 與 OpenCV moments／boundingRect。 */

typedef struct vizion_grid_key {
    double row;
    double col;
    int index;
} vizion_grid_key;

typedef struct vizion_grid_view {
    int objects;
    int width;
    int height;
    double* rows;
    double* cols;
    int* heights;
    int* widths;
    int* order;
    int* cluster_of;
    int* members;
    int* cluster_start;
    int* cluster_count_members;
    double* cluster_row;
    int* row_index;
    int* col_index;
    int clusters;
    int max_col;
    double pitch;
    double origin;
    double row_pitch;
    int cell_height;
    int cell_width;
} vizion_grid_view;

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

/* 物件行程必須首尾相接，總段數要剛好等於打包長度。 */
static int vizion_pack_ok(const int* offsets, const int* counts, int objects, int run_count)
{
    int index;
    int cursor = 0;
    if (!offsets || !counts || objects < 1)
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

/* NaN 與無限大不能拿來當 Gap 或座標。 */
static int vizion_finite(double value)
{
    return value == value && value < 1.0e300 && value > -1.0e300;
}

/* Python round 與 numpy 遇到 .5 取偶數。 */
static int vizion_round_even(double value, int* out)
{
    double base;
    double frac;
    long long whole;
    if (!out || !vizion_finite(value) || value > 2147483646.0 || value < -2147483647.0)
        return -1;
    base = floor(value);
    frac = value - base;
    whole = (long long)base;
    if (frac > 0.5)
        whole += 1;
    else if (frac == 0.5 && (whole % 2 != 0))
        whole += 1;
    if (whole > INT_MAX || whole < INT_MIN)
        return -1;
    *out = (int)whole;
    return 0;
}

/* 中位數排序只比數值大小。 */
static int vizion_cmp_double(const void* left, const void* right)
{
    double a = *(const double*)left;
    double b = *(const double*)right;
    if (a < b)
        return -1;
    if (a > b)
        return 1;
    return 0;
}

/* numpy.median：奇數取中間，偶數取兩個中間值的平均。 */
static int vizion_median(double* values, int count, double* out)
{
    if (!values || !out || count < 1)
        return -1;
    qsort(values, (size_t)count, sizeof(double), vizion_cmp_double);
    if (count & 1)
        *out = values[count / 2];
    else
        *out = (values[count / 2 - 1] + values[count / 2]) * 0.5;
    return 0;
}

/* 分列前依重心列、重心行、原編號排序。 */
static int vizion_key_row_col(const void* left, const void* right)
{
    const vizion_grid_key* a = (const vizion_grid_key*)left;
    const vizion_grid_key* b = (const vizion_grid_key*)right;
    if (a->row < b->row)
        return -1;
    if (a->row > b->row)
        return 1;
    if (a->col < b->col)
        return -1;
    if (a->col > b->col)
        return 1;
    if (a->index < b->index)
        return -1;
    if (a->index > b->index)
        return 1;
    return 0;
}

/* 同一列再依重心行與原編號由左到右排。 */
static int vizion_key_col(const void* left, const void* right)
{
    const vizion_grid_key* a = (const vizion_grid_key*)left;
    const vizion_grid_key* b = (const vizion_grid_key*)right;
    if (a->col < b->col)
        return -1;
    if (a->col > b->col)
        return 1;
    if (a->index < b->index)
        return -1;
    if (a->index > b->index)
        return 1;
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

/* OpenCV moments 與 boundingRect：重心用像素平均，外框是前景的最小軸對齊矩形。 */
static int vizion_measure_mask(const uint8_t* mask, int width, int height,
    double* row, double* col, int* box_h, int* box_w)
{
    int r;
    int c;
    int area = 0;
    int min_r = height;
    int min_c = width;
    int max_r = -1;
    int max_c = -1;
    double sum_r = 0.0;
    double sum_c = 0.0;
    for (r = 0; r < height; r++) {
        for (c = 0; c < width; c++) {
            if (!mask[(size_t)r * (size_t)width + c])
                continue;
            area++;
            sum_r += (double)r;
            sum_c += (double)c;
            if (r < min_r)
                min_r = r;
            if (c < min_c)
                min_c = c;
            if (r > max_r)
                max_r = r;
            if (c > max_c)
                max_c = c;
        }
    }
    if (area < 1)
        return -1;
    *row = sum_r / (double)area;
    *col = sum_c / (double)area;
    *box_h = max_r - min_r + 1;
    *box_w = max_c - min_c + 1;
    return 0;
}

/* 釋放格子檢視裡配置的陣列，重複呼叫也安全。 */
static void vizion_grid_free(vizion_grid_view* view)
{
    if (!view)
        return;
    free(view->rows);
    free(view->cols);
    free(view->heights);
    free(view->widths);
    free(view->order);
    free(view->cluster_of);
    free(view->members);
    free(view->cluster_start);
    free(view->cluster_count_members);
    free(view->cluster_row);
    free(view->row_index);
    free(view->col_index);
    memset(view, 0, sizeof(*view));
}

/* 量重心與外框，依 Gap 分列，再算出行號、列距與行距。 */
static int vizion_grid_build(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap, vizion_grid_view* view)
{
    uint8_t* mask = 0;
    double* scratch = 0;
    vizion_grid_key* keys = 0;
    int index;
    int cursor;
    double limit;
    if (!view)
        return -1;
    memset(view, 0, sizeof(*view));
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count) || !vizion_finite(gap) || gap < 0.0)
        return -1;
    view->objects = objects;
    view->width = width;
    view->height = height;
    view->rows = (double*)calloc((size_t)objects, sizeof(double));
    view->cols = (double*)calloc((size_t)objects, sizeof(double));
    view->heights = (int*)calloc((size_t)objects, sizeof(int));
    view->widths = (int*)calloc((size_t)objects, sizeof(int));
    view->order = (int*)calloc((size_t)objects, sizeof(int));
    view->cluster_of = (int*)calloc((size_t)objects, sizeof(int));
    view->members = (int*)calloc((size_t)objects, sizeof(int));
    view->cluster_start = (int*)calloc((size_t)objects, sizeof(int));
    view->cluster_count_members = (int*)calloc((size_t)objects, sizeof(int));
    view->cluster_row = (double*)calloc((size_t)objects, sizeof(double));
    view->row_index = (int*)calloc((size_t)objects, sizeof(int));
    view->col_index = (int*)calloc((size_t)objects, sizeof(int));
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    scratch = (double*)malloc((size_t)objects * sizeof(double));
    keys = (vizion_grid_key*)malloc((size_t)objects * sizeof(vizion_grid_key));
    if (!view->rows || !view->cols || !view->heights || !view->widths || !view->order
        || !view->cluster_of || !view->members || !view->cluster_start || !view->cluster_count_members
        || !view->cluster_row || !view->row_index || !view->col_index || !mask || !scratch || !keys) {
        free(mask);
        free(scratch);
        free(keys);
        vizion_grid_free(view);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_measure_mask(mask, width, height, &view->rows[index], &view->cols[index], &view->heights[index], &view->widths[index]) != 0) {
            free(mask);
            free(scratch);
            free(keys);
            vizion_grid_free(view);
            return -1;
        }
        scratch[index] = (double)view->heights[index];
        keys[index].row = view->rows[index];
        keys[index].col = view->cols[index];
        keys[index].index = index;
    }
    limit = gap;
    if (limit == 0.0) {
        if (vizion_median(scratch, objects, &limit) != 0) {
            free(mask);
            free(scratch);
            free(keys);
            vizion_grid_free(view);
            return -1;
        }
    }
    qsort(keys, (size_t)objects, sizeof(vizion_grid_key), vizion_key_row_col);
    view->clusters = 0;
    for (index = 0; index < objects; index++) {
        int object = keys[index].index;
        view->order[index] = object;
        if (view->clusters == 0 || view->rows[object] - view->rows[view->members[view->cluster_start[view->clusters - 1]]] > limit) {
            view->cluster_start[view->clusters] = index;
            view->cluster_count_members[view->clusters] = 0;
            view->clusters++;
        }
        view->members[index] = object;
        view->cluster_of[object] = view->clusters;
        view->cluster_count_members[view->clusters - 1]++;
        view->row_index[object] = view->clusters;
    }
    {
        double gaps_min = 0.0;
        int have_gap = 0;
        view->origin = view->cols[0];
        for (index = 1; index < objects; index++) {
            if (view->cols[index] < view->origin)
                view->origin = view->cols[index];
        }
        cursor = 0;
        for (index = 0; index < view->clusters; index++) {
            int count = view->cluster_count_members[index];
            int slot;
            for (slot = 0; slot < count; slot++) {
                int object = view->members[cursor + slot];
                keys[slot].row = view->rows[object];
                keys[slot].col = view->cols[object];
                keys[slot].index = object;
                scratch[slot] = view->rows[object];
            }
            qsort(keys, (size_t)count, sizeof(vizion_grid_key), vizion_key_col);
            for (slot = 0; slot < count; slot++)
                view->members[cursor + slot] = keys[slot].index;
            if (vizion_median(scratch, count, &view->cluster_row[index]) != 0) {
                free(mask);
                free(scratch);
                free(keys);
                vizion_grid_free(view);
                return -1;
            }
            for (slot = 1; slot < count; slot++) {
                double delta = view->cols[view->members[cursor + slot]] - view->cols[view->members[cursor + slot - 1]];
                if (delta > 1e-6 && (!have_gap || delta < gaps_min)) {
                    gaps_min = delta;
                    have_gap = 1;
                }
            }
            cursor += count;
        }
        view->pitch = have_gap ? gaps_min : 0.0;
    }
    view->max_col = 1;
    for (index = 0; index < objects; index++) {
        int column = 1;
        if (view->pitch > 1e-6) {
            if (vizion_round_even((view->cols[index] - view->origin) / view->pitch, &column) != 0) {
                free(mask);
                free(scratch);
                free(keys);
                vizion_grid_free(view);
                return -1;
            }
            if (column > INT_MAX - 1) {
                free(mask);
                free(scratch);
                free(keys);
                vizion_grid_free(view);
                return -1;
            }
            column += 1;
        }
        view->col_index[index] = column;
        if (column > view->max_col)
            view->max_col = column;
    }
    if (view->clusters >= 2) {
        for (index = 0; index < view->clusters - 1; index++)
            scratch[index] = view->cluster_row[index + 1] - view->cluster_row[index];
        if (vizion_median(scratch, view->clusters - 1, &view->row_pitch) != 0) {
            free(mask);
            free(scratch);
            free(keys);
            vizion_grid_free(view);
            return -1;
        }
    } else {
        view->row_pitch = 0.0;
    }
    for (index = 0; index < objects; index++)
        scratch[index] = (double)view->heights[index];
    {
        double median_h;
        double median_w;
        if (vizion_median(scratch, objects, &median_h) != 0) {
            free(mask);
            free(scratch);
            free(keys);
            vizion_grid_free(view);
            return -1;
        }
        for (index = 0; index < objects; index++)
            scratch[index] = (double)view->widths[index];
        if (vizion_median(scratch, objects, &median_w) != 0) {
            free(mask);
            free(scratch);
            free(keys);
            vizion_grid_free(view);
            return -1;
        }
        view->cell_height = (int)median_h;
        view->cell_width = (int)median_w;
    }
    free(mask);
    free(scratch);
    free(keys);
    return 0;
}

/* 缺格用高寬中位數畫矩形，超出畫布的部分切掉。 */
static int vizion_cell_mask(const vizion_grid_view* view, double center_row, double center_col, uint8_t* mask)
{
    int row1;
    int col1;
    int row2;
    int col2;
    int row;
    int col;
    if (!view || !mask || view->cell_height < 1 || view->cell_width < 1)
        return -1;
    if (vizion_round_even(center_row - ((double)view->cell_height - 1.0) / 2.0, &row1) != 0)
        return -1;
    if (vizion_round_even(center_col - ((double)view->cell_width - 1.0) / 2.0, &col1) != 0)
        return -1;
    if (row1 > INT_MAX - view->cell_height || col1 > INT_MAX - view->cell_width)
        return -1;
    row2 = row1 + view->cell_height;
    col2 = col1 + view->cell_width;
    memset(mask, 0, (size_t)view->width * (size_t)view->height);
    if (row1 < 0)
        row1 = 0;
    if (col1 < 0)
        col1 = 0;
    if (row2 > view->height)
        row2 = view->height;
    if (col2 > view->width)
        col2 = view->width;
    if (row2 <= row1 || col2 <= col1)
        return 0;
    for (row = row1; row < row2; row++) {
        for (col = col1; col < col2; col++)
            mask[(size_t)row * (size_t)view->width + col] = 255;
    }
    return 0;
}

/* 數遮罩裡的前景像素，缺格切完是空的就不留下。 */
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

/* 依物件中心分列，再用同一列最小相鄰間距編行號。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grid_view(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap,
    int* row_index, int* col_index, int* sort_order,
    int* cluster_count, int* max_col,
    double* row_pitch, double* col_pitch, double* origin,
    double* object_row, double* object_col, double* cluster_row)
{
    vizion_grid_view view;
    int index;
    int cursor;
    if (!row_index || !col_index || !sort_order || !cluster_count || !max_col
        || !row_pitch || !col_pitch || !origin || !object_row || !object_col || !cluster_row)
        return -1;
    if (vizion_grid_build(rows, columns, lengths, run_count, offsets, counts, objects, width, height, gap, &view) != 0)
        return -1;
    for (index = 0; index < objects; index++) {
        row_index[index] = view.row_index[index];
        col_index[index] = view.col_index[index];
        object_row[index] = view.rows[index];
        object_col[index] = view.cols[index];
    }
    cursor = 0;
    for (index = 0; index < view.clusters; index++) {
        int slot;
        cluster_row[index] = view.cluster_row[index];
        for (slot = 0; slot < view.cluster_count_members[index]; slot++)
            sort_order[cursor++] = view.members[view.cluster_start[index] + slot];
    }
    *cluster_count = view.clusters;
    *max_col = view.max_col;
    *row_pitch = view.row_pitch;
    *col_pitch = view.pitch;
    *origin = view.origin;
    vizion_grid_free(&view);
    return 0;
}

/* 某一列缺掉的行補成矩形，列由上到下、行由左到右。 */
VIZION_EXPORT int VIZION_CALL vizion_region_missing_cell(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int miss_cap, int* miss_count)
{
    vizion_grid_view view;
    uint8_t* mask = 0;
    uint8_t* present = 0;
    int cluster;
    int cursor = 0;
    int kept = 0;
    int writing = out_rows && out_columns && out_lengths;
    if (!written || !miss_count)
        return -1;
    *written = 0;
    *miss_count = 0;
    if (vizion_grid_build(rows, columns, lengths, run_count, offsets, counts, objects, width, height, gap, &view) != 0)
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    present = (uint8_t*)calloc((size_t)view.max_col + 1, 1);
    if (!mask || !present) {
        free(mask);
        free(present);
        vizion_grid_free(&view);
        return -1;
    }
    for (cluster = 0; cluster < view.clusters; cluster++) {
        int slot;
        int column;
        memset(present, 0, (size_t)view.max_col + 1);
        for (slot = 0; slot < view.cluster_count_members[cluster]; slot++) {
            int object = view.members[view.cluster_start[cluster] + slot];
            int label = view.col_index[object];
            if (label >= 1 && label <= view.max_col)
                present[label] = 1;
        }
        for (column = 1; column <= view.max_col; column++) {
            int need = 0;
            int code;
            double center_col;
            if (present[column] || view.pitch <= 1e-6)
                continue;
            center_col = view.origin + (double)(column - 1) * view.pitch;
            if (vizion_cell_mask(&view, view.cluster_row[cluster], center_col, mask) != 0) {
                free(mask);
                free(present);
                vizion_grid_free(&view);
                return -1;
            }
            if (vizion_mask_area(mask, width * height) < 1)
                continue;
            code = vizion_threshold_runs(mask, width, height, 1, 255, 0, 0, 0, 0, &need);
            if (code != 0) {
                free(mask);
                free(present);
                vizion_grid_free(&view);
                return code;
            }
            if (writing) {
                if (need > capacity - cursor) {
                    free(mask);
                    free(present);
                    vizion_grid_free(&view);
                    return -2;
                }
                code = vizion_threshold_runs(mask, width, height, 1, 255,
                    out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
                if (code != 0) {
                    free(mask);
                    free(present);
                    vizion_grid_free(&view);
                    return code;
                }
            }
            if (out_offsets && out_counts) {
                if (kept >= miss_cap) {
                    free(mask);
                    free(present);
                    vizion_grid_free(&view);
                    return -2;
                }
                out_offsets[kept] = cursor;
                out_counts[kept] = need;
            }
            cursor += need;
            kept++;
        }
    }
    *written = cursor;
    *miss_count = kept;
    free(mask);
    free(present);
    vizion_grid_free(&view);
    return 0;
}

/* 像素值寫成行號，後面的物件蓋掉重疊處。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grid_label(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap, uint8_t* label)
{
    vizion_grid_view view;
    uint8_t* mask = 0;
    int index;
    int pixel;
    if (!label)
        return -1;
    if (vizion_grid_build(rows, columns, lengths, run_count, offsets, counts, objects, width, height, gap, &view) != 0)
        return -1;
    if (view.max_col > 255) {
        vizion_grid_free(&view);
        return -1;
    }
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask) {
        vizion_grid_free(&view);
        return -1;
    }
    memset(label, 0, (size_t)width * (size_t)height);
    for (index = 0; index < objects; index++) {
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        for (pixel = 0; pixel < width * height; pixel++) {
            if (mask[pixel])
                label[pixel] = (uint8_t)view.col_index[index];
        }
    }
    free(mask);
    vizion_grid_free(&view);
    return 0;
}

/* 自我檢查用的閉區間矩形行程。 */
static void vizion_add_rect(int* rows, int* columns, int* lengths, int* cursor, int row1, int col1, int row2, int col2)
{
    int row;
    for (row = row1; row <= row2; row++) {
        rows[*cursor] = row;
        columns[*cursor] = col1;
        lengths[*cursor] = col2 - col1 + 1;
        (*cursor)++;
    }
}

/* 格子自我檢查：對過 2x3 缺格、單點、細線、偶數中位數與 .5 取偶。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grid_selftest(void)
{
    int rows[32];
    int cols[32];
    int lens[32];
    int offsets[8];
    int counts[8];
    int cursor = 0;
    int row_index[8];
    int col_index[8];
    int sort_order[8];
    int clusters = 0;
    int max_col = 0;
    double row_pitch = 0.0;
    double col_pitch = 0.0;
    double origin = 0.0;
    double object_row[8];
    double object_col[8];
    double cluster_row[8];
    offsets[0] = 0;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 10, 13, 13);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 30, 13, 33);
    counts[1] = counts[0];
    offsets[2] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 10, 50, 13, 53);
    counts[2] = counts[0];
    offsets[3] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 30, 10, 33, 13);
    counts[3] = counts[0];
    offsets[4] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 30, 50, 33, 53);
    counts[4] = counts[0];
    if (vizion_region_grid_view(rows, cols, lens, cursor, offsets, counts, 5, 80, 60, 0.0,
            row_index, col_index, sort_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
            object_row, object_col, cluster_row) != 0)
        return 1;
    if (clusters != 2 || max_col != 3 || row_pitch != 20.0 || col_pitch != 20.0)
        return 2;
    if (row_index[0] != 1 || row_index[3] != 2 || row_index[4] != 2)
        return 3;
    if (col_index[0] != 1 || col_index[1] != 2 || col_index[2] != 3 || col_index[3] != 1 || col_index[4] != 3)
        return 4;
    if (sort_order[0] != 0 || sort_order[1] != 1 || sort_order[2] != 2 || sort_order[3] != 3 || sort_order[4] != 4)
        return 5;
    if (fabs(object_row[0] - 11.5) > 1e-12 || fabs(object_col[2] - 51.5) > 1e-12)
        return 6;
    {
        int miss_rows[16];
        int miss_cols[16];
        int miss_lens[16];
        int miss_offsets[4];
        int miss_counts[4];
        int written = 0;
        int miss_n = 0;
        uint8_t label[80 * 60];
        if (vizion_region_missing_cell(rows, cols, lens, cursor, offsets, counts, 5, 80, 60, 0.0,
                0, 0, 0, 0, &written, 0, 0, 0, &miss_n) != 0)
            return 7;
        if (miss_n != 1 || written != 4)
            return 8;
        if (vizion_region_missing_cell(rows, cols, lens, cursor, offsets, counts, 5, 80, 60, 0.0,
                miss_rows, miss_cols, miss_lens, written, &written, miss_offsets, miss_counts, 4, &miss_n) != 0)
            return 9;
        if (miss_n != 1 || miss_rows[0] != 30 || miss_cols[0] != 30 || miss_lens[0] != 4)
            return 10;
        if (vizion_region_grid_label(rows, cols, lens, cursor, offsets, counts, 5, 80, 60, 0.0, label) != 0)
            return 11;
        if (label[11 * 80 + 11] != 1 || label[11 * 80 + 31] != 2 || label[31 * 80 + 51] != 3 || label[31 * 80 + 31] != 0)
            return 12;
    }
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_row[1];
        int one_col[1];
        int one_order[1];
        double one_orow[1];
        double one_ocol[1];
        double one_crow[1];
        if (vizion_region_grid_view(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8, 0.0,
                one_row, one_col, one_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                one_orow, one_ocol, one_crow) != 0)
            return 13;
        if (clusters != 1 || max_col != 1 || row_pitch != 0.0 || col_pitch != 0.0 || one_row[0] != 1 || one_col[0] != 1)
            return 14;
        if (one_orow[0] != 3.0 || one_ocol[0] != 3.0)
            return 15;
    }
    {
        int line_rows[1] = {5};
        int line_cols[1] = {2};
        int line_lens[1] = {8};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_row[1];
        int one_col[1];
        int one_order[1];
        double one_orow[1];
        double one_ocol[1];
        double one_crow[1];
        if (vizion_region_grid_view(line_rows, line_cols, line_lens, 1, one_offsets, one_counts, 1, 20, 20, 0.0,
                one_row, one_col, one_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                one_orow, one_ocol, one_crow) != 0)
            return 16;
        if (one_orow[0] != 5.0 || fabs(one_ocol[0] - 5.5) > 1e-12)
            return 17;
    }
    {
        int even_rows[8];
        int even_cols[8];
        int even_lens[8];
        int even_offsets[2];
        int even_counts[2];
        int even_cursor = 0;
        int even_row[2];
        int even_col[2];
        int even_order[2];
        double even_orow[2];
        double even_ocol[2];
        double even_crow[2];
        even_offsets[0] = 0;
        vizion_add_rect(even_rows, even_cols, even_lens, &even_cursor, 0, 0, 2, 2);
        even_counts[0] = even_cursor;
        even_offsets[1] = even_cursor;
        vizion_add_rect(even_rows, even_cols, even_lens, &even_cursor, 10, 0, 13, 2);
        even_counts[1] = even_cursor - even_offsets[1];
        /* 高度 3 與 4，中位數 3.5。列差 9 大於 3.5，分成兩列。 */
        if (vizion_region_grid_view(even_rows, even_cols, even_lens, even_cursor, even_offsets, even_counts, 2, 80, 60, 0.0,
                even_row, even_col, even_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                even_orow, even_ocol, even_crow) != 0)
            return 18;
        if (clusters != 2 || even_row[0] != 1 || even_row[1] != 2)
            return 19;
    }
    {
        int bank_rows[3] = {1, 1, 1};
        int bank_cols[3] = {0, 2, 5};
        int bank_lens[3] = {1, 1, 1};
        int bank_offsets[3] = {0, 1, 2};
        int bank_counts[3] = {1, 1, 1};
        int bank_row[3];
        int bank_col[3];
        int bank_order[3];
        double bank_orow[3];
        double bank_ocol[3];
        double bank_crow[3];
        /* (5-0)/2 = 2.5，Python round 取偶數成 2，行號是 3。 */
        if (vizion_region_grid_view(bank_rows, bank_cols, bank_lens, 3, bank_offsets, bank_counts, 3, 10, 10, 0.0,
                bank_row, bank_col, bank_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                bank_orow, bank_ocol, bank_crow) != 0)
            return 20;
        if (col_pitch != 2.0 || bank_col[0] != 1 || bank_col[1] != 2 || bank_col[2] != 3)
            return 21;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        int one_row[1];
        int one_col[1];
        int one_order[1];
        double one_orow[1];
        double one_ocol[1];
        double one_crow[1];
        if (vizion_region_grid_view(rows, cols, lens, 0, empty_offsets, empty_counts, 1, 80, 60, 0.0,
                one_row, one_col, one_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                one_orow, one_ocol, one_crow) == 0)
            return 22;
        if (vizion_region_grid_view(rows, cols, lens, cursor, offsets, counts, 5, 80, 60, -1.0,
                row_index, col_index, sort_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                object_row, object_col, cluster_row) == 0)
            return 23;
        if (vizion_region_grid_view(0, 0, 0, 0, 0, 0, 0, 80, 60, 0.0,
                row_index, col_index, sort_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                object_row, object_col, cluster_row) == 0)
            return 24;
        if (vizion_region_grid_label(rows, cols, lens, cursor, offsets, counts, 5, 80, 60, 0.0, 0) == 0)
            return 25;
    }
    {
        int oob_rows[6];
        int oob_cols[6];
        int oob_lens[6];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        int one_row[1];
        int one_col[1];
        int one_order[1];
        double one_orow[1];
        double one_ocol[1];
        double one_crow[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        vizion_add_rect(oob_rows, oob_cols, oob_lens, &oob_cursor, 10, 10, 13, 13);
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_grid_view(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 80, 60, 0.0,
                one_row, one_col, one_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                one_orow, one_ocol, one_crow) != 0)
            return 26;
        if (fabs(one_orow[0] - 11.5) > 1e-12 || fabs(one_ocol[0] - 11.5) > 1e-12)
            return 27;
    }
    {
        int stay_rows[8];
        int stay_cols[8];
        int stay_lens[8];
        int stay_offsets[2];
        int stay_counts[2];
        int stay_cursor = 0;
        int stay_row[2];
        int stay_col[2];
        int stay_order[2];
        double stay_orow[2];
        double stay_ocol[2];
        double stay_crow[2];
        stay_offsets[0] = 0;
        vizion_add_rect(stay_rows, stay_cols, stay_lens, &stay_cursor, 10, 10, 13, 13);
        stay_counts[0] = stay_cursor;
        stay_offsets[1] = stay_cursor;
        vizion_add_rect(stay_rows, stay_cols, stay_lens, &stay_cursor, 14, 10, 17, 13);
        stay_counts[1] = stay_cursor - stay_offsets[1];
        /* 列差剛好等於高度 4，不算換列。 */
        if (vizion_region_grid_view(stay_rows, stay_cols, stay_lens, stay_cursor, stay_offsets, stay_counts, 2, 80, 60, 0.0,
                stay_row, stay_col, stay_order, &clusters, &max_col, &row_pitch, &col_pitch, &origin,
                stay_orow, stay_ocol, stay_crow) != 0)
            return 28;
        if (clusters != 1 || stay_row[0] != 1 || stay_row[1] != 1)
            return 29;
    }
    return 0;
}
