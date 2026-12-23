#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 凸包缺口。凸包填色、距離、連通與掃描走純量，避免次序漂移。 */

enum { VIZION_XY_SHIFT = 16, VIZION_XY_ONE = 1 << VIZION_XY_SHIFT };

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

static void vizion_plot_mask(uint8_t* mask, int width, int height, int column, int row)
{
    if ((unsigned)row < (unsigned)height && (unsigned)column < (unsigned)width)
        mask[(size_t)row * (size_t)width + column] = 255;
}

/* 和 OpenCV LineIterator 的 8 連通、由左到右走法相同。 */
static void vizion_cv_line8(uint8_t* mask, int width, int height, int x1, int y1, int x2, int y2)
{
    int delta_x = 1;
    int delta_y = 1;
    int dx = x2 - x1;
    int dy = y2 - y1;
    int err;
    int plus_delta;
    int minus_delta;
    int plus_step;
    int minus_step;
    int plus_shift;
    int minus_shift;
    int count;
    int vert;
    int step;
    int px;
    int py;
    if (dx < 0) {
        dx = -dx;
        dy = -dy;
        x1 = x2;
        y1 = y2;
    }
    if (dy < 0) {
        dy = -dy;
        delta_y = -1;
    }
    vert = dy > dx;
    if (vert) {
        int swap = dx;
        dx = dy;
        dy = swap;
        swap = delta_x;
        delta_x = delta_y;
        delta_y = swap;
    }
    err = dx - (dy + dy);
    plus_delta = dx + dx;
    minus_delta = -(dy + dy);
    minus_shift = delta_x;
    plus_shift = 0;
    minus_step = 0;
    plus_step = delta_y;
    count = dx + 1;
    if (vert) {
        int swap = plus_step;
        plus_step = plus_shift;
        plus_shift = swap;
        swap = minus_step;
        minus_step = minus_shift;
        minus_shift = swap;
    }
    px = x1;
    py = y1;
    for (step = 0; step < count; step++) {
        int take = err < 0 ? -1 : 0;
        vizion_plot_mask(mask, width, height, px, py);
        err += minus_delta + (plus_delta & take);
        px += minus_shift + (plus_shift & take);
        py += minus_step + (plus_step & take);
    }
}

/* 和 cv2.fillConvexPoly(..., LINE_8) 相同：先畫邊，再逐列填內部。頂點是列、行。 */
static void vizion_fill_convex(uint8_t* mask, int width, int height, const int* rows, const int* columns, int npts)
{
    struct {
        int idx;
        int di;
        int64_t x;
        int64_t dx;
        int ye;
    } edge[2];
    int i;
    int y;
    int imin = 0;
    int edges = npts;
    int xmin;
    int xmax;
    int ymin;
    int ymax;
    int p0x;
    int p0y;
    const int delta1 = VIZION_XY_ONE >> 1;
    const int delta2 = VIZION_XY_ONE >> 1;
    if (npts < 1)
        return;
    p0x = columns[npts - 1];
    p0y = rows[npts - 1];
    xmin = xmax = columns[0];
    ymin = ymax = rows[0];
    for (i = 0; i < npts; i++) {
        int px = columns[i];
        int py = rows[i];
        if (py < ymin) {
            ymin = py;
            imin = i;
        }
        if (py > ymax)
            ymax = py;
        if (px > xmax)
            xmax = px;
        if (px < xmin)
            xmin = px;
        vizion_cv_line8(mask, width, height, p0x, p0y, px, py);
        p0x = px;
        p0y = py;
    }
    if (npts < 3 || xmax < 0 || ymax < 0 || xmin >= width || ymin >= height)
        return;
    if (ymax > height - 1)
        ymax = height - 1;
    edge[0].idx = edge[1].idx = imin;
    edge[0].ye = edge[1].ye = y = ymin;
    edge[0].di = 1;
    edge[1].di = npts - 1;
    edge[0].x = edge[1].x = -VIZION_XY_ONE;
    edge[0].dx = edge[1].dx = 0;
    do {
        if (y < ymax || y == ymin) {
            for (i = 0; i < 2; i++) {
                if (y >= edge[i].ye) {
                    int idx0 = edge[i].idx;
                    int di = edge[i].di;
                    int idx = idx0 + di;
                    int ty = 0;
                    if (idx >= npts)
                        idx -= npts;
                    for (; edges-- > 0;) {
                        ty = rows[idx];
                        if (ty > y) {
                            int64_t xs = columns[idx0];
                            int64_t xe = columns[idx];
                            xs <<= VIZION_XY_SHIFT;
                            xe <<= VIZION_XY_SHIFT;
                            edge[i].ye = ty;
                            edge[i].dx = ((xe - xs) * 2 + ((int64_t)ty - y)) / (2 * ((int64_t)ty - y));
                            edge[i].x = xs;
                            edge[i].idx = idx;
                            break;
                        }
                        idx0 = idx;
                        idx += di;
                        if (idx >= npts)
                            idx -= npts;
                    }
                }
            }
        }
        if (edges < 0)
            break;
        if (y >= 0) {
            int left = 0;
            int right = 1;
            int xx1;
            int xx2;
            if (edge[0].x > edge[1].x) {
                left = 1;
                right = 0;
            }
            xx1 = (int)((edge[left].x + delta1) >> VIZION_XY_SHIFT);
            xx2 = (int)((edge[right].x + delta2) >> VIZION_XY_SHIFT);
            if (xx2 >= 0 && xx1 < width) {
                int col;
                if (xx1 < 0)
                    xx1 = 0;
                if (xx2 >= width)
                    xx2 = width - 1;
                for (col = xx1; col <= xx2; col++)
                    vizion_plot_mask(mask, width, height, col, y);
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
    } while (++y <= ymax);
}

static int vizion_build_hull(const int* rows, const int* columns, int point_count, int* hull_rows, int* hull_cols, int hull_cap, int* hull_count)
{
    int* indices;
    int i;
    int count = 0;
    if (point_count < 1)
        return -1;
    indices = (int*)malloc((size_t)point_count * sizeof(int));
    if (!indices)
        return -1;
    for (i = 0; i < point_count; i++)
        indices[i] = i;
    for (i = 0; i < point_count - 1; i++) {
        int best = i;
        int j;
        for (j = i + 1; j < point_count; j++) {
            if (columns[indices[j]] < columns[indices[best]]
                || (columns[indices[j]] == columns[indices[best]] && rows[indices[j]] < rows[indices[best]]))
                best = j;
        }
        if (best != i) {
            int tmp = indices[i];
            indices[i] = indices[best];
            indices[best] = tmp;
        }
    }
    for (i = 0; i < point_count; i++) {
        int px = columns[indices[i]];
        int py = rows[indices[i]];
        while (count >= 2) {
            int ax = hull_cols[count - 2];
            int ay = hull_rows[count - 2];
            int bx = hull_cols[count - 1];
            int by = hull_rows[count - 1];
            long long cross = (long long)(bx - ax) * (py - ay) - (long long)(by - ay) * (px - ax);
            if (cross <= 0)
                count--;
            else
                break;
        }
        if (count >= hull_cap) {
            free(indices);
            return -1;
        }
        hull_rows[count] = py;
        hull_cols[count] = px;
        count++;
    }
    {
        int lower = count;
        for (i = point_count - 2; i >= 0; i--) {
            int px = columns[indices[i]];
            int py = rows[indices[i]];
            while (count > lower) {
                int ax = hull_cols[count - 2];
                int ay = hull_rows[count - 2];
                int bx = hull_cols[count - 1];
                int by = hull_rows[count - 1];
                long long cross = (long long)(bx - ax) * (py - ay) - (long long)(by - ay) * (px - ax);
                if (cross <= 0)
                    count--;
                else
                    break;
            }
            if (count >= hull_cap) {
                free(indices);
                return -1;
            }
            hull_rows[count] = py;
            hull_cols[count] = px;
            count++;
        }
        if (count > 1)
            count--;
    }
    free(indices);
    *hull_count = count;
    return 0;
}

static int vizion_convex_mask(const uint8_t* object, int width, int height, uint8_t* hull)
{
    int pixels = width * height;
    int* rows;
    int* cols;
    int* hull_rows;
    int* hull_cols;
    int point_count = 0;
    int hull_count = 0;
    int index;
    memset(hull, 0, (size_t)pixels);
    rows = (int*)malloc((size_t)pixels * sizeof(int));
    cols = (int*)malloc((size_t)pixels * sizeof(int));
    hull_rows = (int*)malloc((size_t)(pixels + 2) * sizeof(int));
    hull_cols = (int*)malloc((size_t)(pixels + 2) * sizeof(int));
    if (!rows || !cols || !hull_rows || !hull_cols) {
        free(rows);
        free(cols);
        free(hull_rows);
        free(hull_cols);
        return -1;
    }
    for (index = 0; index < pixels; index++) {
        if (!object[index])
            continue;
        rows[point_count] = index / width;
        cols[point_count] = index % width;
        point_count++;
    }
    if (point_count < 1) {
        free(rows);
        free(cols);
        free(hull_rows);
        free(hull_cols);
        return -1;
    }
    if (vizion_build_hull(rows, cols, point_count, hull_rows, hull_cols, pixels + 2, &hull_count) != 0 || hull_count < 1) {
        free(rows);
        free(cols);
        free(hull_rows);
        free(hull_cols);
        return -1;
    }
    vizion_fill_convex(hull, width, height, hull_rows, hull_cols, hull_count);
    free(rows);
    free(cols);
    free(hull_rows);
    free(hull_cols);
    return 0;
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

static void vizion_hull_depth(const uint8_t* hull, int width, int height, int metric, float* dist)
{
    int pixels = width * height;
    int index;
    for (index = 0; index < pixels; index++)
        dist[index] = hull[index] ? FLT_MAX : 0.0f;
    vizion_run_dt(dist, width, height, metric);
}

static int vizion_fg(const uint8_t* mask, int width, int height, int row, int column)
{
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return 0;
    return mask[(size_t)row * (size_t)width + column] != 0;
}

static int vizion_blocks_touch(const uint8_t* mask, int width, int height, int row1, int col1, int row2, int col2)
{
    int y1;
    int x1;
    int y2;
    int x2;
    for (y1 = row1; y1 <= row1 + 1; y1++) {
        for (x1 = col1; x1 <= col1 + 1; x1++) {
            if (!vizion_fg(mask, width, height, y1, x1))
                continue;
            for (y2 = row2; y2 <= row2 + 1; y2++) {
                for (x2 = col2; x2 <= col2 + 1; x2++) {
                    int dy;
                    int dx;
                    if (!vizion_fg(mask, width, height, y2, x2))
                        continue;
                    dy = y1 - y2;
                    dx = x1 - x2;
                    if (dy < 0)
                        dy = -dy;
                    if (dx < 0)
                        dx = -dx;
                    if (dy <= 1 && dx <= 1 && (dy != 0 || dx != 0))
                        return 1;
                }
            }
        }
    }
    return 0;
}

static int vizion_find_root(const int* parent, int index)
{
    int root = index;
    while (parent[root] < root)
        root = parent[root];
    return root;
}

static void vizion_set_root(int* parent, int index, int root)
{
    while (parent[index] < index) {
        int next = parent[index];
        parent[index] = root;
        index = next;
    }
    parent[index] = root;
}

static int vizion_set_union(int* parent, int left, int right)
{
    int root = vizion_find_root(parent, left);
    if (left != right) {
        int root_right = vizion_find_root(parent, right);
        if (root > root_right)
            root = root_right;
        vizion_set_root(parent, right, root);
    }
    vizion_set_root(parent, left, root);
    return root;
}

/* 和 OpenCV 5 預設的 Spaghetti 8 連通相同：2×2 區塊建樹，標號不保證列優先。 */
static int vizion_label_missing(const uint8_t* missing, int width, int height, int* labels)
{
    int pixels = width * height;
    int block_rows = (height + 1) / 2;
    int block_cols = (width + 1) / 2;
    int parent_len;
    int* parent;
    int* block_labels;
    int unique = 1;
    int row;
    int col;
    int index;
    int next = 1;
    if (block_rows > 0 && block_cols > INT_MAX / block_rows)
        return -1;
    parent_len = block_rows * block_cols + 1;
    parent = (int*)malloc((size_t)parent_len * sizeof(int));
    block_labels = (int*)calloc((size_t)pixels, sizeof(int));
    if (!parent || !block_labels) {
        free(parent);
        free(block_labels);
        return -1;
    }
    memset(labels, 0, (size_t)pixels * sizeof(int));
    for (row = 0; row < height; row += 2) {
        for (col = 0; col < width; col += 2) {
            int has = vizion_fg(missing, width, height, row, col)
                || vizion_fg(missing, width, height, row, col + 1)
                || vizion_fg(missing, width, height, row + 1, col)
                || vizion_fg(missing, width, height, row + 1, col + 1);
            int neigh[4];
            int nneigh = 0;
            int lab;
            int at = row * width + col;
            if (!has) {
                block_labels[at] = 0;
                continue;
            }
            if (row >= 2 && col >= 2 && block_labels[(row - 2) * width + (col - 2)] > 0
                && vizion_blocks_touch(missing, width, height, row, col, row - 2, col - 2))
                neigh[nneigh++] = block_labels[(row - 2) * width + (col - 2)];
            if (row >= 2 && block_labels[(row - 2) * width + col] > 0
                && vizion_blocks_touch(missing, width, height, row, col, row - 2, col))
                neigh[nneigh++] = block_labels[(row - 2) * width + col];
            if (row >= 2 && col + 2 < width && block_labels[(row - 2) * width + (col + 2)] > 0
                && vizion_blocks_touch(missing, width, height, row, col, row - 2, col + 2))
                neigh[nneigh++] = block_labels[(row - 2) * width + (col + 2)];
            if (col >= 2 && block_labels[row * width + (col - 2)] > 0
                && vizion_blocks_touch(missing, width, height, row, col, row, col - 2))
                neigh[nneigh++] = block_labels[row * width + (col - 2)];
            if (nneigh == 0) {
                if (unique >= parent_len) {
                    free(parent);
                    free(block_labels);
                    return -1;
                }
                block_labels[at] = unique;
                parent[unique] = unique;
                unique++;
            } else {
                lab = neigh[0];
                for (index = 1; index < nneigh; index++)
                    lab = vizion_set_union(parent, lab, neigh[index]);
                block_labels[at] = lab;
            }
        }
    }
    for (index = 1; index < unique; index++) {
        if (parent[index] < index)
            parent[index] = parent[parent[index]];
        else {
            parent[index] = next;
            next++;
        }
    }
    for (row = 0; row < height; row += 2) {
        for (col = 0; col < width; col += 2) {
            int lab = block_labels[row * width + col];
            int y;
            int x;
            if (lab > 0)
                lab = parent[lab];
            for (y = row; y <= row + 1; y++) {
                for (x = col; x <= col + 1; x++) {
                    if ((unsigned)y >= (unsigned)height || (unsigned)x >= (unsigned)width)
                        continue;
                    labels[y * width + x] = missing[y * width + x] ? lab : 0;
                }
            }
        }
    }
    free(parent);
    free(block_labels);
    return next - 1;
}

static int vizion_defect_collect(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double min_depth, int metric,
    uint8_t** missing_out, int** labels_out, float** dist_out, int* label_count)
{
    uint8_t* object = 0;
    uint8_t* hull = 0;
    uint8_t* missing = 0;
    int* labels = 0;
    float* dist = 0;
    int pixels;
    int index;
    int outside = 0;
    int code = -1;
    if (!vizion_canvas_ok(width, height) || !vizion_metric_ok(metric) || !vizion_runs_ok(rows, columns, lengths, count) || count < 1)
        return -1;
    if (!(min_depth >= 0.0) || min_depth > 1.0e300)
        return -1;
    pixels = width * height;
    object = (uint8_t*)malloc((size_t)pixels);
    hull = (uint8_t*)malloc((size_t)pixels);
    missing = (uint8_t*)malloc((size_t)pixels);
    labels = (int*)malloc((size_t)pixels * sizeof(int));
    dist = (float*)malloc((size_t)pixels * sizeof(float));
    if (!object || !hull || !missing || !labels || !dist)
        goto done;
    vizion_fill_mask(object, width, height, rows, columns, lengths, count);
    if (vizion_mask_area(object, pixels) == 0)
        goto done;
    if (vizion_convex_mask(object, width, height, hull) != 0)
        goto done;
    for (index = 0; index < pixels; index++) {
        missing[index] = (hull[index] && !object[index]) ? 255 : 0;
        if (!hull[index])
            outside = 1;
    }
    *label_count = 0;
    if (vizion_mask_area(missing, pixels) == 0 || !outside) {
        memset(labels, 0, (size_t)pixels * sizeof(int));
        memset(dist, 0, (size_t)pixels * sizeof(float));
    } else {
        vizion_hull_depth(hull, width, height, metric, dist);
        *label_count = vizion_label_missing(missing, width, height, labels);
        if (*label_count < 0)
            goto done;
    }
    *missing_out = missing;
    *labels_out = labels;
    *dist_out = dist;
    missing = 0;
    labels = 0;
    dist = 0;
    code = 0;
done:
    free(object);
    free(hull);
    free(missing);
    free(labels);
    free(dist);
    return code;
}

static int vizion_defect_measure(const uint8_t* missing, const int* labels, const float* dist, int pixels, int width, int label, double* depth, int* row, int* column)
{
    int index;
    int best = -1;
    for (index = 0; index < pixels; index++) {
        if (!missing[index] || labels[index] != label)
            continue;
        if (best < 0 || dist[index] > dist[best])
            best = index;
    }
    if (best < 0)
        return -1;
    *depth = dist[best];
    *row = best / width;
    *column = best % width;
    return 0;
}

/* 留下凸包補不上、而且深度達到下限的缺口。每個缺口各自一段行程。 */
int vizion_region_defects(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double min_depth, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* offsets, int* counts, int defect_cap, int* defect_count,
    double* depths, int* point_rows, int* point_columns)
{
    uint8_t* missing = 0;
    int* labels = 0;
    float* dist = 0;
    uint8_t* piece = 0;
    int label_count = 0;
    int pixels;
    int label;
    int kept = 0;
    int run_total = 0;
    int writing;
    int code = -1;
    if (!written || !defect_count)
        return -1;
    if (capacity < 0 || defect_cap < 0)
        return -1;
    if (vizion_defect_collect(rows, columns, lengths, count, width, height, min_depth, metric, &missing, &labels, &dist, &label_count) != 0)
        return -1;
    pixels = width * height;
    piece = (uint8_t*)malloc((size_t)pixels);
    if (!piece)
        goto done;
    writing = out_rows && out_columns && out_lengths;
    for (label = 1; label <= label_count; label++) {
        double depth;
        int point_row;
        int point_col;
        int need = 0;
        int index;
        if (vizion_defect_measure(missing, labels, dist, pixels, width, label, &depth, &point_row, &point_col) != 0)
            goto done;
        if (depth + 1.0e-6 < min_depth)
            continue;
        for (index = 0; index < pixels; index++)
            piece[index] = (missing[index] && labels[index] == label) ? 255 : 0;
        if (vizion_threshold_runs(piece, width, height, 1, 255, 0, 0, 0, 0, &need) != 0)
            goto done;
        if (writing) {
            if (!offsets || !counts || !depths || !point_rows || !point_columns)
                goto done;
            if (kept >= defect_cap || need < 0 || run_total > capacity || need > capacity - run_total) {
                kept++;
                run_total += need;
                continue;
            }
            if (vizion_threshold_runs(piece, width, height, 1, 255, out_rows + run_total, out_columns + run_total, out_lengths + run_total, need, &need) != 0)
                goto done;
            offsets[kept] = run_total;
            counts[kept] = need;
            depths[kept] = depth;
            point_rows[kept] = point_row;
            point_columns[kept] = point_col;
        }
        kept++;
        if (run_total > INT_MAX - need)
            goto done;
        run_total += need;
    }
    *defect_count = kept;
    *written = run_total;
    if (!writing)
        code = 0;
    else if (kept > defect_cap || run_total > capacity)
        code = -2;
    else
        code = 0;
done:
    free(missing);
    free(labels);
    free(dist);
    free(piece);
    return code;
}

/* 自測缺口面積、深度、最深點、孔洞與退化外形。 */
int vizion_region_defect_selftest(void)
{
    int rows[30];
    int cols[30];
    int lens[30];
    int out_rows[64];
    int out_cols[64];
    int out_lens[64];
    int offsets[4];
    int counts[4];
    double depths[4];
    int point_rows[4];
    int point_cols[4];
    int written;
    int defects;
    int i;
    int cursor = 0;
    for (i = 10; i <= 39; i++) {
        rows[cursor] = i;
        cols[cursor] = 10;
        lens[cursor] = (i >= 20 && i <= 29) ? 20 : 30;
        cursor++;
    }
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 1.0, 1, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) != 0 || defects != 1 || written != 10)
        return 1;
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 1.0, 1, out_rows, out_cols, out_lens, 64, &written, offsets, counts, 4, &defects, depths, point_rows, point_cols) != 0)
        return 2;
    if (defects != 1 || counts[0] != 10 || depths[0] != 10.0 || point_rows[0] != 20 || point_cols[0] != 30)
        return 3;
    if (out_rows[0] != 20 || out_cols[0] != 30 || out_lens[0] != 10)
        return 4;
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 10.0001, 1, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) != 0 || defects != 0)
        return 5;
    {
        int plain_rows[10] = {45, 46, 47, 48, 49, 50, 51, 52, 53, 54};
        int plain_cols[10] = {45, 45, 45, 45, 45, 45, 45, 45, 45, 45};
        int plain_lens[10] = {10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
        if (vizion_region_defects(plain_rows, plain_cols, plain_lens, 10, 80, 60, 1.0, 1, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) != 0 || defects != 0)
            return 6;
    }
    {
        int corner_rows[20];
        int corner_cols[20];
        int corner_lens[20];
        int n = 0;
        for (i = 10; i <= 29; i++) {
            corner_rows[n] = i;
            corner_cols[n] = 50;
            corner_lens[n] = (i >= 10 && i <= 14) ? 15 : 20;
            n++;
        }
        if (vizion_region_defects(corner_rows, corner_cols, corner_lens, 20, 80, 60, 1.0, 1, out_rows, out_cols, out_lens, 64, &written, offsets, counts, 4, &defects, depths, point_rows, point_cols) != 0)
            return 7;
        if (defects != 1 || depths[0] != 4.0 || point_rows[0] != 14 || point_cols[0] != 65)
            return 8;
        {
            int area = 0;
            for (i = 0; i < written; i++)
                area += out_lens[i];
            if (area != 10)
                return 9;
        }
    }
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, -1.0, 1, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) == 0)
        return 10;
    if (vizion_region_defects(0, 0, 0, 0, 80, 60, 1.0, 1, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) == 0)
        return 11;
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 1.0, 3, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) == 0)
        return 12;
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 1.0, 1, 0, 0, 0, 0, 0, 0, 0, 0, &defects, 0, 0, 0) == 0)
        return 13;
    {
        int hole_rows[16];
        int hole_cols[16];
        int hole_lens[16];
        int n = 0;
        for (i = 2; i <= 13; i++) {
            hole_rows[n] = i;
            if (i >= 6 && i <= 9) {
                hole_cols[n] = 2;
                hole_lens[n] = 4;
                n++;
                hole_rows[n] = i;
                hole_cols[n] = 10;
                hole_lens[n] = 4;
            } else {
                hole_cols[n] = 2;
                hole_lens[n] = 12;
            }
            n++;
        }
        if (n != 16)
            return 14;
        if (vizion_region_defects(hole_rows, hole_cols, hole_lens, 16, 16, 16, 1.0, 1, out_rows, out_cols, out_lens, 64, &written, offsets, counts, 4, &defects, depths, point_rows, point_cols) != 0)
            return 15;
        if (defects != 1 || depths[0] != 6.0 || point_rows[0] != 7 || point_cols[0] != 7)
            return 16;
        {
            int area = 0;
            for (i = 0; i < written; i++)
                area += out_lens[i];
            if (area != 16)
                return 17;
        }
    }
    {
        int point_row = 3;
        int point_col = 3;
        int point_len = 1;
        if (vizion_region_defects(&point_row, &point_col, &point_len, 1, 8, 8, 0.0, 0, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) != 0 || defects != 0)
            return 18;
    }
    {
        int line_row = 4;
        int line_col = 1;
        int line_len = 8;
        if (vizion_region_defects(&line_row, &line_col, &line_len, 1, 10, 10, 0.0, 0, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) != 0 || defects != 0)
            return 19;
    }
    {
        int diag_rows[2] = {1, 3};
        int diag_cols[2] = {1, 3};
        int diag_lens[2] = {1, 1};
        if (vizion_region_defects(diag_rows, diag_cols, diag_lens, 2, 8, 8, 0.0, 0, out_rows, out_cols, out_lens, 64, &written, offsets, counts, 4, &defects, depths, point_rows, point_cols) != 0)
            return 20;
        if (defects != 1 || depths[0] != 1.0 || point_rows[0] != 2 || point_cols[0] != 2 || written != 1)
            return 21;
    }
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 1.0, 2, out_rows, out_cols, out_lens, 64, &written, offsets, counts, 4, &defects, depths, point_rows, point_cols) != 0)
        return 22;
    if (defects != 1 || depths[0] != 10.0 || point_rows[0] != 20 || point_cols[0] != 30)
        return 23;
    if (vizion_region_defects(rows, cols, lens, 30, 80, 60, 1.0, 1, out_rows, out_cols, out_lens, 1, &written, offsets, counts, 4, &defects, depths, point_rows, point_cols) != -2)
        return 24;
    if (vizion_region_defects(rows, cols, lens, 30, 0, 60, 1.0, 1, 0, 0, 0, 0, &written, 0, 0, 0, &defects, 0, 0, 0) == 0)
        return 25;
    return 0;
}
