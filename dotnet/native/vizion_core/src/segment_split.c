#include "vizion_core.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 連通標號、分水嶺佇列與盆地合併固定走純量，避免向量化改掉掃描與先進先出順序。 */

#define VIZION_WS_IN_QUEUE (-2)
#define VIZION_WS_LINE (-1)
#define VIZION_WS_QUEUES 256

typedef struct VizWsNode {
    int next;
    int mask_ofs;
    int img_ofs;
} VizWsNode;

typedef struct VizWsQueue {
    int first;
    int last;
} VizWsQueue;

/* 檢查寬高乘積不會溢位，並回傳像素數。 */
static int split_pixels(int width, int height, int* pixels)
{
    if (width < 1 || height < 1 || !pixels)
        return -1;
    if (width > INT_MAX / height)
        return -1;
    *pixels = width * height;
    return 0;
}

/* 聯集查詢的路徑壓縮。 */
static int split_find(int* parent, int index)
{
    int root = index;
    while (parent[root] != root)
        root = parent[root];
    while (parent[index] != index) {
        int next = parent[index];
        parent[index] = root;
        index = next;
    }
    return root;
}

/* 把兩個標號併到較小的根，維持先出現的代表。 */
static void split_union_min(int* parent, int left, int right)
{
    int root_left = split_find(parent, left);
    int root_right = split_find(parent, right);
    if (root_left == root_right)
        return;
    if (root_left < root_right)
        parent[root_right] = root_left;
    else
        parent[root_left] = root_right;
}

int vizion_ccl_bolelli(const uint8_t* mask, int width, int height, int connectivity, int32_t* labels, int* count);

/* 依 OpenCV 5 預設 connectedComponents，把前景標成 1 起算的連通物件。 */
static int split_components(const uint8_t* mask, int width, int height, int connectivity, int32_t* labels, int* count)
{
    int pixels;
    if (!mask || !labels || !count || (connectivity != 4 && connectivity != 8))
        return -1;
    if (split_pixels(width, height, &pixels) != 0)
        return -1;
    (void)pixels;
    return vizion_ccl_bolelli(mask, width, height, connectivity, labels, count);
}

/* 計算單一物件外接框，空物件回傳 0。 */
static int split_label_box(const int32_t* labels, int width, int height, int label, int* column1, int* row1, int* column2, int* row2)
{
    int row;
    int col;
    int found = 0;
    *column1 = width;
    *row1 = height;
    *column2 = -1;
    *row2 = -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            if (labels[row * width + col] != label)
                continue;
            if (!found) {
                *column1 = *column2 = col;
                *row1 = *row2 = row;
                found = 1;
            } else {
                if (col < *column1)
                    *column1 = col;
                if (col > *column2)
                    *column2 = col;
                if (row < *row1)
                    *row1 = row;
                if (row > *row2)
                    *row2 = row;
            }
        }
    }
    return found;
}

/* 外接框之間的空隙若已超過距離，就不必再算最近像素。 */
static int split_boxes_within(int left_c1, int left_r1, int left_c2, int left_r2, int right_c1, int right_r1, int right_c2, int right_r2, double distance)
{
    double gap_x = 0.0;
    double gap_y = 0.0;
    if (left_c2 < right_c1)
        gap_x = (double)(right_c1 - left_c2);
    else if (right_c2 < left_c1)
        gap_x = (double)(left_c1 - right_c2);
    if (left_r2 < right_r1)
        gap_y = (double)(right_r1 - left_r2);
    else if (right_r2 < left_r1)
        gap_y = (double)(left_r1 - right_r2);
    return hypot(gap_x, gap_y) <= distance;
}

/* 從距離圖取一個鄰點，加上 5×5 權重後保留較小值。 */
static float split_chamfer_take(const float* dist, int width, int height, int row, int column, float value, float step)
{
    float candidate;
    if ((unsigned)row >= (unsigned)height || (unsigned)column >= (unsigned)width)
        return value;
    candidate = dist[(size_t)row * (size_t)width + column] + step;
    return candidate < value ? candidate : value;
}

/* 和 cv2.distanceTransform(..., DIST_L2, 5) 相同的 5×5 倒角距離。 */
static void split_chamfer(float* dist, int width, int height)
{
    const float orthogonal = 1.0f;
    const float diagonal = 1.4f;
    const float knight = 2.1969f;
    int row;
    int col;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            float value = dist[row * width + col];
            value = split_chamfer_take(dist, width, height, row, col - 1, value, orthogonal);
            value = split_chamfer_take(dist, width, height, row, col - 2, value, orthogonal + orthogonal);
            value = split_chamfer_take(dist, width, height, row - 1, col, value, orthogonal);
            value = split_chamfer_take(dist, width, height, row - 1, col - 1, value, diagonal);
            value = split_chamfer_take(dist, width, height, row - 1, col + 1, value, diagonal);
            value = split_chamfer_take(dist, width, height, row - 1, col - 2, value, knight);
            value = split_chamfer_take(dist, width, height, row - 1, col + 2, value, knight);
            value = split_chamfer_take(dist, width, height, row - 2, col - 1, value, knight);
            value = split_chamfer_take(dist, width, height, row - 2, col + 1, value, knight);
            dist[row * width + col] = value;
        }
    }
    for (row = height - 1; row >= 0; row--) {
        for (col = width - 1; col >= 0; col--) {
            float value = dist[row * width + col];
            value = split_chamfer_take(dist, width, height, row, col + 1, value, orthogonal);
            value = split_chamfer_take(dist, width, height, row, col + 2, value, orthogonal + orthogonal);
            value = split_chamfer_take(dist, width, height, row + 1, col, value, orthogonal);
            value = split_chamfer_take(dist, width, height, row + 1, col + 1, value, diagonal);
            value = split_chamfer_take(dist, width, height, row + 1, col - 1, value, diagonal);
            value = split_chamfer_take(dist, width, height, row + 1, col + 2, value, knight);
            value = split_chamfer_take(dist, width, height, row + 1, col - 2, value, knight);
            value = split_chamfer_take(dist, width, height, row + 2, col + 1, value, knight);
            value = split_chamfer_take(dist, width, height, row + 2, col - 1, value, knight);
            dist[row * width + col] = value;
        }
    }
}

/* 距離不小於 2 時，把最近前景像素落在距離內的物件合併，順序仍依原標號。 */
static int split_merge_distance(int32_t* labels, int width, int height, int count, double distance)
{
    int objects = count - 1;
    int* parent = 0;
    int* boxes = 0;
    float** maps = 0;
    int left;
    int right;
    int index;
    int pixels = width * height;
    if (objects < 2 || !(distance >= 2.0))
        return 0;
    parent = (int*)malloc((size_t)objects * sizeof(int));
    boxes = (int*)malloc((size_t)objects * 4 * sizeof(int));
    maps = (float**)calloc((size_t)objects, sizeof(float*));
    if (!parent || !boxes || !maps) {
        free(parent);
        free(boxes);
        free(maps);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        parent[index] = index;
        if (!split_label_box(labels, width, height, index + 1, boxes + index * 4, boxes + index * 4 + 1, boxes + index * 4 + 2, boxes + index * 4 + 3)) {
            boxes[index * 4] = 0;
            boxes[index * 4 + 1] = 0;
            boxes[index * 4 + 2] = -1;
            boxes[index * 4 + 3] = -1;
        }
    }
    for (left = 0; left < objects; left++) {
        for (right = left + 1; right < objects; right++) {
            float nearest = FLT_MAX;
            int pixel;
            if (split_find(parent, left) == split_find(parent, right))
                continue;
            if (!split_boxes_within(
                    boxes[left * 4], boxes[left * 4 + 1], boxes[left * 4 + 2], boxes[left * 4 + 3],
                    boxes[right * 4], boxes[right * 4 + 1], boxes[right * 4 + 2], boxes[right * 4 + 3],
                    distance))
                continue;
            if (!maps[left]) {
                maps[left] = (float*)malloc((size_t)pixels * sizeof(float));
                if (!maps[left])
                    goto fail;
                for (pixel = 0; pixel < pixels; pixel++)
                    maps[left][pixel] = labels[pixel] == left + 1 ? 0.0f : FLT_MAX;
                split_chamfer(maps[left], width, height);
            }
            for (pixel = 0; pixel < pixels; pixel++) {
                if (labels[pixel] == right + 1 && maps[left][pixel] < nearest)
                    nearest = maps[left][pixel];
            }
            if ((double)nearest <= distance + 1e-3)
                split_union_min(parent, left, right);
        }
    }
    {
        int* remap = (int*)calloc((size_t)count, sizeof(int));
        int assigned = 0;
        if (!remap)
            goto fail;
        for (index = 0; index < objects; index++) {
            int root = split_find(parent, index);
            if (remap[root + 1] == 0) {
                assigned++;
                remap[root + 1] = assigned;
            }
            remap[index + 1] = remap[root + 1];
        }
        for (index = 0; index < pixels; index++) {
            int label = labels[index];
            if (label > 0)
                labels[index] = remap[label];
        }
        free(remap);
    }
    for (index = 0; index < objects; index++)
        free(maps[index]);
    free(maps);
    free(boxes);
    free(parent);
    return 0;
fail:
    if (maps) {
        for (index = 0; index < objects; index++)
            free(maps[index]);
    }
    free(maps);
    free(boxes);
    free(parent);
    return -1;
}

/* 把標號圖依 1 起算的順序收成行程，物件順序就是標號順序。 */
static int split_labels_to_runs(
    const int32_t* labels, int width, int height, int count,
    int* out_rows, int* out_columns, int* out_lengths, int* out_offsets, int* out_counts,
    int object_capacity, int run_capacity, int* objects, int* runs_out)
{
    int label;
    int written = 0;
    int found = 0;
    if (!labels || !objects || !runs_out || count < 1)
        return -1;
    for (label = 1; label < count; label++) {
        int row;
        int run_count = 0;
        int start_at = written;
        for (row = 0; row < height; row++) {
            int col = 0;
            while (col < width) {
                int begin;
                while (col < width && labels[row * width + col] != label)
                    col++;
                begin = col;
                while (col < width && labels[row * width + col] == label)
                    col++;
                if (col > begin) {
                    if (out_rows) {
                        if (written >= run_capacity)
                            return -1;
                        out_rows[written] = row;
                        out_columns[written] = begin;
                        out_lengths[written] = col - begin;
                    }
                    written++;
                    run_count++;
                }
            }
        }
        if (run_count == 0)
            continue;
        if (out_offsets) {
            if (found >= object_capacity)
                return -1;
            out_offsets[found] = start_at;
            out_counts[found] = run_count;
        }
        found++;
    }
    *objects = found;
    *runs_out = written;
    return 0;
}

/* 3×3 最小值，影像外依 OpenCV 侵蝕預設當成最大值，不把邊界壓低。 */
static uint8_t split_erode3(const uint8_t* gray, int width, int height, int row, int col)
{
    uint8_t value = gray[row * width + col];
    int drow;
    int dcol;
    for (drow = -1; drow <= 1; drow++) {
        int rr = row + drow;
        if ((unsigned)rr >= (unsigned)height)
            continue;
        for (dcol = -1; dcol <= 1; dcol++) {
            int cc = col + dcol;
            uint8_t sample;
            if ((unsigned)cc >= (unsigned)width)
                continue;
            sample = gray[rr * width + cc];
            if (sample < value)
                value = sample;
        }
    }
    return value;
}

/* 灰階轉成三通道後，兩點差異就是灰階絕對差。 */
static int split_gray_diff(const uint8_t* gray, int left, int right)
{
    int diff = (int)gray[left] - (int)gray[right];
    return diff < 0 ? -diff : diff;
}

/* 分水嶺節點不夠時擴充，失敗回傳 0。 */
static int split_ws_grow(VizWsNode** storage, int* capacity, int* free_node)
{
    int old = *capacity;
    int next = old == 0 ? 128 : old + old / 2;
    VizWsNode* grown;
    int index;
    if (next < old + 1)
        next = old + 128;
    grown = (VizWsNode*)realloc(*storage, (size_t)next * sizeof(VizWsNode));
    if (!grown)
        return 0;
    *storage = grown;
    if (old == 0) {
        grown[0].next = 0;
        old = 1;
    }
    for (index = old; index < next - 1; index++)
        grown[index].next = index + 1;
    grown[next - 1].next = 0;
    *capacity = next;
    *free_node = old;
    return 1;
}

/* 依 OpenCV 5 的 Meyer 分水嶺，四連通佇列由小灰階差先處理，邊界固定標成分水嶺。 */
static int split_watershed(const uint8_t* gray, int32_t* markers, int width, int height)
{
    VizWsNode* storage = 0;
    int capacity = 0;
    int free_node = 0;
    VizWsQueue queues[VIZION_WS_QUEUES];
    int active;
    int row;
    int col;
    int index;
    memset(queues, 0, sizeof(queues));
    if (width < 1 || height < 1)
        return -1;
    for (col = 0; col < width; col++) {
        markers[col] = VIZION_WS_LINE;
        markers[(height - 1) * width + col] = VIZION_WS_LINE;
    }
    for (row = 1; row < height - 1; row++) {
        markers[row * width] = VIZION_WS_LINE;
        markers[row * width + width - 1] = VIZION_WS_LINE;
        for (col = 1; col < width - 1; col++) {
            int at = row * width + col;
            int best = 256;
            int diff;
            if (markers[at] < 0)
                markers[at] = 0;
            if (markers[at] != 0)
                continue;
            if (!(markers[at - 1] > 0 || markers[at + 1] > 0 || markers[at - width] > 0 || markers[at + width] > 0))
                continue;
            if (markers[at - 1] > 0)
                best = split_gray_diff(gray, at, at - 1);
            if (markers[at + 1] > 0) {
                diff = split_gray_diff(gray, at, at + 1);
                if (diff < best)
                    best = diff;
            }
            if (markers[at - width] > 0) {
                diff = split_gray_diff(gray, at, at - width);
                if (diff < best)
                    best = diff;
            }
            if (markers[at + width] > 0) {
                diff = split_gray_diff(gray, at, at + width);
                if (diff < best)
                    best = diff;
            }
            if (!free_node && !split_ws_grow(&storage, &capacity, &free_node)) {
                free(storage);
                return -1;
            }
            index = free_node;
            free_node = storage[free_node].next;
            storage[index].next = 0;
            storage[index].mask_ofs = at;
            storage[index].img_ofs = at;
            if (queues[best].last)
                storage[queues[best].last].next = index;
            else
                queues[best].first = index;
            queues[best].last = index;
            markers[at] = VIZION_WS_IN_QUEUE;
        }
    }
    for (active = 0; active < VIZION_WS_QUEUES; active++) {
        if (queues[active].first)
            break;
    }
    if (active == VIZION_WS_QUEUES) {
        free(storage);
        return 0;
    }
    for (;;) {
        int node;
        int at;
        int lab = 0;
        int neighbor;
        if (queues[active].first == 0) {
            for (index = active + 1; index < VIZION_WS_QUEUES; index++) {
                if (queues[index].first)
                    break;
            }
            if (index == VIZION_WS_QUEUES)
                break;
            active = index;
        }
        node = queues[active].first;
        queues[active].first = storage[node].next;
        if (!storage[node].next)
            queues[active].last = 0;
        storage[node].next = free_node;
        free_node = node;
        at = storage[node].mask_ofs;
        neighbor = markers[at - 1];
        if (neighbor > 0)
            lab = neighbor;
        neighbor = markers[at + 1];
        if (neighbor > 0) {
            if (lab == 0)
                lab = neighbor;
            else if (neighbor != lab)
                lab = VIZION_WS_LINE;
        }
        neighbor = markers[at - width];
        if (neighbor > 0) {
            if (lab == 0)
                lab = neighbor;
            else if (neighbor != lab)
                lab = VIZION_WS_LINE;
        }
        neighbor = markers[at + width];
        if (neighbor > 0) {
            if (lab == 0)
                lab = neighbor;
            else if (neighbor != lab)
                lab = VIZION_WS_LINE;
        }
        if (lab == 0) {
            free(storage);
            return -1;
        }
        markers[at] = lab;
        if (lab == VIZION_WS_LINE)
            continue;
        {
            const int delta[4] = {-1, 1, -width, width};
            int step;
            for (step = 0; step < 4; step++) {
                int next = at + delta[step];
                int diff;
                int pushed;
                if (markers[next] != 0)
                    continue;
                diff = split_gray_diff(gray, at, next);
                if (!free_node && !split_ws_grow(&storage, &capacity, &free_node)) {
                    free(storage);
                    return -1;
                }
                pushed = free_node;
                free_node = storage[free_node].next;
                storage[pushed].next = 0;
                storage[pushed].mask_ofs = next;
                storage[pushed].img_ofs = next;
                if (queues[diff].last)
                    storage[queues[diff].last].next = pushed;
                else
                    queues[diff].first = pushed;
                queues[diff].last = pushed;
                if (diff < active)
                    active = diff;
                markers[next] = VIZION_WS_IN_QUEUE;
            }
        }
    }
    free(storage);
    return 0;
}

/* 先找局部最低點當種子，再跑分水嶺，定義域外清成 0。 */
static int split_watershed_markers(const uint8_t* gray, const uint8_t* domain, int width, int height, int32_t* markers, int* count)
{
    int pixels;
    uint8_t* minima = 0;
    int row;
    int col;
    int code;
    if (!gray || !markers || !count)
        return -1;
    if (split_pixels(width, height, &pixels) != 0)
        return -1;
    minima = (uint8_t*)malloc((size_t)pixels);
    if (!minima)
        return -1;
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            int inside = !domain || domain[at] != 0;
            minima[at] = (inside && gray[at] == split_erode3(gray, width, height, row, col)) ? 1 : 0;
        }
    }
    code = split_components(minima, width, height, 8, markers, count);
    free(minima);
    if (code != 0)
        return -1;
    if (split_watershed(gray, markers, width, height) != 0)
        return -1;
    if (domain) {
        int index;
        for (index = 0; index < pixels; index++) {
            if (domain[index] == 0)
                markers[index] = 0;
        }
    }
    return 0;
}

/* 交界灰階減去兩邊較低的盆地底，小過閾值就合併，再把交界併進最低的相鄰盆地。 */
static int split_merge_basins(    int32_t* markers, const uint8_t* gray, int width, int height, int count, double threshold)
{
    int pixels = width * height;
    int32_t* source = 0;
    int* parent = 0;
    int* mins = 0;
    int index;
    int row;
    int col;
    static const int shifts[8][2] = {
        {-1, -1}, {-1, 0}, {-1, 1}, {0, 1}, {1, 1}, {1, 0}, {1, -1}, {0, -1}
    };
    if (!markers || !gray || count < 1)
        return -1;
    source = (int32_t*)malloc((size_t)pixels * sizeof(int32_t));
    parent = (int*)malloc((size_t)count * sizeof(int));
    mins = (int*)malloc((size_t)count * sizeof(int));
    if (!source || !parent || !mins) {
        free(source);
        free(parent);
        free(mins);
        return -1;
    }
    memcpy(source, markers, (size_t)pixels * sizeof(int32_t));
    for (index = 0; index < count; index++) {
        parent[index] = index;
        mins[index] = 255;
    }
    for (index = 0; index < pixels; index++) {
        int label = source[index];
        if (label > 0 && label < count && gray[index] < mins[label])
            mins[label] = gray[index];
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int labels[8];
            int n = 0;
            int i;
            int j;
            int at = row * width + col;
            if (source[at] != VIZION_WS_LINE)
                continue;
            for (i = 0; i < 8; i++) {
                int rr = row + shifts[i][0];
                int cc = col + shifts[i][1];
                int value;
                int seen = 0;
                if ((unsigned)rr >= (unsigned)height || (unsigned)cc >= (unsigned)width)
                    continue;
                value = source[rr * width + cc];
                if (value <= 0)
                    continue;
                for (j = 0; j < n; j++) {
                    if (labels[j] == value)
                        seen = 1;
                }
                if (!seen)
                    labels[n++] = value;
            }
            if (n < 2)
                continue;
            for (i = 0; i < n; i++) {
                for (j = i + 1; j < n; j++) {
                    if (labels[j] < labels[i]) {
                        int swap = labels[i];
                        labels[i] = labels[j];
                        labels[j] = swap;
                    }
                }
            }
            for (i = 0; i < n; i++) {
                for (j = i + 1; j < n; j++) {
                    int left = labels[i];
                    int right = labels[j];
                    int floor = mins[left] < mins[right] ? mins[left] : mins[right];
                    if ((double)gray[at] - (double)floor < threshold)
                        parent[split_find(parent, right)] = split_find(parent, left);
                }
            }
        }
    }
    for (row = 0; row < height; row++) {
        for (col = 0; col < width; col++) {
            int at = row * width + col;
            int best = 0;
            int i;
            if (source[at] != VIZION_WS_LINE)
                continue;
            for (i = 0; i < 8; i++) {
                int rr = row + shifts[i][0];
                int cc = col + shifts[i][1];
                int value;
                if ((unsigned)rr >= (unsigned)height || (unsigned)cc >= (unsigned)width)
                    continue;
                value = source[rr * width + cc];
                if (value <= 0)
                    continue;
                if (best == 0 || mins[value] < mins[best] || (mins[value] == mins[best] && value < best))
                    best = value;
            }
            if (best > 0)
                markers[at] = best;
        }
    }
    for (index = 0; index < pixels; index++) {
        int label = markers[index];
        if (label > 0 && label < count)
            markers[index] = split_find(parent, label);
    }
    free(source);
    free(parent);
    free(mins);
    return 0;
}

/* 對應 cv2.connectedComponents：4 或 8 連通，Distance 再合併近的物件。 */
int vizion_opencv_connection(
    const uint8_t* mask, int width, int height, int connectivity, double distance,
    int* out_rows, int* out_columns, int* out_lengths, int* out_offsets, int* out_counts,
    int object_capacity, int run_capacity, int* objects, int* runs)
{
    int pixels;
    int32_t* labels = 0;
    int count = 0;
    int code = -1;
    if (!mask || !objects || !runs || (connectivity != 4 && connectivity != 8))
        return -1;
    if (distance < 0.0)
        return -1;
    if (split_pixels(width, height, &pixels) != 0)
        return -1;
    if (out_rows && (!out_columns || !out_lengths || !out_offsets || !out_counts || object_capacity < 0 || run_capacity < 0))
        return -1;
    labels = (int32_t*)malloc((size_t)pixels * sizeof(int32_t));
    if (!labels)
        return -1;
    if (split_components(mask, width, height, connectivity, labels, &count) != 0)
        goto done;
    /* NaN 比不出大於等於 2，所以不合併；無限大與超大距離會合併。 */
    if (distance >= 2.0) {
        if (split_merge_distance(labels, width, height, count, distance) != 0)
            goto done;
        count = 1;
        {
            int index;
            for (index = 0; index < pixels; index++) {
                if (labels[index] >= count)
                    count = labels[index] + 1;
            }
        }
    }
    if (split_labels_to_runs(labels, width, height, count, out_rows, out_columns, out_lengths, out_offsets, out_counts, object_capacity, run_capacity, objects, runs) != 0)
        goto done;
    code = 0;
done:
    free(labels);
    return code;
}

/* 局部最低點當種子，依 OpenCV 分水嶺長出盆地與交界。 */
int vizion_watershed_markers(
    const uint8_t* gray, const uint8_t* domain, int width, int height, int32_t* markers, int* count)
{
    return split_watershed_markers(gray, domain, width, height, markers, count);
}

/* 先做分水嶺，再依高度差合併太淺的盆地。 */
int vizion_watersheds_threshold(
    const uint8_t* gray, const uint8_t* domain, int width, int height, double threshold, int32_t* markers)
{
    int count = 0;
    if (!markers || threshold < 0.0)
        return -1;
    if (split_watershed_markers(gray, domain, width, height, markers, &count) != 0)
        return -1;
    return split_merge_basins(markers, gray, width, height, count, threshold);
}

/* 核對連通標號、分水嶺邊界與閾值合併。 */
int vizion_segment_split_selftest(void)
{
    uint8_t mask[9];
    uint8_t gray[20 * 30];
    uint8_t flat[36];
    int32_t labels[9];
    int32_t markers[20 * 30];
    int count = 0;
    int objects = 0;
    int runs_written = 0;
    int rows[16];
    int columns[16];
    int lengths[16];
    int offsets[8];
    int counts[8];
    int index;
    int basins;
    memset(mask, 0, sizeof(mask));
    mask[1] = 255;
    mask[3] = 255;
    if (vizion_opencv_connection(mask, 3, 3, 8, 1.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 1)
        return 1;
    if (vizion_opencv_connection(mask, 3, 3, 4, 1.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 2)
        return 2;
    if (vizion_opencv_connection(0, 3, 3, 8, 1.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) == 0)
        return 3;
    if (vizion_opencv_connection(mask, 3, 3, 5, 1.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) == 0)
        return 4;
    memset(mask, 0, sizeof(mask));
    if (vizion_opencv_connection(mask, 3, 3, 8, 1.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 0)
        return 5;
    mask[0] = 255;
    mask[2] = 255;
    if (vizion_opencv_connection(mask, 3, 3, 4, 2.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 1)
        return 6;
    if (vizion_opencv_connection(mask, 3, 3, 4, -1.0, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) == 0)
        return 18;
    if (vizion_opencv_connection(mask, 3, 3, 4, HUGE_VAL, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 1)
        return 19;
    if (vizion_opencv_connection(mask, 3, 3, 4, NAN, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 2)
        return 20;
    if (vizion_opencv_connection(mask, 3, 3, 4, 1.0e301, rows, columns, lengths, offsets, counts, 8, 16, &objects, &runs_written) != 0 || objects != 1)
        return 21;
    if (split_components(mask, 3, 3, 4, labels, &count) != 0 || count != 3 || labels[0] != 1 || labels[2] != 2)
        return 7;
    memset(gray, 90, sizeof(gray));
    for (index = 0; index < 20 * 30; index++) {
        int row = index / 30;
        int col = index % 30;
        if (row >= 4 && row < 12 && col >= 3 && col < 10)
            gray[index] = 30;
        if (row >= 4 && row < 12 && col >= 18 && col < 25)
            gray[index] = 30;
    }
    if (vizion_watershed_markers(gray, 0, 30, 20, markers, &count) != 0 || count != 4)
        return 8;
    basins = 0;
    for (index = 1; index < count; index++) {
        int seen = 0;
        int pixel;
        for (pixel = 0; pixel < 20 * 30; pixel++) {
            if (markers[pixel] == index)
                seen = 1;
        }
        basins += seen;
    }
    if (basins != 3 || markers[0] != -1 || markers[4 * 30 + 5] != 2)
        return 9;
    if (vizion_watersheds_threshold(gray, 0, 30, 20, 40.0, markers) != 0)
        return 10;
    basins = 0;
    for (index = 1; index < 64; index++) {
        int seen = 0;
        int pixel;
        for (pixel = 0; pixel < 20 * 30; pixel++) {
            if (markers[pixel] == index)
                seen = 1;
        }
        basins += seen;
    }
    if (basins != 3)
        return 11;
    if (vizion_watersheds_threshold(gray, 0, 30, 20, 100.0, markers) != 0)
        return 12;
    basins = 0;
    for (index = 1; index < 64; index++) {
        int seen = 0;
        int pixel;
        for (pixel = 0; pixel < 20 * 30; pixel++) {
            if (markers[pixel] == index)
                seen = 1;
        }
        basins += seen;
    }
    if (basins != 1)
        return 13;
    if (vizion_watersheds_threshold(gray, 0, 30, 20, -1.0, markers) == 0)
        return 14;
    if (vizion_watersheds_threshold(gray, 0, 30, 20, NAN, markers) != 0)
        return 22;
    basins = 0;
    for (index = 1; index < 64; index++) {
        int seen = 0;
        int pixel;
        for (pixel = 0; pixel < 20 * 30; pixel++) {
            if (markers[pixel] == index)
                seen = 1;
        }
        basins += seen;
    }
    if (basins != 3)
        return 23;
    if (vizion_watersheds_threshold(gray, 0, 30, 20, HUGE_VAL, markers) != 0)
        return 24;
    basins = 0;
    for (index = 1; index < 64; index++) {
        int seen = 0;
        int pixel;
        for (pixel = 0; pixel < 20 * 30; pixel++) {
            if (markers[pixel] == index)
                seen = 1;
        }
        basins += seen;
    }
    if (basins != 1)
        return 25;
    memset(flat, 40, sizeof(flat));
    if (vizion_watershed_markers(flat, 0, 6, 6, markers, &count) != 0 || markers[0] != -1 || markers[7] != 1)
        return 15;
    if (vizion_watershed_markers(flat, 0, 1, 1, markers, &count) != 0 || markers[0] != -1)
        return 16;
    if (vizion_watershed_markers(0, 0, 6, 6, markers, &count) == 0)
        return 17;
    return 0;
}
