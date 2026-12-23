#include "vizion_core.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 洞。先四連通灌滿連到外面的空白，剩下的空白再用八連通拆開。掃描與連通走純量。 */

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

/* 0 拆開每個洞，1 留最大的洞，2 把洞補回物件。 */
static int vizion_mode_ok(int mode)
{
    return mode == 0 || mode == 1 || mode == 2;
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

/* 數遮罩裡的前景像素。 */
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

/* 從影像邊緣四連通灌滿外面的空白。配置失敗回 -1。 */
static int vizion_flood_outside(const uint8_t* foreground, uint8_t* outside, int width, int height)
{
    int pixels = width * height;
    int* stack;
    int top = 0;
    int column;
    int row;
    if ((size_t)pixels > ((size_t)-1) / sizeof(int))
        return -1;
    stack = (int*)malloc((size_t)pixels * sizeof(int));
    if (!stack)
        return -1;
    memset(outside, 0, (size_t)pixels);
    for (column = 0; column < width; column++) {
        int top_at = column;
        int bot_at = (height - 1) * width + column;
        if (!foreground[top_at] && !outside[top_at]) {
            outside[top_at] = 1;
            stack[top++] = top_at;
        }
        if (!foreground[bot_at] && !outside[bot_at]) {
            outside[bot_at] = 1;
            stack[top++] = bot_at;
        }
    }
    for (row = 0; row < height; row++) {
        int left_at = row * width;
        int right_at = row * width + width - 1;
        if (!foreground[left_at] && !outside[left_at]) {
            outside[left_at] = 1;
            stack[top++] = left_at;
        }
        if (!foreground[right_at] && !outside[right_at]) {
            outside[right_at] = 1;
            stack[top++] = right_at;
        }
    }
    while (top > 0) {
        int at = stack[--top];
        int r = at / width;
        int c = at - r * width;
        int nr[4] = {r - 1, r + 1, r, r};
        int nc[4] = {c, c, c - 1, c + 1};
        int i;
        for (i = 0; i < 4; i++) {
            int nat;
            if ((unsigned)nr[i] >= (unsigned)height || (unsigned)nc[i] >= (unsigned)width)
                continue;
            nat = nr[i] * width + nc[i];
            if (foreground[nat] || outside[nat])
                continue;
            outside[nat] = 1;
            stack[top++] = nat;
        }
    }
    free(stack);
    return 0;
}

/* 找出被物件完全包住的空白，並用八連通拆成各個洞。 */
static int vizion_split_holes(const uint8_t* mask, int width, int height,
    int* hole_count, int* hole_area, int* solid,
    int* out_rows, int* out_columns, int* out_lengths, int run_cap,
    int* out_offsets, int* out_counts, int hole_cap, int* written)
{
    int pixels = width * height;
    uint8_t* outside = 0;
    uint8_t* holes = 0;
    int* hole_rows = 0;
    int* hole_cols = 0;
    int* hole_lens = 0;
    int* conn_rows = 0;
    int* conn_cols = 0;
    int* conn_lens = 0;
    int* offsets = 0;
    int* counts = 0;
    int hole_runs = 0;
    int found = 0;
    int index;
    int code = -1;
    *hole_count = 0;
    *hole_area = 0;
    *solid = vizion_mask_area(mask, pixels);
    if (*solid < 1)
        return -1;
    if (written)
        *written = 0;
    outside = (uint8_t*)malloc((size_t)pixels);
    holes = (uint8_t*)malloc((size_t)pixels);
    if (!outside || !holes)
        goto done;
    if (vizion_flood_outside(mask, outside, width, height) != 0)
        goto done;
    for (index = 0; index < pixels; index++)
        holes[index] = (!mask[index] && !outside[index]) ? 255 : 0;
    *hole_area = vizion_mask_area(holes, pixels);
    if (*hole_area < 1) {
        code = 0;
        goto done;
    }
    code = vizion_threshold_runs(holes, width, height, 1, 255, 0, 0, 0, 0, &hole_runs);
    if (code != 0 || hole_runs < 1)
        goto done;
    hole_rows = (int*)malloc((size_t)hole_runs * sizeof(int));
    hole_cols = (int*)malloc((size_t)hole_runs * sizeof(int));
    hole_lens = (int*)malloc((size_t)hole_runs * sizeof(int));
    conn_rows = (int*)malloc((size_t)hole_runs * sizeof(int));
    conn_cols = (int*)malloc((size_t)hole_runs * sizeof(int));
    conn_lens = (int*)malloc((size_t)hole_runs * sizeof(int));
    offsets = (int*)malloc((size_t)hole_runs * sizeof(int));
    counts = (int*)malloc((size_t)hole_runs * sizeof(int));
    if (!hole_rows || !hole_cols || !hole_lens || !conn_rows || !conn_cols || !conn_lens || !offsets || !counts) {
        code = -1;
        goto done;
    }
    code = vizion_threshold_runs(holes, width, height, 1, 255, hole_rows, hole_cols, hole_lens, hole_runs, &hole_runs);
    if (code != 0)
        goto done;
    found = vizion_connection8(hole_rows, hole_cols, hole_lens, hole_runs, height, conn_rows, conn_cols, conn_lens, offsets, counts);
    if (found < 0) {
        code = -1;
        goto done;
    }
    *hole_count = found;
    if (out_rows && out_columns && out_lengths && out_offsets && out_counts) {
        int cursor = 0;
        if (found > hole_cap || hole_runs > run_cap) {
            code = -2;
            goto done;
        }
        for (index = 0; index < hole_runs; index++) {
            out_rows[index] = conn_rows[index];
            out_columns[index] = conn_cols[index];
            out_lengths[index] = conn_lens[index];
        }
        for (index = 0; index < found; index++) {
            out_offsets[index] = offsets[index];
            out_counts[index] = counts[index];
            cursor += counts[index];
        }
        if (written)
            *written = cursor;
    } else if (written) {
        *written = hole_runs;
    }
    code = 0;
done:
    free(outside);
    free(holes);
    free(hole_rows);
    free(hole_cols);
    free(hole_lens);
    free(conn_rows);
    free(conn_cols);
    free(conn_lens);
    free(offsets);
    free(counts);
    return code;
}

/* 每個物件有幾個洞、洞的像素，以及洞占補滿後的比例。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hole_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int* hole_count, double* ratio)
{
    uint8_t* mask = 0;
    int index;
    if (!hole_count || !ratio)
        return -1;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask)
        return -1;
    for (index = 0; index < objects; index++) {
        int holes = 0;
        int hole_area = 0;
        int solid = 0;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        if (vizion_split_holes(mask, width, height, &holes, &hole_area, &solid, 0, 0, 0, 0, 0, 0, 0, 0) != 0) {
            free(mask);
            return -1;
        }
        hole_count[index] = holes;
        ratio[index] = (solid + hole_area) == 0 ? 0.0 : (double)hole_area / (double)(solid + hole_area);
    }
    free(mask);
    return 0;
}

/* 依模式輸出洞或補好的物件。沒有洞時，拆洞與最大洞不留下該物件。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hole_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces)
{
    uint8_t* mask = 0;
    uint8_t* piece = 0;
    int index;
    int cursor = 0;
    int kept = 0;
    int writing = out_rows && out_columns && out_lengths;
    if (!written || !pieces)
        return -1;
    *written = 0;
    *pieces = 0;
    if (!vizion_canvas_ok(width, height) || !vizion_runs_ok(rows, columns, lengths, run_count))
        return -1;
    if (!vizion_pack_ok(offsets, counts, objects, run_count) || !vizion_mode_ok(mode))
        return -1;
    mask = (uint8_t*)malloc((size_t)width * (size_t)height);
    piece = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!mask || !piece) {
        free(mask);
        free(piece);
        return -1;
    }
    for (index = 0; index < objects; index++) {
        int holes = 0;
        int hole_area = 0;
        int solid = 0;
        int hole_runs = 0;
        int* hole_rows = 0;
        int* hole_cols = 0;
        int* hole_lens = 0;
        int* hole_offsets = 0;
        int* hole_counts = 0;
        int hole;
        int code;
        vizion_fill_mask(mask, width, height, rows + offsets[index], columns + offsets[index], lengths + offsets[index], counts[index]);
        code = vizion_split_holes(mask, width, height, &holes, &hole_area, &solid, 0, 0, 0, 0, 0, 0, 0, &hole_runs);
        if (code != 0) {
            free(mask);
            free(piece);
            return -1;
        }
        if (mode != 2 && holes < 1)
            continue;
        if (mode == 2) {
            int need = 0;
            memcpy(piece, mask, (size_t)width * (size_t)height);
            if (holes > 0) {
                hole_rows = (int*)malloc((size_t)hole_runs * sizeof(int));
                hole_cols = (int*)malloc((size_t)hole_runs * sizeof(int));
                hole_lens = (int*)malloc((size_t)hole_runs * sizeof(int));
                hole_offsets = (int*)malloc((size_t)holes * sizeof(int));
                hole_counts = (int*)malloc((size_t)holes * sizeof(int));
                if (!hole_rows || !hole_cols || !hole_lens || !hole_offsets || !hole_counts) {
                    free(hole_rows);
                    free(hole_cols);
                    free(hole_lens);
                    free(hole_offsets);
                    free(hole_counts);
                    free(mask);
                    free(piece);
                    return -1;
                }
                code = vizion_split_holes(mask, width, height, &holes, &hole_area, &solid,
                    hole_rows, hole_cols, hole_lens, hole_runs, hole_offsets, hole_counts, holes, &hole_runs);
                if (code != 0) {
                    free(hole_rows);
                    free(hole_cols);
                    free(hole_lens);
                    free(hole_offsets);
                    free(hole_counts);
                    free(mask);
                    free(piece);
                    return -1;
                }
                vizion_fill_mask(piece, width, height, hole_rows, hole_cols, hole_lens, hole_runs);
                {
                    int pixel;
                    for (pixel = 0; pixel < width * height; pixel++) {
                        if (mask[pixel])
                            piece[pixel] = 255;
                    }
                }
                free(hole_rows);
                free(hole_cols);
                free(hole_lens);
                free(hole_offsets);
                free(hole_counts);
            }
            code = vizion_threshold_runs(piece, width, height, 1, 255, 0, 0, 0, 0, &need);
            if (code != 0) {
                free(mask);
                free(piece);
                return code;
            }
            if (writing) {
                if (need > capacity - cursor) {
                    free(mask);
                    free(piece);
                    return -2;
                }
                code = vizion_threshold_runs(piece, width, height, 1, 255,
                    out_rows + cursor, out_columns + cursor, out_lengths + cursor, need, &need);
                if (code != 0) {
                    free(mask);
                    free(piece);
                    return code;
                }
            }
            if (out_offsets && out_counts) {
                if (kept >= piece_cap) {
                    free(mask);
                    free(piece);
                    return -2;
                }
                out_offsets[kept] = cursor;
                out_counts[kept] = need;
            }
            cursor += need;
            kept++;
            continue;
        }
        hole_rows = (int*)malloc((size_t)hole_runs * sizeof(int));
        hole_cols = (int*)malloc((size_t)hole_runs * sizeof(int));
        hole_lens = (int*)malloc((size_t)hole_runs * sizeof(int));
        hole_offsets = (int*)malloc((size_t)holes * sizeof(int));
        hole_counts = (int*)malloc((size_t)holes * sizeof(int));
        if (!hole_rows || !hole_cols || !hole_lens || !hole_offsets || !hole_counts) {
            free(hole_rows);
            free(hole_cols);
            free(hole_lens);
            free(hole_offsets);
            free(hole_counts);
            free(mask);
            free(piece);
            return -1;
        }
        code = vizion_split_holes(mask, width, height, &holes, &hole_area, &solid,
            hole_rows, hole_cols, hole_lens, hole_runs, hole_offsets, hole_counts, holes, &hole_runs);
        if (code != 0) {
            free(hole_rows);
            free(hole_cols);
            free(hole_lens);
            free(hole_offsets);
            free(hole_counts);
            free(mask);
            free(piece);
            return -1;
        }
        if (mode == 1) {
            int best = 0;
            int best_area = -1;
            for (hole = 0; hole < holes; hole++) {
                int area = 0;
                int run;
                for (run = 0; run < hole_counts[hole]; run++)
                    area += hole_lens[hole_offsets[hole] + run];
                if (area > best_area) {
                    best = hole;
                    best_area = area;
                }
            }
            hole_offsets[0] = hole_offsets[best];
            hole_counts[0] = hole_counts[best];
            holes = 1;
        }
        for (hole = 0; hole < holes; hole++) {
            int need = hole_counts[hole];
            if (writing) {
                int run;
                if (need > capacity - cursor) {
                    free(hole_rows);
                    free(hole_cols);
                    free(hole_lens);
                    free(hole_offsets);
                    free(hole_counts);
                    free(mask);
                    free(piece);
                    return -2;
                }
                for (run = 0; run < need; run++) {
                    out_rows[cursor + run] = hole_rows[hole_offsets[hole] + run];
                    out_columns[cursor + run] = hole_cols[hole_offsets[hole] + run];
                    out_lengths[cursor + run] = hole_lens[hole_offsets[hole] + run];
                }
            }
            if (out_offsets && out_counts) {
                if (kept >= piece_cap) {
                    free(hole_rows);
                    free(hole_cols);
                    free(hole_lens);
                    free(hole_offsets);
                    free(hole_counts);
                    free(mask);
                    free(piece);
                    return -2;
                }
                out_offsets[kept] = cursor;
                out_counts[kept] = need;
            }
            cursor += need;
            kept++;
        }
        free(hole_rows);
        free(hole_cols);
        free(hole_lens);
        free(hole_offsets);
        free(hole_counts);
    }
    *written = cursor;
    *pieces = kept;
    free(mask);
    free(piece);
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

/* 把矩形挖掉一塊，寫成該物件的行程。 */
static void vizion_add_frame(int* rows, int* columns, int* lengths, int* cursor, int row1, int col1, int row2, int col2, int hole_r1, int hole_c1, int hole_r2, int hole_c2)
{
    int row;
    for (row = row1; row <= row2; row++) {
        if (row < hole_r1 || row > hole_r2) {
            rows[*cursor] = row;
            columns[*cursor] = col1;
            lengths[*cursor] = col2 - col1 + 1;
            (*cursor)++;
        } else {
            if (hole_c1 > col1) {
                rows[*cursor] = row;
                columns[*cursor] = col1;
                lengths[*cursor] = hole_c1 - col1;
                (*cursor)++;
            }
            if (hole_c2 < col2) {
                rows[*cursor] = row;
                columns[*cursor] = hole_c2 + 1;
                lengths[*cursor] = col2 - hole_c2;
                (*cursor)++;
            }
        }
    }
}

/* 洞的自我檢查：對過方框、雙洞、開口、斜角相連、貼邊與一樣大留左邊。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hole_selftest(void)
{
    int rows[160];
    int cols[160];
    int lens[160];
    int offsets[3];
    int counts[3];
    int cursor = 0;
    int hole_count[3];
    double ratio[3];
    offsets[0] = 0;
    vizion_add_frame(rows, cols, lens, &cursor, 10, 10, 39, 39, 20, 20, 29, 29);
    counts[0] = cursor;
    offsets[1] = cursor;
    vizion_add_rect(rows, cols, lens, &cursor, 42, 10, 51, 19);
    counts[1] = cursor - offsets[1];
    offsets[2] = cursor;
    vizion_add_frame(rows, cols, lens, &cursor, 10, 50, 49, 79, 15, 55, 24, 64);
    {
        int row;
        int start = offsets[2];
        for (row = 30; row <= 34; row++) {
            int found = -1;
            int index;
            for (index = start; index < cursor; index++) {
                if (rows[index] == row && cols[index] == 50) {
                    found = index;
                    break;
                }
            }
            if (found >= 0) {
                cols[found] = 50;
                lens[found] = 10;
                rows[cursor] = row;
                cols[cursor] = 65;
                lens[cursor] = 15;
                cursor++;
            }
        }
    }
    counts[2] = cursor - offsets[2];
    if (vizion_region_hole_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, hole_count, ratio) != 0)
        return 1;
    if (hole_count[0] != 1 || hole_count[1] != 0 || hole_count[2] != 2)
        return 2;
    if (ratio[0] != 100.0 / 900.0 || ratio[1] != 0.0 || ratio[2] != 125.0 / 1200.0)
        return 3;
    {
        int out_rows[80];
        int out_cols[80];
        int out_lens[80];
        int out_offsets[8];
        int out_counts[8];
        int written = 0;
        int pieces = 0;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 4;
        if (pieces != 3)
            return 5;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 8, &pieces) != 0)
            return 6;
        if (out_counts[0] != 10 || out_rows[0] != 20 || out_cols[0] != 20 || out_lens[0] != 10)
            return 7;
        if (out_counts[2] != 5 || out_rows[out_offsets[2]] != 30 || out_cols[out_offsets[2]] != 60)
            return 8;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 1,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) != 0)
            return 9;
        if (pieces != 2)
            return 10;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 1,
                out_rows, out_cols, out_lens, written, &written, out_offsets, out_counts, 8, &pieces) != 0)
            return 11;
        if (out_counts[1] != 10 || out_rows[out_offsets[1]] != 15 || out_cols[out_offsets[1]] != 55)
            return 12;
        if (vizion_region_hole_piece(rows, cols, lens, counts[0], offsets, counts, 1, 80, 60, 2,
                out_rows, out_cols, out_lens, 80, &written, out_offsets, out_counts, 1, &pieces) != 0)
            return 13;
        if (pieces != 1 || out_counts[0] != 30)
            return 14;
    }
    {
        int open_rows[32];
        int open_cols[32];
        int open_lens[32];
        int one_offsets[1] = {0};
        int one_counts[1];
        int open_cursor = 0;
        int one_count[1];
        double one_ratio[1];
        int row;
        for (row = 42; row <= 56; row++) {
            if (row < 46 || row > 52) {
                open_rows[open_cursor] = row;
                open_cols[open_cursor] = 40;
                open_lens[open_cursor] = 20;
                open_cursor++;
            } else {
                open_rows[open_cursor] = row;
                open_cols[open_cursor] = 40;
                open_lens[open_cursor] = 10;
                open_cursor++;
            }
        }
        one_counts[0] = open_cursor;
        if (vizion_region_hole_facts(open_rows, open_cols, open_lens, open_cursor, one_offsets, one_counts, 1, 80, 60, one_count, one_ratio) != 0)
            return 15;
        if (one_count[0] != 0 || one_ratio[0] != 0.0)
            return 16;
    }
    {
        int pix_rows[1] = {3};
        int pix_cols[1] = {3};
        int pix_lens[1] = {1};
        int one_offsets[1] = {0};
        int one_counts[1] = {1};
        int one_count[1];
        double one_ratio[1];
        if (vizion_region_hole_facts(pix_rows, pix_cols, pix_lens, 1, one_offsets, one_counts, 1, 8, 8, one_count, one_ratio) != 0)
            return 17;
        if (one_count[0] != 0)
            return 18;
    }
    {
        int diag_rows[16];
        int diag_cols[16];
        int diag_lens[16];
        int one_offsets[1] = {0};
        int one_counts[1];
        int diag_cursor = 0;
        int one_count[1];
        double one_ratio[1];
        int row;
        for (row = 1; row <= 9; row++) {
            if (row == 3) {
                diag_rows[diag_cursor] = row;
                diag_cols[diag_cursor] = 1;
                diag_lens[diag_cursor] = 2;
                diag_cursor++;
                diag_rows[diag_cursor] = row;
                diag_cols[diag_cursor] = 4;
                diag_lens[diag_cursor] = 6;
                diag_cursor++;
            } else if (row == 4) {
                diag_rows[diag_cursor] = row;
                diag_cols[diag_cursor] = 1;
                diag_lens[diag_cursor] = 3;
                diag_cursor++;
                diag_rows[diag_cursor] = row;
                diag_cols[diag_cursor] = 5;
                diag_lens[diag_cursor] = 5;
                diag_cursor++;
            } else {
                diag_rows[diag_cursor] = row;
                diag_cols[diag_cursor] = 1;
                diag_lens[diag_cursor] = 9;
                diag_cursor++;
            }
        }
        one_counts[0] = diag_cursor;
        if (vizion_region_hole_facts(diag_rows, diag_cols, diag_lens, diag_cursor, one_offsets, one_counts, 1, 12, 12, one_count, one_ratio) != 0)
            return 19;
        if (one_count[0] != 1)
            return 20;
    }
    {
        int empty_offsets[1] = {0};
        int empty_counts[1] = {0};
        int one_count[1];
        double one_ratio[1];
        int written = 0;
        int pieces = 0;
        int tiny_rows[1];
        int tiny_cols[1];
        int tiny_lens[1];
        if (vizion_region_hole_facts(rows, cols, lens, 0, empty_offsets, empty_counts, 1, 80, 60, one_count, one_ratio) == 0)
            return 21;
        if (vizion_region_hole_facts(0, 0, 0, 0, 0, 0, 0, 80, 60, one_count, one_ratio) == 0)
            return 22;
        if (vizion_region_hole_facts(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0, ratio) == 0)
            return 23;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 3,
                0, 0, 0, 0, &written, 0, 0, 0, &pieces) == 0)
            return 24;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                0, 0, 0, 0, 0, 0, 0, 0, &pieces) == 0)
            return 25;
        if (vizion_region_hole_facts(rows, cols, lens, cursor, offsets, counts, 3, 0, 60, hole_count, ratio) == 0)
            return 26;
        if (vizion_region_hole_piece(rows, cols, lens, cursor, offsets, counts, 3, 80, 60, 0,
                tiny_rows, tiny_cols, tiny_lens, 0, &written, 0, 0, 0, &pieces) == 0)
            return 27;
    }
    {
        int oob_rows[80];
        int oob_cols[80];
        int oob_lens[80];
        int oob_offsets[1] = {0};
        int oob_counts[1];
        int oob_cursor = 0;
        int one_count[1];
        double one_ratio[1];
        oob_rows[oob_cursor] = -1;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        vizion_add_frame(oob_rows, oob_cols, oob_lens, &oob_cursor, 10, 10, 39, 39, 20, 20, 29, 29);
        oob_rows[oob_cursor] = 60;
        oob_cols[oob_cursor] = 0;
        oob_lens[oob_cursor] = 4;
        oob_cursor++;
        oob_counts[0] = oob_cursor;
        if (vizion_region_hole_facts(oob_rows, oob_cols, oob_lens, oob_cursor, oob_offsets, oob_counts, 1, 80, 60, one_count, one_ratio) != 0)
            return 28;
        if (one_count[0] != 1 || one_ratio[0] != 100.0 / 900.0)
            return 29;
    }
    {
        int tie_rows[80];
        int tie_cols[80];
        int tie_lens[80];
        int one_offsets[1] = {0};
        int one_counts[1];
        int tie_cursor = 0;
        int one_count[1];
        double one_ratio[1];
        int out_rows[32];
        int out_cols[32];
        int out_lens[32];
        int out_offsets[4];
        int out_counts[4];
        int written = 0;
        int pieces = 0;
        int row;
        for (row = 2; row <= 17; row++) {
            if (row < 5 || row > 8) {
                tie_rows[tie_cursor] = row;
                tie_cols[tie_cursor] = 2;
                tie_lens[tie_cursor] = 28;
                tie_cursor++;
            } else {
                tie_rows[tie_cursor] = row;
                tie_cols[tie_cursor] = 2;
                tie_lens[tie_cursor] = 4;
                tie_cursor++;
                tie_rows[tie_cursor] = row;
                tie_cols[tie_cursor] = 10;
                tie_lens[tie_cursor] = 8;
                tie_cursor++;
                tie_rows[tie_cursor] = row;
                tie_cols[tie_cursor] = 22;
                tie_lens[tie_cursor] = 8;
                tie_cursor++;
            }
        }
        one_counts[0] = tie_cursor;
        if (vizion_region_hole_facts(tie_rows, tie_cols, tie_lens, tie_cursor, one_offsets, one_counts, 1, 40, 20, one_count, one_ratio) != 0)
            return 30;
        if (one_count[0] != 2)
            return 31;
        if (vizion_region_hole_piece(tie_rows, tie_cols, tie_lens, tie_cursor, one_offsets, one_counts, 1, 40, 20, 1,
                out_rows, out_cols, out_lens, 32, &written, out_offsets, out_counts, 4, &pieces) != 0)
            return 32;
        if (pieces != 1 || out_counts[0] != 4 || out_rows[0] != 5 || out_cols[0] != 6)
            return 33;
    }
    {
        int edge_rows[24];
        int edge_cols[24];
        int edge_lens[24];
        int one_offsets[1] = {0};
        int one_counts[1];
        int edge_cursor = 0;
        int one_count[1];
        double one_ratio[1];
        vizion_add_frame(edge_rows, edge_cols, edge_lens, &edge_cursor, 0, 0, 11, 11, 3, 3, 6, 6);
        one_counts[0] = edge_cursor;
        if (vizion_region_hole_facts(edge_rows, edge_cols, edge_lens, edge_cursor, one_offsets, one_counts, 1, 20, 16, one_count, one_ratio) != 0)
            return 34;
        if (one_count[0] != 1)
            return 35;
    }
    return 0;
}
