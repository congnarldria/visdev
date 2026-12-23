#include "vizion_core.h"

#include <stdlib.h>
#include <string.h>

/* 物件集合只搬行程，不合併成一塊。這是整段複製，所以維持純 C。 */

static int vizion_copy_object(
    const int* rows, const int* columns, const int* lengths,
    int offset, int count,
    int* out_rows, int* out_columns, int* out_lengths, int at)
{
    if (count <= 0)
        return 0;
    memcpy(out_rows + at, rows + offset, (size_t)count * sizeof(int));
    memcpy(out_columns + at, columns + offset, (size_t)count * sizeof(int));
    memcpy(out_lengths + at, lengths + offset, (size_t)count * sizeof(int));
    return count;
}

static int vizion_count_runs(const int* object_counts, int object_n)
{
    int total = 0;
    int index;
    for (index = 0; index < object_n; index++)
        total += object_counts[index];
    return total;
}

/* 從 start 起連續複製 number 個物件。 */
int vizion_objects_copy(
    const int* rows, const int* columns, const int* lengths,
    const int* object_offsets, const int* object_counts, int object_n,
    int start, int number,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_counts, int* out_n)
{
    int index;
    int total = 0;
    if (!rows || !columns || !lengths || !object_offsets || !object_counts || !written || !out_n)
        return -1;
    if (object_n < 0 || start < 0 || number < 1 || start + number > object_n)
        return -1;
    for (index = 0; index < number; index++)
        total += object_counts[start + index];
    *written = total;
    *out_n = number;
    if (out_counts) {
        for (index = 0; index < number; index++)
            out_counts[index] = object_counts[start + index];
    }
    if (!out_rows)
        return 0;
    if (total > capacity)
        return -2;
    total = 0;
    for (index = 0; index < number; index++) {
        int at = start + index;
        total += vizion_copy_object(rows, columns, lengths, object_offsets[at], object_counts[at], out_rows, out_columns, out_lengths, total);
    }
    return 0;
}

/* 拿掉 drop 裡的物件編號，其餘順序不變。 */
int vizion_objects_remove(
    const int* rows, const int* columns, const int* lengths,
    const int* object_offsets, const int* object_counts, int object_n,
    const int* drop, int drop_n,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_counts, int* out_n)
{
    int index;
    int kept = 0;
    int total = 0;
    if (!rows || !columns || !lengths || !object_offsets || !object_counts || !written || !out_n)
        return -1;
    if (object_n < 0 || drop_n < 0 || (drop_n > 0 && !drop))
        return -1;
    for (index = 0; index < object_n; index++) {
        int skip = 0;
        int d;
        for (d = 0; d < drop_n; d++) {
            if (drop[d] == index) {
                skip = 1;
                break;
            }
        }
        if (skip)
            continue;
        if (out_counts)
            out_counts[kept] = object_counts[index];
        total += object_counts[index];
        kept++;
    }
    *written = total;
    *out_n = kept;
    if (!out_rows)
        return 0;
    if (total > capacity)
        return -2;
    kept = 0;
    total = 0;
    for (index = 0; index < object_n; index++) {
        int skip = 0;
        int d;
        for (d = 0; d < drop_n; d++) {
            if (drop[d] == index) {
                skip = 1;
                break;
            }
        }
        if (skip)
            continue;
        total += vizion_copy_object(rows, columns, lengths, object_offsets[index], object_counts[index], out_rows, out_columns, out_lengths, total);
        kept++;
    }
    return 0;
}

/* 從 start 拿掉 remove_n 個物件，再插入 add。 */
int vizion_objects_splice(
    const int* rows, const int* columns, const int* lengths,
    const int* object_offsets, const int* object_counts, int object_n,
    int start, int remove_n,
    const int* add_rows, const int* add_columns, const int* add_lengths,
    const int* add_offsets, const int* add_counts, int add_n,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_counts, int* out_n)
{
    int index;
    int kept = 0;
    int total = 0;
    if (!rows || !columns || !lengths || !object_offsets || !object_counts || !written || !out_n)
        return -1;
    if (object_n < 0 || start < 0 || remove_n < 0 || start + remove_n > object_n || add_n < 0)
        return -1;
    if (add_n > 0 && (!add_rows || !add_columns || !add_lengths || !add_offsets || !add_counts))
        return -1;
    for (index = 0; index < start; index++) {
        if (out_counts)
            out_counts[kept] = object_counts[index];
        total += object_counts[index];
        kept++;
    }
    for (index = 0; index < add_n; index++) {
        if (out_counts)
            out_counts[kept] = add_counts[index];
        total += add_counts[index];
        kept++;
    }
    for (index = start + remove_n; index < object_n; index++) {
        if (out_counts)
            out_counts[kept] = object_counts[index];
        total += object_counts[index];
        kept++;
    }
    *written = total;
    *out_n = kept;
    if (!out_rows)
        return 0;
    if (total > capacity)
        return -2;
    kept = 0;
    total = 0;
    for (index = 0; index < start; index++)
        total += vizion_copy_object(rows, columns, lengths, object_offsets[index], object_counts[index], out_rows, out_columns, out_lengths, total);
    for (index = 0; index < add_n; index++)
        total += vizion_copy_object(add_rows, add_columns, add_lengths, add_offsets[index], add_counts[index], out_rows, out_columns, out_lengths, total);
    for (index = start + remove_n; index < object_n; index++)
        total += vizion_copy_object(rows, columns, lengths, object_offsets[index], object_counts[index], out_rows, out_columns, out_lengths, total);
    (void)vizion_count_runs;
    return 0;
}

int vizion_region_objects_selftest(void)
{
    int rows[3] = {1, 2, 3};
    int cols[3] = {0, 1, 2};
    int lens[3] = {2, 2, 2};
    int offsets[3] = {0, 1, 2};
    int counts[3] = {1, 1, 1};
    int out_rows[4];
    int out_cols[4];
    int out_lens[4];
    int out_counts[4];
    int written = 0;
    int out_n = 0;
    int drop[1] = {1};
    if (vizion_objects_copy(rows, cols, lens, offsets, counts, 3, 0, 2, out_rows, out_cols, out_lens, 4, &written, out_counts, &out_n) != 0 || out_n != 2 || written != 2)
        return 1;
    if (vizion_objects_remove(rows, cols, lens, offsets, counts, 3, drop, 1, out_rows, out_cols, out_lens, 4, &written, out_counts, &out_n) != 0 || out_n != 2)
        return 2;
    if (vizion_objects_splice(rows, cols, lens, offsets, counts, 3, 1, 1, rows, cols, lens, offsets, counts, 1, out_rows, out_cols, out_lens, 4, &written, out_counts, &out_n) != 0 || out_n != 3)
        return 3;
    return 0;
}
