#include "vizion_core.h"
#include "gauge_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 剖面、閾值交點、圓弧邊緣與一維函數的分支多，固定走純量。 */

static int profile_ready(const uint8_t* gray, int width, int height, int interpolation, int* written)
{
    if (!written || !gray || width < 2 || height < 2 || interpolation < 0 || interpolation > 2)
        return -1;
    *written = 0;
    return 0;
}

/* 沿矩形或圓弧建立 0.5 像素間距的中心線，並記下法向。 */
static int build_path(
    int kind, double row, double column, double phi, double length1, double length2, double extent,
    double** rows, double** cols, double** dist, double** nrow, double** ncol,
    int* count, double* thickness, double* path_length)
{
    int index;
    int n;
    double length;
    *rows = 0;
    *cols = 0;
    *dist = 0;
    *nrow = 0;
    *ncol = 0;
    if (kind == 0) {
        double sine = sin(phi);
        double cosine = cos(phi);
        double row1 = row - length1 * sine;
        double col1 = column - length1 * cosine;
        double row2 = row + length1 * sine;
        double col2 = column + length1 * cosine;
        length = hypot(col2 - col1, row2 - row1);
        if (length < 1e-9)
            return -1;
        n = (int)(length / 0.5) + 1;
        if (n < 2)
            n = 2;
        *thickness = length2;
        *path_length = length;
        *count = n;
        *rows = (double*)malloc((size_t)n * sizeof(double));
        *cols = (double*)malloc((size_t)n * sizeof(double));
        *dist = (double*)malloc((size_t)n * sizeof(double));
        *nrow = (double*)malloc((size_t)n * sizeof(double));
        *ncol = (double*)malloc((size_t)n * sizeof(double));
        if (!*rows || !*cols || !*dist || !*nrow || !*ncol)
            return -1;
        for (index = 0; index < n; index++) {
            double blend = (double)index / (double)(n - 1);
            (*rows)[index] = row1 + (row2 - row1) * blend;
            (*cols)[index] = col1 + (col2 - col1) * blend;
            (*dist)[index] = length * blend;
            (*nrow)[index] = (col2 - col1) / length;
            (*ncol)[index] = -((row2 - row1) / length);
        }
        return 0;
    }
    if (kind != 1)
        return -1;
    length = fabs(length1 * extent);
    if (length < 1e-9)
        return -1;
    n = (int)(length / 0.5) + 1;
    if (n < 2)
        n = 2;
    *thickness = length2;
    *path_length = length;
    *count = n;
    *rows = (double*)malloc((size_t)n * sizeof(double));
    *cols = (double*)malloc((size_t)n * sizeof(double));
    *dist = (double*)malloc((size_t)n * sizeof(double));
    *nrow = (double*)malloc((size_t)n * sizeof(double));
    *ncol = (double*)malloc((size_t)n * sizeof(double));
    if (!*rows || !*cols || !*dist || !*nrow || !*ncol)
        return -1;
    for (index = 0; index < n; index++) {
        double blend = (double)index / (double)(n - 1);
        double angle = phi + extent * blend;
        (*rows)[index] = row + length1 * sin(angle);
        (*cols)[index] = column + length1 * cos(angle);
        (*dist)[index] = length * blend;
        (*nrow)[index] = sin(angle);
        (*ncol)[index] = cos(angle);
    }
    return 0;
}

static void free_path(double* rows, double* cols, double* dist, double* nrow, double* ncol)
{
    free(rows);
    free(cols);
    free(dist);
    free(nrow);
    free(ncol);
}

/* 在法向半寬內平均灰階。全部無效時該點是 NaN。 */
static int mean_profile(
    const uint8_t* gray, const uint8_t* domain, int width, int height, int interpolation,
    const double* rows, const double* cols, const double* nrow, const double* ncol,
    int count, double thickness, double* profile)
{
    int half = gauge_round_even(thickness);
    int index;
    if (half < 0)
        half = 0;
    for (index = 0; index < count; index++) {
        double sum = 0.0;
        int finite = 0;
        int offset;
        for (offset = -half; offset <= half; offset++) {
            double value = gauge_measure_sample(
                gray, domain, width, height,
                cols[index] + ncol[index] * (double)offset,
                rows[index] + nrow[index] * (double)offset,
                interpolation);
            if (isfinite(value)) {
                sum += value;
                finite++;
            }
        }
        profile[index] = finite ? sum / (double)finite : nan("");
    }
    return 0;
}

/* 讀出量測矩形或圓弧的灰階剖面。超出影像的點是 NaN。 */
int vizion_measure_profile(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int kind, double row, double column, double phi, double length1, double length2, double extent,
    int interpolation, double* profile, int capacity, int* written)
{
    double* rows = 0;
    double* cols = 0;
    double* dist = 0;
    double* nrow = 0;
    double* ncol = 0;
    double thickness = 0.0;
    double path_length = 0.0;
    int count = 0;
    if (profile_ready(gray, width, height, interpolation, written) != 0)
        return -1;
    if (capacity < 0)
        return -1;
    if (build_path(kind, row, column, phi, length1, length2, extent, &rows, &cols, &dist, &nrow, &ncol, &count, &thickness, &path_length) != 0) {
        free_path(rows, cols, dist, nrow, ncol);
        return -1;
    }
    *written = count;
    if (count > capacity) {
        free_path(rows, cols, dist, nrow, ncol);
        return -2;
    }
    if (!profile) {
        free_path(rows, cols, dist, nrow, ncol);
        return -1;
    }
    mean_profile(gray, domain, width, height, interpolation, rows, cols, nrow, ncol, count, thickness, profile);
    free_path(rows, cols, dist, nrow, ncol);
    return 0;
}

/* 剖面灰階跨過門檻的位置，交點用線性內插。 */
int vizion_measure_thresh(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int kind, double row, double column, double phi, double length1, double length2, double extent,
    int interpolation, double sigma, double threshold, int select,
    double* out_rows, double* out_cols, double* out_dists, int capacity, int* written)
{
    double* rows = 0;
    double* cols = 0;
    double* dist = 0;
    double* nrow = 0;
    double* ncol = 0;
    double* profile = 0;
    double thickness = 0.0;
    double path_length = 0.0;
    int count = 0;
    int found = 0;
    int index;
    int keep_from = 0;
    int keep_n;
    if (profile_ready(gray, width, height, interpolation, written) != 0)
        return -1;
    if (select < 0 || select > 2 || capacity < 0 || sigma < 0.0)
        return -1;
    if (build_path(kind, row, column, phi, length1, length2, extent, &rows, &cols, &dist, &nrow, &ncol, &count, &thickness, &path_length) != 0) {
        free_path(rows, cols, dist, nrow, ncol);
        return -1;
    }
    profile = (double*)malloc((size_t)count * sizeof(double));
    if (!profile) {
        free_path(rows, cols, dist, nrow, ncol);
        return -1;
    }
    mean_profile(gray, domain, width, height, interpolation, rows, cols, nrow, ncol, count, thickness, profile);
    if (gauge_smooth(profile, count, sigma, 0.5) != 0) {
        free(profile);
        free_path(rows, cols, dist, nrow, ncol);
        return -1;
    }
    for (index = 0; index < count - 1; index++) {
        double previous = profile[index];
        double current = profile[index + 1];
        int crossed;
        if (!isfinite(previous) || !isfinite(current))
            continue;
        crossed = (previous < threshold && current >= threshold) || (previous >= threshold && current < threshold);
        if (!crossed)
            continue;
        found++;
    }
    keep_n = found;
    if (select == 1)
        keep_n = found > 0 ? 1 : 0;
    else if (select == 2) {
        keep_n = found > 0 ? 1 : 0;
        keep_from = found > 0 ? found - 1 : 0;
    }
    *written = keep_n;
    if (keep_n > capacity) {
        free(profile);
        free_path(rows, cols, dist, nrow, ncol);
        return -2;
    }
    if (keep_n > 0 && (!out_rows || !out_cols || !out_dists)) {
        free(profile);
        free_path(rows, cols, dist, nrow, ncol);
        return -1;
    }
    found = 0;
    for (index = 0; index < count - 1; index++) {
        double previous = profile[index];
        double current = profile[index + 1];
        double delta;
        double blend = 0.0;
        int crossed;
        if (!isfinite(previous) || !isfinite(current))
            continue;
        crossed = (previous < threshold && current >= threshold) || (previous >= threshold && current < threshold);
        if (!crossed)
            continue;
        delta = current - previous;
        if (fabs(delta) > 1e-12)
            blend = (threshold - previous) / delta;
        if (blend < 0.0)
            blend = 0.0;
        if (blend > 1.0)
            blend = 1.0;
        if (found >= keep_from && found < keep_from + keep_n) {
            int slot = found - keep_from;
            out_rows[slot] = rows[index] * (1.0 - blend) + rows[index + 1] * blend;
            out_cols[slot] = cols[index] * (1.0 - blend) + cols[index + 1] * blend;
            out_dists[slot] = dist[index] * (1.0 - blend) + dist[index + 1] * blend;
        }
        found++;
    }
    free(profile);
    free_path(rows, cols, dist, nrow, ncol);
    return 0;
}

/* 沿圓弧剖面找梯度峰，步驟與量測矩形的 measure_pos 相同。 */
static int arc_hits(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double angle_start, double angle_extent, double annulus,
    int interpolation, double sigma, double threshold, int transition,
    GaugeHit* hits, int room, int* found)
{
    double length = fabs(radius * angle_extent);
    int count;
    int half;
    int index;
    int locate_count;
    double* profile = 0;
    double* band = 0;
    double* ts = 0;
    double* xs = 0;
    double* values = 0;
    double* grad = 0;
    double spacing;
    double scale;
    *found = 0;
    if (length < 1.5)
        return 0;
    count = (int)(length / 0.5) + 1;
    half = gauge_round_even(annulus);
    if (half < 0)
        half = 0;
    profile = (double*)malloc((size_t)count * sizeof(double));
    band = (double*)malloc((size_t)count * 3u * sizeof(double));
    if (!profile || !band)
        goto fail;
    for (index = 0; index < count; index++) {
        double blend = (double)index / (double)(count - 1);
        double angle = angle_start + angle_extent * blend;
        double sample_row = row + radius * sin(angle);
        double sample_col = column + radius * cos(angle);
        double sum = 0.0;
        int finite = 0;
        int offset;
        for (offset = -half; offset <= half; offset++) {
            double value = gauge_measure_sample(
                gray, domain, width, height,
                sample_col + cos(angle) * (double)offset,
                sample_row + sin(angle) * (double)offset,
                interpolation);
            if (isfinite(value)) {
                sum += value;
                finite++;
            }
        }
        profile[index] = finite ? sum / (double)finite : nan("");
        band[index] = profile[index];
        band[count + index] = profile[index];
        band[2 * count + index] = profile[index];
    }
    locate_count = (int)(((double)count - 1.0) / 0.5) + 1;
    ts = (double*)malloc((size_t)locate_count * sizeof(double));
    xs = (double*)malloc((size_t)locate_count * sizeof(double));
    values = (double*)malloc((size_t)locate_count * sizeof(double));
    grad = (double*)malloc((size_t)locate_count * sizeof(double));
    if (!ts || !xs || !values || !grad)
        goto fail;
    for (index = 0; index < locate_count; index++) {
        ts[index] = ((double)count - 1.0) * (double)index / (double)(locate_count - 1);
        xs[index] = ts[index];
        values[index] = gauge_profile_sample(band, count, xs[index], 1.0);
        grad[index] = nan("");
    }
    spacing = ts[1] - ts[0];
    if (gauge_smooth(values, locate_count, sigma, 0.5) != 0)
        goto fail;
    for (index = 1; index < locate_count - 1; index++) {
        if (isfinite(values[index - 1]) && isfinite(values[index + 1]))
            grad[index] = (values[index + 1] - values[index - 1]) / (2.0 * 0.5);
    }
    scale = length / (double)(count - 1 > 0 ? count - 1 : 1);
    for (index = 2; index < locate_count - 2; index++) {
        double left = grad[index - 1];
        double mid = grad[index];
        double right = grad[index + 1];
        int positive;
        int negative;
        double denom;
        double delta;
        double at;
        double distance;
        double angle;
        if (!isfinite(left) || !isfinite(mid) || !isfinite(right))
            continue;
        positive = mid >= threshold && mid >= left && mid > right;
        negative = mid <= -threshold && mid <= left && mid < right;
        if (transition == 1 && !positive)
            continue;
        if (transition == 2 && !negative)
            continue;
        if (transition == 0 && !(positive || negative))
            continue;
        denom = left - 2.0 * mid + right;
        delta = fabs(denom) < 1e-9 ? 0.0 : 0.5 * (left - right) / denom;
        if (delta < -1.0)
            delta = -1.0;
        if (delta > 1.0)
            delta = 1.0;
        at = (double)index + delta;
        distance = at * spacing * scale;
        angle = angle_start + angle_extent * (distance / length);
        if (*found >= room) {
            free(profile);
            free(band);
            free(ts);
            free(xs);
            free(values);
            free(grad);
            return -2;
        }
        hits[*found].row = row + radius * sin(angle);
        hits[*found].column = column + radius * cos(angle);
        hits[*found].amplitude = mid;
        hits[*found].distance = distance;
        (*found)++;
    }
    free(profile);
    free(band);
    free(ts);
    free(xs);
    free(values);
    free(grad);
    return 0;
fail:
    free(profile);
    free(band);
    free(ts);
    free(xs);
    free(values);
    free(grad);
    return -1;
}

/* 沿量測弧找邊緣。找不到時 written 為 0。 */
int vizion_measure_pos_arc(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double angle_start, double angle_extent, double annulus,
    int interpolation, double sigma, double threshold, int transition, int select,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written)
{
    GaugeHit* hits = 0;
    GaugeHit* picked = 0;
    int found = 0;
    int chosen = 0;
    int room;
    int code;
    int index;
    double length;
    if (profile_ready(gray, width, height, interpolation, written) != 0)
        return -1;
    if (transition < 0 || transition > 2 || select < 0 || select > 3 || capacity < 0)
        return -1;
    length = fabs(radius * angle_extent);
    room = (int)(length / 0.25) + 8;
    if (room < 16)
        room = 16;
    hits = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    picked = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    if (!hits || !picked) {
        free(hits);
        free(picked);
        return -1;
    }
    code = arc_hits(gray, domain, width, height, row, column, radius, angle_start, angle_extent, annulus, interpolation, sigma, threshold, transition, hits, room, &found);
    if (code != 0) {
        free(hits);
        free(picked);
        return code == -2 ? -1 : code;
    }
    qsort(hits, (size_t)found, sizeof(GaugeHit), gauge_hit_cmp);
    if (gauge_pick(hits, found, select, picked, &chosen) != 0) {
        free(hits);
        free(picked);
        return -1;
    }
    *written = chosen;
    if (chosen > capacity) {
        free(hits);
        free(picked);
        return -2;
    }
    if (chosen > 0 && (!out_rows || !out_columns || !out_amps || !out_dists)) {
        free(hits);
        free(picked);
        return -1;
    }
    for (index = 0; index < chosen; index++) {
        out_rows[index] = picked[index].row;
        out_columns[index] = picked[index].column;
        out_amps[index] = picked[index].amplitude;
        out_dists[index] = index == 0 ? picked[index].distance : picked[index].distance - picked[index - 1].distance;
    }
    free(hits);
    free(picked);
    return 0;
}

/* 沿量測弧找梯度方向相反的成對邊緣。 */
int vizion_measure_pairs_arc(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double angle_start, double angle_extent, double annulus,
    int interpolation, double sigma, double threshold, int transition, int select,
    double* out_row1, double* out_col1, double* out_amp1,
    double* out_row2, double* out_col2, double* out_amp2,
    double* out_intra, double* out_inter,
    int capacity, int* written)
{
    GaugeHit* hits = 0;
    GaugeHit* ordered = 0;
    int found = 0;
    int room;
    int code;
    int index;
    int pair_n = 0;
    int chosen = 0;
    double length;
    if (profile_ready(gray, width, height, interpolation, written) != 0)
        return -1;
    if (transition < 0 || transition > 2 || select < 0 || select > 3 || capacity < 0)
        return -1;
    length = fabs(radius * angle_extent);
    room = (int)(length / 0.25) + 8;
    if (room < 16)
        room = 16;
    hits = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    ordered = (GaugeHit*)malloc((size_t)room * sizeof(GaugeHit));
    if (!hits || !ordered)
        goto fail;
    code = arc_hits(gray, domain, width, height, row, column, radius, angle_start, angle_extent, annulus, interpolation, sigma, threshold, 0, hits, room, &found);
    if (code != 0)
        goto fail;
    memcpy(ordered, hits, (size_t)found * sizeof(GaugeHit));
    qsort(ordered, (size_t)found, sizeof(GaugeHit), gauge_hit_cmp);
    index = 0;
    while (index < found - 1) {
        GaugeHit first = ordered[index];
        GaugeHit second = ordered[index + 1];
        int opposite = first.amplitude * second.amplitude < 0.0;
        int wanted = transition == 0 || (transition == 1 && first.amplitude > 0.0) || (transition == 2 && first.amplitude < 0.0);
        if (opposite && wanted) {
            if (pair_n < room) {
                hits[pair_n * 2] = first;
                hits[pair_n * 2 + 1] = second;
            }
            pair_n++;
            index += 2;
        } else {
            index += 1;
        }
    }
    if (pair_n > room)
        goto fail;
    if (pair_n == 0 || select == 0)
        chosen = pair_n;
    else if (select == 2)
        chosen = 1;
    else if (select == 3) {
        if (pair_n > 1) {
            hits[0] = hits[(pair_n - 1) * 2];
            hits[1] = hits[(pair_n - 1) * 2 + 1];
        }
        chosen = pair_n > 0 ? 1 : 0;
    } else {
        int best = 0;
        for (index = 1; index < pair_n; index++) {
            if (fabs(hits[index * 2].amplitude) > fabs(hits[best * 2].amplitude))
                best = index;
        }
        if (pair_n > 0 && best != 0) {
            hits[0] = hits[best * 2];
            hits[1] = hits[best * 2 + 1];
        }
        chosen = pair_n > 0 ? 1 : 0;
    }
    *written = chosen;
    if (chosen > capacity) {
        free(hits);
        free(ordered);
        return -2;
    }
    if (chosen > 0 && (!out_row1 || !out_col1 || !out_amp1 || !out_row2 || !out_col2 || !out_amp2 || !out_intra || !out_inter))
        goto fail;
    {
        double previous = 0.0;
        for (index = 0; index < chosen; index++) {
            GaugeHit first = hits[index * 2];
            GaugeHit second = hits[index * 2 + 1];
            out_row1[index] = first.row;
            out_col1[index] = first.column;
            out_amp1[index] = first.amplitude;
            out_row2[index] = second.row;
            out_col2[index] = second.column;
            out_amp2[index] = second.amplitude;
            out_intra[index] = second.distance - first.distance;
            out_inter[index] = index == 0 ? first.distance : first.distance - previous;
            previous = second.distance;
        }
    }
    free(hits);
    free(ordered);
    return 0;
fail:
    free(hits);
    free(ordered);
    return -1;
}

static double py_mod(double value, double modulus)
{
    double folded = fmod(value, modulus);
    if (folded < 0.0)
        folded += modulus;
    return folded;
}

/* 把超出範圍的 X 依邊界模式折回函數定義域。 */
static double map_border(const double* x, int n, double query, int border)
{
    double span = x[n - 1] - x[0];
    double rel = (query - x[0]) / span;
    if (border == 3)
        rel = py_mod(rel, 1.0);
    else {
        rel = py_mod(fabs(rel), 2.0);
        if (rel > 1.0)
            rel = 2.0 - rel;
    }
    return x[0] + rel * span;
}

/* 在已排序節點上做線性內插。 */
static double interp_inside(const double* x, const double* y, int n, double query)
{
    int lo = 0;
    int hi = n - 1;
    int index;
    double span;
    double blend;
    if (query <= x[0])
        return y[0];
    if (query >= x[n - 1])
        return y[n - 1];
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (x[mid] <= query)
            lo = mid;
        else
            hi = mid;
    }
    index = lo;
    if (index > n - 2)
        index = n - 2;
    span = x[index + 1] - x[index];
    blend = span == 0.0 ? 0.0 : (query - x[index]) / span;
    return y[index] * (1.0 - blend) + y[index + 1] * blend;
}

/* 讀一維函數在指定 X 的值。border：0 constant、1 zero、2 mirror、3 cyclic、4 error。 */
int vizion_funct_values(
    const double* x, const double* y, int n,
    const double* query, int qn, int border, double* out)
{
    int index;
    if (!x || !y || !query || !out || n < 2 || qn < 0 || border < 0 || border > 4)
        return -1;
    if (!(x[n - 1] > x[0]))
        return -1;
    for (index = 0; index < qn; index++) {
        double asked = query[index];
        int below = asked < x[0];
        int above = asked > x[n - 1];
        if ((below || above) && border == 4)
            return -3;
        if (below || above) {
            if (border == 1)
                out[index] = 0.0;
            else if (border == 0)
                out[index] = below ? y[0] : y[n - 1];
            else
                out[index] = interp_inside(x, y, n, map_border(x, n, asked, border));
        } else {
            out[index] = interp_inside(x, y, n, asked);
        }
    }
    return 0;
}

/* 從 XMin 走到不超過 XMax，依 XStep 取樣。 */
int vizion_funct_sample(
    const double* x, const double* y, int n,
    double x_min, double x_max, double x_step, int border,
    double* out, int capacity, int* written)
{
    int count;
    int index;
    double* query;
    int code;
    if (!written || !x || !y || n < 2)
        return -1;
    *written = 0;
    if (!(x_step > 0.0) || x_max < x_min || capacity < 0)
        return -1;
    count = (int)floor((x_max - x_min) / x_step + 1e-9) + 1;
    *written = count;
    if (count > capacity)
        return -2;
    if (!out)
        return -1;
    query = (double*)malloc((size_t)count * sizeof(double));
    if (!query)
        return -1;
    for (index = 0; index < count; index++)
        query[index] = x_min + (double)index * x_step;
    code = vizion_funct_values(x, y, n, query, count, border, out);
    free(query);
    return code;
}

/* 找函數為 0 的 X。剛好是 0 的點留下，跨過 0 時線性內插。連續 0 只記這一段的起點。 */
int vizion_funct_zeros(
    const double* x, const double* y, int n,
    double* out, int capacity, int* written)
{
    int index;
    int found = 0;
    if (!written || !x || !y || n < 2 || capacity < 0)
        return -1;
    for (index = 0; index < n - 1; index++) {
        double left = y[index];
        double right = y[index + 1];
        if (left == 0.0 && (index == 0 || y[index - 1] != 0.0))
            found++;
        if (left * right < 0.0)
            found++;
    }
    if (y[n - 1] == 0.0 && y[n - 2] != 0.0)
        found++;
    *written = found;
    if (found > capacity)
        return -2;
    if (found > 0 && !out)
        return -1;
    found = 0;
    for (index = 0; index < n - 1; index++) {
        double left = y[index];
        double right = y[index + 1];
        if (left == 0.0 && (index == 0 || y[index - 1] != 0.0))
            out[found++] = x[index];
        if (left * right < 0.0) {
            double blend = -left / (right - left);
            out[found++] = x[index] + blend * (x[index + 1] - x[index]);
        }
    }
    if (y[n - 1] == 0.0 && y[n - 2] != 0.0)
        out[found++] = x[n - 1];
    return 0;
}
