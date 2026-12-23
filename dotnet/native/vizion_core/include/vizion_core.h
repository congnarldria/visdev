#ifndef VIZION_CORE_H
#define VIZION_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(VIZION_BUILD)
#    define VIZION_EXPORT __declspec(dllexport)
#  else
#    define VIZION_EXPORT __declspec(dllimport)
#  endif
#  if defined(_MSC_VER) && defined(_M_IX86)
#    define VIZION_CALL __cdecl
#  else
#    define VIZION_CALL
#  endif
#else
#  define VIZION_EXPORT __attribute__((visibility("default")))
#  define VIZION_CALL
#endif

/* bit0 SSE2 可用，bit1 AVX2 可用，bit2 目前走 AVX2，bit3 走 SSE2，bit4 走純 C。 */
#define VIZION_CPU_SSE2 1
#define VIZION_CPU_AVX2 2
#define VIZION_CPU_SELECTED_AVX2 4
#define VIZION_CPU_SELECTED_SSE2 8
#define VIZION_CPU_SELECTED_SCALAR 16

VIZION_EXPORT int VIZION_CALL vizion_cpu_flags(void);

/* 灰階落在 min 與 max（含）的像素收成水平行程。
   rows 傳 NULL 時只回傳段數。成功回 0，參數錯誤 -1，緩衝不夠 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_threshold_runs(
    const uint8_t* gray, int width, int height, int min_gray, int max_gray,
    int* rows, int* columns, int* lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_threshold_selftest(void);

/* 八連通。輸出行程依物件排好，物件順序是掃描時第一次遇到的那段。回傳物件數，失敗 -1。 */
VIZION_EXPORT int VIZION_CALL vizion_connection8(
    const int* rows, const int* columns, const int* lengths, int count, int height,
    int* out_rows, int* out_columns, int* out_lengths, int* out_offsets, int* out_counts);

VIZION_EXPORT int VIZION_CALL vizion_area_center(
    const int* rows, const int* columns, const int* lengths, int count,
    int* area, double* row, double* column);

VIZION_EXPORT int VIZION_CALL vizion_bounds(
    const int* rows, const int* columns, const int* lengths, int count,
    int* row1, int* column1, int* row2, int* column2);

/* mode 0 交集、1 聯集、2 相減。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_combine(
    const int* left_rows, const int* left_columns, const int* left_lengths, int left_count,
    const int* right_rows, const int* right_columns, const int* right_lengths, int right_count,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 畫布上把有像素與沒像素對調。 */
VIZION_EXPORT int VIZION_CALL vizion_region_complement(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 軸對齊矩形區域行程。座標含頭含尾並夾在畫布內。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_rect(
    int row1, int column1, int row2, int column2, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 實心圓形區域行程。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_circle(
    int row, int column, int radius, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* kind 0 填滿、1 一像素外框。channels 為 1 或 3。 */
VIZION_EXPORT int VIZION_CALL vizion_paint_region_runs(
    uint8_t* pixels, int width, int height, int channels,
    const int* rows, const int* columns, const int* lengths, int count,
    int gray, int kind);

VIZION_EXPORT int VIZION_CALL vizion_region_basic_selftest(void);

/* 依左上角與寬高複製像素。channels 為 1 或 3。 */
VIZION_EXPORT int VIZION_CALL vizion_crop_image(
    const uint8_t* src, int src_width, int src_height, int channels,
    int top, int left, int width, int height, uint8_t* dst);

/* 先填背景再把行程塗成前景。 */
VIZION_EXPORT int VIZION_CALL vizion_region_to_bin(
    uint8_t* dst, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    int foreground, int background);

/* metric 0 歐氏、1 街區、2 棋盤。foreground 非 0 時區域距離為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_transform(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, int foreground, uint8_t* dst);

/* 平移行程，移出畫布的部分切掉。 */
VIZION_EXPORT int VIZION_CALL vizion_region_move(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int drow, int dcol,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* mode 0 上下、1 左右、2 轉置。轉置後寬高交換。 */
VIZION_EXPORT int VIZION_CALL vizion_region_mirror(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int mode,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 最近鄰縮放。輸出寬高至少 1。 */
VIZION_EXPORT int VIZION_CALL vizion_region_zoom(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double scale_width, double scale_height,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_xform_selftest(void);

/* 仿射最近鄰轉換區域行程，畫布大小不變。hom 為六個仿射係數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_affine(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double m00, double m01, double m02, double m10, double m11, double m12,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 矩形裁切行程。座標含頭含尾。 */
VIZION_EXPORT int VIZION_CALL vizion_region_clip(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int row1, int column1, int row2, int column2,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 多邊形頂點填滿區域。 */
VIZION_EXPORT int VIZION_CALL vizion_region_fill_polygon(
    const double* rows, const double* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 旋轉矩形。角度弳度，兩半軸非負。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_rect2(
    double row, double column, double phi, double length1, double length2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 實心橢圓，半軸須大於 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_ellipse(
    double row, double column, double phi, double radius1, double radius2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 依列再行列出前景像素。out 傳 NULL 時只回傳點數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_enumerate_points(
    const int* rows, const int* columns, const int* lengths, int count,
    int* out_rows, int* out_columns, int capacity, int* written);

/* 離散點收成區域。 */
VIZION_EXPORT int VIZION_CALL vizion_region_from_points(
    const int* rows, const int* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* mode 0 rectangle1、1 convex、2 outer_circle、3 inner_circle、4 rectangle2、5 ellipse。 */
VIZION_EXPORT int VIZION_CALL vizion_region_shape_trans(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 區域內最大內切圓。空區域失敗。半徑是歐氏距離。 */
VIZION_EXPORT int VIZION_CALL vizion_region_inner_circle(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* out_row, int* out_column, double* out_radius);

/* 一像素寬線段，超出畫布的部分略過。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_line(
    int begin_row, int begin_col, int end_row, int end_col,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 測試點是否在行程內。越界寫 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_test_points(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const int* query_rows, const int* query_cols, int query_count, int* flags);

/* 對角轉置。轉出畫布的點丟掉。 */
VIZION_EXPORT int VIZION_CALL vizion_region_transpose(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double origin_row, double origin_col,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 依間距畫格線，合成一個區域。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_grid_lines(
    int row_steps, int column_steps, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 用水平線段畫區域。結束行含在內。 */
VIZION_EXPORT int VIZION_CALL vizion_region_from_runs(
    const int* rows, const int* begins, const int* ends, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_geom_selftest(void);

/* 外輪廓點列。空區域 written 為 0。rows 傳 NULL 時只回傳點數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_contour(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* out_rows, int* out_columns, int capacity, int* written);

/* 投影最近鄰。hom_count 為 6 或 9。奇異矩陣失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_region_projective(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const double* hom, int hom_count,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 骨架端點與交叉點。空區域兩邊 written 都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_junctions(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* end_rows, int* end_columns, int* end_lengths, int end_capacity, int* end_written,
    int* joint_rows, int* joint_columns, int* joint_lengths, int joint_capacity, int* joint_written);

/* 最大軸對齊內接矩形。空區域失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_region_inner_rectangle1(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* row1, int* column1, int* row2, int* column2);

/* 兩個區域的漢明距離與相似度。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hamming(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* distance, double* similarity);

VIZION_EXPORT int VIZION_CALL vizion_region_trace_selftest(void);

/* 沿著較長邊切開。out_rows 傳 NULL 時只回傳段數與物件數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_partition_dynamic(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double distance, double percent,
    int* out_rows, int* out_columns, int* out_lengths,
    int* out_offsets, int* out_counts,
    int run_capacity, int piece_capacity,
    int* written, int* pieces);

/* 兩個區域的對稱差。 */
VIZION_EXPORT int VIZION_CALL vizion_region_symm_difference(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 5×5 歐氏距離是否不超過上限。空區域 near 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_near(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, double max_distance, int* near);

/* 去掉長度小於或等於上限的水平行程。 */
VIZION_EXPORT int VIZION_CALL vizion_region_eliminate_runs(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int elim_shorter,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 取出沒碰到影像邊緣的孔洞像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_holes(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_split_selftest(void);

/* 最大外輪廓收成多邊形。空區域 written 為 0。Tolerance 不能是負的。 */
VIZION_EXPORT int VIZION_CALL vizion_region_polygon(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double tolerance,
    int* out_rows, int* out_columns, int capacity, int* written);

/* 圓扇形。角度是弳度，半徑四捨五入後不能是負的。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_circle_sector(
    double row, double column, double radius, double start_angle, double end_angle,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 橢圓扇形。半徑必須大於 0，整圈仍走橢圓掃描。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_ellipse_sector(
    double row, double column, double phi, double radius1, double radius2, double start_angle, double end_angle,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 第一個區域是否完全落在第二個裡面。空區域算被包含。 */
VIZION_EXPORT int VIZION_CALL vizion_region_subset(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* subset);

/* 兩個區域的像素是否完全相同。 */
VIZION_EXPORT int VIZION_CALL vizion_region_equal(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* equal);

/* 把區域塗成 1 到 255 的標籤。 */
VIZION_EXPORT int VIZION_CALL vizion_region_paint_label(
    uint8_t* labels, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count, int label);

/* 每個非零灰階一個物件，依灰階由小到大。 */
VIZION_EXPORT int VIZION_CALL vizion_label_to_region(
    const uint8_t* gray, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths,
    int* out_offsets, int* out_counts,
    int run_capacity, int object_capacity,
    int* written, int* objects);

/* 軸對齊外接框。空區域失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_region_box(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* row1, int* column1, int* row2, int* column2);

/* 外接框方位。direction 0 left、1 right、2 above、3 below。邊貼著不算。 */
VIZION_EXPORT int VIZION_CALL vizion_spatial_hit(
    int row1, int column1, int row2, int column2,
    int ref_row1, int ref_column1, int ref_row2, int ref_column2,
    int direction, int* hit);

VIZION_EXPORT int VIZION_CALL vizion_region_sector_selftest(void);

/* metric 0 chessboard、1 city-block、2 euclidean。空區域失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_thickness_image(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, uint8_t* dst);

/* 離邊界最遠的點。一樣遠時留列最小、再來行最小。 */
VIZION_EXPORT int VIZION_CALL vizion_thickness_peak(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, int* row, int* column, double* distance);

/* 中線上最細的點。一樣細時留列最小、再來行最小。 */
VIZION_EXPORT int VIZION_CALL vizion_thickness_neck(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, int* row, int* column, double* distance);

/* 中線距離的平均。 */
VIZION_EXPORT int VIZION_CALL vizion_thickness_mean(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, double* mean);

/* 最細距離除以最厚距離。 */
VIZION_EXPORT int VIZION_CALL vizion_neck_ratio(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, double* ratio);

/* 前景距離總和。 */
VIZION_EXPORT int VIZION_CALL vizion_thickness_sum(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int metric, double* sum);

/* 留下距離落在上下限之間的像素。寫反了會對調。 */
VIZION_EXPORT int VIZION_CALL vizion_band_thickness(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double low, double high, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_thick_selftest(void);

/* 兩個區域的重疊、只在第一個、聯集與第一個的面積。空區域失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_region_overlap(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int* inter, int* only, int* union_area, int* area1);

/* 留下只在其中一邊的像素。空區域失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_region_xor(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_overlap_selftest(void);

/* 第一組到第二組的最近距離。重疊是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_objects(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* distance);

/* 第一組裡離第二組最遠的距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_objects_far(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* distance);

/* 兩組最接近的像素。一樣近時留列最小、再來行最小。 */
VIZION_EXPORT int VIZION_CALL vizion_nearest_object_point(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* row1, int* column1, int* row2, int* column2, double* distance);

/* 第一組裡離第二組最遠的像素，並回報第二組上最近的點。 */
VIZION_EXPORT int VIZION_CALL vizion_farthest_object_point(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* row1, int* column1, int* row2, int* column2, double* distance);

/* 第二組中心減第一組中心。中心是像素座標的平均。 */
VIZION_EXPORT int VIZION_CALL vizion_centroid_offset(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, double* row, double* column);

/* 兩個中心依指定距離的間隔。 */
VIZION_EXPORT int VIZION_CALL vizion_centroid_distance(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* distance);

/* 留下第一組裡距離等於最近距離的像素。 */
VIZION_EXPORT int VIZION_CALL vizion_facing_region(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_distance_selftest(void);

/* 物件中心相對參考中心的方位角。0 度朝右，順時針往下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_angle(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, double* angle);

/* 用中心比較物件是否落在參考的指定一側。0 右、1 左、2 下、3 上。 */
VIZION_EXPORT int VIZION_CALL vizion_select_side(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int side, int* keep);

/* 留下兩邊都不在、而且到兩邊距離加起來等於分隔距離的像素。 */
VIZION_EXPORT int VIZION_CALL vizion_gap_region(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 空隙的像素數。碰到或重疊是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_gap_area(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* area);

/* 最近距離減 1。碰到或重疊是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_gap_width(
    const int* rows1, const int* columns1, const int* lengths1, int count1,
    const int* rows2, const int* columns2, const int* lengths2, int count2,
    int width, int height, int metric, double* gap_width);

VIZION_EXPORT int VIZION_CALL vizion_region_side_selftest(void);

/* 每個像素分給最近的物件。距離相同時算排前面的物件。範圍外是 -1。domain_count 小於 0 表示整張影像。 */
VIZION_EXPORT int VIZION_CALL vizion_partition_owner(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    const int* domain_rows, const int* domain_columns, const int* domain_lengths, int domain_count,
    int* owner);

/* 每個物件分到的像素數。沒分到是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_partition_area(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, double* areas);

/* 把地盤畫成標籤影像。1 是第一個物件。超過 255 個物件會失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_partition_label(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, uint8_t* labels);

/* 這個點分給第幾個物件。編號從 1 開始。 */
VIZION_EXPORT int VIZION_CALL vizion_owner_index(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, int row, int column, int* index);

/* 留下指定物件的地盤。沒分到時行程數是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_partition_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    const int* domain_rows, const int* domain_columns, const int* domain_lengths, int domain_count,
    int object,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 留下指定物件地盤交界的那一層像素。 */
VIZION_EXPORT int VIZION_CALL vizion_partition_border_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, int object,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 留下兩個以上物件一樣近的像素。 */
VIZION_EXPORT int VIZION_CALL vizion_tie_region(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_partition_selftest(void);

/* 留下凸包補不上、而且深度達到下限的缺口。每個缺口各自一段行程。 */
VIZION_EXPORT int VIZION_CALL vizion_region_defects(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double min_depth, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* offsets, int* counts, int defect_cap, int* defect_count,
    double* depths, int* point_rows, int* point_columns);

VIZION_EXPORT int VIZION_CALL vizion_region_defect_selftest(void);

/* 先把外輪廓填滿，再算出每個物件被誰包住、裡面有幾個、被幾層包住。 */
VIZION_EXPORT int VIZION_CALL vizion_region_nesting(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    int* holders, int* inside, int* depth);

VIZION_EXPORT int VIZION_CALL vizion_region_nest_selftest(void);

/* 每個物件到影像四邊的空隙、最近距離，以及掃描時第一個最近點和它靠哪一邊。 */
VIZION_EXPORT int VIZION_CALL vizion_region_border(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    int* top, int* bottom, int* left, int* right, int* distance,
    int* point_rows, int* point_columns, int* sides);

VIZION_EXPORT int VIZION_CALL vizion_region_border_selftest(void);

/* 每個物件到最近另一個物件的距離、編號、最近點，以及在上限內有幾個鄰居。 */
VIZION_EXPORT int VIZION_CALL vizion_region_neighbors(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int metric, double max_distance,
    double* distances, int* indexes, int* point_rows, int* point_columns, int* neighbor_counts);

/* 每個有碰到別人的物件，留下距離在上限內的那一層像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_contact(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double max_distance, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* piece_offsets, int* piece_counts, int piece_cap, int* piece_count);

/* 距離在上限內的物件合成一塊。間接碰到也算。順序依原來最前面的那個。 */
VIZION_EXPORT int VIZION_CALL vizion_region_union_touching(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double max_distance, int metric,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* piece_offsets, int* piece_counts, int piece_cap, int* piece_count);

VIZION_EXPORT int VIZION_CALL vizion_region_neighbor_selftest(void);

/* 每個物件和對應範本的形狀分數。範本只有一個時會拿去比對每一個物件。 */
VIZION_EXPORT int VIZION_CALL vizion_region_shape_scores(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height, int pat_width, int pat_height, int method,
    double* scores);

/* 每個物件外輪廓的七個 Hu 不變矩，不看位置、角度和大小。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hu_moments(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double* hu);

VIZION_EXPORT int VIZION_CALL vizion_region_match_selftest(void);

/* 物件中心與長軸相對範本的位移和轉角。範本只有一個時會拿去比對每一個物件。 */
VIZION_EXPORT int VIZION_CALL vizion_region_align_pose(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height, double* drow, double* dcol, double* dphi);

/* 把物件搬到範本上，並算出重疊、差集與蓋住比例。center 只平移，rigid 再轉長軸。 */
VIZION_EXPORT int VIZION_CALL vizion_region_align_apply(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    const int* pat_rows, const int* pat_columns, const int* pat_lengths, int pat_run_count,
    const int* pat_offsets, const int* pat_counts, int patterns,
    int width, int height, int mode,
    double* overlap, double* mismatch, double* cover,
    int* placed_rows, int* placed_columns, int* placed_lengths, int placed_capacity, int* placed_written,
    int* placed_offsets, int* placed_counts, int placed_cap, int* placed_pieces,
    int* miss_rows, int* miss_columns, int* miss_lengths, int miss_capacity, int* miss_written,
    int* miss_offsets, int* miss_counts, int miss_cap, int* miss_pieces);

VIZION_EXPORT int VIZION_CALL vizion_region_align_selftest(void);

/* 依物件中心分列，再用同一列最小相鄰間距編行號。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grid_view(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap,
    int* row_index, int* col_index, int* sort_order,
    int* cluster_count, int* max_col,
    double* row_pitch, double* col_pitch, double* origin,
    double* object_row, double* object_col, double* cluster_row);

/* 某一列缺掉的行補成矩形，列由上到下、行由左到右。 */
VIZION_EXPORT int VIZION_CALL vizion_region_missing_cell(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int miss_cap, int* miss_count);

/* 像素值寫成行號，後面的物件蓋掉重疊處。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grid_label(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, double gap, uint8_t* label);

VIZION_EXPORT int VIZION_CALL vizion_region_grid_selftest(void);

/* 每個物件的橫條數、直條數、最長高度、最長寬度與空隙次數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_stripe_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    int* row_runs, int* col_runs, int* longest_rows, int* longest_cols,
    int* row_gaps, int* col_gaps);

/* 留下最長的橫條或直條，一樣長時留上面或左邊，空白不補。 */
VIZION_EXPORT int VIZION_CALL vizion_region_stripe_keep(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int direction,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

VIZION_EXPORT int VIZION_CALL vizion_region_stripe_selftest(void);

/* 每個物件的對稱分數、對不上的像素，以及外框中心。 */
VIZION_EXPORT int VIZION_CALL vizion_region_symmetry_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int axis,
    double* score, double* miss, double* center_row, double* center_col);

/* 依模式留下對不上、對得上，或以自己的中心翻面。完全對稱時對不上的物件不留下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_symmetry_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int axis, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

VIZION_EXPORT int VIZION_CALL vizion_region_symmetry_selftest(void);

/* 每個物件的最上、最下、最左、最右端點。平手時留左或上。 */
VIZION_EXPORT int VIZION_CALL vizion_region_end_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height,
    double* top_row, double* top_col, double* bottom_row, double* bottom_col,
    double* left_row, double* left_col, double* right_row, double* right_col);

/* 留下最上、最下的整列，或最左、最右的整行。 */
VIZION_EXPORT int VIZION_CALL vizion_region_end_edge(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int side,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

VIZION_EXPORT int VIZION_CALL vizion_region_end_selftest(void);

/* 每個物件有幾個洞，以及洞占補滿後的比例。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hole_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int* hole_count, double* ratio);

/* mode 0 拆開每個洞，1 留最大的洞，2 把洞補回物件。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hole_piece(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

VIZION_EXPORT int VIZION_CALL vizion_region_hole_selftest(void);

/* 每個物件在方框裡外的像素、比例，以及跑出去的距離。metric 0 是 chessboard，1 是 city-block。 */
VIZION_EXPORT int VIZION_CALL vizion_region_window_facts(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int row1, int column1, int row2, int column2, int metric,
    int* inside, int* outside, double* ratio, int* depth);

/* 留下跑出方框的像素。完全在裡面的物件不留下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_window_overflow(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int row1, int column1, int row2, int column2,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

VIZION_EXPORT int VIZION_CALL vizion_region_window_selftest(void);

/* 多個物件聯集後測試點。座標已四捨五入，越界寫 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_test_points_union(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, const int* query_rows, const int* query_cols, int query_count, int* flags);

/* 依 OpenCV 5 填滿多邊形。座標會四捨五入。 */
VIZION_EXPORT int VIZION_CALL vizion_region_fill_poly_cv(
    const double* rows, const double* columns, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 每條輪廓各自填滿。最後一點若和起點相同會先拿掉。 */
VIZION_EXPORT int VIZION_CALL vizion_region_fill_poly_xld(
    const double* rows, const double* columns, int point_count,
    const int* offsets, const int* counts, int contours,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

/* 去掉沒有鄰居的像素。mode 0 是 n_4，1 是 n_8。 */
VIZION_EXPORT int VIZION_CALL vizion_region_remove_noise(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

/* 無限直線。距離不超過 0.5 的像素留下。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_hline(
    double phi, double distance, int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_fill_selftest(void);

/* 依寬高與百分比的 numpy PCG64 排列挑出前景像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_random(
    int width, int height, double percent,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 長軸接近水平時回傳列跨距，接近垂直時回傳行跨距。空區域是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_region_thickness(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int* thickness);

/* 直方圖柱。成功時寫回畫布寬高。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_histo(
    const double* values, int count, double row, double column, double scale,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 一列固定矩形，物件之間空一像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gen_random_rects(
    int wide, int tall, int count,
    int* out_width, int* out_height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_offsets, int* out_counts, int piece_cap, int* pieces);

/* 聯集後依列優先拿掉 Distance 個前景像素。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hamming_change(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* offsets, const int* counts, int objects,
    int width, int height, int distance,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 外框鏈碼。空區域回 -3。單點時 written 為 0。chain 傳 NULL 時只回傳碼數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_chain(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* start_row, int* start_column, int* chain, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_last_selftest(void);

VIZION_EXPORT int VIZION_CALL vizion_region_selftest(void);

/* 灰階矩形原點是 k/2，不把偶數補成奇數。dilate 非 0 表示膨脹，圖外膨脹當 0、侵蝕當 255。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_rect(
    const uint8_t* src, uint8_t* dst, int width, int height, int mask_height, int mask_width, int dilate);

VIZION_EXPORT int VIZION_CALL vizion_gray_ellipse(
    const uint8_t* src, uint8_t* dst, int width, int height, int radius, int dilate);

/* bothat 為 0 是頂帽，為 1 是底帽。圖外不參與最小最大。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_hat(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    const uint8_t* kernel, int kernel_height, int kernel_width, int bothat);

/* 正方形頂帽或底帽。size 要是正奇數。black 非 0 是底帽。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_spot(
    const uint8_t* src, uint8_t* dst, int width, int height, int size, int black);

/* 大於 0 的像素細成骨架，灰階留在骨架上。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_skeleton(
    const uint8_t* src, uint8_t* dst, int width, int height);

/* 區域行程裡的灰階加總。domain 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_spot_volume(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double* volume);

/* 區域矩形偶數寬高會加 1。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_rect(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int kernel_width, int kernel_height, int dilate,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_region_disk(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double radius, int dilate,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 視窗裡前景達到 Rank 就留下。偶數寬高不補成奇數，圖外當 0。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_rank(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int mask_width, int mask_height, int rank,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* outer 為 0 是 inner 邊界，為 1 是 outer 邊界。結構元素是 3x3 矩形。 */
VIZION_EXPORT int VIZION_CALL vizion_region_boundary(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int outer,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 正方形開運算或閉運算後，用 3x3 沿著原圖長回去。size 要是正奇數。closing 非 0 是閉運算重建。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_reconstruct(
    const uint8_t* src, uint8_t* dst, int width, int height, int size, int closing);

/* 區域行程裡的灰階取平均。domain 可為 NULL。空的區域回 -1。 */
VIZION_EXPORT int VIZION_CALL vizion_spot_mean(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double* mean);

/* 區域裡最高的灰階。一樣高時留列最小、再來行最小。 */
VIZION_EXPORT int VIZION_CALL vizion_spot_extreme(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, int* row, int* column, double* height_out);

/* 區域裡灰階落在下限和上限之間的像素。兩端都含，寫反了會對調。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_spot_band(
    const uint8_t* hat, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double low, double high,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 重建比開運算更亮的像素收成行程。domain 可為 NULL。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_opening_gain(
    const uint8_t* opened, const uint8_t* restored, int width, int height, const uint8_t* domain,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 區域行程裡 left 大於 right 的差加總。domain 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_gain_volume(
    const uint8_t* left, const uint8_t* right, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    const uint8_t* domain, double* volume);

/* 閉運算比重建更亮的像素收成行程。domain 可為 NULL。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_closing_gain(
    const uint8_t* closed, const uint8_t* restored, int width, int height, const uint8_t* domain,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* mode：0 侵蝕、1 膨脹、2 開、3 閉。原點在結構元素外框中心。 */
VIZION_EXPORT int VIZION_CALL vizion_region_kernel(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const uint8_t* kernel, int kernel_height, int kernel_width, int mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 十字 3x3 細化，留下單一區域骨架。out 傳 NULL 時只回傳段數。 */
VIZION_EXPORT int VIZION_CALL vizion_region_skeleton(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 八鄰域至少三個的交叉點拿掉，剩下的行程仍是一整份骨架。 */
VIZION_EXPORT int VIZION_CALL vizion_region_split_skeleton(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* region_mode 非 0 只拆重疊。物件行程依序排在 rows 裡，用 offsets 與 counts 分組。 */
VIZION_EXPORT int VIZION_CALL vizion_region_expand(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* object_offsets, const int* object_counts, int object_n,
    const int* forbid_rows, const int* forbid_columns, const int* forbid_lengths, int forbid_count,
    int width, int height, int iterations, int region_mode,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* object_run_counts);

/* 只填不連到影像邊緣、特徵落在範圍裡的洞。feature：0 面積、1 圓度、2 緊密度、3 ra、4 rb、5 異向性。 */
VIZION_EXPORT int VIZION_CALL vizion_fill_up_shape(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int feature, double min_value, double max_value,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 每個物件各自拿掉只有一個八鄰居的端點。iterations 0 到 100。 */
VIZION_EXPORT int VIZION_CALL vizion_region_prune(
    const int* rows, const int* columns, const int* lengths, int run_count,
    const int* object_offsets, const int* object_counts, int object_n,
    int width, int height, int iterations,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* object_run_counts);

/* kernel 1 要前景、-1 要背景、0 不管。原點在合起來的外框中心。 */
VIZION_EXPORT int VIZION_CALL vizion_region_hitmiss(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, const int8_t* kernel, int kernel_height, int kernel_width,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written);

/* 物件行程依 offsets 與 counts 分組。start 從 0 起算。 */
VIZION_EXPORT int VIZION_CALL vizion_objects_copy(
    const int* rows, const int* columns, const int* lengths,
    const int* object_offsets, const int* object_counts, int object_n,
    int start, int number,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_counts, int* out_n);

VIZION_EXPORT int VIZION_CALL vizion_objects_remove(
    const int* rows, const int* columns, const int* lengths,
    const int* object_offsets, const int* object_counts, int object_n,
    const int* drop, int drop_n,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_counts, int* out_n);

VIZION_EXPORT int VIZION_CALL vizion_objects_splice(
    const int* rows, const int* columns, const int* lengths,
    const int* object_offsets, const int* object_counts, int object_n,
    int start, int remove_n,
    const int* add_rows, const int* add_columns, const int* add_lengths,
    const int* add_offsets, const int* add_counts, int add_n,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* written,
    int* out_counts, int* out_n);

VIZION_EXPORT int VIZION_CALL vizion_morph_selftest(void);

/* 平均遮罩至少 1。高斯 Size 是大於等於 3 的奇數。邊界是 REFLECT_101。 */
VIZION_EXPORT int VIZION_CALL vizion_mean(
    const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height);

VIZION_EXPORT int VIZION_CALL vizion_gauss(
    const uint8_t* src, uint8_t* dst, int width, int height, int size);

VIZION_EXPORT int VIZION_CALL vizion_filter_selftest(void);

/* 形狀比對與正規相關在金字塔每一層的分數。雙線性取樣用 SIMD。 */
VIZION_EXPORT double VIZION_CALL vizion_shape_score(
    const float* gx, const float* gy, const float* mag, int width, int height,
    double column, double row, const float* mx, const float* my, const float* mgx, const float* mgy,
    int count, double min_contrast);

VIZION_EXPORT double VIZION_CALL vizion_ncc_correlate(
    const float* gray, int width, int height, const float* x, const float* y, const float* value,
    int count, double column, double row, int absolute);

VIZION_EXPORT int VIZION_CALL vizion_score_selftest(void);

/* 沿一列量亮條。找不到回 1。左緣、右緣是半像素加拋物線偏差。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_row(const uint8_t* row, int width, double* left, double* right);

/* transition：0 全部、1 由暗到亮、2 由亮到暗。座標是行、列，和影像 x、y 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_scan(
    const uint8_t* gray, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written);

VIZION_EXPORT int VIZION_CALL vizion_measure_selftest(void);

/* 可分離高斯導數、梯度模和法線上的非極大抑制。核由呼叫端算好。成功回 0。 */
VIZION_EXPORT int VIZION_CALL vizion_subpix(
    const float* gray, int width, int height,
    const float* smooth, int smooth_len, const float* deriv, int deriv_len,
    float* dx, float* dy, float* magnitude, float* normal_x, float* normal_y,
    float* shift, uint8_t* center);

/* 套用已建好的去畸變對照表。雙線性，圖外 0，四捨五入遠離 0。 */
VIZION_EXPORT int VIZION_CALL vizion_remap(
    const uint8_t* src, int width, int height,
    const double* map_x, const double* map_y, uint8_t* dst);

VIZION_EXPORT int VIZION_CALL vizion_edge_selftest(void);

/* 3x3 Sobel。邊界把 -1 映到 0。gx、gy、模長和 C# 的 float 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_sobel(
    const uint8_t* gray, int width, int height, float* gx, float* gy, float* mag);

VIZION_EXPORT int VIZION_CALL vizion_sobel_selftest(void);

/* 5 點高斯 [1,4,6,4,1] 後隔點取樣。輸出寬高是 (n+1)/2。 */
VIZION_EXPORT int VIZION_CALL vizion_pyrdown(const uint8_t* src, int width, int height, uint8_t* dst);

VIZION_EXPORT int VIZION_CALL vizion_pyrdown_selftest(void);

/* BGR 轉灰階。count 是像素數，來源是 count*3。和 OpenCV 的整數式相同。 */
VIZION_EXPORT int VIZION_CALL vizion_bgr_gray(const uint8_t* bgr, int count, uint8_t* gray);

VIZION_EXPORT int VIZION_CALL vizion_bgr_selftest(void);

/* 逐像素灰階。op：0 反相、1 乘加、2 相加、3 相減、4 相乘、5 絕對差、6 較小、7 較大、
   8 相除（分母 0 得到 0）、9 強化 a+(a-b)*mult、10 (a-b)+b*mult+add。
   先用 float 算，再截到 0..255，小數直接丟掉，和 NumPy 的 uint8 相同。b 在反相和乘加時可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_arith(
    const uint8_t* a, const uint8_t* b, uint8_t* dst, int count,
    int op, double mult, double add);

/* 單通道中值。ksize 是正奇數。邊界重複邊緣像素，和 cv2.medianBlur 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_median_image(
    const uint8_t* src, uint8_t* dst, int width, int height, int ksize);

VIZION_EXPORT int VIZION_CALL vizion_arith_selftest(void);

/* 單通道直方圖等化，和 cv2.equalizeHist 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_equalize(const uint8_t* src, uint8_t* dst, int count);

/* 彩色只等化 YCrCb 的 Y，和 cv2.equalizeHist 套在亮度上相同。count 是像素數。 */
VIZION_EXPORT int VIZION_CALL vizion_equalize_bgr(const uint8_t* src, uint8_t* dst, int count);

/* 拉平照明。遮罩是正奇數。domain 非 0 才算平均，算完定義域外寫 0。domain 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_illuminate(
    const uint8_t* src, uint8_t* dst, int width, int height,
    int mask_width, int mask_height, double factor, const uint8_t* domain);

/* 最小值拉到 0、最大值拉到 255。domain 非 0 才參與統計；domain 為 0 的像素輸出 0。domain 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_scale_max(
    const uint8_t* src, uint8_t* dst, int count, const uint8_t* domain);

/* BGR 拆成三張、或由藍紅綠合成。count 是像素數。 */
VIZION_EXPORT int VIZION_CALL vizion_split_bgr(
    const uint8_t* bgr, uint8_t* blue, uint8_t* green, uint8_t* red, int count);
VIZION_EXPORT int VIZION_CALL vizion_merge_bgr(
    const uint8_t* blue, const uint8_t* green, const uint8_t* red, uint8_t* bgr, int count);

/* 記憶體是紅、綠、藍。space：0 hsv、1 lab、2 yuv。數值和 OpenCV 的 8 位元轉換相同。 */
VIZION_EXPORT int VIZION_CALL vizion_rgb_convert(
    const uint8_t* red, const uint8_t* green, const uint8_t* blue,
    uint8_t* first, uint8_t* second, uint8_t* third, int count, int space);

VIZION_EXPORT int VIZION_CALL vizion_tone_selftest(void);

/* 次方先除 255 再乘回來。log/exp 的 natural 非 0 表示自然對數或 e 的次方。
   gamma 的 encode 非 0 表示次方用 1/gamma。range 把 low..high 拉到 0..255，小數直接丟掉。
   bits：0 且、1 或、2 互斥或、3 否定。否定時 b 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_sqrt(const uint8_t* src, uint8_t* dst, int count);
VIZION_EXPORT int VIZION_CALL vizion_gray_pow(const uint8_t* src, uint8_t* dst, int count, double exponent);
VIZION_EXPORT int VIZION_CALL vizion_gray_log(const uint8_t* src, uint8_t* dst, int count, int natural);
VIZION_EXPORT int VIZION_CALL vizion_gray_exp(const uint8_t* src, uint8_t* dst, int count, int natural);
VIZION_EXPORT int VIZION_CALL vizion_gray_abs(const uint8_t* src, uint8_t* dst, int count);
VIZION_EXPORT int VIZION_CALL vizion_gray_gamma(
    const uint8_t* src, uint8_t* dst, int count,
    double gamma, double offset, double threshold, double max_gray, int encode);
VIZION_EXPORT int VIZION_CALL vizion_gray_range(const uint8_t* src, uint8_t* dst, int count, double low, double high);
VIZION_EXPORT int VIZION_CALL vizion_gray_bits(const uint8_t* a, const uint8_t* b, uint8_t* dst, int count, int op);
/* op：0 否定、1 遮罩、2 左移、3 右移、4 抽出一個位元。移 8 位以上變成 0。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_bitconst(const uint8_t* src, uint8_t* dst, int count, int op, int amount);
VIZION_EXPORT int VIZION_CALL vizion_map_selftest(void);

/* 高通用奇數遮罩。標準差允許偶數遮罩。灰階差的遮罩是高、寬。拉普拉斯 ksize 是 3、5 或 7。 */
VIZION_EXPORT int VIZION_CALL vizion_highpass(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height);
VIZION_EXPORT int VIZION_CALL vizion_deviation(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height);
VIZION_EXPORT int VIZION_CALL vizion_gray_span(const uint8_t* src, uint8_t* dst, int width, int height, int mask_height, int mask_width);
VIZION_EXPORT int VIZION_CALL vizion_laplace(const uint8_t* src, uint8_t* dst, int width, int height, int ksize, int eight, int absolute);
VIZION_EXPORT int VIZION_CALL vizion_local_selftest(void);

/* 填灰、查表、0.299/0.587/0.114 四捨五入。塗灰時 mask 為 0 的像素保留底圖，mask 可為 NULL。
   rank 的 border：0 重複邊緣、1 REFLECT_101、2 循環。遮罩是 1 到 7 的奇數。 */
VIZION_EXPORT int VIZION_CALL vizion_fill(uint8_t* dst, int count, int value);
VIZION_EXPORT int VIZION_CALL vizion_lut(const uint8_t* src, uint8_t* dst, int count, const uint8_t* table);
VIZION_EXPORT int VIZION_CALL vizion_rgb3_gray(const uint8_t* red, const uint8_t* green, const uint8_t* blue, uint8_t* gray, int count);
VIZION_EXPORT int VIZION_CALL vizion_paint(
    const uint8_t* base, const uint8_t* source, uint8_t* dst,
    int width, int height, int base_channels, int source_channels, const uint8_t* mask);
VIZION_EXPORT int VIZION_CALL vizion_rank(
    const uint8_t* src, uint8_t* dst, int width, int height,
    int mask_width, int mask_height, int rank, int border);
VIZION_EXPORT int VIZION_CALL vizion_prewitt(const uint8_t* src, uint8_t* dst, int width, int height);
VIZION_EXPORT int VIZION_CALL vizion_roberts(const uint8_t* src, uint8_t* dst, int width, int height, int sum_abs);
VIZION_EXPORT int VIZION_CALL vizion_binomial(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height);
VIZION_EXPORT int VIZION_CALL vizion_paint_selftest(void);

/* 羅盤邊緣、兩個方向圖的角度、局部中距。wave：0 正弦、1 餘弦、2 正切、3 反正弦、4 反餘弦、5 反正切。 */
VIZION_EXPORT int VIZION_CALL vizion_kirsch(const uint8_t* src, uint8_t* dst, int width, int height);
VIZION_EXPORT int VIZION_CALL vizion_frei(const uint8_t* src, uint8_t* dst, int width, int height);
VIZION_EXPORT int VIZION_CALL vizion_robinson_amp(const uint8_t* src, uint8_t* dst, int width, int height);
VIZION_EXPORT int VIZION_CALL vizion_robinson_dir(const uint8_t* src, uint8_t* dst, int width, int height);
VIZION_EXPORT int VIZION_CALL vizion_atan2_gray(const uint8_t* vertical, const uint8_t* horizontal, uint8_t* dst, int count);
VIZION_EXPORT int VIZION_CALL vizion_midrange(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height);
VIZION_EXPORT int VIZION_CALL vizion_wave(const uint8_t* src, uint8_t* dst, int count, int op);
VIZION_EXPORT int VIZION_CALL vizion_compass_selftest(void);

/* 斜坡、左右或上下拼接、卷積、帶通、加邊、金字塔。金字塔 mode：0 高斯、1 隔點、2 最小、3 最大。
   卷積 border：0 重複邊緣、1 循環、2 REFLECT_101。係數和接近 0 時結果加 128。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_ramp(
    uint8_t* dst, int width, int height, double alpha, double beta, double gamma, double row, double column);
VIZION_EXPORT int VIZION_CALL vizion_tile(
    const uint8_t* left, int left_width, int left_height,
    const uint8_t* right, int right_width, int right_height,
    uint8_t* dst, int channels, int vertical);
VIZION_EXPORT int VIZION_CALL vizion_convol(
    const uint8_t* src, uint8_t* dst, int width, int height,
    const float* kernel, int kernel_height, int kernel_width, int border);
VIZION_EXPORT int VIZION_CALL vizion_bandpass(const uint8_t* src, uint8_t* dst, int width, int height, int inner, int outer);
VIZION_EXPORT int VIZION_CALL vizion_make_border(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels, int border, int fill);
VIZION_EXPORT int VIZION_CALL vizion_pyramid(const uint8_t* src, uint8_t* dst, int width, int height, int channels, int mode);
VIZION_EXPORT int VIZION_CALL vizion_entropy(const uint8_t* src, uint8_t* dst, int width, int height, int mask_width, int mask_height);
VIZION_EXPORT int VIZION_CALL vizion_stage_selftest(void);

/* 圓形排序半徑 1 到 5，邊界重複邊緣。灰階內部是八鄰域最低瓶頸。矩形等化含邊界。 */
VIZION_EXPORT int VIZION_CALL vizion_rank_disk(const uint8_t* src, uint8_t* dst, int width, int height, int radius, int rank);
VIZION_EXPORT int VIZION_CALL vizion_gray_inside(const uint8_t* src, uint8_t* dst, int width, int height);
VIZION_EXPORT int VIZION_CALL vizion_equalize_rect(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    int top, int left, int bottom, int right);
VIZION_EXPORT int VIZION_CALL vizion_region_mean(
    const uint8_t* gray, uint8_t* dst, int width,
    const int* rows, const int* columns, const int* lengths, int runs);
VIZION_EXPORT int VIZION_CALL vizion_surface(
    uint8_t* dst, int width, int height, double alpha, double beta, double gamma, double row, double column);
VIZION_EXPORT int VIZION_CALL vizion_surface_quad(
    uint8_t* dst, int width, int height,
    double alpha, double beta, double gamma, double delta, double epsilon, double zeta,
    double row, double column);
VIZION_EXPORT int VIZION_CALL vizion_inside_selftest(void);

/* 二值核取最大或最小，圖外重複邊緣。mode：0 膨脹、1 侵蝕、2 開運算、3 閉運算。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_kernel(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    const uint8_t* kernel, int kernel_height, int kernel_width, int mode);

/* 前景權重相等，圖外補 0。列首融合乘加，列尾分開乘加，再四捨五入到偶數。 */
VIZION_EXPORT int VIZION_CALL vizion_mean_kernel(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    const uint8_t* kernel, int kernel_height, int kernel_width);

/* 索引 1 是紅、2 是綠、3 是藍。灰階只留索引 1，其餘變 0。 */
VIZION_EXPORT int VIZION_CALL vizion_select_gray(
    const uint8_t* src, const uint8_t* index, uint8_t* dst, int width, int height, int channels);

/* 矩形、菱形，或和 OpenCV 橢圓結構元素相同的八角形。shape：0 矩形、1 菱形、2 八角形。 */
VIZION_EXPORT int VIZION_CALL vizion_shape_kernel(uint8_t* kernel, int height, int width, int shape);

VIZION_EXPORT int VIZION_CALL vizion_gshape_selftest(void);

/* 高斯導數。component：0 none、1 x、2 y、3 xx、4 yy、5 xy、6 gradient、7 laplace。有號結果以 128 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_deriv_gauss(
    const uint8_t* src, uint8_t* dst, int width, int height, double sigma, int component);
/* Laws 紋理。字母 0=l、1=e、2=s、3=r、4=w。第一個沿列，第二個沿行。 */
VIZION_EXPORT int VIZION_CALL vizion_texture_laws(
    const uint8_t* src, uint8_t* dst, int width, int height, int size, int vertical, int horizontal, int shift);
/* 極座標最近鄰。角度 0 朝右，順時針繞一圈，圖外是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_polar(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double row, double column, int out_width, int out_height);
/* 128 是沒變。比 128 大是變亮。 */
VIZION_EXPORT int VIZION_CALL vizion_enhance_map(const uint8_t* before, const uint8_t* after, uint8_t* dst, int count);
/* 平均用 float32 累加絕對差，再除以像素數。 */
VIZION_EXPORT int VIZION_CALL vizion_enhance_change(
    const uint8_t* before, const uint8_t* after, int count, double* mean, double* maximum);
/* 絕對差達到門檻的像素是 255。門檻 0 表示只要有差就算。 */
VIZION_EXPORT int VIZION_CALL vizion_enhance_hot(
    const uint8_t* before, const uint8_t* after, uint8_t* mask, int count, double limit);
/* 定義域外不算。絕對差達到 MinDiff 的像素是 255。 */
VIZION_EXPORT int VIZION_CALL vizion_diff_mask(
    const uint8_t* image, const uint8_t* golden, const uint8_t* domain, uint8_t* mask, int count, double minimum);
/* 只統計定義域內的絕對差。沒有有效像素時平均和最大都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_diff_amount(
    const uint8_t* image, const uint8_t* golden, const uint8_t* domain, int count, double* mean, double* maximum);
/* 原圖減去高斯，比門檻小的起伏當成 0，再以 128 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_residual(
    const uint8_t* src, uint8_t* dst, int width, int height, double sigma, double threshold);
/* 原圖減模糊的差加回亮度。太小不加，超過 Limit 截斷。定義域外保持原像素。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_enhance(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma, double factor, double threshold, double limit, const uint8_t* domain);
VIZION_EXPORT int VIZION_CALL vizion_grade_selftest(void);

/* 細高斯減粗高斯，太小的起伏不加，再加回亮度。定義域外保持原像素。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_band(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma_fine, double sigma_coarse, double factor, double threshold, const uint8_t* domain);
/* 原圖減模糊的差，乘上梯度佔 Level 的比例，再加回亮度。定義域外保持原像素。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_masked(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma, double factor, double level, const uint8_t* domain);
/* 梯度小的地方改用高斯，梯度達到 Level 就留原圖。定義域外保持原像素。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_preserve(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma, double level, const uint8_t* domain);
/* 四鄰域 Perona-Malik 或拋物線傳導。最外一圈不動。彩色先轉成亮度。mode：0 perona-malik、1 parabolic。 */
VIZION_EXPORT int VIZION_CALL vizion_anisotropic(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    int mode, double contrast, double theta, int iterations);
/* 沿著拉普拉斯或梯度方向的二階導數把邊緣變陡。完全平的地方不變。mode：0 laplace、1 canny。 */
VIZION_EXPORT int VIZION_CALL vizion_shock(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double theta, int iterations, int mode, double sigma);
/* 用影像自己的亮度當引導。平坦處變成局部平均，階梯邊緣的兩邊不會被拉到中間。 */
VIZION_EXPORT int VIZION_CALL vizion_guided(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels, int radius, double eps);
/* Frangi 用 Hessian 兩個特徵值把細線加強，方塊內部接近 0。dark 為 1 時加強暗線。 */
VIZION_EXPORT int VIZION_CALL vizion_frangi(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma, double sigma_max, int dark);
/* 切成格子各自等化，相鄰格子再混起來。彩色只處理亮度。 */
VIZION_EXPORT int VIZION_CALL vizion_clahe(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels, double clip, int tiles);
/* 樣板或核放在左上角，其餘補 0，做循環相關或循環卷積，再截到 0 到 255。correlation 為 1 是相關。 */
VIZION_EXPORT int VIZION_CALL vizion_circular(
    const uint8_t* image, const uint8_t* kernel, uint8_t* dst,
    int width, int height, int kernel_width, int kernel_height, int correlation);
VIZION_EXPORT int VIZION_CALL vizion_shade_selftest(void);

/* 整張填同一個複數。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_fill(double* real, double* imag, int count, double re, double im);
/* 每個頻率乘上同一個實數。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_scale(const double* real, const double* imag, double* dst_real, double* dst_imag, int count, double factor);
/* 虛部變號。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_conj(const double* real, const double* imag, double* dst_real, double* dst_imag, int count);
/* 逐點相加、相減、相乘。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_add(
    const double* left_real, const double* left_imag, const double* right_real, const double* right_imag,
    double* dst_real, double* dst_imag, int count);
VIZION_EXPORT int VIZION_CALL vizion_complex_sub(
    const double* left_real, const double* left_imag, const double* right_real, const double* right_imag,
    double* dst_real, double* dst_imag, int count);
VIZION_EXPORT int VIZION_CALL vizion_complex_mul(
    const double* left_real, const double* left_imag, const double* right_real, const double* right_imag,
    double* dst_real, double* dst_imag, int count);
/* 絕對值不大於 1e-12 的除數，那個頻率的商是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_div(
    const double* left_real, const double* left_imag, const double* right_real, const double* right_imag,
    double* dst_real, double* dst_imag, int count);
/* center 為 1 時低頻搬到中央，為 0 時搬回角落。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_shift(
    const double* real, const double* imag, double* dst_real, double* dst_imag, int width, int height, int center);
/* mode：0 只留直流、1 清掉直流、2 只留實部、3 只留虛部。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_mask(
    const double* real, const double* imag, double* dst_real, double* dst_imag, int width, int height, int mode);
/* 所有頻率絕對值平方的平均。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_energy(const double* real, const double* imag, int count, double* energy);
VIZION_EXPORT int VIZION_CALL vizion_spectrum_selftest(void);

/* 用相位把影像平移。整數位移時，超出的部分從對面捲回來。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_translate(
    const double* real, const double* imag, double* dst_real, double* dst_imag,
    int width, int height, double row, double column);
/* 不是 0 的頻率除以自己的絕對值，只留相位。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_normalize(
    const double* real, const double* imag, double* dst_real, double* dst_imag, int count);
/* high 為 0 時留下距離不大於半徑的頻率，為 1 時去掉那些。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_freq(
    const double* real, const double* imag, double* dst_real, double* dst_imag,
    int width, int height, double radius, int high);
/* 半徑內的絕對值平方加總後，除以整張的點數。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_freq_energy(
    const double* real, const double* imag, int width, int height, double radius, double* energy);
/* mode：0 實部、1 虛部、2 絕對值、3 log。 */
VIZION_EXPORT int VIZION_CALL vizion_complex_view(
    const double* real, const double* imag, uint8_t* dst, int count, int mode);

/* 3×3 裡比周圍高或比周圍暗。minima 為 1 時找極小。 */
VIZION_EXPORT int VIZION_CALL vizion_local_peak(
    const uint8_t* gray, uint8_t* mask, int width, int height, double level, int minima);
/* 灰階差超過門檻。mode：0 絕對差、1 比參考亮、2 比參考暗。 */
VIZION_EXPORT int VIZION_CALL vizion_check_diff(
    const uint8_t* image, const uint8_t* pattern, uint8_t* mask, int count, double limit, int mode);
/* 灰階 128 當作 0。相鄰一正一負時，留下離 0 較近的那一側。 */
VIZION_EXPORT int VIZION_CALL vizion_zero_cross(const uint8_t* gray, uint8_t* mask, int width, int height);
/* 同一列上比 MinSize 短的連續亮段丟掉。 */
VIZION_EXPORT int VIZION_CALL vizion_fast_threshold(
    const uint8_t* gray, uint8_t* mask, int width, int height, int low, int high, int minimum);
VIZION_EXPORT int VIZION_CALL vizion_segment_selftest(void);

/* light、dark、equal、not_equal 和另一張圖比。mode：0 light、1 dark、2 equal、3 not_equal。 */
VIZION_EXPORT int VIZION_CALL vizion_dyn_threshold(
    const uint8_t* image, const uint8_t* smooth, const uint8_t* domain, uint8_t* mask,
    int count, double offset, int mode);
/* dark 比局部平均低超過 Offset，light 比局部平均高超過 Offset。 */
VIZION_EXPORT int VIZION_CALL vizion_local_threshold(
    const uint8_t* gray, uint8_t* mask, int width, int height, int side, double offset, int light);
/* 鄰域裡每個像素都一樣才算平坦。 */
VIZION_EXPORT int VIZION_CALL vizion_plateau(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int width, int height, int side);
/* inverse 為 0 時留下大於門檻的像素，為 1 時留下小於等於門檻的像素。 */
VIZION_EXPORT int VIZION_CALL vizion_opencv_threshold(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int count, int level, int inverse);
/* 全圖同一個灰階時是空的。否則留下比 Otsu 門檻亮的像素。 */
VIZION_EXPORT int VIZION_CALL vizion_bin_threshold(const uint8_t* gray, uint8_t* mask, int count);
/* 高門檻是種子，低門檻以上而且八連通的像素留下。 */
VIZION_EXPORT int VIZION_CALL vizion_hysteresis_threshold(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int width, int height,
    double low, double high, double length);
/* 門檻是 max(標準差 × 倍率, AbsThreshold)。mode：0 light、1 dark、2 equal、3 not_equal。 */
VIZION_EXPORT int VIZION_CALL vizion_var_threshold(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int width, int height,
    int mask_width, int mask_height, double scale, double absolute, int mode);
/* 比 Sauvola 局部門檻還暗的像素留下。 */
VIZION_EXPORT int VIZION_CALL vizion_sauvola(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int width, int height, int side, double factor);
/* 標出夠大、而且含更強像素的八連通區塊。標號從 1 開始。 */
VIZION_EXPORT int VIZION_CALL vizion_dual_labels(
    const uint8_t* gray, const uint8_t* domain, int* labels, int width, int height,
    double limit, double strong, int minimum, int* count);
/* 從種子沿八鄰域成長。標號從 1 開始，太小的區塊不編號。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grow(
    const uint8_t* gray, const uint8_t* domain, int* labels, int width, int height,
    const int* rows, const int* columns, int seeds, double tolerance, int minimum, int* count);
/* 種子八鄰域成長。鄰居和彈出像素當下的平均差不超過 Tolerance，平均隨新像素更新。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grow_mean(
    const uint8_t* gray, const uint8_t* domain, int* labels, int width, int height,
    const int* rows, const int* columns, int seeds, double tolerance, int minimum, int* count);
/* 四鄰域依通道歐氏距離分割。距離落在 low 到 high 才合併。channels 是 1 或 3。 */
VIZION_EXPORT int VIZION_CALL vizion_region_grow_n(
    const uint8_t* pixels, int* labels, int width, int height, int channels,
    double low, double high, int minimum, int* count);
/* 直方圖高斯平滑後以波谷切段。沒有波谷或全空時是整段。 */
VIZION_EXPORT int VIZION_CALL vizion_histo_to_thresh(
    const double* counts, int bins, double sigma, int* lows, int* highs, int* segments);
/* 依直方圖波谷把灰階切成多塊。標號從 1 開始，暗的在前。 */
VIZION_EXPORT int VIZION_CALL vizion_auto_threshold(
    const uint8_t* gray, const uint8_t* domain, int* labels, int count, double sigma, int* segments);
/* 用區域直方圖的兩個波峰決定字元門檻。找不到第二峰時改用 Otsu，較小的那一側留下。 */
VIZION_EXPORT int VIZION_CALL vizion_char_threshold(
    const uint8_t* gray, const uint8_t* histo, const uint8_t* domain, uint8_t* mask,
    int count, double sigma, double percent, int* limit);
/* 自動二值化。method：0 Otsu、1 平滑直方圖、2 三角形、3 局部平均、4 局部高斯。dark 為 1 時反相。 */
VIZION_EXPORT int VIZION_CALL vizion_binary_threshold(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int width, int height,
    int method, int dark, int* used);
/* 橢圓頂帽或黑帽找小點。kind：0 亮、1 暗、2 兩者。diameter 是 3 到 31 的奇數。 */
VIZION_EXPORT int VIZION_CALL vizion_dots_image(
    const uint8_t* gray, const uint8_t* domain, uint8_t* mask, int width, int height,
    int diameter, int kind, double shift);
VIZION_EXPORT int VIZION_CALL vizion_segment_more_selftest(void);

/* 區域行程上的平均和母體標準差。沒有像素時兩者都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_intensity(
    const uint8_t* gray, int width,
    const int* rows, const int* columns, const int* lengths, int runs,
    double* mean, double* deviation);

VIZION_EXPORT int VIZION_CALL vizion_intensity_selftest(void);

/* 繞影像中心最近鄰旋轉。正弦餘弦由呼叫端算好。圖外是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_rotate_nearest(
    const uint8_t* src, uint8_t* dst, int width, int height, double cosine, double sine);

VIZION_EXPORT int VIZION_CALL vizion_rotate_selftest(void);

/* 次像素邊緣的遲滯和串鏈。列、行是 float 乘加後再存成 double。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_chains(
    const unsigned char* center, const float* magnitude, double low, double high,
    int width, int height,
    const float* shift, const float* normal_x, const float* normal_y,
    double* rows, double* columns, int* offsets, int* counts,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count);

VIZION_EXPORT int VIZION_CALL vizion_edge_link_selftest(void);

/* 找線、找圓。cols 是行、rows 是列。圓擬合不出來回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_fit_line(
    const double* cols, const double* rows, int count,
    double* row_begin, double* col_begin, double* row_end, double* col_end);

VIZION_EXPORT int VIZION_CALL vizion_fit_circle(
    const double* cols, const double* rows, int count,
    double* row, double* col, double* radius);

VIZION_EXPORT int VIZION_CALL vizion_fit_selftest(void);

/* 形狀命中之後的半像素、角度、拋物線和最小二乘。分數仍走既有的 SIMD 取樣。 */
VIZION_EXPORT int VIZION_CALL vizion_shape_pose(
    const float* model_x, const float* model_y, const float* model_gx, const float* model_gy, int model_count,
    const float* gx, const float* gy, const float* mag, int width, int height, int scale,
    double row, double column, double angle, double score, double min_contrast,
    double* out_row, double* out_column, double* out_angle, double* out_score);

VIZION_EXPORT int VIZION_CALL vizion_pose_selftest(void);

/* 把同尺寸灰階接到後面。base_channels 只能是 1 或 3。 */
VIZION_EXPORT int VIZION_CALL vizion_append_channel(
    const uint8_t* base, int base_channels, const uint8_t* extra,
    uint8_t* dst, int width, int height);

/* 三張灰階轉回紅、綠、藍。space：0 hsv、1 lab、2 yuv。 */
VIZION_EXPORT int VIZION_CALL vizion_trans_to_rgb(
    const uint8_t* first, const uint8_t* second, const uint8_t* third,
    uint8_t* red, uint8_t* green, uint8_t* blue, int count, int space);

/* Bayer 轉 BGR。kind：0 bayer_rg、1 bayer_gr、2 bayer_bg、3 bayer_gb。 */
VIZION_EXPORT int VIZION_CALL vizion_cfa_to_rgb(
    const uint8_t* src, uint8_t* dst, int width, int height, int kind);

/* Telea 修補。channels 只能是 1 或 3。mask 非 0 的像素會被重寫。 */
VIZION_EXPORT int VIZION_CALL vizion_telea_inpaint(
    const uint8_t* src, const uint8_t* mask, uint8_t* dst,
    int width, int height, int channels, int radius);

/* 雙邊濾波。sigma 必須是有限正數。channels 只能是 1 或 3。 */
VIZION_EXPORT int VIZION_CALL vizion_bilateral(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma_spatial, double sigma_range);

VIZION_EXPORT int VIZION_CALL vizion_gray_restore_selftest(void);

/* 白雜訊。kind：0 uniform、1 gaussian。amp 為 0 時原樣複製。seed 必須非負。 */
VIZION_EXPORT int VIZION_CALL vizion_add_noise_white(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double amp, int kind, int64_t seed);

/* 椒鹽。percent 在 0 到 100。只有真的改像素時 seed 才必須非負。 */
VIZION_EXPORT int VIZION_CALL vizion_add_noise_salt_pepper(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double percent, int64_t seed);

/* 等向擴散。iterations 已收成 1 到 40 的整數。sigma 必須是有限正數。 */
VIZION_EXPORT int VIZION_CALL vizion_isotropic_diffusion(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double sigma, int iterations);

VIZION_EXPORT int VIZION_CALL vizion_gray_noise_selftest(void);

/* Farneback 稠密光流。flow_xy 交錯存放行位移與列位移，單位是像素。 */
VIZION_EXPORT int VIZION_CALL vizion_farneback_flow(
    const uint8_t* first, const uint8_t* second, float* flow_xy, int width, int height);

/* 光流收成 8 位元。scale 是一個灰階代表幾像素，必須是有限正數。 */
VIZION_EXPORT int VIZION_CALL vizion_optical_flow_mg(
    const uint8_t* first, const uint8_t* second, uint8_t* row_flow, uint8_t* col_flow,
    int width, int height, double scale);

VIZION_EXPORT int VIZION_CALL vizion_optical_flow_selftest(void);

/* 灰階轉複數頻譜。正向不除以點數，低頻在左上角。 */
VIZION_EXPORT int VIZION_CALL vizion_fft_image(
    const uint8_t* gray, double* real, double* imag, int width, int height);

/* 複數頻譜反轉換成灰階。除以點數後四捨五入並裁到 0 到 255。 */
VIZION_EXPORT int VIZION_CALL vizion_fft_image_inv(
    const double* real, const double* imag, uint8_t* gray, int width, int height);

/* 相位相關。回傳把第一張對到第二張要加的列與行，可帶小數。 */
VIZION_EXPORT int VIZION_CALL vizion_phase_correlation(
    const uint8_t* first, const uint8_t* second, int width, int height,
    double* row, double* column, double* score);

/* 循環相關找樣板。分數是灰階乘積的和，平局取先出現的位置。 */
VIZION_EXPORT int VIZION_CALL vizion_locate_template(
    const uint8_t* image, int width, int height,
    const uint8_t* templ, int templ_width, int templ_height,
    int* row, int* column, double* score);

/* Keys 三次平移。輸出像素取樣來源的列加列位移、行加行位移，影像外補 0。 */
VIZION_EXPORT int VIZION_CALL vizion_translate_cubic(
    const uint8_t* src, uint8_t* dst, int width, int height, int channels,
    double row_shift, double col_shift);

/* 最近鄰平移，給定義域用。四捨六入五成雙，影像外補 0。 */
VIZION_EXPORT int VIZION_CALL vizion_translate_nearest(
    const uint8_t* src, uint8_t* dst, int width, int height, double row_shift, double col_shift);

VIZION_EXPORT int VIZION_CALL vizion_fft_selftest(void);

/* OpenCV 連通。connectivity 只能是 4 或 8。Distance 小於 2 不合併。回傳 0 成功，失敗 -1。 */
VIZION_EXPORT int VIZION_CALL vizion_opencv_connection(
    const uint8_t* mask, int width, int height, int connectivity, double distance,
    int* out_rows, int* out_columns, int* out_lengths, int* out_offsets, int* out_counts,
    int object_capacity, int run_capacity, int* objects, int* runs);

/* 局部最低點當種子，寫出 OpenCV 分水嶺標號。count 含背景，所以種子數是 count-1。 */
VIZION_EXPORT int VIZION_CALL vizion_watershed_markers(
    const uint8_t* gray, const uint8_t* domain, int width, int height, int32_t* markers, int* count);

/* 先做分水嶺，再把高度差小過 threshold 的盆地合併。threshold 不能是負的。 */
VIZION_EXPORT int VIZION_CALL vizion_watersheds_threshold(
    const uint8_t* gray, const uint8_t* domain, int width, int height, double threshold, int32_t* markers);

VIZION_EXPORT int VIZION_CALL vizion_segment_split_selftest(void);

/* 點量規。transition 0 全部、1 由暗到亮、2 由亮到暗。select 0 全部、1 最強、2 第一個、3 最後一個。 */
VIZION_EXPORT int VIZION_CALL vizion_gauge_point(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row1, double column1, double row2, double column2,
    double sigma, double threshold, int transition, int select,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written);

/* 直線量規。角度 0 指向右方，列增加為正。 */
VIZION_EXPORT int VIZION_CALL vizion_gauge_line(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row1, double column1, double row2, double column2, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row1, double* out_column1, double* out_row2, double* out_column2, double* out_angle, int* used);

/* 圓量規。名義圓心會被限制在 Tolerance 之內。 */
VIZION_EXPORT int VIZION_CALL vizion_gauge_circle(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row, double* out_column, double* out_radius, int* used);

/* 矩形量規。out_corners 可為空；有給時寫入 4 個交點的行、列。 */
VIZION_EXPORT int VIZION_CALL vizion_gauge_rectangle(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row, double* out_column, double* out_phi, double* out_length1, double* out_length2, int* used,
    double* out_corners);

/* 扇形量規。張角為正時角度沿列增加的方向增加。 */
VIZION_EXPORT int VIZION_CALL vizion_gauge_wedge(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius1, double radius2, double angle_start, double angle_extent, double tolerance,
    double sigma, double threshold, int transition, int select,
    double* out_row, double* out_column, double* out_radius1, double* out_radius2, double* out_start, double* out_extent, int* used);

/* 多邊形量規。closed 非 0 表示封閉。 */
VIZION_EXPORT int VIZION_CALL vizion_gauge_polygon(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    const double* rows, const double* columns, int count, double tolerance,
    double sigma, double threshold, int transition, int select, int closed,
    double* out_rows, double* out_columns, int capacity, int* out_count, int* used);

/* 兩點距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_pp(double row1, double column1, double row2, double column2, double* distance);

/* 點到無限長直線的距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_pl(double row, double column, double row1, double column1, double row2, double column2, double* distance);

/* 點到線段的距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_ps(double row, double column, double row1, double column1, double row2, double column2, double* distance);

/* 區域到無限長直線的最短距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_lr(
    const int* rows, const int* columns, const int* lengths, int run_count,
    double row1, double column1, double row2, double column2, double* distance);

/* 區域到線段的最短距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_sr(
    const int* rows, const int* columns, const int* lengths, int run_count,
    double row1, double column1, double row2, double column2, double* distance);

/* 輪廓點到無限長直線的最短距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_lc(
    const double* rows, const double* columns, int count,
    double row1, double column1, double row2, double column2, double* distance);

/* 折線到線段的最短距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_sc(
    const double* rows, const double* columns, int count,
    double row1, double column1, double row2, double column2, double* distance);

/* 兩條線段的最短距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_ss(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4, double* distance);

/* 點在無限長直線上的垂足。 */
VIZION_EXPORT int VIZION_CALL vizion_projection_pl(
    double row, double column, double row1, double column1, double row2, double column2,
    double* row_proj, double* column_proj);

/* 點到圓周的距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_pc(
    double row, double column, double center_row, double center_col, double radius, double* distance);

/* 兩直線較小的夾角，弳度。 */
VIZION_EXPORT int VIZION_CALL vizion_angle_ll(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4, double* angle);

/* 兩條無限長直線的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_ll(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column);

/* 有向直線和水平方向的夾角，弳度。 */
VIZION_EXPORT int VIZION_CALL vizion_angle_lx(double row1, double column1, double row2, double column2, double* angle);

/* 無向直線的方向，弳度。 */
VIZION_EXPORT int VIZION_CALL vizion_line_orientation(double row1, double column1, double row2, double column2, double* phi);

/* 直線中點、長度與有向角。 */
VIZION_EXPORT int VIZION_CALL vizion_line_position(
    double row1, double column1, double row2, double column2,
    double* row_center, double* column_center, double* length, double* phi);

/* 兩條線段的交點。overlapping 為 1 表示有交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_segments(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column, int* overlapping);

/* 兩條無限長直線的交點。平行時 overlapping 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_lines(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column, int* overlapping);

/* 線段和無限長直線的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_segment_line(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4,
    double* row, double* column, int* overlapping);

/* 無限長直線和圓的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_line_circle(
    double row1, double column1, double row2, double column2,
    double center_row, double center_col, double radius,
    double* rows, double* columns, int capacity, int* written);

/* 線段到無限長直線的距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_sl(
    double row1, double column1, double row2, double column2,
    double row3, double column3, double row4, double column4, double* distance);

/* 兩個圓的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_circles(
    double row1, double column1, double radius1,
    double row2, double column2, double radius2,
    double* rows, double* columns, int capacity, int* written);

/* 線段和圓的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_segment_circle(
    double row1, double column1, double row2, double column2,
    double center_row, double center_col, double radius,
    double* rows, double* columns, int capacity, int* written);

/* 沿量測矩形找邊緣。interpolation 0 最近鄰、1 雙線性、2 三次。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_pos(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, int interpolation,
    double sigma, double threshold, int transition, int select,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written);

/* 沿量測矩形找成對邊緣。找不到時 written 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_pairs(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double length1, double length2, int interpolation,
    double sigma, double threshold, int transition, int select,
    double* out_row1, double* out_col1, double* out_amp1,
    double* out_row2, double* out_col2, double* out_amp2,
    double* out_intra, double* out_inter,
    int capacity, int* written);

/* 卡尺沿寬度平均後擬合直線。 */
VIZION_EXPORT int VIZION_CALL vizion_metrology_line(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row1, double column1, double row2, double column2,
    double length1, double length2, double sigma, double threshold,
    double* out_row1, double* out_column1, double* out_row2, double* out_column2);

/* 卡尺沿切向平均後擬合圓。 */
VIZION_EXPORT int VIZION_CALL vizion_metrology_circle(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius,
    double length1, double length2, double sigma, double threshold,
    double* out_row, double* out_column, double* out_radius);

/* 沿名義橢圓法向取點後擬合橢圓。 */
VIZION_EXPORT int VIZION_CALL vizion_metrology_ellipse(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double phi, double radius1, double radius2,
    double length1, double length2, double sigma, double threshold,
    double* out_row, double* out_column, double* out_phi, double* out_radius1, double* out_radius2);

/* 把擬合直線拆成輪廓點。 */
VIZION_EXPORT int VIZION_CALL vizion_metrology_contour_line(
    double row1, double column1, double row2, double column2, double resolution,
    double* out_rows, double* out_cols, int capacity, int* written);

/* 把擬合圓拆成封閉輪廓。 */
VIZION_EXPORT int VIZION_CALL vizion_metrology_contour_circle(
    double row, double column, double radius, double resolution,
    double* out_rows, double* out_cols, int capacity, int* written);

/* 把擬合橢圓拆成封閉輪廓。 */
VIZION_EXPORT int VIZION_CALL vizion_metrology_contour_ellipse(
    double row, double column, double phi, double radius1, double radius2, double resolution,
    double* out_rows, double* out_cols, int capacity, int* written);

/* 讀出量測矩形或圓弧的灰階剖面。kind 0 是矩形，1 是圓弧。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_profile(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int kind, double row, double column, double phi, double length1, double length2, double extent,
    int interpolation, double* profile, int capacity, int* written);

/* 剖面灰階跨過門檻的位置。select 0 全部、1 第一個、2 最後一個。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_thresh(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int kind, double row, double column, double phi, double length1, double length2, double extent,
    int interpolation, double sigma, double threshold, int select,
    double* out_rows, double* out_cols, double* out_dists, int capacity, int* written);

/* 沿量測弧找邊緣。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_pos_arc(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double angle_start, double angle_extent, double annulus,
    int interpolation, double sigma, double threshold, int transition, int select,
    double* out_rows, double* out_columns, double* out_amps, double* out_dists,
    int capacity, int* written);

/* 沿量測弧找成對邊緣。 */
VIZION_EXPORT int VIZION_CALL vizion_measure_pairs_arc(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double row, double column, double radius, double angle_start, double angle_extent, double annulus,
    int interpolation, double sigma, double threshold, int transition, int select,
    double* out_row1, double* out_col1, double* out_amp1,
    double* out_row2, double* out_col2, double* out_amp2,
    double* out_intra, double* out_inter,
    int capacity, int* written);

/* 讀一維函數。border 0 constant、1 zero、2 mirror、3 cyclic、4 error。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_values(
    const double* x, const double* y, int n,
    const double* query, int qn, int border, double* out);

/* 等間隔取樣一維函數。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_sample(
    const double* x, const double* y, int n,
    double x_min, double x_max, double x_step, int border,
    double* out, int capacity, int* written);

/* 找一維函數的零點。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_zeros(
    const double* x, const double* y, int n,
    double* out, int capacity, int* written);

/* 梯形積分。XMin 與 XMax 要落在函數範圍內。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_integrate(
    const double* x, const double* y, int n, double x_min, double x_max, double* integral);

/* 節點上的一階或二階導數。second 為 0 是一階，1 是二階。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_derivative(
    const double* x, const double* y, int n, int second, double* out_y);

/* 反函數。Y 不是嚴格單調時回 -3。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_invert(
    const double* x, const double* y, int n, double* out_x, double* out_y);

/* 中間節點的局部最小與最大。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_extrema(
    const double* x, const double* y, int n,
    double* min_x, double* max_x, int capacity, int* min_n, int* max_n);

/* 絕對值函數，跨零處補上零點。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_abs(
    const double* x, const double* y, int n,
    double* out_x, double* out_y, int capacity, int* written);

/* 外層函數套在內層 Y 上。border 與 vizion_funct_values 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_funct_compose(
    const double* outer_x, const double* outer_y, int outer_n,
    const double* inner_x, const double* inner_y, int inner_n,
    int border, double* out_y);

/* 點到區域的最近倒角距離與到凸包頂點的最遠距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_pr(
    const int* rows, const int* columns, const int* lengths, int run_count,
    int width, int height, const int* query_rows, const int* query_cols, int query_n,
    double* distance_min, double* distance_max);

/* 兩個區域的最近倒角距離與凸包頂點最遠距離。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_rr(
    const int* rows1, const int* columns1, const int* lengths1, int run_count1,
    const int* rows2, const int* columns2, const int* lengths2, int run_count2,
    int width, int height, double* distance_min, double* distance_max);

/* 無限長直線與一條折線的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_line_contour(
    const double* rows, const double* cols, int count,
    double row1, double column1, double row2, double column2,
    double* out_rows, double* out_cols, int capacity, int* written);

/* 線段與一條折線的交點。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_segment_contour(
    const double* rows, const double* cols, int count,
    double row1, double column1, double row2, double column2,
    double* out_rows, double* out_cols, int capacity, int* written);

/* 圓與一條折線的交點。半徑 0 可以，負半徑失敗。 */
VIZION_EXPORT int VIZION_CALL vizion_intersection_circle_contour(
    const double* rows, const double* cols, int count,
    double center_row, double center_col, double radius,
    double* out_rows, double* out_cols, int capacity, int* written);

/* 一條輪廓到橢圓的最大徑向距離。 */
VIZION_EXPORT int VIZION_CALL vizion_dist_ellipse_contour(
    const double* rows, const double* cols, int count,
    double center_row, double center_col, double phi, double radius1, double radius2,
    double* distance);

/* 一條輪廓到旋轉矩形邊界的最大距離。 */
VIZION_EXPORT int VIZION_CALL vizion_dist_rectangle2_contour(
    const double* rows, const double* cols, int count,
    double center_row, double center_col, double phi, double length1, double length2,
    double* distance);

/* 8 位元影像鏡像。mode 0 上下，1 左右，2 轉置。轉置後呼叫端依交換後的寬高配置輸出。 */
VIZION_EXPORT int VIZION_CALL vizion_mirror_image(
    const uint8_t* src, int width, int height, int channels, int mode, uint8_t* dst);

/* 繞影像中心旋轉。interp 0 最近鄰，1 雙線性，2 Keys 三次。 */
VIZION_EXPORT int VIZION_CALL vizion_rotate_image(
    const uint8_t* src, int width, int height, int channels, double phi, int interp, uint8_t* dst);

/* 縮放到指定寬高。interp 0 最近鄰，1 雙線性，2 Keys 三次。 */
VIZION_EXPORT int VIZION_CALL vizion_zoom_image(
    const uint8_t* src, int src_width, int src_height, int channels,
    int dst_width, int dst_height, int interp, uint8_t* dst);

/* 單位仿射，6 個數。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_identity(double* out6);

/* 全域平移。count 為 6，或 9 並忽略最後一列。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_translate(
    const double* matrix, int count, double tx, double ty, double* out6);

/* 局部平移：先平移，再做原來的矩陣。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_translate_local(
    const double* matrix, int count, double tx, double ty, double* out6);

/* 繞點旋轉。local 為 0 是全域，1 是局部。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_rotate(
    const double* matrix, int count, double phi, double px, double py, int local, double* out6);

/* 繞點縮放。倍率為 0 失敗。local 為 0 是全域，1 是局部。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_scale(
    const double* matrix, int count, double sx, double sy, double px, double py, int local, double* out6);

/* 全域剪切。axis 0 沿 x，1 沿 y。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_slant(
    const double* matrix, int count, double theta, int axis, double px, double py, double* out6);

/* 合成：先做右邊，再做左邊。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_compose(
    const double* left, int left_count, const double* right, int right_count, double* out6);

/* 反矩陣。行列式絕對值小於 1e-12 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_invert(
    const double* matrix, int count, double* out6);

/* 左上 2×2 的行列式。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_determinant(
    const double* matrix, int count, double* determinant);

/* 用矩陣轉換點。列是 x、行是 y。長度不同時取較短的一邊。 */
VIZION_EXPORT int VIZION_CALL vizion_affine_trans_pixel(
    const double* matrix, int count,
    const double* rows, int row_count, const double* cols, int col_count,
    double* out_rows, double* out_cols);

/* 和 affine_trans_pixel 同一套矩陣。 */
VIZION_EXPORT int VIZION_CALL vizion_affine_trans_point_2d(
    const double* matrix, int count,
    const double* px, int px_count, const double* py, int py_count,
    double* qx, double* qy);

/* 投影轉換像素。權重接近 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_projective_trans_pixel(
    const double* matrix, int count,
    const double* rows, int row_count, const double* cols, int col_count,
    double* out_rows, double* out_cols);

/* 對過兩點的軸鏡射。兩點重合回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_reflect(
    const double* matrix, int count, double px, double py, double qx, double qy, double* out6);

/* 仿射轉換影像。dst 為 NULL 時只寫出寬高。三次退化回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_affine_trans_image(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double* matrix, int count, int interp, int adapt,
    uint8_t* dst, int dst_capacity, int* out_w, int* out_h);

/* 投影轉換影像。角點權重為 0 或矩陣不能反轉時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_projective_trans_image(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double* matrix, int count, int interp, int adapt,
    uint8_t* dst, int dst_capacity, int* out_w, int* out_h);

/* 極座標展開。寬是角度取樣，高是半徑取樣。 */
VIZION_EXPORT int VIZION_CALL vizion_polar_trans_image_ext(
    const uint8_t* src, int src_w, int src_h, int channels,
    double row, double column, double angle_start, double angle_end,
    double radius_start, double radius_end, int width, int height, int interp,
    uint8_t* dst);

/* 點對估計仿射、相似與剛體。 */
VIZION_EXPORT int VIZION_CALL vizion_vector_to_hom_mat2d(
    const double* px, const double* py, const double* qx, const double* qy, int count, double* out6);
VIZION_EXPORT int VIZION_CALL vizion_vector_to_similarity(
    const double* px, const double* py, const double* qx, const double* qy, int count, double* out6);
VIZION_EXPORT int VIZION_CALL vizion_vector_to_rigid(
    const double* px, const double* py, const double* qx, const double* qy, int count, double* out6);

/* 點對估計投影矩陣，輸出 9 個數。失敗回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_vector_to_proj_hom_mat2d(
    const double* px, const double* py, const double* pw,
    const double* qx, const double* qy, const double* qw,
    int count, double* out9);

/* 把仿射拆成 Sx、Sy、Phi、Theta、Tx、Ty。倍率接近 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat2d_to_affine_par(
    const double* matrix, int count,
    double* sx, double* sy, double* phi, double* theta, double* tx, double* ty);

/* 極座標還原。角度或半徑範圍是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_polar_trans_image_inv(
    const uint8_t* src, int src_w, int src_h, int channels,
    double row, double column, double angle_start, double angle_end,
    double radius_start, double radius_end, int width, int height, int interp,
    uint8_t* dst);

/* 循環平移。drow、dcol 已是整數像素。 */
VIZION_EXPORT int VIZION_CALL vizion_shift_image(
    const uint8_t* src, int width, int height, int channels, int drow, int dcol, uint8_t* dst);

/* 補邊。mode 0 constant、1 mirror、2 cyclic。dst 為 NULL 時只寫寬高。鏡射過長回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_pad_image(
    const uint8_t* src, int src_w, int src_h, int channels,
    int top, int left, int bottom, int right, int gray, int mode,
    uint8_t* dst, int dst_capacity, int* out_w, int* out_h);

/* 仿射轉到指定寬高。三次退化回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_affine_trans_image_size(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double* matrix, int count, int interp, int width, int height, uint8_t* dst);

/* 把來源矩形貼到大圖。矩形無效回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_tile_images_offset(
    const uint8_t* src, int src_w, int src_h, int channels,
    int offset_row, int offset_col, int row1, int column1, int row2, int column2,
    int width, int height, uint8_t* dst);

/* 投影轉到指定寬高。矩陣不能反轉時整張補 0。 */
VIZION_EXPORT int VIZION_CALL vizion_projective_trans_image_size(
    const uint8_t* src, int src_w, int src_h, int channels,
    const double* matrix, int count, int interp, int width, int height, uint8_t* dst);

/* 兩個點與兩個角度建立剛體。 */
VIZION_EXPORT int VIZION_CALL vizion_vector_angle_to_rigid(
    double row1, double column1, double angle1,
    double row2, double column2, double angle2, double* out6);

/* 建立姿態。order 0 是 Rp+T、1 是 R(p-T)；rotation 0 是 gba；view 0 是 point、1 是 coordinate_system。 */
VIZION_EXPORT int VIZION_CALL vizion_create_pose(
    double tx, double ty, double tz, double rx, double ry, double rz,
    int order, int rotation_order, int view, double* out7);

/* 轉換姿態。輸入型別碼不是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_convert_pose_type(
    const double* pose, int count, int order, int rotation_order, int view, double* out7);

/* 姿態轉成 12 個數的三維矩陣。型別碼只接受 0、1、2。 */
VIZION_EXPORT int VIZION_CALL vizion_pose_to_hom_mat3d(const double* pose, int count, double* out12);

/* 剛性三維矩陣轉成姿態。不是剛性變換時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat3d_to_pose(const double* matrix, int count, double* out7);

/* 姿態取反，結果仍是型別碼 0。型別碼無效回傳 -2，矩陣不能取反回傳 -3。 */
VIZION_EXPORT int VIZION_CALL vizion_pose_invert(const double* pose, int count, double* out7);

/* 合成兩個姿態。先套用右邊，再套用左邊。 */
VIZION_EXPORT int VIZION_CALL vizion_pose_compose(
    const double* left, int left_count, const double* right, int right_count, double* out7);

/* 三維單位矩陣，十二個數。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat3d_identity(double* out12);

/* 在固定座標系加上平移。先做原來的矩陣，再平移。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat3d_translate(
    const double* matrix, int count, double tx, double ty, double tz, double* out12);

/* 繞 x、y 或 z 旋轉。axis 0 是 x、1 是 y、2 是 z。先做原來的矩陣，再繞固定點轉。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat3d_rotate(
    const double* matrix, int count, double phi, int axis, double px, double py, double pz, double* out12);

/* 兩個三維矩陣相乘。先做右邊，再做左邊。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat3d_compose(
    const double* left, int left_count, const double* right, int right_count, double* out12);

/* 三維矩陣取反。不能取反時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_hom_mat3d_invert(const double* matrix, int count, double* out12);

/* 用三維矩陣轉換一批點。座標是 x、y、z。 */
VIZION_EXPORT int VIZION_CALL vizion_affine_trans_point_3d(
    const double* matrix, int count,
    const double* px, const double* py, const double* pz, int point_count,
    double* qx, double* qy, double* qz);

/* 用軸和角度建立四元數。輸出 [x, y, z, w]。軸長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_axis_angle_to_quat(
    double axis_x, double axis_y, double axis_z, double angle, double* out4);

/* 合成兩個四元數。先套用右邊，再套用左邊。長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_compose(
    const double* left, int left_count, const double* right, int right_count, double* out4);

/* 四元數共軛後再歸一化。長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_conjugate(const double* quat, int count, double* out4);

/* 把四元數歸一化。長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_normalize(const double* quat, int count, double* out4);

/* 四元數取反：共軛除以長度平方後再歸一化。長度平方小於 1e-12 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_invert(const double* quat, int count, double* out4);

/* 四元數轉成 12 個數的旋轉矩陣，平移是 0。長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_to_hom_mat3d(const double* quat, int count, double* out12);

/* 姿態的旋轉轉成四元數。平移忽略。型別碼無效回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_pose_to_quat(const double* pose, int count, double* out4);

/* 四元數轉成平移為 0、型別碼 0 的 gba 姿態。長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_to_pose(const double* quat, int count, double* out7);

/* 用四元數旋轉一批點。座標是 x、y、z。長度是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_quat_rotate_point(
    const double* quat, int count,
    const double* px, const double* py, const double* pz, int point_count,
    double* qx, double* qy, double* qz);

/* 把區域遮罩展開成極座標。取樣與 polar_trans_image_ext 的最近鄰相同。 */
VIZION_EXPORT int VIZION_CALL vizion_polar_trans_region(
    const uint8_t* src, int src_w, int src_h,
    double row, double column, double angle_start, double angle_end,
    double radius_start, double radius_end, int width, int height, uint8_t* dst);

/* 把極座標區域遮罩還原。角度或半徑範圍是 0 時回傳 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_polar_trans_region_inv(
    const uint8_t* src, int src_w, int src_h,
    double row, double column, double angle_start, double angle_end,
    double radius_start, double radius_end, int width, int height, uint8_t* dst);

VIZION_EXPORT int VIZION_CALL vizion_image_geom_selftest(void);

/* 最小外接旋轉矩形。空區域 found 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_smallest_rectangle2(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* row, double* column, double* phi, double* length1, double* length2, int* found);

/* 最小外接圓。空區域 found 為 0。 */
VIZION_EXPORT int VIZION_CALL vizion_smallest_circle(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* row, double* column, double* radius, int* found);

/* 單一物件的 33 個區域特徵，次序與 Python REGION_FEATURES 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_region_features(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* out33);

/* 灰階特徵。0 min、1 max、2 mean、3 deviation、4 median。空交集回 0。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_features(
    const uint8_t* gray, int width, int height,
    const int* rows, const int* columns, const int* lengths, int count,
    int feature, double* value);

/* 影像寬高。 */
VIZION_EXPORT int VIZION_CALL vizion_get_image_size(int width, int height, int* out_width, int* out_height);

/* 讀像素。灰階寫一個值，三通道寫紅、綠、藍。越界回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_get_grayval(
    const uint8_t* pixels, int width, int height, int channels,
    const double* rows, const double* columns, int count,
    int* values, int capacity, int* written);

/* 區域最小最大灰階。空區域回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_min_max_gray(
    const uint8_t* gray, const uint8_t* mask, const uint8_t* domain,
    int width, int height, double percent,
    double* minimum, double* maximum, double* range);

/* 256 格灰階直方圖。空區域得到全 0。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_histo(
    const uint8_t* gray, const uint8_t* mask, const uint8_t* domain,
    int width, int height, int* absolute, double* relative);

/* simple 灰階投影。水平長度等於高，垂直長度等於寬。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_projections(
    const uint8_t* gray, const uint8_t* mask, const uint8_t* domain,
    int width, int height, double* hor, double* vert);

/* Harris 角點。rows 傳 NULL 時只回傳個數。 */
VIZION_EXPORT int VIZION_CALL vizion_points_harris(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double threshold, double alpha, int subpixel,
    double* rows, double* columns, int capacity, int* written);

/* Förstner 角點。rows 傳 NULL 時只回傳個數。 */
VIZION_EXPORT int VIZION_CALL vizion_points_foerstner(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double threshold,
    double* rows, double* columns, int capacity, int* written);

/* FAST 角點。nonmax 為 1 時做 3×3 抑制。 */
VIZION_EXPORT int VIZION_CALL vizion_points_lepetit(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int min_gray, int nonmax,
    double* rows, double* columns, int capacity, int* written);

/* 次像素局部極值。filter 0 是 facet、1 是 gauss。maxima 為 1 找極大。 */
VIZION_EXPORT int VIZION_CALL vizion_local_extrema_sub_pix(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int filter, double sigma, double limit, int maxima,
    double* rows, double* columns, int capacity, int* written);

/* 次像素鞍點。Sigma 為 0 時不平滑。 */
VIZION_EXPORT int VIZION_CALL vizion_saddle_points_sub_pix(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double threshold,
    double* rows, double* columns, int capacity, int* written);

/* 單一物件的共生矩陣特徵。drow／dcol 只能是 0 度、45 度、90 度或 135 度。 */
VIZION_EXPORT int VIZION_CALL vizion_cooc_feature_image(
    const uint8_t* gray, const uint8_t* mask, int width, int height,
    int bins, int drow, int dcol,
    double* energy, double* correlation, double* homogeneity, double* contrast);

/* 單一物件的灰階熵。natural 為 1 時用自然對數。 */
VIZION_EXPORT int VIZION_CALL vizion_entropy_gray(
    const uint8_t* gray, const uint8_t* mask, int pixels, int natural, double* entropy);

/* 單一物件的灰階平面。空區域六個值都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_plane(
    const uint8_t* gray, const uint8_t* mask, int width, int height,
    double* mrow, double* mcol, double* alpha, double* beta, double* mean, double* deviation);

/* 灰階加權面積與重心。總和不大於 0 時列與行回 0。 */
VIZION_EXPORT int VIZION_CALL vizion_area_center_gray(
    const uint8_t* gray, const uint8_t* mask, int width, int height,
    double* area, double* row, double* column);

VIZION_EXPORT int VIZION_CALL vizion_feature_selftest(void);

VIZION_EXPORT int VIZION_CALL vizion_feature_more_selftest(void);

/* 兩張同尺寸灰階圖在定義域交集上累加 256×256 計數，超過 255 記成 255。 */
VIZION_EXPORT int VIZION_CALL vizion_histo_2dim(
    const uint8_t* gray1, const uint8_t* gray2,
    const uint8_t* domain1, const uint8_t* domain2,
    int width, int height, uint8_t* histo);

/* OpenCV 5 cornerHarris：ksize 3 的 Sobel 乘 1/(4*block*255)，box 加總後算 det-k*trace^2，再映射到 128 附近。 */
VIZION_EXPORT int VIZION_CALL vizion_corner_response(
    const uint8_t* gray, int width, int height, int block, double weight, double scale, uint8_t* out);

/* 依 bilinear／nearest／bicubic 讀灰階；彩色輸出紅、綠、藍。越界回 2。 */
VIZION_EXPORT int VIZION_CALL vizion_get_grayval_interpolated(
    const uint8_t* pixels, int width, int height, int channels,
    const double* rows, const double* columns, int count, int mode,
    double* out, int capacity, int* written);

/* 只統計落在 [Min, Max] 的灰階；最後一格含 Max，範圍外的值略過。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_histo_range(
    const uint8_t* gray, const uint8_t* mask, int pixels, double low, double high, int bins, int* counts);

/* Quantization 階合成一格，索引是灰階整除步長，格數是 ceil(256/step)。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_histo_abs(
    const uint8_t* gray, const uint8_t* mask, int pixels, int step, int* counts, int* bin_count);

/* 區域內灰階當權重，用二階中心矩求等效橢圓；總灰階為 0 時三個輸出都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_elliptic_axis_gray(
    const uint8_t* gray, const uint8_t* mask, int width, int height, double* ra, double* rb, double* phi);

/* 最大直徑取面積最大的外輪廓凸包，同分留掃描較後的那條，對齊 OpenCV 5 清單的第一個最大。 */
VIZION_EXPORT int VIZION_CALL vizion_diameter_region(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* row1, double* column1, double* row2, double* column2, double* diameter);

VIZION_EXPORT int VIZION_CALL vizion_feature_stats_selftest(void);

/* 中心二次矩。M11 是交叉項，M20 是列散布，M02 是行散布。空區域三個值都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_moments_region_2nd(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* m11, double* m20, double* m02);

VIZION_EXPORT int VIZION_CALL vizion_feature_shape_selftest(void);

/* 中心三次矩。M21=mu12，M12=mu21，M03=mu30，M30=mu03。空區域四個值都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_moments_region_3rd(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* m21, double* m12, double* m03, double* m30);

/* 不碰影像邊緣的孔洞像素數。沒有孔時是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_area_holes(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* area);

/* 穩定排序。order 0 由小到大，1 由大到小。NaN 排在最後。indexes 是 0 起算的原來編號。 */
VIZION_EXPORT int VIZION_CALL vizion_feature_order(
    const double* values, int count, int order, int* indexes);

/* numpy linear 百分位。count 至少 1，percent 在 0 到 100。有 NaN 時結果是 NaN。 */
VIZION_EXPORT int VIZION_CALL vizion_feature_percentile(
    const double* values, int count, double percent, double* cutoff);

VIZION_EXPORT int VIZION_CALL vizion_feature_rank_selftest(void);

/* 亮度重心相對形狀中心。side：0 center、1 right、2 left、3 below、4 above。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_facts(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* drow, double* dcol, double* distance, double* balance, double* phi,
    int* side, double* grow, double* gcol);

/* 用形狀中心留下偏亮或偏暗的一半。dark 0 亮、1 暗。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_half(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int dark,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 內圈平均與外圈平均。空物件回 1。貼滿影像沒有外圈回 2。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_means(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* inner_mean, double* outer_mean);

/* 內圈平均減外圈平均。空物件回 1。貼滿影像沒有外圈回 2。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_contrast(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* contrast);

/* 內外圈灰階差的絕對值。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_abs(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* contrast);

/* 取出內圈或外圈。which 0 內圈、1 外圈。空物件回 1。貼滿影像回 2。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_ring(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int which,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 最弱內圈點。side：0 above、1 below、2 left、3 right。沒有外側回 2。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_spot(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* signed_diff, double* floor, double* row, double* column, int* side);

/* 弱點個數。強度 <= limit+1e-9。沒有外側回 2。out_count 可空，只回個數。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_weak(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double limit,
    double* weak_count, double* floor,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 閉區間 [low, high] 的像素數與物件面積。寫反了會對調。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_band_count(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double low, double high,
    double* band_count, double* area);

/* 留下閉區間內的像素。沒有合格像素時段數是 0。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_band_region(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double low, double high,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 最亮或最暗點。bright 1 亮、0 暗。同分取列小再行小。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_extreme(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, int bright,
    double* row, double* column, double* value);

/* 物件最小與最大灰階。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_region_gray_span(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* low, double* high);

/* 留下等於物件最大灰階的像素。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_peak_region(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 眾數與次眾數。同分留較小灰階。只有一種時 second_count 是 0。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_gray_modes(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* mode, double* mode_count, double* second, double* second_count, double* area);

/* 留下等於眾數的像素。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_mode_region(
    const uint8_t* gray,
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 長軸角度、投影長度與兩端像素。角度是弳度，長度是跨距加 1。空物件回 1。掃描走純量。 */
VIZION_EXPORT int VIZION_CALL vizion_axis_facts(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    double* phi, double* major, double* minor,
    int* row1, int* column1, int* row2, int* column2);

/* 留下離長軸最近的那一層像素。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_axis_region(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height,
    int* out_rows, int* out_columns, int* out_lengths, int capacity, int* out_count);

/* 中央二階矩。Mu20 是行散布，Mu02 是列散布，Mu11 是交叉項。空物件回 1。 */
VIZION_EXPORT int VIZION_CALL vizion_moments_region_central(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* mu20, double* mu02, double* mu11);

/* 二階不變矩。I1 是 μ20＋μ02，I2 是 (μ20−μ02)²＋4μ11²。空物件兩個值都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_moments_region_2nd_invar(
    const int* rows, const int* columns, const int* lengths, int count,
    int width, int height, double* i1, double* i2);

VIZION_EXPORT int VIZION_CALL vizion_feature_gray_selftest(void);

/* Sobel 振幅。size 必須是 1 到 31 的奇數。sum_sqrt 非 0 用斜邊長，否則用絕對值和。輸出截到 0..255。 */
VIZION_EXPORT int VIZION_CALL vizion_sobel_amp(
    const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* out);

VIZION_EXPORT int VIZION_CALL vizion_sobel_amp_scalar(
    const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* out);

/* 區域轉輪廓。mode 0 border、1 border_holes、2 center。cols/rows 傳 NULL 時只回傳點數與條數。 */
VIZION_EXPORT int VIZION_CALL vizion_contour_region_xld(
    const uint8_t* mask, int width, int height, int mode,
    double* cols, double* rows, int* chain_len,
    int point_capacity, int chain_capacity,
    int* point_count, int* chain_count);

/* 輪廓擬合橢圓。Phi 是長軸弳度。點少於 5 或擬合不出來回負值。 */
VIZION_EXPORT int VIZION_CALL vizion_fit_ellipse_xld(
    const double* cols, const double* rows, int count,
    double* row, double* col, double* phi, double* radius1, double* radius2);

/* 輪廓擬合旋轉矩形。Length1、Length2 是半長。點少於 3 回負值。 */
VIZION_EXPORT int VIZION_CALL vizion_fit_rectangle2_xld(
    const double* cols, const double* rows, int count,
    double* row, double* col, double* phi, double* length1, double* length2);

/* 合併靠近的輪廓。collinear 非 0 時空隙方向也要一致。閉合輪廓不參與合併。 */
VIZION_EXPORT int VIZION_CALL vizion_union_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double max_dist, double max_angle, int collinear,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity,
    int* point_count, int* out_chain_count);

VIZION_EXPORT int VIZION_CALL vizion_contour_xld_selftest(void);

/* 把輪廓截成多段。mode 0 是 lines，1 是 angle。輸出緩衝傳 NULL 時只回傳點數與條數。 */
VIZION_EXPORT int VIZION_CALL vizion_segment_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int mode, double max_dist,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity,
    int* point_count, int* out_chain_count);

/* 留下特徵落在 min 與 max（含）的輪廓。特徵名稱不支援回 -1。 */
VIZION_EXPORT int VIZION_CALL vizion_select_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    const char* feature, double min_value, double max_value,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count);

/* 高斯窗平滑。num_points 會收成至少 3 的奇數。 */
VIZION_EXPORT int VIZION_CALL vizion_smooth_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, int num_points,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count);

/* 未閉合輪廓把起點補到最後。 */
VIZION_EXPORT int VIZION_CALL vizion_close_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count);

/* 依中心排序。character 非 0 時先列後行；否則 by_column 非 0 時先行後列。 */
VIZION_EXPORT int VIZION_CALL vizion_sort_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int character, int ascending, int by_column,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count);

/* 輪廓轉區域。mode 0 filled、1 margin。masks 傳 NULL 時只回傳畫布與留下的張數。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_region_contour_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, int mode,
    int* width, int* height, uint8_t* masks, int* kept, int mask_capacity, int* kept_count);

/* 每條輪廓的折線長度。 */
VIZION_EXPORT int VIZION_CALL vizion_length_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, double* lengths);

/* 每條輪廓的面積與質心。 */
VIZION_EXPORT int VIZION_CALL vizion_area_center_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* areas, double* out_rows, double* out_cols);

/* 依中心、全長與弳度產生十字。每個中心兩條線。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_cross_contour_xld(
    const double* rows, const double* cols, int count, double size, double angle,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count);

/* Sobel 振幅與方向。方向 0..255，朝右是 128。 */
VIZION_EXPORT int VIZION_CALL vizion_sobel_dir(
    const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* amp, uint8_t* dir);

VIZION_EXPORT int VIZION_CALL vizion_sobel_dir_scalar(
    const uint8_t* gray, int width, int height, int size, int sum_sqrt, uint8_t* amp, uint8_t* dir);

/* 一條輪廓的 23 個特徵，順序和 Python XLD_FEATURES 相同。 */
VIZION_EXPORT int VIZION_CALL vizion_xld_measures(
    const double* cols, const double* rows, int n, double* values);

VIZION_EXPORT int VIZION_CALL vizion_gauge_selftest(void);

/* 先高斯平滑再抽邊緣。filter 0 canny、1 sobel。nms 0 none、1 nms。domain 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_edges_image(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    int filter, double alpha, int nms, double low, double high,
    uint8_t* amp, uint8_t* dir);

/* 梯度夠高且和原邊緣連通的像素補進來。 */
VIZION_EXPORT int VIZION_CALL vizion_close_edges(
    const uint8_t* edges, const uint8_t* gray, const uint8_t* domain,
    int width, int height, double min_amplitude, uint8_t* out);

/* 一個區域的凸包頂點。前景少於 3 點時點數為 0。cols 為 NULL 時只回傳點數。 */
VIZION_EXPORT int VIZION_CALL vizion_get_region_convex(
    const uint8_t* mask, int width, int height,
    double* cols, double* rows, int capacity, int* count);

/* 閉區間矩形裁切。外側點切開輪廓。輸出為 NULL 時只回傳點數與條數。 */
VIZION_EXPORT int VIZION_CALL vizion_clip_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double row1, double col1, double row2, double col2,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* Douglas-Peucker 多邊形近似。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_polygons_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count, double alpha,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 用 6 個數的仿射矩陣轉換輪廓。x 是列、y 是行。 */
VIZION_EXPORT int VIZION_CALL vizion_affine_trans_contour_xld(
    const double* matrix, int matrix_count,
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 圓或圓弧。order 0 positive、1 negative。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_circle_contour_xld(
    double row, double col, double radius, double start, double end, int order, double resolution,
    double* out_cols, double* out_rows, int capacity, int* count);

/* 橢圓或橢圓弧。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_ellipse_contour_xld(
    double row, double col, double phi, double radius1, double radius2,
    double start, double end, int order, double resolution,
    double* out_cols, double* out_rows, int capacity, int* count);

/* 旋轉矩形，五個點閉合。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_rectangle2_contour_xld(
    double row, double col, double phi, double length1, double length2,
    double* out_cols, double* out_rows, int capacity, int* count);

/* 平行輪廓。mode 0 contour_normal、1 regression_normal。沒有可平移的輪廓回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_parallel_contour_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int mode, double distance,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

VIZION_EXPORT int VIZION_CALL vizion_contour_more_selftest(void);

/* 每條輪廓的正外包矩形。沒有輪廓或空輪廓回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_smallest_rectangle1_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* row1, double* col1, double* row2, double* col2);

/* 每條輪廓的最小外接圓。點先收成 float32。 */
VIZION_EXPORT int VIZION_CALL vizion_smallest_circle_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_rows, double* out_cols, double* radii);

/* 箭頭輪廓，三條各兩點。兩點重合回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_arrow_contour_xld(
    double row1, double col1, double row2, double col2, double head_length, double head_width,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 兩組輪廓的最近與最遠距離。mode 0 point_to_point、1 point_to_segment。 */
VIZION_EXPORT int VIZION_CALL vizion_distance_cc(
    const double* cols1, const double* rows1, const int* len1, int count1,
    const double* cols2, const double* rows2, const int* len2, int count2,
    int mode, double* distance_min, double* distance_max);

/* 把輪廓畫進影像。color 是紅、綠、藍或單一灰階。 */
VIZION_EXPORT int VIZION_CALL vizion_paint_xld(
    uint8_t* image, int width, int height, int channels,
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    const uint8_t* color, int color_count);

/* 投影轉換輪廓。權重接近 0 回 -3，沒有可轉換輪廓回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_projective_trans_contour_xld(
    const double* matrix, int matrix_count,
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 區域骨架轉成輪廓。沒有可連成線的點回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_contours_skeleton_xld(
    const uint8_t* mask, int width, int height,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 抽出亮線或暗線。kind 0 light、1 dark、2 both。 */
VIZION_EXPORT int VIZION_CALL vizion_lines_gauss(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double low, double high, int kind,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 脊線中心強度圖。 */
VIZION_EXPORT int VIZION_CALL vizion_ridge_response(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, int kind, uint8_t* out);

/* 脊線中心連通物件。labels 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_ridge_region(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double minimum, int kind, int32_t* labels, int* object_count);

VIZION_EXPORT int VIZION_CALL vizion_contour_ridge_selftest(void);

/* 細線條數、最長長度、方向與中心。沒有線時五個數都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_ridge_stats(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double sigma, double minimum, int kind,
    double* count, double* length, double* phi, double* row, double* column);

/* Zernike 次像素邊緣。Size 要是 5 以上的奇數。 */
VIZION_EXPORT int VIZION_CALL vizion_edges_zernike(
    const uint8_t* gray, int width, int height, int size, double min_amp,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 邊緣中心梯度收成灰階。非中心是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_response(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double alpha, uint8_t* out);

/* 邊緣中心連通物件。標號與 OpenCV 5 相同。labels 可為 NULL。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_region(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double alpha, double minimum, int32_t* labels, int* object_count);

/* 邊緣條數、最長長度、方向與次像素中心。沒有邊時五個數都是 0。 */
VIZION_EXPORT int VIZION_CALL vizion_edge_stats(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double alpha, double minimum,
    double* count, double* length, double* phi, double* row, double* column);

/* 每條輪廓的最小旋轉外接矩形。少於 3 點回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_smallest_rectangle2_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* out_rows, double* out_cols, double* phis, double* length1, double* length2);

/* 把輪廓擬合成直線段。mode 0 no、1 drop、2 gauss。點太少回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_regress_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    int mode, int iterations,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* chain_count_out);

/* 每條輪廓的主軸方向。點都重疊回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_orientation_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* phis);

/* 用輪廓點估計橢圓軸。點太少回 -2。 */
VIZION_EXPORT int VIZION_CALL vizion_elliptic_axis_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* ra, double* rb, double* phis);

/* 把折線轉角修成圓弧。半徑負值或 Sampling 不大於 0 回 -1。 */
VIZION_EXPORT int VIZION_CALL vizion_gen_contour_polygon_rounded_xld(
    const double* rows, const double* cols, int count, double radius, double sampling,
    double* out_cols, double* out_rows, int capacity, int* out_count);

VIZION_EXPORT int VIZION_CALL vizion_contour_edge_selftest(void);

#ifdef __cplusplus
}
#endif

#endif
