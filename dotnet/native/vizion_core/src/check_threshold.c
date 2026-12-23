#include "vizion_core.h"

#include <stdio.h>

int main(void)
{
    int flags = vizion_cpu_flags();
    int code = vizion_threshold_selftest();
    if (code != 0) {
        fprintf(stderr, "閾值自我檢查失敗 %d，flags %d\n", code, flags);
        return 1;
    }
    printf("閾值自我檢查通過 flags %d\n", flags);
    code = vizion_region_selftest();
    if (code != 0) {
        fprintf(stderr, "區域自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("區域自我檢查通過\n");
    code = vizion_morph_selftest();
    if (code != 0) {
        fprintf(stderr, "型態學自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("型態學自我檢查通過\n");
    code = vizion_filter_selftest();
    if (code != 0) {
        fprintf(stderr, "濾波自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("濾波自我檢查通過\n");
    code = vizion_score_selftest();
    if (code != 0) {
        fprintf(stderr, "分數自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("分數自我檢查通過\n");
    code = vizion_measure_selftest();
    if (code != 0) {
        fprintf(stderr, "量測自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("量測自我檢查通過\n");
    code = vizion_edge_selftest();
    if (code != 0) {
        fprintf(stderr, "邊緣自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("邊緣自我檢查通過\n");
    code = vizion_sobel_selftest();
    if (code != 0) {
        fprintf(stderr, "梯度自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("梯度自我檢查通過\n");
    code = vizion_pyrdown_selftest();
    if (code != 0) {
        fprintf(stderr, "金字塔自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("金字塔自我檢查通過\n");
    code = vizion_bgr_selftest();
    if (code != 0) {
        fprintf(stderr, "灰階自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("灰階自我檢查通過\n");
    code = vizion_arith_selftest();
    if (code != 0) {
        fprintf(stderr, "灰階運算自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("灰階運算自我檢查通過\n");
    code = vizion_tone_selftest();
    if (code != 0) {
        fprintf(stderr, "色調自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("色調自我檢查通過\n");
    code = vizion_map_selftest();
    if (code != 0) {
        fprintf(stderr, "灰階對照自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("灰階對照自我檢查通過\n");
    code = vizion_local_selftest();
    if (code != 0) {
        fprintf(stderr, "局部濾波自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("局部濾波自我檢查通過\n");
    code = vizion_paint_selftest();
    if (code != 0) {
        fprintf(stderr, "塗灰自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("塗灰自我檢查通過\n");
    code = vizion_compass_selftest();
    if (code != 0) {
        fprintf(stderr, "羅盤自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("羅盤自我檢查通過\n");
    code = vizion_stage_selftest();
    if (code != 0) {
        fprintf(stderr, "拼接自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("拼接自我檢查通過\n");
    code = vizion_inside_selftest();
    if (code != 0) {
        fprintf(stderr, "內部自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("內部自我檢查通過\n");
    code = vizion_gshape_selftest();
    if (code != 0) {
        fprintf(stderr, "形狀自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("形狀自我檢查通過\n");
    code = vizion_grade_selftest();
    if (code != 0) {
        fprintf(stderr, "導數自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("導數自我檢查通過\n");
    code = vizion_shade_selftest();
    if (code != 0) {
        fprintf(stderr, "平滑自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("平滑自我檢查通過\n");
    code = vizion_spectrum_selftest();
    if (code != 0) {
        fprintf(stderr, "頻譜自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("頻譜自我檢查通過\n");
    code = vizion_segment_selftest();
    if (code != 0) {
        fprintf(stderr, "分割自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("分割自我檢查通過\n");
    code = vizion_segment_more_selftest();
    if (code != 0) {
        fprintf(stderr, "分割下一批自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("分割下一批自我檢查通過\n");
    code = vizion_intensity_selftest();
    if (code != 0) {
        fprintf(stderr, "亮度自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("亮度自我檢查通過\n");
    code = vizion_rotate_selftest();
    if (code != 0) {
        fprintf(stderr, "旋轉自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("旋轉自我檢查通過\n");
    code = vizion_edge_link_selftest();
    if (code != 0) {
        fprintf(stderr, "串鏈自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("串鏈自我檢查通過\n");
    code = vizion_fit_selftest();
    if (code != 0) {
        fprintf(stderr, "擬合自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("擬合自我檢查通過\n");
    code = vizion_pose_selftest();
    if (code != 0) {
        fprintf(stderr, "姿態自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("姿態自我檢查通過\n");
    code = vizion_gray_restore_selftest();
    if (code != 0) {
        fprintf(stderr, "灰階還原自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("灰階還原自我檢查通過\n");
    code = vizion_gray_noise_selftest();
    if (code != 0) {
        fprintf(stderr, "灰階雜訊自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("灰階雜訊自我檢查通過\n");
    code = vizion_optical_flow_selftest();
    if (code != 0) {
        fprintf(stderr, "光流自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("光流自我檢查通過\n");
    code = vizion_fft_selftest();
    if (code != 0) {
        fprintf(stderr, "傅立葉自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("傅立葉自我檢查通過\n");
    code = vizion_segment_split_selftest();
    if (code != 0) {
        fprintf(stderr, "分割自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("分割自我檢查通過\n");
    code = vizion_gauge_selftest();
    if (code != 0) {
        fprintf(stderr, "量測自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("量測自我檢查通過\n");
    code = vizion_feature_selftest();
    if (code != 0) {
        fprintf(stderr, "特徵自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("特徵自我檢查通過\n");
    code = vizion_feature_more_selftest();
    if (code != 0) {
        fprintf(stderr, "特徵延伸自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("特徵延伸自我檢查通過\n");
    code = vizion_feature_stats_selftest();
    if (code != 0) {
        fprintf(stderr, "特徵統計自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("特徵統計自我檢查通過\n");
    code = vizion_feature_shape_selftest();
    if (code != 0) {
        fprintf(stderr, "特徵形狀自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("特徵形狀自我檢查通過\n");
    code = vizion_feature_rank_selftest();
    if (code != 0) {
        fprintf(stderr, "特徵排名自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("特徵排名自我檢查通過\n");
    code = vizion_feature_gray_selftest();
    if (code != 0) {
        fprintf(stderr, "特徵灰階自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("特徵灰階自我檢查通過\n");
    code = vizion_contour_xld_selftest();
    if (code != 0) {
        fprintf(stderr, "輪廓自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("輪廓自我檢查通過\n");
    code = vizion_contour_more_selftest();
    if (code != 0) {
        fprintf(stderr, "輪廓補齊自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("輪廓補齊自我檢查通過\n");
    code = vizion_contour_ridge_selftest();
    if (code != 0) {
        fprintf(stderr, "輪廓脊線自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("輪廓脊線自我檢查通過\n");
    code = vizion_contour_edge_selftest();
    if (code != 0) {
        fprintf(stderr, "輪廓邊緣自我檢查失敗 %d\n", code);
        return 1;
    }
    printf("輪廓邊緣自我檢查通過\n");
    return 0;
}
