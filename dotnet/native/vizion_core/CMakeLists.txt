cmake_minimum_required(VERSION 3.16)
project(vizion_core C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(CMAKE_SIZEOF_VOID_P EQUAL 4)
    set(VIZION_ARCH x86)
else()
    set(VIZION_ARCH x64)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin/${VIZION_ARCH})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin/${VIZION_ARCH})

add_library(vizion_core SHARED
    src/cpu.c
    src/threshold.c
    src/threshold_scalar.c
    src/threshold_sse2.c
    src/threshold_avx2.c
    src/region_runs.c
    src/gray_morph.c
    src/gray_rect_sse2.c
    src/gray_rect_avx2.c
    src/gray_ellipse_sse2.c
    src/gray_ellipse_avx2.c
    src/gray_hat.c
    src/gray_recon.c
    src/gray_recon_sse2.c
    src/gray_recon_avx2.c
    src/region_kernel.c
    src/region_expand.c
    src/region_shape.c
    src/region_shape_sse2.c
    src/region_shape_avx2.c
    src/region_objects.c
    src/region_basic.c
    src/region_basic_sse2.c
    src/region_basic_avx2.c
    src/region_xform.c
    src/region_xform_sse2.c
    src/region_xform_avx2.c
    src/region_geom.c
    src/region_trace.c
    src/region_split.c
    src/region_sector.c
    src/region_thick.c
    src/region_overlap.c
    src/region_distance.c
    src/region_side.c
    src/region_partition.c
    src/region_defect.c
    src/region_nest.c
    src/region_border.c
    src/region_neighbor.c
    src/region_match.c
    src/region_align.c
    src/region_grid.c
    src/region_stripe.c
    src/region_symmetry.c
    src/region_end.c
    src/region_hole.c
    src/region_window.c
    src/region_fill.c
    src/region_last.c
    src/region_morph.c
    src/region_rank.c
    src/region_rank_sse2.c
    src/region_rank_avx2.c
    src/filter.c
    src/filter_mean_sse2.c
    src/filter_mean_avx2.c
    src/score.c
    src/score_sse2.c
    src/score_avx2.c
    src/measure.c
    src/measure_sample_sse2.c
    src/measure_sample_avx2.c
    src/edge.c
    src/edge_sep_sse2.c
    src/edge_sep_avx2.c
    src/remap_sse2.c
    src/remap_avx2.c
    src/sobel.c
    src/sobel_sse2.c
    src/sobel_avx2.c
    src/pyrdown.c
    src/pyrdown_sse2.c
    src/pyrdown_avx2.c
    src/bgr.c
    src/bgr_sse2.c
    src/bgr_avx2.c
    src/arith.c
    src/arith_sse2.c
    src/tone.c
    src/map.c
    src/map_sse2.c
    src/local.c
    src/paint.c
    src/compass.c
    src/stage.c
    src/inside.c
    src/gshape.c
    src/gshape_sse2.c
    src/grade.c
    src/grade_sse2.c
    src/shade.c
    src/spectrum.c
    src/segment.c
    src/segment_thresh.c
    src/segment_more.c
    src/intensity.c
    src/intensity_sse2.c
    src/intensity_avx2.c
    src/rotate.c
    src/rotate_sse2.c
    src/rotate_avx2.c
    src/edge_link.c
    src/fit.c
    src/pose.c
    src/gray_restore.c
    src/gray_noise.c
    src/gray_flow.c
    src/gray_fft.c
    src/segment_split.c
    src/segment_ccl.c
    src/gauge_measure.c
    src/gauge_metrology.c
    src/gauge_profile.c
    src/gauge_shape.c
    src/image_geom.c
    src/image_geom_xform.c
    src/image_geom_sse2.c
    src/image_geom_avx2.c
    src/feature.c
    src/feature_more.c
    src/feature_stats.c
    src/feature_rank.c
    src/feature_gray.c
    src/contour_xld.c
    src/contour_xld_tools.c
    src/contour_xld_measure.c
    src/contour_xld_draw.c
    src/contour_xld_more.c
    src/contour_xld_ridge.c
    src/contour_xld_edge.c
    src/contour_xld_sse2.c
    src/contour_xld_avx2.c)
target_include_directories(vizion_core PUBLIC include PRIVATE src)
target_compile_definitions(vizion_core PRIVATE VIZION_BUILD)

find_package(Threads REQUIRED)
target_link_libraries(vizion_core PUBLIC Threads::Threads m)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(vizion_core PRIVATE -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter)
    set_source_files_properties(src/threshold_scalar.c src/region_runs.c src/gray_morph.c src/gray_hat.c src/gray_recon.c src/region_kernel.c src/region_expand.c src/region_shape.c src/region_objects.c src/region_basic.c src/region_xform.c src/region_geom.c src/region_trace.c src/region_split.c src/region_sector.c src/region_thick.c src/region_overlap.c src/region_distance.c src/region_side.c src/region_partition.c src/region_defect.c src/region_nest.c src/region_border.c src/region_neighbor.c src/region_match.c src/region_align.c src/region_grid.c src/region_stripe.c src/region_symmetry.c src/region_end.c src/region_hole.c src/region_window.c src/region_fill.c src/region_last.c src/region_morph.c src/region_rank.c src/filter.c src/score.c src/measure.c PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize")
    set_source_files_properties(src/region_match.c src/region_align.c src/region_grid.c src/region_symmetry.c src/region_fill.c src/region_last.c PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-ffp-contract=off")
    set_source_files_properties(src/edge.c src/sobel.c src/pyrdown.c src/bgr.c src/intensity.c src/rotate.c src/edge_link.c src/fit.c src/pose.c src/arith.c src/tone.c src/map.c src/local.c src/paint.c src/compass.c src/stage.c src/inside.c src/gshape.c src/grade.c src/shade.c src/spectrum.c src/segment.c src/segment_thresh.c src/segment_more.c src/gray_restore.c src/gray_noise.c src/gray_flow.c src/gray_fft.c src/segment_split.c src/segment_ccl.c src/gauge_measure.c src/gauge_metrology.c src/gauge_profile.c src/gauge_shape.c src/image_geom.c src/image_geom_xform.c src/feature.c src/feature_more.c src/feature_stats.c src/feature_rank.c src/feature_gray.c src/contour_xld.c src/contour_xld_tools.c src/contour_xld_measure.c src/contour_xld_draw.c src/contour_xld_more.c src/contour_xld_ridge.c src/contour_xld_edge.c PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-ffp-contract=off")
    set_source_files_properties(src/threshold_sse2.c src/gray_rect_sse2.c src/gray_ellipse_sse2.c src/gray_recon_sse2.c src/region_shape_sse2.c src/region_basic_sse2.c src/region_xform_sse2.c src/region_rank_sse2.c src/filter_mean_sse2.c src/score_sse2.c src/measure_sample_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
    set_source_files_properties(src/edge_sep_sse2.c src/remap_sse2.c src/sobel_sse2.c src/pyrdown_sse2.c src/bgr_sse2.c src/intensity_sse2.c src/rotate_sse2.c src/arith_sse2.c src/map_sse2.c src/gshape_sse2.c src/grade_sse2.c src/image_geom_sse2.c src/contour_xld_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2;-ffp-contract=off")
    set_source_files_properties(src/threshold_avx2.c src/gray_rect_avx2.c src/gray_ellipse_avx2.c src/gray_recon_avx2.c src/region_shape_avx2.c src/region_basic_avx2.c src/region_xform_avx2.c src/region_rank_avx2.c src/filter_mean_avx2.c src/score_avx2.c src/measure_sample_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(src/edge_sep_avx2.c src/remap_avx2.c src/sobel_avx2.c src/pyrdown_avx2.c src/bgr_avx2.c src/intensity_avx2.c src/rotate_avx2.c src/image_geom_avx2.c src/contour_xld_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off")
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        set_source_files_properties(src/feature.c src/feature_more.c src/feature_stats.c src/feature_rank.c src/feature_gray.c src/contour_xld.c src/contour_xld_tools.c src/contour_xld_measure.c src/contour_xld_draw.c src/contour_xld_more.c src/contour_xld_ridge.c src/contour_xld_edge.c PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-ffp-contract=off;-msse2;-mfpmath=sse")
    endif()
endif()

add_executable(vizion_core_check src/check_threshold.c)
target_link_libraries(vizion_core_check PRIVATE vizion_core)
if(UNIX)
    set_target_properties(vizion_core_check PROPERTIES BUILD_RPATH "\$ORIGIN")
endif()
