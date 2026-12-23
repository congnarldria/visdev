#ifndef VIZION_IMAGE_GEOM_INTERNAL_H
#define VIZION_IMAGE_GEOM_INTERNAL_H

#include <stdint.h>

/* 灰階左右或上下鏡像。mode 0 上下，1 左右。 */
void vizion_mirror_gray_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int mode);
void vizion_mirror_gray_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int mode);

/* 灰階循環平移。正的列往下、正的行往右。 */
void vizion_shift_gray_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int drow, int dcol);
void vizion_shift_gray_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int drow, int dcol);

/* 灰階填成同一個值。 */
void vizion_fill_gray_sse2(uint8_t* dst, int count, uint8_t value);
void vizion_fill_gray_avx2(uint8_t* dst, int count, uint8_t value);

/* 灰階矩形搬移。來源與目標各自給起點。 */
void vizion_copy_gray_sse2(
    const uint8_t* src, int src_w, int src_row, int src_col,
    uint8_t* dst, int dst_w, int dst_row, int dst_col, int width, int height);
void vizion_copy_gray_avx2(
    const uint8_t* src, int src_w, int src_row, int src_col,
    uint8_t* dst, int dst_w, int dst_row, int dst_col, int width, int height);

#endif
