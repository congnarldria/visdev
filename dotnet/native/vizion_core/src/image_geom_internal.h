#ifndef VIZION_IMAGE_GEOM_INTERNAL_H
#define VIZION_IMAGE_GEOM_INTERNAL_H

#include <stdint.h>

/* 灰階左右或上下鏡像。mode 0 上下，1 左右。 */
void vizion_mirror_gray_sse2(const uint8_t* src, uint8_t* dst, int width, int height, int mode);
void vizion_mirror_gray_avx2(const uint8_t* src, uint8_t* dst, int width, int height, int mode);

#endif
