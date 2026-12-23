#ifndef VIZION_CONTOUR_XLD_INTERNAL_H
#define VIZION_CONTOUR_XLD_INTERNAL_H

#include <stdint.h>

/* 可分離 Sobel 梯度，邊界 REFLECT_101，和 sobel_amp 同一套核。 */
int vizion_sobel_grad(const uint8_t* gray, int width, int height, int size, float* dx, float* dy);

/* OpenCV fitEllipseNoDirect：點先收成 float32。 */
int vizion_xld_fit_ellipse_raw(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle);

/* OpenCV fitEllipseDirect。失敗時退回 NoDirect。 */
int vizion_xld_fit_ellipse_direct(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle);

/* 剛好 5 點走 Direct，其餘走 NoDirect，和 cv2.fitEllipse 相同。 */
int vizion_xld_fit_ellipse_cv(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle);

/* 這份 OpenCV 的 getOfs：先抽到的均勻值加在列，後抽到的加在欄。eps 為 0 仍要消耗亂數。 */
void vizion_cv_ellipse_ofs(float eps, float* dcol, float* drow);

/* 單精度凸包，順序對齊 OpenCV。回傳頂點數。 */
int vizion_xld_float_hull(const float* cols, const float* rows, int count, float* hull_c, float* hull_r);

/* 最小外接矩形。angle 是度。 */
int vizion_xld_min_area_rect(const double* cols, const double* rows, int count, double* cx, double* cy, double* width, double* height, double* angle);

/* OpenCV approxPolyDP。點是單精度，closed 非 0 表示閉合。回傳頂點數，失敗回負值。 */
int vizion_approx_poly(
    const float* cols, const float* rows, int count0, int closed0, double eps,
    float* out_c, float* out_r);

#endif
