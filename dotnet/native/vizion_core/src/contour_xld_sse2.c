#include "vizion_core.h"

#include <emmintrin.h>
#include <math.h>
#include <stdint.h>

/* SSE2 把 Sobel 的 dx、dy 收成振幅再截成 8 位元，結果和純量逐像素相同。 */

/* 振幅小於 0 記成 0，大於 255 記成 255，其餘直接截成整數。 */
static uint8_t vizion_clip_u8_sse(float value)
{
    if (value < 0.f)
        return 0;
    if (value > 255.f)
        return 255;
    return (uint8_t)value;
}

/* 振幅是單精度平方和的正確捨入平方根。 */
static float vizion_sobel_magnitude_sse(float dx, float dy)
{
    return sqrtf(dx * dx + dy * dy);
}

int vizion_sobel_amp_sse2(const float* dx, const float* dy, int count, int sum_sqrt, uint8_t* out)
{
    int i = 0;
    if (!dx || !dy || !out || count < 0)
        return -1;
    for (; i + 4 <= count; i += 4) {
        __m128 x = _mm_loadu_ps(dx + i);
        __m128 y = _mm_loadu_ps(dy + i);
        float xs[4];
        float ys[4];
        int k;
        _mm_storeu_ps(xs, x);
        _mm_storeu_ps(ys, y);
        for (k = 0; k < 4; k++) {
            float mag;
            if (sum_sqrt)
                mag = vizion_sobel_magnitude_sse(xs[k], ys[k]);
            else
                mag = fabsf(xs[k]) + fabsf(ys[k]);
            out[i + k] = vizion_clip_u8_sse(mag);
        }
    }
    for (; i < count; i++) {
        float mag;
        if (sum_sqrt)
            mag = vizion_sobel_magnitude_sse(dx[i], dy[i]);
        else
            mag = fabsf(dx[i]) + fabsf(dy[i]);
        out[i] = vizion_clip_u8_sse(mag);
    }
    return 0;
}
