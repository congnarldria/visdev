#include "vizion_core.h"
#include "contour_xld_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 輪廓特徵：面積、質心與篩選用的幾何量，對齊 Python 的 xld_measures。 */

#define VIZION_PI 3.14159265358979323846

/* 銀行家捨入，對齊 numpy.round。 */
static int vizion_measure_round(double value)
{
    double base = floor(value);
    double frac = value - base;
    int whole = (int)base;
    if (frac > 0.5)
        return whole + 1;
    if (frac < 0.5)
        return whole;
    return (whole & 1) ? whole + 1 : whole;
}

/* 複數除法，對齊 OpenCV JAMA 的 cdiv。 */
static void vizion_cdiv(double xr, double xi, double yr, double yi, double* cdivr, double* cdivi)
{
    double r;
    double dv;
    if (fabs(yr) > fabs(yi)) {
        r = yi / yr;
        dv = yr + r * yi;
        *cdivr = (xr + r * xi) / dv;
        *cdivi = (xi - r * xr) / dv;
    } else {
        r = yr / yi;
        dv = yi + r * yr;
        *cdivr = (r * xr + xi) / dv;
        *cdivi = (r * xi - xr) / dv;
    }
}

/* 3×3 非對稱特徵分解。步驟、位移與回代都對齊 OpenCV eigenNonSymmetric 所用的 JAMA。
   特徵向量依列存放，並依特徵值由大到小排序。 */
static int vizion_eigen3(const double m[9], double eval_r[3], double eval_i[3], double evec[9])
{
    double H[3][3];
    double V[3][3];
    double d[3];
    double e[3];
    double ort[3];
    const int nn = 3;
    const double eps = 2.2204460492503131e-16;
    const float flt_eps = 1.19209290e-7f;
    int i;
    int j;
    int n1;
    int iter;
    double exshift;
    double norm;
    int order[3];

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++)
            H[i][j] = m[i * 3 + j];
    }

    /* orthes：化成 Hessenberg，並累積 Householder 變換。 */
    for (i = 0; i < 3; i++)
        ort[i] = 0.0;
    {
        int mm;
        for (mm = 1; mm < 2; mm++) {
            double scale = 0.0;
            for (i = mm; i <= 2; i++)
                scale += fabs(H[i][mm - 1]);
            if (scale != 0.0) {
                double h = 0.0;
                double g;
                for (i = 2; i >= mm; i--) {
                    ort[i] = H[i][mm - 1] / scale;
                    h += ort[i] * ort[i];
                }
                g = sqrt(h);
                if (ort[mm] > 0.0)
                    g = -g;
                h = h - ort[mm] * g;
                ort[mm] = ort[mm] - g;
                for (j = mm; j < 3; j++) {
                    double f = 0.0;
                    for (i = 2; i >= mm; i--)
                        f += ort[i] * H[i][j];
                    f = f / h;
                    for (i = mm; i <= 2; i++)
                        H[i][j] -= f * ort[i];
                }
                for (i = 0; i <= 2; i++) {
                    double f = 0.0;
                    for (j = 2; j >= mm; j--)
                        f += ort[j] * H[i][j];
                    f = f / h;
                    for (j = mm; j <= 2; j++)
                        H[i][j] -= f * ort[j];
                }
                ort[mm] = scale * ort[mm];
                H[mm][mm - 1] = scale * g;
            }
        }
    }
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++)
            V[i][j] = i == j ? 1.0 : 0.0;
    }
    for (i = 1; i > 0; i--) {
        if (H[i][i - 1] != 0.0) {
            int col;
            for (j = i + 1; j <= 2; j++)
                ort[j] = H[j][i - 1];
            for (col = i; col <= 2; col++) {
                double g = 0.0;
                for (j = i; j <= 2; j++)
                    g += ort[j] * V[j][col];
                g = (g / ort[i]) / H[i][i - 1];
                for (j = i; j <= 2; j++)
                    V[j][col] += g * ort[j];
            }
        }
    }

    /* hqr2 */
    n1 = nn - 1;
    exshift = 0.0;
    norm = 0.0;
    for (i = 0; i < nn; i++) {
        int col0 = i - 1 > 0 ? i - 1 : 0;
        for (j = col0; j < nn; j++)
            norm += fabs(H[i][j]);
    }
    iter = 0;
    while (n1 >= 0) {
        int l = n1;
        while (l > 0) {
            double s;
            if (norm < (double)flt_eps)
                break;
            s = fabs(H[l - 1][l - 1]) + fabs(H[l][l]);
            if (s == 0.0)
                s = norm;
            if (fabs(H[l][l - 1]) < eps * s)
                break;
            l--;
        }
        if (l == n1) {
            H[n1][n1] = H[n1][n1] + exshift;
            d[n1] = H[n1][n1];
            e[n1] = 0.0;
            n1--;
            iter = 0;
        } else if (l == n1 - 1) {
            double w = H[n1][n1 - 1] * H[n1 - 1][n1];
            double p = (H[n1 - 1][n1 - 1] - H[n1][n1]) * 0.5;
            double q = p * p + w;
            double z = sqrt(fabs(q));
            double x;
            H[n1][n1] = H[n1][n1] + exshift;
            H[n1 - 1][n1 - 1] = H[n1 - 1][n1 - 1] + exshift;
            x = H[n1][n1];
            if (q >= 0.0) {
                double s;
                double r;
                if (p >= 0.0)
                    z = p + z;
                else
                    z = p - z;
                d[n1 - 1] = x + z;
                d[n1] = d[n1 - 1];
                if (z != 0.0)
                    d[n1] = x - w / z;
                e[n1 - 1] = 0.0;
                e[n1] = 0.0;
                x = H[n1][n1 - 1];
                s = fabs(x) + fabs(z);
                p = x / s;
                q = z / s;
                r = sqrt(p * p + q * q);
                p = p / r;
                q = q / r;
                for (j = n1 - 1; j < nn; j++) {
                    z = H[n1 - 1][j];
                    H[n1 - 1][j] = q * z + p * H[n1][j];
                    H[n1][j] = q * H[n1][j] - p * z;
                }
                for (i = 0; i <= n1; i++) {
                    z = H[i][n1 - 1];
                    H[i][n1 - 1] = q * z + p * H[i][n1];
                    H[i][n1] = q * H[i][n1] - p * z;
                }
                for (i = 0; i <= 2; i++) {
                    z = V[i][n1 - 1];
                    V[i][n1 - 1] = q * z + p * V[i][n1];
                    V[i][n1] = q * V[i][n1] - p * z;
                }
            } else {
                d[n1 - 1] = x + p;
                d[n1] = x + p;
                e[n1 - 1] = z;
                e[n1] = -z;
            }
            n1 = n1 - 2;
            iter = 0;
        } else {
            double x = H[n1][n1];
            double y = 0.0;
            double w = 0.0;
            double p;
            double q;
            double r;
            int m;
            int k;
            if (l < n1) {
                y = H[n1 - 1][n1 - 1];
                w = H[n1][n1 - 1] * H[n1 - 1][n1];
            }
            if (iter == 10) {
                double s;
                exshift += x;
                for (i = 0; i <= n1; i++)
                    H[i][i] -= x;
                s = fabs(H[n1][n1 - 1]) + fabs(H[n1 - 1][n1 - 2]);
                x = y = 0.75 * s;
                w = -0.4375 * s * s;
            }
            if (iter == 30) {
                double s = (y - x) * 0.5;
                s = s * s + w;
                if (s > 0.0) {
                    s = sqrt(s);
                    if (y < x)
                        s = -s;
                    s = x - w / ((y - x) * 0.5 + s);
                    for (i = 0; i <= n1; i++)
                        H[i][i] -= s;
                    exshift += s;
                    x = y = w = 0.964;
                }
            }
            iter = iter + 1;
            if (iter > 1000 * nn)
                return -1;
            p = 0.0;
            q = 0.0;
            r = 0.0;
            m = n1 - 2;
            while (m >= l) {
                double z = H[m][m];
                double s;
                r = x - z;
                s = y - z;
                p = (r * s - w) / H[m + 1][m] + H[m][m + 1];
                q = H[m + 1][m + 1] - z - r - s;
                r = H[m + 2][m + 1];
                s = fabs(p) + fabs(q) + fabs(r);
                p = p / s;
                q = q / s;
                r = r / s;
                if (m == l)
                    break;
                if (fabs(H[m][m - 1]) * (fabs(q) + fabs(r)) < eps * (fabs(p) * (fabs(H[m - 1][m - 1]) + fabs(z) + fabs(H[m + 1][m + 1]))))
                    break;
                m--;
            }
            for (i = m + 2; i <= n1; i++) {
                H[i][i - 2] = 0.0;
                if (i > m + 2)
                    H[i][i - 3] = 0.0;
            }
            for (k = m; k < n1; k++) {
                int notlast = k != n1 - 1;
                double s;
                if (k != m) {
                    p = H[k][k - 1];
                    q = H[k + 1][k - 1];
                    r = notlast ? H[k + 2][k - 1] : 0.0;
                    x = fabs(p) + fabs(q) + fabs(r);
                    if (x != 0.0) {
                        p = p / x;
                        q = q / x;
                        r = r / x;
                    }
                }
                if (x == 0.0)
                    break;
                s = sqrt(p * p + q * q + r * r);
                if (p < 0.0)
                    s = -s;
                if (s != 0.0) {
                    if (k != m)
                        H[k][k - 1] = -s * x;
                    else if (l != m)
                        H[k][k - 1] = -H[k][k - 1];
                    p = p + s;
                    x = p / s;
                    y = q / s;
                    {
                        double z = r / s;
                        q = q / p;
                        r = r / p;
                        for (j = k; j < nn; j++) {
                            p = H[k][j] + q * H[k + 1][j];
                            if (notlast) {
                                p = p + r * H[k + 2][j];
                                H[k + 2][j] = H[k + 2][j] - p * z;
                            }
                            H[k][j] -= p * x;
                            H[k + 1][j] -= p * y;
                        }
                        {
                            int imax = n1 < k + 3 ? n1 : k + 3;
                            for (i = 0; i <= imax; i++) {
                                p = x * H[i][k] + y * H[i][k + 1];
                                if (notlast) {
                                    p = p + z * H[i][k + 2];
                                    H[i][k + 2] = H[i][k + 2] - p * r;
                                }
                                H[i][k] -= p;
                                H[i][k + 1] -= p * q;
                            }
                        }
                        for (i = 0; i <= 2; i++) {
                            p = x * V[i][k] + y * V[i][k + 1];
                            if (notlast) {
                                p = p + z * V[i][k + 2];
                                V[i][k + 2] = V[i][k + 2] - p * r;
                            }
                            V[i][k] = V[i][k] - p;
                            V[i][k + 1] = V[i][k + 1] - p * q;
                        }
                    }
                }
            }
        }
    }

    if (!(norm < (double)flt_eps)) {
        for (n1 = nn - 1; n1 >= 0; n1--) {
            double p = d[n1];
            double q = e[n1];
            if (q == 0.0) {
                double z = 0.0;
                double s = 0.0;
                int l = n1;
                H[n1][n1] = 1.0;
                for (i = n1 - 1; i >= 0; i--) {
                    double w = H[i][i] - p;
                    double r = 0.0;
                    for (j = l; j <= n1; j++)
                        r = r + H[i][j] * H[j][n1];
                    if (e[i] < 0.0) {
                        z = w;
                        s = r;
                    } else {
                        l = i;
                        if (e[i] == 0.0) {
                            if (w != 0.0)
                                H[i][n1] = -r / w;
                            else
                                H[i][n1] = -r / (eps * norm);
                        } else {
                            double x = H[i][i + 1];
                            double y = H[i + 1][i];
                            double t;
                            q = (d[i] - p) * (d[i] - p) + e[i] * e[i];
                            t = (x * s - z * r) / q;
                            H[i][n1] = t;
                            if (fabs(x) > fabs(z))
                                H[i + 1][n1] = (-r - w * t) / x;
                            else
                                H[i + 1][n1] = (-s - y * t) / z;
                        }
                        {
                            double t = fabs(H[i][n1]);
                            if ((eps * t) * t > 1.0) {
                                double inv_t = 1.0 / t;
                                for (j = i; j <= n1; j++)
                                    H[j][n1] *= inv_t;
                            }
                        }
                    }
                }
            } else if (q < 0.0) {
                double z = 0.0;
                double rr = 0.0;
                double ss = 0.0;
                int l = n1 - 1;
                if (fabs(H[n1][n1 - 1]) > fabs(H[n1 - 1][n1])) {
                    H[n1 - 1][n1 - 1] = q / H[n1][n1 - 1];
                    H[n1 - 1][n1] = -(H[n1][n1] - p) / H[n1][n1 - 1];
                } else {
                    vizion_cdiv(0.0, -H[n1 - 1][n1], H[n1 - 1][n1 - 1] - p, q, &H[n1 - 1][n1 - 1], &H[n1 - 1][n1]);
                }
                H[n1][n1 - 1] = 0.0;
                H[n1][n1] = 1.0;
                for (i = n1 - 2; i >= 0; i--) {
                    double ra = 0.0;
                    double sa = 0.0;
                    double w;
                    for (j = l; j <= n1; j++) {
                        ra = ra + H[i][j] * H[j][n1 - 1];
                        sa = sa + H[i][j] * H[j][n1];
                    }
                    w = H[i][i] - p;
                    if (e[i] < 0.0) {
                        z = w;
                        rr = ra;
                        ss = sa;
                    } else {
                        l = i;
                        if (e[i] == 0.0) {
                            vizion_cdiv(-ra, -sa, w, q, &H[i][n1 - 1], &H[i][n1]);
                        } else {
                            double x = H[i][i + 1];
                            double y = H[i + 1][i];
                            double vr = (d[i] - p) * (d[i] - p) + e[i] * e[i] - q * q;
                            double vi = (d[i] - p) * 2.0 * q;
                            if (vr == 0.0 && vi == 0.0)
                                vr = eps * norm * (fabs(w) + fabs(q) + fabs(x) + fabs(y) + fabs(z));
                            vizion_cdiv(x * rr - z * ra + q * sa, x * ss - z * sa - q * ra, vr, vi, &H[i][n1 - 1], &H[i][n1]);
                            if (fabs(x) > fabs(z) + fabs(q)) {
                                H[i + 1][n1 - 1] = (-ra - w * H[i][n1 - 1] + q * H[i][n1]) / x;
                                H[i + 1][n1] = (-sa - w * H[i][n1] - q * H[i][n1 - 1]) / x;
                            } else {
                                vizion_cdiv(-rr - y * H[i][n1 - 1], -ss - y * H[i][n1], z, q, &H[i + 1][n1 - 1], &H[i + 1][n1]);
                            }
                        }
                        {
                            double t = fabs(H[i][n1 - 1]) > fabs(H[i][n1]) ? fabs(H[i][n1 - 1]) : fabs(H[i][n1]);
                            if ((eps * t) * t > 1.0) {
                                for (j = i; j <= n1; j++) {
                                    H[j][n1 - 1] = H[j][n1 - 1] / t;
                                    H[j][n1] = H[j][n1] / t;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (j = nn - 1; j >= 0; j--) {
            for (i = 0; i <= 2; i++) {
                double z = 0.0;
                int kmax = j < 2 ? j : 2;
                int k;
                for (k = 0; k <= kmax; k++)
                    z += V[i][k] * H[k][j];
                V[i][j] = z;
            }
        }
    }

    for (i = 0; i < 3; i++) {
        eval_r[i] = d[i];
        eval_i[i] = e[i];
        order[i] = i;
    }
    /* 依實部特徵值由大到小。相同時保留原順序，對齊穩定的挑選。 */
    for (i = 0; i < 2; i++) {
        for (j = i + 1; j < 3; j++) {
            if (eval_r[order[j]] > eval_r[order[i]]) {
                int tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
    {
        double sorted_r[3];
        double sorted_i[3];
        double sorted_v[9];
        for (i = 0; i < 3; i++) {
            int src = order[i];
            sorted_r[i] = eval_r[src];
            sorted_i[i] = eval_i[src];
            /* JAMA 的特徵向量在行上，轉成列向量。 */
            sorted_v[i * 3] = V[0][src];
            sorted_v[i * 3 + 1] = V[1][src];
            sorted_v[i * 3 + 2] = V[2][src];
        }
        memcpy(eval_r, sorted_r, sizeof(sorted_r));
        memcpy(eval_i, sorted_i, sizeof(sorted_i));
        memcpy(evec, sorted_v, sizeof(sorted_v));
    }
    return 0;
}

/* OpenCV fitEllipseDirect。點數不是剛好能擬合時回 -2。 */
int vizion_xld_fit_ellipse_direct(const double* cols, const double* rows, int n, double* col, double* row, double* width, double* height, double* angle)
{
    float* px;
    float* py;
    double cx = 0.0;
    double cy = 0.0;
    double s = 0.0;
    double scale;
    double A_store_dummy = 0.0;
    double* A;
    double DM[36];
    double TM[9];
    double M[9];
    double Ts;
    double eval_r[3];
    double eval_i[3];
    double evec[9];
    double cond[3];
    int i;
    int iter;
    int pick = 0;
    int ok = 0;
    (void)A_store_dummy;
    if (n < 5)
        return -2;
    px = (float*)malloc((size_t)n * sizeof(float));
    py = (float*)malloc((size_t)n * sizeof(float));
    A = (double*)malloc((size_t)n * 6 * sizeof(double));
    if (!px || !py || !A) {
        free(px);
        free(py);
        free(A);
        return -1;
    }
    for (i = 0; i < n; i++) {
        px[i] = (float)cols[i];
        py[i] = (float)rows[i];
        cx += px[i];
        cy += py[i];
    }
    cx /= n;
    cy /= n;
    for (i = 0; i < n; i++)
        s += fabs((double)px[i] - cx) + fabs((double)py[i] - cy);
    scale = 100.0 / (s > 1.19209290e-7 ? s : 1.19209290e-7);
    {
    float eps = 0.f;
    for (iter = 0; iter < 2; iter++) {
        int r;
        int c;
        for (i = 0; i < n; i++) {
            float dcol;
            float drow;
            float qx;
            float qy;
            double pxv;
            double pyv;
            /* eps 為 0 時位移是 0，但仍要抽亂數，後面的病態輪廓才會對上同一條序列。 */
            vizion_cv_ellipse_ofs(eps, &dcol, &drow);
            qx = px[i] + dcol;
            qy = py[i] + drow;
            pxv = ((double)qx - cx) * scale;
            pyv = ((double)qy - cy) * scale;
            A[i * 6] = pxv * pxv;
            A[i * 6 + 1] = pxv * pyv;
            A[i * 6 + 2] = pyv * pyv;
            A[i * 6 + 3] = pxv;
            A[i * 6 + 4] = pyv;
            A[i * 6 + 5] = 1.0;
        }
        /* 對齊 OpenCV mulTransposed 的 MulTransposedR：只累加上三角，再補成對稱，最後乘 1/n。
           方框這類接近奇異的 5 點擬合對累加順序很敏感，順序不同會得到不同的橢圓。 */
        for (r = 0; r < 6; r++) {
            int j = r;
            for (c = 0; c < 6; c++)
                DM[r * 6 + c] = 0.0;
            while (j <= 2) {
                double s0 = 0.0;
                double s1 = 0.0;
                double s2 = 0.0;
                double s3 = 0.0;
                for (i = 0; i < n; i++) {
                    double a = A[i * 6 + r];
                    s0 += a * A[i * 6 + j];
                    s1 += a * A[i * 6 + j + 1];
                    s2 += a * A[i * 6 + j + 2];
                    s3 += a * A[i * 6 + j + 3];
                }
                DM[r * 6 + j] = s0;
                DM[r * 6 + j + 1] = s1;
                DM[r * 6 + j + 2] = s2;
                DM[r * 6 + j + 3] = s3;
                j += 4;
            }
            while (j < 6) {
                double s0 = 0.0;
                for (i = 0; i < n; i++)
                    s0 += A[i * 6 + r] * A[i * 6 + j];
                DM[r * 6 + j] = s0;
                j++;
            }
        }
        for (r = 0; r < 6; r++) {
            for (c = 0; c < r; c++)
                DM[r * 6 + c] = DM[c * 6 + r];
        }
        for (r = 0; r < 36; r++)
            DM[r] *= 1.0 / (double)n;
        TM[0] = DM[0 * 6 + 5] * DM[3 * 6 + 5] * DM[4 * 6 + 4] - DM[0 * 6 + 5] * DM[3 * 6 + 4] * DM[4 * 6 + 5] - DM[0 * 6 + 4] * DM[3 * 6 + 5] * DM[5 * 6 + 4] + DM[0 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 4] + DM[0 * 6 + 4] * DM[3 * 6 + 4] * DM[5 * 6 + 5] - DM[0 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 5];
        TM[1] = DM[1 * 6 + 5] * DM[3 * 6 + 5] * DM[4 * 6 + 4] - DM[1 * 6 + 5] * DM[3 * 6 + 4] * DM[4 * 6 + 5] - DM[1 * 6 + 4] * DM[3 * 6 + 5] * DM[5 * 6 + 4] + DM[1 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 4] + DM[1 * 6 + 4] * DM[3 * 6 + 4] * DM[5 * 6 + 5] - DM[1 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 5];
        TM[2] = DM[2 * 6 + 5] * DM[3 * 6 + 5] * DM[4 * 6 + 4] - DM[2 * 6 + 5] * DM[3 * 6 + 4] * DM[4 * 6 + 5] - DM[2 * 6 + 4] * DM[3 * 6 + 5] * DM[5 * 6 + 4] + DM[2 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 4] + DM[2 * 6 + 4] * DM[3 * 6 + 4] * DM[5 * 6 + 5] - DM[2 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 5];
        TM[3] = DM[0 * 6 + 5] * DM[3 * 6 + 3] * DM[4 * 6 + 5] - DM[0 * 6 + 5] * DM[3 * 6 + 5] * DM[4 * 6 + 3] + DM[0 * 6 + 4] * DM[3 * 6 + 5] * DM[5 * 6 + 3] - DM[0 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 3] - DM[0 * 6 + 4] * DM[3 * 6 + 3] * DM[5 * 6 + 5] + DM[0 * 6 + 3] * DM[4 * 6 + 3] * DM[5 * 6 + 5];
        TM[4] = DM[1 * 6 + 5] * DM[3 * 6 + 3] * DM[4 * 6 + 5] - DM[1 * 6 + 5] * DM[3 * 6 + 5] * DM[4 * 6 + 3] + DM[1 * 6 + 4] * DM[3 * 6 + 5] * DM[5 * 6 + 3] - DM[1 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 3] - DM[1 * 6 + 4] * DM[3 * 6 + 3] * DM[5 * 6 + 5] + DM[1 * 6 + 3] * DM[4 * 6 + 3] * DM[5 * 6 + 5];
        TM[5] = DM[2 * 6 + 5] * DM[3 * 6 + 3] * DM[4 * 6 + 5] - DM[2 * 6 + 5] * DM[3 * 6 + 5] * DM[4 * 6 + 3] + DM[2 * 6 + 4] * DM[3 * 6 + 5] * DM[5 * 6 + 3] - DM[2 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 3] - DM[2 * 6 + 4] * DM[3 * 6 + 3] * DM[5 * 6 + 5] + DM[2 * 6 + 3] * DM[4 * 6 + 3] * DM[5 * 6 + 5];
        TM[6] = DM[0 * 6 + 5] * DM[3 * 6 + 4] * DM[4 * 6 + 3] - DM[0 * 6 + 5] * DM[3 * 6 + 3] * DM[4 * 6 + 4] - DM[0 * 6 + 4] * DM[3 * 6 + 4] * DM[5 * 6 + 3] + DM[0 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 3] + DM[0 * 6 + 4] * DM[3 * 6 + 3] * DM[5 * 6 + 4] - DM[0 * 6 + 3] * DM[4 * 6 + 3] * DM[5 * 6 + 4];
        TM[7] = DM[1 * 6 + 5] * DM[3 * 6 + 4] * DM[4 * 6 + 3] - DM[1 * 6 + 5] * DM[3 * 6 + 3] * DM[4 * 6 + 4] - DM[1 * 6 + 4] * DM[3 * 6 + 4] * DM[5 * 6 + 3] + DM[1 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 3] + DM[1 * 6 + 4] * DM[3 * 6 + 3] * DM[5 * 6 + 4] - DM[1 * 6 + 3] * DM[4 * 6 + 3] * DM[5 * 6 + 4];
        TM[8] = DM[2 * 6 + 5] * DM[3 * 6 + 4] * DM[4 * 6 + 3] - DM[2 * 6 + 5] * DM[3 * 6 + 3] * DM[4 * 6 + 4] - DM[2 * 6 + 4] * DM[3 * 6 + 4] * DM[5 * 6 + 3] + DM[2 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 3] + DM[2 * 6 + 4] * DM[3 * 6 + 3] * DM[5 * 6 + 4] - DM[2 * 6 + 3] * DM[4 * 6 + 3] * DM[5 * 6 + 4];
        Ts = -(DM[3 * 6 + 5] * DM[4 * 6 + 4] * DM[5 * 6 + 3]) + DM[3 * 6 + 4] * DM[4 * 6 + 5] * DM[5 * 6 + 3] + DM[3 * 6 + 5] * DM[4 * 6 + 3] * DM[5 * 6 + 4] - DM[3 * 6 + 3] * DM[4 * 6 + 5] * DM[5 * 6 + 4] - DM[3 * 6 + 4] * DM[4 * 6 + 3] * DM[5 * 6 + 5] + DM[3 * 6 + 3] * DM[4 * 6 + 4] * DM[5 * 6 + 5];
        if (fabs(Ts) < 2.2204460492503131e-16) {
            eps = (float)(s / ((double)n * 2.0) * 1e-2);
            continue;
        }
        for (r = 0; r < 3; r++) {
            int src = r == 0 ? 2 : (r == 1 ? 1 : 0);
            double sign = r == 1 ? -1.0 : 1.0;
            double half = r == 1 ? 1.0 : 0.5;
            for (c = 0; c < 3; c++) {
                double mix = DM[src * 6 + 3] * TM[c] + DM[src * 6 + 4] * TM[3 + c] + DM[src * 6 + 5] * TM[6 + c];
                /* 中列是整列取負：-(DM + mix/Ts)，負號要套在 DM 與修正項兩者上。 */
                M[r * 3 + c] = sign * half * (DM[src * 6 + c] + mix / Ts);
            }
        }
        if (vizion_eigen3(M, eval_r, eval_i, evec) != 0) {
            eps = (float)(s / ((double)n * 2.0) * 1e-2);
            continue;
        }
        for (i = 0; i < 3; i++)
            cond[i] = 4.0 * evec[i * 3] * evec[i * 3 + 2] - evec[i * 3 + 1] * evec[i * 3 + 1];
        if (cond[0] < cond[1])
            pick = cond[1] < cond[2] ? 2 : 1;
        else
            pick = cond[0] < cond[2] ? 2 : 0;
        {
            double v0 = evec[pick * 3];
            double v1 = evec[pick * 3 + 1];
            double v2 = evec[pick * 3 + 2];
            double vnorm2 = v0 * v0 + v1 * v1 + v2 * v2;
            if (cond[pick] > 1e-6 * vnorm2) {
                ok = 1;
                break;
            }
        }
        eps = (float)(s / ((double)n * 2.0) * 1e-2);
    }
    }
    if (!ok) {
        free(px);
        free(py);
        free(A);
        return vizion_xld_fit_ellipse_raw(cols, rows, n, col, row, width, height, angle);
    }
    {
        double v0 = evec[pick * 3];
        double v1 = evec[pick * 3 + 1];
        double v2 = evec[pick * 3 + 2];
        double norm = sqrt(v0 * v0 + v1 * v1 + v2 * v2);
        double p0, p1, p2;
        double Q0, Q1, Q2;
        double u1, u2, l1, l2, l3, p1c, p2c;
        double x0, y0, a, b, theta;
        int s0 = v0 < 0.0 ? -1 : 1;
        int s1 = v1 < 0.0 ? -1 : 1;
        int s2 = v2 < 0.0 ? -1 : 1;
        if (s0 * s1 * s2 <= 0)
            norm = -norm;
        p0 = v0 / norm;
        p1 = v1 / norm;
        p2 = v2 / norm;
        Q0 = (TM[0] * p0 + TM[1] * p1 + TM[2] * p2) / Ts;
        Q1 = (TM[3] * p0 + TM[4] * p1 + TM[5] * p2) / Ts;
        Q2 = (TM[6] * p0 + TM[7] * p1 + TM[8] * p2) / Ts;
        u1 = p2 * Q0 * Q0 - p1 * Q0 * Q1 + p0 * Q1 * Q1 + p1 * p1 * Q2;
        u2 = p0 * p2 * Q2;
        l1 = sqrt(p1 * p1 + (p0 - p2) * (p0 - p2));
        l2 = p0 + p2;
        l3 = p1 * p1 - 4.0 * p0 * p2;
        p1c = 2.0 * p2 * Q0 - p1 * Q1;
        p2c = 2.0 * p0 * Q1 - p1 * Q0;
        x0 = (p1c / l3 / scale) + cx;
        y0 = (p2c / l3 / scale) + cy;
        a = sqrt(2.0) * sqrt((u1 - 4.0 * u2) / ((l1 - l2) * l3)) / scale;
        b = sqrt(2.0) * sqrt(-1.0 * ((u1 - 4.0 * u2) / ((l1 + l2) * l3))) / scale;
        if (p1 == 0.0)
            theta = p0 < p2 ? 0.0 : VIZION_PI / 2.0;
        else
            theta = VIZION_PI / 2.0 + 0.5 * atan2(p1, p0 - p2);
        *col = (double)(float)x0;
        *row = (double)(float)y0;
        *width = (double)(float)(2.0 * a);
        *height = (double)(float)(2.0 * b);
        if (*width > *height) {
            double tmp = *width;
            *width = *height;
            *height = tmp;
            *angle = (double)(float)fmod(90.0 + theta * 180.0 / VIZION_PI, 180.0);
        } else {
            *angle = (double)(float)fmod(theta * 180.0 / VIZION_PI, 180.0);
        }
    }
    free(px);
    free(py);
    free(A);
    if (!(*width > 0.0) || !(*height > 0.0))
        return -2;
    return 0;
}

/* 整數輪廓的鞋帶面積絕對值。 */
static double vizion_contour_area_i(const int* xs, const int* ys, int n)
{
    double a00 = 0.0;
    float prevx;
    float prevy;
    int i;
    if (n <= 0)
        return 0.0;
    prevx = (float)xs[n - 1];
    prevy = (float)ys[n - 1];
    for (i = 0; i < n; i++) {
        float x = (float)xs[i];
        float y = (float)ys[i];
        a00 += (double)prevx * (double)y - (double)prevy * (double)x;
        prevx = x;
        prevy = y;
    }
    return fabs(a00 * 0.5);
}

/* 整數輪廓矩。m00 為 0 時質心改用呼叫端的點平均。 */
static void vizion_contour_moments_i(const int* xs, const int* ys, int n, double* m00, double* m10, double* m01)
{
    double a00 = 0.0;
    double a10 = 0.0;
    double a01 = 0.0;
    double xi_1;
    double yi_1;
    int i;
    *m00 = *m10 = *m01 = 0.0;
    if (n <= 0)
        return;
    xi_1 = xs[n - 1];
    yi_1 = ys[n - 1];
    for (i = 0; i < n; i++) {
        double xi = xs[i];
        double yi = ys[i];
        double dxy = xi_1 * yi - xi * yi_1;
        double xii_1 = xi_1 + xi;
        double yii_1 = yi_1 + yi;
        a00 += dxy;
        a10 += dxy * xii_1;
        a01 += dxy * yii_1;
        xi_1 = xi;
        yi_1 = yi;
    }
    if (fabs(a00) > 1.19209290e-7) {
        double half = a00 > 0.0 ? 0.5 : -0.5;
        double sixth = a00 > 0.0 ? 0.16666666666666666666666666666667 : -0.16666666666666666666666666666667;
        *m00 = a00 * half;
        *m10 = a10 * sixth;
        *m01 = a01 * sixth;
    }
}

/* 計算一條輪廓的 23 個特徵。values 依 XLD_FEATURES 順序。 */
int vizion_xld_measures(const double* cols, const double* rows, int n, double* values)
{
    double* pc;
    double* pr;
    int* xs;
    int* ys;
    int work;
    int closed;
    int i;
    double length = 0.0;
    double area;
    double m00, m10, m01;
    double row, col;
    int xmin, xmax, ymin, ymax;
    double ra = 0.0, rb = 0.0, phi = 0.0;
    double rect_len1 = 0.0, rect_len2 = 0.0, rect_phi = 0.0;
    double hull_area = 0.0;
    double diameter = 0.0;
    double outer = 0.0;
    float* hc;
    float* hr;
    int hn;
    if (!values)
        return -1;
    for (i = 0; i < 23; i++)
        values[i] = 0.0;
    if (n < 2)
        return 0;
    if (!cols || !rows)
        return -1;
    closed = hypot(cols[0] - cols[n - 1], rows[0] - rows[n - 1]) < 1.5;
    work = n;
    if (closed && !(fabs(cols[0] - cols[n - 1]) <= 1e-8 + 1e-5 * fabs(cols[n - 1]) && fabs(rows[0] - rows[n - 1]) <= 1e-8 + 1e-5 * fabs(rows[n - 1])))
        work = n + 1;
    pc = (double*)malloc((size_t)work * sizeof(double));
    pr = (double*)malloc((size_t)work * sizeof(double));
    xs = (int*)malloc((size_t)work * sizeof(int));
    ys = (int*)malloc((size_t)work * sizeof(int));
    hc = (float*)malloc((size_t)work * sizeof(float));
    hr = (float*)malloc((size_t)work * sizeof(float));
    if (!pc || !pr || !xs || !ys || !hc || !hr) {
        free(pc);
        free(pr);
        free(xs);
        free(ys);
        free(hc);
        free(hr);
        return -1;
    }
    for (i = 0; i < n; i++) {
        pc[i] = cols[i];
        pr[i] = rows[i];
    }
    if (work == n + 1) {
        pc[n] = cols[0];
        pr[n] = rows[0];
    }
    for (i = 1; i < work; i++)
        length += hypot(pc[i] - pc[i - 1], pr[i] - pr[i - 1]);
    for (i = 0; i < work; i++) {
        xs[i] = vizion_measure_round(pc[i]);
        ys[i] = vizion_measure_round(pr[i]);
    }
    area = vizion_contour_area_i(xs, ys, work);
    vizion_contour_moments_i(xs, ys, work, &m00, &m10, &m01);
    if (m00 != 0.0) {
        row = m01 / m00;
        col = m10 / m00;
    } else {
        double sr = 0.0, sc = 0.0;
        for (i = 0; i < work; i++) {
            sc += pc[i];
            sr += pr[i];
        }
        row = sr / (double)work;
        col = sc / (double)work;
    }
    xmin = xmax = xs[0];
    ymin = ymax = ys[0];
    for (i = 1; i < work; i++) {
        if (xs[i] < xmin) xmin = xs[i];
        if (xs[i] > xmax) xmax = xs[i];
        if (ys[i] < ymin) ymin = ys[i];
        if (ys[i] > ymax) ymax = ys[i];
    }
    if (work >= 3) {
        double rcx, rcy, rw, rh, rang;
        double icols[/* dummy */ 1];
        double* dc = (double*)malloc((size_t)work * sizeof(double));
        double* dr = (double*)malloc((size_t)work * sizeof(double));
        (void)icols;
        if (!dc || !dr) {
            free(dc);
            free(dr);
            free(pc);
            free(pr);
            free(xs);
            free(ys);
            free(hc);
            free(hr);
            return -1;
        }
        for (i = 0; i < work; i++) {
            dc[i] = xs[i];
            dr[i] = ys[i];
        }
        if (vizion_xld_min_area_rect(dc, dr, work, &rcx, &rcy, &rw, &rh, &rang) == 0) {
            rect_len1 = (rw > rh ? rw : rh) / 2.0;
            rect_len2 = (rw > rh ? rh : rw) / 2.0;
            rect_phi = rang * VIZION_PI / 180.0;
        }
        if (work >= 5) {
            double ecol, erow, ew, eh, eang;
            int fit = vizion_xld_fit_ellipse_cv(dc, dr, work, &ecol, &erow, &ew, &eh, &eang);
            if (fit == 0) {
                ra = (ew > eh ? ew : eh) / 2.0;
                rb = (ew > eh ? eh : ew) / 2.0;
                phi = eang * VIZION_PI / 180.0;
            } else {
                ra = rect_len1;
                rb = rect_len2;
                phi = rect_phi;
            }
        } else {
            ra = rect_len1;
            rb = rect_len2;
            phi = rect_phi;
        }
        free(dc);
        free(dr);
    }
    {
        float* fc = (float*)malloc((size_t)work * sizeof(float));
        float* fr = (float*)malloc((size_t)work * sizeof(float));
        if (!fc || !fr) {
            free(fc);
            free(fr);
            free(pc);
            free(pr);
            free(xs);
            free(ys);
            free(hc);
            free(hr);
            return -1;
        }
        for (i = 0; i < work; i++) {
            fc[i] = (float)xs[i];
            fr[i] = (float)ys[i];
        }
        hn = vizion_xld_float_hull(fc, fr, work, hc, hr);
        free(fc);
        free(fr);
    }
    if (hn > 0) {
        int* hx = (int*)malloc((size_t)hn * sizeof(int));
        int* hy = (int*)malloc((size_t)hn * sizeof(int));
        if (!hx || !hy) {
            free(hx);
            free(hy);
            free(pc);
            free(pr);
            free(xs);
            free(ys);
            free(hc);
            free(hr);
            return -1;
        }
        for (i = 0; i < hn; i++) {
            hx[i] = (int)hc[i];
            hy[i] = (int)hr[i];
        }
        hull_area = vizion_contour_area_i(hx, hy, hn);
        for (i = 0; i < hn; i++) {
            int j;
            for (j = i + 1; j < hn; j++) {
                double d = hypot((double)hx[j] - (double)hx[i], (double)hy[j] - (double)hy[i]);
                if (d > diameter)
                    diameter = d;
            }
        }
        free(hx);
        free(hy);
    }
    for (i = 0; i < work; i++) {
        double d = hypot(pc[i] - col, pr[i] - row);
        if (d > outer)
            outer = d;
    }
    values[0] = area;
    values[1] = row;
    values[2] = col;
    values[3] = (double)(xmax - xmin + 1);
    values[4] = (double)(ymax - ymin + 1);
    values[5] = values[4] != 0.0 ? values[3] / values[4] : 0.0;
    values[6] = (length <= 0.0 || area <= 0.0) ? 0.0 : fmin(1.0, (4.0 * VIZION_PI * area) / (length * length));
    values[7] = area <= 0.0 ? 0.0 : (length * length) / (4.0 * VIZION_PI * area);
    values[8] = length;
    values[9] = (rect_len1 * 2.0 * rect_len2 * 2.0) > 0.0 ? area / (rect_len1 * 2.0 * rect_len2 * 2.0) : 0.0;
    values[10] = hull_area > 0.0 ? area / hull_area : 0.0;
    values[11] = ra;
    values[12] = rb;
    values[13] = phi;
    values[14] = rb > 1e-6 ? ra / rb : 0.0;
    values[15] = area > 0.0 ? (VIZION_PI * ra * rb / area) : 0.0;
    values[16] = values[14] * values[15] - 1.0;
    values[17] = outer;
    values[18] = diameter;
    values[19] = phi;
    values[20] = rect_phi;
    values[21] = rect_len1;
    values[22] = rect_len2;
    free(pc);
    free(pr);
    free(xs);
    free(ys);
    free(hc);
    free(hr);
    return 0;
}

/* 特徵名稱對到 0..22。不支援回 -1。 */
static int vizion_feature_index(const char* feature)
{
    static const char* names[23] = {
        "area", "row", "column", "width", "height", "ratio",
        "circularity", "compactness", "contlength", "rectangularity", "convexity",
        "ra", "rb", "phi", "anisometry", "bulkiness", "struct_factor",
        "outer_radius", "max_diameter", "orientation",
        "rect2_phi", "rect2_len1", "rect2_len2"
    };
    char buf[64];
    int n = 0;
    int i;
    const char* p;
    if (!feature)
        return -1;
    p = feature;
    while (*p == ' ' || *p == '\t')
        p++;
    while (*p && n < 63) {
        char ch = *p++;
        if (ch >= 'A' && ch <= 'Z')
            ch = (char)(ch - 'A' + 'a');
        if (ch == '\'' || ch == '"')
            continue;
        buf[n++] = ch;
    }
    while (n > 0 && (buf[n - 1] == ' ' || buf[n - 1] == '\t'))
        n--;
    buf[n] = 0;
    if (strcmp(buf, "contour_length") == 0 || strcmp(buf, "length") == 0)
        return 8;
    if (strcmp(buf, "center_row") == 0)
        return 1;
    if (strcmp(buf, "center_column") == 0)
        return 2;
    for (i = 0; i < 23; i++) {
        if (strcmp(buf, names[i]) == 0)
            return i;
    }
    return -1;
}

/* 留下特徵落在 Min 與 Max（含）的輪廓。少於 2 點的結果丟掉。 */
int vizion_select_contours_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    const char* feature, double min_value, double max_value,
    double* out_cols, double* out_rows, int* out_chain_len,
    int point_capacity, int chain_capacity, int* point_count, int* out_chain_count)
{
    int index = vizion_feature_index(feature);
    int chain;
    int at = 0;
    int points = 0;
    int chains = 0;
    int query = out_cols == NULL;
    double values[23];
    if (index < 0 || !chain_len || chain_count < 0 || !point_count || !out_chain_count)
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        if (n < 0)
            return -1;
        if (vizion_xld_measures(cols + at, rows + at, n, values) != 0)
            return -1;
        if (values[index] >= min_value && values[index] <= max_value && n >= 2) {
            if (!query) {
                if (chains >= chain_capacity || points + n > point_capacity)
                    return -2;
                memcpy(out_cols + points, cols + at, (size_t)n * sizeof(double));
                memcpy(out_rows + points, rows + at, (size_t)n * sizeof(double));
                out_chain_len[chains] = n;
            }
            points += n;
            chains++;
        }
        at += n;
    }
    *point_count = points;
    *out_chain_count = chains;
    return 0;
}

/* 每條輪廓的面積與質心。少於 2 點時三個值都是 0。 */
int vizion_area_center_xld(
    const double* cols, const double* rows, const int* chain_len, int chain_count,
    double* areas, double* out_rows, double* out_cols)
{
    int chain;
    int at = 0;
    double values[23];
    if (!chain_len || chain_count < 0 || (chain_count > 0 && (!cols || !rows || !areas || !out_rows || !out_cols)))
        return -1;
    for (chain = 0; chain < chain_count; chain++) {
        int n = chain_len[chain];
        if (n < 0)
            return -1;
        if (vizion_xld_measures(cols + at, rows + at, n, values) != 0)
            return -1;
        areas[chain] = values[0];
        out_rows[chain] = values[1];
        out_cols[chain] = values[2];
        at += n;
    }
    return 0;
}
