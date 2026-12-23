namespace Vizion;

public static partial class Operators
{
    // 複數除法，對齊 OpenCV JAMA 的 cdiv。
    static void ContourCdiv(double xr, double xi, double yr, double yi, out double cdivr, out double cdivi)
    {
        double r;
        double dv;
        if (Math.Abs(yr) > Math.Abs(yi)) {
            r = yi / yr;
            dv = yr + r * yi;
            cdivr = (xr + r * xi) / dv;
            cdivi = (xi - r * xr) / dv;
        } else {
            r = yr / yi;
            dv = yi + r * yr;
            cdivr = (r * xr + xi) / dv;
            cdivi = (r * xi - xr) / dv;
        }
    }

    // 3×3 非對稱特徵分解。步驟、位移與回代都對齊 OpenCV eigenNonSymmetric 所用的 JAMA。    特徵向量依列存放，並依特徵值由大到小排序。
    static bool ContourEigen3(double[] matrix, double[] evalR, double[] evalI, double[] evec)
    {
        var H = new double[3, 3];
        var V = new double[3, 3];
        var d = new double[3];
        var e = new double[3];
        var ort = new double[3];
        const int nn = 3;
        const double eps = 2.2204460492503131e-16;
        const float flt_eps = 1.19209290e-7f;
        int i;
        int j;
        int n1;
        int iter;
        double exshift;
        double norm;
        var order = new int[3];

        for (i = 0; i < 3; i++) {
            for (j = 0; j < 3; j++)
                H[i, j] = matrix[i * 3 + j];
        }

        // orthes：化成 Hessenberg，並累積 Householder 變換。
        for (i = 0; i < 3; i++)
            ort[i] = 0.0;
        {
            int mm;
            for (mm = 1; mm < 2; mm++) {
                double scale = 0.0;
                for (i = mm; i <= 2; i++)
                    scale += Math.Abs(H[i, mm - 1]);
                if (scale != 0.0) {
                    double h = 0.0;
                    double g;
                    for (i = 2; i >= mm; i--) {
                        ort[i] = H[i, mm - 1] / scale;
                        h += ort[i] * ort[i];
                    }
                    g = Math.Sqrt(h);
                    if (ort[mm] > 0.0)
                        g = -g;
                    h = h - ort[mm] * g;
                    ort[mm] = ort[mm] - g;
                    for (j = mm; j < 3; j++) {
                        double f = 0.0;
                        for (i = 2; i >= mm; i--)
                            f += ort[i] * H[i, j];
                        f = f / h;
                        for (i = mm; i <= 2; i++)
                            H[i, j] -= f * ort[i];
                    }
                    for (i = 0; i <= 2; i++) {
                        double f = 0.0;
                        for (j = 2; j >= mm; j--)
                            f += ort[j] * H[i, j];
                        f = f / h;
                        for (j = mm; j <= 2; j++)
                            H[i, j] -= f * ort[j];
                    }
                    ort[mm] = scale * ort[mm];
                    H[mm, mm - 1] = scale * g;
                }
            }
        }
        for (i = 0; i < 3; i++) {
            for (j = 0; j < 3; j++)
                V[i, j] = i == j ? 1.0 : 0.0;
        }
        for (i = 1; i > 0; i--) {
            if (H[i, i - 1] != 0.0) {
                int col;
                for (j = i + 1; j <= 2; j++)
                    ort[j] = H[j, i - 1];
                for (col = i; col <= 2; col++) {
                    double g = 0.0;
                    for (j = i; j <= 2; j++)
                        g += ort[j] * V[j, col];
                    g = (g / ort[i]) / H[i, i - 1];
                    for (j = i; j <= 2; j++)
                        V[j, col] += g * ort[j];
                }
            }
        }

        // hqr2
        n1 = nn - 1;
        exshift = 0.0;
        norm = 0.0;
        for (i = 0; i < nn; i++) {
            int col0 = i - 1 > 0 ? i - 1 : 0;
            for (j = col0; j < nn; j++)
                norm += Math.Abs(H[i, j]);
        }
        iter = 0;
        while (n1 >= 0) {
            int l = n1;
            while (l > 0) {
                double s;
                if (norm < (double)flt_eps)
                    break;
                s = Math.Abs(H[l - 1, l - 1]) + Math.Abs(H[l, l]);
                if (s == 0.0)
                    s = norm;
                if (Math.Abs(H[l, l - 1]) < eps * s)
                    break;
                l--;
            }
            if (l == n1) {
                H[n1, n1] = H[n1, n1] + exshift;
                d[n1] = H[n1, n1];
                e[n1] = 0.0;
                n1--;
                iter = 0;
            } else if (l == n1 - 1) {
                double w = H[n1, n1 - 1] * H[n1 - 1, n1];
                double p = (H[n1 - 1, n1 - 1] - H[n1, n1]) * 0.5;
                double q = p * p + w;
                double z = Math.Sqrt(Math.Abs(q));
                double x;
                H[n1, n1] = H[n1, n1] + exshift;
                H[n1 - 1, n1 - 1] = H[n1 - 1, n1 - 1] + exshift;
                x = H[n1, n1];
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
                    x = H[n1, n1 - 1];
                    s = Math.Abs(x) + Math.Abs(z);
                    p = x / s;
                    q = z / s;
                    r = Math.Sqrt(p * p + q * q);
                    p = p / r;
                    q = q / r;
                    for (j = n1 - 1; j < nn; j++) {
                        z = H[n1 - 1, j];
                        H[n1 - 1, j] = q * z + p * H[n1, j];
                        H[n1, j] = q * H[n1, j] - p * z;
                    }
                    for (i = 0; i <= n1; i++) {
                        z = H[i, n1 - 1];
                        H[i, n1 - 1] = q * z + p * H[i, n1];
                        H[i, n1] = q * H[i, n1] - p * z;
                    }
                    for (i = 0; i <= 2; i++) {
                        z = V[i, n1 - 1];
                        V[i, n1 - 1] = q * z + p * V[i, n1];
                        V[i, n1] = q * V[i, n1] - p * z;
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
                double x = H[n1, n1];
                double y = 0.0;
                double w = 0.0;
                double p;
                double q;
                double r;
                int m;
                int k;
                if (l < n1) {
                    y = H[n1 - 1, n1 - 1];
                    w = H[n1, n1 - 1] * H[n1 - 1, n1];
                }
                if (iter == 10) {
                    double s;
                    exshift += x;
                    for (i = 0; i <= n1; i++)
                        H[i, i] -= x;
                    s = Math.Abs(H[n1, n1 - 1]) + Math.Abs(H[n1 - 1, n1 - 2]);
                    x = y = 0.75 * s;
                    w = -0.4375 * s * s;
                }
                if (iter == 30) {
                    double s = (y - x) * 0.5;
                    s = s * s + w;
                    if (s > 0.0) {
                        s = Math.Sqrt(s);
                        if (y < x)
                            s = -s;
                        s = x - w / ((y - x) * 0.5 + s);
                        for (i = 0; i <= n1; i++)
                            H[i, i] -= s;
                        exshift += s;
                        x = y = w = 0.964;
                    }
                }
                iter = iter + 1;
                if (iter > 1000 * nn)
                    return false;
                p = 0.0;
                q = 0.0;
                r = 0.0;
                m = n1 - 2;
                while (m >= l) {
                    double z = H[m, m];
                    double s;
                    r = x - z;
                    s = y - z;
                    p = (r * s - w) / H[m + 1, m] + H[m, m + 1];
                    q = H[m + 1, m + 1] - z - r - s;
                    r = H[m + 2, m + 1];
                    s = Math.Abs(p) + Math.Abs(q) + Math.Abs(r);
                    p = p / s;
                    q = q / s;
                    r = r / s;
                    if (m == l)
                        break;
                    if (Math.Abs(H[m, m - 1]) * (Math.Abs(q) + Math.Abs(r)) < eps * (Math.Abs(p) * (Math.Abs(H[m - 1, m - 1]) + Math.Abs(z) + Math.Abs(H[m + 1, m + 1]))))
                        break;
                    m--;
                }
                for (i = m + 2; i <= n1; i++) {
                    H[i, i - 2] = 0.0;
                    if (i > m + 2)
                        H[i, i - 3] = 0.0;
                }
                for (k = m; k < n1; k++) {
                    bool notlast = k != n1 - 1;
                    double s;
                    if (k != m) {
                        p = H[k, k - 1];
                        q = H[k + 1, k - 1];
                        r = notlast ? H[k + 2, k - 1] : 0.0;
                        x = Math.Abs(p) + Math.Abs(q) + Math.Abs(r);
                        if (x != 0.0) {
                            p = p / x;
                            q = q / x;
                            r = r / x;
                        }
                    }
                    if (x == 0.0)
                        break;
                    s = Math.Sqrt(p * p + q * q + r * r);
                    if (p < 0.0)
                        s = -s;
                    if (s != 0.0) {
                        if (k != m)
                            H[k, k - 1] = -s * x;
                        else if (l != m)
                            H[k, k - 1] = -H[k, k - 1];
                        p = p + s;
                        x = p / s;
                        y = q / s;
                        {
                            double z = r / s;
                            q = q / p;
                            r = r / p;
                            for (j = k; j < nn; j++) {
                                p = H[k, j] + q * H[k + 1, j];
                                if (notlast) {
                                    p = p + r * H[k + 2, j];
                                    H[k + 2, j] = H[k + 2, j] - p * z;
                                }
                                H[k, j] -= p * x;
                                H[k + 1, j] -= p * y;
                            }
                            {
                                int imax = n1 < k + 3 ? n1 : k + 3;
                                for (i = 0; i <= imax; i++) {
                                    p = x * H[i, k] + y * H[i, k + 1];
                                    if (notlast) {
                                        p = p + z * H[i, k + 2];
                                        H[i, k + 2] = H[i, k + 2] - p * r;
                                    }
                                    H[i, k] -= p;
                                    H[i, k + 1] -= p * q;
                                }
                            }
                            for (i = 0; i <= 2; i++) {
                                p = x * V[i, k] + y * V[i, k + 1];
                                if (notlast) {
                                    p = p + z * V[i, k + 2];
                                    V[i, k + 2] = V[i, k + 2] - p * r;
                                }
                                V[i, k] = V[i, k] - p;
                                V[i, k + 1] = V[i, k + 1] - p * q;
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
                    H[n1, n1] = 1.0;
                    for (i = n1 - 1; i >= 0; i--) {
                        double w = H[i, i] - p;
                        double r = 0.0;
                        for (j = l; j <= n1; j++)
                            r = r + H[i, j] * H[j, n1];
                        if (e[i] < 0.0) {
                            z = w;
                            s = r;
                        } else {
                            l = i;
                            if (e[i] == 0.0) {
                                if (w != 0.0)
                                    H[i, n1] = -r / w;
                                else
                                    H[i, n1] = -r / (eps * norm);
                            } else {
                                double x = H[i, i + 1];
                                double y = H[i + 1, i];
                                double t;
                                q = (d[i] - p) * (d[i] - p) + e[i] * e[i];
                                t = (x * s - z * r) / q;
                                H[i, n1] = t;
                                if (Math.Abs(x) > Math.Abs(z))
                                    H[i + 1, n1] = (-r - w * t) / x;
                                else
                                    H[i + 1, n1] = (-s - y * t) / z;
                            }
                            {
                                double t = Math.Abs(H[i, n1]);
                                if ((eps * t) * t > 1.0) {
                                    double inv_t = 1.0 / t;
                                    for (j = i; j <= n1; j++)
                                        H[j, n1] *= inv_t;
                                }
                            }
                        }
                    }
                } else if (q < 0.0) {
                    double z = 0.0;
                    double rr = 0.0;
                    double ss = 0.0;
                    int l = n1 - 1;
                    if (Math.Abs(H[n1, n1 - 1]) > Math.Abs(H[n1 - 1, n1])) {
                        H[n1 - 1, n1 - 1] = q / H[n1, n1 - 1];
                        H[n1 - 1, n1] = -(H[n1, n1] - p) / H[n1, n1 - 1];
                    } else {
                        ContourCdiv(0.0, -H[n1 - 1, n1], H[n1 - 1, n1 - 1] - p, q, out H[n1 - 1, n1 - 1], out H[n1 - 1, n1]);
                    }
                    H[n1, n1 - 1] = 0.0;
                    H[n1, n1] = 1.0;
                    for (i = n1 - 2; i >= 0; i--) {
                        double ra = 0.0;
                        double sa = 0.0;
                        double w;
                        for (j = l; j <= n1; j++) {
                            ra = ra + H[i, j] * H[j, n1 - 1];
                            sa = sa + H[i, j] * H[j, n1];
                        }
                        w = H[i, i] - p;
                        if (e[i] < 0.0) {
                            z = w;
                            rr = ra;
                            ss = sa;
                        } else {
                            l = i;
                            if (e[i] == 0.0) {
                                ContourCdiv(-ra, -sa, w, q, out H[i, n1 - 1], out H[i, n1]);
                            } else {
                                double x = H[i, i + 1];
                                double y = H[i + 1, i];
                                double vr = (d[i] - p) * (d[i] - p) + e[i] * e[i] - q * q;
                                double vi = (d[i] - p) * 2.0 * q;
                                if (vr == 0.0 && vi == 0.0)
                                    vr = eps * norm * (Math.Abs(w) + Math.Abs(q) + Math.Abs(x) + Math.Abs(y) + Math.Abs(z));
                                ContourCdiv(x * rr - z * ra + q * sa, x * ss - z * sa - q * ra, vr, vi, out H[i, n1 - 1], out H[i, n1]);
                                if (Math.Abs(x) > Math.Abs(z) + Math.Abs(q)) {
                                    H[i + 1, n1 - 1] = (-ra - w * H[i, n1 - 1] + q * H[i, n1]) / x;
                                    H[i + 1, n1] = (-sa - w * H[i, n1] - q * H[i, n1 - 1]) / x;
                                } else {
                                    ContourCdiv(-rr - y * H[i, n1 - 1], -ss - y * H[i, n1], z, q, out H[i + 1, n1 - 1], out H[i + 1, n1]);
                                }
                            }
                            {
                                double t = Math.Abs(H[i, n1 - 1]) > Math.Abs(H[i, n1]) ? Math.Abs(H[i, n1 - 1]) : Math.Abs(H[i, n1]);
                                if ((eps * t) * t > 1.0) {
                                    for (j = i; j <= n1; j++) {
                                        H[j, n1 - 1] = H[j, n1 - 1] / t;
                                        H[j, n1] = H[j, n1] / t;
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
                        z += V[i, k] * H[k, j];
                    V[i, j] = z;
                }
            }
        }

        for (i = 0; i < 3; i++) {
            evalR[i] = d[i];
            evalI[i] = e[i];
            order[i] = i;
        }
        // 依實部特徵值由大到小。相同時保留原順序，對齊穩定的挑選。
        for (i = 0; i < 2; i++) {
            for (j = i + 1; j < 3; j++) {
                if (evalR[order[j]] > evalR[order[i]]) {
                    int tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
            }
        }
        {
            var sortedR = new double[3];
            var sortedI = new double[3];
            var sortedV = new double[9];
            for (i = 0; i < 3; i++) {
                int src = order[i];
                sortedR[i] = evalR[src];
                sortedI[i] = evalI[src];
                // JAMA 的特徵向量在行上，轉成列向量。
                sortedV[i * 3] = V[0, src];
                sortedV[i * 3 + 1] = V[1, src];
                sortedV[i * 3 + 2] = V[2, src];
            }
            Array.Copy(sortedR, evalR, evalR.Length);
            Array.Copy(sortedI, evalI, evalI.Length);
            Array.Copy(sortedV, evec, evec.Length);
        }
        return true;
    }

    // OpenCV fitEllipseDirect。點數不是剛好能擬合時回 -2。
    static bool FitEllipseDirect(double[] cols, double[] rows, out double col, out double row, out double width, out double height, out double angle)
    {
        col = row = width = height = angle = 0;
        float[] px;
        float[] py;
        double cx = 0.0;
        double cy = 0.0;
        double s = 0.0;
        double scale;
        double[] A;
        var DM = new double[36];
        var TM = new double[9];
        var M = new double[9];
        double Ts = 0;
        var evalR = new double[3];
        var evalI = new double[3];
        var evec = new double[9];
        var cond = new double[3];
        int i;
        int iter;
        int pick = 0;
        int ok = 0;
        
        int n = cols.Length;
        if (n < 5)
            return false;
        px = new float[n];
        py = new float[n];
        A = new double[n * 6];
        for (i = 0; i < n; i++) {
            px[i] = (float)cols[i];
            py[i] = (float)rows[i];
            cx += px[i];
            cy += py[i];
        }
        cx /= n;
        cy /= n;
        for (i = 0; i < n; i++)
            s += Math.Abs((double)px[i] - cx) + Math.Abs((double)py[i] - cy);
        scale = 100.0 / (s > 1.19209290e-7 ? s : 1.19209290e-7);
        float eps = 0f;
        for (iter = 0; iter < 2; iter++) {
            int r;
            int c;
            for (i = 0; i < n; i++) {
                // eps 為 0 時位移是 0，但仍要抽亂數，後面的病態輪廓才會對上同一條序列。
                CvEllipseOfs(eps, out float dcol, out float drow);
                float qx = px[i] + dcol;
                float qy = py[i] + drow;
                double pxv = ((double)qx - cx) * scale;
                double pyv = ((double)qy - cy) * scale;
                A[i * 6] = pxv * pxv;
                A[i * 6 + 1] = pxv * pyv;
                A[i * 6 + 2] = pyv * pyv;
                A[i * 6 + 3] = pxv;
                A[i * 6 + 4] = pyv;
                A[i * 6 + 5] = 1.0;
            }
            // 對齊 OpenCV mulTransposed 的 MulTransposedR：只累加上三角，再補成對稱，最後乘 1/n。            方框這類接近奇異的 5 點擬合對累加順序很敏感，順序不同會得到不同的橢圓。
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
            if (Math.Abs(Ts) < 2.2204460492503131e-16) {
                eps = (float)(s / (n * 2.0) * 1e-2);
                continue;
            }
            for (r = 0; r < 3; r++) {
                int src = r == 0 ? 2 : (r == 1 ? 1 : 0);
                double sign = r == 1 ? -1.0 : 1.0;
                double half = r == 1 ? 1.0 : 0.5;
                for (c = 0; c < 3; c++) {
                    double mix = DM[src * 6 + 3] * TM[c] + DM[src * 6 + 4] * TM[3 + c] + DM[src * 6 + 5] * TM[6 + c];
                    // 中列是整列取負：-(DM + mix/Ts)，負號要套在 DM 與修正項兩者上。
                    M[r * 3 + c] = sign * half * (DM[src * 6 + c] + mix / Ts);
                }
            }
            if (!ContourEigen3(M, evalR, evalI, evec)) {
                eps = (float)(s / (n * 2.0) * 1e-2);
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
            eps = (float)(s / (n * 2.0) * 1e-2);
        }
        if (ok == 0) {
            
            
            
            return FitEllipseRaw(cols, rows, out col, out row, out width, out height, out angle);
        }
        {
            double v0 = evec[pick * 3];
            double v1 = evec[pick * 3 + 1];
            double v2 = evec[pick * 3 + 2];
            double norm = Math.Sqrt(v0 * v0 + v1 * v1 + v2 * v2);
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
            l1 = Math.Sqrt(p1 * p1 + (p0 - p2) * (p0 - p2));
            l2 = p0 + p2;
            l3 = p1 * p1 - 4.0 * p0 * p2;
            p1c = 2.0 * p2 * Q0 - p1 * Q1;
            p2c = 2.0 * p0 * Q1 - p1 * Q0;
            x0 = (p1c / l3 / scale) + cx;
            y0 = (p2c / l3 / scale) + cy;
            a = Math.Sqrt(2.0) * Math.Sqrt((u1 - 4.0 * u2) / ((l1 - l2) * l3)) / scale;
            b = Math.Sqrt(2.0) * Math.Sqrt(-1.0 * ((u1 - 4.0 * u2) / ((l1 + l2) * l3))) / scale;
            if (p1 == 0.0)
                theta = p0 < p2 ? 0.0 : Math.PI / 2.0;
            else
                theta = Math.PI / 2.0 + 0.5 * Math.Atan2(p1, p0 - p2);
            col = (double)(float)x0;
            row = (double)(float)y0;
            width = (double)(float)(2.0 * a);
            height = (double)(float)(2.0 * b);
            if (width > height) {
                double tmp = width;
                width = height;
                height = tmp;
                angle = (double)(float)ContourFmod(90.0 + theta * 180.0 / Math.PI, 180.0);
            } else {
                angle = (double)(float)ContourFmod(theta * 180.0 / Math.PI, 180.0);
            }
        }
        
        
        
        if (!(width > 0.0) || !(height > 0.0))
            return false;
        return true;
    }


    static readonly string[] XldFeatureNames =
    {
        "area", "row", "column", "width", "height", "ratio",
        "circularity", "compactness", "contlength", "rectangularity", "convexity",
        "ra", "rb", "phi", "anisometry", "bulkiness", "struct_factor",
        "outer_radius", "max_diameter", "orientation",
        "rect2_phi", "rect2_len1", "rect2_len2"
    };

    static string ContourFeatureName(string feature)
    {
        string name = feature.Trim().ToLowerInvariant().Trim('\'', '"');
        name = name switch
        {
            "contour_length" or "length" => "contlength",
            "center_row" => "row",
            "center_column" => "column",
            _ => name
        };
        if (Array.IndexOf(XldFeatureNames, name) < 0)
            throw new ArgumentException("不支援的輪廓特徵 " + feature);
        return name;
    }

    static double ContourFmod(double value, double modulus)
    {
        return value - modulus * Math.Truncate(value / modulus);
    }

    static double ContourAreaI(int[] xs, int[] ys)
    {
        int n = xs.Length;
        if (n <= 0)
            return 0;
        double a00 = 0;
        float prevx = xs[n - 1];
        float prevy = ys[n - 1];
        for (int i = 0; i < n; i++)
        {
            float x = xs[i];
            float y = ys[i];
            a00 += (double)prevx * y - (double)prevy * x;
            prevx = x;
            prevy = y;
        }
        return Math.Abs(a00 * 0.5);
    }

    static void ContourMomentsI(int[] xs, int[] ys, out double m00, out double m10, out double m01)
    {
        m00 = m10 = m01 = 0;
        int n = xs.Length;
        if (n <= 0)
            return;
        double a00 = 0, a10 = 0, a01 = 0;
        double xi1 = xs[n - 1];
        double yi1 = ys[n - 1];
        for (int i = 0; i < n; i++)
        {
            double xi = xs[i];
            double yi = ys[i];
            double dxy = xi1 * yi - xi * yi1;
            double xii1 = xi1 + xi;
            double yii1 = yi1 + yi;
            a00 += dxy;
            a10 += dxy * xii1;
            a01 += dxy * yii1;
            xi1 = xi;
            yi1 = yi;
        }
        if (Math.Abs(a00) > 1.19209290e-7)
        {
            double half = a00 > 0.0 ? 0.5 : -0.5;
            double sixth = a00 > 0.0 ? 0.16666666666666666666666666666667 : -0.16666666666666666666666666666667;
            m00 = a00 * half;
            m10 = a10 * sixth;
            m01 = a01 * sixth;
        }
    }

    static double[] XldMeasuresManaged(EdgePoint[] points)
    {
        var values = new double[23];
        int n = points.Length;
        if (n < 2)
            return values;
        bool closed = ContourClosed(points);
        bool append = closed && !(Math.Abs(points[0].Column - points[n - 1].Column) <= 1e-8 + 1e-5 * Math.Abs(points[n - 1].Column)
            && Math.Abs(points[0].Row - points[n - 1].Row) <= 1e-8 + 1e-5 * Math.Abs(points[n - 1].Row));
        int work = append ? n + 1 : n;
        var pc = new double[work];
        var pr = new double[work];
        var xs = new int[work];
        var ys = new int[work];
        for (int i = 0; i < n; i++)
        {
            pc[i] = points[i].Column;
            pr[i] = points[i].Row;
        }
        if (append)
        {
            pc[n] = points[0].Column;
            pr[n] = points[0].Row;
        }
        double length = 0;
        for (int i = 1; i < work; i++)
            length += Math.Sqrt((pc[i] - pc[i - 1]) * (pc[i] - pc[i - 1]) + (pr[i] - pr[i - 1]) * (pr[i] - pr[i - 1]));
        for (int i = 0; i < work; i++)
        {
            xs[i] = FeatureBankers(pc[i]);
            ys[i] = FeatureBankers(pr[i]);
        }
        double area = ContourAreaI(xs, ys);
        ContourMomentsI(xs, ys, out double m00, out double m10, out double m01);
        double row, col;
        if (m00 != 0.0)
        {
            row = m01 / m00;
            col = m10 / m00;
        }
        else
        {
            double sr = 0, sc = 0;
            for (int i = 0; i < work; i++)
            {
                sc += pc[i];
                sr += pr[i];
            }
            row = sr / work;
            col = sc / work;
        }
        int xmin = xs[0], xmax = xs[0], ymin = ys[0], ymax = ys[0];
        for (int i = 1; i < work; i++)
        {
            if (xs[i] < xmin) xmin = xs[i];
            if (xs[i] > xmax) xmax = xs[i];
            if (ys[i] < ymin) ymin = ys[i];
            if (ys[i] > ymax) ymax = ys[i];
        }
        double ra = 0, rb = 0, phi = 0, rectLen1 = 0, rectLen2 = 0, rectPhi = 0;
        if (work >= 3)
        {
            var dc = new double[work];
            var dr = new double[work];
            for (int i = 0; i < work; i++)
            {
                dc[i] = xs[i];
                dr[i] = ys[i];
            }
            MinAreaRect(dc, dr, out _, out _, out double rw, out double rh, out double rang);
            rectLen1 = (rw > rh ? rw : rh) / 2.0;
            rectLen2 = (rw > rh ? rh : rw) / 2.0;
            rectPhi = rang * Math.PI / 180.0;
            if (work >= 5)
            {
                double ecol, erow, ew, eh, eang;
                bool fit = work == 5
                    ? FitEllipseDirect(dc, dr, out ecol, out erow, out ew, out eh, out eang)
                    : FitEllipseRaw(dc, dr, out ecol, out erow, out ew, out eh, out eang);
                if (!fit && work == 5)
                    fit = FitEllipseRaw(dc, dr, out ecol, out erow, out ew, out eh, out eang);
                if (fit)
                {
                    ra = (ew > eh ? ew : eh) / 2.0;
                    rb = (ew > eh ? eh : ew) / 2.0;
                    phi = eang * Math.PI / 180.0;
                }
                else
                {
                    ra = rectLen1;
                    rb = rectLen2;
                    phi = rectPhi;
                }
            }
            else
            {
                ra = rectLen1;
                rb = rectLen2;
                phi = rectPhi;
            }
        }
        var fc = new float[work];
        var fr = new float[work];
        for (int i = 0; i < work; i++)
        {
            fc[i] = xs[i];
            fr[i] = ys[i];
        }
        FloatHull(fc, fr, out float[] hc, out float[] hr);
        double hullArea = 0;
        double diameter = 0;
        if (hc.Length > 0)
        {
            var hx = new int[hc.Length];
            var hy = new int[hc.Length];
            for (int i = 0; i < hc.Length; i++)
            {
                hx[i] = (int)hc[i];
                hy[i] = (int)hr[i];
            }
            hullArea = ContourAreaI(hx, hy);
            for (int i = 0; i < hx.Length; i++)
            {
                for (int j = i + 1; j < hx.Length; j++)
                {
                    double d = Math.Sqrt((hx[j] - hx[i]) * (double)(hx[j] - hx[i]) + (hy[j] - hy[i]) * (double)(hy[j] - hy[i]));
                    if (d > diameter)
                        diameter = d;
                }
            }
        }
        double outer = 0;
        for (int i = 0; i < work; i++)
        {
            double d = Math.Sqrt((pc[i] - col) * (pc[i] - col) + (pr[i] - row) * (pr[i] - row));
            if (d > outer)
                outer = d;
        }
        double width = xmax - xmin + 1;
        double height = ymax - ymin + 1;
        values[0] = area;
        values[1] = row;
        values[2] = col;
        values[3] = width;
        values[4] = height;
        values[5] = height != 0.0 ? width / height : 0.0;
        values[6] = (length <= 0.0 || area <= 0.0) ? 0.0 : Math.Min(1.0, (4.0 * Math.PI * area) / (length * length));
        values[7] = area <= 0.0 ? 0.0 : (length * length) / (4.0 * Math.PI * area);
        values[8] = length;
        values[9] = (rectLen1 * 2.0 * rectLen2 * 2.0) > 0.0 ? area / (rectLen1 * 2.0 * rectLen2 * 2.0) : 0.0;
        values[10] = hullArea > 0.0 ? area / hullArea : 0.0;
        values[11] = ra;
        values[12] = rb;
        values[13] = phi;
        values[14] = rb > 1e-6 ? ra / rb : 0.0;
        values[15] = area > 0.0 ? (Math.PI * ra * rb / area) : 0.0;
        values[16] = values[14] * values[15] - 1.0;
        values[17] = outer;
        values[18] = diameter;
        values[19] = phi;
        values[20] = rectPhi;
        values[21] = rectLen1;
        values[22] = rectLen2;
        return values;
    }

    static EdgePoint[][] SelectContoursManaged(EdgePoint[][] contours, string feature, double minValue, double maxValue)
    {
        int index = Array.IndexOf(XldFeatureNames, feature);
        if (index < 0)
            throw new ArgumentException("不支援的輪廓特徵 " + feature);
        var kept = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            double[] values = XldMeasuresManaged(points);
            if (values[index] >= minValue && values[index] <= maxValue && points.Length >= 2)
                kept.Add(points);
        }
        return kept.ToArray();
    }

    static void AreaCenterXldManaged(EdgePoint[][] contours, double[] areas, double[] rows, double[] cols)
    {
        for (int i = 0; i < contours.Length; i++)
        {
            double[] values = XldMeasuresManaged(contours[i] ?? Array.Empty<EdgePoint>());
            areas[i] = values[0];
            rows[i] = values[1];
            cols[i] = values[2];
        }
    }
}
