namespace Vizion;

public static partial class Operators
{
    static bool FitEllipseManaged(double[] cols, double[] rows, out double row, out double col, out double phi, out double radius1, out double radius2)
    {
        row = col = phi = radius1 = radius2 = 0;
        int n = cols.Length;
        if (n < 5)
            return false;
        if (!FitEllipseRaw(cols, rows, out double ecol, out double erow, out double width, out double height, out double angle))
            return false;
        double[] err = EllipseError(cols, rows, ecol, erow, width, height, angle);
        double maxErr = 0;
        for (int i = 0; i < n; i++)
            if (err[i] > maxErr) maxErr = err[i];
        if (n >= 6 && maxErr > 1.0)
        {
            var rng = new ContourRng();
            rng.Seed0();
            double bestCol = ecol, bestRow = erow, bestW = width, bestH = height, bestA = angle;
            double[] bestErr = (double[])err.Clone();
            double bestScore = MedianCopy(err);
            for (int turn = 0; turn < 48; turn++)
            {
                int[] index = rng.Choice(n, 6);
                var tc = new double[6];
                var tr = new double[6];
                for (int k = 0; k < 6; k++)
                {
                    tc[k] = cols[index[k]];
                    tr[k] = rows[index[k]];
                }
                if (!FitEllipseRaw(tc, tr, out double tcol, out double trow, out double tw, out double th, out double ta))
                    continue;
                double[] trial = EllipseError(cols, rows, tcol, trow, tw, th, ta);
                double score = MedianCopy(trial);
                if (score < bestScore)
                {
                    bestCol = tcol;
                    bestRow = trow;
                    bestW = tw;
                    bestH = th;
                    bestA = ta;
                    bestErr = trial;
                    bestScore = score;
                }
            }
            double limit = bestScore > 0.4 ? 2.5 * bestScore : 1.0;
            int keep = 0;
            bool all = true;
            for (int i = 0; i < n; i++)
            {
                if (bestErr[i] <= limit + 1e-9) keep++;
                else all = false;
            }
            if (keep >= 5 && !all)
            {
                var kc = new double[keep];
                var kr = new double[keep];
                int w = 0;
                for (int i = 0; i < n; i++)
                {
                    if (bestErr[i] <= limit + 1e-9)
                    {
                        kc[w] = cols[i];
                        kr[w] = rows[i];
                        w++;
                    }
                }
                if (!FitEllipseRaw(kc, kr, out ecol, out erow, out width, out height, out angle))
                {
                    ecol = bestCol;
                    erow = bestRow;
                    width = bestW;
                    height = bestH;
                    angle = bestA;
                }
            }
            else
            {
                ecol = bestCol;
                erow = bestRow;
                width = bestW;
                height = bestH;
                angle = bestA;
            }
        }
        if (width >= height)
        {
            phi = angle * Math.PI / 180.0;
            radius1 = width / 2.0;
            radius2 = height / 2.0;
        }
        else
        {
            phi = (angle + 90.0) * Math.PI / 180.0;
            radius1 = height / 2.0;
            radius2 = width / 2.0;
        }
        row = erow;
        col = ecol;
        return true;
    }

    static bool FitEllipseRaw(double[] cols, double[] rows, out double col, out double row, out double width, out double height, out double angle)
    {
        col = row = width = height = angle = 0;
        int n = cols.Length;
        if (n < 5)
            return false;
        var px = new float[n];
        var py = new float[n];
        float cx = 0f, cy = 0f;
        for (int i = 0; i < n; i++)
        {
            px[i] = (float)cols[i];
            py[i] = (float)rows[i];
            cx += px[i];
            cy += py[i];
        }
        cx /= n;
        cy /= n;
        double spread = 0;
        for (int i = 0; i < n; i++)
            spread += Math.Abs((double)(px[i] - cx)) + Math.Abs((double)(py[i] - cy));
        double scale = 100.0 / (spread > 1.19209290e-7 ? spread : 1.19209290e-7);
        var a = new double[n * 5];
        var b = new double[n];
        for (int i = 0; i < n; i++)
        {
            double x = ((double)px[i] - cx) * scale;
            double y = ((double)py[i] - cy) * scale;
            b[i] = 10000.0;
            a[i * 5] = -x * x;
            a[i * 5 + 1] = -y * y;
            a[i * 5 + 2] = -x * y;
            a[i * 5 + 3] = x;
            a[i * 5 + 4] = y;
        }
        var gfp = new double[5];
        if (!SvdSolve(a, n, 5, b, gfp))
            return false;
        if (!Solve2(2.0 * gfp[0], gfp[2], gfp[2], 2.0 * gfp[1], gfp[3], gfp[4], out double rx, out double ry))
            return false;
        a = new double[n * 3];
        for (int i = 0; i < n; i++)
        {
            double x = ((double)px[i] - cx) * scale;
            double y = ((double)py[i] - cy) * scale;
            b[i] = 1.0;
            a[i * 3] = (x - rx) * (x - rx);
            a[i * 3 + 1] = (y - ry) * (y - ry);
            a[i * 3 + 2] = (x - rx) * (y - ry);
        }
        gfp = new double[3];
        if (!SvdSolve(a, n, 3, b, gfp))
            return false;
        double rp4 = -0.5 * Math.Atan2(gfp[2], gfp[1] - gfp[0]);
        double t = Math.Abs(gfp[2]) > 1e-8 ? gfp[2] / Math.Sin(-2.0 * rp4) : gfp[1] - gfp[0];
        double rp2 = Math.Abs(gfp[0] + gfp[1] - t);
        if (rp2 > 1e-8)
            rp2 = Math.Sqrt(2.0 / rp2);
        double rp3 = Math.Abs(gfp[0] + gfp[1] + t);
        if (rp3 > 1e-8)
            rp3 = Math.Sqrt(2.0 / rp3);
        col = (float)(rx / scale) + cx;
        row = (float)(ry / scale) + cy;
        width = (float)(rp2 * 2.0 / scale);
        height = (float)(rp3 * 2.0 / scale);
        angle = 0;
        if (width > height)
        {
            double tmp = width;
            width = height;
            height = tmp;
            angle = 90.0 + rp4 * 180.0 / Math.PI;
        }
        if (angle < -180.0)
            angle += 360.0;
        if (angle > 360.0)
            angle -= 360.0;
        return width > 0.0 && height > 0.0;
    }

    static double[] EllipseError(double[] cols, double[] rows, double col, double row, double width, double height, double angle)
    {
        double major = Math.Max(width / 2.0, 1e-6);
        double minor = Math.Max(height / 2.0, 1e-6);
        double radians = angle * Math.PI / 180.0;
        double cosine = Math.Cos(radians);
        double sine = Math.Sin(radians);
        var err = new double[cols.Length];
        for (int i = 0; i < cols.Length; i++)
        {
            double dx = cols[i] - col;
            double dy = rows[i] - row;
            double along = dx * cosine + dy * sine;
            double across = -dx * sine + dy * cosine;
            double radius = Math.Sqrt(along * along + across * across);
            double span = Math.Sqrt(minor * along * minor * along + major * across * major * across);
            double on = Math.Min(major, minor);
            if (span > 1e-9)
                on = major * minor * radius / span;
            err[i] = Math.Abs(radius - on);
        }
        return err;
    }

    static void FitRectangleManaged(double[] cols, double[] rows, out double row, out double col, out double phi, out double length1, out double length2)
    {
        int n = cols.Length;
        RectFromPoints(cols, rows, out row, out col, out phi, out length1, out length2);
        if (n < 8)
            return;
        double[] err = RectError(cols, rows, row, col, phi, length1, length2);
        double maxErr = 0;
        for (int i = 0; i < n; i++)
            if (err[i] > maxErr) maxErr = err[i];
        if (maxErr <= 1.0)
            return;
        var rng = new ContourRng();
        rng.Seed0();
        double bestRow = row, bestCol = col, bestPhi = phi, bestL1 = length1, bestL2 = length2;
        double[] bestErr = (double[])err.Clone();
        double bestScore = MedianCopy(err);
        double bestTotal = 0;
        for (int i = 0; i < n; i++)
            bestTotal += err[i];
        for (int turn = 0; turn < 48; turn++)
        {
            int[] index = rng.Choice(n, 8);
            var tc = new double[8];
            var tr = new double[8];
            for (int k = 0; k < 8; k++)
            {
                tc[k] = cols[index[k]];
                tr[k] = rows[index[k]];
            }
            RectFromPoints(tc, tr, out double trow, out double tcol, out double tphi, out double tl1, out double tl2);
            if (tl1 < 1.0 || tl2 < 1.0)
                continue;
            double[] trial = RectError(cols, rows, trow, tcol, tphi, tl1, tl2);
            double score = MedianCopy(trial);
            double total = 0;
            for (int k = 0; k < n; k++)
                total += trial[k];
            if (score < bestScore - 1e-9 || (Math.Abs(score - bestScore) <= 1e-9 && total < bestTotal - 1e-6))
            {
                bestRow = trow;
                bestCol = tcol;
                bestPhi = tphi;
                bestL1 = tl1;
                bestL2 = tl2;
                bestErr = trial;
                bestScore = score;
                bestTotal = total;
            }
        }
        double limit = bestScore > 0.4 ? 2.5 * bestScore : 1.0;
        int keep = 0;
        bool all = true;
        for (int i = 0; i < n; i++)
        {
            if (bestErr[i] <= limit + 1e-9) keep++;
            else all = false;
        }
        if (keep >= 3 && !all)
        {
            var kc = new double[keep];
            var kr = new double[keep];
            int w = 0;
            for (int i = 0; i < n; i++)
            {
                if (bestErr[i] <= limit + 1e-9)
                {
                    kc[w] = cols[i];
                    kr[w] = rows[i];
                    w++;
                }
            }
            RectFromPoints(kc, kr, out row, out col, out phi, out length1, out length2);
        }
        else
        {
            row = bestRow;
            col = bestCol;
            phi = bestPhi;
            length1 = bestL1;
            length2 = bestL2;
        }
    }

    static void RectFromPoints(double[] cols, double[] rows, out double row, out double col, out double phi, out double half1, out double half2)
    {
        MinAreaRect(cols, rows, out double cx, out double cy, out double width, out double height, out double angle);
        if (width >= height)
        {
            phi = angle * Math.PI / 180.0;
            half1 = width / 2.0;
            half2 = height / 2.0;
        }
        else
        {
            phi = (angle + 90.0) * Math.PI / 180.0;
            half1 = height / 2.0;
            half2 = width / 2.0;
        }
        row = cy;
        col = cx;
    }

    static double[] RectError(double[] cols, double[] rows, double row, double col, double phi, double half1, double half2)
    {
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        var err = new double[cols.Length];
        for (int i = 0; i < cols.Length; i++)
        {
            double dx = cols[i] - col;
            double dy = rows[i] - row;
            double along = dx * cosine + dy * sine;
            double across = -dx * sine + dy * cosine;
            double outsideAlong = Math.Abs(along) - Math.Max(half1, 0.0);
            double outsideAcross = Math.Abs(across) - Math.Max(half2, 0.0);
            double outside = Math.Sqrt(Math.Max(outsideAlong, 0.0) * Math.Max(outsideAlong, 0.0) + Math.Max(outsideAcross, 0.0) * Math.Max(outsideAcross, 0.0));
            double inside = Math.Min(Math.Max(outsideAlong, outsideAcross), 0.0);
            err[i] = Math.Abs(outside + inside);
        }
        return err;
    }

    static void MinAreaRect(double[] cols, double[] rows, out double cx, out double cy, out double width, out double height, out double angle)
    {
        int count = cols.Length;
        var fc = new float[count];
        var fr = new float[count];
        for (int i = 0; i < count; i++)
        {
            fc[i] = (float)cols[i];
            fr[i] = (float)rows[i];
        }
        FloatHull(fc, fr, out float[] hc, out float[] hr);
        int n = hc.Length;
        double ang = -Math.PI / 2.0;
        cx = n > 0 ? hc[0] : 0;
        cy = n > 0 ? hr[0] : 0;
        width = 0;
        height = 0;
        if (n >= 3)
        {
            double area2 = 0;
            for (int i = 0; i < n; i++)
            {
                int j = i + 1 == n ? 0 : i + 1;
                area2 += (double)hc[i] * hr[j] - (double)hc[j] * hr[i];
            }
            if (area2 < 0)
            {
                Array.Reverse(hc);
                Array.Reverse(hr);
            }
            Calipers(hc, hr, out float[] box);
            cx = box[0] + (box[2] + box[4]) * 0.5f;
            cy = box[1] + (box[3] + box[5]) * 0.5f;
            width = (float)Math.Sqrt((double)box[4] * box[4] + (double)box[5] * box[5]);
            height = (float)Math.Sqrt((double)box[2] * box[2] + (double)box[3] * box[3]);
            if (box[2] == 0f && box[3] > 0f)
            {
                double tmp = width;
                width = height;
                height = tmp;
            }
            else
                ang = -Math.Atan2(box[2], box[3]);
        }
        else if (n == 2)
        {
            double dx = (double)hc[0] - hc[1];
            double dy = (double)hr[0] - hr[1];
            cx = (hc[0] + hc[1]) * 0.5f;
            cy = (hr[0] + hr[1]) * 0.5f;
            width = 0;
            height = (float)Math.Sqrt(dx * dx + dy * dy);
            if (dx == 0)
            {
                double tmp = width;
                width = height;
                height = tmp;
            }
            else if (dy < 0)
            {
                ang = Math.Atan2(dy, dx);
                double tmp = width;
                width = height;
                height = tmp;
            }
            else if (dy > 0)
                ang = -Math.Atan2(dx, dy);
        }
        angle = (float)(ang * 180.0 / Math.PI);
    }

    static void FloatHull(float[] cols, float[] rows, out float[] hullC, out float[] hullR)
    {
        int count = cols.Length;
        if (count <= 1)
        {
            hullC = (float[])cols.Clone();
            hullR = (float[])rows.Clone();
            return;
        }
        var order = Enumerable.Range(0, count).ToArray();
        Array.Sort(order, (left, right) =>
        {
            if (cols[left] != cols[right])
                return cols[left] < cols[right] ? -1 : 1;
            if (rows[left] != rows[right])
                return rows[left] < rows[right] ? -1 : 1;
            return 0;
        });
        var stack = new int[count * 2 + 1];
        int top = 0;
        for (int index = 0; index < count; index++)
        {
            int id = order[index];
            if (index > 0 && cols[id] == cols[order[index - 1]] && rows[id] == rows[order[index - 1]])
                continue;
            while (top >= 2)
            {
                double cross = ((double)cols[stack[top - 1]] - cols[stack[top - 2]]) * ((double)rows[id] - rows[stack[top - 2]])
                    - ((double)rows[stack[top - 1]] - rows[stack[top - 2]]) * ((double)cols[id] - cols[stack[top - 2]]);
                if (cross > 0)
                    break;
                top--;
            }
            stack[top++] = id;
        }
        int lower = top + 1;
        for (int index = count - 2; index >= 0; index--)
        {
            int id = order[index];
            if (cols[id] == cols[order[index + 1]] && rows[id] == rows[order[index + 1]])
                continue;
            while (top >= lower)
            {
                double cross = ((double)cols[stack[top - 1]] - cols[stack[top - 2]]) * ((double)rows[id] - rows[stack[top - 2]])
                    - ((double)rows[stack[top - 1]] - rows[stack[top - 2]]) * ((double)cols[id] - cols[stack[top - 2]]);
                if (cross > 0)
                    break;
                top--;
            }
            stack[top++] = id;
        }
        if (top > 1)
            top--;
        hullC = new float[top];
        hullR = new float[top];
        for (int i = 0; i < top; i++)
        {
            hullC[i] = cols[stack[i]];
            hullR[i] = rows[stack[i]];
        }
    }

    static void Calipers(float[] hx, float[] hy, out float[] out6)
    {
        int n = hx.Length;
        float minArea = 3.402823466e+38f;
        var inv = new float[n];
        var vx = new float[n];
        var vy = new float[n];
        int left = 0, bottom = 0, right = 0, top = 0;
        float leftX = hx[0], rightX = hx[0], topY = hy[0], bottomY = hy[0];
        for (int i = 0; i < n; i++)
        {
            int next = i + 1 < n ? i + 1 : 0;
            if (hx[i] < leftX) { leftX = hx[i]; left = i; }
            if (hx[i] > rightX) { rightX = hx[i]; right = i; }
            if (hy[i] > topY) { topY = hy[i]; top = i; }
            if (hy[i] < bottomY) { bottomY = hy[i]; bottom = i; }
            double dx = (double)hx[next] - hx[i];
            double dy = (double)hy[next] - hy[i];
            vx[i] = (float)dx;
            vy[i] = (float)dy;
            inv[i] = (float)(1.0 / Math.Sqrt(dx * dx + dy * dy));
        }
        int[] seq = { bottom, right, top, left };
        float baseA = 1f, baseB = 0f;
        int bufLeft = 0, bufBottom = 0;
        float bufA = 0, bufB = 0, bufW = 0, bufH = 0;
        var rotX = new float[4];
        var rotY = new float[4];
        for (int k = 0; k < n; k++)
        {
            rotX[0] = vx[seq[0]];
            rotY[0] = vy[seq[0]];
            rotX[1] = vy[seq[1]];
            rotY[1] = -vx[seq[1]];
            rotX[2] = -vx[seq[2]];
            rotY[2] = -vy[seq[2]];
            rotX[3] = -vy[seq[3]];
            rotY[3] = vx[seq[3]];
            int main = 0;
            for (int i = 1; i < 4; i++)
            {
                float tx = rotY[i];
                float ty = -rotX[i];
                if (tx * rotX[main] + ty * rotY[main] < 0f)
                    main = i;
            }
            int pindex = seq[main];
            float leadX = vx[pindex] * inv[pindex];
            float leadY = vy[pindex] * inv[pindex];
            if (main == 0) { baseA = leadX; baseB = leadY; }
            else if (main == 1) { baseA = leadY; baseB = -leadX; }
            else if (main == 2) { baseA = -leadX; baseB = -leadY; }
            else { baseA = -leadY; baseB = leadX; }
            seq[main] = seq[main] + 1 == n ? 0 : seq[main] + 1;
            float width = (hx[seq[1]] - hx[seq[3]]) * baseA + (hy[seq[1]] - hy[seq[3]]) * baseB;
            float height = -(hx[seq[2]] - hx[seq[0]]) * baseB + (hy[seq[2]] - hy[seq[0]]) * baseA;
            float area = width * height;
            if (area <= minArea)
            {
                minArea = area;
                bufLeft = seq[3];
                bufA = baseA;
                bufW = width;
                bufB = baseB;
                bufH = height;
                bufBottom = seq[0];
            }
        }
        float a1 = bufA, b1 = bufB, a2 = -bufB, b2 = bufA;
        float c1 = a1 * hx[bufLeft] + hy[bufLeft] * b1;
        float c2 = a2 * hx[bufBottom] + hy[bufBottom] * b2;
        float idet = 1f / (a1 * b2 - a2 * b1);
        out6 = new float[6];
        out6[0] = (c1 * b2 - c2 * b1) * idet;
        out6[1] = (a1 * c2 - a2 * c1) * idet;
        out6[2] = a1 * bufW;
        out6[3] = b1 * bufW;
        out6[4] = a2 * bufH;
        out6[5] = b2 * bufH;
    }

    static double MedianCopy(double[] values)
    {
        var copy = (double[])values.Clone();
        Array.Sort(copy);
        int n = copy.Length;
        return n % 2 == 1 ? copy[n / 2] : 0.5 * (copy[n / 2 - 1] + copy[n / 2]);
    }

    static bool Solve2(double a00, double a01, double a10, double a11, double b0, double b1, out double x0, out double x1)
    {
        var x = new double[2];
        bool ok = SvdSolve(new[] { a00, a01, a10, a11 }, 2, 2, new[] { b0, b1 }, x);
        x0 = x[0];
        x1 = x[1];
        return ok;
    }

    static bool SvdSolve(double[] a, int rows, int cols, double[] b, double[] x)
    {
        if (!JacobiSvd(a, rows, cols, out double[] u, out double[] w, out double[] vt))
            return false;
        var ub = new double[cols];
        for (int j = 0; j < cols; j++)
        {
            double acc = 0;
            for (int i = 0; i < rows; i++)
                acc += u[i * cols + j] * b[i];
            ub[j] = w[j] > 1e-12 * (w[0] > 0 ? w[0] : 1.0) ? acc / w[j] : 0.0;
        }
        for (int i = 0; i < cols; i++)
        {
            double acc = 0;
            for (int j = 0; j < cols; j++)
                acc += vt[j * cols + i] * ub[j];
            x[i] = acc;
        }
        return true;
    }

    static bool JacobiSvd(double[] src, int rows, int cols, out double[] u, out double[] w, out double[] vt)
    {
        u = Array.Empty<double>();
        w = Array.Empty<double>();
        vt = Array.Empty<double>();
        if (cols > 8 || rows < cols)
            return false;
        var a = (double[])src.Clone();
        var v = new double[cols * cols];
        for (int i = 0; i < cols; i++)
            v[i * cols + i] = 1;
        for (int iter = 0; iter < 80; iter++)
        {
            bool changed = false;
            for (int p = 0; p < cols - 1; p++)
            {
                for (int q = p + 1; q < cols; q++)
                {
                    double app = 0, aqq = 0, apq = 0;
                    for (int i = 0; i < rows; i++)
                    {
                        double ap = a[i * cols + p];
                        double aq = a[i * cols + q];
                        app += ap * ap;
                        aqq += aq * aq;
                        apq += ap * aq;
                    }
                    if (Math.Abs(apq) <= 1e-15 * Math.Sqrt(app * aqq + 1e-30))
                        continue;
                    changed = true;
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0 ? 1.0 : -1.0) / (Math.Abs(tau) + Math.Sqrt(1.0 + tau * tau));
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    double s = t * c;
                    for (int i = 0; i < rows; i++)
                    {
                        double ap = a[i * cols + p];
                        double aq = a[i * cols + q];
                        a[i * cols + p] = c * ap - s * aq;
                        a[i * cols + q] = s * ap + c * aq;
                    }
                    for (int i = 0; i < cols; i++)
                    {
                        double vp = v[i * cols + p];
                        double vq = v[i * cols + q];
                        v[i * cols + p] = c * vp - s * vq;
                        v[i * cols + q] = s * vp + c * vq;
                    }
                }
            }
            if (!changed)
                break;
        }
        var norms = new double[cols];
        var order = new int[cols];
        for (int p = 0; p < cols; p++)
        {
            double acc = 0;
            for (int i = 0; i < rows; i++)
                acc += a[i * cols + p] * a[i * cols + p];
            norms[p] = Math.Sqrt(acc);
            order[p] = p;
        }
        for (int p = 0; p < cols; p++)
        {
            for (int q = p + 1; q < cols; q++)
            {
                if (norms[order[q]] > norms[order[p]])
                {
                    int tmp = order[p];
                    order[p] = order[q];
                    order[q] = tmp;
                }
            }
        }
        u = new double[rows * cols];
        w = new double[cols];
        vt = new double[cols * cols];
        for (int p = 0; p < cols; p++)
        {
            w[p] = norms[order[p]];
            for (int i = 0; i < rows; i++)
                u[i * cols + p] = w[p] > 1e-300 ? a[i * cols + order[p]] / w[p] : 0;
            for (int q = 0; q < cols; q++)
                vt[p * cols + q] = v[q * cols + order[p]];
        }
        return true;
    }

    sealed class ContourRng
    {
        ulong stateHi, stateLo, incHi, incLo;
        bool hasU32;
        uint saved;

        public void Seed0()
        {
            ulong[] seed = SeedSeq0();
            stateHi = 0;
            stateLo = 0;
            incHi = (seed[2] << 1) | (seed[3] >> 63);
            incLo = (seed[3] << 1) | 1u;
            hasU32 = false;
            Step();
            Add(ref stateHi, ref stateLo, seed[0], seed[1]);
            Step();
        }

        public int[] Choice(int pop, int size)
        {
            var idx = new int[size];
            ulong setSize = (ulong)(1.2 * size);
            ulong mask = GenMask(setSize);
            setSize = 1 + mask;
            var hash = new ulong[setSize];
            Array.Fill(hash, ulong.MaxValue);
            for (int j = pop - size; j < pop; j++)
            {
                ulong val = Bounded((ulong)j);
                ulong loc = val & mask;
                while (hash[loc] != ulong.MaxValue && hash[loc] != val)
                    loc = (loc + 1) & mask;
                if (hash[loc] == ulong.MaxValue)
                {
                    hash[loc] = val;
                    idx[j - pop + size] = (int)val;
                }
                else
                {
                    loc = (ulong)j & mask;
                    while (hash[loc] != ulong.MaxValue)
                        loc = (loc + 1) & mask;
                    hash[loc] = (ulong)j;
                    idx[j - pop + size] = j;
                }
            }
            for (int i = size - 1; i >= 1; i--)
            {
                int k = (int)Bounded((ulong)i);
                (idx[k], idx[i]) = (idx[i], idx[k]);
            }
            return idx;
        }

        ulong Bounded(ulong inclusive)
        {
            if (inclusive == 0)
                return 0;
            uint excl = (uint)inclusive + 1u;
            ulong product = (ulong)Next32() * excl;
            uint leftover = (uint)product;
            if (leftover < excl)
            {
                uint threshold = (0xffffffffu - (uint)inclusive) % excl;
                while (leftover < threshold)
                {
                    product = (ulong)Next32() * excl;
                    leftover = (uint)product;
                }
            }
            return product >> 32;
        }

        uint Next32()
        {
            if (hasU32)
            {
                hasU32 = false;
                return saved;
            }
            ulong next = Next64();
            hasU32 = true;
            saved = (uint)(next >> 32);
            return (uint)next;
        }

        ulong Next64()
        {
            Step();
            return RotR(stateHi ^ stateLo, (int)(stateHi >> 58));
        }

        void Step()
        {
            Mul64(stateLo, 4865540595714422341UL, out ulong hi, out ulong lo);
            hi += stateHi * 4865540595714422341UL + stateLo * 2549297995355413924UL;
            Add(ref hi, ref lo, incHi, incLo);
            stateHi = hi;
            stateLo = lo;
        }

        static ulong[] SeedSeq0()
        {
            var pool = new uint[4];
            uint hashConst = 0x43b0d7e5u;
            uint hashB = 0x8b51f9ddu;
            for (int i = 0; i < 4; i++)
                pool[i] = HashMix(0, ref hashConst);
            for (int src = 0; src < 4; src++)
            {
                for (int dst = 0; dst < 4; dst++)
                {
                    if (src != dst)
                        pool[dst] = Mix32(pool[dst], HashMix(pool[src], ref hashConst));
                }
            }
            var state = new uint[8];
            for (int i = 0; i < 8; i++)
            {
                uint data = pool[i % 4];
                data ^= hashB;
                hashB *= 0x58f38dedu;
                data *= hashB;
                data ^= data >> 16;
                state[i] = data;
            }
            var out4 = new ulong[4];
            for (int i = 0; i < 4; i++)
                out4[i] = state[i * 2] | ((ulong)state[i * 2 + 1] << 32);
            return out4;
        }

        static uint HashMix(uint value, ref uint hashConst)
        {
            value ^= hashConst;
            hashConst *= 0x931e8875u;
            value *= hashConst;
            value ^= value >> 16;
            return value;
        }

        static uint Mix32(uint x, uint y)
        {
            uint result = 0xca01f9ddu * x - 0x4973f715u * y;
            result ^= result >> 16;
            return result;
        }

        static ulong GenMask(ulong size)
        {
            ulong mask = size;
            mask |= mask >> 1;
            mask |= mask >> 2;
            mask |= mask >> 4;
            mask |= mask >> 8;
            mask |= mask >> 16;
            mask |= mask >> 32;
            return mask;
        }

        static void Mul64(ulong a, ulong b, out ulong hi, out ulong lo)
        {
            ulong a0 = (uint)a, a1 = a >> 32, b0 = (uint)b, b1 = b >> 32;
            ulong p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0, p3 = a1 * b1;
            ulong mid = (p0 >> 32) + (uint)p1 + (uint)p2;
            lo = (p0 & 0xffffffffUL) | (mid << 32);
            hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
        }

        static void Add(ref ulong hi, ref ulong lo, ulong bhi, ulong blo)
        {
            ulong sum = lo + blo;
            ulong carry = sum < lo ? 1UL : 0UL;
            lo = sum;
            hi = hi + bhi + carry;
        }

        static ulong RotR(ulong value, int rot)
        {
            rot &= 63;
            return rot == 0 ? value : (value >> rot) | (value << (64 - rot));
        }
    }
}
