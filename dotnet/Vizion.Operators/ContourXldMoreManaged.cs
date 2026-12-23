namespace Vizion;

public static partial class Operators
{
    static int MoreBankers(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            return 0;
        double bas = Math.Floor(value);
        double frac = value - bas;
        int whole = (int)bas;
        if (frac > 0.5)
            return whole + 1;
        if (frac < 0.5)
            return whole;
        return (whole & 1) != 0 ? whole + 1 : whole;
    }

    static int MoreReflect101(int position, int length)
    {
        if ((uint)position < (uint)length)
            return position;
        if (length <= 1)
            return 0;
        int period = length * 2 - 2;
        position %= period;
        if (position < 0)
            position += period;
        if (position >= length)
            position = period - position;
        return position;
    }

    static int MoreReplicate(int position, int length)
    {
        if (position < 0)
            return 0;
        if (position >= length)
            return length - 1;
        return position;
    }

    static ushort MoreSatU16(uint value) => value > 65535u ? (ushort)65535 : (ushort)value;

    static ushort[] MoreGaussKernel(int n, double sigma)
    {
        var fixedKernel = new ushort[n];
        if (n == 1)
        {
            fixedKernel[0] = 256;
            return fixedKernel;
        }
        double scale2 = -0.125 / (sigma * sigma);
        int n2 = (n - 1) / 2;
        var values = new double[n2];
        double sum = 0;
        for (int i = 0; i < n2; i++)
        {
            int x = 1 - n + i * 2;
            values[i] = Math.Exp(scale2 * x * x);
            sum += values[i];
        }
        sum = sum * 2.0 + 1.0;
        double mul = 1.0 / sum;
        var kernel = new double[n];
        for (int i = 0; i < n2; i++)
        {
            kernel[i] = values[i] * mul;
            kernel[n - 1 - i] = kernel[i];
        }
        kernel[n2] = mul;
        double err = 0;
        int half = 0;
        for (int i = 0; i < n2; i++)
        {
            double adj = kernel[i] * 256.0 + err;
            int v = MoreBankers(adj);
            err = adj - v;
            fixedKernel[i] = (ushort)v;
            fixedKernel[n - 1 - i] = (ushort)v;
            half += v;
        }
        fixedKernel[n2] = (ushort)(256 - 2 * half);
        return fixedKernel;
    }

    static byte[] MoreGaussBlur(byte[] src, int width, int height, double sigma)
    {
        int kxlen = MoreBankers(sigma * 6.0) | 1;
        if (kxlen < 3)
            kxlen = 3;
        if (kxlen > 31)
            kxlen = 31;
        int kylen = kxlen;
        if (height == 1)
            kylen = 1;
        if (width == 1)
            kxlen = 1;
        ushort[] kx = MoreGaussKernel(kxlen, sigma);
        ushort[] ky = MoreGaussKernel(kylen, sigma);
        var mid = new ushort[width * height];
        int ax = kxlen / 2;
        int ay = kylen / 2;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                ushort acc = 0;
                for (int k = 0; k < kxlen; k++)
                {
                    int xx = MoreReflect101(col + k - ax, width);
                    uint prod = (uint)kx[k] * src[row * width + xx];
                    acc = MoreSatU16((uint)acc + MoreSatU16(prod));
                }
                mid[row * width + col] = acc;
            }
        }
        var dst = new byte[width * height];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                uint acc = 0;
                for (int k = 0; k < kylen; k++)
                {
                    int yy = MoreReflect101(row + k - ay, height);
                    uint prod = (uint)ky[k] * mid[yy * width + col];
                    acc = acc > uint.MaxValue - prod ? uint.MaxValue : acc + prod;
                }
                uint rounded = (acc + 32768u) >> 16;
                dst[row * width + col] = rounded > 255u ? (byte)255 : (byte)rounded;
            }
        }
        return dst;
    }

    static byte MoreDirection(float dy, float dx)
    {
        double angle = Math.Atan2(dy, dx);
        int rounded = MoreBankers((angle + Math.PI) / (2.0 * Math.PI) * 255.0);
        if (rounded < 0)
            return 0;
        if (rounded > 255)
            return 255;
        return (byte)rounded;
    }

    static byte MoreClip(float value)
    {
        if (value < 0f)
            return 0;
        if (value > 255f)
            return 255;
        return (byte)value;
    }

    static float MoreSample(float[] image, int width, int height, float col, float row)
    {
        int x0 = (int)MathF.Floor(col);
        int y0 = (int)MathF.Floor(row);
        float ax = col - x0;
        float ay = row - y0;
        int x1 = MoreReplicate(x0 + 1, width);
        int y1 = MoreReplicate(y0 + 1, height);
        x0 = MoreReplicate(x0, width);
        y0 = MoreReplicate(y0, height);
        float v00 = image[y0 * width + x0];
        float v01 = image[y0 * width + x1];
        float v10 = image[y1 * width + x0];
        float v11 = image[y1 * width + x1];
        return (v00 * (1f - ax) + v01 * ax) * (1f - ay) + (v10 * (1f - ax) + v11 * ax) * ay;
    }

    static byte[] MoreKeepSeeded(byte[] allowed, byte[] seed, int width, int height)
    {
        int count = width * height;
        var output = new byte[count];
        bool any = false;
        for (int i = 0; i < count; i++)
        {
            if (seed[i] != 0)
            {
                any = true;
                break;
            }
        }
        if (!any)
            return output;
        var labels = new int[count];
        int labelsN = CclBolelli8(allowed, width, height, labels);
        var keep = new byte[labelsN + 1];
        for (int i = 0; i < count; i++)
        {
            if (seed[i] != 0 && labels[i] > 0)
                keep[labels[i]] = 1;
        }
        for (int i = 0; i < count; i++)
            output[i] = labels[i] > 0 && keep[labels[i]] != 0 ? (byte)255 : (byte)0;
        return output;
    }

    static byte[] MoreCanny(byte[] src, int width, int height, double low, double high)
    {
        int count = width * height;
        var dx = new short[count];
        var dy = new short[count];
        var mag = new int[count];
        int lowI = (int)Math.Floor(low);
        int highI = (int)Math.Floor(high);
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int xm = MoreReplicate(col - 1, width);
                int xp = MoreReplicate(col + 1, width);
                int ym = MoreReplicate(row - 1, height);
                int yp = MoreReplicate(row + 1, height);
                int p00 = src[ym * width + xm];
                int p01 = src[ym * width + col];
                int p02 = src[ym * width + xp];
                int p10 = src[row * width + xm];
                int p12 = src[row * width + xp];
                int p20 = src[yp * width + xm];
                int p21 = src[yp * width + col];
                int p22 = src[yp * width + xp];
                int at = row * width + col;
                dx[at] = (short)(-p00 - 2 * p10 - p20 + p02 + 2 * p12 + p22);
                dy[at] = (short)(-p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22);
                mag[at] = Math.Abs(dx[at]) + Math.Abs(dy[at]);
            }
        }
        int mapW = width + 2;
        var map = new byte[mapW * (height + 2)];
        Array.Fill(map, (byte)1);
        var stack = new int[count];
        int top = 0;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                int m = mag[at];
                if (m <= lowI)
                    continue;
                int xs = dx[at];
                int ys = dy[at];
                int ax = Math.Abs(xs);
                int ay = Math.Abs(ys) << 15;
                int tg22 = ax * 13573;
                bool ok;
                if (ay < tg22)
                {
                    int left = col > 0 ? mag[at - 1] : 0;
                    int right = col + 1 < width ? mag[at + 1] : 0;
                    ok = m > left && m >= right;
                }
                else
                {
                    int tg67 = tg22 + (ax << 16);
                    if (ay > tg67)
                    {
                        int up = row > 0 ? mag[at - width] : 0;
                        int down = row + 1 < height ? mag[at + width] : 0;
                        ok = m > up && m >= down;
                    }
                    else
                    {
                        int s = (xs ^ ys) < 0 ? -1 : 1;
                        int up = 0;
                        int down = 0;
                        int uc = col - s;
                        int dc = col + s;
                        if (row > 0 && uc >= 0 && uc < width)
                            up = mag[at - width - s];
                        if (row + 1 < height && dc >= 0 && dc < width)
                            down = mag[at + width + s];
                        ok = m > up && m > down;
                    }
                }
                if (!ok)
                    continue;
                int slot = (row + 1) * mapW + col + 1;
                if (m > highI)
                {
                    map[slot] = 2;
                    stack[top++] = at;
                }
                else
                    map[slot] = 0;
            }
        }
        while (top > 0)
        {
            int at = stack[--top];
            int y = at / width;
            int x = at - y * width;
            for (int oy = -1; oy <= 1; oy++)
            {
                for (int ox = -1; ox <= 1; ox++)
                {
                    int yy = y + oy;
                    int xx = x + ox;
                    if ((oy == 0 && ox == 0) || yy < 0 || yy >= height || xx < 0 || xx >= width)
                        continue;
                    int slot = (yy + 1) * mapW + xx + 1;
                    if (map[slot] == 0)
                    {
                        map[slot] = 2;
                        stack[top++] = yy * width + xx;
                    }
                }
            }
        }
        var edges = new byte[count];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
                edges[row * width + col] = map[(row + 1) * mapW + col + 1] == 2 ? (byte)255 : (byte)0;
        }
        return edges;
    }

    static void EdgesImageManaged(byte[] gray, byte[]? domain, int width, int height, int filter, double alpha, int nms, double low, double high, byte[] amp, byte[] dir)
    {
        byte[] smooth = MoreGaussBlur(gray, width, height, alpha);
        SobelKernels(3, 1, 0, out float[] kx, out float[] ky);
        float[] dx = SepSobel(smooth, width, height, kx, ky);
        SobelKernels(3, 0, 1, out kx, out ky);
        float[] dy = SepSobel(smooth, width, height, kx, ky);
        int count = width * height;
        var mag = new float[count];
        for (int i = 0; i < count; i++)
            mag[i] = MathF.Sqrt(dx[i] * dx[i] + dy[i] * dy[i]);
        byte[] edges;
        if (filter == 0)
            edges = MoreCanny(smooth, width, height, low, high);
        else if (nms == 0)
        {
            edges = new byte[count];
            Array.Fill(edges, (byte)255);
        }
        else
        {
            var ridge = new byte[count];
            var seed = new byte[count];
            for (int row = 0; row < height; row++)
            {
                for (int col = 0; col < width; col++)
                {
                    int at = row * width + col;
                    float angle = MathF.Atan2(dy[at], dx[at]);
                    float ahead = MoreSample(mag, width, height, col + MathF.Cos(angle), row + MathF.Sin(angle));
                    float behind = MoreSample(mag, width, height, col - MathF.Cos(angle), row - MathF.Sin(angle));
                    bool on = mag[at] >= ahead && mag[at] >= behind && mag[at] >= (float)low;
                    ridge[at] = on ? (byte)255 : (byte)0;
                    seed[at] = on && mag[at] >= (float)high ? (byte)255 : (byte)0;
                }
            }
            edges = MoreKeepSeeded(ridge, seed, width, height);
        }
        for (int i = 0; i < count; i++)
        {
            bool on = edges[i] != 0 && (domain == null || domain[i] != 0);
            if (on)
            {
                amp[i] = MoreClip(mag[i]);
                dir[i] = MoreDirection(dy[i], dx[i]);
            }
        }
    }

    static byte[] CloseEdgesManaged(byte[] edges, byte[] gray, byte[]? domain, int width, int height, double minAmplitude)
    {
        SobelKernels(3, 1, 0, out float[] kx, out float[] ky);
        float[] dx = SepSobel(gray, width, height, kx, ky);
        SobelKernels(3, 0, 1, out kx, out ky);
        float[] dy = SepSobel(gray, width, height, kx, ky);
        int count = width * height;
        var allowed = new byte[count];
        var seed = new byte[count];
        for (int i = 0; i < count; i++)
        {
            float mag = MathF.Sqrt(dx[i] * dx[i] + dy[i] * dy[i]);
            bool ok = mag >= (float)minAmplitude && (domain == null || domain[i] != 0);
            allowed[i] = ok ? (byte)255 : (byte)0;
            seed[i] = edges[i] != 0 && ok ? (byte)255 : (byte)0;
        }
        return MoreKeepSeeded(allowed, seed, width, height);
    }

    static int MoreSign(double value) => (value > 0 ? 1 : 0) - (value < 0 ? 1 : 0);

    static int MoreSklansky(float[] cols, float[] rows, int[] order, int start, int end, int[] stack, int stackAt, int nsign, int sign2)
    {
        int incr = end > start ? 1 : -1;
        int pprev = start;
        int pcur = pprev + incr;
        int pnext = pcur + incr;
        int stacksize = 3;
        if (start == end || (cols[order[start]] == cols[order[end]] && rows[order[start]] == rows[order[end]]))
        {
            stack[stackAt] = start;
            return 1;
        }
        stack[stackAt] = pprev;
        stack[stackAt + 1] = pcur;
        stack[stackAt + 2] = pnext;
        end += incr;
        while (pnext != end)
        {
            float cury = rows[order[pcur]];
            float by = rows[order[pnext]] - cury;
            if (MoreSign(by) != nsign)
            {
                float ax = cols[order[pcur]] - cols[order[pprev]];
                float ay = cury - rows[order[pprev]];
                float bx = cols[order[pnext]] - cols[order[pcur]];
                double na = Math.Sqrt((double)ax * ax + (double)ay * ay);
                double nb = Math.Sqrt((double)bx * bx + (double)by * by);
                if (na != 0)
                {
                    ax = (float)(ax * (1.0 / na));
                    ay = (float)(ay * (1.0 / na));
                }
                else
                {
                    ax = 0;
                    ay = 0;
                }
                if (nb != 0)
                {
                    bx = (float)(bx * (1.0 / nb));
                    by = (float)(by * (1.0 / nb));
                }
                else
                {
                    bx = 0;
                    by = 0;
                }
                double convexity = (double)ay * bx - (double)ax * by;
                if (MoreSign(convexity) == sign2 && (ax != 0f || ay != 0f))
                {
                    pprev = pcur;
                    pcur = pnext;
                    pnext += incr;
                    stack[stackAt + stacksize] = pnext;
                    stacksize++;
                }
                else if (pprev == start)
                {
                    pcur = pnext;
                    stack[stackAt + 1] = pcur;
                    pnext += incr;
                    stack[stackAt + 2] = pnext;
                }
                else
                {
                    stack[stackAt + stacksize - 2] = pnext;
                    pcur = pprev;
                    pprev = stack[stackAt + stacksize - 4];
                    stacksize--;
                }
            }
            else
            {
                pnext += incr;
                stack[stackAt + stacksize - 1] = pnext;
            }
        }
        return stacksize - 1;
    }

    static EdgePoint[] RegionConvexManaged(byte[] mask, int width, int height)
    {
        var cols = new List<float>();
        var rows = new List<float>();
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] == 0)
                    continue;
                cols.Add(col);
                rows.Add(row);
            }
        }
        int count = cols.Count;
        if (count < 3)
            return Array.Empty<EdgePoint>();
        float[] fc = cols.ToArray();
        float[] fr = rows.ToArray();
        int[] order = Enumerable.Range(0, count).ToArray();
        Array.Sort(order, (left, right) =>
        {
            if (fc[left] != fc[right])
                return fc[left] < fc[right] ? -1 : 1;
            if (fr[left] != fr[right])
                return fr[left] < fr[right] ? -1 : 1;
            return left.CompareTo(right);
        });
        int miny = 0;
        int maxy = 0;
        for (int i = 1; i < count; i++)
        {
            if (fr[order[miny]] > fr[order[i]])
                miny = i;
            if (fr[order[maxy]] < fr[order[i]])
                maxy = i;
        }
        var hull = new List<int>();
        if (fc[order[0]] == fc[order[count - 1]] && fr[order[0]] == fr[order[count - 1]])
            hull.Add(order[0]);
        else
        {
            var stack = new int[count * 4 + 8];
            int tlCount = MoreSklansky(fc, fr, order, 0, maxy, stack, 0, -1, 1);
            int trCount = MoreSklansky(fc, fr, order, count - 1, maxy, stack, tlCount, -1, -1);
            var tl = new int[tlCount];
            var tr = new int[trCount];
            Array.Copy(stack, 0, tl, 0, tlCount);
            Array.Copy(stack, tlCount, tr, 0, trCount);
            (tl, tr) = (tr, tl);
            (tlCount, trCount) = (trCount, tlCount);
            for (int i = 0; i < tlCount - 1; i++)
                hull.Add(tl[i]);
            for (int i = trCount - 1; i > 0; i--)
                hull.Add(tr[i]);
            int stop = trCount > 2 ? tr[1] : tlCount > 2 ? tl[tlCount - 2] : -1;
            int blCount = MoreSklansky(fc, fr, order, 0, miny, stack, 0, 1, -1);
            int brCount = MoreSklansky(fc, fr, order, count - 1, miny, stack, blCount, 1, 1);
            var bl = new int[blCount];
            var br = new int[brCount];
            Array.Copy(stack, 0, bl, 0, blCount);
            Array.Copy(stack, blCount, br, 0, brCount);
            if (stop >= 0)
            {
                int check = blCount > 2 ? bl[1] : blCount + brCount > 2 ? br[2 - blCount] : -1;
                if (check == stop || (check >= 0 && fc[order[check]] == fc[order[stop]] && fr[order[check]] == fr[order[stop]]))
                {
                    blCount = Math.Min(blCount, 2);
                    brCount = Math.Min(brCount, 2);
                }
            }
            for (int i = 0; i < blCount - 1; i++)
                hull.Add(bl[i]);
            for (int i = brCount - 1; i > 0; i--)
                hull.Add(br[i]);
            for (int i = 0; i < hull.Count; i++)
                hull[i] = order[hull[i]];
            if (hull.Count >= 3)
            {
                int minIdx = 0;
                int maxIdx = 0;
                int lt = 0;
                bool broken = false;
                for (int i = 1; i < hull.Count; i++)
                {
                    lt += hull[i - 1] < hull[i] ? 1 : 0;
                    if (lt > 1 && lt <= i - 2)
                    {
                        broken = true;
                        break;
                    }
                    if (hull[i] < hull[minIdx])
                        minIdx = i;
                    if (hull[i] > hull[maxIdx])
                        maxIdx = i;
                }
                if (!broken)
                {
                    int mmdist = Math.Abs(maxIdx - minIdx);
                    if ((mmdist == 1 || mmdist == hull.Count - 1) && (lt <= 1 || lt >= hull.Count - 2))
                    {
                        bool ascending = (maxIdx + 1) % hull.Count == minIdx;
                        int i0 = ascending ? minIdx : maxIdx;
                        if (i0 > 0)
                        {
                            var rotated = new int[hull.Count];
                            int j = i0;
                            int i = 0;
                            for (; i < hull.Count; i++)
                            {
                                int curr = hull[j];
                                int nextJ = j + 1 < hull.Count ? j + 1 : 0;
                                rotated[i] = curr;
                                if (i < hull.Count - 1 && ascending != (curr < hull[nextJ]))
                                    break;
                                j = nextJ;
                            }
                            if (i == hull.Count)
                                hull = rotated.ToList();
                        }
                    }
                }
            }
        }
        var points = new EdgePoint[hull.Count];
        for (int i = 0; i < hull.Count; i++)
            points[i] = new EdgePoint(fr[hull[i]], fc[hull[i]]);
        return points;
    }

    static EdgePoint[][] ClipContoursManaged(EdgePoint[][] contours, double row1, double col1, double row2, double col2)
    {
        var pieces = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            var current = new List<EdgePoint>();
            foreach (EdgePoint point in contour ?? Array.Empty<EdgePoint>())
            {
                bool inside = row1 <= point.Row && point.Row <= row2 && col1 <= point.Column && point.Column <= col2;
                if (inside)
                    current.Add(point);
                else
                {
                    if (current.Count >= 2)
                        pieces.Add(current.ToArray());
                    current.Clear();
                }
            }
            if (current.Count >= 2)
                pieces.Add(current.ToArray());
        }
        return pieces.ToArray();
    }

    static EdgePoint[][] PolygonsManaged(EdgePoint[][] contours, double alpha)
    {
        var pieces = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            if (points.Length < 2)
                continue;
            var fc = new float[points.Length];
            var fr = new float[points.Length];
            for (int i = 0; i < points.Length; i++)
            {
                fc[i] = (float)points[i].Column;
                fr[i] = (float)points[i].Row;
            }
            double dc = fc[0] - fc[^1];
            double dr = fr[0] - fr[^1];
            bool closed = Math.Sqrt(dc * dc + dr * dr) < 1.5;
            var ac = new float[points.Length];
            var ar = new float[points.Length];
            int approx = ApproxPoly(fc, fr, points.Length, closed, alpha, ac, ar);
            if (approx < 2)
                continue;
            var made = new EdgePoint[approx];
            for (int i = 0; i < approx; i++)
                made[i] = new EdgePoint(ar[i], ac[i]);
            pieces.Add(made);
        }
        return pieces.ToArray();
    }

    static EdgePoint[][] AffineContoursManaged(EdgePoint[][] contours, double[] hom)
    {
        var pieces = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            if (points.Length < 2)
                continue;
            var moved = new EdgePoint[points.Length];
            for (int i = 0; i < points.Length; i++)
            {
                double row = points[i].Row;
                double col = points[i].Column;
                moved[i] = new EdgePoint(
                    hom[0] * row + hom[1] * col + hom[2],
                    hom[3] * row + hom[4] * col + hom[5]);
            }
            pieces.Add(moved);
        }
        return pieces.ToArray();
    }

    static EdgePoint[] ArcManaged(double row, double col, double radius1, double radius2, double phi, double start, double end, double resolution, bool negative)
    {
        double span = end - start;
        while (span <= 1e-9)
            span += 2.0 * Math.PI;
        int steps = (int)Math.Ceiling(Math.Max(radius1, radius2) * span / resolution);
        if (steps < 2)
            steps = 2;
        if (steps > 4096)
            steps = 4096;
        var points = new EdgePoint[steps + 1];
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        for (int i = 0; i <= steps; i++)
        {
            double angle = i == steps ? start + span : start + span * i / steps;
            double ex = radius1 * Math.Cos(angle);
            double ey = radius2 * Math.Sin(angle);
            int slot = negative ? steps - i : i;
            points[slot] = new EdgePoint(row + ex * sine + ey * cosine, col + ex * cosine - ey * sine);
        }
        return points;
    }

    static EdgePoint[] Rectangle2Managed(double row, double col, double phi, double length1, double length2)
    {
        int[] sx = { 1, 1, -1, -1, 1 };
        int[] sy = { 1, -1, -1, 1, 1 };
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        var points = new EdgePoint[5];
        for (int i = 0; i < 5; i++)
        {
            double ex = sx[i] * length1;
            double ey = sy[i] * length2;
            points[i] = new EdgePoint(row + ex * sine + ey * cosine, col + ex * cosine - ey * sine);
        }
        return points;
    }

    static EdgePoint[] RightOffsetManaged(EdgePoint[] points, double distance)
    {
        int n = points.Length;
        var moved = new EdgePoint[n];
        for (int i = 0; i < n; i++)
        {
            double fc, fr, bc, br;
            if (i + 1 < n)
            {
                fc = points[i + 1].Column - points[i].Column;
                fr = points[i + 1].Row - points[i].Row;
            }
            else
            {
                fc = points[n - 1].Column - points[n - 2].Column;
                fr = points[n - 1].Row - points[n - 2].Row;
            }
            if (i > 0)
            {
                bc = points[i].Column - points[i - 1].Column;
                br = points[i].Row - points[i - 1].Row;
            }
            else
            {
                bc = points[1].Column - points[0].Column;
                br = points[1].Row - points[0].Row;
            }
            double dc = fc + bc;
            double dr = fr + br;
            double norm = Math.Sqrt(dc * dc + dr * dr);
            if (norm < 1e-9)
                norm = 1e-9;
            moved[i] = new EdgePoint(points[i].Row + distance * dc / norm, points[i].Column + distance * (-dr) / norm);
        }
        return moved;
    }

    static EdgePoint[] RegressionOffsetManaged(EdgePoint[] points, double distance)
    {
        var cols = new double[points.Length];
        var rows = new double[points.Length];
        for (int i = 0; i < points.Length; i++)
        {
            cols[i] = points[i].Column;
            rows[i] = points[i].Row;
        }
        LineSegment line = FitLineRaw(cols, rows);
        double dc = line.ColEnd - line.ColBegin;
        double dr = line.RowEnd - line.RowBegin;
        double travelC = points[^1].Column - points[0].Column;
        double travelR = points[^1].Row - points[0].Row;
        if (Math.Sqrt(travelC * travelC + travelR * travelR) < 1e-9 && points.Length >= 3)
        {
            travelC = points[points.Length / 2].Column - points[0].Column;
            travelR = points[points.Length / 2].Row - points[0].Row;
        }
        if (dc * travelC + dr * travelR < 0)
        {
            dc = -dc;
            dr = -dr;
        }
        double length = Math.Sqrt(dc * dc + dr * dr);
        if (length < 1e-9)
            return RightOffsetManaged(points, distance);
        dc /= length;
        dr /= length;
        var moved = new EdgePoint[points.Length];
        for (int i = 0; i < points.Length; i++)
            moved[i] = new EdgePoint(points[i].Row + distance * dc, points[i].Column + distance * (-dr));
        return moved;
    }

    static EdgePoint[][] ParallelManaged(EdgePoint[][] contours, int mode, double distance)
    {
        var pieces = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            if (points.Length < 2)
                continue;
            pieces.Add(mode == 1 ? RegressionOffsetManaged(points, distance) : RightOffsetManaged(points, distance));
        }
        if (pieces.Count == 0)
            throw new ArgumentException("沒有可以平移的輪廓");
        return pieces.ToArray();
    }
}
