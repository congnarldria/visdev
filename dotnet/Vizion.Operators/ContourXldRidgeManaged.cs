namespace Vizion;

public static partial class Operators
{
    static ContourBox[] Rectangle1XldManaged(double[] cols, double[] rows, int[] lengths)
    {
        var boxes = new ContourBox[lengths.Length];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            int n = lengths[chain];
            double minC = cols[at], maxC = cols[at], minR = rows[at], maxR = rows[at];
            for (int i = 1; i < n; i++)
            {
                double col = cols[at + i];
                double row = rows[at + i];
                if (col < minC) minC = col;
                if (col > maxC) maxC = col;
                if (row < minR) minR = row;
                if (row > maxR) maxR = row;
            }
            boxes[chain] = new ContourBox(minR, minC, maxR, maxC);
            at += n;
        }
        return boxes;
    }

    static float RidgeNorm2(float dx, float dy) => MathF.Sqrt(dx * dx + dy * dy);

    static void RidgeCircle3(float x0, float y0, float x1, float y1, float x2, float y2, ref float cx, ref float cy, ref float radius)
    {
        float v1x = x1 - x0, v1y = y1 - y0, v2x = x2 - x0, v2y = y2 - y0;
        float mid1x = (x0 + x1) / 2f, mid1y = (y0 + y1) / 2f;
        float mid2x = (x0 + x2) / 2f, mid2y = (y0 + y2) / 2f;
        float c1 = mid1x * v1x + mid1y * v1y;
        float c2 = mid2x * v2x + mid2y * v2y;
        float det = v1x * v2y - v1y * v2x;
        if (MathF.Abs(det) <= 1e-4f)
            return;
        float ux = (c1 * v2y - c2 * v1y) / det;
        float uy = (v1x * c2 - v2x * c1) / det;
        cx = ux;
        cy = uy;
        ux -= x0;
        uy -= y0;
        radius = MathF.Sqrt(ux * ux + uy * uy) + 1e-4f;
    }

    static void RidgeThird(float[] xs, float[] ys, int i, int j, ref float cx, ref float cy, ref float radius)
    {
        cx = (xs[j] + xs[i]) / 2f;
        cy = (ys[j] + ys[i]) / 2f;
        radius = RidgeNorm2(xs[j] - xs[i], ys[j] - ys[i]) / 2f + 1e-4f;
        for (int k = 0; k < j; k++)
        {
            if (RidgeNorm2(cx - xs[k], cy - ys[k]) < radius)
                continue;
            RidgeCircle3(xs[i], ys[i], xs[j], ys[j], xs[k], ys[k], ref cx, ref cy, ref radius);
        }
    }

    static void RidgeSecond(float[] xs, float[] ys, int i, ref float cx, ref float cy, ref float radius)
    {
        cx = (xs[0] + xs[i]) / 2f;
        cy = (ys[0] + ys[i]) / 2f;
        radius = RidgeNorm2(xs[0] - xs[i], ys[0] - ys[i]) / 2f + 1e-4f;
        for (int j = 1; j < i; j++)
        {
            if (RidgeNorm2(cx - xs[j], cy - ys[j]) < radius)
                continue;
            RidgeThird(xs, ys, i, j, ref cx, ref cy, ref radius);
        }
    }

    static uint RidgeBits(float value) => BitConverter.ToUInt32(BitConverter.GetBytes(value), 0);

    static uint RidgeRngNext(ref ulong state)
    {
        state = (ulong)(uint)state * 4164903690UL + (uint)(state >> 32);
        return (uint)state;
    }

    static void RidgeShuffle(float[] xs, float[] ys, int count)
    {
        if (count <= 10)
            return;
        uint seed = (uint)count ^ RidgeBits(xs[0]) ^ (RidgeBits(ys[0]) << 8) ^ (RidgeBits(xs[count - 1]) << 16) ^ (RidgeBits(ys[count - 1]) << 24);
        ulong state = seed == 0 ? 0xffffffffUL : seed;
        for (int i = 1; i < count; i++)
        {
            int j = (int)(RidgeRngNext(ref state) % (uint)(i + 1));
            (xs[i], xs[j]) = (xs[j], xs[i]);
            (ys[i], ys[j]) = (ys[j], ys[i]);
        }
    }

    static EnclosingCircle[] CircleXldManaged(double[] cols, double[] rows, int[] lengths)
    {
        var circles = new EnclosingCircle[lengths.Length];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            int n = lengths[chain];
            var xs = new float[n];
            var ys = new float[n];
            for (int i = 0; i < n; i++)
            {
                xs[i] = (float)cols[at + i];
                ys[i] = (float)rows[at + i];
            }
            float cx, cy, radius;
            if (n == 1)
            {
                cx = xs[0];
                cy = ys[0];
                radius = 1e-4f;
            }
            else
            {
                RidgeShuffle(xs, ys, n);
                cx = (xs[0] + xs[1]) / 2f;
                cy = (ys[0] + ys[1]) / 2f;
                radius = RidgeNorm2(xs[0] - xs[1], ys[0] - ys[1]) / 2f + 1e-4f;
                for (int i = 2; i < n; i++)
                {
                    if (RidgeNorm2(xs[i] - cx, ys[i] - cy) < radius)
                        continue;
                    RidgeSecond(xs, ys, i, ref cx, ref cy, ref radius);
                }
            }
            circles[chain] = new EnclosingCircle(cy, cx, radius);
            at += n;
        }
        return circles;
    }

    static EdgePoint[][] ArrowManaged(double row1, double col1, double row2, double col2, double headLength, double headWidth)
    {
        double dx = col2 - col1;
        double dy = row2 - row1;
        double length = Math.Sqrt(dx * dx + dy * dy);
        double dirC = dx / length;
        double dirR = dy / length;
        double norC = -dirR;
        double norR = dirC;
        double head = headLength < 0 ? 0 : headLength;
        if (head > length)
            head = length;
        double half = headWidth < 0 ? 0 : headWidth;
        half *= 0.5;
        double baseC = col2 - dirC * head;
        double baseR = row2 - dirR * head;
        return new[]
        {
            new[] { new EdgePoint(row1, col1), new EdgePoint(row2, col2) },
            new[] { new EdgePoint(baseR + norR * half, baseC + norC * half), new EdgePoint(row2, col2) },
            new[] { new EdgePoint(baseR - norR * half, baseC - norC * half), new EdgePoint(row2, col2) }
        };
    }

    static double RidgePointSegmentMin(double[] pc, double[] pr, double[] cc, double[] cr)
    {
        double best = 1e300;
        if (cc.Length < 2)
        {
            for (int i = 0; i < pc.Length; i++)
                best = Math.Min(best, Math.Sqrt((pc[i] - cc[0]) * (pc[i] - cc[0]) + (pr[i] - cr[0]) * (pr[i] - cr[0])));
            return best;
        }
        for (int i = 0; i < pc.Length; i++)
        {
            for (int s = 0; s + 1 < cc.Length; s++)
            {
                double ec = cc[s + 1] - cc[s];
                double er = cr[s + 1] - cr[s];
                double length2 = ec * ec + er * er;
                if (length2 < 1e-12)
                    length2 = 1e-12;
                double scale = ((pc[i] - cc[s]) * ec + (pr[i] - cr[s]) * er) / length2;
                if (scale < 0) scale = 0;
                if (scale > 1) scale = 1;
                double qc = cc[s] + scale * ec;
                double qr = cr[s] + scale * er;
                double d = Math.Sqrt((pc[i] - qc) * (pc[i] - qc) + (pr[i] - qr) * (pr[i] - qr));
                if (d < best)
                    best = d;
            }
        }
        return best;
    }

    static ContourDistance DistanceCcManaged(double[] cols1, double[] rows1, double[] cols2, double[] rows2, int mode)
    {
        double nearest = 1e300;
        double farthest = 0;
        for (int i = 0; i < cols1.Length; i++)
        {
            for (int j = 0; j < cols2.Length; j++)
            {
                double d = Math.Sqrt((cols1[i] - cols2[j]) * (cols1[i] - cols2[j]) + (rows1[i] - rows2[j]) * (rows1[i] - rows2[j]));
                if (d > farthest)
                    farthest = d;
                if (mode == 0 && d < nearest)
                    nearest = d;
            }
        }
        if (mode == 1)
        {
            double a = RidgePointSegmentMin(cols1, rows1, cols2, rows2);
            double b = RidgePointSegmentMin(cols2, rows2, cols1, rows1);
            nearest = a < b ? a : b;
        }
        return new ContourDistance(nearest, farthest);
    }

    static bool RidgeClipLine(int width, int height, ref int x1, ref int y1, ref int x2, ref int y2)
    {
        long right = width - 1;
        long bottom = height - 1;
        long ax = x1, ay = y1, bx = x2, by = y2;
        if (width <= 0 || height <= 0)
            return false;
        int Code(long x, long y) => (x < 0 ? 1 : 0) + (x > right ? 2 : 0) + (y < 0 ? 4 : 0) + (y > bottom ? 8 : 0);
        int c1 = Code(ax, ay);
        int c2 = Code(bx, by);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            if ((c1 & 12) != 0)
            {
                long a = c1 < 8 ? 0 : bottom;
                ax += (long)((double)(a - ay) * (double)(bx - ax) / (double)(by - ay));
                ay = a;
                c1 = (ax < 0 ? 1 : 0) + (ax > right ? 2 : 0);
            }
            if ((c2 & 12) != 0)
            {
                long a = c2 < 8 ? 0 : bottom;
                bx += (long)((double)(a - by) * (double)(bx - ax) / (double)(by - ay));
                by = a;
                c2 = (bx < 0 ? 1 : 0) + (bx > right ? 2 : 0);
            }
            if ((c1 & c2) == 0 && (c1 | c2) != 0)
            {
                if (c1 != 0)
                {
                    long a = c1 == 1 ? 0 : right;
                    ay += (long)((double)(a - ax) * (double)(by - ay) / (double)(bx - ax));
                    ax = a;
                }
                if (c2 != 0)
                {
                    long a = c2 == 1 ? 0 : right;
                    by += (long)((double)(a - bx) * (double)(by - ay) / (double)(bx - ax));
                    bx = a;
                }
            }
        }
        x1 = (int)ax;
        y1 = (int)ay;
        x2 = (int)bx;
        y2 = (int)by;
        c1 = Code(ax, ay);
        c2 = Code(bx, by);
        return (c1 | c2) == 0;
    }

    static void RidgeDrawLine(byte[] image, int width, int height, int channels, int x1, int y1, int x2, int y2, byte[] color)
    {
        if ((uint)x1 >= (uint)width || (uint)x2 >= (uint)width || (uint)y1 >= (uint)height || (uint)y2 >= (uint)height)
        {
            if (!RidgeClipLine(width, height, ref x1, ref y1, ref x2, ref y2))
                return;
        }
        int dx = x2 - x1;
        int dy = y2 - y1;
        int deltaX = 1;
        int deltaY = 1;
        int x = x1;
        int y = y1;
        if (dx < 0)
        {
            dx = -dx;
            dy = -dy;
            x = x2;
            y = y2;
        }
        if (dy < 0)
        {
            dy = -dy;
            deltaY = -1;
        }
        bool vert = dy > dx;
        if (vert)
        {
            (dx, dy) = (dy, dx);
            (deltaX, deltaY) = (deltaY, deltaX);
        }
        int err = dx - (dy + dy);
        int plusDelta = dx + dx;
        int minusDelta = -(dy + dy);
        int minusShift = deltaX;
        int plusShift = 0;
        int minusStep = 0;
        int plusStep = deltaY;
        int count = dx + 1;
        if (vert)
        {
            (plusStep, plusShift) = (plusShift, plusStep);
            (minusStep, minusShift) = (minusShift, minusStep);
        }
        for (int i = 0; i < count; i++)
        {
            if ((uint)x < (uint)width && (uint)y < (uint)height)
            {
                int pixel = (y * width + x) * channels;
                for (int ch = 0; ch < channels; ch++)
                    image[pixel + ch] = color[ch];
            }
            int mask = err < 0 ? -1 : 0;
            err += minusDelta + (plusDelta & mask);
            x += minusShift + (plusShift & mask);
            y += minusStep + (plusStep & mask);
        }
    }

    static void PaintXldManaged(byte[] image, int width, int height, int channels, double[] cols, double[] rows, int[] lengths, byte[] color)
    {
        var paint = new byte[Math.Max(channels, 1)];
        if (channels == 1)
            paint[0] = color[0];
        else if (color.Length == 1)
        {
            for (int ch = 0; ch < channels; ch++)
                paint[ch] = color[0];
        }
        else
        {
            paint[0] = color[2];
            paint[1] = color[1];
            paint[2] = color[0];
            if (channels == 4)
                paint[3] = 255;
        }
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            int n = lengths[chain];
            if (n < 2)
            {
                at += n;
                continue;
            }
            int x0 = MoreBankers(cols[at]);
            int y0 = MoreBankers(rows[at]);
            for (int i = 1; i < n; i++)
            {
                int x1 = MoreBankers(cols[at + i]);
                int y1 = MoreBankers(rows[at + i]);
                RidgeDrawLine(image, width, height, channels, x0, y0, x1, y1, paint);
                x0 = x1;
                y0 = y1;
            }
            at += n;
        }
    }

    static EdgePoint[][] ProjectiveContourManaged(EdgePoint[][] contours, double[] homMat2d)
    {
        var pieces = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 2)
                continue;
            var rows = new double[contour.Length];
            var cols = new double[contour.Length];
            for (int i = 0; i < contour.Length; i++)
            {
                rows[i] = contour[i].Row;
                cols[i] = contour[i].Column;
            }
            AffinePixel moved = ProjectiveTransPixel(homMat2d, rows, cols);
            var points = new EdgePoint[contour.Length];
            for (int i = 0; i < contour.Length; i++)
                points[i] = new EdgePoint(moved.Rows[i], moved.Columns[i]);
            pieces.Add(points);
        }
        if (pieces.Count == 0)
            throw new ArgumentException("沒有可以轉換的輪廓");
        return pieces.ToArray();
    }

    static readonly int[] RidgeChainDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] RidgeChainDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    static int RidgeDelta(int s, int step)
    {
        int dir = s & 7;
        return RidgeChainDx[dir] + RidgeChainDy[dir] * step;
    }

    static List<int[]> RidgeFetch(sbyte[] img, int step, int x, int y, bool hole)
    {
        int i0 = y * step + x;
        int sEnd = hole ? 0 : 4;
        int s = sEnd;
        int px = x;
        int py = y;
        int guard = 0;
        int limit = step * 8 + 16;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + RidgeDelta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        var points = new List<int[]>();
        if (s == sEnd)
        {
            img[i0] = unchecked((sbyte)(2 | -128));
            points.Add(new[] { x - 1, y - 1 });
            return points;
        }
        int i3 = i0;
        int i4 = 0;
        for (;;)
        {
            if (++guard > limit)
                throw new InvalidOperationException("骨架輪廓追蹤沒有結束");
            sEnd = s;
            if (s > 15)
                s = 15;
            while (s < 15)
            {
                s++;
                i4 = i3 + RidgeDelta(s, step);
                if (img[i4] != 0)
                    break;
            }
            s &= 7;
            if ((uint)(s - 1) < (uint)sEnd)
                img[i3] = unchecked((sbyte)(2 | -128));
            else if (img[i3] == 1)
                img[i3] = 2;
            points.Add(new[] { px - 1, py - 1 });
            px += RidgeChainDx[s];
            py += RidgeChainDy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
        return points;
    }

    static EdgePoint[][] FindSkeletonContours(byte[] mask, int width, int height)
    {
        int padW = width + 2;
        int padH = height + 2;
        var img = new sbyte[padW * padH];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] != 0)
                    img[(y + 1) * padW + (x + 1)] = 1;
            }
        }
        var found = new List<List<int[]>>();
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int x = 1;
            while (x <= width)
            {
                int p = img[y * padW + x];
                if (p == prev)
                {
                    x++;
                    continue;
                }
                bool hole = false;
                if (!(prev == 0 && p == 1))
                {
                    if (p != 0 || prev < 1)
                    {
                        prev = p;
                        x++;
                        continue;
                    }
                    hole = true;
                }
                found.Add(RidgeFetch(img, padW, x - (hole ? 1 : 0), y, hole));
                prev = img[y * padW + x];
                x++;
            }
        }
        var contours = new List<EdgePoint[]>();
        for (int i = found.Count - 1; i >= 0; i--)
        {
            if (found[i].Count < 2)
                continue;
            var points = new EdgePoint[found[i].Count];
            for (int k = 0; k < points.Length; k++)
                points[k] = new EdgePoint(found[i][k][1], found[i][k][0]);
            contours.Add(points);
        }
        return contours.ToArray();
    }

    static EdgePoint[][] SkeletonContoursManaged(byte[] mask, int width, int height)
    {
        Region skeleton = Skeleton(RegionFromMaskPublic(width, height, mask));
        byte[] thin = FeatureMask(skeleton);
        return FindSkeletonContours(thin, width, height);
    }

    static int RidgeReflect101(int position, int length)
    {
        if (length <= 1)
            return 0;
        while (position < 0 || position >= length)
        {
            if (position < 0)
                position = -position;
            if (position >= length)
                position = 2 * length - 2 - position;
        }
        return position;
    }

    static void RidgeKernels(double sigma, out float[] smooth, out float[] first, out float[] second, out int radius)
    {
        radius = (int)Math.Ceiling(sigma * 4.0);
        if (radius < 1)
            radius = 1;
        int n = radius * 2 + 1;
        var smooth64 = new double[n];
        double variance = sigma * sigma;
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            double axis = i - radius;
            smooth64[i] = Math.Exp(-0.5 * axis * axis / variance);
            sum += smooth64[i];
        }
        smooth = new float[n];
        first = new float[n];
        second = new float[n];
        for (int i = 0; i < n; i++)
        {
            double axis = i - radius;
            double value = smooth64[i] / sum;
            smooth[i] = (float)value;
            first[i] = (float)((-axis / variance) * value);
            second[i] = (float)(((axis * axis / (variance * variance)) - (1.0 / variance)) * value);
        }
    }

    static void RidgeSep(float[] src, float[] dst, int width, int height, float[] kx, float[] ky, int radius)
    {
        var tmp = new float[width * height];
        int n = radius * 2 + 1;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++)
                    sum += src[y * width + RidgeReflect101(x + k - radius, width)] * (double)kx[k];
                tmp[y * width + x] = (float)sum;
            }
        }
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++)
                    sum += tmp[RidgeReflect101(y + k - radius, height) * width + x] * (double)ky[k];
                dst[y * width + x] = (float)sum;
            }
        }
    }

    static float RidgeSample(float[] image, int width, int height, float col, float row)
    {
        int x0 = (int)MathF.Floor(col);
        int y0 = (int)MathF.Floor(row);
        float ax = col - x0;
        float ay = row - y0;
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        x0 = MoreReplicate(x0, width);
        x1 = MoreReplicate(x1, width);
        y0 = MoreReplicate(y0, height);
        y1 = MoreReplicate(y1, height);
        float v00 = image[y0 * width + x0];
        float v01 = image[y0 * width + x1];
        float v10 = image[y1 * width + x0];
        float v11 = image[y1 * width + x1];
        return (v00 * (1f - ax) + v01 * ax) * (1f - ay) + (v10 * (1f - ax) + v11 * ax) * ay;
    }

    static void RidgeFields(byte[] gray, byte[]? domain, int width, int height, double sigma, int kind, out float[] strength, out float[] nx, out float[] ny, out float[] shift, out byte[] center)
    {
        int count = width * height;
        RidgeKernels(sigma, out float[] smooth, out float[] first, out float[] second, out int radius);
        var image = new float[count];
        for (int i = 0; i < count; i++)
            image[i] = gray[i];
        var dx = new float[count];
        var dy = new float[count];
        var dxx = new float[count];
        var dyy = new float[count];
        var dxy = new float[count];
        RidgeSep(image, dx, width, height, first, smooth, radius);
        RidgeSep(image, dy, width, height, smooth, first, radius);
        RidgeSep(image, dxx, width, height, second, smooth, radius);
        RidgeSep(image, dyy, width, height, smooth, second, radius);
        RidgeSep(image, dxy, width, height, first, first, radius);
        strength = new float[count];
        nx = new float[count];
        ny = new float[count];
        shift = new float[count];
        center = new byte[count];
        var otherField = new float[count];
        for (int i = 0; i < count; i++)
        {
            float trace = dxx[i] + dyy[i];
            float det = dxx[i] * dyy[i] - dxy[i] * dxy[i];
            float disc = MathF.Sqrt(MathF.Max(trace * trace * 0.25f - det, 0f));
            float larger = trace * 0.5f + disc;
            float smaller = trace * 0.5f - disc;
            float light = MathF.Max(-smaller, 0f);
            float dark = MathF.Max(larger, 0f);
            bool useLight = kind == 0 || (kind == 2 && light >= dark);
            float curvature = useLight ? smaller : larger;
            otherField[i] = useLight ? larger : smaller;
            float left = dxx[i] - curvature;
            float right = dyy[i] - curvature;
            bool preferLeft = MathF.Abs(left) >= MathF.Abs(right);
            float normalX = preferLeft ? -dxy[i] : right;
            float normalY = preferLeft ? left : -dxy[i];
            float norm = MathF.Sqrt(normalX * normalX + normalY * normalY);
            strength[i] = useLight ? light : dark;
            if (norm > 1e-6f)
            {
                normalX /= norm;
                normalY /= norm;
            }
            else
            {
                normalX = 0;
                normalY = 0;
            }
            nx[i] = normalX;
            ny[i] = normalY;
            float slope = normalX * dx[i] + normalY * dy[i];
            shift[i] = MathF.Abs(curvature) > 1e-6f ? -slope / curvature : 9f;
        }
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                bool pointed = MathF.Sqrt(nx[at] * nx[at] + ny[at] * ny[at]) > 0f;
                float ahead = RidgeSample(strength, width, height, col + nx[at], row + ny[at]);
                float behind = RidgeSample(strength, width, height, col - nx[at], row - ny[at]);
                bool linear = MathF.Abs(otherField[at]) <= 0.5f * MathF.Max(strength[at], 1e-6f);
                bool on = pointed && linear && MathF.Abs(shift[at]) <= 0.5f && strength[at] >= ahead && strength[at] >= behind && strength[at] > 0f;
                if (domain != null && domain[at] == 0)
                    on = false;
                center[at] = on ? (byte)255 : (byte)0;
            }
        }
    }

    static byte[] RidgeKeepSeeded(byte[] allowed, byte[] seed, int width, int height)
    {
        var keep = new byte[allowed.Length];
        bool any = false;
        for (int i = 0; i < seed.Length; i++)
        {
            if (seed[i] != 0)
            {
                any = true;
                break;
            }
        }
        if (!any)
            return keep;
        int[] labels = RidgeComponents(allowed, width, height, out int count);
        var hit = new bool[count + 1];
        for (int i = 0; i < labels.Length; i++)
        {
            if (seed[i] != 0 && labels[i] > 0)
                hit[labels[i]] = true;
        }
        for (int i = 0; i < labels.Length; i++)
            keep[i] = labels[i] > 0 && hit[labels[i]] ? (byte)255 : (byte)0;
        return keep;
    }

    static int[] RidgeComponents(byte[] mask, int width, int height, out int count)
    {
        var labels = new int[mask.Length];
        var parent = new int[mask.Length + 1];
        int next = 0;
        int Find(int x)
        {
            while (parent[x] != x)
            {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int at = y * width + x;
                if (mask[at] == 0)
                    continue;
                int best = 0;
                void Consider(int nx, int ny)
                {
                    if (nx < 0 || ny < 0 || nx >= width || ny >= height)
                        return;
                    int label = labels[ny * width + nx];
                    if (label == 0)
                        return;
                    label = Find(label);
                    if (best == 0 || label < best)
                        best = label;
                }
                Consider(x - 1, y);
                Consider(x - 1, y - 1);
                Consider(x, y - 1);
                Consider(x + 1, y - 1);
                if (best == 0)
                {
                    next++;
                    parent[next] = next;
                    labels[at] = next;
                }
                else
                {
                    labels[at] = best;
                    void Union(int nx, int ny)
                    {
                        if (nx < 0 || ny < 0 || nx >= width || ny >= height)
                            return;
                        int label = labels[ny * width + nx];
                        if (label == 0)
                            return;
                        int a = Find(best);
                        int b = Find(label);
                        if (a != b)
                            parent[b] = a;
                    }
                    Union(x - 1, y);
                    Union(x - 1, y - 1);
                    Union(x, y - 1);
                    Union(x + 1, y - 1);
                }
            }
        }
        var map = new int[next + 1];
        int objects = 0;
        for (int i = 0; i < labels.Length; i++)
        {
            if (labels[i] == 0)
                continue;
            int root = Find(labels[i]);
            if (map[root] == 0)
                map[root] = ++objects;
            labels[i] = map[root];
        }
        count = objects;
        return labels;
    }

    static EdgePoint[][] LinkRidge(byte[] mask, float[] shift, float[] nx, float[] ny, int width, int height)
    {
        var points = new List<(int Row, int Col)>();
        var index = new int[mask.Length];
        Array.Fill(index, -1);
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            index[i] = points.Count;
            points.Add((i / width, i - (i / width) * width));
        }
        int n = points.Count;
        if (n == 0)
            return Array.Empty<EdgePoint[]>();
        var neighbors = new List<int>[n];
        for (int i = 0; i < n; i++)
        {
            neighbors[i] = new List<int>();
            for (int dRow = -1; dRow <= 1; dRow++)
            {
                for (int dCol = -1; dCol <= 1; dCol++)
                {
                    if (dRow == 0 && dCol == 0)
                        continue;
                    int rr = points[i].Row + dRow;
                    int cc = points[i].Col + dCol;
                    if (rr < 0 || cc < 0 || rr >= height || cc >= width)
                        continue;
                    int at = index[rr * width + cc];
                    if (at >= 0)
                        neighbors[i].Add(at);
                }
            }
        }
        var starts = new List<int>();
        for (int i = 0; i < n; i++)
        {
            if (neighbors[i].Count != 2)
                starts.Add(i);
        }
        if (starts.Count == 0)
        {
            int best = 0;
            for (int i = 1; i < n; i++)
            {
                if (points[i].Row < points[best].Row || (points[i].Row == points[best].Row && points[i].Col < points[best].Col))
                    best = i;
            }
            starts.Add(best);
        }
        starts.Sort((a, b) =>
        {
            int row = points[a].Row.CompareTo(points[b].Row);
            return row != 0 ? row : points[a].Col.CompareTo(points[b].Col);
        });
        var used = new HashSet<long>();
        long Key(int a, int b) => a < b ? ((long)a << 32) | (uint)b : ((long)b << 32) | (uint)a;
        var chains = new List<EdgePoint[]>();
        foreach (int start in starts)
        {
            foreach (int first in neighbors[start])
            {
                if (!used.Add(Key(start, first)))
                    continue;
                var chain = new List<EdgePoint>();
                void Add(int id)
                {
                    int row = points[id].Row;
                    int col = points[id].Col;
                    int at = row * width + col;
                    chain.Add(new EdgePoint(row + shift[at] * ny[at], col + shift[at] * nx[at]));
                }
                Add(start);
                int current = first;
                for (;;)
                {
                    Add(current);
                    int choices = 0;
                    int choice = -1;
                    foreach (int cand in neighbors[current])
                    {
                        if (!used.Contains(Key(current, cand)))
                        {
                            choices++;
                            choice = cand;
                        }
                    }
                    if (choices != 1)
                        break;
                    used.Add(Key(current, choice));
                    current = choice;
                }
                if (chain.Count >= 2)
                    chains.Add(chain.ToArray());
            }
        }
        return chains.ToArray();
    }

    static EdgePoint[][] LinesGaussManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, double low, double high, int kind)
    {
        RidgeFields(gray, domain, width, height, sigma, kind, out float[] strength, out float[] nx, out float[] ny, out float[] shift, out byte[] center);
        var allowed = new byte[center.Length];
        var seeds = new byte[center.Length];
        for (int i = 0; i < center.Length; i++)
        {
            allowed[i] = center[i] != 0 && strength[i] >= (float)low ? (byte)255 : (byte)0;
            seeds[i] = center[i] != 0 && strength[i] >= (float)high ? (byte)255 : (byte)0;
        }
        byte[] kept = RidgeKeepSeeded(allowed, seeds, width, height);
        return LinkRidge(kept, shift, nx, ny, width, height);
    }

    static void RidgeResponseManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, int kind, byte[] output)
    {
        RidgeFields(gray, domain, width, height, sigma, kind, out float[] strength, out _, out _, out _, out byte[] center);
        for (int i = 0; i < center.Length; i++)
        {
            if (center[i] == 0)
            {
                output[i] = 0;
                continue;
            }
            int value = MoreBankers(strength[i]);
            if (value < 0) value = 0;
            if (value > 255) value = 255;
            output[i] = (byte)value;
        }
    }

    static Region[] RidgeRegionManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, double minimum, int kind)
    {
        RidgeFields(gray, domain, width, height, sigma, kind, out float[] strength, out _, out _, out _, out byte[] center);
        var mask = new byte[center.Length];
        for (int i = 0; i < center.Length; i++)
            mask[i] = center[i] != 0 && strength[i] >= (float)minimum ? (byte)255 : (byte)0;
        int[] labels = RidgeComponents(mask, width, height, out int count);
        var regions = new Region[count];
        for (int label = 1; label <= count; label++)
        {
            var piece = new byte[mask.Length];
            for (int i = 0; i < labels.Length; i++)
                piece[i] = labels[i] == label ? (byte)255 : (byte)0;
            regions[label - 1] = RegionFromMaskPublic(width, height, piece);
        }
        return regions;
    }
}
