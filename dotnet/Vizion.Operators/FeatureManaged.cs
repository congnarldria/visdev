namespace Vizion;

public static partial class Operators
{
    const double FeaturePi = 3.14159265358979323846;
    static readonly int[] FeatureChainDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] FeatureChainDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    static float FeatureF32(double value) => (float)value;

    static byte[] FeatureMask(Region region)
    {
        var mask = new byte[region.Width * region.Height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            int start = region.Columns[i];
            int length = region.Lengths[i];
            if ((uint)row >= (uint)region.Height || length <= 0)
                continue;
            if (start < 0)
            {
                if (length <= -start)
                    continue;
                length += start;
                start = 0;
            }
            if (start >= region.Width)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            int offset = row * region.Width + start;
            for (int step = 0; step < length; step++)
                mask[offset + step] = 255;
        }
        return mask;
    }

    static byte[] FeatureUnionMask(IReadOnlyList<Region> regions)
    {
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        var mask = new byte[regions[0].Width * regions[0].Height];
        for (int i = 0; i < regions.Count; i++)
        {
            if (regions[i].Width != regions[0].Width || regions[i].Height != regions[0].Height)
                throw new ArgumentException("區域尺寸要相同");
            byte[] one = FeatureMask(regions[i]);
            for (int p = 0; p < mask.Length; p++)
            {
                if (one[p] != 0)
                    mask[p] = 255;
            }
        }
        return mask;
    }

    static byte[]? FeatureDomainMask(ImageBuffer image)
    {
        if (image.Domain == null)
            return null;
        return FeatureMask(image.Domain);
    }

    static int FeatureChainDelta(int s, int step)
    {
        int dir = s & 7;
        return FeatureChainDx[dir] + FeatureChainDy[dir] * step;
    }

    static bool FeatureRightBound(int s, int sEnd) => (uint)(s - 1) < (uint)sEnd;

    static int FeatureFetchSimple(sbyte[] img, int step, int x, int y, bool hole, List<int> cols, List<int> rows)
    {
        int i0 = y * step + x;
        int sEnd = hole ? 0 : 4;
        int s = sEnd;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + FeatureChainDelta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        if (s == sEnd)
        {
            img[i0] = unchecked((sbyte)(2 | -128));
            cols.Add(x - 1);
            rows.Add(y - 1);
            return 0;
        }
        int i3 = i0;
        int prevS = s ^ 4;
        int px = x;
        int py = y;
        int guard = 0;
        int limit = step * 8 + 16;
        int i4 = 0;
        for (;;)
        {
            if (++guard > limit)
                return -1;
            sEnd = s;
            if (s > 15)
                s = 15;
            while (s < 15)
            {
                s++;
                i4 = i3 + FeatureChainDelta(s, step);
                if (img[i4] != 0)
                    break;
            }
            s &= 7;
            if (FeatureRightBound(s, sEnd))
                img[i3] = unchecked((sbyte)(2 | -128));
            else if (img[i3] == 1)
                img[i3] = 2;
            if (s != prevS)
            {
                cols.Add(px - 1);
                rows.Add(py - 1);
                prevS = s;
            }
            px += FeatureChainDx[s];
            py += FeatureChainDy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
        return 0;
    }

    static double FeatureContourArea(IReadOnlyList<int> cols, IReadOnlyList<int> rows)
    {
        int count = cols.Count;
        if (count < 3)
            return 0;
        double area = 0;
        for (int i = 0; i < count; i++)
        {
            int j = i + 1 == count ? 0 : i + 1;
            area += (double)cols[i] * rows[j] - (double)cols[j] * rows[i];
        }
        if (area < 0)
            area = -area;
        return area * 0.5;
    }

    static double FeatureContourLength(IReadOnlyList<int> cols, IReadOnlyList<int> rows)
    {
        int count = cols.Count;
        if (count < 2)
            return 0;
        double sum = 0;
        var buf = new float[16];
        int filled = 0;
        int prevC = cols[count - 1];
        int prevR = rows[count - 1];
        for (int i = 0; i < count; i++)
        {
            float dx = cols[i] - prevC;
            float dy = rows[i] - prevR;
            buf[filled++] = dx * dx + dy * dy;
            prevC = cols[i];
            prevR = rows[i];
            if (filled == 16 || i == count - 1)
            {
                for (int k = filled - 1; k >= 0; k--)
                    sum += MathF.Sqrt(buf[k]);
                filled = 0;
            }
        }
        return sum;
    }

    static sbyte[] FeaturePad(byte[] mask, int width, int height)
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
        return img;
    }

    static void FeatureLargestOuter(byte[] mask, int width, int height, out int[] cols, out int[] rows)
    {
        sbyte[] img = FeaturePad(mask, width, height);
        int step = width + 2;
        var colsBuf = new List<int>();
        var rowsBuf = new List<int>();
        var bestC = new List<int>();
        var bestR = new List<int>();
        double bestArea = -1;
        int lastY = 1;
        int lastX = 0;
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int x = 1;
            while (x <= width)
            {
                int p = img[y * step + x];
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
                        if ((prev & ~1) != 0)
                        {
                            lastX = x;
                            lastY = y;
                        }
                        x++;
                        continue;
                    }
                    if ((prev & ~1) != 0)
                    {
                        lastX = x - 1;
                        lastY = y;
                    }
                    hole = true;
                }
                if (hole || img[lastY * step + lastX] > 0)
                {
                    prev = p;
                    if ((prev & ~1) != 0)
                    {
                        lastX = x;
                        lastY = y;
                    }
                    x++;
                    continue;
                }
                lastY = y;
                lastX = x;
                colsBuf.Clear();
                rowsBuf.Clear();
                if (FeatureFetchSimple(img, step, x, y, false, colsBuf, rowsBuf) != 0)
                    throw new InvalidOperationException("輪廓追蹤失敗");
                double area = FeatureContourArea(colsBuf, rowsBuf);
                if (bestC.Count == 0 || area >= bestArea)
                {
                    bestArea = area;
                    bestC = new List<int>(colsBuf);
                    bestR = new List<int>(rowsBuf);
                }
                prev = img[y * step + x];
                x++;
            }
            lastY = y + 1;
            lastX = 0;
        }
        cols = bestC.ToArray();
        rows = bestR.ToArray();
    }

    static void FeatureLastOuter(byte[] mask, int width, int height, out int[] cols, out int[] rows)
    {
        sbyte[] img = FeaturePad(mask, width, height);
        int step = width + 2;
        var colsBuf = new List<int>();
        var rowsBuf = new List<int>();
        var lastC = new List<int>();
        var lastR = new List<int>();
        int lastY = 1;
        int lastX = 0;
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int x = 1;
            while (x <= width)
            {
                int p = img[y * step + x];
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
                        if ((prev & ~1) != 0)
                        {
                            lastX = x;
                            lastY = y;
                        }
                        x++;
                        continue;
                    }
                    if ((prev & ~1) != 0)
                    {
                        lastX = x - 1;
                        lastY = y;
                    }
                    hole = true;
                }
                if (hole || img[lastY * step + lastX] > 0)
                {
                    prev = p;
                    if ((prev & ~1) != 0)
                    {
                        lastX = x;
                        lastY = y;
                    }
                    x++;
                    continue;
                }
                lastY = y;
                lastX = x;
                colsBuf.Clear();
                rowsBuf.Clear();
                if (FeatureFetchSimple(img, step, x, y, false, colsBuf, rowsBuf) != 0)
                    throw new InvalidOperationException("輪廓追蹤失敗");
                lastC = new List<int>(colsBuf);
                lastR = new List<int>(rowsBuf);
                prev = img[y * step + x];
                x++;
            }
            lastY = y + 1;
            lastX = 0;
        }
        cols = lastC.ToArray();
        rows = lastR.ToArray();
    }

    static void FeatureHoleStats(byte[] mask, int width, int height, out int holes, out double holeArea)
    {
        sbyte[] img = FeaturePad(mask, width, height);
        int step = width + 2;
        var colsBuf = new List<int>();
        var rowsBuf = new List<int>();
        holes = 0;
        holeArea = 0;
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int x = 1;
            while (x <= width)
            {
                int p = img[y * step + x];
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
                int startX = hole ? x - 1 : x;
                colsBuf.Clear();
                rowsBuf.Clear();
                if (FeatureFetchSimple(img, step, startX, y, hole, colsBuf, rowsBuf) != 0)
                    throw new InvalidOperationException("洞輪廓追蹤失敗");
                if (hole)
                {
                    holes++;
                    holeArea += FeatureContourArea(colsBuf, rowsBuf);
                }
                prev = img[y * step + x];
                x++;
            }
        }
    }

    static long FeatureCross(int ax, int ay, int bx, int by, int cx, int cy) =>
        (long)(bx - ax) * (cy - ay) - (long)(by - ay) * (cx - ax);

    static bool FeaturePointLess(int c0, int r0, int c1, int r1) => c0 != c1 ? c0 < c1 : r0 < r1;

    static int FeatureConvexHull(int[] cols, int[] rows, int[] hullCols, int[] hullRows)
    {
        int count = cols.Length;
        if (count <= 0)
            return 0;
        if (count == 1)
        {
            hullCols[0] = cols[0];
            hullRows[0] = rows[0];
            return 1;
        }
        var order = new int[count];
        for (int i = 0; i < count; i++)
            order[i] = i;
        for (int index = 1; index < count; index++)
        {
            int key = order[index];
            int cursor = index;
            while (cursor > 0 && FeaturePointLess(cols[key], rows[key], cols[order[cursor - 1]], rows[order[cursor - 1]]))
            {
                order[cursor] = order[cursor - 1];
                cursor--;
            }
            order[cursor] = key;
        }
        var stack = new int[count * 2 + 1];
        int top = 0;
        for (int index = 0; index < count; index++)
        {
            int id = order[index];
            if (index > 0 && cols[id] == cols[order[index - 1]] && rows[id] == rows[order[index - 1]])
                continue;
            while (top >= 2 && FeatureCross(cols[stack[top - 2]], rows[stack[top - 2]], cols[stack[top - 1]], rows[stack[top - 1]], cols[id], rows[id]) <= 0)
                top--;
            stack[top++] = id;
        }
        int lower = top + 1;
        for (int index = count - 2; index >= 0; index--)
        {
            int id = order[index];
            if (cols[id] == cols[order[index + 1]] && rows[id] == rows[order[index + 1]])
                continue;
            while (top >= lower && FeatureCross(cols[stack[top - 2]], rows[stack[top - 2]], cols[stack[top - 1]], rows[stack[top - 1]], cols[id], rows[id]) <= 0)
                top--;
            stack[top++] = id;
        }
        if (top > 1)
            top--;
        for (int index = 0; index < top; index++)
        {
            hullCols[index] = cols[stack[index]];
            hullRows[index] = rows[stack[index]];
        }
        return top;
    }

    static void FeatureRotate90Ccw(float x, float y, out float ox, out float oy)
    {
        ox = -y;
        oy = x;
    }

    static void FeatureRotate90Cw(float x, float y, out float ox, out float oy)
    {
        ox = y;
        oy = -x;
    }

    static bool FeatureFirstVecRight(float x1, float y1, float x2, float y2)
    {
        FeatureRotate90Cw(x1, y1, out float tx, out float ty);
        return tx * x2 + ty * y2 < 0f;
    }

    static void FeatureRotatingCalipers(float[] hx, float[] hy, int n, float[] out6)
    {
        float minArea = 3.402823466e+38f;
        var invLen = new float[n];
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
            double dx = hx[next] - hx[i];
            double dy = hy[next] - hy[i];
            vx[i] = (float)dx;
            vy[i] = (float)dy;
            invLen[i] = (float)(1.0 / Math.Sqrt(dx * dx + dy * dy));
        }
        float orientation = 1f;
        float baseA = orientation;
        float baseB = 0f;
        int[] seq = { bottom, right, top, left };
        var rotX = new float[4];
        var rotY = new float[4];
        int bufLeft = 0, bufBottom = 0;
        float bufA = 0, bufB = 0, bufW = 0, bufH = 0;
        for (int k = 0; k < n; k++)
        {
            rotX[0] = vx[seq[0]];
            rotY[0] = vy[seq[0]];
            FeatureRotate90Cw(vx[seq[1]], vy[seq[1]], out rotX[1], out rotY[1]);
            rotX[2] = -vx[seq[2]];
            rotY[2] = -vy[seq[2]];
            FeatureRotate90Ccw(vx[seq[3]], vy[seq[3]], out rotX[3], out rotY[3]);
            int main = 0;
            for (int i = 1; i < 4; i++)
            {
                if (FeatureFirstVecRight(rotX[i], rotY[i], rotX[main], rotY[main]))
                    main = i;
            }
            int pindex = seq[main];
            float leadX = vx[pindex] * invLen[pindex];
            float leadY = vy[pindex] * invLen[pindex];
            if (main == 0) { baseA = leadX; baseB = leadY; }
            else if (main == 1) { baseA = leadY; baseB = -leadX; }
            else if (main == 2) { baseA = -leadX; baseB = -leadY; }
            else { baseA = -leadY; baseB = leadX; }
            seq[main] += 1;
            if (seq[main] == n)
                seq[main] = 0;
            float dx = hx[seq[1]] - hx[seq[3]];
            float dy = hy[seq[1]] - hy[seq[3]];
            float width = dx * baseA + dy * baseB;
            dx = hx[seq[2]] - hx[seq[0]];
            dy = hy[seq[2]] - hy[seq[0]];
            float height = -dx * baseB + dy * baseA;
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
        out6[0] = (c1 * b2 - c2 * b1) * idet;
        out6[1] = (a1 * c2 - a2 * c1) * idet;
        out6[2] = a1 * bufW;
        out6[3] = b1 * bufW;
        out6[4] = a2 * bufH;
        out6[5] = b2 * bufH;
    }

    static void FeatureMinAreaRect(int[] cols, int[] rows, out double cx, out double cy, out double width, out double height, out double angle)
    {
        int count = cols.Length;
        var hullC = new int[count];
        var hullR = new int[count];
        int n = FeatureConvexHull(cols, rows, hullC, hullR);
        if (n >= 3)
        {
            double area2 = 0;
            for (int i = 0; i < n; i++)
            {
                int j = i + 1 == n ? 0 : i + 1;
                area2 += (double)hullC[i] * hullR[j] - (double)hullC[j] * hullR[i];
            }
            if (area2 < 0)
            {
                for (int i = 0; i < n / 2; i++)
                {
                    (hullC[i], hullC[n - 1 - i]) = (hullC[n - 1 - i], hullC[i]);
                    (hullR[i], hullR[n - 1 - i]) = (hullR[n - 1 - i], hullR[i]);
                }
            }
        }
        cx = FeatureF32(hullC[0]);
        cy = FeatureF32(hullR[0]);
        width = 0;
        height = 0;
        double ang = -FeaturePi / 2.0;
        if (n > 2)
        {
            var hx = new float[n];
            var hy = new float[n];
            for (int i = 0; i < n; i++)
            {
                hx[i] = hullC[i];
                hy[i] = hullR[i];
            }
            var out6 = new float[6];
            FeatureRotatingCalipers(hx, hy, n, out6);
            cx = out6[0] + (out6[2] + out6[4]) * 0.5f;
            cy = out6[1] + (out6[3] + out6[5]) * 0.5f;
            width = FeatureF32(Math.Sqrt((double)out6[4] * out6[4] + (double)out6[5] * out6[5]));
            height = FeatureF32(Math.Sqrt((double)out6[2] * out6[2] + (double)out6[3] * out6[3]));
            if (out6[2] == 0f && out6[3] > 0f)
                (width, height) = (height, width);
            else
                ang = -Math.Atan2(out6[2], out6[3]);
        }
        else if (n == 2)
        {
            double dx = hullC[0] - hullC[1];
            double dy = hullR[0] - hullR[1];
            cx = ((float)hullC[0] + hullC[1]) * 0.5f;
            cy = ((float)hullR[0] + hullR[1]) * 0.5f;
            width = 0;
            height = FeatureF32(Math.Sqrt(dx * dx + dy * dy));
            if (dx == 0)
                (width, height) = (height, width);
            else if (dy < 0)
            {
                ang = Math.Atan2(dy, dx);
                (width, height) = (height, width);
            }
            else if (dy > 0)
                ang = -Math.Atan2(dx, dy);
        }
        angle = FeatureF32(ang * 180.0 / FeaturePi);
    }

    static bool FeatureCircleCovers(double cx, double cy, double radius, int[] cols, int[] rows, int n)
    {
        double limit = radius + 1e-9;
        double limitSq = limit * limit;
        for (int i = 0; i < n; i++)
        {
            double dx = cols[i] - cx;
            double dy = rows[i] - cy;
            if (dx * dx + dy * dy > limitSq)
                return false;
        }
        return true;
    }

    static void FeatureMinEnclosingCircle(int[] cols, int[] rows, out double cx, out double cy, out double radius)
    {
        int count = cols.Length;
        var hullC = new int[count];
        var hullR = new int[count];
        int n = FeatureConvexHull(cols, rows, hullC, hullR);
        if (n == 1)
        {
            cx = FeatureF32(hullC[0]);
            cy = FeatureF32(hullR[0]);
            radius = FeatureF32(1.0e-4);
            return;
        }
        double best = 1e300;
        double bestC = 0, bestR = 0;
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                double cc = 0.5 * (hullC[i] + hullC[j]);
                double cr = 0.5 * (hullR[i] + hullR[j]);
                double rad = 0.5 * Math.Sqrt((hullC[j] - hullC[i]) * (double)(hullC[j] - hullC[i]) + (hullR[j] - hullR[i]) * (double)(hullR[j] - hullR[i]));
                if (rad < best && FeatureCircleCovers(cc, cr, rad, hullC, hullR, n))
                {
                    best = rad;
                    bestC = cc;
                    bestR = cr;
                }
            }
        }
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                for (int k = j + 1; k < n; k++)
                {
                    double c0 = hullC[i], r0 = hullR[i], c1 = hullC[j], r1 = hullR[j], c2 = hullC[k], r2 = hullR[k];
                    double d = 2.0 * (c0 * (r1 - r2) + c1 * (r2 - r0) + c2 * (r0 - r1));
                    if (Math.Abs(d) < 1e-12)
                        continue;
                    double ux = ((c0 * c0 + r0 * r0) * (r1 - r2) + (c1 * c1 + r1 * r1) * (r2 - r0) + (c2 * c2 + r2 * r2) * (r0 - r1)) / d;
                    double uy = ((c0 * c0 + r0 * r0) * (c2 - c1) + (c1 * c1 + r1 * r1) * (c0 - c2) + (c2 * c2 + r2 * r2) * (c1 - c0)) / d;
                    double rad = Math.Sqrt((c0 - ux) * (c0 - ux) + (r0 - uy) * (r0 - uy));
                    if (rad < best && FeatureCircleCovers(ux, uy, rad, hullC, hullR, n))
                    {
                        best = rad;
                        bestC = ux;
                        bestR = uy;
                    }
                }
            }
        }
        cx = FeatureF32(bestC);
        cy = FeatureF32(bestR);
        radius = FeatureF32(best) + 1.0e-4f;
    }

    static bool SmallestRectangle2Managed(Region region, out double row, out double column, out double phi, out double length1, out double length2)
    {
        row = column = phi = length1 = length2 = 0;
        byte[] mask = FeatureMask(region);
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
            if (mask[i] != 0) area++;
        FeatureLargestOuter(mask, region.Width, region.Height, out int[] cols, out int[] rows);
        if (area == 0 || cols.Length == 0)
            return false;
        FeatureMinAreaRect(cols, rows, out double cx, out double cy, out double rw, out double rh, out double angle);
        if (rw < rh)
        {
            (rw, rh) = (rh, rw);
            angle += 90.0;
        }
        while (angle >= 90.0) angle -= 180.0;
        while (angle < -90.0) angle += 180.0;
        row = cy;
        column = cx;
        phi = angle * FeaturePi / 180.0;
        length1 = rw / 2.0;
        length2 = rh / 2.0;
        return true;
    }

    static bool SmallestCircleManaged(Region region, out double row, out double column, out double radius)
    {
        row = column = radius = 0;
        byte[] mask = FeatureMask(region);
        FeatureLargestOuter(mask, region.Width, region.Height, out int[] cols, out int[] rows);
        if (cols.Length == 0)
            return false;
        FeatureMinEnclosingCircle(cols, rows, out double cx, out double cy, out radius);
        row = cy;
        column = cx;
        return true;
    }

    static void MomentsRegion2ndManaged(Region region, out double m11, out double m20, out double m02)
    {
        byte[] mask = FeatureMask(region);
        FeatureMoments(mask, region.Width, region.Height, out _, out _, out _, out double mu20, out double mu02, out double mu11);
        m11 = mu11;
        m20 = mu02;
        m02 = mu20;
    }

    static void MomentsRegion3rdManaged(Region region, out double m21, out double m12, out double m03, out double m30)
    {
        byte[] mask = FeatureMask(region);
        int width = region.Width;
        int height = region.Height;
        double mass = 0, sumR = 0, sumC = 0;
        m21 = m12 = m03 = m30 = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0)
                    continue;
                mass += 1;
                sumR += y;
                sumC += x;
            }
        }
        if (mass <= 0)
            return;
        double row = sumR / mass;
        double column = sumC / mass;
        double mu12 = 0, mu21 = 0, mu30 = 0, mu03 = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0)
                    continue;
                double dy = y - row;
                double dx = x - column;
                mu12 += dx * dy * dy;
                mu21 += dx * dx * dy;
                mu30 += dx * dx * dx;
                mu03 += dy * dy * dy;
            }
        }
        m21 = mu12;
        m12 = mu21;
        m03 = mu30;
        m30 = mu03;
    }

    static double AreaHolesManaged(Region region)
    {
        byte[] mask = FeatureMask(region);
        int width = region.Width;
        int height = region.Height;
        int padW = width + 2;
        int padH = height + 2;
        var padded = new byte[padW * padH];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
                padded[(y + 1) * padW + (x + 1)] = mask[y * width + x];
        }
        var stackR = new int[padded.Length];
        var stackC = new int[padded.Length];
        int top = 0;
        stackR[top] = 0;
        stackC[top] = 0;
        top++;
        padded[0] = 128;
        int[] dy = { -1, 0, 1, 0 };
        int[] dx = { 0, 1, 0, -1 };
        while (top > 0)
        {
            top--;
            int cr = stackR[top];
            int cc = stackC[top];
            for (int k = 0; k < 4; k++)
            {
                int nr = cr + dy[k];
                int nc = cc + dx[k];
                if ((uint)nr >= (uint)padH || (uint)nc >= (uint)padW)
                    continue;
                int at = nr * padW + nc;
                if (padded[at] != 0)
                    continue;
                padded[at] = 128;
                stackR[top] = nr;
                stackC[top] = nc;
                top++;
            }
        }
        int holes = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (padded[(y + 1) * padW + (x + 1)] == 0)
                    holes++;
            }
        }
        return holes;
    }

    static int[] FeatureOrderManaged(double[] values, bool down)
    {
        var indexes = new int[values.Length];
        for (int i = 0; i < values.Length; i++)
            indexes[i] = i;
        for (int i = 1; i < values.Length; i++)
        {
            int key = indexes[i];
            int j = i - 1;
            while (j >= 0)
            {
                if (!FeatureAfter(values[indexes[j]], values[key], down))
                    break;
                indexes[j + 1] = indexes[j];
                j--;
            }
            indexes[j + 1] = key;
        }
        return indexes;
    }

    static bool FeatureAfter(double left, double key, bool down)
    {
        bool leftNan = double.IsNaN(left);
        bool keyNan = double.IsNaN(key);
        if (leftNan || keyNan)
        {
            if (leftNan && keyNan)
                return false;
            return leftNan;
        }
        return down ? left < key : left > key;
    }

    static double FeaturePercentileManaged(double[] values, double percent)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (double.IsNaN(values[i]))
                return double.NaN;
        }
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        double virtualIndex = (sorted.Length - 1) * (percent / 100.0);
        int lo = (int)Math.Floor(virtualIndex);
        if (lo < 0)
            lo = 0;
        if (lo >= sorted.Length - 1)
            return sorted[sorted.Length - 1];
        double gamma = virtualIndex - lo;
        return sorted[lo] + gamma * (sorted[lo + 1] - sorted[lo]);
    }

    static void FeatureMoments(byte[] mask, int width, int height, out double m00, out double row, out double column, out double mu20, out double mu02, out double mu11)
    {
        double sumR = 0, sumC = 0, mass = 0;
        mu20 = mu02 = mu11 = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0)
                    continue;
                mass += 1;
                sumR += y;
                sumC += x;
            }
        }
        m00 = mass;
        if (mass <= 0)
        {
            row = 0;
            column = 0;
            return;
        }
        row = sumR / mass;
        column = sumC / mass;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0)
                    continue;
                double dy = y - row;
                double dx = x - column;
                mu20 += dx * dx;
                mu02 += dy * dy;
                mu11 += dx * dy;
            }
        }
    }

    static void FeatureEllipse(double m00, double mu20, double mu02, double mu11, out double ra, out double rb, out double phi)
    {
        if (m00 <= 0)
        {
            ra = rb = phi = 0;
            return;
        }
        double spread = Math.Sqrt((mu20 - mu02) * (mu20 - mu02) + (2.0 * mu11) * (2.0 * mu11));
        double major = (mu20 + mu02 + spread) / m00;
        double minor = (mu20 + mu02 - spread) / m00;
        if (major < 0) major = 0;
        if (minor < 0) minor = 0;
        ra = Math.Sqrt(2.0 * major);
        rb = Math.Sqrt(2.0 * minor);
        phi = mu20 + mu02 < 1e-6 ? 0.0 : 0.5 * Math.Atan2(2.0 * mu11, mu20 - mu02);
    }

    static int FeatureConnect8(byte[] mask, int width, int height)
    {
        var seen = new byte[mask.Length];
        var stackR = new int[mask.Length];
        var stackC = new int[mask.Length];
        int count = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0 || seen[y * width + x] != 0)
                    continue;
                count++;
                int top = 0;
                stackR[top] = y;
                stackC[top] = x;
                seen[y * width + x] = 1;
                top++;
                while (top > 0)
                {
                    top--;
                    int cy = stackR[top];
                    int cx = stackC[top];
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            if (dy == 0 && dx == 0)
                                continue;
                            int ny = cy + dy;
                            int nx = cx + dx;
                            if ((uint)ny >= (uint)height || (uint)nx >= (uint)width)
                                continue;
                            if (mask[ny * width + nx] == 0 || seen[ny * width + nx] != 0)
                                continue;
                            seen[ny * width + nx] = 1;
                            stackR[top] = ny;
                            stackC[top] = nx;
                            top++;
                        }
                    }
                }
            }
        }
        return count;
    }

    static int FeatureApproxPoly(int[] srcX, int[] srcY, int[] dstX, int[] dstY, double eps)
    {
        int count = srcX.Length;
        if (count == 0)
            return 0;
        int stacksz = count > 8 ? count : 8;
        var stack = new (int Start, int End)[stacksz];
        int sliceStart = 0, sliceEnd = 0;
        int rightStart = 0, rightEnd = 0;
        int startX = -1000000, startY = -1000000, endX = 0, endY = 0, ptX = 0, ptY = 0;
        int pos = 0, newCount = 0, top = 0;
        bool leEps = false;
        eps *= eps;
        for (int i = 0; i < 3; i++)
        {
            double maxDist = 0;
            pos = (pos + rightStart) % count;
            startX = srcX[pos];
            startY = srcY[pos];
            if (++pos >= count) pos = 0;
            for (int j = 1; j < count; j++)
            {
                ptX = srcX[pos];
                ptY = srcY[pos];
                if (++pos >= count) pos = 0;
                double dx = ptX - startX;
                double dy = ptY - startY;
                double dist = dx * dx + dy * dy;
                if (dist > maxDist)
                {
                    maxDist = dist;
                    rightStart = j;
                }
            }
            leEps = maxDist <= eps;
        }
        if (!leEps)
        {
            rightEnd = sliceStart = pos % count;
            sliceEnd = rightStart = (rightStart + sliceStart) % count;
            stack[top++] = (rightStart, rightEnd);
            stack[top++] = (sliceStart, sliceEnd);
        }
        else
        {
            dstX[newCount] = startX;
            dstY[newCount] = startY;
            newCount++;
        }
        while (top > 0)
        {
            (sliceStart, sliceEnd) = stack[--top];
            endX = srcX[sliceEnd];
            endY = srcY[sliceEnd];
            pos = sliceStart;
            startX = srcX[pos];
            startY = srcY[pos];
            if (++pos >= count) pos = 0;
            if (pos != sliceEnd)
            {
                double dx = endX - startX;
                double dy = endY - startY;
                double maxDist = 0;
                double segmentLen2 = dx * dx + dy * dy;
                if (dx == 0 && dy == 0)
                    throw new InvalidOperationException("近似多邊形失敗");
                while (pos != sliceEnd)
                {
                    ptX = srcX[pos];
                    ptY = srcY[pos];
                    if (++pos >= count) pos = 0;
                    double projection = (ptX - startX) * dx + (ptY - startY) * dy;
                    double distMul;
                    if (projection < 0)
                        distMul = ((ptX - startX) * (double)(ptX - startX) + (ptY - startY) * (double)(ptY - startY)) * segmentLen2;
                    else if (projection > segmentLen2)
                        distMul = ((ptX - endX) * (double)(ptX - endX) + (ptY - endY) * (double)(ptY - endY)) * segmentLen2;
                    else
                    {
                        double dist = (ptY - startY) * dx - (ptX - startX) * dy;
                        distMul = dist * dist;
                    }
                    if (distMul > maxDist)
                    {
                        maxDist = distMul;
                        rightStart = (pos + count - 1) % count;
                    }
                }
                leEps = maxDist <= eps * segmentLen2;
            }
            else
            {
                leEps = true;
                startX = srcX[sliceStart];
                startY = srcY[sliceStart];
            }
            if (leEps)
            {
                dstX[newCount] = startX;
                dstY[newCount] = startY;
                newCount++;
            }
            else
            {
                rightEnd = sliceEnd;
                sliceEnd = rightStart;
                if (top + 2 > stacksz)
                {
                    stacksz = stacksz * 3 / 2 + 2;
                    Array.Resize(ref stack, stacksz);
                }
                stack[top++] = (rightStart, rightEnd);
                stack[top++] = (sliceStart, sliceEnd);
            }
        }
        count = newCount;
        pos = count - 1;
        startX = dstX[pos];
        startY = dstY[pos];
        if (++pos >= count) pos = 0;
        int wpos = pos;
        ptX = dstX[pos];
        ptY = dstY[pos];
        if (++pos >= count) pos = 0;
        for (int i = 0; i < count && newCount > 2; i++)
        {
            endX = dstX[pos];
            endY = dstY[pos];
            if (++pos >= count) pos = 0;
            double dx = endX - startX;
            double dy = endY - startY;
            double dist = Math.Abs((ptX - startX) * dy - (ptY - startY) * dx);
            double successive = (ptX - startX) * (double)(endX - ptX) + (ptY - startY) * (double)(endY - ptY);
            if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0 && dy != 0 && successive >= 0)
            {
                newCount--;
                dstX[wpos] = startX = endX;
                dstY[wpos] = startY = endY;
                if (++wpos >= count) wpos = 0;
                ptX = dstX[pos];
                ptY = dstY[pos];
                if (++pos >= count) pos = 0;
                i++;
                continue;
            }
            dstX[wpos] = startX = ptX;
            dstY[wpos] = startY = ptY;
            if (++wpos >= count) wpos = 0;
            ptX = endX;
            ptY = endY;
        }
        return newCount;
    }

    static double[] RegionFeaturesManaged(Region region)
    {
        byte[] mask = FeatureMask(region);
        int width = region.Width;
        int height = region.Height;
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
            if (mask[i] != 0) area++;
        FeatureMoments(mask, width, height, out double m00, out double row, out double column, out double mu20, out double mu02, out double mu11);
        FeatureEllipse(m00, mu20, mu02, mu11, out double ra, out double rb, out double phi);
        int minR = height, minC = width, maxR = -1, maxC = -1;
        int boxX = 0, boxY = 0, boxW = 0, boxH = 0;
        if (area != 0)
        {
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    if (mask[y * width + x] == 0)
                        continue;
                    if (y < minR) minR = y;
                    if (y > maxR) maxR = y;
                    if (x < minC) minC = x;
                    if (x > maxC) maxC = x;
                }
            }
            boxX = minC;
            boxY = minR;
            boxW = maxC - minC + 1;
            boxH = maxR - minR + 1;
        }
        int connect = area != 0 ? FeatureConnect8(mask, width, height) : 0;
        FeatureLastOuter(mask, width, height, out int[] cols, out int[] rows);
        double peri = cols.Length > 0 ? FeatureContourLength(cols, rows) : 0;
        double circularity = peri <= 0 || area <= 0 ? 0 : (4.0 * FeaturePi * area) / (peri * peri);
        if (circularity > 1) circularity = 1;
        double compactness = area <= 0 ? 0 : (peri * peri) / (4.0 * FeaturePi * area);
        double rectLen1 = 0, rectLen2 = 0, rectPhi = 0, rectArea = 0;
        if (cols.Length >= 3)
        {
            FeatureMinAreaRect(cols, rows, out _, out _, out double rw, out double rh, out double angle);
            rectArea = rw * rh;
            rectLen1 = (rw > rh ? rw : rh) / 2.0;
            rectLen2 = (rw < rh ? rw : rh) / 2.0;
            rectPhi = angle * FeaturePi / 180.0;
        }
        double rectangularity = rectArea > 0 ? area / rectArea : 0;
        double hullArea = 0, convexity = 0, outer = 0, diameter = 0, roundness = 0, sides = 0;
        if (cols.Length > 0)
        {
            var hullC = new int[cols.Length];
            var hullR = new int[rows.Length];
            int hn = FeatureConvexHull(cols, rows, hullC, hullR);
            if (hn > 0)
            {
                var hc = hullC.AsSpan(0, hn).ToArray();
                var hr = hullR.AsSpan(0, hn).ToArray();
                hullArea = FeatureContourArea(hc, hr);
            }
            convexity = hullArea > 0 ? area / hullArea : 0;
            for (int i = 0; i < cols.Length; i++)
            {
                double dist = Math.Sqrt((cols[i] - column) * (cols[i] - column) + (rows[i] - row) * (rows[i] - row));
                if (dist > outer) outer = dist;
            }
            for (int i = 0; i < hn; i++)
            {
                for (int j = i + 1; j < hn; j++)
                {
                    double dist = Math.Sqrt((hullC[j] - hullC[i]) * (double)(hullC[j] - hullC[i]) + (hullR[j] - hullR[i]) * (double)(hullR[j] - hullR[i]));
                    if (dist > diameter) diameter = dist;
                }
            }
            if (area != 0)
            {
                double sum = 0;
                for (int i = 0; i < cols.Length; i++)
                    sum += Math.Sqrt((cols[i] - column) * (cols[i] - column) + (rows[i] - row) * (rows[i] - row));
                double mean = sum / cols.Length;
                double var = 0;
                for (int i = 0; i < cols.Length; i++)
                {
                    double dist = Math.Sqrt((cols[i] - column) * (cols[i] - column) + (rows[i] - row) * (rows[i] - row));
                    var += (dist - mean) * (dist - mean);
                }
                var = Math.Sqrt(var / cols.Length);
                roundness = mean <= 1e-6 ? 0 : 1.0 - var / mean;
                if (roundness < 0) roundness = 0;
            }
            if (peri > 0)
            {
                var ax = new int[cols.Length];
                var ay = new int[rows.Length];
                int ns = FeatureApproxPoly(cols, rows, ax, ay, 0.02 * peri);
                sides = ns < 0 ? 0 : ns;
            }
        }
        double anisometry = rb > 1e-6 ? ra / rb : 0;
        double bulkiness = area > 0 ? FeaturePi * ra * rb / area : 0;
        FeatureHoleStats(mask, width, height, out int holes, out double holeArea);
        return new[]
        {
            area, row, column, boxW, boxH, boxH != 0 ? boxW / (double)boxH : 0,
            circularity, compactness, peri, rectangularity, convexity,
            ra, rb, phi, anisometry, bulkiness, anisometry * bulkiness - 1.0,
            outer, diameter, phi,
            rectPhi, rectLen1, rectLen2,
            holes, holeArea, roundness, sides, 1 - holes,
            boxY, boxX, boxH != 0 ? boxY + boxH - 1 : 0, boxW != 0 ? boxX + boxW - 1 : 0, connect
        };
    }

    static double GrayFeatureManaged(byte[] gray, Region region, int feature)
    {
        byte[] mask = FeatureMask(region);
        var values = new List<byte>();
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                values.Add(gray[i]);
        }
        if (values.Count == 0)
            return 0;
        if (feature == 0)
            return values.Min();
        if (feature == 1)
            return values.Max();
        double sum = 0;
        for (int i = 0; i < values.Count; i++)
            sum += values[i];
        double mean = sum / values.Count;
        if (feature == 2)
            return mean;
        if (feature == 3)
        {
            double square = 0;
            for (int i = 0; i < values.Count; i++)
            {
                double delta = values[i] - mean;
                square += delta * delta;
            }
            return Math.Sqrt(square / values.Count);
        }
        values.Sort();
        int n = values.Count;
        if ((n & 1) != 0)
            return values[n / 2];
        return 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    static int FeatureBankers(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value > int.MaxValue - 1.0 || value < int.MinValue + 1.0)
            return int.MinValue;
        double bas = Math.Floor(value);
        double frac = value - bas;
        int whole = (int)bas;
        if (frac > 0.5) return whole + 1;
        if (frac < 0.5) return whole;
        return (whole & 1) != 0 ? whole + 1 : whole;
    }

    static int[] GetGrayvalManaged(ImageBuffer image, double[] rows, double[] columns)
    {
        if (image.Channels != 1 && image.Channels != 3)
            throw new ArgumentException("get_grayval 只接受灰階或三通道彩色");
        int channels = image.Channels;
        var values = new int[channels == 1 ? rows.Length : rows.Length * 3];
        for (int i = 0; i < rows.Length; i++)
        {
            int row = FeatureBankers(rows[i]);
            int column = FeatureBankers(columns[i]);
            if (row < 0 || column < 0 || row >= image.Height || column >= image.Width)
                throw new ArgumentOutOfRangeException(nameof(rows), "座標超出影像");
            int pixel = (row * image.Width + column) * channels;
            if (channels == 1)
                values[i] = image.Pixels[pixel];
            else
            {
                values[i * 3] = image.Pixels[pixel + 2];
                values[i * 3 + 1] = image.Pixels[pixel + 1];
                values[i * 3 + 2] = image.Pixels[pixel];
            }
        }
        return values;
    }

    static void FeatureApplyDomain(byte[] mask, byte[]? domain)
    {
        if (domain == null)
            return;
        for (int i = 0; i < mask.Length; i++)
        {
            if (domain[i] == 0)
                mask[i] = 0;
        }
    }

    static double FeaturePercentile(byte[] values, int n, double percent)
    {
        if (n <= 0) return 0;
        if (percent <= 0) return values[0];
        if (percent >= 100) return values[n - 1];
        double index = (percent / 100.0) * (n - 1);
        int lo = (int)Math.Floor(index);
        int hi = (int)Math.Ceiling(index);
        double frac = index - lo;
        return values[lo] * (1.0 - frac) + values[hi] * frac;
    }

    static void MinMaxGrayManaged(byte[] gray, byte[] mask, byte[]? domain, double percent, out double minimum, out double maximum, out double range)
    {
        var work = (byte[])mask.Clone();
        FeatureApplyDomain(work, domain);
        var values = new List<byte>();
        for (int i = 0; i < work.Length; i++)
        {
            if (work[i] != 0)
                values.Add(gray[i]);
        }
        if (values.Count == 0)
            throw new ArgumentException("區域是空的");
        if (percent == 0)
        {
            minimum = values.Min();
            maximum = values.Max();
        }
        else
        {
            values.Sort();
            var sorted = values.ToArray();
            minimum = FeaturePercentile(sorted, sorted.Length, percent / 2.0);
            maximum = FeaturePercentile(sorted, sorted.Length, 100.0 - percent / 2.0);
        }
        range = maximum - minimum;
    }

    static void GrayHistoManaged(byte[] gray, byte[] mask, byte[]? domain, out int[] absolute, out double[] relative)
    {
        var work = (byte[])mask.Clone();
        FeatureApplyDomain(work, domain);
        absolute = new int[256];
        int total = 0;
        for (int i = 0; i < work.Length; i++)
        {
            if (work[i] != 0)
            {
                absolute[gray[i]]++;
                total++;
            }
        }
        relative = new double[256];
        for (int i = 0; i < 256; i++)
            relative[i] = total != 0 ? absolute[i] / (double)total : 0;
    }

    static void GrayProjectionsManaged(byte[] gray, byte[] mask, byte[]? domain, int width, int height, out double[] hor, out double[] vert)
    {
        hor = new double[height];
        vert = new double[width];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int index = y * width + x;
                if (mask[index] == 0)
                    continue;
                if (domain != null && domain[index] == 0)
                    continue;
                hor[y] += gray[index];
                vert[x] += gray[index];
            }
        }
    }

    static int FeatureReflect101(int index, int length)
    {
        if (length <= 1)
            return 0;
        while (index < 0 || index >= length)
        {
            if (index < 0) index = -index;
            if (index >= length) index = 2 * length - 2 - index;
        }
        return index;
    }

    static void FeatureSepFilter(float[] src, float[] dst, int width, int height, float[] kx, float[] ky, int radius)
    {
        var tmp = new float[src.Length];
        int n = radius * 2 + 1;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++)
                {
                    int xx = FeatureReflect101(x + k - radius, width);
                    sum += src[y * width + xx] * (double)kx[k];
                }
                tmp[y * width + x] = (float)sum;
            }
        }
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++)
                {
                    int yy = FeatureReflect101(y + k - radius, height);
                    sum += tmp[yy * width + x] * (double)ky[k];
                }
                dst[y * width + x] = (float)sum;
            }
        }
    }

    static void PointsHarrisManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, double alpha, bool subpixel, out double[] rows, out double[] columns)
    {
        int pixels = width * height;
        var image = new float[pixels];
        for (int i = 0; i < pixels; i++)
            image[i] = gray[i];
        int radius = (int)Math.Ceiling(sigma * 4.0);
        if (radius < 1) radius = 1;
        int n = radius * 2 + 1;
        var smooth = new float[n];
        var first = new float[n];
        double variance = sigma * sigma;
        double sum = 0;
        for (int i = 0; i < n; i++)
        {
            double axis = i - radius;
            double value = Math.Exp(-0.5 * axis * axis / variance);
            smooth[i] = (float)value;
            sum += value;
        }
        for (int i = 0; i < n; i++)
        {
            double axis = i - radius;
            smooth[i] = (float)(smooth[i] / sum);
            first[i] = (float)((axis / variance) * smooth[i]);
        }
        var gx = new float[pixels];
        var gy = new float[pixels];
        FeatureSepFilter(image, gx, width, height, first, smooth, radius);
        FeatureSepFilter(image, gy, width, height, smooth, first, radius);
        var gxx = new float[pixels];
        var gyy = new float[pixels];
        var gxy = new float[pixels];
        for (int i = 0; i < pixels; i++)
        {
            gxx[i] = gx[i] * gx[i];
            gyy[i] = gy[i] * gy[i];
            gxy[i] = gx[i] * gy[i];
        }
        int ksize = FeatureBankers(sigma * 6.0) | 1;
        if (ksize < 3) ksize = 3;
        if (ksize > 31) ksize = 31;
        var kernel = new float[ksize];
        double scale = -0.5 / (sigma * sigma);
        double half = (ksize - 1) * 0.5;
        double ksum = 0;
        var raw = new double[ksize];
        for (int i = 0; i < ksize; i++)
        {
            double x = i - half;
            raw[i] = Math.Exp(scale * x * x);
            ksum += raw[i];
        }
        for (int i = 0; i < ksize; i++)
            kernel[i] = (float)(raw[i] / ksum);
        var sxx = new float[pixels];
        var syy = new float[pixels];
        var sxy = new float[pixels];
        FeatureSepFilter(gxx, sxx, width, height, kernel, kernel, ksize / 2);
        FeatureSepFilter(gyy, syy, width, height, kernel, kernel, ksize / 2);
        FeatureSepFilter(gxy, sxy, width, height, kernel, kernel, ksize / 2);
        var response = new float[pixels];
        float peak = 0;
        for (int i = 0; i < pixels; i++)
        {
            float det = sxx[i] * syy[i] - sxy[i] * sxy[i];
            float trace = sxx[i] + syy[i];
            response[i] = det - (float)alpha * trace * trace;
            if (response[i] > peak)
                peak = response[i];
        }
        float limit = peak * (float)threshold;
        var peakR = new List<int>();
        var peakC = new List<int>();
        var peakV = new List<float>();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float here = response[y * width + x];
                if (!(here >= limit) || !(here > 0f))
                    continue;
                if (domain != null && domain[y * width + x] == 0)
                    continue;
                bool isPeak = true;
                for (int dy = -1; dy <= 1 && isPeak; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (dy == 0 && dx == 0)
                            continue;
                        int yy = y + dy;
                        int xx = x + dx;
                        if ((uint)yy >= (uint)height || (uint)xx >= (uint)width)
                            continue;
                        if (response[yy * width + xx] > here)
                            isPeak = false;
                    }
                }
                if (!isPeak)
                    continue;
                peakR.Add(y);
                peakC.Add(x);
                peakV.Add(here);
            }
        }
        for (int i = 1; i < peakV.Count; i++)
        {
            int rr = peakR[i], cc = peakC[i];
            float vv = peakV[i];
            int j = i;
            while (j > 0 && peakV[j - 1] < vv)
            {
                peakR[j] = peakR[j - 1];
                peakC[j] = peakC[j - 1];
                peakV[j] = peakV[j - 1];
                j--;
            }
            peakR[j] = rr;
            peakC[j] = cc;
            peakV[j] = vv;
        }
        rows = new double[peakR.Count];
        columns = new double[peakC.Count];
        for (int i = 0; i < peakR.Count; i++)
        {
            if (!subpixel)
            {
                rows[i] = peakR[i];
                columns[i] = peakC[i];
                continue;
            }
            int refine = (int)Math.Ceiling(sigma * 2.0);
            if (refine < 2) refine = 2;
            int row = peakR[i], col = peakC[i];
            int row0 = Math.Max(0, row - refine);
            int row1 = Math.Min(height, row + refine + 1);
            int col0 = Math.Max(0, col - refine);
            int col1 = Math.Min(width, col + refine + 1);
            double sxxA = 0, syyA = 0, sxyA = 0, bx = 0, by = 0;
            for (int y = row0; y < row1; y++)
            {
                for (int x = col0; x < col1; x++)
                {
                    double offsetRow = y - row;
                    double offsetCol = x - col;
                    double weight = Math.Exp(-0.5 * (offsetRow * offsetRow + offsetCol * offsetCol) / (sigma * sigma));
                    double gxv = gx[y * width + x];
                    double gyv = gy[y * width + x];
                    sxxA += weight * gxv * gxv;
                    syyA += weight * gyv * gyv;
                    sxyA += weight * gxv * gyv;
                    bx += weight * (gxv * gxv * x + gxv * gyv * y);
                    by += weight * (gxv * gyv * x + gyv * gyv * y);
                }
            }
            double detA = sxxA * syyA - sxyA * sxyA;
            if (Math.Abs(detA) < 1e-6)
            {
                rows[i] = row;
                columns[i] = col;
                continue;
            }
            double refinedCol = (syyA * bx - sxyA * by) / detA;
            double refinedRow = (sxxA * by - sxyA * bx) / detA;
            if (Math.Abs(refinedRow - row) > 1.0 || Math.Abs(refinedCol - col) > 1.0)
            {
                rows[i] = row;
                columns[i] = col;
            }
            else
            {
                rows[i] = refinedRow;
                columns[i] = refinedCol;
            }
        }
    }

    static readonly string[] GraySideNames = { "center", "right", "left", "below", "above" };

    static int GrayFactsManaged(
        byte[] gray, Region region,
        out double drow, out double dcol, out double distance, out double balance, out double phi,
        out int side, out double grow, out double gcol)
    {
        byte[] mask = FeatureMask(region);
        int width = region.Width;
        int height = region.Height;
        double mass = 0, sumR = 0, sumC = 0, bright = 0, brightR = 0, brightC = 0;
        int row1 = height, col1 = width, row2 = -1, col2 = -1;
        drow = dcol = distance = phi = grow = gcol = 0;
        balance = 1;
        side = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int at = y * width + x;
                if (mask[at] == 0)
                    continue;
                mass += 1;
                sumR += y;
                sumC += x;
                double value = gray[at];
                bright += value;
                brightR += value * y;
                brightC += value * x;
                if (y < row1) row1 = y;
                if (y > row2) row2 = y;
                if (x < col1) col1 = x;
                if (x > col2) col2 = x;
            }
        }
        if (mass <= 0)
            return 1;
        grow = sumR / mass;
        gcol = sumC / mass;
        if (bright > 1e-9)
        {
            drow = brightR / bright - grow;
            dcol = brightC / bright - gcol;
        }
        GrayBalanceManaged(drow, dcol, row1, col1, row2, col2, grow, gcol, out distance, out balance, out side);
        phi = GrayBearingManaged(drow, dcol);
        return 0;
    }

    static void GrayBalanceManaged(
        double drow, double dcol, double row1, double col1, double row2, double col2, double grow, double gcol,
        out double distance, out double balance, out int side)
    {
        distance = GrayHypot(drow, dcol);
        if (distance < 1e-9)
        {
            balance = 1;
            side = 0;
            return;
        }
        if (Math.Abs(drow) > Math.Abs(dcol))
            side = drow > 0 ? 3 : 4;
        else if (Math.Abs(dcol) > Math.Abs(drow))
            side = dcol > 0 ? 1 : 2;
        else
            side = drow > 0 ? 3 : 4;
        double unitRow = drow / distance;
        double unitCol = dcol / distance;
        double reach = distance;
        bool have = false;
        if (unitRow > 1e-12)
        {
            reach = (row2 - grow) / unitRow;
            have = true;
        }
        else if (unitRow < -1e-12)
        {
            reach = (row1 - grow) / unitRow;
            have = true;
        }
        if (unitCol > 1e-12)
        {
            double limit = (col2 - gcol) / unitCol;
            reach = have ? Math.Min(reach, limit) : limit;
            have = true;
        }
        else if (unitCol < -1e-12)
        {
            double limit = (col1 - gcol) / unitCol;
            reach = have ? Math.Min(reach, limit) : limit;
        }
        balance = reach > 1e-12 ? 1.0 - distance / reach : 0.0;
        if (balance < 0) balance = 0;
        if (balance > 1) balance = 1;
    }

    static double GrayHypot(double drow, double dcol)
    {
        double row = Math.Abs(drow);
        double col = Math.Abs(dcol);
        if (row < col)
        {
            double swap = row;
            row = col;
            col = swap;
        }
        if (row == 0)
            return col;
        double ratio = col / row;
        return row * Math.Sqrt(1.0 + ratio * ratio);
    }

    static double GrayBearingManaged(double drow, double dcol)
    {
        if (Math.Abs(drow) < 1e-9 && Math.Abs(dcol) < 1e-9)
            return 0;
        double deg = Math.Atan2(drow, dcol) * (180.0 / FeaturePi);
        if (deg < 0)
            deg += 360;
        return deg;
    }

    static int GrayHalfManaged(byte[] gray, Region region, bool dark, out Region half)
    {
        half = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        int code = GrayFactsManaged(gray, region, out _, out _, out _, out _, out _, out int side, out double grow, out double gcol);
        if (code != 0)
            return code;
        if (dark)
            side = side == 1 ? 2 : side == 2 ? 1 : side == 3 ? 4 : side == 4 ? 3 : 0;
        byte[] mask = FeatureMask(region);
        var kept = new byte[mask.Length];
        if (side == 0)
        {
            Buffer.BlockCopy(mask, 0, kept, 0, mask.Length);
        }
        else
        {
            for (int y = 0; y < region.Height; y++)
            {
                for (int x = 0; x < region.Width; x++)
                {
                    int at = y * region.Width + x;
                    if (mask[at] == 0)
                        continue;
                    bool keep = side == 1 ? x > gcol : side == 2 ? x < gcol : side == 3 ? y > grow : y < grow;
                    if (keep)
                        kept[at] = 255;
                }
            }
        }
        half = RegionFromMask(region.Width, region.Height, kept);
        return 0;
    }

    static int EdgeMeansManaged(byte[] gray, Region region, out double innerMean, out double outerMean, byte[]? inner, byte[]? outer)
    {
        innerMean = 0;
        outerMean = 0;
        byte[] mask = FeatureMask(region);
        int width = region.Width;
        int height = region.Height;
        double innerSum = 0, outerSum = 0, objectSum = 0;
        int innerN = 0, outerN = 0, objectN = 0;
        if (inner != null)
            Array.Clear(inner);
        if (outer != null)
            Array.Clear(outer);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int at = y * width + x;
                if (mask[at] != 0)
                {
                    objectSum += gray[at];
                    objectN++;
                }
                bool eroded = GrayErodePixel(mask, width, height, y, x);
                bool dilated = GrayDilatePixel(mask, width, height, y, x);
                if (mask[at] != 0 && !eroded)
                {
                    innerSum += gray[at];
                    innerN++;
                    if (inner != null)
                        inner[at] = 255;
                }
                if (mask[at] == 0 && dilated)
                {
                    outerSum += gray[at];
                    outerN++;
                    if (outer != null)
                        outer[at] = 255;
                }
            }
        }
        if (objectN == 0)
            return 1;
        if (outerN == 0)
            return 2;
        innerMean = innerN > 0 ? innerSum / innerN : objectSum / objectN;
        outerMean = outerSum / outerN;
        return 0;
    }

    static int EdgeContrastManaged(byte[] gray, Region region, out double contrast)
    {
        contrast = 0;
        int code = EdgeMeansManaged(gray, region, out double innerMean, out double outerMean, null, null);
        if (code != 0)
            return code;
        contrast = innerMean - outerMean;
        return 0;
    }

    static int EdgeRingManaged(byte[] gray, Region region, bool outer, out Region ring)
    {
        ring = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        var innerMask = new byte[region.Width * region.Height];
        var outerMask = new byte[region.Width * region.Height];
        int code = EdgeMeansManaged(gray, region, out _, out _, innerMask, outerMask);
        if (code != 0)
            return code;
        ring = RegionFromMask(region.Width, region.Height, outer ? outerMask : innerMask);
        return 0;
    }

    static readonly string[] EdgeSpotSides = { "above", "below", "left", "right" };

    static int EdgeSpotManaged(
        byte[] gray, Region region,
        out double signedDiff, out double floor, out double row, out double column, out int side)
    {
        signedDiff = floor = row = column = 0;
        side = 0;
        byte[] mask = FeatureMask(region);
        var inner = new byte[mask.Length];
        int code = EdgeMeansManaged(gray, region, out _, out _, inner, null);
        if (code != 0)
            return code;
        int[] stepR = { -1, 1, 0, 0 };
        int[] stepC = { 0, 0, -1, 1 };
        bool found = false;
        double bestFloor = 0, bestSigned = 0;
        int bestRow = 0, bestCol = 0, bestSide = 0;
        for (int y = 0; y < region.Height; y++)
        {
            for (int x = 0; x < region.Width; x++)
            {
                int at = y * region.Width + x;
                if (inner[at] == 0)
                    continue;
                bool have = false;
                double localSigned = 0, localFloor = 0;
                int localSide = 0;
                for (int dir = 0; dir < 4; dir++)
                {
                    int ny = y + stepR[dir];
                    int nx = x + stepC[dir];
                    if ((uint)ny >= (uint)region.Height || (uint)nx >= (uint)region.Width)
                        continue;
                    if (mask[ny * region.Width + nx] != 0)
                        continue;
                    double signedOne = gray[at] - gray[ny * region.Width + nx];
                    double absOne = Math.Abs(signedOne);
                    if (!have || absOne < localFloor)
                    {
                        localSigned = signedOne;
                        localFloor = absOne;
                        localSide = dir;
                        have = true;
                    }
                }
                if (!have)
                    continue;
                if (!found || localFloor < bestFloor)
                {
                    bestFloor = localFloor;
                    bestSigned = localSigned;
                    bestRow = y;
                    bestCol = x;
                    bestSide = localSide;
                    found = true;
                }
            }
        }
        if (!found)
            return 2;
        signedDiff = bestSigned;
        floor = bestFloor;
        row = bestRow;
        column = bestCol;
        side = bestSide;
        return 0;
    }

    static int EdgeWeakManaged(
        byte[] gray, Region region, double limit,
        out double weakCount, out double floor, out Region weak)
    {
        weakCount = 0;
        floor = 0;
        weak = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        byte[] mask = FeatureMask(region);
        var inner = new byte[mask.Length];
        int code = EdgeMeansManaged(gray, region, out _, out _, inner, null);
        if (code != 0)
            return code;
        int[] stepR = { -1, 1, 0, 0 };
        int[] stepC = { 0, 0, -1, 1 };
        bool found = false;
        double bestFloor = 0;
        int hits = 0;
        var kept = new byte[mask.Length];
        for (int y = 0; y < region.Height; y++)
        {
            for (int x = 0; x < region.Width; x++)
            {
                int at = y * region.Width + x;
                if (inner[at] == 0)
                    continue;
                bool have = false;
                double localFloor = 0;
                for (int dir = 0; dir < 4; dir++)
                {
                    int ny = y + stepR[dir];
                    int nx = x + stepC[dir];
                    if ((uint)ny >= (uint)region.Height || (uint)nx >= (uint)region.Width)
                        continue;
                    if (mask[ny * region.Width + nx] != 0)
                        continue;
                    double absOne = Math.Abs(gray[at] - gray[ny * region.Width + nx]);
                    if (!have || absOne < localFloor)
                    {
                        localFloor = absOne;
                        have = true;
                    }
                }
                if (!have)
                    continue;
                if (!found || localFloor < bestFloor)
                {
                    bestFloor = localFloor;
                    found = true;
                }
                if (localFloor <= limit + 1e-9)
                {
                    hits++;
                    kept[at] = 255;
                }
            }
        }
        if (!found)
            return 2;
        weakCount = hits;
        floor = bestFloor;
        weak = RegionFromMask(region.Width, region.Height, kept);
        return 0;
    }

    static void BandOrder(ref double low, ref double high)
    {
        if (low > high)
            (low, high) = (high, low);
    }

    static int BandCountManaged(byte[] gray, Region region, double low, double high, out double count, out double area)
    {
        count = 0;
        area = 0;
        BandOrder(ref low, ref high);
        byte[] mask = FeatureMask(region);
        int hit = 0;
        int objectN = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            objectN++;
            double value = gray[i];
            if (value >= low && value <= high)
                hit++;
        }
        if (objectN == 0)
            return 1;
        count = hit;
        area = objectN;
        return 0;
    }

    static int BandRegionManaged(byte[] gray, Region region, double low, double high, out Region band)
    {
        band = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        BandOrder(ref low, ref high);
        byte[] mask = FeatureMask(region);
        var kept = new byte[mask.Length];
        int objectN = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            objectN++;
            double value = gray[i];
            if (value >= low && value <= high)
                kept[i] = 255;
        }
        if (objectN == 0)
            return 1;
        band = RegionFromMask(region.Width, region.Height, kept);
        return 0;
    }

    static int GrayExtremeManaged(byte[] gray, Region region, bool bright, out double row, out double column, out double value)
    {
        row = column = value = 0;
        byte[] mask = FeatureMask(region);
        bool found = false;
        int bestRow = 0, bestCol = 0, bestValue = 0;
        for (int y = 0; y < region.Height; y++)
        {
            for (int x = 0; x < region.Width; x++)
            {
                int at = y * region.Width + x;
                if (mask[at] == 0)
                    continue;
                int sample = gray[at];
                if (!found || (bright ? sample > bestValue : sample < bestValue))
                {
                    bestValue = sample;
                    bestRow = y;
                    bestCol = x;
                    found = true;
                }
            }
        }
        if (!found)
            return 1;
        row = bestRow;
        column = bestCol;
        value = bestValue;
        return 0;
    }

    static int ObjectHist(byte[] gray, Region region, out byte[] mask, out int[] hist, out int area)
    {
        mask = FeatureMask(region);
        area = 0;
        GrayHistoManaged(gray, mask, null, out hist, out _);
        for (int i = 0; i < hist.Length; i++)
            area += hist[i];
        return area == 0 ? 1 : 0;
    }

    static void HistSpan(int[] hist, out int low, out int high)
    {
        low = 0;
        high = 0;
        for (int i = 0; i < 256; i++)
        {
            if (hist[i] != 0)
            {
                low = i;
                break;
            }
        }
        for (int i = 255; i >= 0; i--)
        {
            if (hist[i] != 0)
            {
                high = i;
                break;
            }
        }
    }

    static void HistModes(int[] hist, out int mode, out int count, out int second, out int secondCount)
    {
        mode = 0;
        for (int i = 1; i < 256; i++)
        {
            if (hist[i] > hist[mode])
                mode = i;
        }
        count = hist[mode];
        second = -1;
        secondCount = 0;
        for (int i = 0; i < 256; i++)
        {
            if (i == mode)
                continue;
            if (hist[i] > secondCount)
            {
                secondCount = hist[i];
                second = i;
            }
        }
        if (secondCount == 0)
            second = mode;
    }

    static Region KeepGray(byte[] gray, byte[] mask, int width, int height, int value)
    {
        var kept = new byte[mask.Length];
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0 && gray[i] == value)
                kept[i] = 255;
        }
        return RegionFromMask(width, height, kept);
    }

    static int GraySpanManaged(byte[] gray, Region region, out double low, out double high)
    {
        low = 0;
        high = 0;
        int code = ObjectHist(gray, region, out _, out int[] hist, out _);
        if (code != 0)
            return code;
        HistSpan(hist, out int lowI, out int highI);
        low = lowI;
        high = highI;
        return 0;
    }

    static int PeakRegionManaged(byte[] gray, Region region, out Region peak)
    {
        peak = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        int code = ObjectHist(gray, region, out byte[] mask, out int[] hist, out _);
        if (code != 0)
            return code;
        HistSpan(hist, out _, out int high);
        peak = KeepGray(gray, mask, region.Width, region.Height, high);
        return 0;
    }

    static int GrayModesManaged(
        byte[] gray, Region region,
        out double mode, out double count, out double second, out double secondCount, out double area)
    {
        mode = count = second = secondCount = area = 0;
        int code = ObjectHist(gray, region, out _, out int[] hist, out int objectN);
        if (code != 0)
            return code;
        HistModes(hist, out int modeI, out int countI, out int secondI, out int secondN);
        mode = modeI;
        count = countI;
        second = secondI;
        secondCount = secondN;
        area = objectN;
        return 0;
    }

    static int ModeRegionManaged(byte[] gray, Region region, out Region main)
    {
        main = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        int code = ObjectHist(gray, region, out byte[] mask, out int[] hist, out _);
        if (code != 0)
            return code;
        HistModes(hist, out int mode, out _, out _, out _);
        main = KeepGray(gray, mask, region.Width, region.Height, mode);
        return 0;
    }

    static bool GrayErodePixel(byte[] mask, int width, int height, int y, int x)
    {
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int ny = y + dy;
                int nx = x + dx;
                if ((uint)ny >= (uint)height || (uint)nx >= (uint)width)
                    continue;
                if (mask[ny * width + nx] == 0)
                    return false;
            }
        }
        return true;
    }

    static bool GrayDilatePixel(byte[] mask, int width, int height, int y, int x)
    {
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int ny = y + dy;
                int nx = x + dx;
                if ((uint)ny >= (uint)height || (uint)nx >= (uint)width)
                    continue;
                if (mask[ny * width + nx] != 0)
                    return true;
            }
        }
        return false;
    }

    static int AxisFactsManaged(
        Region region,
        out double phi, out double major, out double minor,
        out int row1, out int column1, out int row2, out int column2)
    {
        phi = major = minor = 0;
        row1 = column1 = row2 = column2 = 0;
        return AxisScanManaged(region, out phi, out major, out minor, out row1, out column1, out row2, out column2, null);
    }

    static int AxisRegionManaged(Region region, out Region axis)
    {
        axis = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        var spine = new byte[region.Width * region.Height];
        int code = AxisScanManaged(region, out _, out _, out _, out _, out _, out _, out _, spine);
        if (code != 0)
            return code;
        axis = MaskRuns(region.Width, region.Height, spine);
        return 0;
    }

    static int AxisScanManaged(
        Region region,
        out double phi, out double major, out double minor,
        out int row1, out int column1, out int row2, out int column2,
        byte[]? spine)
    {
        phi = major = minor = 0;
        row1 = column1 = row2 = column2 = 0;
        byte[] mask = FeatureMask(region);
        FeatureMoments(mask, region.Width, region.Height, out double mass, out double row, out double column, out double mu20, out double mu02, out double mu11);
        if (mass <= 0)
            return 1;
        FeatureEllipse(mass, mu20, mu02, mu11, out _, out _, out phi);
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        double centerAcross = -column * sine + row * cosine;
        double alongMin = 0, alongMax = 0, acrossMin = 0, acrossMax = 0, distMin = 0;
        bool found = false;
        for (int y = 0; y < region.Height; y++)
        {
            for (int x = 0; x < region.Width; x++)
            {
                if (mask[y * region.Width + x] == 0)
                    continue;
                double along = x * cosine + y * sine;
                double across = -x * sine + y * cosine;
                double dist = Math.Abs(across - centerAcross);
                if (!found)
                {
                    alongMin = alongMax = along;
                    acrossMin = acrossMax = across;
                    distMin = dist;
                    found = true;
                }
                else
                {
                    if (along < alongMin) alongMin = along;
                    if (along > alongMax) alongMax = along;
                    if (across < acrossMin) acrossMin = across;
                    if (across > acrossMax) acrossMax = across;
                    if (dist < distMin) distMin = dist;
                }
            }
        }
        if (!found)
            return 1;
        major = alongMax - alongMin + 1.0;
        minor = acrossMax - acrossMin + 1.0;
        for (int pass = 0; pass < 2; pass++)
        {
            double target = pass == 0 ? alongMin : alongMax;
            bool have = false;
            double bestDist = 0;
            int bestRow = 0, bestCol = 0;
            for (int y = 0; y < region.Height; y++)
            {
                for (int x = 0; x < region.Width; x++)
                {
                    if (mask[y * region.Width + x] == 0)
                        continue;
                    double along = x * cosine + y * sine;
                    if (Math.Abs(along - target) > 1e-6)
                        continue;
                    double across = -x * sine + y * cosine;
                    double dist = Math.Abs(across - centerAcross);
                    if (!have || dist < bestDist || (dist == bestDist && (y < bestRow || (y == bestRow && x < bestCol))))
                    {
                        have = true;
                        bestDist = dist;
                        bestRow = y;
                        bestCol = x;
                    }
                }
            }
            if (!have)
                return -1;
            if (pass == 0)
            {
                row1 = bestRow;
                column1 = bestCol;
            }
            else
            {
                row2 = bestRow;
                column2 = bestCol;
            }
        }
        if (row2 < row1 || (row2 == row1 && column2 < column1))
        {
            (row1, row2) = (row2, row1);
            (column1, column2) = (column2, column1);
        }
        if (spine != null)
        {
            Array.Clear(spine);
            for (int y = 0; y < region.Height; y++)
            {
                for (int x = 0; x < region.Width; x++)
                {
                    if (mask[y * region.Width + x] == 0)
                        continue;
                    double across = -x * sine + y * cosine;
                    if (Math.Abs(across - centerAcross) <= distMin + 1e-6)
                        spine[y * region.Width + x] = 255;
                }
            }
        }
        return 0;
    }

    static void MomentsCentralManaged(Region region, out double mu20, out double mu02, out double mu11)
    {
        MomentsRegion2ndManaged(region, out mu11, out mu02, out mu20);
    }

    static void MomentsInvarManaged(Region region, out double i1, out double i2)
    {
        MomentsRegion2ndManaged(region, out double m11, out double m20, out double m02);
        i1 = m20 + m02;
        i2 = (m02 - m20) * (m02 - m20) + 4.0 * m11 * m11;
    }

    static Region MaskRuns(int width, int height, byte[] mask)
    {
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                while (column < width && mask[row * width + column] == 0)
                    column++;
                int start = column;
                while (column < width && mask[row * width + column] != 0)
                    column++;
                if (column > start)
                {
                    rows.Add(row);
                    columns.Add(start);
                    lengths.Add(column - start);
                }
            }
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }
}
