namespace Vizion;

public static partial class Operators
{
    const int SectorShift = 16;
    const int SectorOne = 1 << SectorShift;

    static readonly float[] SectorSin = {
        0.0000000f, 0.0174524f, 0.0348995f, 0.0523360f, 0.0697565f, 0.0871557f,
        0.1045285f, 0.1218693f, 0.1391731f, 0.1564345f, 0.1736482f, 0.1908090f,
        0.2079117f, 0.2249511f, 0.2419219f, 0.2588190f, 0.2756374f, 0.2923717f,
        0.3090170f, 0.3255682f, 0.3420201f, 0.3583679f, 0.3746066f, 0.3907311f,
        0.4067366f, 0.4226183f, 0.4383711f, 0.4539905f, 0.4694716f, 0.4848096f,
        0.5000000f, 0.5150381f, 0.5299193f, 0.5446390f, 0.5591929f, 0.5735764f,
        0.5877853f, 0.6018150f, 0.6156615f, 0.6293204f, 0.6427876f, 0.6560590f,
        0.6691306f, 0.6819984f, 0.6946584f, 0.7071068f, 0.7193398f, 0.7313537f,
        0.7431448f, 0.7547096f, 0.7660444f, 0.7771460f, 0.7880108f, 0.7986355f,
        0.8090170f, 0.8191520f, 0.8290376f, 0.8386706f, 0.8480481f, 0.8571673f,
        0.8660254f, 0.8746197f, 0.8829476f, 0.8910065f, 0.8987940f, 0.9063078f,
        0.9135455f, 0.9205049f, 0.9271839f, 0.9335804f, 0.9396926f, 0.9455186f,
        0.9510565f, 0.9563048f, 0.9612617f, 0.9659258f, 0.9702957f, 0.9743701f,
        0.9781476f, 0.9816272f, 0.9848078f, 0.9876883f, 0.9902681f, 0.9925462f,
        0.9945219f, 0.9961947f, 0.9975641f, 0.9986295f, 0.9993908f, 0.9998477f,
        1.0000000f, 0.9998477f, 0.9993908f, 0.9986295f, 0.9975641f, 0.9961947f,
        0.9945219f, 0.9925462f, 0.9902681f, 0.9876883f, 0.9848078f, 0.9816272f,
        0.9781476f, 0.9743701f, 0.9702957f, 0.9659258f, 0.9612617f, 0.9563048f,
        0.9510565f, 0.9455186f, 0.9396926f, 0.9335804f, 0.9271839f, 0.9205049f,
        0.9135455f, 0.9063078f, 0.8987940f, 0.8910065f, 0.8829476f, 0.8746197f,
        0.8660254f, 0.8571673f, 0.8480481f, 0.8386706f, 0.8290376f, 0.8191520f,
        0.8090170f, 0.7986355f, 0.7880108f, 0.7771460f, 0.7660444f, 0.7547096f,
        0.7431448f, 0.7313537f, 0.7193398f, 0.7071068f, 0.6946584f, 0.6819984f,
        0.6691306f, 0.6560590f, 0.6427876f, 0.6293204f, 0.6156615f, 0.6018150f,
        0.5877853f, 0.5735764f, 0.5591929f, 0.5446390f, 0.5299193f, 0.5150381f,
        0.5000000f, 0.4848096f, 0.4694716f, 0.4539905f, 0.4383711f, 0.4226183f,
        0.4067366f, 0.3907311f, 0.3746066f, 0.3583679f, 0.3420201f, 0.3255682f,
        0.3090170f, 0.2923717f, 0.2756374f, 0.2588190f, 0.2419219f, 0.2249511f,
        0.2079117f, 0.1908090f, 0.1736482f, 0.1564345f, 0.1391731f, 0.1218693f,
        0.1045285f, 0.0871557f, 0.0697565f, 0.0523360f, 0.0348995f, 0.0174524f,
        0.0000000f, -0.0174524f, -0.0348995f, -0.0523360f, -0.0697565f, -0.0871557f,
        -0.1045285f, -0.1218693f, -0.1391731f, -0.1564345f, -0.1736482f, -0.1908090f,
        -0.2079117f, -0.2249511f, -0.2419219f, -0.2588190f, -0.2756374f, -0.2923717f,
        -0.3090170f, -0.3255682f, -0.3420201f, -0.3583679f, -0.3746066f, -0.3907311f,
        -0.4067366f, -0.4226183f, -0.4383711f, -0.4539905f, -0.4694716f, -0.4848096f,
        -0.5000000f, -0.5150381f, -0.5299193f, -0.5446390f, -0.5591929f, -0.5735764f,
        -0.5877853f, -0.6018150f, -0.6156615f, -0.6293204f, -0.6427876f, -0.6560590f,
        -0.6691306f, -0.6819984f, -0.6946584f, -0.7071068f, -0.7193398f, -0.7313537f,
        -0.7431448f, -0.7547096f, -0.7660444f, -0.7771460f, -0.7880108f, -0.7986355f,
        -0.8090170f, -0.8191520f, -0.8290376f, -0.8386706f, -0.8480481f, -0.8571673f,
        -0.8660254f, -0.8746197f, -0.8829476f, -0.8910065f, -0.8987940f, -0.9063078f,
        -0.9135455f, -0.9205049f, -0.9271839f, -0.9335804f, -0.9396926f, -0.9455186f,
        -0.9510565f, -0.9563048f, -0.9612617f, -0.9659258f, -0.9702957f, -0.9743701f,
        -0.9781476f, -0.9816272f, -0.9848078f, -0.9876883f, -0.9902681f, -0.9925462f,
        -0.9945219f, -0.9961947f, -0.9975641f, -0.9986295f, -0.9993908f, -0.9998477f,
        -1.0000000f, -0.9998477f, -0.9993908f, -0.9986295f, -0.9975641f, -0.9961947f,
        -0.9945219f, -0.9925462f, -0.9902681f, -0.9876883f, -0.9848078f, -0.9816272f,
        -0.9781476f, -0.9743701f, -0.9702957f, -0.9659258f, -0.9612617f, -0.9563048f,
        -0.9510565f, -0.9455186f, -0.9396926f, -0.9335804f, -0.9271839f, -0.9205049f,
        -0.9135455f, -0.9063078f, -0.8987940f, -0.8910065f, -0.8829476f, -0.8746197f,
        -0.8660254f, -0.8571673f, -0.8480481f, -0.8386706f, -0.8290376f, -0.8191520f,
        -0.8090170f, -0.7986355f, -0.7880108f, -0.7771460f, -0.7660444f, -0.7547096f,
        -0.7431448f, -0.7313537f, -0.7193398f, -0.7071068f, -0.6946584f, -0.6819984f,
        -0.6691306f, -0.6560590f, -0.6427876f, -0.6293204f, -0.6156615f, -0.6018150f,
        -0.5877853f, -0.5735764f, -0.5591929f, -0.5446390f, -0.5299193f, -0.5150381f,
        -0.5000000f, -0.4848096f, -0.4694716f, -0.4539905f, -0.4383711f, -0.4226183f,
        -0.4067366f, -0.3907311f, -0.3746066f, -0.3583679f, -0.3420201f, -0.3255682f,
        -0.3090170f, -0.2923717f, -0.2756374f, -0.2588190f, -0.2419219f, -0.2249511f,
        -0.2079117f, -0.1908090f, -0.1736482f, -0.1564345f, -0.1391731f, -0.1218693f,
        -0.1045285f, -0.0871557f, -0.0697565f, -0.0523360f, -0.0348995f, -0.0174524f,
        -0.0000000f, 0.0174524f, 0.0348995f, 0.0523360f, 0.0697565f, 0.0871557f,
        0.1045285f, 0.1218693f, 0.1391731f, 0.1564345f, 0.1736482f, 0.1908090f,
        0.2079117f, 0.2249511f, 0.2419219f, 0.2588190f, 0.2756374f, 0.2923717f,
        0.3090170f, 0.3255682f, 0.3420201f, 0.3583679f, 0.3746066f, 0.3907311f,
        0.4067366f, 0.4226183f, 0.4383711f, 0.4539905f, 0.4694716f, 0.4848096f,
        0.5000000f, 0.5150381f, 0.5299193f, 0.5446390f, 0.5591929f, 0.5735764f,
        0.5877853f, 0.6018150f, 0.6156615f, 0.6293204f, 0.6427876f, 0.6560590f,
        0.6691306f, 0.6819984f, 0.6946584f, 0.7071068f, 0.7193398f, 0.7313537f,
        0.7431448f, 0.7547096f, 0.7660444f, 0.7771460f, 0.7880108f, 0.7986355f,
        0.8090170f, 0.8191520f, 0.8290376f, 0.8386706f, 0.8480481f, 0.8571673f,
        0.8660254f, 0.8746197f, 0.8829476f, 0.8910065f, 0.8987940f, 0.9063078f,
        0.9135455f, 0.9205049f, 0.9271839f, 0.9335804f, 0.9396926f, 0.9455186f,
        0.9510565f, 0.9563048f, 0.9612617f, 0.9659258f, 0.9702957f, 0.9743701f,
        0.9781476f, 0.9816272f, 0.9848078f, 0.9876883f, 0.9902681f, 0.9925462f,
        0.9945219f, 0.9961947f, 0.9975641f, 0.9986295f, 0.9993908f, 0.9998477f,
        1.0000000f
    };

    struct SectorPoint
    {
        public long X;
        public long Y;
    }

    sealed class SectorEdge
    {
        public int Y0;
        public int Y1;
        public long X;
        public long Dx;
        public SectorEdge? Next;
    }

    static int SectorRound(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value > int.MaxValue - 1.0 || value < int.MinValue + 1.0)
            return int.MinValue;
        double floor = Math.Floor(value);
        double frac = value - floor;
        int whole = (int)floor;
        if (frac > 0.5)
            return whole + 1;
        if (frac < 0.5)
            return whole;
        return (whole & 1) != 0 ? whole + 1 : whole;
    }

    static byte[] SectorMask(Region region)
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
                length += start;
                start = 0;
            }
            if (start >= region.Width || length <= 0)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            for (int step = 0; step < length; step++)
                mask[row * region.Width + start + step] = 255;
        }
        return mask;
    }

    static Region SectorFromMask(int width, int height, byte[] mask)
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

    static void ApproxPolyDp(int[] srcX, int[] srcY, int count0, List<int> dstX, List<int> dstY, bool closed0, double eps)
    {
        int initIters = 3;
        int sliceStart = 0, sliceEnd = 0, rightStart = 0, rightEnd = 0;
        int startX = -1000000, startY = -1000000, endX = 0, endY = 0, ptX = 0, ptY = 0;
        int pos = 0, count = count0;
        bool closed = closed0;
        bool leEps = false;
        var stack = new List<(int Start, int End)>();
        var builtX = new List<int>();
        var builtY = new List<int>();
        if (count == 0)
            return;
        eps *= eps;
        if (!closed)
        {
            rightStart = count;
            endX = srcX[0];
            endY = srcY[0];
            startX = srcX[count - 1];
            startY = srcY[count - 1];
            if (startX != endX || startY != endY)
                stack.Add((0, count - 1));
            else
            {
                closed = true;
                initIters = 1;
            }
        }
        if (closed)
        {
            rightStart = 0;
            for (int iter = 0; iter < initIters; iter++)
            {
                double maxDist = 0;
                pos = (pos + rightStart) % count;
                startX = srcX[pos];
                startY = srcY[pos];
                if (++pos >= count)
                    pos = 0;
                for (int j = 1; j < count; j++)
                {
                    ptX = srcX[pos];
                    ptY = srcY[pos];
                    if (++pos >= count)
                        pos = 0;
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
                stack.Add((rightStart, rightEnd));
                stack.Add((sliceStart, sliceEnd));
            }
            else
            {
                builtX.Add(startX);
                builtY.Add(startY);
            }
        }
        while (stack.Count > 0)
        {
            (sliceStart, sliceEnd) = stack[^1];
            stack.RemoveAt(stack.Count - 1);
            endX = srcX[sliceEnd];
            endY = srcY[sliceEnd];
            pos = sliceStart;
            startX = srcX[pos];
            startY = srcY[pos];
            if (++pos >= count)
                pos = 0;
            if (pos != sliceEnd)
            {
                double dx = endX - startX;
                double dy = endY - startY;
                double segment = dx * dx + dy * dy;
                double maxDist = 0;
                if (dx == 0 && dy == 0)
                    throw new InvalidOperationException("多邊形近似遇到重合端點");
                while (pos != sliceEnd)
                {
                    ptX = srcX[pos];
                    ptY = srcY[pos];
                    if (++pos >= count)
                        pos = 0;
                    double projection = (ptX - startX) * dx + (ptY - startY) * dy;
                    double distMul;
                    if (projection < 0)
                        distMul = ((double)(ptX - startX) * (ptX - startX) + (double)(ptY - startY) * (ptY - startY)) * segment;
                    else if (projection > segment)
                        distMul = ((double)(ptX - endX) * (ptX - endX) + (double)(ptY - endY) * (ptY - endY)) * segment;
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
                leEps = maxDist <= eps * segment;
            }
            else
            {
                leEps = true;
                startX = srcX[sliceStart];
                startY = srcY[sliceStart];
            }
            if (leEps)
            {
                builtX.Add(startX);
                builtY.Add(startY);
            }
            else
            {
                rightEnd = sliceEnd;
                sliceEnd = rightStart;
                stack.Add((rightStart, rightEnd));
                stack.Add((sliceStart, sliceEnd));
            }
        }
        if (!closed)
        {
            builtX.Add(srcX[count - 1]);
            builtY.Add(srcY[count - 1]);
        }
        closed = closed0;
        count = builtX.Count;
        pos = closed ? count - 1 : 0;
        startX = builtX[pos];
        startY = builtY[pos];
        if (++pos >= count)
            pos = 0;
        int wpos = pos;
        ptX = builtX[pos];
        ptY = builtY[pos];
        if (++pos >= count)
            pos = 0;
        int newCount = count;
        for (int i = closed ? 0 : 1; i < count - (closed ? 0 : 1) && newCount > 2; i++)
        {
            endX = builtX[pos];
            endY = builtY[pos];
            if (++pos >= count)
                pos = 0;
            double dx = endX - startX;
            double dy = endY - startY;
            double dist = Math.Abs((ptX - startX) * dy - (ptY - startY) * dx);
            double successive = (ptX - startX) * (endX - ptX) + (ptY - startY) * (endY - ptY);
            if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0 && dy != 0 && successive >= 0)
            {
                newCount--;
                builtX[wpos] = startX = endX;
                builtY[wpos] = startY = endY;
                if (++wpos >= count)
                    wpos = 0;
                ptX = builtX[pos];
                ptY = builtY[pos];
                if (++pos >= count)
                    pos = 0;
                i++;
                continue;
            }
            builtX[wpos] = startX = ptX;
            builtY[wpos] = startY = ptY;
            if (++wpos >= count)
                wpos = 0;
            ptX = endX;
            ptY = endY;
        }
        if (!closed)
        {
            builtX[wpos] = ptX;
            builtY[wpos] = ptY;
        }
        for (int i = 0; i < newCount; i++)
        {
            dstX.Add(builtX[i]);
            dstY.Add(builtY[i]);
        }
    }

    static bool ClipLine64(long width, long height, ref long x1, ref long y1, ref long x2, ref long y2)
    {
        long right = width - 1;
        long bottom = height - 1;
        if (width <= 0 || height <= 0)
            return false;
        int c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0) + (y1 < 0 ? 4 : 0) + (y1 > bottom ? 8 : 0);
        int c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0) + (y2 < 0 ? 4 : 0) + (y2 > bottom ? 8 : 0);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            if ((c1 & 12) != 0)
            {
                long a = c1 < 8 ? 0 : bottom;
                x1 += (long)((double)(a - y1) * (x2 - x1) / (y2 - y1));
                y1 = a;
                c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0);
            }
            if ((c2 & 12) != 0)
            {
                long a = c2 < 8 ? 0 : bottom;
                x2 += (long)((double)(a - y2) * (x2 - x1) / (y2 - y1));
                y2 = a;
                c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0);
            }
            if ((c1 & c2) == 0 && (c1 | c2) != 0)
            {
                if (c1 != 0)
                {
                    long a = c1 == 1 ? 0 : right;
                    y1 += (long)((double)(a - x1) * (y2 - y1) / (x2 - x1));
                    x1 = a;
                    c1 = 0;
                }
                if (c2 != 0)
                {
                    long a = c2 == 1 ? 0 : right;
                    y2 += (long)((double)(a - x2) * (y2 - y1) / (x2 - x1));
                    x2 = a;
                    c2 = 0;
                }
            }
        }
        return (c1 | c2) == 0;
    }

    static void SectorPlot(byte[] img, int width, int height, int x, int y)
    {
        if ((uint)x < (uint)width && (uint)y < (uint)height)
            img[y * width + x] = 255;
    }

    static void SectorLine(byte[] img, int width, int height, int x1, int y1, int x2, int y2)
    {
        int pt1x = x1, pt1y = y1, pt2x = x2, pt2y = y2;
        if ((uint)pt1x >= (uint)width || (uint)pt2x >= (uint)width || (uint)pt1y >= (uint)height || (uint)pt2y >= (uint)height)
        {
            long ax = pt1x, ay = pt1y, bx = pt2x, by = pt2y;
            if (!ClipLine64(width, height, ref ax, ref ay, ref bx, ref by))
                return;
            pt1x = (int)ax;
            pt1y = (int)ay;
            pt2x = (int)bx;
            pt2y = (int)by;
        }
        int deltaX = 1, deltaY = 1;
        int dx = pt2x - pt1x;
        int dy = pt2y - pt1y;
        if (dx < 0)
        {
            dx = -dx;
            dy = -dy;
            pt1x = pt2x;
            pt1y = pt2y;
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
        int px = pt1x, py = pt1y;
        for (int i = 0; i < count; i++)
        {
            SectorPlot(img, width, height, px, py);
            int mask = err < 0 ? -1 : 0;
            err += minusDelta + (plusDelta & mask);
            px += minusShift + (plusShift & mask);
            py += minusStep + (plusStep & mask);
        }
    }

    static void SectorLine2(byte[] img, int width, int height, long x1, long y1, long x2, long y2)
    {
        if (!ClipLine64((long)width << SectorShift, (long)height << SectorShift, ref x1, ref y1, ref x2, ref y2))
            return;
        long dx = x2 - x1;
        long dy = y2 - y1;
        long j = dx < 0 ? -1 : 0;
        long ax = (dx ^ j) - j;
        long i = dy < 0 ? -1 : 0;
        long ay = (dy ^ i) - i;
        long xStep, yStep;
        int ecount;
        if (ax > ay)
        {
            dy = (dy ^ j) - j;
            x1 ^= x2 & j;
            x2 ^= x1 & j;
            x1 ^= x2 & j;
            y1 ^= y2 & j;
            y2 ^= y1 & j;
            y1 ^= y2 & j;
            xStep = SectorOne;
            yStep = dy * (1 << SectorShift) / (ax | 1);
            ecount = (int)((x2 - x1) >> SectorShift);
        }
        else
        {
            dx = (dx ^ i) - i;
            x1 ^= x2 & i;
            x2 ^= x1 & i;
            x1 ^= x2 & i;
            y1 ^= y2 & i;
            y2 ^= y1 & i;
            y1 ^= y2 & i;
            xStep = dx * (1 << SectorShift) / (ay | 1);
            yStep = SectorOne;
            ecount = (int)((y2 - y1) >> SectorShift);
        }
        x1 += SectorOne >> 1;
        y1 += SectorOne >> 1;
        SectorPlot(img, width, height, (int)((x2 + (SectorOne >> 1)) >> SectorShift), (int)((y2 + (SectorOne >> 1)) >> SectorShift));
        if (ax > ay)
        {
            x1 >>= SectorShift;
            while (ecount >= 0)
            {
                SectorPlot(img, width, height, (int)x1, (int)(y1 >> SectorShift));
                x1++;
                y1 += yStep;
                ecount--;
            }
        }
        else
        {
            y1 >>= SectorShift;
            while (ecount >= 0)
            {
                SectorPlot(img, width, height, (int)(x1 >> SectorShift), (int)y1);
                x1 += xStep;
                y1++;
                ecount--;
            }
        }
    }

    static int Ellipse2Poly(double centerX, double centerY, double axesW, double axesH, int angle, int arcStart, int arcEnd, int delta, List<double> outX, List<double> outY)
    {
        while (angle < 0)
            angle += 360;
        while (angle > 360)
            angle -= 360;
        if (arcStart > arcEnd)
            (arcStart, arcEnd) = (arcEnd, arcStart);
        while (arcStart < 0)
        {
            arcStart += 360;
            arcEnd += 360;
        }
        while (arcEnd > 360)
        {
            arcEnd -= 360;
            arcStart -= 360;
        }
        if (arcEnd - arcStart > 360)
        {
            arcStart = 0;
            arcEnd = 360;
        }
        int sincosAngle = angle + (angle < 0 ? 360 : 0);
        float alpha = SectorSin[450 - sincosAngle];
        float beta = SectorSin[sincosAngle];
        for (int i = arcStart; i < arcEnd + delta; i += delta)
        {
            int sample = i;
            if (sample > arcEnd)
                sample = arcEnd;
            if (sample < 0)
                sample += 360;
            double x = axesW * SectorSin[450 - sample];
            double y = axesH * SectorSin[sample];
            outX.Add(centerX + x * alpha - y * beta);
            outY.Add(centerY + x * beta + y * alpha);
        }
        if (outX.Count == 0)
            return -1;
        if (outX.Count == 1)
        {
            outX[0] = centerX;
            outY[0] = centerY;
            outX.Add(centerX);
            outY.Add(centerY);
        }
        return outX.Count;
    }

    static void FillConvexPoly(byte[] img, int width, int height, SectorPoint[] v, int npts, int shift)
    {
        int delta = 1 << shift >> 1;
        int imin = 0;
        int edges = npts;
        long xmin = v[0].X, xmax = v[0].X, ymin = v[0].Y, ymax = v[0].Y;
        SectorPoint p0 = v[npts - 1];
        p0.X <<= SectorShift - shift;
        p0.Y <<= SectorShift - shift;
        for (int i = 0; i < npts; i++)
        {
            SectorPoint p = v[i];
            if (p.Y < ymin)
            {
                ymin = p.Y;
                imin = i;
            }
            if (p.Y > ymax) ymax = p.Y;
            if (p.X > xmax) xmax = p.X;
            if (p.X < xmin) xmin = p.X;
            p.X <<= SectorShift - shift;
            p.Y <<= SectorShift - shift;
            if (shift == 0)
                SectorLine(img, width, height, (int)(p0.X >> SectorShift), (int)(p0.Y >> SectorShift), (int)(p.X >> SectorShift), (int)(p.Y >> SectorShift));
            else
                SectorLine2(img, width, height, p0.X, p0.Y, p.X, p.Y);
            p0 = p;
        }
        xmin = (xmin + delta) >> shift;
        xmax = (xmax + delta) >> shift;
        ymin = (ymin + delta) >> shift;
        ymax = (ymax + delta) >> shift;
        if (npts < 3 || xmax < 0 || ymax < 0 || xmin >= width || ymin >= height)
            return;
        if (ymax > height - 1)
            ymax = height - 1;
        int[] idx = { imin, imin };
        int[] di = { 1, npts - 1 };
        long[] ex = { -SectorOne, -SectorOne };
        long[] edx = { 0, 0 };
        int[] ye = { (int)ymin, (int)ymin };
        int y = (int)ymin;
        do
        {
            for (int i = 0; i < 2; i++)
            {
                if (y >= ye[i])
                {
                    int idx0 = idx[i];
                    int step = di[i];
                    int at = idx0 + step;
                    if (at >= npts)
                        at -= npts;
                    for (; edges-- > 0;)
                    {
                        int ty = (int)((v[at].Y + delta) >> shift);
                        if (ty > y)
                        {
                            long xs = v[idx0].X;
                            long xe = v[at].X;
                            if (shift != SectorShift)
                            {
                                xs <<= SectorShift - shift;
                                xe <<= SectorShift - shift;
                            }
                            ye[i] = ty;
                            edx[i] = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                            ex[i] = xs;
                            idx[i] = at;
                            break;
                        }
                        idx0 = at;
                        at += step;
                        if (at >= npts)
                            at -= npts;
                    }
                }
            }
            if (edges < 0)
                break;
            if (y >= 0)
            {
                int left = ex[0] > ex[1] ? 1 : 0;
                int right = 1 - left;
                int xx1 = (int)((ex[left] + (SectorOne >> 1)) >> SectorShift);
                int xx2 = (int)((ex[right] + (SectorOne >> 1)) >> SectorShift);
                if (xx2 >= 0 && xx1 < width)
                {
                    if (xx1 < 0) xx1 = 0;
                    if (xx2 >= width) xx2 = width - 1;
                    for (int x = xx1; x <= xx2; x++)
                        img[y * width + x] = 255;
                }
            }
            ex[0] += edx[0];
            ex[1] += edx[1];
        } while (++y <= ymax);
    }

    static List<SectorEdge> CollectPolyEdges(byte[] img, int width, int height, SectorPoint[] v, int count, int shift)
    {
        int delta = (1 << shift) >> 1;
        SectorPoint pt0 = v[count - 1];
        pt0.X <<= SectorShift - shift;
        pt0.Y = (pt0.Y + delta) >> shift;
        var edges = new List<SectorEdge>();
        for (int i = 0; i < count; i++)
        {
            SectorPoint pt1 = v[i];
            pt1.X <<= SectorShift - shift;
            pt1.Y = (pt1.Y + delta) >> shift;
            SectorPoint pt0c = pt0, pt1c = pt1;
            long t0x = (pt0.X + (SectorOne >> 1)) >> SectorShift;
            long t1x = (pt1.X + (SectorOne >> 1)) >> SectorShift;
            long t0y = pt0.Y, t1y = pt1.Y;
            SectorLine(img, width, height, (int)t0x, (int)t0y, (int)t1x, (int)t1y);
            if ((ulong)t0x >= (ulong)width || (ulong)t1x >= (ulong)width || (ulong)t0y >= (ulong)height || (ulong)t1y >= (ulong)height)
            {
                ClipLine64(width, height, ref t0x, ref t0y, ref t1x, ref t1y);
                if (t0y != t1y)
                {
                    pt0c.Y = t0y;
                    pt1c.Y = t1y;
                }
            }
            pt0c.X = t0x << SectorShift;
            pt1c.X = t1x << SectorShift;
            if (pt0.Y != pt1.Y)
            {
                var edge = new SectorEdge { Dx = (pt1c.X - pt0c.X) / (pt1c.Y - pt0c.Y) };
                if (pt0.Y < pt1.Y)
                {
                    edge.Y0 = (int)pt0.Y;
                    edge.Y1 = (int)pt1.Y;
                    edge.X = pt0c.X + (pt0.Y - pt0c.Y) * edge.Dx;
                }
                else
                {
                    edge.Y0 = (int)pt1.Y;
                    edge.Y1 = (int)pt0.Y;
                    edge.X = pt1c.X + (pt1.Y - pt1c.Y) * edge.Dx;
                }
                if (edge.Y0 < edge.Y1)
                    edges.Add(edge);
            }
            pt0 = pt1;
        }
        return edges;
    }

    static void FillEdgeCollection(byte[] img, int width, int height, List<SectorEdge> edges)
    {
        int total = edges.Count;
        if (total < 2)
            return;
        int yMax = int.MinValue, yMin = int.MaxValue;
        long xMax = long.MinValue, xMin = long.MaxValue;
        int delta = SectorOne - 1;
        foreach (SectorEdge edge in edges)
        {
            long x1 = edge.X + (edge.Y1 - edge.Y0) * edge.Dx;
            if (edge.Y0 < yMin) yMin = edge.Y0;
            if (edge.Y1 > yMax) yMax = edge.Y1;
            if (edge.X < xMin) xMin = edge.X;
            if (edge.X > xMax) xMax = edge.X;
            if (x1 < xMin) xMin = x1;
            if (x1 > xMax) xMax = x1;
        }
        if (yMax < 0 || yMin >= height || xMax < 0 || xMin >= ((long)width << SectorShift))
            return;
        edges.Sort((a, b) => a.Y0 != b.Y0 ? a.Y0.CompareTo(b.Y0) : a.X != b.X ? a.X.CompareTo(b.X) : a.Dx.CompareTo(b.Dx));
        var tmp = new SectorEdge { Y0 = int.MaxValue };
        int i = 0;
        SectorEdge e = edges[0];
        if (yMax > height)
            yMax = height;
        for (int y = e.Y0; y < yMax; y++)
        {
            SectorEdge? last, prelast, keepPrelast;
            int draw = 0;
            bool clipLine = y < 0;
            prelast = tmp;
            last = tmp.Next;
            while (last != null || e.Y0 == y)
            {
                if (last != null && last.Y1 == y)
                {
                    prelast.Next = last.Next;
                    last = last.Next;
                    continue;
                }
                keepPrelast = prelast;
                if (last != null && (e.Y0 > y || last.X < e.X))
                {
                    prelast = last;
                    last = last.Next;
                }
                else if (i < total)
                {
                    prelast.Next = e;
                    e.Next = last;
                    prelast = e;
                    i++;
                    e = i < edges.Count ? edges[i] : tmp;
                }
                else
                    break;
                if (draw != 0)
                {
                    if (!clipLine)
                    {
                        int x1, x2;
                        if (keepPrelast.X > prelast.X)
                        {
                            x1 = (int)((prelast.X + delta) >> SectorShift);
                            x2 = (int)(keepPrelast.X >> SectorShift);
                        }
                        else
                        {
                            x1 = (int)((keepPrelast.X + delta) >> SectorShift);
                            x2 = (int)(prelast.X >> SectorShift);
                        }
                        if (x1 < width && x2 >= 0)
                        {
                            if (x1 < 0) x1 = 0;
                            if (x2 >= width) x2 = width - 1;
                            for (int x = x1; x <= x2; x++)
                                img[y * width + x] = 255;
                        }
                    }
                    keepPrelast.X += keepPrelast.Dx;
                    prelast.X += prelast.Dx;
                }
                draw ^= 1;
            }
            keepPrelast = null;
            do
            {
                SectorEdge? lastExchange = null;
                prelast = tmp;
                last = tmp.Next;
                while (last != keepPrelast && last?.Next != null)
                {
                    SectorEdge te = last.Next;
                    if (last.X > te.X)
                    {
                        prelast.Next = te;
                        last.Next = te.Next;
                        te.Next = last;
                        prelast = te;
                        lastExchange = prelast;
                    }
                    else
                    {
                        prelast = last;
                        last = te;
                    }
                }
                if (lastExchange == null)
                    break;
                keepPrelast = lastExchange;
            } while (keepPrelast != tmp.Next && keepPrelast != tmp);
        }
    }

    static void EllipseEx(byte[] img, int width, int height, long centerX, long centerY, long axesW, long axesH, int angle, int arcStart, int arcEnd)
    {
        if (axesW < 0) axesW = -axesW;
        if (axesH < 0) axesH = -axesH;
        long maxAxis = axesW > axesH ? axesW : axesH;
        int delta = (int)((maxAxis + (SectorOne >> 1)) >> SectorShift);
        delta = delta < 3 ? 90 : delta < 10 ? 30 : delta < 15 ? 18 : 5;
        var rawX = new List<double>();
        var rawY = new List<double>();
        if (Ellipse2Poly(centerX, centerY, axesW, axesH, angle, arcStart, arcEnd, delta, rawX, rawY) < 0)
            throw new InvalidOperationException("橢圓取樣失敗");
        var pts = new List<SectorPoint>();
        long prevX = long.MinValue, prevY = long.MinValue;
        bool havePrev = false;
        for (int i = 0; i < rawX.Count; i++)
        {
            long px = (long)SectorRound(rawX[i] / SectorOne) << SectorShift;
            long py = (long)SectorRound(rawY[i] / SectorOne) << SectorShift;
            px += SectorRound(rawX[i] - px);
            py += SectorRound(rawY[i] - py);
            if (!havePrev || px != prevX || py != prevY)
            {
                pts.Add(new SectorPoint { X = px, Y = py });
                prevX = px;
                prevY = py;
                havePrev = true;
            }
        }
        if (pts.Count <= 1)
        {
            pts.Clear();
            pts.Add(new SectorPoint { X = centerX, Y = centerY });
            pts.Add(new SectorPoint { X = centerX, Y = centerY });
        }
        if (arcEnd - arcStart >= 360)
            FillConvexPoly(img, width, height, pts.ToArray(), pts.Count, SectorShift);
        else
        {
            pts.Add(new SectorPoint { X = centerX, Y = centerY });
            FillEdgeCollection(img, width, height, CollectPolyEdges(img, width, height, pts.ToArray(), pts.Count, SectorShift));
        }
    }

    static void FillDisk(byte[] mask, int width, int height, int row, int column, int radius)
    {
        long radiusSq = (long)radius * radius;
        for (int r = -radius; r <= radius; r++)
        {
            int y = row + r;
            if ((uint)y >= (uint)height)
                continue;
            for (int x = -radius; x <= radius; x++)
            {
                int c = column + x;
                if ((uint)c < (uint)width && (long)r * r + (long)x * x <= radiusSq)
                    mask[y * width + c] = 255;
            }
        }
    }

    static double AngleSweep(double start, double end)
    {
        if (double.IsNaN(start) || double.IsInfinity(start) || double.IsNaN(end) || double.IsInfinity(end))
            throw new ArgumentOutOfRangeException(nameof(start), "角度必須是有限的數");
        double sweep = end - start;
        while (sweep < 0)
            sweep += (Math.PI * 2);
        while (sweep > (Math.PI * 2))
            sweep -= (Math.PI * 2);
        return sweep;
    }

    static void PolygonOne(Region region, double tolerance, List<int> rows, List<int> columns)
    {
        if (NativeCore.TryRegionPolygon(region, tolerance, out int[] oneRows, out int[] oneCols))
        {
            rows.AddRange(oneRows);
            columns.AddRange(oneCols);
            return;
        }
        ContourFallback(region, out int[] contourRows, out int[] contourCols);
        if (contourRows.Length == 0)
            return;
        var approxX = new List<int>();
        var approxY = new List<int>();
        ApproxPolyDp(contourCols, contourRows, contourRows.Length, approxX, approxY, true, tolerance);
        rows.AddRange(approxY);
        columns.AddRange(approxX);
    }

    /// <summary>每個物件取最大外輪廓，再用 OpenCV 5 的 approxPolyDP 收成多邊形。閉合輪廓先找遠點，距離看的是到線段的距離，最後再拿掉幾乎共線的點。</summary>
    /// <remarks>把區域外輪廓收成多邊形</remarks>
    /// <example>
    /// <code>Vizion.get_region_polygon (Region, 2, Row, Column)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="tolerance">近似誤差，單位是像素，不能是負的。</param>
    /// <param name="rows">多邊形頂點的列。</param>
    /// <param name="columns">多邊形頂點的行。</param>
    public static void GetRegionPolygon(Region region, double tolerance, out int[] rows, out int[] columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        GetRegionPolygon(new[] { region }, tolerance, out rows, out columns);
    }

    /// <summary>多個物件各自近似後，點列依序接在一起。空區域會失敗。</summary>
    /// <remarks>把區域外輪廓收成多邊形</remarks>
    /// <example>
    /// <code>Vizion.get_region_polygon (Region, 2, Row, Column)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="tolerance">近似誤差，單位是像素，不能是負的。</param>
    /// <param name="rows">多邊形頂點的列。</param>
    /// <param name="columns">多邊形頂點的行。</param>
    public static void GetRegionPolygon(IReadOnlyList<Region> regions, double tolerance, out int[] rows, out int[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (double.IsNaN(tolerance) || double.IsInfinity(tolerance) || tolerance < 0)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance 不能是負的");
        var rowList = new List<int>();
        var colList = new List<int>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            PolygonOne(region, tolerance, rowList, colList);
        }
        if (rowList.Count == 0)
            throw new ArgumentException("區域是空的");
        rows = rowList.ToArray();
        columns = colList.ToArray();
    }

    static Region CircleSectorCore(double row, double column, double radius, double startAngle, double endAngle, int width, int height)
    {
        int size = SectorRound(radius);
        if (size == int.MinValue)
            throw new ArgumentOutOfRangeException(nameof(radius), "半徑超出範圍");
        if (size < 0)
            throw new ArgumentOutOfRangeException(nameof(radius), "半徑不能是負的");
        if (NativeCore.TryRegionGenCircleSector(row, column, radius, startAngle, endAngle, width, height, out Region generated))
            return generated;
        int centerRow = SectorRound(row);
        int centerCol = SectorRound(column);
        if (centerRow == int.MinValue || centerCol == int.MinValue)
            throw new ArgumentOutOfRangeException(nameof(row), "圓心超出範圍");
        double sweep = AngleSweep(startAngle, endAngle);
        var mask = new byte[width * height];
        if (sweep > 1e-8)
        {
            if (size == 0 || sweep >= (Math.PI * 2) - 1e-6)
                FillDisk(mask, width, height, centerRow, centerCol, size);
            else
            {
                int startDeg = SectorRound(startAngle * 180.0 / Math.PI);
                int endDeg = SectorRound((startAngle + sweep) * 180.0 / Math.PI);
                EllipseEx(mask, width, height, (long)centerCol << SectorShift, (long)centerRow << SectorShift, (long)size << SectorShift, (long)size << SectorShift, 0, startDeg, endDeg);
            }
        }
        return SectorFromMask(width, height, mask);
    }

    /// <summary>角度 0 朝右，正角度在畫面上順時針。掃角先收進一整圈；幾乎為 0 得到空區域，接近一整圈或半徑 0 就畫實心圓，其餘用 OpenCV 橢圓掃描並包含圓心。</summary>
    /// <remarks>產生扇形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_circle_sector (CircleSector, 30, 40, 10, 0, rad(90))</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑，會四捨五入，不能是負的。</param>
    /// <param name="startAngle">起始角，弳度。</param>
    /// <param name="endAngle">結束角，弳度。</param>
    /// <returns>扇形區域。</returns>
    public static Region GenCircleSector(ImageBuffer? canvas, double row, double column, double radius, double startAngle, double endAngle)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        return CircleSectorCore(row, column, radius, startAngle, endAngle, width, height);
    }

    /// <summary>在預設畫布上產生扇形。</summary>
    /// <remarks>產生扇形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_circle_sector (CircleSector, 30, 40, 10, 0, rad(90))</code>
    /// </example>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。</param>
    /// <param name="startAngle">起始角，弳度。</param>
    /// <param name="endAngle">結束角，弳度。</param>
    /// <returns>扇形區域。</returns>
    public static Region GenCircleSector(double row, double column, double radius, double startAngle, double endAngle) =>
        GenCircleSector(null, row, column, radius, startAngle, endAngle);

    static Region EllipseSectorCore(double row, double column, double phi, double radius1, double radius2, double startAngle, double endAngle, int width, int height)
    {
        if (double.IsNaN(radius1) || double.IsInfinity(radius1) || double.IsNaN(radius2) || double.IsInfinity(radius2) || radius1 <= 0 || radius2 <= 0)
            throw new ArgumentOutOfRangeException(nameof(radius1), "半徑必須大於 0");
        if (double.IsNaN(phi) || double.IsInfinity(phi))
            throw new ArgumentOutOfRangeException(nameof(phi), "角度必須是有限的數");
        if (NativeCore.TryRegionGenEllipseSector(row, column, phi, radius1, radius2, startAngle, endAngle, width, height, out Region generated))
            return generated;
        int centerRow = SectorRound(row);
        int centerCol = SectorRound(column);
        int axes1 = Math.Max(1, SectorRound(radius1));
        int axes2 = Math.Max(1, SectorRound(radius2));
        int angle = SectorRound(phi * 180.0 / Math.PI);
        if (centerRow == int.MinValue || centerCol == int.MinValue || axes1 == int.MinValue || axes2 == int.MinValue || angle == int.MinValue)
            throw new ArgumentOutOfRangeException(nameof(row), "橢圓參數超出範圍");
        double sweep = AngleSweep(startAngle, endAngle);
        var mask = new byte[width * height];
        if (sweep > 1e-8)
        {
            int startDeg;
            int endDeg;
            if (sweep >= (Math.PI * 2) - 1e-6)
            {
                startDeg = 0;
                endDeg = 360;
            }
            else
            {
                startDeg = SectorRound(startAngle * 180.0 / Math.PI);
                endDeg = SectorRound((startAngle + sweep) * 180.0 / Math.PI);
            }
            EllipseEx(mask, width, height, (long)centerCol << SectorShift, (long)centerRow << SectorShift, (long)axes1 << SectorShift, (long)axes2 << SectorShift, angle, startDeg, endDeg);
        }
        return SectorFromMask(width, height, mask);
    }

    /// <summary>角度 0 沿著第一軸，正角度順時針。整圈仍用 OpenCV 橢圓掃描，不改走圓。半徑先四捨五入，小於 1 的正半徑會當成 1。</summary>
    /// <remarks>產生橢圓扇形</remarks>
    /// <example>
    /// <code>Vizion.gen_ellipse_sector (EllipseSector, 30, 40, 0, 16, 8, 0, rad(90))</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">第一軸角度，弳度。</param>
    /// <param name="radius1">第一軸半徑。</param>
    /// <param name="radius2">第二軸半徑。</param>
    /// <param name="startAngle">起始角，從第一軸量起，弳度。</param>
    /// <param name="endAngle">結束角，從第一軸量起，弳度。</param>
    /// <returns>橢圓扇形區域。</returns>
    public static Region GenEllipseSector(ImageBuffer? canvas, double row, double column, double phi, double radius1, double radius2, double startAngle, double endAngle)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        return EllipseSectorCore(row, column, phi, radius1, radius2, startAngle, endAngle, width, height);
    }

    /// <summary>在預設畫布上產生橢圓扇形。</summary>
    /// <remarks>產生橢圓扇形</remarks>
    /// <example>
    /// <code>Vizion.gen_ellipse_sector (EllipseSector, 30, 40, 0, 16, 8, 0, rad(90))</code>
    /// </example>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">第一軸角度，弳度。</param>
    /// <param name="radius1">第一軸半徑。</param>
    /// <param name="radius2">第二軸半徑。</param>
    /// <param name="startAngle">起始角，弳度。</param>
    /// <param name="endAngle">結束角，弳度。</param>
    /// <returns>橢圓扇形區域。</returns>
    public static Region GenEllipseSector(double row, double column, double phi, double radius1, double radius2, double startAngle, double endAngle) =>
        GenEllipseSector(null, row, column, phi, radius1, radius2, startAngle, endAngle);

    static Region UnionAny(Region region) => region;

    static Region UnionAny(IReadOnlyList<Region> regions)
    {
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以比較");
        return regions.Count == 1 ? regions[0] : Union(regions);
    }

    static void SameCanvas(Region left, Region right)
    {
        if (left.Width != right.Width || left.Height != right.Height)
            throw new ArgumentException("兩個區域的尺寸不同");
    }

    /// <summary>多個物件先合成再比較。Region1 的每個像素都在 Region2 裡就是 1。空區域算被包含。</summary>
    /// <remarks>區域是否被包含</remarks>
    /// <example>
    /// <code>Vizion.test_subset_region (Region1, Region2, IsSubset)</code>
    /// </example>
    /// <param name="region1">要檢查的區域。</param>
    /// <param name="region2">範圍。</param>
    /// <returns>完全落在範圍裡就是 1，否則 0。</returns>
    public static int TestSubsetRegion(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        SameCanvas(region1, region2);
        if (NativeCore.TryRegionSubset(region1, region2, out bool subset))
            return subset ? 1 : 0;
        byte[] first = SectorMask(region1);
        byte[] second = SectorMask(region2);
        for (int i = 0; i < first.Length; i++)
        {
            if (first[i] != 0 && second[i] == 0)
                return 0;
        }
        return 1;
    }

    /// <summary>物件集合會先合成再判斷是否被包含。</summary>
    /// <remarks>區域是否被包含</remarks>
    /// <example>
    /// <code>Vizion.test_subset_region (Region1, Region2, IsSubset)</code>
    /// </example>
    /// <param name="region1">要檢查的物件。</param>
    /// <param name="region2">範圍物件。</param>
    /// <returns>完全落在範圍裡就是 1，否則 0。</returns>
    public static int TestSubsetRegion(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        TestSubsetRegion(UnionAny(region1), UnionAny(region2));

    public static int TestSubsetRegion(Region region1, IReadOnlyList<Region> region2) =>
        TestSubsetRegion(region1, UnionAny(region2));

    public static int TestSubsetRegion(IReadOnlyList<Region> region1, Region region2) =>
        TestSubsetRegion(UnionAny(region1), region2);

    /// <summary>多個物件先合成再比較像素。空區域和空區域相同。</summary>
    /// <remarks>兩個區域是否相同</remarks>
    /// <example>
    /// <code>Vizion.test_equal_region (Region1, Region2, IsEqual)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>像素完全相同就是 1，否則 0。</returns>
    public static int TestEqualRegion(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        SameCanvas(region1, region2);
        if (NativeCore.TryRegionEqual(region1, region2, out bool equal))
            return equal ? 1 : 0;
        byte[] first = SectorMask(region1);
        byte[] second = SectorMask(region2);
        for (int i = 0; i < first.Length; i++)
        {
            if ((first[i] != 0) != (second[i] != 0))
                return 0;
        }
        return 1;
    }

    /// <summary>物件集合會先合成再比較。</summary>
    /// <remarks>兩個區域是否相同</remarks>
    /// <example>
    /// <code>Vizion.test_equal_region (Region1, Region2, IsEqual)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>像素完全相同就是 1，否則 0。</returns>
    public static int TestEqualRegion(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        TestEqualRegion(UnionAny(region1), UnionAny(region2));

    public static int TestEqualRegion(Region region1, IReadOnlyList<Region> region2) =>
        TestEqualRegion(region1, UnionAny(region2));

    public static int TestEqualRegion(IReadOnlyList<Region> region1, Region region2) =>
        TestEqualRegion(UnionAny(region1), region2);

    /// <summary>背景是 0，物件從 1 開始塗。後面的物件蓋掉重疊處。超過 255 個物件會失敗。</summary>
    /// <remarks>區域編成標籤</remarks>
    /// <example>
    /// <code>Vizion.region_to_label (Regions, ImageLabel)</code>
    /// </example>
    /// <param name="regions">要編號的物件。</param>
    /// <returns>標籤影像。</returns>
    public static ImageBuffer RegionToLabel(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count > 255)
            throw new ArgumentException("物件超過 255 個，灰階影像放不下");
        int width = regions.Count == 0 ? 640 : regions[0].Width;
        int height = regions.Count == 0 ? 480 : regions[0].Height;
        var labels = new byte[width * height];
        for (int index = 0; index < regions.Count; index++)
        {
            Region region = regions[index] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸不同");
            int label = index + 1;
            if (NativeCore.TryRegionPaintLabel(labels, region, label))
                continue;
            byte[] mask = SectorMask(region);
            for (int i = 0; i < mask.Length; i++)
            {
                if (mask[i] != 0)
                    labels[i] = (byte)label;
            }
        }
        return ImageBuffer.Gray(width, height, labels);
    }

    /// <summary>單一區域編成標籤 1。</summary>
    /// <remarks>區域編成標籤</remarks>
    /// <example>
    /// <code>Vizion.region_to_label (Regions, ImageLabel)</code>
    /// </example>
    /// <param name="region">要編號的區域。</param>
    /// <returns>標籤影像。</returns>
    public static ImageBuffer RegionToLabel(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return RegionToLabel(new[] { region });
    }

    static byte[] LabelGray(ImageBuffer image)
    {
        byte[] gray = image.GrayBytes();
        if (image.Domain == null)
            return gray;
        var masked = new byte[gray.Length];
        byte[] domain = SectorMask(image.Domain);
        for (int i = 0; i < gray.Length; i++)
            masked[i] = domain[i] != 0 ? gray[i] : (byte)0;
        return masked;
    }

    /// <summary>同一個灰階是一個物件，就算中間斷開。0 是背景。物件依灰階由小到大。彩色先轉亮度，定義域外不算。</summary>
    /// <remarks>標籤編成區域</remarks>
    /// <example>
    /// <code>Vizion.label_to_region (ImageLabel, Region)</code>
    /// </example>
    /// <param name="image">標籤影像。</param>
    /// <returns>每個非零灰階一個物件。</returns>
    public static Region[] LabelToRegion(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        byte[] gray = LabelGray(image);
        if (NativeCore.TryLabelToRegion(gray, image.Width, image.Height, out Region[] native))
            return native;
        var present = new bool[256];
        foreach (byte value in gray)
        {
            if (value != 0)
                present[value] = true;
        }
        var objects = new List<Region>();
        for (int value = 1; value < 256; value++)
        {
            if (!present[value])
                continue;
            var mask = new byte[gray.Length];
            for (int i = 0; i < gray.Length; i++)
                mask[i] = gray[i] == value ? (byte)255 : (byte)0;
            objects.Add(SectorFromMask(image.Width, image.Height, mask));
        }
        return objects.ToArray();
    }

    static bool SectorBounds(Region region, out int row1, out int column1, out int row2, out int column2)
    {
        if (NativeCore.TryRegionBox(region, out row1, out column1, out row2, out column2))
            return true;
        row1 = region.Height;
        column1 = region.Width;
        row2 = -1;
        column2 = -1;
        bool found = false;
        byte[] mask = SectorMask(region);
        for (int row = 0; row < region.Height; row++)
        {
            for (int column = 0; column < region.Width; column++)
            {
                if (mask[row * region.Width + column] == 0)
                    continue;
                found = true;
                if (row < row1) row1 = row;
                if (row > row2) row2 = row;
                if (column < column1) column1 = column;
                if (column > column2) column2 = column;
            }
        }
        return found;
    }

    static int SpatialCode(string direction)
    {
        string kind = (direction ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "left" => 0,
            "right" => 1,
            "above" => 2,
            "below" => 3,
            _ => throw new ArgumentException("Direction 只能是 left、right、above 或 below"),
        };
    }

    static bool SpatialHit(int row1, int column1, int row2, int column2, int refRow1, int refColumn1, int refRow2, int refColumn2, int direction)
    {
        if (NativeCore.TrySpatialHit(row1, column1, row2, column2, refRow1, refColumn1, refRow2, refColumn2, direction, out bool hit))
            return hit;
        return direction switch
        {
            0 => column2 < refColumn1,
            1 => column1 > refColumn2,
            2 => row2 < refRow1,
            _ => row1 > refRow2,
        };
    }

    /// <summary>用外接矩形比較方位。left 是候選右邊界在參考左邊界的左邊，邊貼著不算。和任何一個參考物件成立就留下。</summary>
    /// <remarks>用外接矩形挑方位</remarks>
    /// <example>
    /// <code>Vizion.select_region_spatial (Regions, Reference, Selected, 'left')</code>
    /// </example>
    /// <param name="regions">候選物件。</param>
    /// <param name="reference">參考物件。</param>
    /// <param name="direction">left、right、above 或 below。</param>
    /// <returns>方位符合的物件。</returns>
    public static Region[] SelectRegionSpatial(IReadOnlyList<Region> regions, IReadOnlyList<Region> reference, string direction)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (reference == null)
            throw new ArgumentNullException(nameof(reference));
        int code = SpatialCode(direction);
        if (regions.Count == 0)
            return Array.Empty<Region>();
        int width = regions[0].Width;
        int height = regions[0].Height;
        var boxes = new List<(int Row1, int Column1, int Row2, int Column2)>();
        foreach (Region mark in reference)
        {
            if (mark == null)
                throw new ArgumentNullException(nameof(reference));
            if (mark.Width != width || mark.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
            if (SectorBounds(mark, out int row1, out int column1, out int row2, out int column2))
                boxes.Add((row1, column1, row2, column2));
        }
        var kept = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
            if (!SectorBounds(region, out int row1, out int column1, out int row2, out int column2))
                continue;
            foreach (var box in boxes)
            {
                if (SpatialHit(row1, column1, row2, column2, box.Row1, box.Column1, box.Row2, box.Column2, code))
                {
                    kept.Add(region);
                    break;
                }
            }
        }
        return kept.ToArray();
    }

    /// <summary>單一候選與單一參考的方位挑選。</summary>
    /// <remarks>用外接矩形挑方位</remarks>
    /// <example>
    /// <code>Vizion.select_region_spatial (Regions, Reference, Selected, 'left')</code>
    /// </example>
    /// <param name="region">候選區域。</param>
    /// <param name="reference">參考區域。</param>
    /// <param name="direction">left、right、above 或 below。</param>
    /// <returns>方位符合的物件。</returns>
    public static Region[] SelectRegionSpatial(Region region, Region reference, string direction)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (reference == null)
            throw new ArgumentNullException(nameof(reference));
        return SelectRegionSpatial(new[] { region }, new[] { reference }, direction);
    }
}
