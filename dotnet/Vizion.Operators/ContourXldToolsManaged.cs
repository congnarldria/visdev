namespace Vizion;

public static partial class Operators
{
    static bool ContourClosed(EdgePoint[] points)
    {
        if (points.Length < 3)
            return false;
        double dc = points[0].Column - points[^1].Column;
        double dr = points[0].Row - points[^1].Row;
        return Math.Sqrt(dc * dc + dr * dr) < 1.5;
    }

    static EdgePoint[][] KeepContours(List<EdgePoint[]> pieces)
    {
        var kept = new List<EdgePoint[]>();
        foreach (EdgePoint[] piece in pieces)
        {
            if (piece.Length >= 2)
                kept.Add(piece);
        }
        return kept.ToArray();
    }

    static int ApproxPoly(float[] cols, float[] rows, int count0, bool closed0, double eps, float[] outC, float[] outR)
    {
        int count = count0;
        bool closed = closed0;
        int initIters = 3;
        int sliceS = 0, sliceE = 0, rightS = 0, rightE = 0;
        int pos = 0, newCount = 0;
        bool leEps = false;
        float startC = -1000000f, startR = -1000000f, endC = 0f, endR = 0f, ptC, ptR;
        if (count == 0)
            return 0;
        if (eps < 0.0 || !(eps < 1e30))
            return -1;
        var stackS = new List<int>();
        var stackE = new List<int>();
        eps *= eps;
        if (!closed)
        {
            rightS = count;
            endC = cols[0];
            endR = rows[0];
            startC = cols[count - 1];
            startR = rows[count - 1];
            if (startC != endC || startR != endR)
            {
                sliceS = 0;
                sliceE = count - 1;
                stackS.Add(sliceS);
                stackE.Add(sliceE);
            }
            else
            {
                closed = true;
                initIters = 1;
            }
        }
        if (closed)
        {
            rightS = 0;
            for (int i = 0; i < initIters; i++)
            {
                double maxDist = 0.0;
                pos = (pos + rightS) % count;
                startC = cols[pos];
                startR = rows[pos];
                if (++pos >= count)
                    pos = 0;
                for (int j = 1; j < count; j++)
                {
                    ptC = cols[pos];
                    ptR = rows[pos];
                    if (++pos >= count)
                        pos = 0;
                    double dx = (double)ptC - startC;
                    double dy = (double)ptR - startR;
                    double dist = dx * dx + dy * dy;
                    if (dist > maxDist)
                    {
                        maxDist = dist;
                        rightS = j;
                    }
                }
                leEps = maxDist <= eps;
            }
            if (!leEps)
            {
                rightE = sliceS = pos % count;
                sliceE = rightS = (rightS + sliceS) % count;
                stackS.Add(rightS);
                stackE.Add(rightE);
                stackS.Add(sliceS);
                stackE.Add(sliceE);
            }
            else
            {
                outC[newCount] = startC;
                outR[newCount] = startR;
                newCount++;
            }
        }
        while (stackS.Count > 0)
        {
            double maxMetric = 0.0;
            int top = stackS.Count - 1;
            sliceS = stackS[top];
            sliceE = stackE[top];
            stackS.RemoveAt(top);
            stackE.RemoveAt(top);
            endC = cols[sliceE];
            endR = rows[sliceE];
            pos = sliceS;
            startC = cols[pos];
            startR = rows[pos];
            if (++pos >= count)
                pos = 0;
            if (pos != sliceE)
            {
                double dx = (double)endC - startC;
                double dy = (double)endR - startR;
                double segmentLen2 = dx * dx + dy * dy;
                if (dx == 0.0 && dy == 0.0)
                    return -1;
                while (pos != sliceE)
                {
                    ptC = cols[pos];
                    ptR = rows[pos];
                    if (++pos >= count)
                        pos = 0;
                    double projection = ((double)ptC - startC) * dx + ((double)ptR - startR) * dy;
                    double metric;
                    if (projection < 0.0)
                    {
                        double px = (double)ptC - startC;
                        double py = (double)ptR - startR;
                        metric = (px * px + py * py) * segmentLen2;
                    }
                    else if (projection > segmentLen2)
                    {
                        double px = (double)ptC - endC;
                        double py = (double)ptR - endR;
                        metric = (px * px + py * py) * segmentLen2;
                    }
                    else
                    {
                        double dist = ((double)ptR - startR) * dx - ((double)ptC - startC) * dy;
                        metric = dist * dist;
                    }
                    if (metric > maxMetric)
                    {
                        maxMetric = metric;
                        rightS = (pos + count - 1) % count;
                    }
                }
                leEps = maxMetric <= eps * segmentLen2;
            }
            else
            {
                leEps = true;
                startC = cols[sliceS];
                startR = rows[sliceS];
            }
            if (leEps)
            {
                outC[newCount] = startC;
                outR[newCount] = startR;
                newCount++;
            }
            else
            {
                rightE = sliceE;
                sliceE = rightS;
                stackS.Add(rightS);
                stackE.Add(rightE);
                stackS.Add(sliceS);
                stackE.Add(sliceE);
            }
        }
        if (!closed)
        {
            outC[newCount] = cols[count - 1];
            outR[newCount] = rows[count - 1];
            newCount++;
        }
        closed = closed0;
        count = newCount;
        pos = closed ? count - 1 : 0;
        startC = outC[pos];
        startR = outR[pos];
        if (++pos >= count)
            pos = 0;
        int wpos = pos;
        ptC = outC[pos];
        ptR = outR[pos];
        if (++pos >= count)
            pos = 0;
        for (int i = closed ? 0 : 1; i < count - (closed ? 0 : 1) && newCount > 2; i++)
        {
            endC = outC[pos];
            endR = outR[pos];
            if (++pos >= count)
                pos = 0;
            double dx = (double)endC - startC;
            double dy = (double)endR - startR;
            double dist = Math.Abs(((double)ptC - startC) * dy - ((double)ptR - startR) * dx);
            double successive = ((double)ptC - startC) * ((double)endC - ptC) + ((double)ptR - startR) * ((double)endR - ptR);
            if (dist * dist <= 0.5 * eps * (dx * dx + dy * dy) && dx != 0.0 && dy != 0.0 && successive >= 0.0)
            {
                newCount--;
                outC[wpos] = startC = endC;
                outR[wpos] = startR = endR;
                if (++wpos >= count)
                    wpos = 0;
                ptC = outC[pos];
                ptR = outR[pos];
                if (++pos >= count)
                    pos = 0;
                i++;
                continue;
            }
            outC[wpos] = startC = ptC;
            outR[wpos] = startR = ptR;
            if (++wpos >= count)
                wpos = 0;
            ptC = endC;
            ptR = endR;
        }
        if (!closed)
        {
            outC[wpos] = ptC;
            outR[wpos] = ptR;
        }
        return newCount;
    }

    static EdgePoint[][] SegmentContoursManaged(EdgePoint[][] contours, int mode, double maxDist)
    {
        var pieces = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            if (mode == 0)
                SegmentLinesManaged(points, maxDist, pieces);
            else
                SegmentAngleManaged(points, maxDist, pieces);
        }
        return KeepContours(pieces);
    }

    static void SegmentLinesManaged(EdgePoint[] points, double epsilon, List<EdgePoint[]> pieces)
    {
        int n = points.Length;
        if (n < 1)
            return;
        var fc = new float[n];
        var fr = new float[n];
        var ac = new float[n];
        var ar = new float[n];
        for (int i = 0; i < n; i++)
        {
            fc[i] = (float)points[i].Column;
            fr[i] = (float)points[i].Row;
        }
        bool closed = ContourClosed(points);
        double eps = epsilon > 0.2 ? epsilon : 0.2;
        int approxN = ApproxPoly(fc, fr, n, closed, eps, ac, ar);
        if (approxN < 0)
            throw new InvalidOperationException("輪廓近似失敗");
        int span = closed ? approxN : approxN - 1;
        int made = 0;
        for (int i = 0; i < span; i++)
        {
            int j = (i + 1) % approxN;
            double sc = ac[i], sr = ar[i], ec = ac[j], er = ar[j];
            if (Math.Sqrt((ec - sc) * (ec - sc) + (er - sr) * (er - sr)) < 0.5)
                continue;
            pieces.Add(new[] { new EdgePoint(sr, sc), new EdgePoint(er, ec) });
            made++;
        }
        if (made == 0)
            pieces.Add((EdgePoint[])points.Clone());
    }

    static void SegmentAngleManaged(EdgePoint[] points, double threshold, List<EdgePoint[]> pieces)
    {
        int n = points.Length;
        if (n < 3)
        {
            pieces.Add((EdgePoint[])points.Clone());
            return;
        }
        bool closed = ContourClosed(points);
        int work = closed ? n - 1 : n;
        var cuts = new List<int>();
        for (int i = 0; i < work; i++)
        {
            if (!closed && (i == 0 || i == work - 1))
                continue;
            int prev = (i - 1 + work) % work;
            int next = (i + 1) % work;
            if (TurnAngle(points[prev], points[i], points[next]) >= threshold)
                cuts.Add(i);
        }
        if (cuts.Count == 0)
        {
            pieces.Add((EdgePoint[])points.Clone());
            return;
        }
        var ordered = new List<int>();
        if (!closed)
        {
            ordered.Add(0);
            ordered.AddRange(cuts);
            ordered.Add(work - 1);
        }
        else
        {
            ordered.AddRange(cuts);
            ordered.Add(cuts[0] + work);
        }
        var seen = new List<int>();
        foreach (int index in ordered)
        {
            if (seen.Count == 0 || seen[^1] != index)
                seen.Add(index);
        }
        int made = 0;
        for (int i = 0; i + 1 < seen.Count; i++)
        {
            int start = seen[i];
            int end = seen[i + 1];
            int len = end - start + 1;
            var piece = new EdgePoint[len];
            double length = 0.0;
            for (int k = 0; k < len; k++)
            {
                piece[k] = points[(start + k) % work];
                if (k > 0)
                {
                    double dc = piece[k].Column - piece[k - 1].Column;
                    double dr = piece[k].Row - piece[k - 1].Row;
                    length += Math.Sqrt(dc * dc + dr * dr);
                }
            }
            if (length >= 1.0 && len >= 2)
            {
                pieces.Add(piece);
                made++;
            }
        }
        if (made == 0)
            pieces.Add((EdgePoint[])points.Clone());
    }

    static double TurnAngle(EdgePoint a, EdgePoint b, EdgePoint c)
    {
        ContourUnit(a, b, out double ic, out double ir);
        ContourUnit(b, c, out double oc, out double orow);
        double dot = ic * oc + ir * orow;
        if (dot > 1.0) dot = 1.0;
        if (dot < -1.0) dot = -1.0;
        return Math.Acos(dot);
    }

    static void ContourUnit(EdgePoint a, EdgePoint b, out double uc, out double ur)
    {
        double dc = b.Column - a.Column;
        double dr = b.Row - a.Row;
        double len = Math.Sqrt(dc * dc + dr * dr);
        if (len == 0.0)
            len = 1.0;
        uc = dc / len;
        ur = dr / len;
    }

    static EdgePoint[][] SmoothContoursManaged(EdgePoint[][] contours, int width)
    {
        var output = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
            output.Add(SmoothOne(contour ?? Array.Empty<EdgePoint>(), width));
        return KeepContours(output);
    }

    static EdgePoint[] SmoothOne(EdgePoint[] points, int width)
    {
        int n = points.Length;
        if (width < 3)
            width = 3;
        if ((width & 1) == 0)
            width += 1;
        int half = width / 2;
        bool closed = ContourClosed(points);
        int work = closed ? n - 1 : n;
        if (work < 3)
            return (EdgePoint[])points.Clone();
        double sigma = half / 2.0;
        if (sigma < 1e-6)
            sigma = 1e-6;
        var weights = new double[width];
        for (int k = 0; k < width; k++)
        {
            double offset = k - half;
            weights[k] = Math.Exp(-0.5 * (offset / sigma) * (offset / sigma));
        }
        var smoothed = new EdgePoint[closed ? work + 1 : work];
        for (int i = 0; i < work; i++)
        {
            double accC = 0, accR = 0, accW = 0;
            for (int k = 0; k < width; k++)
            {
                int pos = i + (k - half);
                double pc, pr;
                if (closed)
                {
                    int idx = pos % work;
                    if (idx < 0)
                        idx += work;
                    pc = points[idx].Column;
                    pr = points[idx].Row;
                }
                else if (pos < 0)
                {
                    int mirror = -pos;
                    if (mirror > work - 1)
                        mirror = work - 1;
                    pc = 2.0 * points[0].Column - points[mirror].Column;
                    pr = 2.0 * points[0].Row - points[mirror].Row;
                }
                else if (pos >= work)
                {
                    int mirror = 2 * (work - 1) - pos;
                    if (mirror < 0)
                        mirror = 0;
                    pc = 2.0 * points[work - 1].Column - points[mirror].Column;
                    pr = 2.0 * points[work - 1].Row - points[mirror].Row;
                }
                else
                {
                    pc = points[pos].Column;
                    pr = points[pos].Row;
                }
                accC += weights[k] * pc;
                accR += weights[k] * pr;
                accW += weights[k];
            }
            smoothed[i] = new EdgePoint(accR / accW, accC / accW);
        }
        if (closed)
            smoothed[work] = smoothed[0];
        return smoothed;
    }

    static EdgePoint[][] CloseContoursManaged(EdgePoint[][] contours)
    {
        var output = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            if (points.Length >= 2 && !ContourClosed(points))
            {
                var closed = new EdgePoint[points.Length + 1];
                Array.Copy(points, closed, points.Length);
                closed[^1] = points[0];
                points = closed;
            }
            output.Add(points);
        }
        return KeepContours(output);
    }

    static EdgePoint[][] SortContoursManaged(EdgePoint[][] contours, bool character, bool ascending, bool byColumn)
    {
        var ranked = new List<(double Key0, double Key1, int Order, EdgePoint[] Points)>();
        for (int i = 0; i < contours.Length; i++)
        {
            EdgePoint[] points = contours[i] ?? Array.Empty<EdgePoint>();
            if (points.Length < 2)
                continue;
            double sumC = 0, sumR = 0;
            foreach (EdgePoint point in points)
            {
                sumC += point.Column;
                sumR += point.Row;
            }
            double centerC = sumC / points.Length;
            double centerR = sumR / points.Length;
            if (character || !byColumn)
                ranked.Add((centerR, centerC, i, points));
            else
                ranked.Add((centerC, centerR, i, points));
        }
        ranked.Sort((left, right) =>
        {
            int cmp = left.Key0.CompareTo(right.Key0);
            if (cmp == 0)
                cmp = left.Key1.CompareTo(right.Key1);
            if (!ascending)
                cmp = -cmp;
            if (cmp == 0)
                cmp = left.Order.CompareTo(right.Order);
            return cmp;
        });
        var output = new EdgePoint[ranked.Count][];
        for (int i = 0; i < ranked.Count; i++)
            output[i] = ranked[i].Points;
        return output;
    }

    static void LengthXldManaged(EdgePoint[][] contours, double[] output)
    {
        for (int i = 0; i < contours.Length; i++)
        {
            EdgePoint[] points = contours[i] ?? Array.Empty<EdgePoint>();
            double length = 0;
            for (int k = 1; k < points.Length; k++)
            {
                double dc = points[k].Column - points[k - 1].Column;
                double dr = points[k].Row - points[k - 1].Row;
                length += Math.Sqrt(dc * dc + dr * dr);
            }
            output[i] = length;
        }
    }

    static EdgePoint[][] GenCrossContourManaged(double[] rows, double[] columns, double size, double angle)
    {
        double half = size / 2.0;
        double dx = Math.Cos(angle) * half;
        double dy = Math.Sin(angle) * half;
        double px = -Math.Sin(angle) * half;
        double py = Math.Cos(angle) * half;
        var contours = new EdgePoint[rows.Length * 2][];
        for (int i = 0; i < rows.Length; i++)
        {
            double r = rows[i];
            double c = columns[i];
            contours[i * 2] = new[] { new EdgePoint(r - dy, c - dx), new EdgePoint(r + dy, c + dx) };
            contours[i * 2 + 1] = new[] { new EdgePoint(r - py, c - px), new EdgePoint(r + py, c + px) };
        }
        return contours;
    }

    static void SobelDirManaged(byte[] gray, int width, int height, int size, bool sumSqrt, byte[] amp, byte[] dir)
    {
        SobelKernels(size, 1, 0, out float[] kx, out float[] ky);
        float[] dx = SepSobel(gray, width, height, kx, ky);
        SobelKernels(size, 0, 1, out kx, out ky);
        float[] dy = SepSobel(gray, width, height, kx, ky);
        for (int i = 0; i < amp.Length; i++)
        {
            float mag = sumSqrt ? MathF.Sqrt(dx[i] * dx[i] + dy[i] * dy[i]) : MathF.Abs(dx[i]) + MathF.Abs(dy[i]);
            if (mag < 0f)
                amp[i] = 0;
            else if (mag > 255f)
                amp[i] = 255;
            else
                amp[i] = (byte)mag;
            double angle = Math.Atan2(dy[i], dx[i]);
            double scaled = (angle + Math.PI) / (2.0 * Math.PI) * 255.0;
            int rounded = FeatureBankers(scaled);
            if (rounded < 0)
                rounded = 0;
            if (rounded > 255)
                rounded = 255;
            dir[i] = (byte)rounded;
        }
    }

    static int DrawRound(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value > int.MaxValue - 1.0 || value < int.MinValue + 1.0)
            return 0;
        return FeatureBankers(value);
    }

    static Region[] GenRegionContourManaged(EdgePoint[][] contours, int mode)
    {
        int boxW = 1, boxH = 1;
        foreach (EdgePoint[] contour in contours)
        {
            foreach (EdgePoint point in contour ?? Array.Empty<EdgePoint>())
            {
                int cw = (int)Math.Ceiling(point.Column) + 1;
                int ch = (int)Math.Ceiling(point.Row) + 1;
                if (cw > boxW) boxW = cw;
                if (ch > boxH) boxH = ch;
            }
        }
        var regions = new List<Region>();
        foreach (EdgePoint[] contour in contours)
        {
            EdgePoint[] points = contour ?? Array.Empty<EdgePoint>();
            if (points.Length < 2)
                continue;
            var xs = new int[points.Length];
            var ys = new int[points.Length];
            for (int i = 0; i < points.Length; i++)
            {
                xs[i] = DrawRound(points[i].Column);
                ys[i] = DrawRound(points[i].Row);
            }
            var mask = new byte[boxW * boxH];
            if (mode == 1)
                DrawPolyline(mask, boxW, boxH, xs, ys, ContourClosed(points));
            else if (points.Length < 3)
                DrawPolyline(mask, boxW, boxH, xs, ys, false);
            else
                FillPoly(mask, boxW, boxH, xs, ys);
            bool nonzero = false;
            for (int i = 0; i < mask.Length; i++)
            {
                if (mask[i] != 0)
                {
                    nonzero = true;
                    break;
                }
            }
            if (nonzero)
                regions.Add(RegionFromMask(boxW, boxH, mask));
        }
        return regions.ToArray();
    }

    static bool ClipLine(int width, int height, ref int x1, ref int y1, ref int x2, ref int y2)
    {
        long right = width - 1;
        long bottom = height - 1;
        long ax = x1, ay = y1, bx = x2, by = y2;
        if (width <= 0 || height <= 0)
            return false;
        int c1 = (ax < 0 ? 1 : 0) + (ax > right ? 2 : 0) + (ay < 0 ? 4 : 0) + (ay > bottom ? 8 : 0);
        int c2 = (bx < 0 ? 1 : 0) + (bx > right ? 2 : 0) + (by < 0 ? 4 : 0) + (by > bottom ? 8 : 0);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            if ((c1 & 12) != 0)
            {
                long a = c1 < 8 ? 0 : bottom;
                ax += (long)((double)(a - ay) * (bx - ax) / (by - ay));
                ay = a;
                c1 = (ax < 0 ? 1 : 0) + (ax > right ? 2 : 0);
            }
            if ((c2 & 12) != 0)
            {
                long a = c2 < 8 ? 0 : bottom;
                bx += (long)((double)(a - by) * (bx - ax) / (by - ay));
                by = a;
                c2 = (bx < 0 ? 1 : 0) + (bx > right ? 2 : 0);
            }
            if ((c1 & c2) == 0 && (c1 | c2) != 0)
            {
                if (c1 != 0)
                {
                    long a = c1 == 1 ? 0 : right;
                    ay += (long)((double)(a - ax) * (by - ay) / (bx - ax));
                    ax = a;
                }
                if (c2 != 0)
                {
                    long a = c2 == 1 ? 0 : right;
                    by += (long)((double)(a - bx) * (by - ay) / (bx - ax));
                    bx = a;
                }
            }
        }
        x1 = (int)ax;
        y1 = (int)ay;
        x2 = (int)bx;
        y2 = (int)by;
        return (c1 | c2) == 0;
    }

    static void DrawLine(byte[] mask, int width, int height, int x1, int y1, int x2, int y2)
    {
        int x = x1, y = y1;
        if ((uint)x1 >= (uint)width || (uint)x2 >= (uint)width || (uint)y1 >= (uint)height || (uint)y2 >= (uint)height)
        {
            if (!ClipLine(width, height, ref x1, ref y1, ref x2, ref y2))
                return;
            x = x1;
            y = y1;
        }
        int dx = x2 - x1;
        int dy = y2 - y1;
        int deltaX = 1, deltaY = 1;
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
                mask[y * width + x] = 255;
            int maskStep = err < 0 ? -1 : 0;
            err += minusDelta + (plusDelta & maskStep);
            x += minusShift + (plusShift & maskStep);
            y += minusStep + (plusStep & maskStep);
        }
    }

    static void DrawPolyline(byte[] mask, int width, int height, int[] xs, int[] ys, bool closed)
    {
        int n = xs.Length;
        if (n <= 0)
            return;
        int start = closed ? n - 1 : 0;
        int x0 = xs[start];
        int y0 = ys[start];
        for (int i = closed ? 0 : 1; i < n; i++)
        {
            DrawLine(mask, width, height, x0, y0, xs[i], ys[i]);
            x0 = xs[i];
            y0 = ys[i];
        }
    }

    struct DrawEdge
    {
        public int Y0, Y1, Next;
        public long X, Dx;
    }

    static void FillPoly(byte[] mask, int width, int height, int[] xs, int[] ys)
    {
        int n = xs.Length;
        if (n <= 0)
            return;
        var edges = new DrawEdge[n + 1];
        int edgeCount = 0;
        const int shift = 16;
        const long one = 1L << shift;
        long pt0x = xs[n - 1];
        long pt0y = ys[n - 1];
        pt0x <<= shift;
        for (int i = 0; i < n; i++)
        {
            long pt1x = ((long)xs[i]) << shift;
            long pt1y = ys[i];
            int t0x = (int)((pt0x + (one >> 1)) >> shift);
            int t0y = (int)pt0y;
            int t1x = (int)((pt1x + (one >> 1)) >> shift);
            int t1y = (int)pt1y;
            long pt0cy = pt0y;
            long pt1cy = pt1y;
            DrawLine(mask, width, height, t0x, t0y, t1x, t1y);
            if ((uint)t0x >= (uint)width || (uint)t1x >= (uint)width || (uint)t0y >= (uint)height || (uint)t1y >= (uint)height)
            {
                ClipLine(width, height, ref t0x, ref t0y, ref t1x, ref t1y);
                if (t0y != t1y)
                {
                    pt0cy = t0y;
                    pt1cy = t1y;
                }
            }
            long pt0cx = ((long)t0x) << shift;
            long pt1cx = ((long)t1x) << shift;
            if (pt0y != pt1y)
            {
                var edge = new DrawEdge();
                edge.Dx = (pt1cx - pt0cx) / (pt1cy - pt0cy);
                if (pt0y < pt1y)
                {
                    edge.Y0 = (int)pt0y;
                    edge.Y1 = (int)pt1y;
                    edge.X = pt0cx + (pt0y - pt0cy) * edge.Dx;
                }
                else
                {
                    edge.Y0 = (int)pt1y;
                    edge.Y1 = (int)pt0y;
                    edge.X = pt1cx + (pt1y - pt1cy) * edge.Dx;
                }
                edge.Next = -1;
                edges[edgeCount++] = edge;
            }
            pt0x = pt1x;
            pt0y = pt1y;
        }
        FillEdges(mask, width, height, edges, edgeCount);
    }

    static bool EdgeLess(DrawEdge a, DrawEdge b)
    {
        if (a.Y0 != b.Y0)
            return a.Y0 < b.Y0;
        if (a.X != b.X)
            return a.X < b.X;
        return a.Dx < b.Dx;
    }

    static void FillEdges(byte[] mask, int width, int height, DrawEdge[] edges, int total)
    {
        const int shift = 16;
        const long one = 1L << shift;
        if (total < 2)
            return;
        int yMax = int.MinValue, yMin = int.MaxValue;
        long xMax = unchecked((long)0xFFFFFFFFFFFFFFFFUL);
        long xMin = 0x7FFFFFFFFFFFFFFFL;
        long delta = one - 1;
        for (int i = 0; i < total; i++)
        {
            long x1 = edges[i].X + (edges[i].Y1 - edges[i].Y0) * edges[i].Dx;
            if (edges[i].Y0 < yMin) yMin = edges[i].Y0;
            if (edges[i].Y1 > yMax) yMax = edges[i].Y1;
            if (edges[i].X < xMin) xMin = edges[i].X;
            if (edges[i].X > xMax) xMax = edges[i].X;
            if (x1 < xMin) xMin = x1;
            if (x1 > xMax) xMax = x1;
        }
        if (yMax < 0 || yMin >= height || xMax < 0 || xMin >= ((long)width << shift))
            return;
        for (int i = 1; i < total; i++)
        {
            DrawEdge key = edges[i];
            int j = i;
            while (j > 0 && EdgeLess(key, edges[j - 1]))
            {
                edges[j] = edges[j - 1];
                j--;
            }
            edges[j] = key;
        }
        edges[total] = new DrawEdge { Y0 = int.MaxValue, Next = -1 };
        int index = 0;
        int head = -1;
        if (yMax > height)
            yMax = height;
        for (int y = edges[0].Y0; y < yMax; y++)
        {
            int prelast = total;
            int last = head;
            int keep = total;
            int draw = 0;
            bool clipline = y < 0;
            while (last >= 0 || (index < total && edges[index].Y0 == y))
            {
                if (last >= 0 && edges[last].Y1 == y)
                {
                    edges[prelast].Next = edges[last].Next;
                    last = edges[last].Next;
                    continue;
                }
                keep = prelast;
                if (last >= 0 && (index >= total || edges[index].Y0 > y || edges[last].X < edges[index].X))
                {
                    prelast = last;
                    last = edges[last].Next;
                }
                else if (index < total)
                {
                    edges[prelast].Next = index;
                    edges[index].Next = last;
                    prelast = index;
                    index++;
                }
                else
                {
                    break;
                }
                if (draw != 0)
                {
                    if (!clipline)
                    {
                        int x1, x2;
                        if (edges[keep].X > edges[prelast].X)
                        {
                            x1 = (int)((edges[prelast].X + delta) >> shift);
                            x2 = (int)(edges[keep].X >> shift);
                        }
                        else
                        {
                            x1 = (int)((edges[keep].X + delta) >> shift);
                            x2 = (int)(edges[prelast].X >> shift);
                        }
                        if (x1 < width && x2 >= 0)
                        {
                            if (x1 < 0) x1 = 0;
                            if (x2 >= width) x2 = width - 1;
                            for (int x = x1; x <= x2; x++)
                                mask[y * width + x] = 255;
                        }
                    }
                    edges[keep].X += edges[keep].Dx;
                    edges[prelast].X += edges[prelast].Dx;
                }
                draw ^= 1;
            }
            head = edges[total].Next;
            int keepEx = -1;
            for (;;)
            {
                int pre = total;
                int cur = edges[total].Next;
                int swapped = -1;
                while (cur >= 0 && cur != keepEx && edges[cur].Next >= 0)
                {
                    int nxt = edges[cur].Next;
                    if (edges[cur].X > edges[nxt].X)
                    {
                        edges[pre].Next = nxt;
                        edges[cur].Next = edges[nxt].Next;
                        edges[nxt].Next = cur;
                        pre = nxt;
                        swapped = pre;
                    }
                    else
                    {
                        pre = cur;
                        cur = nxt;
                    }
                }
                if (swapped < 0)
                    break;
                keepEx = swapped;
            }
            head = edges[total].Next;
        }
    }
}
