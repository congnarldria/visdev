namespace Vizion;

public static partial class Operators
{
    static readonly int[] ContourDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] ContourDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    static void SobelAmpManaged(byte[] gray, int width, int height, int size, bool sumSqrt, byte[] output)
    {
        SobelKernels(size, 1, 0, out float[] kx, out float[] ky);
        float[] dx = SepSobel(gray, width, height, kx, ky);
        SobelKernels(size, 0, 1, out kx, out ky);
        float[] dy = SepSobel(gray, width, height, kx, ky);
        for (int i = 0; i < output.Length; i++)
        {
            float mag = sumSqrt ? MathF.Sqrt(dx[i] * dx[i] + dy[i] * dy[i]) : MathF.Abs(dx[i]) + MathF.Abs(dy[i]);
            if (mag < 0f)
                output[i] = 0;
            else if (mag > 255f)
                output[i] = 255;
            else
                output[i] = (byte)mag;
        }
    }

    static void SobelKernels(int ksize, int dx, int dy, out float[] kx, out float[] ky)
    {
        int ksizeX = ksize == 1 && dx > 0 ? 3 : ksize;
        int ksizeY = ksize == 1 && dy > 0 ? 3 : ksize;
        kx = SobelKernel(ksizeX, dx);
        ky = SobelKernel(ksizeY, dy);
    }

    static float[] SobelKernel(int size, int order)
    {
        var ker = new int[size + 1];
        if (size == 1)
            ker[0] = 1;
        else if (size == 3)
        {
            if (order == 0) { ker[0] = 1; ker[1] = 2; ker[2] = 1; }
            else if (order == 1) { ker[0] = -1; ker[1] = 0; ker[2] = 1; }
            else { ker[0] = 1; ker[1] = -2; ker[2] = 1; }
        }
        else
        {
            ker[0] = 1;
            for (int i = 0; i < size - order - 1; i++)
            {
                int old = ker[0];
                for (int j = 1; j <= size; j++)
                {
                    int next = ker[j] + ker[j - 1];
                    ker[j - 1] = old;
                    old = next;
                }
            }
            for (int i = 0; i < order; i++)
            {
                int old = -ker[0];
                for (int j = 1; j <= size; j++)
                {
                    int next = ker[j - 1] - ker[j];
                    ker[j - 1] = old;
                    old = next;
                }
            }
        }
        var kernel = new float[size];
        for (int i = 0; i < size; i++)
            kernel[i] = ker[i];
        return kernel;
    }

    static int ContourReflect101(int position, int length)
    {
        if ((uint)position < (uint)length)
            return position;
        if (length <= 1)
            return 0;
        do
        {
            if (position < 0)
                position = -position;
            else
                position = (length - 1) - (position - (length - 1));
        } while ((uint)position >= (uint)length);
        return position;
    }

    static float[] SepSobel(byte[] gray, int width, int height, float[] kx, float[] ky)
    {
        int ax = kx.Length / 2;
        var mid = new float[width * height];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                float sum = 0f;
                for (int k = 0; k < kx.Length; k++)
                    sum += kx[k] * gray[row * width + ContourReflect101(col + k - ax, width)];
                mid[row * width + col] = sum;
            }
        }
        var dst = new float[width * height];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
                dst[row * width + col] = SobelColumn(mid, width, height, row, col, ky);
        }
        return dst;
    }

    static bool KernelSymmetric(float[] kernel)
    {
        for (int i = 0; i < kernel.Length; i++)
        {
            if (kernel[i] != kernel[kernel.Length - 1 - i])
                return false;
        }
        return true;
    }

    static bool KernelAntisymmetric(float[] kernel)
    {
        for (int i = 0; i < kernel.Length; i++)
        {
            if (kernel[i] != -kernel[kernel.Length - 1 - i])
                return false;
        }
        return true;
    }

    static float SobelColumn(float[] mid, int width, int height, int row, int col, float[] ky)
    {
        int ay = ky.Length / 2;
        if (ky.Length == 1)
            return mid[row * width + col];
        if (KernelSymmetric(ky))
        {
            float sum = ky[ay] * mid[ContourReflect101(row, height) * width + col];
            for (int k = 1; k <= ay; k++)
            {
                float up = mid[ContourReflect101(row - k, height) * width + col];
                float down = mid[ContourReflect101(row + k, height) * width + col];
                sum += ky[ay + k] * (down + up);
            }
            return sum;
        }
        if (KernelAntisymmetric(ky))
        {
            float sum = 0f;
            for (int k = 1; k <= ay; k++)
            {
                float up = mid[ContourReflect101(row - k, height) * width + col];
                float down = mid[ContourReflect101(row + k, height) * width + col];
                sum += ky[ay + k] * (down - up);
            }
            return sum;
        }
        float plain = 0f;
        for (int k = 0; k < ky.Length; k++)
            plain += ky[k] * mid[ContourReflect101(row + k - ay, height) * width + col];
        return plain;
    }

    static EdgePoint[][] ContourRegionManaged(byte[] mask, int width, int height, int mode)
    {
        if (mode == 2)
            return CenterLinesManaged(mask, width, height);
        return ScanContoursManaged(mask, width, height, mode == 0);
    }

    static EdgePoint[][] CenterLinesManaged(byte[] mask, int width, int height)
    {
        bool any = false;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0) { any = true; break; }
        }
        if (!any)
            return Array.Empty<EdgePoint[]>();
        var links = new Dictionary<(int C, int R), List<(int C, int R)>>();
        void Add(int c0, int r0, int c1, int r1)
        {
            var key = (c0, r0);
            if (!links.TryGetValue(key, out List<(int C, int R)>? ends))
            {
                ends = new List<(int C, int R)>();
                links[key] = ends;
            }
            ends.Add((c1, r1));
        }
        bool On(int row, int col) => (uint)row < (uint)height && (uint)col < (uint)width && mask[row * width + col] != 0;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (!On(row, col))
                    continue;
                if (!On(row, col - 1))
                    Add(Half(col - 0.5), Half(row + 0.5), Half(col - 0.5), Half(row - 0.5));
                if (!On(row - 1, col))
                    Add(Half(col - 0.5), Half(row - 0.5), Half(col + 0.5), Half(row - 0.5));
                if (!On(row, col + 1))
                    Add(Half(col + 0.5), Half(row - 0.5), Half(col + 0.5), Half(row + 0.5));
                if (!On(row + 1, col))
                    Add(Half(col + 0.5), Half(row + 0.5), Half(col - 0.5), Half(row + 0.5));
            }
        }
        var lines = new List<EdgePoint[]>();
        while (links.Count > 0)
        {
            (int C, int R) start = links.Keys.OrderBy(key => key.C).ThenBy(key => key.R).First();
            List<(int C, int R)> ends = links[start];
            (int C, int R) next = ends.OrderBy(item => item.C).ThenBy(item => item.R).First();
            ends.Remove(next);
            if (ends.Count == 0)
                links.Remove(start);
            var loop = new List<(int C, int R)> { start, next };
            while (next != start && links.TryGetValue(next, out ends))
            {
                (int C, int R) here = next;
                next = ends.OrderBy(item => item.C).ThenBy(item => item.R).First();
                ends.Remove(next);
                if (ends.Count == 0)
                    links.Remove(here);
                loop.Add(next);
            }
            if (loop[^1] != start || loop.Count < 5)
                continue;
            double area = 0;
            for (int i = 0; i < loop.Count - 1; i++)
                area += loop[i].C * loop[i + 1].R - loop[i + 1].C * loop[i].R;
            if (area <= 0)
                continue;
            var points = new EdgePoint[loop.Count];
            for (int i = 0; i < loop.Count; i++)
                points[i] = new EdgePoint(loop[i].R / 2.0, loop[i].C / 2.0);
            lines.Add(points);
        }
        return lines.ToArray();
    }

    static int Half(double value) => (int)Math.Round(value * 2.0, MidpointRounding.AwayFromZero);

    sealed class ContourNode
    {
        public int Parent = -1;
        public int FirstChild = -1;
        public int Prev = -1;
        public int Next = -1;
        public int TableNext = -1;
        public bool Hole;
        public int OriginX;
        public int OriginY;
        public int RectX;
        public int RectY;
        public int RectW;
        public int RectH;
        public int Point0;
        public int PointCount;
    }

    static int ContourDelta(int direction, int step)
    {
        int dir = direction & 7;
        return ContourDx[dir] + ContourDy[dir] * step;
    }

    static EdgePoint[][] ScanContoursManaged(byte[] mask, int width, int height, bool simple)
    {
        int step = width + 2;
        var img = new sbyte[step * (height + 2)];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] != 0)
                    img[(row + 1) * step + col + 1] = 1;
            }
        }
        var nodes = new List<ContourNode> { new ContourNode { Hole = true } };
        var cols = new List<double>();
        var rows = new List<double>();
        var table = new int[128];
        Array.Fill(table, -1);
        sbyte nbd = 2;
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int lastX = 0;
            int lastY = y;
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
                if (simple && (hole || img[lastY * step + lastX] > 0))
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
                int parent = 0;
                if (!(simple || !hole || lastX <= 0))
                {
                    int lval = img[lastY * step + lastX] & 0x7F;
                    parent = FindContourParent(img, step, nodes, table, lastX, lastY, y, lval, -1);
                    if (parent < 0)
                        parent = 0;
                    if (nodes[parent].Hole == hole)
                        parent = nodes[parent].Parent != -1 ? nodes[parent].Parent : 0;
                }
                lastY = y;
                lastX = x - (hole ? 1 : 0);
                sbyte nbdNow = simple ? (sbyte)2 : nbd;
                if (!simple)
                {
                    nbd = (sbyte)((nbd + 1) & 0x7F);
                    if (nbd == 0)
                        nbd = 3;
                }
                var node = new ContourNode
                {
                    Hole = hole,
                    OriginX = lastX,
                    OriginY = y,
                    Point0 = cols.Count
                };
                node.PointCount = FetchContour(img, step, lastX, y, hole, nbdNow, cols, rows, node);
                if (!simple)
                {
                    int lval = nbdNow & 0x7F;
                    node.TableNext = table[lval];
                    table[lval] = nodes.Count;
                }
                nodes.Add(node);
                AddContourChild(nodes, parent, nodes.Count - 1);
                prev = img[y * step + x];
                x++;
            }
        }
        return EmitContourTree(nodes, cols, rows);
    }

    static int FetchContour(sbyte[] img, int step, int x, int y, bool hole, sbyte nbd, List<double> cols, List<double> rows, ContourNode node)
    {
        int i0 = y * step + x;
        int sEnd = hole ? 0 : 4;
        int s = sEnd;
        int px = x - 1;
        int py = y - 1;
        int minX = px, minY = py, maxX = px, maxY = py;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + ContourDelta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        int count = 0;
        if (s == sEnd)
        {
            img[i0] = (sbyte)(nbd | unchecked((sbyte)0x80));
            cols.Add(px);
            rows.Add(py);
            count++;
        }
        else
        {
            int prevS = s ^ 4;
            int i3 = i0;
            int i4 = 0;
            int guard = 0;
            int limit = step * 8 + 16;
            while (true)
            {
                if (++guard > limit)
                    throw new InvalidOperationException("輪廓追蹤沒有回到起點");
                sEnd = s;
                if (s > 15)
                    s = 15;
                while (s < 15)
                {
                    s++;
                    i4 = i3 + ContourDelta(s, step);
                    if (img[i4] != 0)
                        break;
                }
                s &= 7;
                if ((uint)(s - 1) < (uint)sEnd)
                    img[i3] = (sbyte)(nbd | unchecked((sbyte)0x80));
                else if (img[i3] == 1)
                    img[i3] = nbd;
                cols.Add(px);
                rows.Add(py);
                count++;
                if (s != prevS)
                {
                    if (px < minX) minX = px;
                    else if (px > maxX) maxX = px;
                    if (py < minY) minY = py;
                    else if (py > maxY) maxY = py;
                }
                prevS = s;
                px += ContourDx[s];
                py += ContourDy[s];
                if (i4 == i0 && i3 == i1)
                    break;
                i3 = i4;
                s = (s + 4) & 7;
            }
        }
        node.RectX = minX;
        node.RectY = minY;
        node.RectW = maxX - minX + 1;
        node.RectH = maxY - minY + 1;
        return count;
    }

    static bool TraceContourHit(sbyte[] img, int step, int startX, int startY, bool hole, int endX, int endY)
    {
        int i0 = startY * step + startX;
        int stop = endY * step + endX;
        int sEnd = hole ? 0 : 4;
        int s = sEnd;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + ContourDelta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        int i3 = i0;
        if (s == sEnd)
            return i3 == stop;
        int i4 = 0;
        while (true)
        {
            s = s > 15 ? 15 : s;
            while (s < 15)
            {
                s++;
                i4 = i3 + ContourDelta(s, step);
                if (img[i4] != 0)
                    break;
            }
            if (i3 == stop)
            {
                if ((img[i3] & unchecked((sbyte)0x80)) == 0)
                    return true;
                int t = s;
                while (true)
                {
                    t = (t - 1) & 7;
                    int i5 = i3 + ContourDelta(t, step);
                    if (img[i5] != 0)
                        break;
                    if (t == 0)
                        return true;
                }
            }
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
        return false;
    }

    static int LastContourSibling(List<ContourNode> nodes, int index)
    {
        if (index < 0)
            return -1;
        while (nodes[index].Next != -1)
            index = nodes[index].Next;
        return index;
    }

    static void AddContourChild(List<ContourNode> nodes, int parent, int child)
    {
        ContourNode node = nodes[child];
        node.Parent = parent;
        node.Prev = -1;
        node.Next = nodes[parent].FirstChild;
        if (nodes[parent].FirstChild != -1)
            nodes[nodes[parent].FirstChild].Prev = child;
        nodes[parent].FirstChild = child;
    }

    static int FindContourParent(sbyte[] img, int step, List<ContourNode> nodes, int[] table, int lastX, int lastY, int y, int lval, int parent)
    {
        int result = parent;
        int current = table[lval & 127];
        while (current != -1)
        {
            ContourNode node = nodes[current];
            if (lastX - node.RectX < node.RectW && lastY - node.RectY < node.RectH)
            {
                if (result != -1 && TraceContourHit(img, step, nodes[result].OriginX, nodes[result].OriginY, nodes[result].Hole, lastX, y))
                    break;
                result = current;
            }
            current = node.TableNext;
        }
        return result;
    }

    static EdgePoint[][] EmitContourTree(List<ContourNode> nodes, List<double> cols, List<double> rows)
    {
        var output = new List<EdgePoint[]>();
        var stack = new Stack<int>();
        stack.Push(0);
        while (stack.Count > 0)
        {
            int index = stack.Pop();
            if (index != 0 && nodes[index].PointCount >= 2)
            {
                var points = new EdgePoint[nodes[index].PointCount];
                for (int i = 0; i < points.Length; i++)
                    points[i] = new EdgePoint(rows[nodes[index].Point0 + i], cols[nodes[index].Point0 + i]);
                output.Add(points);
            }
            int current = LastContourSibling(nodes, nodes[index].FirstChild);
            while (current != -1)
            {
                stack.Push(current);
                current = nodes[current].Prev;
            }
        }
        return output.ToArray();
    }

    static EdgePoint[][] UnionContoursManaged(EdgePoint[][] contours, double maxDist, double maxAngle, bool collinear)
    {
        var open = new List<EdgePoint[]>();
        var closed = new List<EdgePoint[]>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 2)
                continue;
            if (ClosedPoly(contour))
                closed.Add((EdgePoint[])contour.Clone());
            else
                open.Add((EdgePoint[])contour.Clone());
        }
        while (open.Count > 1)
        {
            int bestI = -1, bestJ = -1;
            bool bestRevL = false, bestRevR = false;
            double bestDist = 0;
            EdgePoint[]? bestTail = null;
            EdgePoint[]? bestHead = null;
            for (int left = 0; left < open.Count; left++)
            {
                for (int right = 0; right < open.Count; right++)
                {
                    if (left == right)
                        continue;
                    for (int opt = 0; opt < 4; opt++)
                    {
                        bool revL = opt >= 2;
                        bool revR = (opt & 1) != 0;
                        EdgePoint[] tail = Oriented(open[left], revL);
                        EdgePoint[] head = Oriented(open[right], revR);
                        if (!Junction(tail, head, maxDist, maxAngle, collinear))
                            continue;
                        double dist = Hypot(tail[^1].Column - head[0].Column, tail[^1].Row - head[0].Row);
                        if (bestI < 0 || dist < bestDist)
                        {
                            bestDist = dist;
                            bestI = left;
                            bestJ = right;
                            bestRevL = revL;
                            bestRevR = revR;
                            bestTail = tail;
                            bestHead = head;
                        }
                    }
                }
            }
            if (bestI < 0 || bestTail == null || bestHead == null)
                break;
            bool drop = bestDist < 0.5;
            var merged = new EdgePoint[bestTail.Length + bestHead.Length - (drop ? 1 : 0)];
            Array.Copy(bestTail, merged, bestTail.Length);
            Array.Copy(bestHead, drop ? 1 : 0, merged, bestTail.Length, bestHead.Length - (drop ? 1 : 0));
            var next = new List<EdgePoint[]>();
            for (int i = 0; i < open.Count; i++)
            {
                if (i != bestI && i != bestJ)
                    next.Add(open[i]);
            }
            if (ClosedPoly(merged))
                closed.Add(merged);
            else
                next.Add(merged);
            open = next;
        }
        closed.AddRange(open);
        return closed.ToArray();
    }

    static EdgePoint[] Oriented(EdgePoint[] points, bool reverse)
    {
        if (!reverse)
            return points;
        var copy = (EdgePoint[])points.Clone();
        Array.Reverse(copy);
        return copy;
    }

    static bool ClosedPoly(EdgePoint[] points)
    {
        if (points.Length < 3)
            return false;
        return Hypot(points[0].Column - points[^1].Column, points[0].Row - points[^1].Row) < 1.5;
    }

    static bool Junction(EdgePoint[] tail, EdgePoint[] head, double maxDist, double maxAngle, bool collinear)
    {
        double dist = Hypot(tail[^1].Column - head[0].Column, tail[^1].Row - head[0].Row);
        if (dist > maxDist)
            return false;
        if (tail.Length < 2 || head.Length < 2)
            return true;
        Unit(tail[^2], tail[^1], out double leaveC, out double leaveR);
        Unit(head[0], head[1], out double enterC, out double enterR);
        if (AngleOf(leaveC, leaveR, enterC, enterR) > maxAngle)
            return false;
        if (collinear && dist > 1e-3)
        {
            Unit(tail[^1], head[0], out double gapC, out double gapR);
            if (AngleOf(leaveC, leaveR, gapC, gapR) > maxAngle || AngleOf(gapC, gapR, enterC, enterR) > maxAngle)
                return false;
        }
        return true;
    }

    static void Unit(EdgePoint a, EdgePoint b, out double col, out double row)
    {
        double dx = b.Column - a.Column;
        double dy = b.Row - a.Row;
        double length = Hypot(dx, dy);
        if (length == 0)
            length = 1;
        col = dx / length;
        row = dy / length;
    }

    static double AngleOf(double c0, double r0, double c1, double r1)
    {
        double dot = c0 * c1 + r0 * r1;
        if (dot > 1) dot = 1;
        if (dot < -1) dot = -1;
        return Math.Acos(dot);
    }

}
