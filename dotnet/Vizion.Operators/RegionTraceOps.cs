namespace Vizion;

public static partial class Operators
{
    static readonly int[] ChainDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] ChainDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    static int TraceRoundEven(double value)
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

    static byte[] TraceMask(Region region)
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

    static int Delta(int s, int step)
    {
        int dir = s & 7;
        return ChainDx[dir] + ChainDy[dir] * step;
    }

    static void FetchContour(sbyte[] img, int step, int x, int y, List<int> rows, List<int> columns)
    {
        int i0 = y * step + x;
        int sEnd = 4;
        int s = 4;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + Delta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        if (s == sEnd)
        {
            img[i0] = unchecked((sbyte)(2 | -128));
            rows.Add(y - 1);
            columns.Add(x - 1);
            return;
        }
        int i3 = i0;
        int px = x;
        int py = y;
        int guard = 0;
        int limit = step * 8 + 16;
        while (true)
        {
            if (++guard > limit)
                throw new InvalidOperationException("輪廓追蹤沒有回到起點");
            sEnd = s;
            if (s > 15)
                s = 15;
            int i4 = i3;
            while (s < 15)
            {
                s++;
                i4 = i3 + Delta(s, step);
                if (img[i4] != 0)
                    break;
            }
            s &= 7;
            if (unchecked((uint)(s - 1)) < (uint)sEnd)
                img[i3] = unchecked((sbyte)(2 | -128));
            else if (img[i3] == 1)
                img[i3] = 2;
            rows.Add(py - 1);
            columns.Add(px - 1);
            px += ChainDx[s];
            py += ChainDy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    }

    static double ContourArea(List<int> columns, List<int> rows)
    {
        if (rows.Count < 3)
            return 0;
        double area = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            int j = i + 1 == rows.Count ? 0 : i + 1;
            area += (double)columns[i] * rows[j] - (double)columns[j] * rows[i];
        }
        return Math.Abs(area) * 0.5;
    }

    static void ContourFallback(Region region, out int[] rows, out int[] columns)
    {
        int width = region.Width;
        int height = region.Height;
        int padW = width + 2;
        int step = padW;
        var img = new sbyte[padW * (height + 2)];
        byte[] mask = TraceMask(region);
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] != 0)
                    img[(row + 1) * step + col + 1] = 1;
            }
        }
        var bestRows = new List<int>();
        var bestCols = new List<int>();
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
                var foundRows = new List<int>();
                var foundCols = new List<int>();
                FetchContour(img, step, x, y, foundRows, foundCols);
                double area = ContourArea(foundCols, foundRows);
                if (bestRows.Count == 0 || area >= bestArea)
                {
                    bestArea = area;
                    bestRows = foundRows;
                    bestCols = foundCols;
                }
                prev = img[y * step + x];
                x++;
            }
            lastY = y + 1;
            lastX = 0;
        }
        rows = bestRows.ToArray();
        columns = bestCols.ToArray();
    }

    static void ContourOne(Region region, List<int> rows, List<int> columns)
    {
        if (NativeCore.TryRegionContour(region, out int[] oneRows, out int[] oneCols))
        {
            rows.AddRange(oneRows);
            columns.AddRange(oneCols);
            return;
        }
        ContourFallback(region, out oneRows, out oneCols);
        rows.AddRange(oneRows);
        columns.AddRange(oneCols);
    }

    /// <summary>每個物件用外框追蹤取出最大外輪廓，點序和 OpenCV CHAIN_APPROX_NONE 相同，不含孔洞。多個物件依序接在一起。</summary>
    /// <remarks>讀出區域外輪廓座標</remarks>
    /// <example>
    /// <code>Vizion.get_region_contour (Region, Rows, Columns)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="rows">外輪廓的列。</param>
    /// <param name="columns">外輪廓的行。</param>
    public static void GetRegionContour(Region region, out int[] rows, out int[] columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        GetRegionContour(new[] { region }, out rows, out columns);
    }

    /// <summary>每個物件取最大外輪廓後依序接成一條點列。空區域會失敗。</summary>
    /// <remarks>讀出區域外輪廓座標</remarks>
    /// <example>
    /// <code>Vizion.get_region_contour (Region, Rows, Columns)</code>
    /// </example>
    /// <param name="regions">物件集合，每個物件各自取最大外輪廓。</param>
    /// <param name="rows">外輪廓的列。</param>
    /// <param name="columns">外輪廓的行。</param>
    public static void GetRegionContour(IReadOnlyList<Region> regions, out int[] rows, out int[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var rowList = new List<int>();
        var colList = new List<int>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            ContourOne(region, rowList, colList);
        }
        if (rowList.Count == 0)
            throw new ArgumentException("區域是空的");
        rows = rowList.ToArray();
        columns = colList.ToArray();
    }

    static double[] ParseHomography(double[] hom)
    {
        if (hom == null)
            throw new ArgumentNullException(nameof(hom));
        if (hom.Length == 6)
            return new[] { hom[0], hom[1], hom[2], hom[3], hom[4], hom[5], 0.0, 0.0, 1.0 };
        if (hom.Length != 9)
            throw new ArgumentException("投影矩陣要 9 個數。6 個數會補成仿射");
        return (double[])hom.Clone();
    }

    static bool Invert3(double[] m, double[] inv)
    {
        double c00 = m[4] * m[8] - m[5] * m[7];
        double c01 = m[5] * m[6] - m[3] * m[8];
        double c02 = m[3] * m[7] - m[4] * m[6];
        double c10 = m[2] * m[7] - m[1] * m[8];
        double c11 = m[0] * m[8] - m[2] * m[6];
        double c12 = m[1] * m[6] - m[0] * m[7];
        double c20 = m[1] * m[5] - m[2] * m[4];
        double c21 = m[2] * m[3] - m[0] * m[5];
        double c22 = m[0] * m[4] - m[1] * m[3];
        double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
        if (double.IsNaN(det) || double.IsInfinity(det) || Math.Abs(det) < 1e-15)
            return false;
        double scale = 1.0 / det;
        inv[0] = c00 * scale;
        inv[1] = c10 * scale;
        inv[2] = c20 * scale;
        inv[3] = c01 * scale;
        inv[4] = c11 * scale;
        inv[5] = c21 * scale;
        inv[6] = c02 * scale;
        inv[7] = c12 * scale;
        inv[8] = c22 * scale;
        for (int i = 0; i < 9; i++)
        {
            if (double.IsNaN(inv[i]) || double.IsInfinity(inv[i]))
                return false;
        }
        return true;
    }

    static Region ProjectiveFallback(Region region, double[] matrix)
    {
        var inv = new double[9];
        if (!Invert3(matrix, inv))
            throw new ArgumentException("投影矩陣不可逆");
        byte[] src = TraceMask(region);
        var dst = new byte[src.Length];
        int width = region.Width;
        int height = region.Height;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double weight = inv[6] * row + inv[7] * col + inv[8];
                if (double.IsNaN(weight) || Math.Abs(weight) < 1e-12)
                    continue;
                double rs = (inv[0] * row + inv[1] * col + inv[2]) / weight;
                double cs = (inv[3] * row + inv[4] * col + inv[5]) / weight;
                int ir = TraceRoundEven(rs);
                int ic = TraceRoundEven(cs);
                if ((uint)ic < (uint)width && (uint)ir < (uint)height && src[ir * width + ic] != 0)
                    dst[row * width + col] = 255;
            }
        }
        return TraceRegionFromMask(width, height, dst);
    }

    static Region TraceRegionFromMask(int width, int height, byte[] mask)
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

    static Region ProjectiveOne(Region region, double[] matrix)
    {
        if (NativeCore.TryRegionProjective(region, matrix, out Region warped))
            return warped;
        return ProjectiveFallback(region, matrix);
    }

    /// <summary>用投影矩陣把區域像素映到新位置。先求反矩陣，再從目的像素回推來源做最近鄰；剛好 0.5 時取偶數，和 OpenCV 相同。畫布大小不變，轉出去的部分切掉。</summary>
    /// <remarks>投影轉換區域</remarks>
    /// <example>
    /// <code>Vizion.projective_trans_region (Region, RegionProjTrans, HomMat2D, 'nearest_neighbor')</code>
    /// </example>
    /// <param name="regions">輸入區域，每個物件各自轉換。</param>
    /// <param name="homMat2D">九個係數，列優先。六個數會補成仿射。</param>
    /// <param name="interpolation">nearest_neighbor 或 constant。區域只走最近鄰。</param>
    /// <returns>轉換後仍有像素的物件。</returns>
    public static Region[] ProjectiveTransRegion(IReadOnlyList<Region> regions, double[] homMat2D, string interpolation)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        string kind = (interpolation ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind is not ("nearest_neighbor" or "constant"))
            throw new ArgumentException("區域轉換的 Interpolation 只能是 nearest_neighbor 或 constant");
        double[] matrix = ParseHomography(homMat2D);
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            Region warped = ProjectiveOne(region, matrix);
            if (warped.Rows.Length > 0)
                objects.Add(warped);
        }
        return objects.ToArray();
    }

    /// <summary>用投影矩陣轉換單一區域。</summary>
    /// <remarks>投影轉換區域</remarks>
    /// <example>
    /// <code>Vizion.projective_trans_region (Region, RegionProjTrans, HomMat2D, 'nearest_neighbor')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="homMat2D">投影矩陣。</param>
    /// <param name="interpolation">插值方式。</param>
    /// <returns>轉換後的物件集合。</returns>
    public static Region[] ProjectiveTransRegion(Region region, double[] homMat2D, string interpolation) =>
        ProjectiveTransRegion(new[] { region }, homMat2D, interpolation);

    static bool NeighborOn(byte[] mask, int width, int height, int row, int column) =>
        (uint)row < (uint)height && (uint)column < (uint)width && mask[row * width + column] != 0;

    static void JunctionsFallback(Region region, out Region ends, out Region joints)
    {
        byte[] mask = TraceMask(region);
        var endMask = new byte[mask.Length];
        var jointMask = new byte[mask.Length];
        int[] ringR = { -1, -1, -1, 0, 1, 1, 1, 0 };
        int[] ringC = { -1, 0, 1, 1, 1, 0, -1, -1 };
        for (int row = 0; row < region.Height; row++)
        {
            for (int col = 0; col < region.Width; col++)
            {
                if (mask[row * region.Width + col] == 0)
                    continue;
                int crossings = 0;
                int prev = NeighborOn(mask, region.Width, region.Height, row + ringR[7], col + ringC[7]) ? 1 : 0;
                for (int k = 0; k < 8; k++)
                {
                    int now = NeighborOn(mask, region.Width, region.Height, row + ringR[k], col + ringC[k]) ? 1 : 0;
                    if (prev == 0 && now == 1)
                        crossings++;
                    prev = now;
                }
                if (crossings == 1)
                    endMask[row * region.Width + col] = 255;
                else if (crossings >= 3)
                    jointMask[row * region.Width + col] = 255;
            }
        }
        ends = TraceRegionFromMask(region.Width, region.Height, endMask);
        joints = TraceRegionFromMask(region.Width, region.Height, jointMask);
    }

    /// <summary>把物件先合併，再沿八鄰域走一圈。0 變 1 一次是端點，三次以上是交叉點，避免把交叉旁的點誤判成分支。</summary>
    /// <remarks>找出骨架的端點和交叉點</remarks>
    /// <example>
    /// <code>Vizion.junctions_skeleton (Region, EndPoints, JuncPoints)</code>
    /// </example>
    /// <param name="region">細線或骨架區域。</param>
    /// <param name="endPoints">端點。</param>
    /// <param name="juncPoints">交叉點。</param>
    public static void JunctionsSkeleton(Region region, out Region endPoints, out Region juncPoints)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (NativeCore.TryRegionJunctions(region, out endPoints, out juncPoints))
            return;
        JunctionsFallback(region, out endPoints, out juncPoints);
    }

    /// <summary>多個物件先合併再找端點和交叉點。</summary>
    /// <remarks>找出骨架的端點和交叉點</remarks>
    /// <example>
    /// <code>Vizion.junctions_skeleton (Region, EndPoints, JuncPoints)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="endPoints">端點。</param>
    /// <param name="juncPoints">交叉點。</param>
    public static void JunctionsSkeleton(IReadOnlyList<Region> regions, out Region endPoints, out Region juncPoints)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        JunctionsSkeleton(regions.Count == 1 ? regions[0] : Union(regions), out endPoints, out juncPoints);
    }

    static void InnerRectangleFallback(Region region, out int row1, out int column1, out int row2, out int column2)
    {
        byte[] mask = TraceMask(region);
        var heights = new int[region.Width];
        var stack = new int[region.Width + 2];
        int bestArea = 0;
        bool found = false;
        row1 = column1 = row2 = column2 = 0;
        for (int row = 0; row < region.Height; row++)
        {
            for (int col = 0; col < region.Width; col++)
                heights[col] = mask[row * region.Width + col] != 0 ? heights[col] + 1 : 0;
            int top = 0;
            stack[0] = -1;
            for (int col = 0; col <= region.Width; col++)
            {
                int current = col < region.Width ? heights[col] : 0;
                while (top > 0 && heights[stack[top]] > current)
                {
                    int at = stack[top--];
                    int high = heights[at];
                    int left = stack[top];
                    int wide = col - left - 1;
                    int area = high * wide;
                    if (area > bestArea)
                    {
                        bestArea = area;
                        row1 = row - high + 1;
                        column1 = left + 1;
                        row2 = row;
                        column2 = col - 1;
                        found = true;
                    }
                }
                stack[++top] = col;
            }
        }
        if (!found)
            throw new ArgumentException("區域是空的");
    }

    /// <summary>用逐列高度直方圖和單調堆疊，找出整塊都在區域裡的最大軸對齊矩形。一樣大時保留先掃到的。</summary>
    /// <remarks>區域裡最大的軸對齊內接矩形</remarks>
    /// <example>
    /// <code>Vizion.inner_rectangle1 (Region, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row1">上邊列。</param>
    /// <param name="column1">左邊行。</param>
    /// <param name="row2">下邊列。</param>
    /// <param name="column2">右邊行。</param>
    public static void InnerRectangle1(Region region, out int row1, out int column1, out int row2, out int column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (region.Rows.Length == 0)
            throw new ArgumentException("區域是空的");
        if (NativeCore.TryRegionInnerRectangle1(region, out row1, out column1, out row2, out column2))
            return;
        InnerRectangleFallback(region, out row1, out column1, out row2, out column2);
    }

    /// <summary>每個物件各自找最大內接矩形。空區域會失敗。</summary>
    /// <remarks>區域裡最大的軸對齊內接矩形</remarks>
    /// <example>
    /// <code>Vizion.inner_rectangle1 (Region, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="row1">每個物件的上邊列。</param>
    /// <param name="column1">每個物件的左邊行。</param>
    /// <param name="row2">每個物件的下邊列。</param>
    /// <param name="column2">每個物件的右邊行。</param>
    public static void InnerRectangle1(IReadOnlyList<Region> regions, out int[] row1, out int[] column1, out int[] row2, out int[] column2)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        var r1 = new List<int>();
        var c1 = new List<int>();
        var r2 = new List<int>();
        var c2 = new List<int>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            if (region.Rows.Length == 0)
                continue;
            InnerRectangle1(region, out int a, out int b, out int c, out int d);
            r1.Add(a);
            c1.Add(b);
            r2.Add(c);
            c2.Add(d);
        }
        if (r1.Count == 0)
            throw new ArgumentException("區域是空的");
        row1 = r1.ToArray();
        column1 = c1.ToArray();
        row2 = r2.ToArray();
        column2 = c2.ToArray();
    }

    static void HammingFallback(Region left, Region right, out int distance, out double similarity)
    {
        byte[] a = TraceMask(left);
        byte[] b = TraceMask(right);
        int diff = 0;
        int total = 0;
        for (int i = 0; i < a.Length; i++)
        {
            int x = a[i] != 0 ? 1 : 0;
            int y = b[i] != 0 ? 1 : 0;
            total += x + y;
            if (x != y)
                diff++;
        }
        distance = diff;
        similarity = total == 0 ? 1.0 : 1.0 - (double)diff / total;
    }

    /// <summary>兩個區域先各自合併，再數只有一邊有的像素。相似度是 1 減去距離除以兩邊面積和；兩邊都空時距離 0、相似 1。</summary>
    /// <remarks>兩個區域差幾個像素</remarks>
    /// <example>
    /// <code>Vizion.hamming_distance (Regions1, Regions2, Distance, Similarity)</code>
    /// </example>
    /// <param name="left">第一個區域。</param>
    /// <param name="right">第二個區域，尺寸要相同。</param>
    /// <param name="distance">不一樣的像素數。</param>
    /// <param name="similarity">相似程度，0 到 1。</param>
    public static void HammingDistance(Region left, Region right, out int distance, out double similarity)
    {
        if (left == null)
            throw new ArgumentNullException(nameof(left));
        if (right == null)
            throw new ArgumentNullException(nameof(right));
        if (left.Width != right.Width || left.Height != right.Height)
            throw new ArgumentException("兩個區域的尺寸要相同");
        if (NativeCore.TryRegionHamming(left, right, out distance, out similarity))
            return;
        HammingFallback(left, right, out distance, out similarity);
    }

    /// <summary>多個物件先合併再比對。</summary>
    /// <remarks>兩個區域差幾個像素</remarks>
    /// <example>
    /// <code>Vizion.hamming_distance (Regions1, Regions2, Distance, Similarity)</code>
    /// </example>
    /// <param name="left">第一組物件。</param>
    /// <param name="right">第二組物件。</param>
    /// <param name="distance">不一樣的像素數。</param>
    /// <param name="similarity">相似程度。</param>
    public static void HammingDistance(IReadOnlyList<Region> left, IReadOnlyList<Region> right, out int distance, out double similarity)
    {
        if (left == null)
            throw new ArgumentNullException(nameof(left));
        if (right == null)
            throw new ArgumentNullException(nameof(right));
        if (left.Count == 0 || right.Count == 0)
            throw new ArgumentException("區域是空的");
        HammingDistance(left.Count == 1 ? left[0] : Union(left), right.Count == 1 ? right[0] : Union(right), out distance, out similarity);
    }

    static bool ContainsAny(Region region, int[] rows, int[] columns)
    {
        byte[] mask = TraceMask(region);
        for (int i = 0; i < rows.Length; i++)
        {
            int row = rows[i];
            int col = columns[i];
            if ((uint)row < (uint)region.Height && (uint)col < (uint)region.Width && mask[row * region.Width + col] != 0)
                return true;
        }
        return false;
    }

    /// <summary>留下至少碰到一個指定點的物件。座標先四捨五入，越界的點不算。沒有物件命中時得到空集合。</summary>
    /// <remarks>留下包含指定點的物件</remarks>
    /// <example>
    /// <code>Vizion.select_region_point (Regions, DestRegions, 10, 20)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="rows">點的列，可以是多個。</param>
    /// <param name="columns">點的行，長度要和列相同。</param>
    /// <returns>含有這些點的物件。</returns>
    public static Region[] SelectRegionPoint(IReadOnlyList<Region> regions, double[] rows, double[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length != columns.Length || rows.Length == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        var queryRows = new int[rows.Length];
        var queryCols = new int[columns.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            queryRows[i] = TraceRoundEven(rows[i]);
            queryCols[i] = TraceRoundEven(columns[i]);
        }
        var kept = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            bool hit;
            if (NativeCore.TryRegionTestPoints(region, queryRows, queryCols, out int[] flags))
                hit = Array.IndexOf(flags, 1) >= 0;
            else
                hit = ContainsAny(region, queryRows, queryCols);
            if (hit)
                kept.Add(region);
        }
        return kept.ToArray();
    }

    /// <summary>留下包含指定點的單一區域；沒碰到就得到空集合。</summary>
    /// <remarks>留下包含指定點的物件</remarks>
    /// <example>
    /// <code>Vizion.select_region_point (Regions, DestRegions, 10, 20)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row">點的列。</param>
    /// <param name="column">點的行。</param>
    /// <returns>命中時留下原區域。</returns>
    public static Region[] SelectRegionPoint(Region region, double row, double column) =>
        SelectRegionPoint(new[] { region }, new[] { row }, new[] { column });

    /// <summary>產生沒有物件的空區域。有影像時沿用寬高，否則用 640×480。</summary>
    /// <remarks>產生空區域</remarks>
    /// <example>
    /// <code>Vizion.gen_empty_region (EmptyRegion)</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <returns>沒有行程的空區域。</returns>
    public static Region GenEmptyRegion(ImageBuffer? canvas)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        return new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    }

    /// <summary>在預設畫布上產生空區域。</summary>
    /// <remarks>產生空區域</remarks>
    /// <example>
    /// <code>Vizion.gen_empty_region (EmptyRegion)</code>
    /// </example>
    /// <returns>640×480 的空區域。</returns>
    public static Region GenEmptyRegion() => GenEmptyRegion(null);
}
