namespace Vizion;

public static partial class Operators
{
    readonly struct DefectBite
    {
        public DefectBite(int objectIndex, Region piece, double depth, int row, int column)
        {
            ObjectIndex = objectIndex;
            Piece = piece;
            Depth = depth;
            Row = row;
            Column = column;
        }

        public int ObjectIndex { get; }
        public Region Piece { get; }
        public double Depth { get; }
        public int Row { get; }
        public int Column { get; }
    }

    static void DefectRequire(IReadOnlyList<Region> regions, double minDepth)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        if (!(minDepth >= 0))
            throw new ArgumentException("MinDepth 不能是負的");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        if (width < 1 || height < 1)
            throw new ArgumentException("區域尺寸無效");
        if (width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Area == 0)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static void DefectPlot(byte[] mask, int width, int height, int column, int row)
    {
        if ((uint)row < (uint)height && (uint)column < (uint)width)
            mask[row * width + column] = 255;
    }

    static void DefectLine8(byte[] mask, int width, int height, int x1, int y1, int x2, int y2)
    {
        int deltaX = 1;
        int deltaY = 1;
        int dx = x2 - x1;
        int dy = y2 - y1;
        if (dx < 0)
        {
            dx = -dx;
            dy = -dy;
            x1 = x2;
            y1 = y2;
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
        int px = x1;
        int py = y1;
        for (int step = 0; step < count; step++)
        {
            int take = err < 0 ? -1 : 0;
            DefectPlot(mask, width, height, px, py);
            err += minusDelta + (plusDelta & take);
            px += minusShift + (plusShift & take);
            py += minusStep + (plusStep & take);
        }
    }

    static void DefectFillConvex(byte[] mask, int width, int height, int[] rows, int[] columns, int npts)
    {
        const int shift = 16;
        const int one = 1 << shift;
        if (npts < 1)
            return;
        int p0x = columns[npts - 1];
        int p0y = rows[npts - 1];
        int xmin = columns[0];
        int xmax = columns[0];
        int ymin = rows[0];
        int ymax = rows[0];
        int imin = 0;
        for (int i = 0; i < npts; i++)
        {
            int px = columns[i];
            int py = rows[i];
            if (py < ymin)
            {
                ymin = py;
                imin = i;
            }
            if (py > ymax)
                ymax = py;
            if (px > xmax)
                xmax = px;
            if (px < xmin)
                xmin = px;
            DefectLine8(mask, width, height, p0x, p0y, px, py);
            p0x = px;
            p0y = py;
        }
        if (npts < 3 || xmax < 0 || ymax < 0 || xmin >= width || ymin >= height)
            return;
        if (ymax > height - 1)
            ymax = height - 1;
        int[] idx = { imin, imin };
        int[] di = { 1, npts - 1 };
        long[] edgeX = { -one, -one };
        long[] edgeDx = { 0, 0 };
        int[] ye = { ymin, ymin };
        int edges = npts;
        int y = ymin;
        int delta1 = one >> 1;
        int delta2 = one >> 1;
        do
        {
            if (y < ymax || y == ymin)
            {
                for (int i = 0; i < 2; i++)
                {
                    if (y >= ye[i])
                    {
                        int idx0 = idx[i];
                        int step = di[i];
                        int next = idx0 + step;
                        if (next >= npts)
                            next -= npts;
                        for (; edges-- > 0;)
                        {
                            int ty = rows[next];
                            if (ty > y)
                            {
                                long xs = (long)columns[idx0] << shift;
                                long xe = (long)columns[next] << shift;
                                ye[i] = ty;
                                edgeDx[i] = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                                edgeX[i] = xs;
                                idx[i] = next;
                                break;
                            }
                            idx0 = next;
                            next += step;
                            if (next >= npts)
                                next -= npts;
                        }
                    }
                }
            }
            if (edges < 0)
                break;
            if (y >= 0)
            {
                int left = 0;
                int right = 1;
                if (edgeX[0] > edgeX[1])
                {
                    left = 1;
                    right = 0;
                }
                int xx1 = (int)((edgeX[left] + delta1) >> shift);
                int xx2 = (int)((edgeX[right] + delta2) >> shift);
                if (xx2 >= 0 && xx1 < width)
                {
                    if (xx1 < 0)
                        xx1 = 0;
                    if (xx2 >= width)
                        xx2 = width - 1;
                    for (int col = xx1; col <= xx2; col++)
                        DefectPlot(mask, width, height, col, y);
                }
            }
            edgeX[0] += edgeDx[0];
            edgeX[1] += edgeDx[1];
        } while (++y <= ymax);
    }

    static byte[] DefectHullMask(Region region)
    {
        GetRegionPoints(region, out int[] rows, out int[] columns);
        var hull = new byte[region.Width * region.Height];
        if (rows.Length == 0)
            throw new ArgumentException("區域是空的");
        if (rows.Length == 1)
        {
            DefectPlot(hull, region.Width, region.Height, columns[0], rows[0]);
            return hull;
        }
        ConvexHull(rows, columns, out double[] hullRows, out double[] hullCols);
        var hr = new int[hullRows.Length];
        var hc = new int[hullCols.Length];
        for (int i = 0; i < hullRows.Length; i++)
        {
            hr[i] = (int)Math.Round(hullRows[i]);
            hc[i] = (int)Math.Round(hullCols[i]);
        }
        DefectFillConvex(hull, region.Width, region.Height, hr, hc, hr.Length);
        return hull;
    }

    static float[] DefectHullDepth(byte[] hull, int width, int height, int metric)
    {
        var dist = new float[hull.Length];
        for (int i = 0; i < hull.Length; i++)
            dist[i] = hull[i] != 0 ? float.MaxValue : 0f;
        DistanceRun(dist, width, height, metric);
        return dist;
    }

    static bool DefectFg(byte[] mask, int width, int height, int row, int column) =>
        (uint)row < (uint)height && (uint)column < (uint)width && mask[row * width + column] != 0;

    static bool DefectBlocksTouch(byte[] mask, int width, int height, int row1, int col1, int row2, int col2)
    {
        for (int y1 = row1; y1 <= row1 + 1; y1++)
        {
            for (int x1 = col1; x1 <= col1 + 1; x1++)
            {
                if (!DefectFg(mask, width, height, y1, x1))
                    continue;
                for (int y2 = row2; y2 <= row2 + 1; y2++)
                {
                    for (int x2 = col2; x2 <= col2 + 1; x2++)
                    {
                        if (!DefectFg(mask, width, height, y2, x2))
                            continue;
                        int dy = Math.Abs(y1 - y2);
                        int dx = Math.Abs(x1 - x2);
                        if (dy <= 1 && dx <= 1 && (dy != 0 || dx != 0))
                            return true;
                    }
                }
            }
        }
        return false;
    }

    static int DefectFindRoot(int[] parent, int index)
    {
        int root = index;
        while (parent[root] < root)
            root = parent[root];
        return root;
    }

    static void DefectSetRoot(int[] parent, int index, int root)
    {
        while (parent[index] < index)
        {
            int next = parent[index];
            parent[index] = root;
            index = next;
        }
        parent[index] = root;
    }

    static int DefectUnion(int[] parent, int left, int right)
    {
        int root = DefectFindRoot(parent, left);
        if (left != right)
        {
            int rootRight = DefectFindRoot(parent, right);
            if (root > rootRight)
                root = rootRight;
            DefectSetRoot(parent, right, root);
        }
        DefectSetRoot(parent, left, root);
        return root;
    }

    static int[] DefectLabelMissing(byte[] missing, int width, int height, out int labelCount)
    {
        int pixels = width * height;
        int blockRows = (height + 1) / 2;
        int blockCols = (width + 1) / 2;
        var parent = new int[blockRows * blockCols + 1];
        var blockLabels = new int[pixels];
        var labels = new int[pixels];
        int unique = 1;
        for (int row = 0; row < height; row += 2)
        {
            for (int col = 0; col < width; col += 2)
            {
                bool has = DefectFg(missing, width, height, row, col)
                    || DefectFg(missing, width, height, row, col + 1)
                    || DefectFg(missing, width, height, row + 1, col)
                    || DefectFg(missing, width, height, row + 1, col + 1);
                int at = row * width + col;
                if (!has)
                    continue;
                var neigh = new int[4];
                int nneigh = 0;
                if (row >= 2 && col >= 2 && blockLabels[(row - 2) * width + (col - 2)] > 0
                    && DefectBlocksTouch(missing, width, height, row, col, row - 2, col - 2))
                    neigh[nneigh++] = blockLabels[(row - 2) * width + (col - 2)];
                if (row >= 2 && blockLabels[(row - 2) * width + col] > 0
                    && DefectBlocksTouch(missing, width, height, row, col, row - 2, col))
                    neigh[nneigh++] = blockLabels[(row - 2) * width + col];
                if (row >= 2 && col + 2 < width && blockLabels[(row - 2) * width + (col + 2)] > 0
                    && DefectBlocksTouch(missing, width, height, row, col, row - 2, col + 2))
                    neigh[nneigh++] = blockLabels[(row - 2) * width + (col + 2)];
                if (col >= 2 && blockLabels[row * width + (col - 2)] > 0
                    && DefectBlocksTouch(missing, width, height, row, col, row, col - 2))
                    neigh[nneigh++] = blockLabels[row * width + (col - 2)];
                if (nneigh == 0)
                {
                    blockLabels[at] = unique;
                    parent[unique] = unique;
                    unique++;
                }
                else
                {
                    int lab = neigh[0];
                    for (int i = 1; i < nneigh; i++)
                        lab = DefectUnion(parent, lab, neigh[i]);
                    blockLabels[at] = lab;
                }
            }
        }
        int next = 1;
        for (int i = 1; i < unique; i++)
        {
            if (parent[i] < i)
                parent[i] = parent[parent[i]];
            else
            {
                parent[i] = next;
                next++;
            }
        }
        for (int row = 0; row < height; row += 2)
        {
            for (int col = 0; col < width; col += 2)
            {
                int lab = blockLabels[row * width + col];
                if (lab > 0)
                    lab = parent[lab];
                for (int y = row; y <= row + 1; y++)
                {
                    for (int x = col; x <= col + 1; x++)
                    {
                        if ((uint)y >= (uint)height || (uint)x >= (uint)width)
                            continue;
                        labels[y * width + x] = missing[y * width + x] != 0 ? lab : 0;
                    }
                }
            }
        }
        labelCount = next - 1;
        return labels;
    }

    static List<DefectBite> DefectPartsObject(Region region, int objectIndex, double minDepth, int metric)
    {
        var bites = new List<DefectBite>();
        if (NativeCore.TryRegionDefects(region, minDepth, metric, out Region[] nativePieces, out double[] nativeDepths, out int[] nativeRows, out int[] nativeCols))
        {
            for (int i = 0; i < nativePieces.Length; i++)
                bites.Add(new DefectBite(objectIndex, nativePieces[i], nativeDepths[i], nativeRows[i], nativeCols[i]));
            return bites;
        }
        byte[] objectMask = SectorMask(region);
        byte[] hull = DefectHullMask(region);
        var missing = new byte[objectMask.Length];
        bool outside = false;
        int missingCount = 0;
        for (int i = 0; i < objectMask.Length; i++)
        {
            if (hull[i] != 0 && objectMask[i] == 0)
            {
                missing[i] = 255;
                missingCount++;
            }
            if (hull[i] == 0)
                outside = true;
        }
        if (missingCount == 0 || !outside)
            return bites;
        float[] dist = DefectHullDepth(hull, region.Width, region.Height, metric);
        int[] labels = DefectLabelMissing(missing, region.Width, region.Height, out int labelCount);
        for (int label = 1; label <= labelCount; label++)
        {
            var pieceMask = new byte[missing.Length];
            int best = -1;
            for (int i = 0; i < missing.Length; i++)
            {
                if (labels[i] != label)
                    continue;
                pieceMask[i] = 255;
                if (best < 0 || dist[i] > dist[best])
                    best = i;
            }
            if (best < 0)
                continue;
            double depth = dist[best];
            if (depth + 1e-6 < minDepth)
                continue;
            bites.Add(new DefectBite(objectIndex, SectorFromMask(region.Width, region.Height, pieceMask), depth, best / region.Width, best % region.Width));
        }
        return bites;
    }

    static void DefectCollect(IReadOnlyList<Region> regions, double minDepth, string metric, out List<DefectBite> bites, out int[] counts)
    {
        DefectRequire(regions, minDepth);
        int code = ThickMetric(metric);
        bites = new List<DefectBite>();
        counts = new int[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            List<DefectBite> part = DefectPartsObject(regions[i], i, minDepth, code);
            counts[i] = part.Count;
            bites.AddRange(part);
        }
    }

    static Region[] DefectRegions(List<DefectBite> bites)
    {
        var objects = new Region[bites.Count];
        for (int i = 0; i < bites.Count; i++)
            objects[i] = bites[i].Piece;
        return objects;
    }

    /// <summary>每個缺口各自一個物件，用 8 連通。深度是缺口裡的像素到凸包外面的距離。缺一角時凸包是斜線，不會補回整個外接矩形。孔洞也算。比 MinDepth 淺的不算。</summary>
    /// <remarks>留下凸包補不上的缺口</remarks>
    /// <example>
    /// <code>Vizion.region_defects (Region, Defects, 1, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>留下的缺口。沒有缺口時是空集合。</returns>
    public static Region[] RegionDefects(IReadOnlyList<Region> regions, double minDepth, string metric)
    {
        DefectCollect(regions, minDepth, metric, out List<DefectBite> bites, out _);
        return DefectRegions(bites);
    }

    /// <summary>單一區域也留下凸包補不上的缺口。</summary>
    /// <remarks>留下凸包補不上的缺口</remarks>
    /// <example>
    /// <code>Vizion.region_defects (Region, Defects, 1, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>留下的缺口。</returns>
    public static Region[] RegionDefects(Region region, double minDepth, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return RegionDefects(new[] { region }, minDepth, metric);
    }

    /// <summary>和物件一一對應，沒有缺口是 0。一個結果也是 tuple。</summary>
    /// <remarks>每個物件有幾個缺口</remarks>
    /// <example>
    /// <code>Vizion.defect_count (Region, 1, 'city-block', Count)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件的缺口數。</returns>
    public static double[] DefectCount(IReadOnlyList<Region> regions, double minDepth, string metric)
    {
        DefectCollect(regions, minDepth, metric, out _, out int[] counts);
        var values = new double[counts.Length];
        for (int i = 0; i < counts.Length; i++)
            values[i] = counts[i];
        return values;
    }

    /// <summary>單一區域也回傳只有一筆的缺口數。</summary>
    /// <remarks>每個物件有幾個缺口</remarks>
    /// <example>
    /// <code>Vizion.defect_count (Region, 1, 'city-block', Count)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>缺口數。</returns>
    public static double[] DefectCount(Region region, double minDepth, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return DefectCount(new[] { region }, minDepth, metric);
    }

    /// <summary>順序和 region_defects 相同，不是依原物件對齊。沒有缺口時是空 tuple。</summary>
    /// <remarks>每個缺口有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.defect_area (Region, 1, 'city-block', Area)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個缺口的像素數。</returns>
    public static double[] DefectArea(IReadOnlyList<Region> regions, double minDepth, string metric)
    {
        DefectCollect(regions, minDepth, metric, out List<DefectBite> bites, out _);
        var values = new double[bites.Count];
        for (int i = 0; i < bites.Count; i++)
            values[i] = bites[i].Piece.Area;
        return values;
    }

    /// <summary>單一區域的缺口面積也依缺口順序排列。</summary>
    /// <remarks>每個缺口有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.defect_area (Region, 1, 'city-block', Area)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個缺口的像素數。</returns>
    public static double[] DefectArea(Region region, double minDepth, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return DefectArea(new[] { region }, minDepth, metric);
    }

    /// <summary>順序和 region_defects 相同。一個結果也是 tuple。</summary>
    /// <remarks>每個缺口有多深</remarks>
    /// <example>
    /// <code>Vizion.defect_depth (Region, 1, 'city-block', Depth)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個缺口最深的距離。</returns>
    public static double[] DefectDepth(IReadOnlyList<Region> regions, double minDepth, string metric)
    {
        DefectCollect(regions, minDepth, metric, out List<DefectBite> bites, out _);
        var values = new double[bites.Count];
        for (int i = 0; i < bites.Count; i++)
            values[i] = bites[i].Depth;
        return values;
    }

    /// <summary>單一區域的缺口深度也依缺口順序排列。</summary>
    /// <remarks>每個缺口有多深</remarks>
    /// <example>
    /// <code>Vizion.defect_depth (Region, 1, 'city-block', Depth)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個缺口最深的距離。</returns>
    public static double[] DefectDepth(Region region, double minDepth, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return DefectDepth(new[] { region }, minDepth, metric);
    }

    /// <summary>一樣深時留列最小、再來行最小的點。順序和 region_defects 相同。</summary>
    /// <remarks>每個缺口最深的那個點</remarks>
    /// <example>
    /// <code>Vizion.defect_point (Region, 1, 'city-block', Row, Column, Depth)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最深的點的列。</param>
    /// <param name="columns">最深的點的行。</param>
    /// <param name="depths">那個點的深度。</param>
    public static void DefectPoint(IReadOnlyList<Region> regions, double minDepth, string metric, out double[] rows, out double[] columns, out double[] depths)
    {
        DefectCollect(regions, minDepth, metric, out List<DefectBite> bites, out _);
        rows = new double[bites.Count];
        columns = new double[bites.Count];
        depths = new double[bites.Count];
        for (int i = 0; i < bites.Count; i++)
        {
            rows[i] = bites[i].Row;
            columns[i] = bites[i].Column;
            depths[i] = bites[i].Depth;
        }
    }

    /// <summary>單一區域也找出每個缺口最深的點。</summary>
    /// <remarks>每個缺口最深的那個點</remarks>
    /// <example>
    /// <code>Vizion.defect_point (Region, 1, 'city-block', Row, Column, Depth)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最深的點的列。</param>
    /// <param name="columns">最深的點的行。</param>
    /// <param name="depths">那個點的深度。</param>
    public static void DefectPoint(Region region, double minDepth, string metric, out double[] rows, out double[] columns, out double[] depths)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        DefectPoint(new[] { region }, minDepth, metric, out rows, out columns, out depths);
    }

    /// <summary>留下的是原來的物件，不是缺口本身。維持原來的順序。</summary>
    /// <remarks>留下有夠深缺口的物件</remarks>
    /// <example>
    /// <code>Vizion.select_defect (Region, Selected, 1, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>有夠深缺口的原物件。</returns>
    public static Region[] SelectDefect(IReadOnlyList<Region> regions, double minDepth, string metric)
    {
        DefectCollect(regions, minDepth, metric, out _, out int[] counts);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (counts[i] > 0)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域有夠深缺口時留下自己。</summary>
    /// <remarks>留下有夠深缺口的物件</remarks>
    /// <example>
    /// <code>Vizion.select_defect (Region, Selected, 1, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不算。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>有夠深缺口的原物件。</returns>
    public static Region[] SelectDefect(Region region, double minDepth, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectDefect(new[] { region }, minDepth, metric);
    }

    /// <summary>一樣深時留先出現的物件、再來列較小的缺口。沒有缺口時區域是空的。</summary>
    /// <remarks>留下最深的那個缺口</remarks>
    /// <example>
    /// <code>Vizion.deepest_defect (Region, Defect, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最深的缺口。沒有缺口時是空集合。</returns>
    public static Region[] DeepestDefect(IReadOnlyList<Region> regions, string metric)
    {
        DefectCollect(regions, 0, metric, out List<DefectBite> bites, out _);
        if (bites.Count == 0)
            return Array.Empty<Region>();
        int best = 0;
        for (int i = 1; i < bites.Count; i++)
        {
            if (bites[i].Depth > bites[best].Depth)
                best = i;
        }
        return new[] { bites[best].Piece };
    }

    /// <summary>單一區域也留下最深的那個缺口。</summary>
    /// <remarks>留下最深的那個缺口</remarks>
    /// <example>
    /// <code>Vizion.deepest_defect (Region, Defect, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最深的缺口。</returns>
    public static Region[] DeepestDefect(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return DeepestDefect(new[] { region }, metric);
    }

    /// <summary>只補深度達到 MinDepth 的缺口，物件的數目和順序不變。沒有缺口的維持原樣。</summary>
    /// <remarks>把夠深的缺口補平</remarks>
    /// <example>
    /// <code>Vizion.fill_defects (Region, Filled, 1, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="minDepth">淺過這個深度的不補。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>補上缺口後的物件。</returns>
    public static Region[] FillDefects(IReadOnlyList<Region> regions, double minDepth, string metric)
    {
        DefectCollect(regions, minDepth, metric, out List<DefectBite> bites, out _);
        var filled = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
            filled[i] = regions[i];
        foreach (DefectBite bite in bites)
            filled[bite.ObjectIndex] = Union(filled[bite.ObjectIndex], bite.Piece);
        return filled;
    }

    /// <summary>單一區域也把夠深的缺口補平。</summary>
    /// <remarks>把夠深的缺口補平</remarks>
    /// <example>
    /// <code>Vizion.fill_defects (Region, Filled, 1, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="minDepth">淺過這個深度的不補。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>補上缺口後的物件。</returns>
    public static Region[] FillDefects(Region region, double minDepth, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return FillDefects(new[] { region }, minDepth, metric);
    }
}
