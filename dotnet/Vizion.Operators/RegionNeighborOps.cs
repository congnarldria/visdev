namespace Vizion;

public static partial class Operators
{
    readonly struct NeighborFacts
    {
        public NeighborFacts(double[] distances, int[] indexes, int[] rows, int[] columns, int[] counts)
        {
            Distances = distances;
            Indexes = indexes;
            Rows = rows;
            Columns = columns;
            Counts = counts;
        }

        public double[] Distances { get; }
        public int[] Indexes { get; }
        public int[] Rows { get; }
        public int[] Columns { get; }
        public int[] Counts { get; }
    }

    static void NeighborRequire(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        if (regions.Count < 2)
            throw new ArgumentException("至少要有兩個物件");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        if (width < 1 || height < 1)
            throw new ArgumentException("區域尺寸無效");
        if (width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (NeighborVisible(region) < 1)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static int NeighborVisible(Region region)
    {
        byte[] mask = SectorMask(region);
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        return area;
    }

    static double NeighborLimit(double maxDistance)
    {
        if (double.IsNaN(maxDistance) || double.IsInfinity(maxDistance))
            throw new ArgumentException("MaxDistance 必須是數字");
        if (maxDistance < 0)
            throw new ArgumentException("MaxDistance 不能是負的");
        return maxDistance;
    }

    static float[][] NeighborFields(IReadOnlyList<Region> regions, int metric)
    {
        var fields = new float[regions.Count][];
        for (int i = 0; i < regions.Count; i++)
            fields[i] = DistanceToward(regions[i], metric);
        return fields;
    }

    static NeighborFacts NeighborFallback(IReadOnlyList<Region> regions, int metric, double maxDistance)
    {
        int count = regions.Count;
        int width = regions[0].Width;
        float[][] fields = NeighborFields(regions, metric);
        var masks = new byte[count][];
        for (int i = 0; i < count; i++)
            masks[i] = SectorMask(regions[i]);
        var distances = new double[count];
        var indexes = new int[count];
        var rows = new int[count];
        var columns = new int[count];
        var counts = new int[count];
        for (int index = 0; index < count; index++)
        {
            double bestValue = 0;
            int bestIndex = 0;
            int bestRow = 0;
            int bestColumn = 0;
            bool have = false;
            int total = 0;
            for (int other = 0; other < count; other++)
            {
                if (other == index)
                    continue;
                int pick = -1;
                float pickValue = 0;
                float minValue = float.MaxValue;
                for (int pixel = 0; pixel < masks[index].Length; pixel++)
                {
                    if (masks[index][pixel] == 0)
                        continue;
                    float value = fields[other][pixel];
                    if (pick < 0 || value < pickValue)
                    {
                        pick = pixel;
                        pickValue = value;
                    }
                    if (value < minValue)
                        minValue = value;
                }
                double gap = pickValue;
                if (!have || gap < bestValue - 1e-6 || (Math.Abs(gap - bestValue) <= 1e-6 && other < bestIndex))
                {
                    have = true;
                    bestValue = gap;
                    bestIndex = other;
                    bestRow = pick / width;
                    bestColumn = pick - bestRow * width;
                }
                if (minValue <= maxDistance + 1e-6)
                    total++;
            }
            distances[index] = bestValue;
            indexes[index] = bestIndex + 1;
            rows[index] = bestRow;
            columns[index] = bestColumn;
            counts[index] = total;
        }
        return new NeighborFacts(distances, indexes, rows, columns, counts);
    }

    static NeighborFacts NeighborCollect(IReadOnlyList<Region> regions, string metric, double maxDistance)
    {
        NeighborRequire(regions);
        int code = ThickMetric(metric);
        double limit = NeighborLimit(maxDistance);
        if (NativeCore.TryRegionNeighbors(regions, code, limit, out double[] distances, out int[] indexes, out int[] rows, out int[] columns, out int[] counts))
            return new NeighborFacts(distances, indexes, rows, columns, counts);
        return NeighborFallback(regions, code, limit);
    }

    static Region[] NeighborTake(IReadOnlyList<Region> regions, int[] counts, bool touching)
    {
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if ((counts[i] > 0) == touching)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    static Region[] ContactFallback(IReadOnlyList<Region> regions, int metric, double limit)
    {
        float[][] fields = NeighborFields(regions, metric);
        var kept = new List<Region>();
        int width = regions[0].Width;
        int height = regions[0].Height;
        for (int index = 0; index < regions.Count; index++)
        {
            byte[] mask = SectorMask(regions[index]);
            var piece = new byte[mask.Length];
            int area = 0;
            for (int pixel = 0; pixel < mask.Length; pixel++)
            {
                if (mask[pixel] == 0)
                    continue;
                float best = float.MaxValue;
                for (int other = 0; other < regions.Count; other++)
                {
                    if (other == index)
                        continue;
                    if (fields[other][pixel] < best)
                        best = fields[other][pixel];
                }
                if (best <= limit + 1e-6)
                {
                    piece[pixel] = 255;
                    area++;
                }
            }
            if (area > 0)
                kept.Add(SectorFromMask(width, height, piece));
        }
        return kept.ToArray();
    }

    static int NeighborFind(int[] parent, int item)
    {
        while (parent[item] != item)
        {
            parent[item] = parent[parent[item]];
            item = parent[item];
        }
        return item;
    }

    static Region[] UnionTouchingFallback(IReadOnlyList<Region> regions, int metric, double limit)
    {
        float[][] fields = NeighborFields(regions, metric);
        var masks = new byte[regions.Count][];
        for (int i = 0; i < regions.Count; i++)
            masks[i] = SectorMask(regions[i]);
        var parent = new int[regions.Count];
        for (int i = 0; i < parent.Length; i++)
            parent[i] = i;
        for (int index = 0; index < regions.Count; index++)
        {
            for (int other = index + 1; other < regions.Count; other++)
            {
                float minValue = float.MaxValue;
                for (int pixel = 0; pixel < masks[index].Length; pixel++)
                {
                    if (masks[index][pixel] != 0 && fields[other][pixel] < minValue)
                        minValue = fields[other][pixel];
                }
                if (minValue > limit + 1e-6)
                    continue;
                int left = NeighborFind(parent, index);
                int right = NeighborFind(parent, other);
                if (left == right)
                    continue;
                if (left < right)
                    parent[right] = left;
                else
                    parent[left] = right;
            }
        }
        var order = new List<int>();
        var groups = new Dictionary<int, List<int>>();
        for (int index = 0; index < regions.Count; index++)
        {
            int root = NeighborFind(parent, index);
            if (!groups.TryGetValue(root, out List<int>? members))
            {
                members = new List<int>();
                groups[root] = members;
                order.Add(root);
            }
            members.Add(index);
        }
        order.Sort((a, b) => groups[a][0].CompareTo(groups[b][0]));
        var kept = new Region[order.Count];
        for (int slot = 0; slot < order.Count; slot++)
        {
            var piece = new byte[masks[0].Length];
            foreach (int index in groups[order[slot]])
            {
                for (int pixel = 0; pixel < piece.Length; pixel++)
                {
                    if (masks[index][pixel] != 0)
                        piece[pixel] = 255;
                }
            }
            kept[slot] = SectorFromMask(regions[0].Width, regions[0].Height, piece);
        }
        return kept;
    }

    /// <summary>重疊是 0，挨著但沒重疊是 1。斜角在 chessboard 是 1，city-block 是 2。至少要有兩個物件。一個結果也是 tuple。</summary>
    /// <remarks>每個物件離其他物件多遠</remarks>
    /// <example>
    /// <code>Vizion.neighbor_distance (Region, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件到最近的另一個物件的距離。</returns>
    public static double[] NeighborDistance(IReadOnlyList<Region> regions, string metric)
    {
        return NeighborCollect(regions, metric, 0).Distances;
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>每個物件離其他物件多遠</remarks>
    /// <example>
    /// <code>Vizion.neighbor_distance (Region, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>到最近的另一個物件的距離。</returns>
    public static double[] NeighborDistance(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return NeighborDistance(new[] { region }, metric);
    }

    /// <summary>一樣近時留編號較小的。編號從 1 開始。一個結果也是 tuple。</summary>
    /// <remarks>每個物件最近的是哪一個</remarks>
    /// <example>
    /// <code>Vizion.neighbor_index (Region, 'chessboard', Index)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最近的另一個物件編號。</returns>
    public static double[] NeighborIndex(IReadOnlyList<Region> regions, string metric)
    {
        int[] indexes = NeighborCollect(regions, metric, 0).Indexes;
        var result = new double[indexes.Length];
        for (int i = 0; i < indexes.Length; i++)
            result[i] = indexes[i];
        return result;
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>每個物件最近的是哪一個</remarks>
    /// <example>
    /// <code>Vizion.neighbor_index (Region, 'chessboard', Index)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最近的另一個物件編號。</returns>
    public static double[] NeighborIndex(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return NeighborIndex(new[] { region }, metric);
    }

    /// <summary>一樣近時留列最小、再來行最小的點。有兩個物件一樣近時，留編號較小的那個。</summary>
    /// <remarks>每個物件最靠近其他物件的點</remarks>
    /// <example>
    /// <code>Vizion.neighbor_point (Region, 'chessboard', Row, Column, Distance)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最近點的列。</param>
    /// <param name="columns">最近點的行。</param>
    /// <param name="distances">到那個物件的距離。</param>
    public static void NeighborPoint(IReadOnlyList<Region> regions, string metric, out double[] rows, out double[] columns, out double[] distances)
    {
        NeighborFacts facts = NeighborCollect(regions, metric, 0);
        rows = new double[facts.Rows.Length];
        columns = new double[facts.Columns.Length];
        distances = facts.Distances;
        for (int i = 0; i < facts.Rows.Length; i++)
        {
            rows[i] = facts.Rows[i];
            columns[i] = facts.Columns[i];
        }
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>每個物件最靠近其他物件的點</remarks>
    /// <example>
    /// <code>Vizion.neighbor_point (Region, 'chessboard', Row, Column, Distance)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最近點的列。</param>
    /// <param name="columns">最近點的行。</param>
    /// <param name="distances">到那個物件的距離。</param>
    public static void NeighborPoint(Region region, string metric, out double[] rows, out double[] columns, out double[] distances)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        NeighborPoint(new[] { region }, metric, out rows, out columns, out distances);
    }

    /// <summary>0 只算重疊。1 連挨著的也算。斜角要不要算，看距離的算法。一個結果也是 tuple。</summary>
    /// <remarks>每個物件有幾個鄰居</remarks>
    /// <example>
    /// <code>Vizion.neighbor_count (Region, 1, 'chessboard', Count)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="maxDistance">多近才算鄰居。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件的鄰居數。</returns>
    public static double[] NeighborCount(IReadOnlyList<Region> regions, double maxDistance, string metric)
    {
        int[] counts = NeighborCollect(regions, metric, maxDistance).Counts;
        var result = new double[counts.Length];
        for (int i = 0; i < counts.Length; i++)
            result[i] = counts[i];
        return result;
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>每個物件有幾個鄰居</remarks>
    /// <example>
    /// <code>Vizion.neighbor_count (Region, 1, 'chessboard', Count)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="maxDistance">多近才算鄰居。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>鄰居數。</returns>
    public static double[] NeighborCount(Region region, double maxDistance, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return NeighborCount(new[] { region }, maxDistance, metric);
    }

    /// <summary>留下的是原來的物件。維持原來的順序。</summary>
    /// <remarks>留下有鄰居的物件</remarks>
    /// <example>
    /// <code>Vizion.select_touching (Region, Selected, 1, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="maxDistance">多近才算鄰居。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>有鄰居的物件。</returns>
    public static Region[] SelectTouching(IReadOnlyList<Region> regions, double maxDistance, string metric)
    {
        return NeighborTake(regions, NeighborCollect(regions, metric, maxDistance).Counts, true);
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>留下有鄰居的物件</remarks>
    /// <example>
    /// <code>Vizion.select_touching (Region, Selected, 1, 'chessboard')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="maxDistance">多近才算鄰居。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>有鄰居的物件。</returns>
    public static Region[] SelectTouching(Region region, double maxDistance, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectTouching(new[] { region }, maxDistance, metric);
    }

    /// <summary>在 MaxDistance 以內沒有別人的會留下。維持原來的順序。</summary>
    /// <remarks>留下沒有鄰居的物件</remarks>
    /// <example>
    /// <code>Vizion.select_isolated (Region, Selected, 1, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="maxDistance">多近才算鄰居。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>沒有鄰居的物件。</returns>
    public static Region[] SelectIsolated(IReadOnlyList<Region> regions, double maxDistance, string metric)
    {
        return NeighborTake(regions, NeighborCollect(regions, metric, maxDistance).Counts, false);
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>留下沒有鄰居的物件</remarks>
    /// <example>
    /// <code>Vizion.select_isolated (Region, Selected, 1, 'chessboard')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="maxDistance">多近才算鄰居。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>沒有鄰居的物件。</returns>
    public static Region[] SelectIsolated(Region region, double maxDistance, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectIsolated(new[] { region }, maxDistance, metric);
    }

    /// <summary>每個有碰到的物件各留一層。完全沒碰到的不會留下。</summary>
    /// <remarks>留下靠近其他物件的那一層像素</remarks>
    /// <example>
    /// <code>Vizion.contact_region (Region, Contact, 1, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="maxDistance">多近才算碰到。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>靠近其他物件的像素。</returns>
    public static Region[] ContactRegion(IReadOnlyList<Region> regions, double maxDistance, string metric)
    {
        NeighborRequire(regions);
        int code = ThickMetric(metric);
        double limit = NeighborLimit(maxDistance);
        if (NativeCore.TryRegionContact(regions, limit, code, out Region[] pieces))
            return pieces;
        return ContactFallback(regions, code, limit);
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>留下靠近其他物件的那一層像素</remarks>
    /// <example>
    /// <code>Vizion.contact_region (Region, Contact, 1, 'chessboard')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="maxDistance">多近才算碰到。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>靠近其他物件的像素。</returns>
    public static Region[] ContactRegion(Region region, double maxDistance, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ContactRegion(new[] { region }, maxDistance, metric);
    }

    /// <summary>透過中間的物件間接碰到也會合成同一塊。沒碰到的維持原樣。順序依原來最前面的那個。</summary>
    /// <remarks>把互相碰到的物件合成一塊</remarks>
    /// <example>
    /// <code>Vizion.union_touching (Region, Union, 1, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="maxDistance">多近就合成一塊。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>合成後的物件。</returns>
    public static Region[] UnionTouching(IReadOnlyList<Region> regions, double maxDistance, string metric)
    {
        NeighborRequire(regions);
        int code = ThickMetric(metric);
        double limit = NeighborLimit(maxDistance);
        if (NativeCore.TryRegionUnionTouching(regions, limit, code, out Region[] pieces))
            return pieces;
        return UnionTouchingFallback(regions, code, limit);
    }

    /// <summary>單一區域至少要有兩個物件，否則失敗。</summary>
    /// <remarks>把互相碰到的物件合成一塊</remarks>
    /// <example>
    /// <code>Vizion.union_touching (Region, Union, 1, 'chessboard')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="maxDistance">多近就合成一塊。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>合成後的物件。</returns>
    public static Region[] UnionTouching(Region region, double maxDistance, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return UnionTouching(new[] { region }, maxDistance, metric);
    }
}
