namespace Vizion;

public static partial class Operators
{
    static double SideBearing(double drow, double dcolumn)
    {
        if (Math.Abs(drow) < 1e-9 && Math.Abs(dcolumn) < 1e-9)
            return 0.0;
        double deg = Math.Atan2(drow, dcolumn) * (180.0 / Math.PI);
        if (deg < 0)
            deg += 360.0;
        return deg;
    }

    static int SideCode(string side)
    {
        string kind = (side ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "right" => 0,
            "left" => 1,
            "below" => 2,
            "above" => 3,
            _ => throw new ArgumentException("Side 只能是 right、left、below 或 above"),
        };
    }

    static bool SideKeepFallback(Region left, Region right, int side)
    {
        DistanceCenter(left, out double row1, out double col1);
        DistanceCenter(right, out double row2, out double col2);
        return side switch
        {
            0 => col1 > col2,
            1 => col1 < col2,
            2 => row1 > row2,
            _ => row1 < row2,
        };
    }

    static double AngleFallback(Region left, Region right)
    {
        DistanceCenter(left, out double row1, out double col1);
        DistanceCenter(right, out double row2, out double col2);
        return SideBearing(row1 - row2, col1 - col2);
    }

    static void GapFallback(Region left, Region right, int metric, out Region gap, out double area, out double width)
    {
        float[] dist = DistanceToward(right, metric);
        float[] back = DistanceToward(left, metric);
        byte[] one = SectorMask(left);
        byte[] other = SectorMask(right);
        double nearest = double.MaxValue;
        for (int i = 0; i < dist.Length; i++)
        {
            if (one[i] != 0 && dist[i] < nearest)
                nearest = dist[i];
        }
        if (nearest == double.MaxValue)
            throw new ArgumentException("區域是空的");
        var mask = new byte[one.Length];
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (one[i] == 0 && other[i] == 0 && back[i] + dist[i] <= nearest + 1e-6)
            {
                mask[i] = 255;
                count++;
            }
        }
        gap = SectorFromMask(left.Width, left.Height, mask);
        area = count;
        width = nearest > 1.0 ? nearest - 1.0 : 0.0;
    }

    static void SideRequireKept(IReadOnlyList<Region> region1, int pairCount)
    {
        if (region1.Count != pairCount)
            throw new ArgumentException("篩選時第一組的物件會各自保留，請讓兩邊物件數相同，或第二組只有一個物件");
    }

    /// <summary>物件中心相對參考中心的方位角。0 度朝右，順時針往下。正下方是 90，正左是 180，正上方是 270。兩個中心重合時是 0。</summary>
    /// <remarks>物件中心在參考中心的哪個方向</remarks>
    /// <example>
    /// <code>Vizion.region_angle (Region1, Region2, Angle)</code>
    /// </example>
    /// <param name="region1">物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <returns>每一對的方位角，單位是度。</returns>
    public static double[] RegionAngle(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2)
    {
        OverlapPair(region1, region2, out Region[] left, out Region[] right);
        var values = new double[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            if (NativeCore.TryRegionAngle(left[i], right[i], out double angle))
                values[i] = angle;
            else
                values[i] = AngleFallback(left[i], right[i]);
        }
        return values;
    }

    /// <summary>單一區域也回傳只有一筆的方位角。</summary>
    /// <remarks>物件中心在參考中心的哪個方向</remarks>
    /// <example>
    /// <code>Vizion.region_angle (Region1, Region2, Angle)</code>
    /// </example>
    /// <param name="region1">物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <returns>方位角，單位是度。</returns>
    public static double[] RegionAngle(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return RegionAngle(new[] { region1 }, new[] { region2 });
    }

    public static double[] RegionAngle(Region region1, IReadOnlyList<Region> region2) =>
        RegionAngle(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] RegionAngle(IReadOnlyList<Region> region1, Region region2) =>
        RegionAngle(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>用中心比較。right 是中心在參考的右方，below 是下方。中心對齊的不算。第一組物件各自保留。</summary>
    /// <remarks>留下參考區域某一側的物件</remarks>
    /// <example>
    /// <code>Vizion.select_side (Region1, Region2, Selected, 'right')</code>
    /// </example>
    /// <param name="region1">要篩選的物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="side">right、left、below 或 above。</param>
    /// <returns>落在指定一側的物件。</returns>
    public static Region[] SelectSide(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string side)
    {
        int code = SideCode(side);
        OverlapPair(region1, region2, out Region[] left, out Region[] right);
        SideRequireKept(region1, left.Length);
        var kept = new List<Region>();
        for (int i = 0; i < left.Length; i++)
        {
            bool keep;
            if (NativeCore.TrySelectSide(left[i], right[i], code, out int flag))
                keep = flag != 0;
            else
                keep = SideKeepFallback(left[i], right[i], code);
            if (keep)
                kept.Add(region1[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域依中心決定留或不留。</summary>
    /// <remarks>留下參考區域某一側的物件</remarks>
    /// <example>
    /// <code>Vizion.select_side (Region1, Region2, Selected, 'right')</code>
    /// </example>
    /// <param name="region1">要篩選的區域。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="side">right、left、below 或 above。</param>
    /// <returns>符合的物件。</returns>
    public static Region[] SelectSide(Region region1, Region region2, string side)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return SelectSide(new[] { region1 }, new[] { region2 }, side);
    }

    public static Region[] SelectSide(Region region1, IReadOnlyList<Region> region2, string side) =>
        SelectSide(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, side);

    public static Region[] SelectSide(IReadOnlyList<Region> region1, Region region2, string side) =>
        SelectSide(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, side);

    /// <summary>依到參考區域的最近距離排序。near 由近到遠，far 由遠到近。距離一樣時維持原來的順序。第一組物件各自保留。</summary>
    /// <remarks>按到參考區域的距離排序</remarks>
    /// <example>
    /// <code>Vizion.sort_distance (Region1, Region2, Sorted, 'near', 'chessboard')</code>
    /// </example>
    /// <param name="region1">要排序的物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="order">near 或 far。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortDistance(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string order, string metric)
    {
        string kind = (order ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind != "near" && kind != "far")
            throw new ArgumentException("Order 只能是 near 或 far");
        double[] distances = DistanceObjects(region1, region2, metric);
        SideRequireKept(region1, distances.Length);
        var rank = new int[region1.Count];
        for (int i = 0; i < rank.Length; i++)
            rank[i] = i;
        Array.Sort(rank, (a, b) =>
        {
            int cmp = kind == "near" ? distances[a].CompareTo(distances[b]) : distances[b].CompareTo(distances[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        });
        var kept = new Region[rank.Length];
        for (int i = 0; i < rank.Length; i++)
            kept[i] = region1[rank[i]];
        return kept;
    }

    /// <summary>單一區域排序後仍是自己。</summary>
    /// <remarks>按到參考區域的距離排序</remarks>
    /// <example>
    /// <code>Vizion.sort_distance (Region1, Region2, Sorted, 'near', 'chessboard')</code>
    /// </example>
    /// <param name="region1">要排序的區域。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="order">near 或 far。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortDistance(Region region1, Region region2, string order, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return SortDistance(new[] { region1 }, new[] { region2 }, order, metric);
    }

    public static Region[] SortDistance(Region region1, IReadOnlyList<Region> region2, string order, string metric) =>
        SortDistance(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, order, metric);

    public static Region[] SortDistance(IReadOnlyList<Region> region1, Region region2, string order, string metric) =>
        SortDistance(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, order, metric);

    static Region PickByDistance(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric, bool far)
    {
        double[] distances = DistanceObjects(region1, region2, metric);
        SideRequireKept(region1, distances.Length);
        int best = 0;
        for (int i = 1; i < distances.Length; i++)
        {
            if (far)
            {
                if (distances[i] > distances[best])
                    best = i;
            }
            else if (distances[i] < distances[best])
                best = i;
        }
        return region1[best];
    }

    /// <summary>留下離參考區域最近的物件。比的是最近距離。一樣近時留原來排前面的那個。</summary>
    /// <remarks>留下離參考區域最近的物件</remarks>
    /// <example>
    /// <code>Vizion.nearest_one (Region1, Region2, Selected, 'chessboard')</code>
    /// </example>
    /// <param name="region1">物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最近的那個物件。</returns>
    public static Region[] NearestOne(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric) =>
        new[] { PickByDistance(region1, region2, metric, false) };

    /// <summary>單一區域就是最近的那個。</summary>
    /// <remarks>留下離參考區域最近的物件</remarks>
    /// <example>
    /// <code>Vizion.nearest_one (Region1, Region2, Selected, 'chessboard')</code>
    /// </example>
    /// <param name="region1">物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最近的那個物件。</returns>
    public static Region[] NearestOne(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return NearestOne(new[] { region1 }, new[] { region2 }, metric);
    }

    public static Region[] NearestOne(Region region1, IReadOnlyList<Region> region2, string metric) =>
        NearestOne(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static Region[] NearestOne(IReadOnlyList<Region> region1, Region region2, string metric) =>
        NearestOne(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    /// <summary>留下離參考區域最遠的物件。比的是最近距離，所以整塊都離得比較遠的會被留下。一樣遠時留原來排前面的那個。</summary>
    /// <remarks>留下離參考區域最遠的物件</remarks>
    /// <example>
    /// <code>Vizion.farthest_one (Region1, Region2, Selected, 'chessboard')</code>
    /// </example>
    /// <param name="region1">物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最遠的那個物件。</returns>
    public static Region[] FarthestOne(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric) =>
        new[] { PickByDistance(region1, region2, metric, true) };

    /// <summary>單一區域就是最遠的那個。</summary>
    /// <remarks>留下離參考區域最遠的物件</remarks>
    /// <example>
    /// <code>Vizion.farthest_one (Region1, Region2, Selected, 'chessboard')</code>
    /// </example>
    /// <param name="region1">物件。</param>
    /// <param name="region2">參考區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最遠的那個物件。</returns>
    public static Region[] FarthestOne(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return FarthestOne(new[] { region1 }, new[] { region2 }, metric);
    }

    public static Region[] FarthestOne(Region region1, IReadOnlyList<Region> region2, string metric) =>
        FarthestOne(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static Region[] FarthestOne(IReadOnlyList<Region> region1, Region region2, string metric) =>
        FarthestOne(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    /// <summary>空隙是兩邊都不在、而且到兩邊的距離加起來等於分隔距離的像素。碰到或重疊時沒有空隙，這一對不會留下。</summary>
    /// <remarks>留下兩組物件中間的空隙</remarks>
    /// <example>
    /// <code>Vizion.gap_region (Region1, Region2, RegionGap, 'city-block')</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對中間的空隙。沒有空隙的配對會略過。</returns>
    public static Region[] GapRegion(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var kept = new List<Region>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            Region gap;
            if (!NativeCore.TryGapRegion(left, right, code, out gap))
                GapFallback(left, right, code, out gap, out _, out _);
            if (gap.Area != 0)
                kept.Add(gap);
        });
        return kept.ToArray();
    }

    /// <summary>單一區域也回傳中間的空隙。沒有空隙時得到空集合。</summary>
    /// <remarks>留下兩組物件中間的空隙</remarks>
    /// <example>
    /// <code>Vizion.gap_region (Region1, Region2, RegionGap, 'city-block')</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>中間的空隙。</returns>
    public static Region[] GapRegion(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return GapRegion(new[] { region1 }, new[] { region2 }, metric);
    }

    public static Region[] GapRegion(Region region1, IReadOnlyList<Region> region2, string metric) =>
        GapRegion(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static Region[] GapRegion(IReadOnlyList<Region> region1, Region region2, string metric) =>
        GapRegion(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    /// <summary>空隙的像素數。碰到或重疊是 0。一個結果也是 tuple。</summary>
    /// <remarks>兩組物件中間的空隙有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.gap_area (Region1, Region2, 'city-block', Area)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對空隙的像素數。</returns>
    public static double[] GapArea(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var values = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            if (NativeCore.TryGapArea(left, right, code, out double area))
                values.Add(area);
            else
            {
                GapFallback(left, right, code, out _, out double fallback, out _);
                values.Add(fallback);
            }
        });
        return values.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的空隙面積。</summary>
    /// <remarks>兩組物件中間的空隙有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.gap_area (Region1, Region2, 'city-block', Area)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>空隙的像素數。</returns>
    public static double[] GapArea(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return GapArea(new[] { region1 }, new[] { region2 }, metric);
    }

    public static double[] GapArea(Region region1, IReadOnlyList<Region> region2, string metric) =>
        GapArea(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static double[] GapArea(IReadOnlyList<Region> region1, Region region2, string metric) =>
        GapArea(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    /// <summary>中間空了幾步，等於最近距離減 1。碰到或重疊是 0。一個結果也是 tuple。</summary>
    /// <remarks>兩組物件中間空了幾步</remarks>
    /// <example>
    /// <code>Vizion.gap_width (Region1, Region2, 'city-block', Width)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對中間空了幾步。</returns>
    public static double[] GapWidth(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var values = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            if (NativeCore.TryGapWidth(left, right, code, out double width))
                values.Add(width);
            else
            {
                GapFallback(left, right, code, out _, out _, out double fallback);
                values.Add(fallback);
            }
        });
        return values.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的空隙寬度。</summary>
    /// <remarks>兩組物件中間空了幾步</remarks>
    /// <example>
    /// <code>Vizion.gap_width (Region1, Region2, 'city-block', Width)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>中間空了幾步。</returns>
    public static double[] GapWidth(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return GapWidth(new[] { region1 }, new[] { region2 }, metric);
    }

    public static double[] GapWidth(Region region1, IReadOnlyList<Region> region2, string metric) =>
        GapWidth(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static double[] GapWidth(IReadOnlyList<Region> region1, Region region2, string metric) =>
        GapWidth(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);
}
