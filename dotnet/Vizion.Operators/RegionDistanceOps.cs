namespace Vizion;

public static partial class Operators
{
    static float[] DistanceToward(Region other, int metric)
    {
        int width = other.Width;
        int height = other.Height;
        byte[] mask = SectorMask(other);
        var dist = new float[mask.Length];
        for (int i = 0; i < mask.Length; i++)
            dist[i] = mask[i] != 0 ? 0f : float.MaxValue;
        if (metric == 0)
            ThickChess(dist, width, height);
        else if (metric == 1)
            ThickCity(dist, width, height);
        else
            ThickEuclid5(dist, width, height);
        return dist;
    }

    static void DistanceRun(float[] dist, int width, int height, int metric)
    {
        if (metric == 0)
            ThickChess(dist, width, height);
        else if (metric == 1)
            ThickCity(dist, width, height);
        else
            ThickEuclid5(dist, width, height);
    }

    static void DistancePick(float[] dist, byte[] mask, int width, bool far, out int row, out int column, out double distance)
    {
        int best = -1;
        for (int i = 0; i < dist.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            if (best < 0)
                best = i;
            else if (far)
            {
                if (dist[i] > dist[best])
                    best = i;
            }
            else if (dist[i] < dist[best])
                best = i;
        }
        if (best < 0)
            throw new ArgumentException("區域是空的");
        row = best / width;
        column = best % width;
        distance = dist[best];
    }

    static void DistanceNearestOn(Region other, int metric, int row, int column, out int hitRow, out int hitColumn)
    {
        int width = other.Width;
        int height = other.Height;
        var dist = new float[width * height];
        for (int i = 0; i < dist.Length; i++)
            dist[i] = float.MaxValue;
        dist[row * width + column] = 0f;
        DistanceRun(dist, width, height, metric);
        DistancePick(dist, SectorMask(other), width, false, out hitRow, out hitColumn, out _);
    }

    static void DistanceCenter(Region region, out double row, out double column)
    {
        double sumRow = 0;
        double sumColumn = 0;
        int area = 0;
        byte[] mask = SectorMask(region);
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            sumRow += i / region.Width;
            sumColumn += i % region.Width;
            area++;
        }
        if (area == 0)
            throw new ArgumentException("區域是空的");
        row = sumRow / area;
        column = sumColumn / area;
    }

    static double DistanceCenterDelta(int metric, double drow, double dcolumn)
    {
        if (metric == 0)
            return Math.Max(Math.Abs(drow), Math.Abs(dcolumn));
        if (metric == 1)
            return Math.Abs(drow) + Math.Abs(dcolumn);
        return Math.Sqrt(drow * drow + dcolumn * dcolumn);
    }

    static void DistanceEach(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric, Action<Region, Region, int> visit)
    {
        int code = ThickMetric(metric);
        OverlapPair(region1, region2, out Region[] left, out Region[] right);
        for (int i = 0; i < left.Length; i++)
            visit(left[i], right[i], code);
    }

    static double DistanceMinFallback(Region left, Region right, int metric)
    {
        DistancePick(DistanceToward(right, metric), SectorMask(left), left.Width, false, out _, out _, out double distance);
        return distance;
    }

    static double DistanceFarFallback(Region left, Region right, int metric)
    {
        DistancePick(DistanceToward(right, metric), SectorMask(left), left.Width, true, out _, out _, out double distance);
        return distance;
    }

    static Region FacingFallback(Region left, Region right, int metric)
    {
        float[] dist = DistanceToward(right, metric);
        byte[] mask = SectorMask(left);
        DistancePick(dist, mask, left.Width, false, out _, out _, out double limit);
        var edge = new byte[mask.Length];
        for (int i = 0; i < mask.Length; i++)
            edge[i] = mask[i] != 0 && dist[i] <= limit + 1e-6 ? (byte)255 : (byte)0;
        return SectorFromMask(left.Width, left.Height, edge);
    }

    /// <summary>每個物件到對照區域的最近距離。不會把物件合併。重疊是 0。相鄰但沒重疊是 1。配對方式和重疊面積相同。</summary>
    /// <remarks>每個物件到對照區域的最近距離</remarks>
    /// <example>
    /// <code>Vizion.distance_objects (Region1, Region2, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對的最近距離。</returns>
    public static double[] DistanceObjects(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var values = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            if (NativeCore.TryDistanceObjects(left, right, code, out double distance))
                values.Add(distance);
            else
                values.Add(DistanceMinFallback(left, right, code));
        });
        return values.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的最近距離。</summary>
    /// <remarks>每個物件到對照區域的最近距離</remarks>
    /// <example>
    /// <code>Vizion.distance_objects (Region1, Region2, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最近距離。</returns>
    public static double[] DistanceObjects(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return DistanceObjects(new[] { region1 }, new[] { region2 }, metric);
    }

    public static double[] DistanceObjects(Region region1, IReadOnlyList<Region> region2, string metric) =>
        DistanceObjects(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static double[] DistanceObjects(IReadOnlyList<Region> region1, Region region2, string metric) =>
        DistanceObjects(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    /// <summary>量的是第一組裡離第二組最遠的那個像素，不是兩個凸包的頂點。</summary>
    /// <remarks>每個物件離對照區域最遠的點有多遠</remarks>
    /// <example>
    /// <code>Vizion.distance_objects_far (Region1, Region2, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對的最遠距離。</returns>
    public static double[] DistanceObjectsFar(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var values = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            if (NativeCore.TryDistanceObjectsFar(left, right, code, out double distance))
                values.Add(distance);
            else
                values.Add(DistanceFarFallback(left, right, code));
        });
        return values.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的最遠距離。</summary>
    /// <remarks>每個物件離對照區域最遠的點有多遠</remarks>
    /// <example>
    /// <code>Vizion.distance_objects_far (Region1, Region2, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最遠距離。</returns>
    public static double[] DistanceObjectsFar(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return DistanceObjectsFar(new[] { region1 }, new[] { region2 }, metric);
    }

    public static double[] DistanceObjectsFar(Region region1, IReadOnlyList<Region> region2, string metric) =>
        DistanceObjectsFar(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static double[] DistanceObjectsFar(IReadOnlyList<Region> region1, Region region2, string metric) =>
        DistanceObjectsFar(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    static void DistancePoints(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric, bool far,
        out int[] rows1, out int[] columns1, out int[] rows2, out int[] columns2, out double[] distances)
    {
        var row1 = new List<int>();
        var col1 = new List<int>();
        var row2 = new List<int>();
        var col2 = new List<int>();
        var dist = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            bool native = far
                ? NativeCore.TryFarthestObjectPoint(left, right, code, out int r1, out int c1, out int r2, out int c2, out double distance)
                : NativeCore.TryNearestObjectPoint(left, right, code, out r1, out c1, out r2, out c2, out distance);
            if (!native)
            {
                DistancePick(DistanceToward(right, code), SectorMask(left), left.Width, far, out r1, out c1, out distance);
                DistanceNearestOn(right, code, r1, c1, out r2, out c2);
            }
            row1.Add(r1);
            col1.Add(c1);
            row2.Add(r2);
            col2.Add(c2);
            dist.Add(distance);
        });
        rows1 = row1.ToArray();
        columns1 = col1.ToArray();
        rows2 = row2.ToArray();
        columns2 = col2.ToArray();
        distances = dist.ToArray();
    }

    /// <summary>一樣近時，第一組留列最小、再來行最小的那一點，第二組也一樣。重疊時兩個點是同一個像素，距離是 0。</summary>
    /// <remarks>找出兩組物件最接近的像素</remarks>
    /// <example>
    /// <code>Vizion.nearest_object_point (Region1, Region2, 'chessboard', Row1, Column1, Row2, Column2, Distance)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows1">第一組最近點的列。</param>
    /// <param name="columns1">第一組最近點的行。</param>
    /// <param name="rows2">第二組最近點的列。</param>
    /// <param name="columns2">第二組最近點的行。</param>
    /// <param name="distances">最近距離。</param>
    public static void NearestObjectPoint(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric,
        out int[] rows1, out int[] columns1, out int[] rows2, out int[] columns2, out double[] distances) =>
        DistancePoints(region1, region2, metric, false, out rows1, out columns1, out rows2, out columns2, out distances);

    /// <summary>單一區域也回傳只有一筆的最近點。</summary>
    /// <remarks>找出兩組物件最接近的像素</remarks>
    /// <example>
    /// <code>Vizion.nearest_object_point (Region1, Region2, 'chessboard', Row1, Column1, Row2, Column2, Distance)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows1">第一組最近點的列。</param>
    /// <param name="columns1">第一組最近點的行。</param>
    /// <param name="rows2">第二組最近點的列。</param>
    /// <param name="columns2">第二組最近點的行。</param>
    /// <param name="distances">最近距離。</param>
    public static void NearestObjectPoint(Region region1, Region region2, string metric,
        out int[] rows1, out int[] columns1, out int[] rows2, out int[] columns2, out double[] distances)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        NearestObjectPoint(new[] { region1 }, new[] { region2 }, metric, out rows1, out columns1, out rows2, out columns2, out distances);
    }

    /// <summary>一樣遠時留列最小、再來行最小的那一點。第二組回報離這個點最近的像素。</summary>
    /// <remarks>找出第一組裡離對照區域最遠的像素</remarks>
    /// <example>
    /// <code>Vizion.farthest_object_point (Region1, Region2, 'chessboard', Row1, Column1, Row2, Column2, Distance)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows1">第一組最遠點的列。</param>
    /// <param name="columns1">第一組最遠點的行。</param>
    /// <param name="rows2">第二組最近點的列。</param>
    /// <param name="columns2">第二組最近點的行。</param>
    /// <param name="distances">最遠距離。</param>
    public static void FarthestObjectPoint(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric,
        out int[] rows1, out int[] columns1, out int[] rows2, out int[] columns2, out double[] distances) =>
        DistancePoints(region1, region2, metric, true, out rows1, out columns1, out rows2, out columns2, out distances);

    /// <summary>單一區域也回傳只有一筆的最遠點。</summary>
    /// <remarks>找出第一組裡離對照區域最遠的像素</remarks>
    /// <example>
    /// <code>Vizion.farthest_object_point (Region1, Region2, 'chessboard', Row1, Column1, Row2, Column2, Distance)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows1">第一組最遠點的列。</param>
    /// <param name="columns1">第一組最遠點的行。</param>
    /// <param name="rows2">第二組最近點的列。</param>
    /// <param name="columns2">第二組最近點的行。</param>
    /// <param name="distances">最遠距離。</param>
    public static void FarthestObjectPoint(Region region1, Region region2, string metric,
        out int[] rows1, out int[] columns1, out int[] rows2, out int[] columns2, out double[] distances)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        FarthestObjectPoint(new[] { region1 }, new[] { region2 }, metric, out rows1, out columns1, out rows2, out columns2, out distances);
    }

    /// <summary>中心是像素座標的平均。列或行是正的，表示第二組在第一組的下方或右方。Metric 只用來確認名稱有效。</summary>
    /// <remarks>兩個物件中心的位移</remarks>
    /// <example>
    /// <code>Vizion.centroid_offset (Region1, Region2, 'chessboard', Row, Column)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">列位移。</param>
    /// <param name="columns">行位移。</param>
    public static void CentroidOffset(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric, out double[] rows, out double[] columns)
    {
        var rowList = new List<double>();
        var colList = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, _) =>
        {
            if (NativeCore.TryCentroidOffset(left, right, out double row, out double column))
            {
                rowList.Add(row);
                colList.Add(column);
                return;
            }
            DistanceCenter(left, out double row1, out double col1);
            DistanceCenter(right, out double row2, out double col2);
            rowList.Add(row2 - row1);
            colList.Add(col2 - col1);
        });
        rows = rowList.ToArray();
        columns = colList.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的中心位移。</summary>
    /// <remarks>兩個物件中心的位移</remarks>
    /// <example>
    /// <code>Vizion.centroid_offset (Region1, Region2, 'chessboard', Row, Column)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">列位移。</param>
    /// <param name="columns">行位移。</param>
    public static void CentroidOffset(Region region1, Region region2, string metric, out double[] rows, out double[] columns)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        CentroidOffset(new[] { region1 }, new[] { region2 }, metric, out rows, out columns);
    }

    /// <summary>用選的距離去量兩個中心。方塊的中心是對角的平均。euclidean 用直角距離，不用距離轉換。</summary>
    /// <remarks>兩個物件中心隔多遠</remarks>
    /// <example>
    /// <code>Vizion.centroid_distance (Region1, Region2, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對中心的距離。</returns>
    public static double[] CentroidDistance(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var values = new List<double>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            if (NativeCore.TryCentroidDistance(left, right, code, out double distance))
            {
                values.Add(distance);
                return;
            }
            DistanceCenter(left, out double row1, out double col1);
            DistanceCenter(right, out double row2, out double col2);
            values.Add(DistanceCenterDelta(code, row2 - row1, col2 - col1));
        });
        return values.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的中心距離。</summary>
    /// <remarks>兩個物件中心隔多遠</remarks>
    /// <example>
    /// <code>Vizion.centroid_distance (Region1, Region2, 'chessboard', Distance)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>中心距離。</returns>
    public static double[] CentroidDistance(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return CentroidDistance(new[] { region1 }, new[] { region2 }, metric);
    }

    public static double[] CentroidDistance(Region region1, IReadOnlyList<Region> region2, string metric) =>
        CentroidDistance(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static double[] CentroidDistance(IReadOnlyList<Region> region1, Region region2, string metric) =>
        CentroidDistance(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);

    /// <summary>留下第一組裡、到第二組的最近距離在下限和上限之間的物件，兩端都含在內。寫反了會自動對調。沒有符合的就得到空集合。</summary>
    /// <remarks>用最近距離篩選物件</remarks>
    /// <example>
    /// <code>Vizion.select_object_distance (Region1, Region2, Selected, 0, 1, 'chessboard')</code>
    /// </example>
    /// <param name="region1">要篩選的物件。</param>
    /// <param name="region2">對照區域。</param>
    /// <param name="low">距離下限。</param>
    /// <param name="high">距離上限。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最近距離落在範圍裡的物件。</returns>
    public static Region[] SelectObjectDistance(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, double low, double high, string metric)
    {
        if (double.IsNaN(low) || double.IsInfinity(low) || double.IsNaN(high) || double.IsInfinity(high))
            throw new ArgumentOutOfRangeException(nameof(low), "上下限必須是有限的數");
        double[] distances = DistanceObjects(region1, region2, metric);
        if (region1.Count != distances.Length)
            throw new ArgumentException("篩選時第一組的物件會各自保留，請讓兩邊物件數相同，或第二組只有一個物件");
        double floor = low <= high ? low : high;
        double ceiling = low <= high ? high : low;
        var kept = new List<Region>();
        for (int i = 0; i < region1.Count; i++)
        {
            if (distances[i] >= floor && distances[i] <= ceiling)
                kept.Add(region1[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域依最近距離決定留或不留。</summary>
    /// <remarks>用最近距離篩選物件</remarks>
    /// <example>
    /// <code>Vizion.select_object_distance (Region1, Region2, Selected, 0, 1, 'chessboard')</code>
    /// </example>
    /// <param name="region1">要篩選的區域。</param>
    /// <param name="region2">對照區域。</param>
    /// <param name="low">距離下限。</param>
    /// <param name="high">距離上限。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>符合的物件。</returns>
    public static Region[] SelectObjectDistance(Region region1, Region region2, double low, double high, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return SelectObjectDistance(new[] { region1 }, new[] { region2 }, low, high, metric);
    }

    public static Region[] SelectObjectDistance(Region region1, IReadOnlyList<Region> region2, double low, double high, string metric) =>
        SelectObjectDistance(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, low, high, metric);

    public static Region[] SelectObjectDistance(IReadOnlyList<Region> region1, Region region2, double low, double high, string metric) =>
        SelectObjectDistance(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, low, high, metric);

    /// <summary>每個物件留下距離等於最近距離的像素。重疊時留下重疊的部分。結果依物件排列。</summary>
    /// <remarks>留下每個物件朝向對照區域的那一側</remarks>
    /// <example>
    /// <code>Vizion.facing_region (Region1, Region2, RegionEdge, 'chessboard')</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每一對朝向對照區域的像素。</returns>
    public static Region[] FacingRegion(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, string metric)
    {
        var kept = new List<Region>();
        DistanceEach(region1, region2, metric, (left, right, code) =>
        {
            if (NativeCore.TryFacingRegion(left, right, code, out Region edge))
                kept.Add(edge);
            else
                kept.Add(FacingFallback(left, right, code));
        });
        return kept.ToArray();
    }

    /// <summary>單一區域也回傳只有一個朝向邊。</summary>
    /// <remarks>留下每個物件朝向對照區域的那一側</remarks>
    /// <example>
    /// <code>Vizion.facing_region (Region1, Region2, RegionEdge, 'chessboard')</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>朝向對照區域的像素。</returns>
    public static Region[] FacingRegion(Region region1, Region region2, string metric)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return FacingRegion(new[] { region1 }, new[] { region2 }, metric);
    }

    public static Region[] FacingRegion(Region region1, IReadOnlyList<Region> region2, string metric) =>
        FacingRegion(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, metric);

    public static Region[] FacingRegion(IReadOnlyList<Region> region1, Region region2, string metric) =>
        FacingRegion(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, metric);
}
