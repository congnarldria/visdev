namespace Vizion;

public static partial class Operators
{
    static int ThickMetric(string metric)
    {
        string kind = (metric ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "chessboard" => 0,
            "city-block" => 1,
            "euclidean" => 2,
            _ => throw new ArgumentException("Metric 只能是 chessboard、city-block 或 euclidean"),
        };
    }

    static void ThickRequire(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (region.Area == 0)
            throw new ArgumentException("區域是空的");
    }

    static Region ThickUnion(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        Region united = regions.Count == 1 ? regions[0] : Union(regions);
        ThickRequire(united);
        return united;
    }

    static float[] ThickDistance(Region region, int metric)
    {
        ThickRequire(region);
        int width = region.Width;
        int height = region.Height;
        byte[] mask = SectorMask(region);
        var dist = new float[mask.Length];
        for (int i = 0; i < mask.Length; i++)
            dist[i] = mask[i] != 0 ? float.MaxValue : 0f;
        if (metric == 0)
            ThickChess(dist, width, height);
        else if (metric == 1)
            ThickCity(dist, width, height);
        else
            ThickEuclid5(dist, width, height);
        return dist;
    }

    static void ThickCity(float[] dist, int width, int height)
    {
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = dist[row * width + column];
                if (column > 0)
                    value = Math.Min(value, dist[row * width + column - 1] + 1f);
                if (row > 0)
                    value = Math.Min(value, dist[(row - 1) * width + column] + 1f);
                dist[row * width + column] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
            {
                float value = dist[row * width + column];
                if (column + 1 < width)
                    value = Math.Min(value, dist[row * width + column + 1] + 1f);
                if (row + 1 < height)
                    value = Math.Min(value, dist[(row + 1) * width + column] + 1f);
                dist[row * width + column] = value;
            }
        }
    }

    static void ThickChess(float[] dist, int width, int height)
    {
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = dist[row * width + column];
                if (column > 0)
                    value = Math.Min(value, dist[row * width + column - 1] + 1f);
                if (row > 0)
                {
                    value = Math.Min(value, dist[(row - 1) * width + column] + 1f);
                    if (column > 0)
                        value = Math.Min(value, dist[(row - 1) * width + column - 1] + 1f);
                    if (column + 1 < width)
                        value = Math.Min(value, dist[(row - 1) * width + column + 1] + 1f);
                }
                dist[row * width + column] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
            {
                float value = dist[row * width + column];
                if (column + 1 < width)
                    value = Math.Min(value, dist[row * width + column + 1] + 1f);
                if (row + 1 < height)
                {
                    value = Math.Min(value, dist[(row + 1) * width + column] + 1f);
                    if (column + 1 < width)
                        value = Math.Min(value, dist[(row + 1) * width + column + 1] + 1f);
                    if (column > 0)
                        value = Math.Min(value, dist[(row + 1) * width + column - 1] + 1f);
                }
                dist[row * width + column] = value;
            }
        }
    }

    static float ThickTake(float[] dist, int width, int height, int row, int column, float value, float step)
    {
        if ((uint)row >= (uint)height || (uint)column >= (uint)width)
            return value;
        float candidate = dist[row * width + column] + step;
        return candidate < value ? candidate : value;
    }

    static void ThickEuclid5(float[] dist, int width, int height)
    {
        const float orthogonal = 1.0f;
        const float diagonal = 1.4f;
        const float knight = 2.1969f;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = dist[row * width + column];
                value = ThickTake(dist, width, height, row, column - 1, value, orthogonal);
                value = ThickTake(dist, width, height, row, column - 2, value, orthogonal + orthogonal);
                value = ThickTake(dist, width, height, row - 1, column, value, orthogonal);
                value = ThickTake(dist, width, height, row - 1, column - 1, value, diagonal);
                value = ThickTake(dist, width, height, row - 1, column + 1, value, diagonal);
                value = ThickTake(dist, width, height, row - 1, column - 2, value, knight);
                value = ThickTake(dist, width, height, row - 1, column + 2, value, knight);
                value = ThickTake(dist, width, height, row - 2, column - 1, value, knight);
                value = ThickTake(dist, width, height, row - 2, column + 1, value, knight);
                dist[row * width + column] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
            {
                float value = dist[row * width + column];
                value = ThickTake(dist, width, height, row, column + 1, value, orthogonal);
                value = ThickTake(dist, width, height, row, column + 2, value, orthogonal + orthogonal);
                value = ThickTake(dist, width, height, row + 1, column, value, orthogonal);
                value = ThickTake(dist, width, height, row + 1, column + 1, value, diagonal);
                value = ThickTake(dist, width, height, row + 1, column - 1, value, diagonal);
                value = ThickTake(dist, width, height, row + 1, column + 2, value, knight);
                value = ThickTake(dist, width, height, row + 1, column - 2, value, knight);
                value = ThickTake(dist, width, height, row + 2, column + 1, value, knight);
                value = ThickTake(dist, width, height, row + 2, column - 1, value, knight);
                dist[row * width + column] = value;
            }
        }
    }

    static byte ThickByte(float value)
    {
        if (!(value > 0f))
            return 0;
        if (value >= 255f)
            return 255;
        float floor = (float)Math.Floor(value);
        float frac = value - floor;
        int whole = (int)floor;
        if (frac > 0.5f)
            whole++;
        else if (frac == 0.5f && (whole & 1) != 0)
            whole++;
        if (whole < 0)
            return 0;
        if (whole > 255)
            return 255;
        return (byte)whole;
    }

    static float ThickNeighbor(float[] dist, int width, int height, int row, int column) =>
        (uint)row >= (uint)height || (uint)column >= (uint)width ? -1f : dist[row * width + column];

    static bool[] ThickRidge(float[] dist, int width, int height)
    {
        var ridge = new bool[dist.Length];
        bool found = false;
        float peak = 0f;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = dist[row * width + column];
                if (!(value > 0f))
                    continue;
                if (value > peak)
                    peak = value;
                bool keep = true;
                for (int drow = -1; drow <= 1 && keep; drow++)
                {
                    for (int dcol = -1; dcol <= 1; dcol++)
                    {
                        if (drow == 0 && dcol == 0)
                            continue;
                        if (value < ThickNeighbor(dist, width, height, row + drow, column + dcol))
                        {
                            keep = false;
                            break;
                        }
                    }
                }
                if (keep)
                {
                    ridge[row * width + column] = true;
                    found = true;
                }
            }
        }
        if (!found)
        {
            for (int i = 0; i < dist.Length; i++)
                ridge[i] = dist[i] >= peak;
        }
        return ridge;
    }

    static void ThickPeakOf(float[] dist, int width, out int row, out int column, out double distance)
    {
        int best = 0;
        for (int i = 1; i < dist.Length; i++)
        {
            if (dist[i] > dist[best])
                best = i;
        }
        row = best / width;
        column = best % width;
        distance = dist[best];
    }

    static void ThickNeckOf(float[] dist, bool[] ridge, int width, out int row, out int column, out double distance)
    {
        int best = -1;
        for (int i = 0; i < dist.Length; i++)
        {
            if (!ridge[i])
                continue;
            if (best < 0 || dist[i] < dist[best])
                best = i;
        }
        if (best < 0)
            throw new ArgumentException("區域是空的");
        row = best / width;
        column = best % width;
        distance = dist[best];
    }

    static void ThickOne(Region region, string metric, out int code)
    {
        ThickRequire(region);
        code = ThickMetric(metric);
    }

    /// <summary>每個前景像素的值是到區域外的距離。chessboard 邊和角都算一步，euclidean 用 OpenCV 的 5×5 近似。區域外是 0。多個物件先合併。超過 255 會被截掉。</summary>
    /// <remarks>把厚度畫成影像</remarks>
    /// <example>
    /// <code>Vizion.thickness_image (Region, ImageDistance, 'chessboard')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>厚度影像。</returns>
    public static ImageBuffer ThicknessImage(Region region, string metric)
    {
        ThickOne(region, metric, out int code);
        var pixels = new byte[region.Width * region.Height];
        if (NativeCore.TryThicknessImage(region, code, pixels))
            return ImageBuffer.Wrap(region.Width, region.Height, 1, pixels);
        float[] dist = ThickDistance(region, code);
        for (int i = 0; i < dist.Length; i++)
            pixels[i] = ThickByte(dist[i]);
        return ImageBuffer.Wrap(region.Width, region.Height, 1, pixels);
    }

    /// <summary>物件集合會先合併再畫厚度。</summary>
    /// <remarks>把厚度畫成影像</remarks>
    /// <example>
    /// <code>Vizion.thickness_image (Region, ImageDistance, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>厚度影像。</returns>
    public static ImageBuffer ThicknessImage(IReadOnlyList<Region> regions, string metric) =>
        ThicknessImage(ThickUnion(regions), metric);

    static void ThickEach(IReadOnlyList<Region> regions, string metric, Action<Region, int> visit)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        int code = ThickMetric(metric);
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Area == 0)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            visit(region, code);
        }
    }

    /// <summary>每個物件各自找離邊界最遠的點。一樣遠時留列最小、再來行最小的那一點。不會把物件合併。</summary>
    /// <remarks>每個物件離邊界最遠的點</remarks>
    /// <example>
    /// <code>Vizion.thickness_max (Region, 'chessboard', Row, Column, Distance)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最遠點的列。</param>
    /// <param name="columns">最遠點的行。</param>
    /// <param name="distances">到區域外的距離。</param>
    public static void ThicknessMax(IReadOnlyList<Region> regions, string metric, out int[] rows, out int[] columns, out double[] distances)
    {
        var rowList = new List<int>();
        var colList = new List<int>();
        var distList = new List<double>();
        ThickEach(regions, metric, (region, code) =>
        {
            if (NativeCore.TryThicknessPeak(region, code, out int row, out int column, out double distance))
            {
                rowList.Add(row);
                colList.Add(column);
                distList.Add(distance);
                return;
            }
            ThickPeakOf(ThickDistance(region, code), region.Width, out row, out column, out distance);
            rowList.Add(row);
            colList.Add(column);
            distList.Add(distance);
        });
        rows = rowList.ToArray();
        columns = colList.ToArray();
        distances = distList.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的座標與距離。</summary>
    /// <remarks>每個物件離邊界最遠的點</remarks>
    /// <example>
    /// <code>Vizion.thickness_max (Region, 'chessboard', Row, Column, Distance)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最遠點的列。</param>
    /// <param name="columns">最遠點的行。</param>
    /// <param name="distances">到區域外的距離。</param>
    public static void ThicknessMax(Region region, string metric, out int[] rows, out int[] columns, out double[] distances)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        ThicknessMax(new[] { region }, metric, out rows, out columns, out distances);
    }

    /// <summary>中線是距離不比鄰居小的像素。最細處是中線上距離最小的點。一樣細時留列最小、再來行最小的那一點。</summary>
    /// <remarks>每個物件最細的中線</remarks>
    /// <example>
    /// <code>Vizion.thickness_neck (Region, 'chessboard', Row, Column, Distance)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最細點的列。</param>
    /// <param name="columns">最細點的行。</param>
    /// <param name="distances">最細處的距離。</param>
    public static void ThicknessNeck(IReadOnlyList<Region> regions, string metric, out int[] rows, out int[] columns, out double[] distances)
    {
        var rowList = new List<int>();
        var colList = new List<int>();
        var distList = new List<double>();
        ThickEach(regions, metric, (region, code) =>
        {
            if (NativeCore.TryThicknessNeck(region, code, out int row, out int column, out double distance))
            {
                rowList.Add(row);
                colList.Add(column);
                distList.Add(distance);
                return;
            }
            float[] dist = ThickDistance(region, code);
            ThickNeckOf(dist, ThickRidge(dist, region.Width, region.Height), region.Width, out row, out column, out distance);
            rowList.Add(row);
            colList.Add(column);
            distList.Add(distance);
        });
        rows = rowList.ToArray();
        columns = colList.ToArray();
        distances = distList.ToArray();
    }

    /// <summary>單一區域也回傳只有一筆的最細點。</summary>
    /// <remarks>每個物件最細的中線</remarks>
    /// <example>
    /// <code>Vizion.thickness_neck (Region, 'chessboard', Row, Column, Distance)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <param name="rows">最細點的列。</param>
    /// <param name="columns">最細點的行。</param>
    /// <param name="distances">最細處的距離。</param>
    public static void ThicknessNeck(Region region, string metric, out int[] rows, out int[] columns, out double[] distances)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        ThicknessNeck(new[] { region }, metric, out rows, out columns, out distances);
    }

    /// <summary>只平均中線上的距離，不會把整塊區域平均進來。一個物件也是一筆。</summary>
    /// <remarks>每個物件中線的平均厚度</remarks>
    /// <example>
    /// <code>Vizion.thickness_mean (Region, 'chessboard', Mean)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件的中線平均距離。</returns>
    public static double[] ThicknessMean(IReadOnlyList<Region> regions, string metric)
    {
        var means = new List<double>();
        ThickEach(regions, metric, (region, code) =>
        {
            if (NativeCore.TryThicknessMean(region, code, out double mean))
            {
                means.Add(mean);
                return;
            }
            float[] dist = ThickDistance(region, code);
            bool[] ridge = ThickRidge(dist, region.Width, region.Height);
            float sum = 0f;
            int total = 0;
            for (int i = 0; i < dist.Length; i++)
            {
                if (!ridge[i])
                    continue;
                sum += dist[i];
                total++;
            }
            means.Add(sum / total);
        });
        return means.ToArray();
    }

    /// <summary>單一區域的中線平均厚度。</summary>
    /// <remarks>每個物件中線的平均厚度</remarks>
    /// <example>
    /// <code>Vizion.thickness_mean (Region, 'chessboard', Mean)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>中線平均距離。</returns>
    public static double[] ThicknessMean(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ThicknessMean(new[] { region }, metric);
    }

    /// <summary>最細處的距離除以最厚處的距離。方塊和直條接近 1，中間變細的會比較小。</summary>
    /// <remarks>每個物件有多細腰</remarks>
    /// <example>
    /// <code>Vizion.neck_ratio (Region, 'chessboard', Ratio)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件的細腰比。</returns>
    public static double[] NeckRatio(IReadOnlyList<Region> regions, string metric)
    {
        var ratios = new List<double>();
        ThickEach(regions, metric, (region, code) =>
        {
            if (NativeCore.TryNeckRatio(region, code, out double ratio))
            {
                ratios.Add(ratio);
                return;
            }
            float[] dist = ThickDistance(region, code);
            ThickPeakOf(dist, region.Width, out _, out _, out double peak);
            ThickNeckOf(dist, ThickRidge(dist, region.Width, region.Height), region.Width, out _, out _, out double neck);
            ratios.Add(peak != 0 ? neck / peak : 0);
        });
        return ratios.ToArray();
    }

    /// <summary>單一區域的細腰比。</summary>
    /// <remarks>每個物件有多細腰</remarks>
    /// <example>
    /// <code>Vizion.neck_ratio (Region, 'chessboard', Ratio)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>細腰比。</returns>
    public static double[] NeckRatio(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return NeckRatio(new[] { region }, metric);
    }

    /// <summary>把物件裡每個像素到區域外的距離加起來。一個物件也是一筆。</summary>
    /// <remarks>每個物件的距離總和</remarks>
    /// <example>
    /// <code>Vizion.thickness_sum (Region, 'chessboard', Sum)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件的距離總和。</returns>
    public static double[] ThicknessSum(IReadOnlyList<Region> regions, string metric)
    {
        var sums = new List<double>();
        ThickEach(regions, metric, (region, code) =>
        {
            if (NativeCore.TryThicknessSum(region, code, out double sum))
            {
                sums.Add(sum);
                return;
            }
            float[] dist = ThickDistance(region, code);
            float total = 0f;
            for (int i = 0; i < dist.Length; i++)
            {
                if (dist[i] > 0f)
                    total += dist[i];
            }
            sums.Add(total);
        });
        return sums.ToArray();
    }

    /// <summary>單一區域的距離總和。</summary>
    /// <remarks>每個物件的距離總和</remarks>
    /// <example>
    /// <code>Vizion.thickness_sum (Region, 'chessboard', Sum)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>距離總和。</returns>
    public static double[] ThicknessSum(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ThicknessSum(new[] { region }, metric);
    }

    /// <summary>留下最細處的距離在下限和上限之間的物件，兩端都含在內。寫反了會自動對調。沒有符合的就得到空集合。</summary>
    /// <remarks>用最細處篩選物件</remarks>
    /// <example>
    /// <code>Vizion.select_neck (Region, Selected, 2, 5, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="low">最細距離的下限。</param>
    /// <param name="high">最細距離的上限。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>最細處落在範圍裡的物件。</returns>
    public static Region[] SelectNeck(IReadOnlyList<Region> regions, double low, double high, string metric)
    {
        if (double.IsNaN(low) || double.IsInfinity(low) || double.IsNaN(high) || double.IsInfinity(high))
            throw new ArgumentOutOfRangeException(nameof(low), "上下限必須是有限的數");
        double floor = low <= high ? low : high;
        double ceiling = low <= high ? high : low;
        var kept = new List<Region>();
        ThicknessNeck(regions, metric, out _, out _, out double[] necks);
        for (int i = 0; i < regions.Count; i++)
        {
            if (necks[i] >= floor && necks[i] <= ceiling)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域依最細處決定留或不留。</summary>
    /// <remarks>用最細處篩選物件</remarks>
    /// <example>
    /// <code>Vizion.select_neck (Region, Selected, 2, 5, 'chessboard')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="low">最細距離的下限。</param>
    /// <param name="high">最細距離的上限。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>符合的物件。</returns>
    public static Region[] SelectNeck(Region region, double low, double high, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectNeck(new[] { region }, low, high, metric);
    }

    /// <summary>留下離邊界距離落在範圍裡的像素。下限和上限含在內，寫反了會自動對調。多個物件先合併。區域外面的像素只有在 0 落在範圍裡才會留下。</summary>
    /// <remarks>留下離邊界一定距離的像素</remarks>
    /// <example>
    /// <code>Vizion.band_thickness (Region, RegionBand, 3, 5, 'chessboard')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="low">距離下限。</param>
    /// <param name="high">距離上限。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>距離落在範圍裡的區域。</returns>
    public static Region BandThickness(Region region, double low, double high, string metric)
    {
        ThickOne(region, metric, out int code);
        if (double.IsNaN(low) || double.IsInfinity(low) || double.IsNaN(high) || double.IsInfinity(high))
            throw new ArgumentOutOfRangeException(nameof(low), "上下限必須是有限的數");
        if (NativeCore.TryBandThickness(region, low, high, code, out Region band))
            return band;
        double floor = low <= high ? low : high;
        double ceiling = low <= high ? high : low;
        float[] dist = ThickDistance(region, code);
        var mask = new byte[dist.Length];
        for (int i = 0; i < dist.Length; i++)
        {
            double value = dist[i];
            mask[i] = value >= floor && value <= ceiling ? (byte)255 : (byte)0;
        }
        return SectorFromMask(region.Width, region.Height, mask);
    }

    /// <summary>物件集合會先合併再取距離帶。</summary>
    /// <remarks>留下離邊界一定距離的像素</remarks>
    /// <example>
    /// <code>Vizion.band_thickness (Region, RegionBand, 3, 5, 'chessboard')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="low">距離下限。</param>
    /// <param name="high">距離上限。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>距離落在範圍裡的區域。</returns>
    public static Region BandThickness(IReadOnlyList<Region> regions, double low, double high, string metric) =>
        BandThickness(ThickUnion(regions), low, high, metric);
}
