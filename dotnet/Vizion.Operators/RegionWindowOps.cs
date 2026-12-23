namespace Vizion;

public static partial class Operators
{
    internal sealed class WindowFacts
    {
        public int[] Inside = Array.Empty<int>();
        public int[] Outside = Array.Empty<int>();
        public double[] Ratio = Array.Empty<double>();
        public int[] Depth = Array.Empty<int>();
    }

    static void WindowRequire(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        if (width < 1 || height < 1 || width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static int WindowRound(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException(name + " 必須是數字");
        if (value > int.MaxValue || value < int.MinValue)
            throw new ArgumentException(name + " 超出範圍");
        return (int)Math.Round(value, MidpointRounding.ToEven);
    }

    static void WindowBox(double row1, double column1, double row2, double column2, out int r1, out int c1, out int r2, out int c2)
    {
        r1 = WindowRound(row1, "Row1");
        c1 = WindowRound(column1, "Column1");
        r2 = WindowRound(row2, "Row2");
        c2 = WindowRound(column2, "Column2");
        if (r2 < r1 || c2 < c1)
            throw new ArgumentException("矩形座標不正確");
    }

    static int WindowMetric(string metric)
    {
        string name = (metric ?? "").Trim().Trim('\'').Trim('"').ToLowerInvariant();
        if (name == "chessboard")
            return 0;
        if (name == "city-block")
            return 1;
        throw new ArgumentException("Metric 只能是 chessboard 或 city-block");
    }

    static byte[] WindowPaint(Region region)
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
            if (start >= region.Width || length <= 0)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            for (int step = 0; step < length; step++)
                mask[row * region.Width + start + step] = 255;
        }
        return mask;
    }

    static long WindowGap(int value, int low, int high)
    {
        if (value < low)
            return (long)low - value;
        if (value > high)
            return (long)value - high;
        return 0;
    }

    static bool WindowMeasure(byte[] mask, int width, int height, int row1, int column1, int row2, int column2, int metric,
        out int inside, out int outside, out double ratio, out int depth, byte[]? overflow)
    {
        inside = 0;
        outside = 0;
        ratio = 0;
        depth = 0;
        if (overflow != null)
            Array.Clear(overflow);
        long farthest = 0;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                if (mask[row * width + column] == 0)
                    continue;
                if (row >= row1 && row <= row2 && column >= column1 && column <= column2)
                {
                    inside++;
                    continue;
                }
                outside++;
                if (overflow != null)
                    overflow[row * width + column] = 255;
                long gapRow = WindowGap(row, row1, row2);
                long gapCol = WindowGap(column, column1, column2);
                long gap = metric == 1 ? gapRow + gapCol : Math.Max(gapRow, gapCol);
                if (gap > farthest)
                    farthest = gap;
            }
        }
        if (inside + outside < 1 || farthest > int.MaxValue)
            return false;
        ratio = (double)inside / (double)(inside + outside);
        depth = (int)farthest;
        return true;
    }

    static WindowFacts WindowFactsFallback(IReadOnlyList<Region> regions, int row1, int column1, int row2, int column2, int metric)
    {
        WindowRequire(regions);
        var facts = new WindowFacts
        {
            Inside = new int[regions.Count],
            Outside = new int[regions.Count],
            Ratio = new double[regions.Count],
            Depth = new int[regions.Count],
        };
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = WindowPaint(regions[i]);
            if (!WindowMeasure(mask, regions[i].Width, regions[i].Height, row1, column1, row2, column2, metric,
                    out facts.Inside[i], out facts.Outside[i], out facts.Ratio[i], out facts.Depth[i], null))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
        }
        return facts;
    }

    static WindowFacts WindowFactsOf(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2, string metric)
    {
        WindowRequire(regions);
        WindowBox(row1, column1, row2, column2, out int r1, out int c1, out int r2, out int c2);
        int code = WindowMetric(metric);
        if (NativeCore.TryRegionWindowFacts(regions, r1, c1, r2, c2, code, out WindowFacts native))
            return native;
        return WindowFactsFallback(regions, r1, c1, r2, c2, code);
    }

    static Region[] WindowOverflowFallback(IReadOnlyList<Region> regions, int row1, int column1, int row2, int column2)
    {
        WindowRequire(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = WindowPaint(regions[i]);
            var overflow = new byte[mask.Length];
            if (!WindowMeasure(mask, regions[i].Width, regions[i].Height, row1, column1, row2, column2, 0,
                    out _, out int outside, out _, out _, overflow))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            if (outside > 0)
                kept.Add(SectorFromMask(regions[i].Width, regions[i].Height, overflow));
        }
        return kept.ToArray();
    }

    static Region[] WindowOverflowOf(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2)
    {
        WindowRequire(regions);
        WindowBox(row1, column1, row2, column2, out int r1, out int c1, out int r2, out int c2);
        if (NativeCore.TryRegionWindowOverflow(regions, r1, c1, r2, c2, out Region[] native))
            return native;
        return WindowOverflowFallback(regions, r1, c1, r2, c2);
    }

    static double[] WindowDoubles(int[] values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = values[i];
        return result;
    }

    static Region[] WindowSelect(IReadOnlyList<Region> regions, WindowFacts facts, int mode)
    {
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            bool keep = mode == 0 ? facts.Outside[i] == 0 : mode == 1 ? facts.Inside[i] == 0 : facts.Inside[i] > 0 && facts.Outside[i] > 0;
            if (keep)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>方框的邊算在裡面。只數有幾個像素落在閉區間矩形裡，不裁切物件。</summary>
    /// <remarks>方框裡有多少像素</remarks>
    /// <example>
    /// <code>Vizion.window_inside (Region, 20, 20, 39, 39, Area)</code>
    /// </example>
    /// <param name="regions">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>每個物件留在方框裡的像素，順序和輸入相同。</returns>
    public static double[] WindowInside(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowDoubles(WindowFactsOf(regions, row1, column1, row2, column2, "chessboard").Inside);

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>方框裡有多少像素</remarks>
    /// <example>
    /// <code>Vizion.window_inside (Region, 20, 20, 39, 39, Area)</code>
    /// </example>
    /// <param name="region">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>留在方框裡的像素。</returns>
    public static double[] WindowInside(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return WindowInside(new[] { region }, row1, column1, row2, column2);
    }

    /// <summary>方框的邊算在裡面。跑出去的像素才算外面。完全在裡面是 0。</summary>
    /// <remarks>方框外有多少像素</remarks>
    /// <example>
    /// <code>Vizion.window_outside (Region, 20, 20, 39, 39, Area)</code>
    /// </example>
    /// <param name="regions">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>每個物件跑出方框的像素，順序和輸入相同。</returns>
    public static double[] WindowOutside(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowDoubles(WindowFactsOf(regions, row1, column1, row2, column2, "chessboard").Outside);

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>方框外有多少像素</remarks>
    /// <example>
    /// <code>Vizion.window_outside (Region, 20, 20, 39, 39, Area)</code>
    /// </example>
    /// <param name="region">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>跑出方框的像素。</returns>
    public static double[] WindowOutside(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return WindowOutside(new[] { region }, row1, column1, row2, column2);
    }

    /// <summary>方框裡的像素除以物件自己的像素。1 是整個在裡面，0 是整個在外面。</summary>
    /// <remarks>有多少比例留在方框裡</remarks>
    /// <example>
    /// <code>Vizion.window_ratio (Region, 20, 20, 39, 39, Ratio)</code>
    /// </example>
    /// <param name="regions">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>每個物件留在方框裡的比例，順序和輸入相同。</returns>
    public static double[] WindowRatio(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowFactsOf(regions, row1, column1, row2, column2, "chessboard").Ratio;

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>有多少比例留在方框裡</remarks>
    /// <example>
    /// <code>Vizion.window_ratio (Region, 20, 20, 39, 39, Ratio)</code>
    /// </example>
    /// <param name="region">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>留在方框裡的比例。</returns>
    public static double[] WindowRatio(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return WindowRatio(new[] { region }, row1, column1, row2, column2);
    }

    /// <summary>跑出去的像素裡，離方框最遠的那段。chessboard 取列和行較遠的那個，city-block 把兩個相加。完全在裡面是 0。</summary>
    /// <remarks>跑出方框多遠</remarks>
    /// <example>
    /// <code>Vizion.window_depth (Region, 20, 20, 39, 39, 'chessboard', Depth)</code>
    /// </example>
    /// <param name="regions">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <param name="metric">chessboard 或 city-block。</param>
    /// <returns>每個物件跑出方框的最遠距離，順序和輸入相同。</returns>
    public static double[] WindowDepth(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2, string metric = "chessboard") =>
        WindowDoubles(WindowFactsOf(regions, row1, column1, row2, column2, metric).Depth);

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>跑出方框多遠</remarks>
    /// <example>
    /// <code>Vizion.window_depth (Region, 20, 20, 39, 39, 'chessboard', Depth)</code>
    /// </example>
    /// <param name="region">要量的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <param name="metric">chessboard 或 city-block。</param>
    /// <returns>跑出方框的最遠距離。</returns>
    public static double[] WindowDepth(Region region, double row1, double column1, double row2, double column2, string metric = "chessboard")
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return WindowDepth(new[] { region }, row1, column1, row2, column2, metric);
    }

    /// <summary>只留方框外面的像素。完全在裡面的物件不會留下。整個在外面的物件會整塊留下。</summary>
    /// <remarks>留下跑出方框的像素</remarks>
    /// <example>
    /// <code>Vizion.overflow_region (Region, Outside, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="regions">要裁外面的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>跑出方框的像素。完全在裡面的物件不留下。</returns>
    public static Region[] OverflowRegion(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowOverflowOf(regions, row1, column1, row2, column2);

    /// <summary>單一區域也可以留外面。</summary>
    /// <remarks>留下跑出方框的像素</remarks>
    /// <example>
    /// <code>Vizion.overflow_region (Region, Outside, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="region">要裁外面的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>跑出方框的像素。</returns>
    public static Region[] OverflowRegion(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return OverflowRegion(new[] { region }, row1, column1, row2, column2);
    }

    /// <summary>一個像素都沒有跑出去才留下原來的物件。方框的邊算在裡面。</summary>
    /// <remarks>留下整個在方框裡的物件</remarks>
    /// <example>
    /// <code>Vizion.select_inside (Region, Selected, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>整個在方框裡的原來物件，維持原來順序。</returns>
    public static Region[] SelectInside(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowSelect(regions, WindowFactsOf(regions, row1, column1, row2, column2, "chessboard"), 0);

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下整個在方框裡的物件</remarks>
    /// <example>
    /// <code>Vizion.select_inside (Region, Selected, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>整個在裡面時留下原來的物件。</returns>
    public static Region[] SelectInside(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectInside(new[] { region }, row1, column1, row2, column2);
    }

    /// <summary>一個像素都沒有在方框裡才留下原來的物件。</summary>
    /// <remarks>留下整個在方框外的物件</remarks>
    /// <example>
    /// <code>Vizion.select_outside (Region, Selected, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>整個在方框外的原來物件，維持原來順序。</returns>
    public static Region[] SelectOutside(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowSelect(regions, WindowFactsOf(regions, row1, column1, row2, column2, "chessboard"), 1);

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下整個在方框外的物件</remarks>
    /// <example>
    /// <code>Vizion.select_outside (Region, Selected, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>整個在外面時留下原來的物件。</returns>
    public static Region[] SelectOutside(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectOutside(new[] { region }, row1, column1, row2, column2);
    }

    /// <summary>一部分在裡面、一部分在外面才留下原來的物件，不是裁切後的形狀。</summary>
    /// <remarks>留下跨在方框邊上的物件</remarks>
    /// <example>
    /// <code>Vizion.select_crossing (Region, Selected, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>跨在方框邊上的原來物件，維持原來順序。</returns>
    public static Region[] SelectCrossing(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2) =>
        WindowSelect(regions, WindowFactsOf(regions, row1, column1, row2, column2, "chessboard"), 2);

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下跨在方框邊上的物件</remarks>
    /// <example>
    /// <code>Vizion.select_crossing (Region, Selected, 20, 20, 39, 39)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="row1">方框上，含。</param>
    /// <param name="column1">方框左，含。</param>
    /// <param name="row2">方框下，含。</param>
    /// <param name="column2">方框右，含。</param>
    /// <returns>跨在邊上時留下原來的物件。</returns>
    public static Region[] SelectCrossing(Region region, double row1, double column1, double row2, double column2)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectCrossing(new[] { region }, row1, column1, row2, column2);
    }
}
