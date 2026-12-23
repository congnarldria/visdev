namespace Vizion;

public static partial class Operators
{
    internal sealed class StripeFacts
    {
        public int[] RowRuns = Array.Empty<int>();
        public int[] ColRuns = Array.Empty<int>();
        public int[] LongestRows = Array.Empty<int>();
        public int[] LongestCols = Array.Empty<int>();
        public int[] RowGaps = Array.Empty<int>();
        public int[] ColGaps = Array.Empty<int>();
    }

    static int StripeAxis(string direction)
    {
        string kind = (direction ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "row" => 0,
            "column" => 1,
            _ => throw new ArgumentException("Direction 只能是 row 或 column"),
        };
    }

    static int StripeCount(double count)
    {
        if (double.IsNaN(count) || double.IsInfinity(count))
            throw new ArgumentException("Count 必須是數字");
        if (count > int.MaxValue - 1 || count < int.MinValue + 1)
            throw new ArgumentException("Count 超出範圍");
        int need = (int)Math.Round(count, MidpointRounding.ToEven);
        if (need < 1)
            throw new ArgumentException("Count 至少要 1");
        return need;
    }

    static void StripeRequire(IReadOnlyList<Region> regions)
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

    static void StripeMark(Region region, byte[] rowOn, byte[] colOn)
    {
        Array.Clear(rowOn);
        Array.Clear(colOn);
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
            rowOn[row] = 1;
            for (int step = 0; step < length; step++)
                colOn[start + step] = 1;
        }
    }

    static int StripeRuns(byte[] occupied, out int longest, out int start, out int stop)
    {
        int index = 0;
        int count = 0;
        longest = 0;
        start = 0;
        stop = 0;
        while (index < occupied.Length)
        {
            while (index < occupied.Length && occupied[index] == 0)
                index++;
            if (index >= occupied.Length)
                break;
            int begin = index;
            while (index < occupied.Length && occupied[index] != 0)
                index++;
            int run = index - begin;
            count++;
            if (run > longest)
            {
                longest = run;
                start = begin;
                stop = index;
            }
        }
        return count;
    }

    static bool StripeAny(byte[] occupied)
    {
        for (int i = 0; i < occupied.Length; i++)
        {
            if (occupied[i] != 0)
                return true;
        }
        return false;
    }

    static StripeFacts StripeFactsFallback(IReadOnlyList<Region> regions)
    {
        StripeRequire(regions);
        int objects = regions.Count;
        var facts = new StripeFacts
        {
            RowRuns = new int[objects],
            ColRuns = new int[objects],
            LongestRows = new int[objects],
            LongestCols = new int[objects],
            RowGaps = new int[objects],
            ColGaps = new int[objects],
        };
        var rowOn = new byte[regions[0].Height];
        var colOn = new byte[regions[0].Width];
        for (int i = 0; i < objects; i++)
        {
            StripeMark(regions[i], rowOn, colOn);
            if (!StripeAny(rowOn))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            facts.RowRuns[i] = StripeRuns(rowOn, out facts.LongestRows[i], out _, out _);
            facts.ColRuns[i] = StripeRuns(colOn, out facts.LongestCols[i], out _, out _);
            facts.RowGaps[i] = Math.Max(0, facts.RowRuns[i] - 1);
            facts.ColGaps[i] = Math.Max(0, facts.ColRuns[i] - 1);
        }
        return facts;
    }

    static StripeFacts StripeFactsOf(IReadOnlyList<Region> regions)
    {
        StripeRequire(regions);
        if (NativeCore.TryRegionStripeFacts(regions, out StripeFacts native))
            return native;
        return StripeFactsFallback(regions);
    }

    static double[] StripeDoubles(int[] values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = values[i];
        return result;
    }

    static byte[] StripeMask(Region region)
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

    static Region[] StripeKeepFallback(IReadOnlyList<Region> regions, int direction)
    {
        StripeRequire(regions);
        var kept = new List<Region>();
        var rowOn = new byte[regions[0].Height];
        var colOn = new byte[regions[0].Width];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i];
            StripeMark(region, rowOn, colOn);
            if (!StripeAny(rowOn))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            int start;
            int stop;
            if (direction == 0)
                StripeRuns(rowOn, out _, out start, out stop);
            else
                StripeRuns(colOn, out _, out start, out stop);
            byte[] mask = StripeMask(region);
            var piece = new byte[mask.Length];
            if (direction == 0)
            {
                for (int row = start; row < stop; row++)
                    Buffer.BlockCopy(mask, row * region.Width, piece, row * region.Width, region.Width);
            }
            else
            {
                for (int row = 0; row < region.Height; row++)
                {
                    for (int col = start; col < stop; col++)
                        piece[row * region.Width + col] = mask[row * region.Width + col];
                }
            }
            Region stripe = SectorFromMask(region.Width, region.Height, piece);
            if (stripe.Area > 0)
                kept.Add(stripe);
        }
        return kept.ToArray();
    }

    /// <summary>同一列上只要有像素就算佔用。左右分開仍是同一條，中間空一列才斷開。連續佔用的列收成一條橫帶。</summary>
    /// <remarks>有幾條橫向的條帶</remarks>
    /// <example>
    /// <code>Vizion.row_runs (Region, Count)</code>
    /// </example>
    /// <param name="regions">要數橫條的物件。</param>
    /// <returns>每個物件有幾條橫帶，順序和輸入相同。</returns>
    public static double[] RowRuns(IReadOnlyList<Region> regions) => StripeDoubles(StripeFactsOf(regions).RowRuns);

    /// <summary>單一區域也可以數。</summary>
    /// <remarks>有幾條橫向的條帶</remarks>
    /// <example>
    /// <code>Vizion.row_runs (Region, Count)</code>
    /// </example>
    /// <param name="region">要數橫條的物件。</param>
    /// <returns>橫帶條數。</returns>
    public static double[] RowRuns(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return RowRuns(new[] { region });
    }

    /// <summary>同一行上只要有像素就算佔用。上下分開仍是同一條，中間空一行才斷開。連續佔用的行收成一條直帶。</summary>
    /// <remarks>有幾條直向的條帶</remarks>
    /// <example>
    /// <code>Vizion.col_runs (Region, Count)</code>
    /// </example>
    /// <param name="regions">要數直條的物件。</param>
    /// <returns>每個物件有幾條直帶，順序和輸入相同。</returns>
    public static double[] ColRuns(IReadOnlyList<Region> regions) => StripeDoubles(StripeFactsOf(regions).ColRuns);

    /// <summary>單一區域也可以數。</summary>
    /// <remarks>有幾條直向的條帶</remarks>
    /// <example>
    /// <code>Vizion.col_runs (Region, Count)</code>
    /// </example>
    /// <param name="region">要數直條的物件。</param>
    /// <returns>直帶條數。</returns>
    public static double[] ColRuns(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ColRuns(new[] { region });
    }

    /// <summary>最長橫帶的列數。一樣高時只回長度，不分辨是哪一條。</summary>
    /// <remarks>最長的橫條有多高</remarks>
    /// <example>
    /// <code>Vizion.longest_rows (Region, Length)</code>
    /// </example>
    /// <param name="regions">要量橫條的物件。</param>
    /// <returns>每個物件最長橫帶的列數。</returns>
    public static double[] LongestRows(IReadOnlyList<Region> regions) => StripeDoubles(StripeFactsOf(regions).LongestRows);

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>最長的橫條有多高</remarks>
    /// <example>
    /// <code>Vizion.longest_rows (Region, Length)</code>
    /// </example>
    /// <param name="region">要量橫條的物件。</param>
    /// <returns>最長橫帶的列數。</returns>
    public static double[] LongestRows(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return LongestRows(new[] { region });
    }

    /// <summary>最長直帶的行數。一樣寬時只回長度，不分辨是哪一條。</summary>
    /// <remarks>最長的直條有多寬</remarks>
    /// <example>
    /// <code>Vizion.longest_cols (Region, Length)</code>
    /// </example>
    /// <param name="regions">要量直條的物件。</param>
    /// <returns>每個物件最長直帶的行數。</returns>
    public static double[] LongestCols(IReadOnlyList<Region> regions) => StripeDoubles(StripeFactsOf(regions).LongestCols);

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>最長的直條有多寬</remarks>
    /// <example>
    /// <code>Vizion.longest_cols (Region, Length)</code>
    /// </example>
    /// <param name="region">要量直條的物件。</param>
    /// <returns>最長直帶的行數。</returns>
    public static double[] LongestCols(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return LongestCols(new[] { region });
    }

    /// <summary>空隙次數是橫帶條數減 1，不是空隙有幾列。貼著影像上下邊的空白不算空隙。</summary>
    /// <remarks>橫條中間空了幾次</remarks>
    /// <example>
    /// <code>Vizion.row_gaps (Region, Count)</code>
    /// </example>
    /// <param name="regions">要數橫向空隙的物件。</param>
    /// <returns>每個物件橫帶之間空了幾次。</returns>
    public static double[] RowGaps(IReadOnlyList<Region> regions) => StripeDoubles(StripeFactsOf(regions).RowGaps);

    /// <summary>單一區域也可以數。</summary>
    /// <remarks>橫條中間空了幾次</remarks>
    /// <example>
    /// <code>Vizion.row_gaps (Region, Count)</code>
    /// </example>
    /// <param name="region">要數橫向空隙的物件。</param>
    /// <returns>橫帶之間空了幾次。</returns>
    public static double[] RowGaps(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return RowGaps(new[] { region });
    }

    /// <summary>空隙次數是直帶條數減 1，不是空隙有幾行。貼著影像左右邊的空白不算空隙。</summary>
    /// <remarks>直條中間空了幾次</remarks>
    /// <example>
    /// <code>Vizion.col_gaps (Region, Count)</code>
    /// </example>
    /// <param name="regions">要數直向空隙的物件。</param>
    /// <returns>每個物件直帶之間空了幾次。</returns>
    public static double[] ColGaps(IReadOnlyList<Region> regions) => StripeDoubles(StripeFactsOf(regions).ColGaps);

    /// <summary>單一區域也可以數。</summary>
    /// <remarks>直條中間空了幾次</remarks>
    /// <example>
    /// <code>Vizion.col_gaps (Region, Count)</code>
    /// </example>
    /// <param name="region">要數直向空隙的物件。</param>
    /// <returns>直帶之間空了幾次。</returns>
    public static double[] ColGaps(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ColGaps(new[] { region });
    }

    /// <summary>row 看橫帶，column 看直帶。Count 先依 Python round 取整，至少要 1。只留下條數正好相等的原來物件。</summary>
    /// <remarks>留下正好有幾條的物件</remarks>
    /// <example>
    /// <code>Vizion.select_stripes (Region, Selected, 'row', 3)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="direction">row 或 column。</param>
    /// <param name="count">正好要有幾條。</param>
    /// <returns>條數正好符合的物件，維持原來順序。</returns>
    public static Region[] SelectStripes(IReadOnlyList<Region> regions, string direction, double count)
    {
        int axis = StripeAxis(direction);
        int need = StripeCount(count);
        StripeFacts facts = StripeFactsOf(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            int found = axis == 0 ? facts.RowRuns[i] : facts.ColRuns[i];
            if (found == need)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下正好有幾條的物件</remarks>
    /// <example>
    /// <code>Vizion.select_stripes (Region, Selected, 'row', 3)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="direction">row 或 column。</param>
    /// <param name="count">正好要有幾條。</param>
    /// <returns>條數正好符合的物件。</returns>
    public static Region[] SelectStripes(Region region, string direction, double count)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectStripes(new[] { region }, direction, count);
    }

    /// <summary>row 留下最高的橫帶，column 留下最寬的直帶。一樣長時留上面或左邊。留下原來的像素，中間空白不補。</summary>
    /// <remarks>留下最長的那一條</remarks>
    /// <example>
    /// <code>Vizion.stripe_region (Region, Stripe, 'row')</code>
    /// </example>
    /// <param name="regions">要取條帶的物件。</param>
    /// <param name="direction">row 或 column。</param>
    /// <returns>每個物件最長的那一條。</returns>
    public static Region[] StripeRegion(IReadOnlyList<Region> regions, string direction)
    {
        int axis = StripeAxis(direction);
        StripeRequire(regions);
        if (NativeCore.TryRegionStripeKeep(regions, axis, out Region[] native))
            return native;
        return StripeKeepFallback(regions, axis);
    }

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下最長的那一條</remarks>
    /// <example>
    /// <code>Vizion.stripe_region (Region, Stripe, 'row')</code>
    /// </example>
    /// <param name="region">要取條帶的物件。</param>
    /// <param name="direction">row 或 column。</param>
    /// <returns>最長的那一條。</returns>
    public static Region[] StripeRegion(Region region, string direction)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return StripeRegion(new[] { region }, direction);
    }
}
