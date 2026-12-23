namespace Vizion;

public static partial class Operators
{
    internal sealed class HoleFacts
    {
        public int[] Count = Array.Empty<int>();
        public double[] Ratio = Array.Empty<double>();
    }

    static void HoleRequire(IReadOnlyList<Region> regions)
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

    static byte[] HolePaint(Region region)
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

    static int HoleArea(byte[] mask)
    {
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        return area;
    }

    static void HoleFlood(byte[] foreground, byte[] outside, int width, int height)
    {
        Array.Clear(outside);
        var stack = new Stack<int>();
        void Push(int row, int column)
        {
            if ((uint)row >= (uint)height || (uint)column >= (uint)width)
                return;
            int index = row * width + column;
            if (outside[index] != 0 || foreground[index] != 0)
                return;
            outside[index] = 1;
            stack.Push(index);
        }
        for (int column = 0; column < width; column++)
        {
            Push(0, column);
            Push(height - 1, column);
        }
        for (int row = 0; row < height; row++)
        {
            Push(row, 0);
            Push(row, width - 1);
        }
        while (stack.Count > 0)
        {
            int index = stack.Pop();
            int row = index / width;
            int column = index - row * width;
            Push(row - 1, column);
            Push(row + 1, column);
            Push(row, column - 1);
            Push(row, column + 1);
        }
    }

    static Region[] HolePieces(Region region, out int holeArea, out int solid)
    {
        byte[] mask = HolePaint(region);
        solid = HoleArea(mask);
        holeArea = 0;
        if (solid < 1)
            throw new ArgumentException("物件是空的");
        var outside = new byte[mask.Length];
        HoleFlood(mask, outside, region.Width, region.Height);
        var holes = new byte[mask.Length];
        for (int i = 0; i < holes.Length; i++)
            holes[i] = mask[i] == 0 && outside[i] == 0 ? (byte)255 : (byte)0;
        holeArea = HoleArea(holes);
        if (holeArea < 1)
            return Array.Empty<Region>();
        return Connection(SectorFromMask(region.Width, region.Height, holes), 1);
    }

    static HoleFacts HoleFactsFallback(IReadOnlyList<Region> regions)
    {
        HoleRequire(regions);
        var facts = new HoleFacts
        {
            Count = new int[regions.Count],
            Ratio = new double[regions.Count],
        };
        for (int i = 0; i < regions.Count; i++)
        {
            try
            {
                Region[] holes = HolePieces(regions[i], out int holeArea, out int solid);
                facts.Count[i] = holes.Length;
                facts.Ratio[i] = solid + holeArea == 0 ? 0.0 : (double)holeArea / (double)(solid + holeArea);
            }
            catch (ArgumentException)
            {
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            }
        }
        return facts;
    }

    static HoleFacts HoleFactsOf(IReadOnlyList<Region> regions)
    {
        HoleRequire(regions);
        if (NativeCore.TryRegionHoleFacts(regions, out HoleFacts native))
            return native;
        return HoleFactsFallback(regions);
    }

    static Region[] HoleRegionFallback(IReadOnlyList<Region> regions)
    {
        HoleRequire(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            try
            {
                kept.AddRange(HolePieces(regions[i], out _, out _));
            }
            catch (ArgumentException)
            {
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            }
        }
        return kept.ToArray();
    }

    static Region[] LargestHoleFallback(IReadOnlyList<Region> regions)
    {
        HoleRequire(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region[] holes;
            try
            {
                holes = HolePieces(regions[i], out _, out _);
            }
            catch (ArgumentException)
            {
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            }
            if (holes.Length == 0)
                continue;
            Region best = holes[0];
            int bestArea = best.Area;
            for (int h = 1; h < holes.Length; h++)
            {
                int area = holes[h].Area;
                if (area > bestArea)
                {
                    best = holes[h];
                    bestArea = area;
                }
            }
            kept.Add(best);
        }
        return kept.ToArray();
    }

    static Region[] FillObjectFallback(IReadOnlyList<Region> regions)
    {
        HoleRequire(regions);
        var kept = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region[] holes;
            try
            {
                holes = HolePieces(regions[i], out _, out _);
            }
            catch (ArgumentException)
            {
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            }
            byte[] filled = HolePaint(regions[i]);
            foreach (Region hole in holes)
            {
                byte[] piece = HolePaint(hole);
                for (int p = 0; p < filled.Length; p++)
                {
                    if (piece[p] != 0)
                        filled[p] = 255;
                }
            }
            kept[i] = SectorFromMask(regions[i].Width, regions[i].Height, filled);
        }
        return kept;
    }

    static Region[] HolePieceOf(IReadOnlyList<Region> regions, int mode)
    {
        HoleRequire(regions);
        if (NativeCore.TryRegionHolePiece(regions, mode, out Region[] native))
            return native;
        return mode switch
        {
            0 => HoleRegionFallback(regions),
            1 => LargestHoleFallback(regions),
            _ => FillObjectFallback(regions),
        };
    }

    static int HoleNeed(double count)
    {
        if (double.IsNaN(count) || double.IsInfinity(count))
            throw new ArgumentException("MinCount 必須是數字");
        if (count < 0)
            throw new ArgumentException("MinCount 不能是負的");
        if (count > int.MaxValue - 1)
            throw new ArgumentException("MinCount 超出範圍");
        return (int)Math.Round(count, MidpointRounding.ToEven);
    }

    static double HoleLimit(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException("MinRatio 必須是數字");
        if (value < 0)
            throw new ArgumentException("MinRatio 不能是負的");
        return value;
    }

    static double[] HoleDoubles(int[] values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = values[i];
        return result;
    }

    /// <summary>洞是被這個物件完全包住的空白。缺口連到外面或影像邊緣都不算。斜角碰到的兩塊空白算同一個洞。沒有洞是 0。</summary>
    /// <remarks>數每個物件有幾個洞</remarks>
    /// <example>
    /// <code>Vizion.hole_count (Region, Count)</code>
    /// </example>
    /// <param name="regions">要數洞的物件。</param>
    /// <returns>每個物件有幾個洞，順序和輸入相同。</returns>
    public static double[] HoleCount(IReadOnlyList<Region> regions) => HoleDoubles(HoleFactsOf(regions).Count);

    /// <summary>單一區域也可以數。</summary>
    /// <remarks>數每個物件有幾個洞</remarks>
    /// <example>
    /// <code>Vizion.hole_count (Region, Count)</code>
    /// </example>
    /// <param name="region">要數洞的物件。</param>
    /// <returns>洞的個數。</returns>
    public static double[] HoleCount(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return HoleCount(new[] { region });
    }

    /// <summary>洞的像素除以補滿之後的像素。0 是實心。缺口連到外面不算在裡面。</summary>
    /// <remarks>洞占整個物件多少</remarks>
    /// <example>
    /// <code>Vizion.hole_ratio (Region, Ratio)</code>
    /// </example>
    /// <param name="regions">要量洞比例的物件。</param>
    /// <returns>每個物件的洞比例，順序和輸入相同。</returns>
    public static double[] HoleRatio(IReadOnlyList<Region> regions) => HoleFactsOf(regions).Ratio;

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>洞占整個物件多少</remarks>
    /// <example>
    /// <code>Vizion.hole_ratio (Region, Ratio)</code>
    /// </example>
    /// <param name="region">要量洞比例的物件。</param>
    /// <returns>洞占補滿後的比例。</returns>
    public static double[] HoleRatio(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return HoleRatio(new[] { region });
    }

    /// <summary>每個洞自己一個物件。順序是原來的物件順序，同一個物件裡依掃描先遇到的洞先出來。沒有洞的物件不會留下。</summary>
    /// <remarks>把每個洞拆開</remarks>
    /// <example>
    /// <code>Vizion.hole_region (Region, Holes)</code>
    /// </example>
    /// <param name="regions">要拆洞的物件。</param>
    /// <returns>拆開後的洞。</returns>
    public static Region[] HoleRegion(IReadOnlyList<Region> regions) => HolePieceOf(regions, 0);

    /// <summary>單一區域也可以拆。</summary>
    /// <remarks>把每個洞拆開</remarks>
    /// <example>
    /// <code>Vizion.hole_region (Region, Holes)</code>
    /// </example>
    /// <param name="region">要拆洞的物件。</param>
    /// <returns>拆開後的洞。</returns>
    public static Region[] HoleRegion(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return HoleRegion(new[] { region });
    }

    /// <summary>一個物件留一個洞。一樣大時留掃描先遇到的那個，也就是較上面、再來較左邊的。沒有洞的物件不會留下。</summary>
    /// <remarks>留下每個物件最大的洞</remarks>
    /// <example>
    /// <code>Vizion.largest_hole (Region, Hole)</code>
    /// </example>
    /// <param name="regions">要取最大洞的物件。</param>
    /// <returns>每個有洞物件的最大洞。</returns>
    public static Region[] LargestHole(IReadOnlyList<Region> regions) => HolePieceOf(regions, 1);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下每個物件最大的洞</remarks>
    /// <example>
    /// <code>Vizion.largest_hole (Region, Hole)</code>
    /// </example>
    /// <param name="region">要取最大洞的物件。</param>
    /// <returns>最大的洞；沒有洞時是空陣列。</returns>
    public static Region[] LargestHole(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return LargestHole(new[] { region });
    }

    /// <summary>只補被完全包住的洞，物件數不變。缺口連到外面不會被補上。</summary>
    /// <remarks>每個物件自己補洞</remarks>
    /// <example>
    /// <code>Vizion.fill_object (Region, Filled)</code>
    /// </example>
    /// <param name="regions">要補洞的物件。</param>
    /// <returns>各自補好洞的物件，順序和輸入相同。</returns>
    public static Region[] FillObject(IReadOnlyList<Region> regions) => HolePieceOf(regions, 2);

    /// <summary>單一區域也可以補。</summary>
    /// <remarks>每個物件自己補洞</remarks>
    /// <example>
    /// <code>Vizion.fill_object (Region, Filled)</code>
    /// </example>
    /// <param name="region">要補洞的物件。</param>
    /// <returns>補好洞的物件。</returns>
    public static Region[] FillObject(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return FillObject(new[] { region });
    }

    /// <summary>洞的個數達到 MinCount 才留下原來的物件。MinCount 先依 Python round 取偶數。1 表示至少要有一個洞。</summary>
    /// <remarks>留下洞夠多的物件</remarks>
    /// <example>
    /// <code>Vizion.select_holed (Region, Selected, 1)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="minCount">至少幾個洞，不能是負的。</param>
    /// <returns>洞夠多的原來物件，維持原來順序。</returns>
    public static Region[] SelectHoled(IReadOnlyList<Region> regions, double minCount)
    {
        int need = HoleNeed(minCount);
        HoleFacts facts = HoleFactsOf(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (facts.Count[i] >= need)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下洞夠多的物件</remarks>
    /// <example>
    /// <code>Vizion.select_holed (Region, Selected, 1)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="minCount">至少幾個洞，不能是負的。</param>
    /// <returns>洞夠多時留下原來的物件。</returns>
    public static Region[] SelectHoled(Region region, double minCount)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectHoled(new[] { region }, minCount);
    }

    /// <summary>一個洞都沒有才留下，包含缺口連到外面的物件。留下的是原來的物件。</summary>
    /// <remarks>留下沒有洞的物件</remarks>
    /// <example>
    /// <code>Vizion.select_solid (Region, Selected)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <returns>沒有洞的原來物件，維持原來順序。</returns>
    public static Region[] SelectSolid(IReadOnlyList<Region> regions)
    {
        HoleFacts facts = HoleFactsOf(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (facts.Count[i] == 0)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下沒有洞的物件</remarks>
    /// <example>
    /// <code>Vizion.select_solid (Region, Selected)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <returns>沒有洞時留下原來的物件。</returns>
    public static Region[] SelectSolid(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectSolid(new[] { region });
    }

    /// <summary>hole_ratio 加上 1e-9 仍大於等於 MinRatio 才留下原來的物件。0.1 表示洞至少占補滿後的一成。</summary>
    /// <remarks>留下洞占得夠多的物件</remarks>
    /// <example>
    /// <code>Vizion.select_hole_ratio (Region, Selected, 0.1)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="minRatio">洞至少占多少，不能是負的。</param>
    /// <returns>夠空的原來物件，維持原來順序。</returns>
    public static Region[] SelectHoleRatio(IReadOnlyList<Region> regions, double minRatio)
    {
        double limit = HoleLimit(minRatio);
        HoleFacts facts = HoleFactsOf(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (facts.Ratio[i] + 1e-9 >= limit)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下洞占得夠多的物件</remarks>
    /// <example>
    /// <code>Vizion.select_hole_ratio (Region, Selected, 0.1)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="minRatio">洞至少占多少，不能是負的。</param>
    /// <returns>夠空時留下原來的物件。</returns>
    public static Region[] SelectHoleRatio(Region region, double minRatio)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectHoleRatio(new[] { region }, minRatio);
    }
}
