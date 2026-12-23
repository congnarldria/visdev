namespace Vizion;

public static partial class Operators
{
    readonly struct BorderFacts
    {
        public BorderFacts(int[] top, int[] bottom, int[] left, int[] right, int[] distance, int[] rows, int[] columns, int[] sides)
        {
            Top = top;
            Bottom = bottom;
            Left = left;
            Right = right;
            Distance = distance;
            Rows = rows;
            Columns = columns;
            Sides = sides;
        }

        public int[] Top { get; }
        public int[] Bottom { get; }
        public int[] Left { get; }
        public int[] Right { get; }
        public int[] Distance { get; }
        public int[] Rows { get; }
        public int[] Columns { get; }
        public int[] Sides { get; }
    }

    static readonly string[] BorderSideNames = { "top", "bottom", "left", "right" };

    static void BorderRequire(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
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

    static int BorderPixelGap(int row, int column, int width, int height)
    {
        int gap = row;
        int bottom = height - 1 - row;
        int left = column;
        int right = width - 1 - column;
        if (bottom < gap)
            gap = bottom;
        if (left < gap)
            gap = left;
        if (right < gap)
            gap = right;
        return gap;
    }

    static int BorderPixelSide(int row, int column, int width, int height)
    {
        int[] scores = { row, height - 1 - row, column, width - 1 - column };
        int side = 0;
        for (int i = 1; i < 4; i++)
        {
            if (scores[i] < scores[side])
                side = i;
        }
        return side;
    }

    static BorderFacts BorderFallback(IReadOnlyList<Region> regions)
    {
        int count = regions.Count;
        int width = regions[0].Width;
        int height = regions[0].Height;
        var top = new int[count];
        var bottom = new int[count];
        var left = new int[count];
        var right = new int[count];
        var distance = new int[count];
        var rows = new int[count];
        var columns = new int[count];
        var sides = new int[count];
        for (int i = 0; i < count; i++)
        {
            byte[] mask = SectorMask(regions[i]);
            int minRow = height;
            int maxRow = -1;
            int minCol = width;
            int maxCol = -1;
            for (int row = 0; row < height; row++)
            {
                for (int column = 0; column < width; column++)
                {
                    if (mask[row * width + column] == 0)
                        continue;
                    if (row < minRow)
                        minRow = row;
                    if (row > maxRow)
                        maxRow = row;
                    if (column < minCol)
                        minCol = column;
                    if (column > maxCol)
                        maxCol = column;
                }
            }
            top[i] = minRow;
            bottom[i] = height - 1 - maxRow;
            left[i] = minCol;
            right[i] = width - 1 - maxCol;
            int gap = top[i];
            if (bottom[i] < gap)
                gap = bottom[i];
            if (left[i] < gap)
                gap = left[i];
            if (right[i] < gap)
                gap = right[i];
            distance[i] = gap;
            rows[i] = -1;
            columns[i] = -1;
            sides[i] = -1;
            for (int row = 0; row < height && rows[i] < 0; row++)
            {
                for (int column = 0; column < width; column++)
                {
                    if (mask[row * width + column] == 0)
                        continue;
                    if (BorderPixelGap(row, column, width, height) != gap)
                        continue;
                    rows[i] = row;
                    columns[i] = column;
                    sides[i] = BorderPixelSide(row, column, width, height);
                    break;
                }
            }
        }
        return new BorderFacts(top, bottom, left, right, distance, rows, columns, sides);
    }

    static BorderFacts BorderCollect(IReadOnlyList<Region> regions)
    {
        BorderRequire(regions);
        if (NativeCore.TryRegionBorder(regions, out int[] top, out int[] bottom, out int[] left, out int[] right, out int[] distance, out int[] rows, out int[] columns, out int[] sides))
            return new BorderFacts(top, bottom, left, right, distance, rows, columns, sides);
        return BorderFallback(regions);
    }

    static Region[] BorderTake(IReadOnlyList<Region> regions, Func<int, bool> keep)
    {
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (keep(i))
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    static double[] BorderTuple(int[] values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = values[i];
        return result;
    }

    static int BorderMode(string mode)
    {
        string kind = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "touch" => 1,
            "inner" => 0,
            _ => throw new ArgumentException("Mode 只能是 touch 或 inner"),
        };
    }

    static int BorderSideSlot(string side)
    {
        string kind = (side ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "top" => 0,
            "bottom" => 1,
            "left" => 2,
            "right" => 3,
            _ => throw new ArgumentException("Side 只能是 top、bottom、left 或 right"),
        };
    }

    static double BorderNumber(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException(name + " 必須是數字");
        return value;
    }

    /// <summary>touch 留下碰到上、下、左或右邊緣的物件。inner 留下四邊都還有空隙的。維持原來的順序。</summary>
    /// <remarks>依有沒有碰到影像邊緣來篩選</remarks>
    /// <example>
    /// <code>Vizion.select_border (Region, Selected, 'inner')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="mode">touch 碰到邊緣，inner 完全在裡面。</param>
    /// <returns>篩選後的物件。</returns>
    public static Region[] SelectBorder(IReadOnlyList<Region> regions, string mode)
    {
        int touch = BorderMode(mode);
        BorderFacts facts = BorderCollect(regions);
        return BorderTake(regions, i => (facts.Distance[i] == 0) == (touch == 1));
    }

    /// <summary>單一區域也依有沒有碰到影像邊緣來篩選。</summary>
    /// <remarks>依有沒有碰到影像邊緣來篩選</remarks>
    /// <example>
    /// <code>Vizion.select_border (Region, Selected, 'inner')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="mode">touch 碰到邊緣，inner 完全在裡面。</param>
    /// <returns>篩選後的物件。</returns>
    public static Region[] SelectBorder(Region region, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectBorder(new[] { region }, mode);
    }

    /// <summary>一個物件可以同時碰到兩邊，例如左上角。碰到指定那一邊就留下。</summary>
    /// <remarks>留下碰到影像某一邊的物件</remarks>
    /// <example>
    /// <code>Vizion.select_border_side (Region, Selected, 'top')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="side">top、bottom、left 或 right。</param>
    /// <returns>碰到這一邊的物件。</returns>
    public static Region[] SelectBorderSide(IReadOnlyList<Region> regions, string side)
    {
        int slot = BorderSideSlot(side);
        BorderFacts facts = BorderCollect(regions);
        return BorderTake(regions, i => slot switch
        {
            0 => facts.Top[i] == 0,
            1 => facts.Bottom[i] == 0,
            2 => facts.Left[i] == 0,
            _ => facts.Right[i] == 0,
        });
    }

    /// <summary>單一區域也留下碰到影像某一邊的物件。</summary>
    /// <remarks>留下碰到影像某一邊的物件</remarks>
    /// <example>
    /// <code>Vizion.select_border_side (Region, Selected, 'top')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="side">top、bottom、left 或 right。</param>
    /// <returns>碰到這一邊的物件。</returns>
    public static Region[] SelectBorderSide(Region region, string side)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectBorderSide(new[] { region }, side);
    }

    /// <summary>距離小於 Margin 的會去掉。1 會去掉碰到邊緣的。0 會全部留下。比的是到最近那一邊的距離。</summary>
    /// <remarks>留下離影像邊緣夠遠的物件</remarks>
    /// <example>
    /// <code>Vizion.select_margin (Region, Selected, 1)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="margin">至少要離邊緣幾像素。</param>
    /// <returns>離邊緣夠遠的物件。</returns>
    public static Region[] SelectMargin(IReadOnlyList<Region> regions, double margin)
    {
        double limit = BorderNumber(margin, "Margin");
        if (limit < 0)
            throw new ArgumentException("Margin 不能是負的");
        BorderFacts facts = BorderCollect(regions);
        return BorderTake(regions, i => facts.Distance[i] + 1e-6 >= limit);
    }

    /// <summary>單一區域也留下離影像邊緣夠遠的物件。</summary>
    /// <remarks>留下離影像邊緣夠遠的物件</remarks>
    /// <example>
    /// <code>Vizion.select_margin (Region, Selected, 1)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="margin">至少要離邊緣幾像素。</param>
    /// <returns>離邊緣夠遠的物件。</returns>
    public static Region[] SelectMargin(Region region, double margin)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectMargin(new[] { region }, margin);
    }

    /// <summary>比的是到最近那一邊的距離。上下限寫反會自動對調。上下限都含在範圍裡。</summary>
    /// <remarks>留下離邊緣的距離落在範圍裡的物件</remarks>
    /// <example>
    /// <code>Vizion.select_border_range (Region, Selected, 1, 10)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="low">最小距離，含。</param>
    /// <param name="high">最大距離，含。</param>
    /// <returns>落在這個距離範圍的物件。</returns>
    public static Region[] SelectBorderRange(IReadOnlyList<Region> regions, double low, double high)
    {
        double start = BorderNumber(low, "Low");
        double stop = BorderNumber(high, "High");
        if (start > stop)
            (start, stop) = (stop, start);
        BorderFacts facts = BorderCollect(regions);
        return BorderTake(regions, i => start - 1e-6 <= facts.Distance[i] && facts.Distance[i] <= stop + 1e-6);
    }

    /// <summary>單一區域也留下離邊緣的距離落在範圍裡的物件。</summary>
    /// <remarks>留下離邊緣的距離落在範圍裡的物件</remarks>
    /// <example>
    /// <code>Vizion.select_border_range (Region, Selected, 1, 10)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="low">最小距離，含。</param>
    /// <param name="high">最大距離，含。</param>
    /// <returns>落在這個距離範圍的物件。</returns>
    public static Region[] SelectBorderRange(Region region, double low, double high)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectBorderRange(new[] { region }, low, high);
    }

    /// <summary>一樣遠時留原來排前面的那個。比的是到最近那一邊的距離。</summary>
    /// <remarks>留下離影像邊緣最遠的物件</remarks>
    /// <example>
    /// <code>Vizion.farthest_border (Region, Selected)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>離邊緣最遠的物件。</returns>
    public static Region[] FarthestBorder(IReadOnlyList<Region> regions)
    {
        BorderFacts facts = BorderCollect(regions);
        int best = 0;
        for (int i = 1; i < facts.Distance.Length; i++)
        {
            if (facts.Distance[i] > facts.Distance[best])
                best = i;
        }
        return new[] { regions[best] };
    }

    /// <summary>單一區域就是離邊緣最遠的那個。</summary>
    /// <remarks>留下離影像邊緣最遠的物件</remarks>
    /// <example>
    /// <code>Vizion.farthest_border (Region, Selected)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>離邊緣最遠的物件。</returns>
    public static Region[] FarthestBorder(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return FarthestBorder(new[] { region });
    }

    /// <summary>碰到邊緣是 0。一個結果也是 tuple。比的是到最近那一邊的距離。</summary>
    /// <remarks>每個物件離影像邊緣多遠</remarks>
    /// <example>
    /// <code>Vizion.border_distance (Region, Distance)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>每個物件到最近邊緣的距離。</returns>
    public static double[] BorderDistance(IReadOnlyList<Region> regions)
    {
        return BorderTuple(BorderCollect(regions).Distance);
    }

    /// <summary>單一區域也回傳只有一筆的邊緣距離。</summary>
    /// <remarks>每個物件離影像邊緣多遠</remarks>
    /// <example>
    /// <code>Vizion.border_distance (Region, Distance)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>到最近邊緣的距離。</returns>
    public static double[] BorderDistance(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return BorderDistance(new[] { region });
    }

    /// <summary>0 表示那一邊已經碰到。每個結果都是 tuple。</summary>
    /// <remarks>每個物件離影像四邊多遠</remarks>
    /// <example>
    /// <code>Vizion.border_gap (Region, Top, Bottom, Left, Right)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="top">離上邊。</param>
    /// <param name="bottom">離下邊。</param>
    /// <param name="left">離左邊。</param>
    /// <param name="right">離右邊。</param>
    public static void BorderGap(IReadOnlyList<Region> regions, out double[] top, out double[] bottom, out double[] left, out double[] right)
    {
        BorderFacts facts = BorderCollect(regions);
        top = BorderTuple(facts.Top);
        bottom = BorderTuple(facts.Bottom);
        left = BorderTuple(facts.Left);
        right = BorderTuple(facts.Right);
    }

    /// <summary>單一區域也回傳離影像四邊的距離。</summary>
    /// <remarks>每個物件離影像四邊多遠</remarks>
    /// <example>
    /// <code>Vizion.border_gap (Region, Top, Bottom, Left, Right)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="top">離上邊。</param>
    /// <param name="bottom">離下邊。</param>
    /// <param name="left">離左邊。</param>
    /// <param name="right">離右邊。</param>
    public static void BorderGap(Region region, out double[] top, out double[] bottom, out double[] left, out double[] right)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        BorderGap(new[] { region }, out top, out bottom, out left, out right);
    }

    /// <summary>一樣近時留列最小、再來行最小的點。同一個點離兩邊一樣近時，優先上、下、左、右。</summary>
    /// <remarks>每個物件最靠近影像邊緣的點</remarks>
    /// <example>
    /// <code>Vizion.border_point (Region, Row, Column, Side)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="rows">最近點的列。</param>
    /// <param name="columns">最近點的行。</param>
    /// <param name="sides">top、bottom、left 或 right。</param>
    public static void BorderPoint(IReadOnlyList<Region> regions, out double[] rows, out double[] columns, out string[] sides)
    {
        BorderFacts facts = BorderCollect(regions);
        rows = BorderTuple(facts.Rows);
        columns = BorderTuple(facts.Columns);
        sides = new string[facts.Sides.Length];
        for (int i = 0; i < facts.Sides.Length; i++)
            sides[i] = BorderSideNames[facts.Sides[i]];
    }

    /// <summary>單一區域也回傳最靠近影像邊緣的點。</summary>
    /// <remarks>每個物件最靠近影像邊緣的點</remarks>
    /// <example>
    /// <code>Vizion.border_point (Region, Row, Column, Side)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="rows">最近點的列。</param>
    /// <param name="columns">最近點的行。</param>
    /// <param name="sides">top、bottom、left 或 right。</param>
    public static void BorderPoint(Region region, out double[] rows, out double[] columns, out string[] sides)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        BorderPoint(new[] { region }, out rows, out columns, out sides);
    }
}
