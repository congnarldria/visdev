namespace Vizion;

public static partial class Operators
{
    internal sealed class SymmetryFacts
    {
        public double[] Score = Array.Empty<double>();
        public double[] Miss = Array.Empty<double>();
        public double[] Row = Array.Empty<double>();
        public double[] Column = Array.Empty<double>();
    }

    static int SymmetryAxis(string axis)
    {
        string kind = (axis ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "column" => 0,
            "row" => 1,
            "both" => 2,
            _ => throw new ArgumentException("Axis 只能是 column、row 或 both"),
        };
    }

    static double SymmetryLimit(double value, string name)
    {
        if (value < 0)
            throw new ArgumentException(name + " 不能是負的");
        return value;
    }

    static void SymmetryRequire(IReadOnlyList<Region> regions)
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

    static byte[] SymmetryMask(Region region)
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

    static bool SymmetryBox(byte[] mask, int width, int height, out int row1, out int col1, out int row2, out int col2, out int area)
    {
        row1 = height;
        col1 = width;
        row2 = -1;
        col2 = -1;
        area = 0;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] == 0)
                    continue;
                area++;
                if (row < row1)
                    row1 = row;
                if (col < col1)
                    col1 = col;
                if (row > row2)
                    row2 = row;
                if (col > col2)
                    col2 = col;
            }
        }
        return area > 0;
    }

    static void SymmetryMirror(int row, int col, int row1, int col1, int row2, int col2, int axis, out int mirrorRow, out int mirrorCol)
    {
        mirrorRow = axis == 1 || axis == 2 ? row1 + (row2 - row) : row;
        mirrorCol = axis == 0 || axis == 2 ? col1 + (col2 - col) : col;
    }

    static bool SymmetryMeasure(byte[] mask, int width, int height, int axis, out double score, out double miss, out double centerRow, out double centerCol)
    {
        score = 0;
        miss = 0;
        centerRow = 0;
        centerCol = 0;
        if (!SymmetryBox(mask, width, height, out int row1, out int col1, out int row2, out int col2, out int area))
            return false;
        int partner = 0;
        for (int row = row1; row <= row2; row++)
        {
            for (int col = col1; col <= col2; col++)
            {
                if (mask[row * width + col] == 0)
                    continue;
                SymmetryMirror(row, col, row1, col1, row2, col2, axis, out int mirrorRow, out int mirrorCol);
                if ((uint)mirrorRow < (uint)height && (uint)mirrorCol < (uint)width && mask[mirrorRow * width + mirrorCol] != 0)
                    partner++;
            }
        }
        score = (double)partner / (double)area;
        miss = area - partner;
        centerRow = (row1 + row2) * 0.5;
        centerCol = (col1 + col2) * 0.5;
        return true;
    }

    static byte[] SymmetryPieceMask(byte[] mask, int width, int height, int axis, int mode)
    {
        var piece = new byte[mask.Length];
        if (!SymmetryBox(mask, width, height, out int row1, out int col1, out int row2, out int col2, out _))
            return piece;
        for (int row = row1; row <= row2; row++)
        {
            for (int col = col1; col <= col2; col++)
            {
                if (mask[row * width + col] == 0)
                    continue;
                SymmetryMirror(row, col, row1, col1, row2, col2, axis, out int mirrorRow, out int mirrorCol);
                bool inside = (uint)mirrorRow < (uint)height && (uint)mirrorCol < (uint)width;
                bool matched = inside && mask[mirrorRow * width + mirrorCol] != 0;
                if (mode == 0 && !matched)
                    piece[row * width + col] = 255;
                else if (mode == 1 && matched)
                    piece[row * width + col] = 255;
                else if (mode == 2 && inside)
                    piece[mirrorRow * width + mirrorCol] = 255;
            }
        }
        return piece;
    }

    static int SymmetryArea(byte[] mask)
    {
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        return area;
    }

    static SymmetryFacts SymmetryFactsFallback(IReadOnlyList<Region> regions, int axis)
    {
        SymmetryRequire(regions);
        int objects = regions.Count;
        var facts = new SymmetryFacts
        {
            Score = new double[objects],
            Miss = new double[objects],
            Row = new double[objects],
            Column = new double[objects],
        };
        for (int i = 0; i < objects; i++)
        {
            byte[] mask = SymmetryMask(regions[i]);
            if (!SymmetryMeasure(mask, regions[i].Width, regions[i].Height, axis, out facts.Score[i], out facts.Miss[i], out facts.Row[i], out facts.Column[i]))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
        }
        return facts;
    }

    static SymmetryFacts SymmetryFactsOf(IReadOnlyList<Region> regions, int axis)
    {
        SymmetryRequire(regions);
        if (NativeCore.TryRegionSymmetryFacts(regions, axis, out SymmetryFacts native))
            return native;
        return SymmetryFactsFallback(regions, axis);
    }

    static Region[] SymmetryPieceFallback(IReadOnlyList<Region> regions, int axis, int mode)
    {
        SymmetryRequire(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = SymmetryMask(regions[i]);
            if (!SymmetryBox(mask, regions[i].Width, regions[i].Height, out _, out _, out _, out _, out _))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            Region piece = SectorFromMask(regions[i].Width, regions[i].Height, SymmetryPieceMask(mask, regions[i].Width, regions[i].Height, axis, mode));
            if (SymmetryArea(SymmetryMask(piece)) > 0)
                kept.Add(piece);
        }
        return kept.ToArray();
    }

    static Region[] SymmetryPieceOf(IReadOnlyList<Region> regions, int axis, int mode)
    {
        SymmetryRequire(regions);
        if (NativeCore.TryRegionSymmetryPiece(regions, axis, mode, out Region[] native))
            return native;
        return SymmetryPieceFallback(regions, axis, mode);
    }

    static Region[] SymmetrySelect(IReadOnlyList<Region> regions, int axis, double limit, bool keepHigh)
    {
        SymmetryFacts facts = SymmetryFactsOf(regions, axis);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            bool take = keepHigh ? facts.Score[i] + 1e-9 >= limit : facts.Score[i] <= limit + 1e-9;
            if (take)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>以物件外框的中心翻面，看有多少像素翻過去還落在自己身上。1 是完全對稱。column 左右對調，row 上下對調，both 轉 180 度。中心用外框，不是像素平均。</summary>
    /// <remarks>對不對稱</remarks>
    /// <example>
    /// <code>Vizion.symmetry_score (Region, 'column', Score)</code>
    /// </example>
    /// <param name="regions">要量對稱的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>每個物件的對稱分數，順序和輸入相同。</returns>
    public static double[] SymmetryScore(IReadOnlyList<Region> regions, string axis) => SymmetryFactsOf(regions, SymmetryAxis(axis)).Score;

    /// <summary>單一區域也可以量。</summary>
    /// <remarks>對不對稱</remarks>
    /// <example>
    /// <code>Vizion.symmetry_score (Region, 'column', Score)</code>
    /// </example>
    /// <param name="region">要量對稱的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>對稱分數。</returns>
    public static double[] SymmetryScore(Region region, string axis)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SymmetryScore(new[] { region }, axis);
    }

    /// <summary>這些像素的對面沒有東西。個數是面積減去翻過去還在自己身上的像素。0 是完全對稱。</summary>
    /// <remarks>有幾個像素對不上</remarks>
    /// <example>
    /// <code>Vizion.symmetry_miss (Region, 'column', Count)</code>
    /// </example>
    /// <param name="regions">要數對不上像素的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>每個物件對不上的像素數，順序和輸入相同。</returns>
    public static double[] SymmetryMiss(IReadOnlyList<Region> regions, string axis) => SymmetryFactsOf(regions, SymmetryAxis(axis)).Miss;

    /// <summary>單一區域也可以數。</summary>
    /// <remarks>有幾個像素對不上</remarks>
    /// <example>
    /// <code>Vizion.symmetry_miss (Region, 'column', Count)</code>
    /// </example>
    /// <param name="region">要數對不上像素的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>對不上的像素數。</returns>
    public static double[] SymmetryMiss(Region region, string axis)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SymmetryMiss(new[] { region }, axis);
    }

    /// <summary>以外框中心翻面，留下對面沒有前景的像素。完全對稱的物件不會留下。</summary>
    /// <remarks>留下對不上的像素</remarks>
    /// <example>
    /// <code>Vizion.asymmetry_region (Region, Asymmetry, 'column')</code>
    /// </example>
    /// <param name="regions">要取出對不上像素的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>還有對不上像素的物件，完全對稱的不留下。</returns>
    public static Region[] AsymmetryRegion(IReadOnlyList<Region> regions, string axis) => SymmetryPieceOf(regions, SymmetryAxis(axis), 0);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下對不上的像素</remarks>
    /// <example>
    /// <code>Vizion.asymmetry_region (Region, Asymmetry, 'column')</code>
    /// </example>
    /// <param name="region">要取出對不上像素的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>對不上的像素；完全對稱時是空陣列。</returns>
    public static Region[] AsymmetryRegion(Region region, string axis)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return AsymmetryRegion(new[] { region }, axis);
    }

    /// <summary>以外框中心翻面，留下對面仍是前景的像素。完全對稱時就是整個物件，和 asymmetry_region 加起來是原來的物件。</summary>
    /// <remarks>留下翻過去還對得上的像素</remarks>
    /// <example>
    /// <code>Vizion.symmetry_core (Region, Core, 'column')</code>
    /// </example>
    /// <param name="regions">要取出對得上像素的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>還有對得上像素的物件。</returns>
    public static Region[] SymmetryCore(IReadOnlyList<Region> regions, string axis) => SymmetryPieceOf(regions, SymmetryAxis(axis), 1);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下翻過去還對得上的像素</remarks>
    /// <example>
    /// <code>Vizion.symmetry_core (Region, Core, 'column')</code>
    /// </example>
    /// <param name="region">要取出對得上像素的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>翻過去還對得上的像素。</returns>
    public static Region[] SymmetryCore(Region region, string axis)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SymmetryCore(new[] { region }, axis);
    }

    /// <summary>以這個物件自己的外框中心翻面，不是整張圖。翻出影像的部分會被切掉。</summary>
    /// <remarks>以物件自己的中心翻面</remarks>
    /// <example>
    /// <code>Vizion.reflect_region (Region, Reflected, 'column')</code>
    /// </example>
    /// <param name="regions">要翻面的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>每個物件翻面後仍在影像裡的像素。</returns>
    public static Region[] ReflectRegion(IReadOnlyList<Region> regions, string axis) => SymmetryPieceOf(regions, SymmetryAxis(axis), 2);

    /// <summary>單一區域也可以翻。</summary>
    /// <remarks>以物件自己的中心翻面</remarks>
    /// <example>
    /// <code>Vizion.reflect_region (Region, Reflected, 'column')</code>
    /// </example>
    /// <param name="region">要翻面的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <returns>翻面後的物件。</returns>
    public static Region[] ReflectRegion(Region region, string axis)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ReflectRegion(new[] { region }, axis);
    }

    /// <summary>中心是外框兩邊的平均，不是像素平均。缺一角但外框的角還在時，這個中心不會移動。</summary>
    /// <remarks>對稱用的中心在哪</remarks>
    /// <example>
    /// <code>Vizion.symmetry_center (Region, Row, Column)</code>
    /// </example>
    /// <param name="regions">要找外框中心的物件。</param>
    /// <param name="rows">每個物件的外框中心列。</param>
    /// <param name="columns">每個物件的外框中心行。</param>
    public static void SymmetryCenter(IReadOnlyList<Region> regions, out double[] rows, out double[] columns)
    {
        SymmetryFacts facts = SymmetryFactsOf(regions, 2);
        rows = facts.Row;
        columns = facts.Column;
    }

    /// <summary>單一區域也可以找中心。</summary>
    /// <remarks>對稱用的中心在哪</remarks>
    /// <example>
    /// <code>Vizion.symmetry_center (Region, Row, Column)</code>
    /// </example>
    /// <param name="region">要找外框中心的物件。</param>
    /// <param name="row">外框中心列。</param>
    /// <param name="column">外框中心行。</param>
    public static void SymmetryCenter(Region region, out double row, out double column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        SymmetryCenter(new[] { region }, out double[] rows, out double[] columns);
        row = rows[0];
        column = columns[0];
    }

    /// <summary>1 是完全對稱。分數加上 1e-9 仍大於等於 MinScore 才留下原來的物件。0.95 表示至少有 95% 的像素翻過去還在。</summary>
    /// <remarks>留下夠對稱的物件</remarks>
    /// <example>
    /// <code>Vizion.select_symmetric (Region, Selected, 'column', 0.95)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <param name="minScore">至少要有多對稱，不能是負的。</param>
    /// <returns>夠對稱的原來物件，維持原來順序。</returns>
    public static Region[] SelectSymmetric(IReadOnlyList<Region> regions, string axis, double minScore)
        => SymmetrySelect(regions, SymmetryAxis(axis), SymmetryLimit(minScore, "MinScore"), true);

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下夠對稱的物件</remarks>
    /// <example>
    /// <code>Vizion.select_symmetric (Region, Selected, 'column', 0.95)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <param name="minScore">至少要有多對稱，不能是負的。</param>
    /// <returns>夠對稱時留下原來的物件。</returns>
    public static Region[] SelectSymmetric(Region region, string axis, double minScore)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectSymmetric(new[] { region }, axis, minScore);
    }

    /// <summary>分數小於等於 MaxScore 加上 1e-9 才留下原來的物件。0.95 表示還不到 95% 就算不對稱。</summary>
    /// <remarks>留下不夠對稱的物件</remarks>
    /// <example>
    /// <code>Vizion.select_asymmetric (Region, Selected, 'column', 0.95)</code>
    /// </example>
    /// <param name="regions">要篩的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <param name="maxScore">對稱分數不能超過，不能是負的。</param>
    /// <returns>不夠對稱的原來物件，維持原來順序。</returns>
    public static Region[] SelectAsymmetric(IReadOnlyList<Region> regions, string axis, double maxScore)
        => SymmetrySelect(regions, SymmetryAxis(axis), SymmetryLimit(maxScore, "MaxScore"), false);

    /// <summary>單一區域也可以篩。</summary>
    /// <remarks>留下不夠對稱的物件</remarks>
    /// <example>
    /// <code>Vizion.select_asymmetric (Region, Selected, 'column', 0.95)</code>
    /// </example>
    /// <param name="region">要篩的物件。</param>
    /// <param name="axis">column 左右，row 上下，both 轉 180 度。</param>
    /// <param name="maxScore">對稱分數不能超過，不能是負的。</param>
    /// <returns>不夠對稱時留下原來的物件。</returns>
    public static Region[] SelectAsymmetric(Region region, string axis, double maxScore)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectAsymmetric(new[] { region }, axis, maxScore);
    }
}
