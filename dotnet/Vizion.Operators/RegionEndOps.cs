namespace Vizion;

public static partial class Operators
{
    internal sealed class EndFacts
    {
        public double[] TopRow = Array.Empty<double>();
        public double[] TopColumn = Array.Empty<double>();
        public double[] BottomRow = Array.Empty<double>();
        public double[] BottomColumn = Array.Empty<double>();
        public double[] LeftRow = Array.Empty<double>();
        public double[] LeftColumn = Array.Empty<double>();
        public double[] RightRow = Array.Empty<double>();
        public double[] RightColumn = Array.Empty<double>();
    }

    static void EndRequire(IReadOnlyList<Region> regions)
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

    static byte[] EndMask(Region region)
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

    static bool EndBox(byte[] mask, int width, int height, out int row1, out int col1, out int row2, out int col2)
    {
        row1 = height;
        col1 = width;
        row2 = -1;
        col2 = -1;
        int area = 0;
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

    static bool EndMeasure(byte[] mask, int width, int height, EndFacts facts, int index)
    {
        if (!EndBox(mask, width, height, out int row1, out int col1, out int row2, out int col2))
            return false;
        bool topFound = false;
        bool bottomFound = false;
        bool leftFound = false;
        bool rightFound = false;
        for (int col = col1; col <= col2; col++)
        {
            if (!topFound && mask[row1 * width + col] != 0)
            {
                facts.TopRow[index] = row1;
                facts.TopColumn[index] = col;
                topFound = true;
            }
            if (!bottomFound && mask[row2 * width + col] != 0)
            {
                facts.BottomRow[index] = row2;
                facts.BottomColumn[index] = col;
                bottomFound = true;
            }
        }
        for (int row = row1; row <= row2; row++)
        {
            if (!leftFound && mask[row * width + col1] != 0)
            {
                facts.LeftRow[index] = row;
                facts.LeftColumn[index] = col1;
                leftFound = true;
            }
            if (!rightFound && mask[row * width + col2] != 0)
            {
                facts.RightRow[index] = row;
                facts.RightColumn[index] = col2;
                rightFound = true;
            }
        }
        return topFound && bottomFound && leftFound && rightFound;
    }

    static byte[] EndEdgeMask(byte[] mask, int width, int height, int side)
    {
        var edge = new byte[mask.Length];
        if (!EndBox(mask, width, height, out int row1, out int col1, out int row2, out int col2))
            return edge;
        if (side == 0 || side == 1)
        {
            int line = side == 0 ? row1 : row2;
            for (int col = col1; col <= col2; col++)
            {
                if (mask[line * width + col] != 0)
                    edge[line * width + col] = 255;
            }
        }
        else
        {
            int line = side == 2 ? col1 : col2;
            for (int row = row1; row <= row2; row++)
            {
                if (mask[row * width + line] != 0)
                    edge[row * width + line] = 255;
            }
        }
        return edge;
    }

    static EndFacts EndFactsFallback(IReadOnlyList<Region> regions)
    {
        EndRequire(regions);
        int objects = regions.Count;
        var facts = new EndFacts
        {
            TopRow = new double[objects],
            TopColumn = new double[objects],
            BottomRow = new double[objects],
            BottomColumn = new double[objects],
            LeftRow = new double[objects],
            LeftColumn = new double[objects],
            RightRow = new double[objects],
            RightColumn = new double[objects],
        };
        for (int i = 0; i < objects; i++)
        {
            byte[] mask = EndMask(regions[i]);
            if (!EndMeasure(mask, regions[i].Width, regions[i].Height, facts, i))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
        }
        return facts;
    }

    static EndFacts EndFactsOf(IReadOnlyList<Region> regions)
    {
        EndRequire(regions);
        if (NativeCore.TryRegionEndFacts(regions, out EndFacts native))
            return native;
        return EndFactsFallback(regions);
    }

    static Region[] EndEdgeFallback(IReadOnlyList<Region> regions, int side)
    {
        EndRequire(regions);
        var kept = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = EndMask(regions[i]);
            if (!EndBox(mask, regions[i].Width, regions[i].Height, out _, out _, out _, out _))
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            kept[i] = SectorFromMask(regions[i].Width, regions[i].Height, EndEdgeMask(mask, regions[i].Width, regions[i].Height, side));
        }
        return kept;
    }

    static Region[] EndEdgeOf(IReadOnlyList<Region> regions, int side)
    {
        EndRequire(regions);
        if (NativeCore.TryRegionEndEdge(regions, side, out Region[] native))
            return native;
        return EndEdgeFallback(regions, side);
    }

    /// <summary>列最小的像素。同一列有很多點時，留最左邊的。外框的左上角不一定有像素，這裡給的是真的有像素的點。</summary>
    /// <remarks>最上的那一點</remarks>
    /// <example>
    /// <code>Vizion.top_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="regions">要找最上點的物件。</param>
    /// <param name="rows">每個物件最上點的列。</param>
    /// <param name="columns">每個物件最上點的行。</param>
    public static void TopPoint(IReadOnlyList<Region> regions, out double[] rows, out double[] columns)
    {
        EndFacts facts = EndFactsOf(regions);
        rows = facts.TopRow;
        columns = facts.TopColumn;
    }

    /// <summary>單一區域也可以找。</summary>
    /// <remarks>最上的那一點</remarks>
    /// <example>
    /// <code>Vizion.top_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="region">要找最上點的物件。</param>
    /// <param name="row">最上點的列。</param>
    /// <param name="column">最上點的行。</param>
    public static void TopPoint(Region region, out double row, out double column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        TopPoint(new[] { region }, out double[] rows, out double[] columns);
        row = rows[0];
        column = columns[0];
    }

    /// <summary>列最大的像素。同一列有很多點時，留最左邊的。</summary>
    /// <remarks>最下的那一點</remarks>
    /// <example>
    /// <code>Vizion.bottom_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="regions">要找最下點的物件。</param>
    /// <param name="rows">每個物件最下點的列。</param>
    /// <param name="columns">每個物件最下點的行。</param>
    public static void BottomPoint(IReadOnlyList<Region> regions, out double[] rows, out double[] columns)
    {
        EndFacts facts = EndFactsOf(regions);
        rows = facts.BottomRow;
        columns = facts.BottomColumn;
    }

    /// <summary>單一區域也可以找。</summary>
    /// <remarks>最下的那一點</remarks>
    /// <example>
    /// <code>Vizion.bottom_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="region">要找最下點的物件。</param>
    /// <param name="row">最下點的列。</param>
    /// <param name="column">最下點的行。</param>
    public static void BottomPoint(Region region, out double row, out double column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        BottomPoint(new[] { region }, out double[] rows, out double[] columns);
        row = rows[0];
        column = columns[0];
    }

    /// <summary>行最小的像素。同一行有很多點時，留最上面的。</summary>
    /// <remarks>最左的那一點</remarks>
    /// <example>
    /// <code>Vizion.left_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="regions">要找最左點的物件。</param>
    /// <param name="rows">每個物件最左點的列。</param>
    /// <param name="columns">每個物件最左點的行。</param>
    public static void LeftPoint(IReadOnlyList<Region> regions, out double[] rows, out double[] columns)
    {
        EndFacts facts = EndFactsOf(regions);
        rows = facts.LeftRow;
        columns = facts.LeftColumn;
    }

    /// <summary>單一區域也可以找。</summary>
    /// <remarks>最左的那一點</remarks>
    /// <example>
    /// <code>Vizion.left_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="region">要找最左點的物件。</param>
    /// <param name="row">最左點的列。</param>
    /// <param name="column">最左點的行。</param>
    public static void LeftPoint(Region region, out double row, out double column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        LeftPoint(new[] { region }, out double[] rows, out double[] columns);
        row = rows[0];
        column = columns[0];
    }

    /// <summary>行最大的像素。同一行有很多點時，留最上面的。</summary>
    /// <remarks>最右的那一點</remarks>
    /// <example>
    /// <code>Vizion.right_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="regions">要找最右點的物件。</param>
    /// <param name="rows">每個物件最右點的列。</param>
    /// <param name="columns">每個物件最右點的行。</param>
    public static void RightPoint(IReadOnlyList<Region> regions, out double[] rows, out double[] columns)
    {
        EndFacts facts = EndFactsOf(regions);
        rows = facts.RightRow;
        columns = facts.RightColumn;
    }

    /// <summary>單一區域也可以找。</summary>
    /// <remarks>最右的那一點</remarks>
    /// <example>
    /// <code>Vizion.right_point (Region, Row, Column)</code>
    /// </example>
    /// <param name="region">要找最右點的物件。</param>
    /// <param name="row">最右點的列。</param>
    /// <param name="column">最右點的行。</param>
    public static void RightPoint(Region region, out double row, out double column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        RightPoint(new[] { region }, out double[] rows, out double[] columns);
        row = rows[0];
        column = columns[0];
    }

    /// <summary>留下最上那一列上真的有的像素。不是只有 top_point 那一點。</summary>
    /// <remarks>留下最上的一整列</remarks>
    /// <example>
    /// <code>Vizion.top_edge (Region, Edge)</code>
    /// </example>
    /// <param name="regions">要取上邊的物件。</param>
    /// <returns>每個物件最上那一列的像素，順序和輸入相同。</returns>
    public static Region[] TopEdge(IReadOnlyList<Region> regions) => EndEdgeOf(regions, 0);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下最上的一整列</remarks>
    /// <example>
    /// <code>Vizion.top_edge (Region, Edge)</code>
    /// </example>
    /// <param name="region">要取上邊的物件。</param>
    /// <returns>最上那一列的像素。</returns>
    public static Region[] TopEdge(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return TopEdge(new[] { region });
    }

    /// <summary>留下最下那一列上真的有的像素。同一列最左邊的點是 bottom_point。</summary>
    /// <remarks>留下最下的一整列</remarks>
    /// <example>
    /// <code>Vizion.bottom_edge (Region, Edge)</code>
    /// </example>
    /// <param name="regions">要取下邊的物件。</param>
    /// <returns>每個物件最下那一列的像素，順序和輸入相同。</returns>
    public static Region[] BottomEdge(IReadOnlyList<Region> regions) => EndEdgeOf(regions, 1);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下最下的一整列</remarks>
    /// <example>
    /// <code>Vizion.bottom_edge (Region, Edge)</code>
    /// </example>
    /// <param name="region">要取下邊的物件。</param>
    /// <returns>最下那一列的像素。</returns>
    public static Region[] BottomEdge(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return BottomEdge(new[] { region });
    }

    /// <summary>留下最左那一行上真的有的像素。最上面的點是 left_point。</summary>
    /// <remarks>留下最左的一整行</remarks>
    /// <example>
    /// <code>Vizion.left_edge (Region, Edge)</code>
    /// </example>
    /// <param name="regions">要取左邊的物件。</param>
    /// <returns>每個物件最左那一行的像素，順序和輸入相同。</returns>
    public static Region[] LeftEdge(IReadOnlyList<Region> regions) => EndEdgeOf(regions, 2);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下最左的一整行</remarks>
    /// <example>
    /// <code>Vizion.left_edge (Region, Edge)</code>
    /// </example>
    /// <param name="region">要取左邊的物件。</param>
    /// <returns>最左那一行的像素。</returns>
    public static Region[] LeftEdge(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return LeftEdge(new[] { region });
    }

    /// <summary>留下最右那一行上真的有的像素。最上面的點是 right_point。</summary>
    /// <remarks>留下最右的一整行</remarks>
    /// <example>
    /// <code>Vizion.right_edge (Region, Edge)</code>
    /// </example>
    /// <param name="regions">要取右邊的物件。</param>
    /// <returns>每個物件最右那一行的像素，順序和輸入相同。</returns>
    public static Region[] RightEdge(IReadOnlyList<Region> regions) => EndEdgeOf(regions, 3);

    /// <summary>單一區域也可以取。</summary>
    /// <remarks>留下最右的一整行</remarks>
    /// <example>
    /// <code>Vizion.right_edge (Region, Edge)</code>
    /// </example>
    /// <param name="region">要取右邊的物件。</param>
    /// <returns>最右那一行的像素。</returns>
    public static Region[] RightEdge(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return RightEdge(new[] { region });
    }
}
