namespace Vizion;

public static partial class Operators
{
    internal sealed class GridView
    {
        public Region[] Source = Array.Empty<Region>();
        public double[] Rows = Array.Empty<double>();
        public double[] Cols = Array.Empty<double>();
        public int[] Heights = Array.Empty<int>();
        public int[] Widths = Array.Empty<int>();
        public int[] RowIndex = Array.Empty<int>();
        public int[] ColIndex = Array.Empty<int>();
        public int[] SortOrder = Array.Empty<int>();
        public double[] ClusterRow = Array.Empty<double>();
        public int Clusters;
        public int MaxCol;
        public double RowPitch;
        public double Pitch;
        public double Origin;
        public int CellHeight;
        public int CellWidth;
    }

    static int GridRound(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value > int.MaxValue - 1 || value < int.MinValue + 1)
            throw new ArgumentException("格子座標超出範圍");
        return (int)Math.Round(value, MidpointRounding.ToEven);
    }

    static int GridWhole(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException(name + " 必須是數字");
        return GridRound(value);
    }

    static double GridGap(double gap)
    {
        if (double.IsNaN(gap) || double.IsInfinity(gap))
            throw new ArgumentException("Gap 必須是數字");
        if (gap < 0)
            throw new ArgumentException("Gap 不能是負的");
        return gap;
    }

    static double GridMedian(double[] values)
    {
        var copy = (double[])values.Clone();
        Array.Sort(copy);
        int count = copy.Length;
        if ((count & 1) == 1)
            return copy[count / 2];
        return (copy[count / 2 - 1] + copy[count / 2]) * 0.5;
    }

    static byte[] GridMask(Region region)
    {
        if (region.Width < 1 || region.Height < 1 || region.Width > int.MaxValue / region.Height)
            throw new ArgumentException("區域尺寸無效");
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

    static void GridMeasure(byte[] mask, int width, int height, out double row, out double column, out int boxHeight, out int boxWidth)
    {
        int area = 0;
        int minRow = height;
        int minCol = width;
        int maxRow = -1;
        int maxCol = -1;
        double sumRow = 0;
        double sumCol = 0;
        for (int r = 0; r < height; r++)
        {
            for (int c = 0; c < width; c++)
            {
                if (mask[r * width + c] == 0)
                    continue;
                area++;
                sumRow += r;
                sumCol += c;
                if (r < minRow)
                    minRow = r;
                if (c < minCol)
                    minCol = c;
                if (r > maxRow)
                    maxRow = r;
                if (c > maxCol)
                    maxCol = c;
            }
        }
        if (area < 1)
            throw new ArgumentException("區域是空的");
        row = sumRow / area;
        column = sumCol / area;
        boxHeight = maxRow - minRow + 1;
        boxWidth = maxCol - minCol + 1;
    }

    static void GridRequire(IReadOnlyList<Region> regions)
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

    static GridView GridBuildFallback(IReadOnlyList<Region> regions, double gap)
    {
        GridRequire(regions);
        gap = GridGap(gap);
        int objects = regions.Count;
        int width = regions[0].Width;
        int height = regions[0].Height;
        var view = new GridView
        {
            Source = regions as Region[] ?? regions.ToArray(),
            Rows = new double[objects],
            Cols = new double[objects],
            Heights = new int[objects],
            Widths = new int[objects],
            RowIndex = new int[objects],
            ColIndex = new int[objects],
            SortOrder = new int[objects],
        };
        var heightValues = new double[objects];
        var widthValues = new double[objects];
        for (int i = 0; i < objects; i++)
        {
            try
            {
                GridMeasure(GridMask(regions[i]), width, height, out view.Rows[i], out view.Cols[i], out view.Heights[i], out view.Widths[i]);
            }
            catch (ArgumentException)
            {
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            }
            heightValues[i] = view.Heights[i];
            widthValues[i] = view.Widths[i];
        }
        double limit = gap == 0 ? GridMedian(heightValues) : gap;
        var order = Enumerable.Range(0, objects).OrderBy(i => view.Rows[i]).ThenBy(i => view.Cols[i]).ThenBy(i => i).ToArray();
        var clusters = new List<List<int>>();
        var anchors = new List<double>();
        foreach (int index in order)
        {
            if (clusters.Count == 0 || view.Rows[index] - anchors[^1] > limit)
            {
                clusters.Add(new List<int> { index });
                anchors.Add(view.Rows[index]);
            }
            else
            {
                clusters[^1].Add(index);
            }
        }
        var gaps = new List<double>();
        view.Origin = view.Cols.Min();
        view.ClusterRow = new double[clusters.Count];
        int cursor = 0;
        for (int cluster = 0; cluster < clusters.Count; cluster++)
        {
            List<int> members = clusters[cluster];
            members.Sort((left, right) =>
            {
                int byCol = view.Cols[left].CompareTo(view.Cols[right]);
                return byCol != 0 ? byCol : left.CompareTo(right);
            });
            var memberRows = new double[members.Count];
            for (int i = 0; i < members.Count; i++)
            {
                memberRows[i] = view.Rows[members[i]];
                view.RowIndex[members[i]] = cluster + 1;
                view.SortOrder[cursor++] = members[i];
            }
            view.ClusterRow[cluster] = GridMedian(memberRows);
            for (int i = 1; i < members.Count; i++)
            {
                double delta = view.Cols[members[i]] - view.Cols[members[i - 1]];
                if (delta > 1e-6)
                    gaps.Add(delta);
            }
        }
        view.Pitch = gaps.Count == 0 ? 0 : gaps.Min();
        view.MaxCol = 1;
        for (int i = 0; i < objects; i++)
        {
            int column = 1;
            if (view.Pitch > 1e-6)
                column = GridRound((view.Cols[i] - view.Origin) / view.Pitch) + 1;
            view.ColIndex[i] = column;
            if (column > view.MaxCol)
                view.MaxCol = column;
        }
        if (clusters.Count >= 2)
        {
            var deltas = new double[clusters.Count - 1];
            for (int i = 0; i < deltas.Length; i++)
                deltas[i] = view.ClusterRow[i + 1] - view.ClusterRow[i];
            view.RowPitch = GridMedian(deltas);
        }
        view.Clusters = clusters.Count;
        view.CellHeight = (int)GridMedian(heightValues);
        view.CellWidth = (int)GridMedian(widthValues);
        return view;
    }

    static GridView GridBuild(IReadOnlyList<Region> regions, double gap)
    {
        GridRequire(regions);
        gap = GridGap(gap);
        if (NativeCore.TryRegionGridView(regions, gap, out GridView native))
        {
            native.Source = regions as Region[] ?? regions.ToArray();
            var heightValues = new double[regions.Count];
            var widthValues = new double[regions.Count];
            for (int i = 0; i < regions.Count; i++)
            {
                GridMeasure(GridMask(regions[i]), regions[i].Width, regions[i].Height, out _, out _, out int boxHeight, out int boxWidth);
                heightValues[i] = boxHeight;
                widthValues[i] = boxWidth;
            }
            native.CellHeight = (int)GridMedian(heightValues);
            native.CellWidth = (int)GridMedian(widthValues);
            return native;
        }
        return GridBuildFallback(regions, gap);
    }

    static void GridSlot(GridView view, double row, double column, out int rowNo, out int colNo, out List<int> found)
    {
        rowNo = GridWhole(row, "Row");
        colNo = GridWhole(column, "Column");
        if (rowNo < 1 || colNo < 1 || rowNo > view.Clusters || colNo > view.MaxCol)
            throw new ArgumentException("第 " + rowNo + " 列第 " + colNo + " 行超出格子範圍");
        found = new List<int>();
        foreach (int index in view.SortOrder)
        {
            if (view.RowIndex[index] == rowNo && view.ColIndex[index] == colNo)
                found.Add(index);
        }
    }

    static Region GridCell(GridView view, double centerRow, double centerCol)
    {
        int width = view.Source[0].Width;
        int height = view.Source[0].Height;
        int row1 = GridRound(centerRow - (view.CellHeight - 1) / 2.0);
        int col1 = GridRound(centerCol - (view.CellWidth - 1) / 2.0);
        int row2 = row1 + view.CellHeight;
        int col2 = col1 + view.CellWidth;
        var mask = new byte[width * height];
        row1 = Math.Max(0, row1);
        col1 = Math.Max(0, col1);
        row2 = Math.Min(height, row2);
        col2 = Math.Min(width, col2);
        if (row2 > row1 && col2 > col1)
        {
            for (int row = row1; row < row2; row++)
            {
                for (int col = col1; col < col2; col++)
                    mask[row * width + col] = 255;
            }
        }
        return SectorFromMask(width, height, mask);
    }

    static Region[] GridTake(GridView view, IReadOnlyList<int> indexes)
    {
        var kept = new Region[indexes.Count];
        for (int i = 0; i < indexes.Count; i++)
            kept[i] = view.Source[indexes[i]];
        return kept;
    }

    /// <summary>用影像矩求每個物件重心。Gap 為 0 時以物件高度中位數當列門檻，中心列差比門檻大就換下一列。行號用同一列最小相鄰間距，遇到 .5 依 Python round 取偶數。</summary>
    /// <remarks>每個物件在第幾列第幾行</remarks>
    /// <example>
    /// <code>Vizion.grid_index (Region, Row, Column)</code>
    /// </example>
    /// <param name="regions">要編號的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="row">每個物件的列號，從 1 開始，順序和輸入相同。</param>
    /// <param name="column">每個物件的行號，從 1 開始，順序和輸入相同。</param>
    public static void GridIndex(IReadOnlyList<Region> regions, double gap, out double[] row, out double[] column)
    {
        GridView view = GridBuild(regions, gap);
        row = new double[view.RowIndex.Length];
        column = new double[view.ColIndex.Length];
        for (int i = 0; i < view.RowIndex.Length; i++)
        {
            row[i] = view.RowIndex[i];
            column[i] = view.ColIndex[i];
        }
    }

    /// <summary>單一區域也可以編號。</summary>
    /// <remarks>每個物件在第幾列第幾行</remarks>
    /// <example>
    /// <code>Vizion.grid_index (Region, Row, Column)</code>
    /// </example>
    /// <param name="region">要編號的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="row">列號。</param>
    /// <param name="column">行號。</param>
    public static void GridIndex(Region region, double gap, out double[] row, out double[] column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        GridIndex(new[] { region }, gap, out row, out column);
    }

    /// <summary>先依列號再依行號取出原來的物件。同一列由左到右，缺掉的格子跳過，物件本身不搬動。</summary>
    /// <remarks>依格子由左上到右下排序</remarks>
    /// <example>
    /// <code>Vizion.sort_grid (Region, Sorted)</code>
    /// </example>
    /// <param name="regions">要排序的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>由左上到右下排好的物件。</returns>
    public static Region[] SortGrid(IReadOnlyList<Region> regions, double gap)
    {
        GridView view = GridBuild(regions, gap);
        return GridTake(view, view.SortOrder);
    }

    /// <summary>單一區域排序後仍是自己。</summary>
    /// <remarks>依格子由左上到右下排序</remarks>
    /// <example>
    /// <code>Vizion.sort_grid (Region, Sorted)</code>
    /// </example>
    /// <param name="region">要排序的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortGrid(Region region, double gap)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SortGrid(new[] { region }, gap);
    }

    /// <summary>列數是分出來的列。行數取最大行號，中間缺掉的格子也算進去。</summary>
    /// <remarks>物件排成幾列幾行</remarks>
    /// <example>
    /// <code>Vizion.grid_size (Region, Rows, Columns)</code>
    /// </example>
    /// <param name="regions">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="rows">有幾列。</param>
    /// <param name="columns">有幾行，含缺格。</param>
    public static void GridSize(IReadOnlyList<Region> regions, double gap, out double rows, out double columns)
    {
        GridView view = GridBuild(regions, gap);
        rows = view.Clusters;
        columns = view.MaxCol;
    }

    /// <summary>單一區域算成 1 列 1 行。</summary>
    /// <remarks>物件排成幾列幾行</remarks>
    /// <example>
    /// <code>Vizion.grid_size (Region, Rows, Columns)</code>
    /// </example>
    /// <param name="region">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="rows">有幾列。</param>
    /// <param name="columns">有幾行。</param>
    public static void GridSize(Region region, double gap, out double rows, out double columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        GridSize(new[] { region }, gap, out rows, out columns);
    }

    /// <summary>列距是相鄰兩列中心列的中位數差。行距是同一列裡大於 1e-6 的最小相鄰間距。只有一列或一行時該間距是 0。</summary>
    /// <remarks>格子的列距和行距</remarks>
    /// <example>
    /// <code>Vizion.grid_pitch (Region, RowPitch, ColumnPitch)</code>
    /// </example>
    /// <param name="regions">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="rowPitch">列距。</param>
    /// <param name="columnPitch">行距。</param>
    public static void GridPitch(IReadOnlyList<Region> regions, double gap, out double rowPitch, out double columnPitch)
    {
        GridView view = GridBuild(regions, gap);
        rowPitch = view.RowPitch;
        columnPitch = view.Pitch;
    }

    /// <summary>單一區域的列距和行距都是 0。</summary>
    /// <remarks>格子的列距和行距</remarks>
    /// <example>
    /// <code>Vizion.grid_pitch (Region, RowPitch, ColumnPitch)</code>
    /// </example>
    /// <param name="region">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="rowPitch">列距。</param>
    /// <param name="columnPitch">行距。</param>
    public static void GridPitch(Region region, double gap, out double rowPitch, out double columnPitch)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        GridPitch(new[] { region }, gap, out rowPitch, out columnPitch);
    }

    /// <summary>某一列缺少的行號補成矩形。中心列用該列重心中位數，中心行用原點加行距。大小用全部物件高寬的中位數，超出畫布的部分切掉，切完是空的就不留下。</summary>
    /// <remarks>補上排程中缺掉的格子</remarks>
    /// <example>
    /// <code>Vizion.missing_cell (Region, Missing)</code>
    /// </example>
    /// <param name="regions">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>缺掉的格子，由上到下、由左到右。</returns>
    public static Region[] MissingCell(IReadOnlyList<Region> regions, double gap)
    {
        GridRequire(regions);
        gap = GridGap(gap);
        if (NativeCore.TryRegionMissingCell(regions, gap, out Region[] native))
            return native;
        GridView view = GridBuildFallback(regions, gap);
        var kept = new List<Region>();
        for (int cluster = 1; cluster <= view.Clusters; cluster++)
        {
            var present = new HashSet<int>();
            for (int i = 0; i < view.ColIndex.Length; i++)
            {
                if (view.RowIndex[i] == cluster)
                    present.Add(view.ColIndex[i]);
            }
            for (int column = 1; column <= view.MaxCol; column++)
            {
                if (present.Contains(column) || view.Pitch <= 1e-6)
                    continue;
                Region piece = GridCell(view, view.ClusterRow[cluster - 1], view.Origin + (column - 1) * view.Pitch);
                if (piece.Area > 0)
                    kept.Add(piece);
            }
        }
        return kept.ToArray();
    }

    /// <summary>單一區域沒有缺格。</summary>
    /// <remarks>補上排程中缺掉的格子</remarks>
    /// <example>
    /// <code>Vizion.missing_cell (Region, Missing)</code>
    /// </example>
    /// <param name="region">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>缺掉的格子。</returns>
    public static Region[] MissingCell(Region region, double gap)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return MissingCell(new[] { region }, gap);
    }

    /// <summary>列號和行號先依 Python round 取整。同一格有多個物件時依由左到右全部留下。這一格是空的會失敗。</summary>
    /// <remarks>取出某一列某一行的物件</remarks>
    /// <example>
    /// <code>Vizion.select_grid (Region, Selected, 2, 3)</code>
    /// </example>
    /// <param name="regions">排成格子的物件。</param>
    /// <param name="row">第幾列，從 1 開始。</param>
    /// <param name="column">第幾行，從 1 開始。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>這一格的物件。</returns>
    public static Region[] SelectGrid(IReadOnlyList<Region> regions, double row, double column, double gap)
    {
        GridView view = GridBuild(regions, gap);
        GridSlot(view, row, column, out int rowNo, out int colNo, out List<int> found);
        if (found.Count == 0)
            throw new ArgumentException("第 " + rowNo + " 列第 " + colNo + " 行沒有物件");
        return GridTake(view, found);
    }

    /// <summary>單一區域只有第 1 列第 1 行。</summary>
    /// <remarks>取出某一列某一行的物件</remarks>
    /// <example>
    /// <code>Vizion.select_grid (Region, Selected, 2, 3)</code>
    /// </example>
    /// <param name="region">排成格子的物件。</param>
    /// <param name="row">第幾列，從 1 開始。</param>
    /// <param name="column">第幾行，從 1 開始。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>這一格的物件。</returns>
    public static Region[] SelectGrid(Region region, double row, double column, double gap)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectGrid(new[] { region }, row, column, gap);
    }

    /// <summary>這一格有物件就用最左邊那個的重心。沒有物件就用該列中心列，以及原點加行距算出的中心行。行列超出範圍才失敗。</summary>
    /// <remarks>某一格的中心，沒有物件也算</remarks>
    /// <example>
    /// <code>Vizion.cell_center (Region, 2, 2, CenterRow, CenterColumn)</code>
    /// </example>
    /// <param name="regions">排成格子的物件。</param>
    /// <param name="row">第幾列，從 1 開始。</param>
    /// <param name="column">第幾行，從 1 開始。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="centerRow">這一格的中心列。</param>
    /// <param name="centerColumn">這一格的中心行。</param>
    public static void CellCenter(IReadOnlyList<Region> regions, double row, double column, double gap, out double centerRow, out double centerColumn)
    {
        GridView view = GridBuild(regions, gap);
        GridSlot(view, row, column, out _, out int colNo, out List<int> found);
        if (found.Count > 0)
        {
            centerRow = view.Rows[found[0]];
            centerColumn = view.Cols[found[0]];
            return;
        }
        centerRow = view.ClusterRow[GridWhole(row, "Row") - 1];
        centerColumn = view.Origin + (colNo - 1) * view.Pitch;
    }

    /// <summary>單一區域的中心就是它自己的重心。</summary>
    /// <remarks>某一格的中心，沒有物件也算</remarks>
    /// <example>
    /// <code>Vizion.cell_center (Region, 2, 2, CenterRow, CenterColumn)</code>
    /// </example>
    /// <param name="region">排成格子的物件。</param>
    /// <param name="row">第幾列，從 1 開始。</param>
    /// <param name="column">第幾行，從 1 開始。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <param name="centerRow">中心列。</param>
    /// <param name="centerColumn">中心行。</param>
    public static void CellCenter(Region region, double row, double column, double gap, out double centerRow, out double centerColumn)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        CellCenter(new[] { region }, row, column, gap, out centerRow, out centerColumn);
    }

    /// <summary>依原來的物件順序把像素塗成行號。後面的物件蓋掉重疊處。空白和缺格是 0。行數超過 255 會失敗。</summary>
    /// <remarks>把行號畫成灰階</remarks>
    /// <example>
    /// <code>Vizion.grid_label (Region, Label)</code>
    /// </example>
    /// <param name="regions">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>行號圖。</returns>
    public static ImageBuffer GridLabel(IReadOnlyList<Region> regions, double gap)
    {
        GridView view = GridBuild(regions, gap);
        if (view.MaxCol > 255)
            throw new ArgumentException("行數超過 255，灰階影像放不下");
        int width = view.Source[0].Width;
        int height = view.Source[0].Height;
        if (NativeCore.TryRegionGridLabel(regions, gap, out byte[] native))
            return ImageBuffer.Gray(width, height, native);
        var labels = new byte[width * height];
        for (int i = 0; i < view.Source.Length; i++)
        {
            byte[] mask = GridMask(view.Source[i]);
            byte value = (byte)view.ColIndex[i];
            for (int p = 0; p < mask.Length; p++)
            {
                if (mask[p] != 0)
                    labels[p] = value;
            }
        }
        return ImageBuffer.Gray(width, height, labels);
    }

    /// <summary>單一區域的行號是 1。</summary>
    /// <remarks>把行號畫成灰階</remarks>
    /// <example>
    /// <code>Vizion.grid_label (Region, Label)</code>
    /// </example>
    /// <param name="region">排成格子的物件。</param>
    /// <param name="gap">中心列差超過這個值就換一列。0 用物件高度。</param>
    /// <returns>行號圖。</returns>
    public static ImageBuffer GridLabel(Region region, double gap)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return GridLabel(new[] { region }, gap);
    }
}
