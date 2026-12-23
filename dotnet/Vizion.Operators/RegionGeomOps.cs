namespace Vizion;

public static partial class Operators
{
    static int ShapeMode(string kind)
    {
        string mode = (kind ?? "").Trim().Trim('\'').ToLowerInvariant();
        return mode switch
        {
            "rectangle1" => 0,
            "convex" => 1,
            "outer_circle" => 2,
            "inner_circle" => 3,
            "rectangle2" => 4,
            "ellipse" => 5,
            _ => throw new ArgumentException("Type 只能是 convex、ellipse、outer_circle、inner_circle、rectangle1 或 rectangle2"),
        };
    }

    static void ParseHom(double[] hom, out double m00, out double m01, out double m02, out double m10, out double m11, out double m12)
    {
        if (hom == null)
            throw new ArgumentNullException(nameof(hom));
        double[] coeffs = hom.Length == 9 ? hom[..6] : hom;
        if (coeffs.Length != 6)
            throw new ArgumentException("HomMat2D 需要 6 個數，依序是第一列三個、第二列三個。9 個數時忽略最後一列");
        m00 = coeffs[0];
        m01 = coeffs[1];
        m02 = coeffs[2];
        m10 = coeffs[3];
        m11 = coeffs[4];
        m12 = coeffs[5];
    }

    static Region AffineRegionCore(Region region, double m00, double m01, double m02, double m10, double m11, double m12)
    {
        if (NativeCore.TryRegionAffine(region, m00, m01, m02, m10, m11, m12, out Region transformed))
            return transformed;
        var mask = RegionToBin(region, 255, 0).Pixels;
        var warped = new byte[mask.Length];
        int width = region.Width;
        int height = region.Height;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double cs = m11 * col + m10 * row + m12;
                double rs = m01 * col + m00 * row + m02;
                int ic = (int)Math.Floor(cs + 0.5);
                int ir = (int)Math.Floor(rs + 0.5);
                if ((uint)ic < (uint)width && (uint)ir < (uint)height && mask[ir * width + ic] != 0)
                    warped[row * width + col] = 255;
            }
        }
        return GeomRegionFromMask(width, height, warped);
    }

    /// <summary>用仿射矩陣轉換區域。畫布大小不變，超出部分切掉。只支援最近鄰。</summary>
    /// <remarks>仿射轉換區域</remarks>
    /// <example>
    /// <code>Vizion.affine_trans_region (Region, RegionAffineTrans, HomMat2D, 'nearest_neighbor')</code>
    /// </example>
  /// <param name="region">輸入區域。</param>
  /// <param name="homMat2D">六個係數的仿射矩陣，和影像轉換同一套。</param>
  /// <param name="interpolation">nearest_neighbor 或 constant，區域只走最近鄰。</param>
  /// <returns>轉換後的區域物件。</returns>
    public static Region[] AffineTransRegion(IReadOnlyList<Region> regions, double[] homMat2D, string interpolation)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        string kind = (interpolation ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind is not ("nearest_neighbor" or "constant"))
            throw new ArgumentException("區域轉換的 Interpolation 只能是 nearest_neighbor 或 constant");
        ParseHom(homMat2D, out double m00, out double m01, out double m02, out double m10, out double m11, out double m12);
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            Region warped = AffineRegionCore(region, m00, m01, m02, m10, m11, m12);
            if (warped.Rows.Length > 0)
                objects.Add(warped);
        }
        return objects.ToArray();
    }

    public static Region[] AffineTransRegion(Region region, double[] homMat2D, string interpolation) =>
        AffineTransRegion(new[] { region }, homMat2D, interpolation);

    static Region ShapeTransCore(Region region, int mode)
    {
        if (NativeCore.TryRegionShapeTrans(region, mode, out Region shaped))
            return shaped;
        if (region.Rows.Length == 0)
            return new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (mode == 0)
        {
            AxisRectangle box = Bounds(region)[0];
            return Rectangle(box.Row1, box.Column1, box.Row2, box.Column2);
        }
        if (mode == 2)
        {
            GetRegionPoints(region, out int[] rowPts, out int[] colPts);
            if (rowPts.Length == 0)
                return new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
            double cx = 0;
            double cy = 0;
            for (int i = 0; i < rowPts.Length; i++)
            {
                cx += colPts[i];
                cy += rowPts[i];
            }
            cx /= rowPts.Length;
            cy /= rowPts.Length;
            double radius = 0;
            for (int i = 0; i < rowPts.Length; i++)
                radius = Math.Max(radius, Math.Sqrt((colPts[i] - cx) * (colPts[i] - cx) + (rowPts[i] - cy) * (rowPts[i] - cy)));
            return Circle((int)Math.Round(cy), (int)Math.Round(cx), (int)Math.Round(radius));
        }
        if (mode == 3)
        {
            ImageBuffer distance = DistanceTransform(region, "euclidean", "true");
            int best = 0;
            int bestRow = 0;
            int bestCol = 0;
            byte[] pixels = distance.Pixels;
            for (int row = 0; row < region.Height; row++)
            {
                for (int col = 0; col < region.Width; col++)
                {
                    int value = pixels[row * region.Width + col];
                    if (value > best)
                    {
                        best = value;
                        bestRow = row;
                        bestCol = col;
                    }
                }
            }
            if (best <= 0)
                return new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
            return Circle(bestRow, bestCol, Math.Max(0, best - 1));
        }
        return new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
    }

    /// <summary>把每個物件換成規則形狀。inner_circle 半徑無條件捨去。</summary>
    /// <remarks>外形轉換</remarks>
    /// <example>
    /// <code>Vizion.shape_trans (Region, RegionTrans, 'rectangle1')</code>
    /// </example>
    public static Region[] ShapeTrans(IReadOnlyList<Region> regions, string type)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        int mode = ShapeMode(type);
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            Region shaped = ShapeTransCore(region, mode);
            if (shaped.Rows.Length > 0)
                objects.Add(shaped);
        }
        return objects.ToArray();
    }

    public static Region[] ShapeTrans(Region region, string type) => ShapeTrans(new[] { region }, type);

    static (int Row1, int Col1, int Row2, int Col2) GeomBox(Region region)
    {
        AxisRectangle[] boxes = Bounds(region);
        return (boxes[0].Row1, boxes[0].Column1, boxes[0].Row2, boxes[0].Column2);
    }

    static Region[] SortedMasks(IReadOnlyList<Region> objects, string sortMode, string order, string axis)
    {
        var items = new List<(Region Mask, int Row1, int Col1, int Row2, int Col2)>();
        foreach (Region region in objects)
        {
            var box = GeomBox(region);
            items.Add((region, box.Row1, box.Col1, box.Row2, box.Col2));
        }
        bool reverse = order == "false";

        int CompareRow((Region, int Row1, int Col1, int Row2, int Col2) left, (Region, int Row1, int Col1, int Row2, int Col2) right)
        {
            int byRow = left.Row1.CompareTo(right.Row1);
            return byRow != 0 ? byRow : left.Col1.CompareTo(right.Col1);
        }
        int CompareCol((Region, int Row1, int Col1, int Row2, int Col2) left, (Region, int Row1, int Col1, int Row2, int Col2) right)
        {
            int byCol = left.Col1.CompareTo(right.Col1);
            return byCol != 0 ? byCol : left.Row1.CompareTo(right.Row1);
        }

        if (sortMode is "upper_left" or "first_point")
        {
            items.Sort(axis == "column" ? CompareCol : CompareRow);
            if (reverse)
                items.Reverse();
            return items.Select(item => item.Mask).ToArray();
        }

        if (axis == "row")
        {
            items.Sort(CompareRow);
            var lines = new List<List<(Region Mask, int Row1, int Col1, int Row2, int Col2)>>();
            foreach (var item in items)
            {
                bool placed = false;
                foreach (var line in lines)
                {
                    int top = line.Min(entry => entry.Row1);
                    int bottom = line.Max(entry => entry.Row2);
                    int overlap = Math.Min(item.Row2, bottom) - Math.Max(item.Row1, top) + 1;
                    int height = Math.Max(1, Math.Min(item.Row2 - item.Row1 + 1, bottom - top + 1));
                    if (overlap >= (int)(0.5 * height))
                    {
                        line.Add(item);
                        placed = true;
                        break;
                    }
                }
                if (!placed)
                    lines.Add(new List<(Region Mask, int Row1, int Col1, int Row2, int Col2)> { item });
            }
            if (reverse)
                lines.Reverse();
            var ordered = new List<Region>();
            foreach (var line in lines)
            {
                line.Sort((left, right) => reverse ? right.Col1.CompareTo(left.Col1) : left.Col1.CompareTo(right.Col1));
                ordered.AddRange(line.Select(entry => entry.Mask));
            }
            return ordered.ToArray();
        }
        else
        {
            items.Sort(CompareCol);
            var columns = new List<List<(Region Mask, int Row1, int Col1, int Row2, int Col2)>>();
            foreach (var item in items)
            {
                bool placed = false;
                foreach (var column in columns)
                {
                    int left = column.Min(entry => entry.Col1);
                    int right = column.Max(entry => entry.Col2);
                    int overlap = Math.Min(item.Col2, right) - Math.Max(item.Col1, left) + 1;
                    int width = Math.Max(1, Math.Min(item.Col2 - item.Col1 + 1, right - left + 1));
                    if (overlap >= (int)(0.5 * width))
                    {
                        column.Add(item);
                        placed = true;
                        break;
                    }
                }
                if (!placed)
                    columns.Add(new List<(Region Mask, int Row1, int Col1, int Row2, int Col2)> { item });
            }
            if (reverse)
                columns.Reverse();
            var ordered = new List<Region>();
            foreach (var column in columns)
            {
                column.Sort((left, right) => reverse ? right.Row1.CompareTo(left.Row1) : left.Row1.CompareTo(right.Row1));
                ordered.AddRange(column.Select(entry => entry.Mask));
            }
            return ordered.ToArray();
        }
    }

    /// <summary>依位置排序區域。character 會把重疊超過一半的同一列物件排成一行。</summary>
    /// <remarks>排序區域</remarks>
    /// <example>
    /// <code>Vizion.sort_region (Regions, SortedRegions, 'character', 'true', 'row')</code>
    /// </example>
    public static Region[] SortRegion(IReadOnlyList<Region> regions, string sortMode, string order, string rowOrCol)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        string mode = (sortMode ?? "").Trim().Trim('\'').ToLowerInvariant();
        string direction = (order ?? "").Trim().Trim('\'').ToLowerInvariant();
        string axis = (rowOrCol ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (mode is not ("character" or "upper_left" or "first_point"))
            throw new ArgumentException("SortMode 只能是 character、upper_left 或 first_point");
        if (direction is not ("true" or "false"))
            throw new ArgumentException("Order 只能是 true 或 false");
        if (axis is not ("row" or "column"))
            throw new ArgumentException("RowOrCol 只能是 row 或 column");
        return SortedMasks(regions, mode, direction, axis);
    }

    /// <summary>用矩形裁切區域。裁完是空的物件會去掉。</summary>
    /// <remarks>裁切區域</remarks>
    /// <example>
    /// <code>Vizion.clip_region (Region, RegionClipped, 10, 10, 100, 100)</code>
    /// </example>
    public static Region[] ClipRegion(IReadOnlyList<Region> regions, int row1, int column1, int row2, int column2)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("矩形座標不正確");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (NativeCore.TryRegionClip(region, row1, column1, row2, column2, out Region clipped))
            {
                if (clipped.Rows.Length > 0)
                    objects.Add(clipped);
                continue;
            }
            int width = region.Width;
            int height = region.Height;
            int rr1 = Math.Max(0, Math.Min(height - 1, row1));
            int cc1 = Math.Max(0, Math.Min(width - 1, column1));
            int rr2 = Math.Max(0, Math.Min(height - 1, row2));
            int cc2 = Math.Max(0, Math.Min(width - 1, column2));
            var runs = new List<Run>();
            for (int i = 0; i < region.Rows.Length; i++)
            {
                int row = region.Rows[i];
                if (row < rr1 || row > rr2)
                    continue;
                int start = Math.Max(region.Columns[i], cc1);
                int end = Math.Min(region.Columns[i] + region.Lengths[i] - 1, cc2);
                if (end >= start)
                    runs.Add(new Run(row, start, end));
            }
            Region boxed = FromRuns(width, height, runs);
            if (boxed.Rows.Length > 0)
                objects.Add(boxed);
        }
        return objects.ToArray();
    }

    public static Region[] ClipRegion(Region region, int row1, int column1, int row2, int column2) =>
        ClipRegion(new[] { region }, row1, column1, row2, column2);

    static (int Width, int Height) CanvasSize(ImageBuffer? image, int fallbackWidth, int fallbackHeight)
    {
        if (image != null)
            return (image.Width, image.Height);
        if (fallbackWidth > 0 && fallbackHeight > 0)
            return (fallbackWidth, fallbackHeight);
        return (640, 480);
    }

    /// <summary>產生旋轉矩形。Phi 為 0 時 Length1 沿水平方向。正角度在畫面上順時針。</summary>
    /// <remarks>產生旋轉矩形</remarks>
    /// <example>
    /// <code>Vizion.gen_rectangle2 (Rectangle, 100, 150, 0, 40, 15)</code>
    /// </example>
    public static Region GenRectangle2(ImageBuffer? canvas, double row, double column, double phi, double length1, double length2)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        if (length1 < 0 || length2 < 0)
            throw new ArgumentException("Length1 和 Length2 不能是負的");
        if (NativeCore.TryRegionGenRect2(row, column, phi, length1, length2, width, height, out Region region))
            return region;
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        double alongCol = length1 * cosine;
        double alongRow = length1 * sine;
        double sideCol = -length2 * sine;
        double sideRow = length2 * cosine;
        var rowPts = new double[4];
        var colPts = new double[4];
        (int sa, int ss)[] corners = { (1, 1), (1, -1), (-1, -1), (-1, 1) };
        for (int index = 0; index < corners.Length; index++)
        {
            colPts[index] = column + corners[index].sa * alongCol + corners[index].ss * sideCol;
            rowPts[index] = row + corners[index].sa * alongRow + corners[index].ss * sideRow;
        }
        return FillPolygon(width, height, rowPts, colPts);
    }

    public static Region GenRectangle2(double row, double column, double phi, double length1, double length2) =>
        GenRectangle2(null, row, column, phi, length1, length2);

    /// <summary>產生實心橢圓。半徑四捨五入成像素，正角度在畫面上順時針。</summary>
    /// <remarks>產生橢圓</remarks>
    /// <example>
    /// <code>Vizion.gen_ellipse (Ellipse, 120, 160, 0, 40, 20)</code>
    /// </example>
    public static Region GenEllipse(ImageBuffer? canvas, double row, double column, double phi, double radius1, double radius2)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        if (radius1 <= 0 || radius2 <= 0)
            throw new ArgumentOutOfRangeException(nameof(radius1), "半徑必須大於 0");
        if (NativeCore.TryRegionGenEllipse(row, column, phi, radius1, radius2, width, height, out Region region))
            return region;
        int a = Math.Max(1, (int)Math.Round(radius1));
        int b = Math.Max(1, (int)Math.Round(radius2));
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        var mask = new byte[width * height];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double dr = y - row;
                double dc = x - column;
                double nr = dr * cosine + dc * sine;
                double nc = -dr * sine + dc * cosine;
                if (nr * nr / (a * a) + nc * nc / (b * b) <= 1.0)
                    mask[y * width + x] = 255;
            }
        }
        return GeomRegionFromMask(width, height, mask);
    }

    public static Region GenEllipse(double row, double column, double phi, double radius1, double radius2) =>
        GenEllipse(null, row, column, phi, radius1, radius2);

    /// <summary>讀出區域裡的像素座標。依列再依行排列，多個物件會接在一起。</summary>
    /// <remarks>區域像素座標</remarks>
    /// <example>
    /// <code>Vizion.get_region_points (Region, Rows, Columns)</code>
    /// </example>
    public static void GetRegionPoints(Region region, out int[] rows, out int[] columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        Region union = Union(new[] { region });
        if (NativeCore.TryRegionEnumeratePoints(union, out rows, out columns))
            return;
        var rowList = new List<int>();
        var colList = new List<int>();
        for (int i = 0; i < union.Rows.Length; i++)
        {
            int row = union.Rows[i];
            int start = union.Columns[i];
            for (int step = 0; step < union.Lengths[i]; step++)
            {
                rowList.Add(row);
                colList.Add(start + step);
            }
        }
        rows = rowList.ToArray();
        columns = colList.ToArray();
    }

    static Region FillPolygon(int width, int height, double[] rowPts, double[] colPts)
    {
        if (rowPts.Length != colPts.Length || rowPts.Length < 3)
            throw new ArgumentException("Rows 和 Columns 至少要三個，而且長度要相同");
        if (NativeCore.TryRegionFillPolygon(rowPts, colPts, width, height, out Region region))
            return region;
        var mask = new byte[width * height];
        for (int y = 0; y < height; y++)
        {
            var intersections = new List<double>();
            for (int edge = 0; edge < rowPts.Length; edge++)
            {
                int next = (edge + 1) % rowPts.Length;
                double y0 = rowPts[edge];
                double y1 = rowPts[next];
                if (Math.Abs(y0 - y1) < 1e-9)
                    continue;
                if (y + 0.5 < Math.Min(y0, y1) || y + 0.5 > Math.Max(y0, y1))
                    continue;
                double t = (y + 0.5 - y0) / (y1 - y0);
                intersections.Add(colPts[edge] + t * (colPts[next] - colPts[edge]));
            }
            intersections.Sort();
            for (int i = 0; i + 1 < intersections.Count; i += 2)
            {
                int left = (int)Math.Floor(intersections[i] + 0.5);
                int right = (int)Math.Floor(intersections[i + 1] + 0.5);
                for (int col = left; col <= right; col++)
                    if ((uint)col < (uint)width)
                        mask[y * width + col] = 255;
            }
        }
        return GeomRegionFromMask(width, height, mask);
    }

    /// <summary>用多邊形頂點產生區域。至少三個點。</summary>
    /// <remarks>多邊形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon (Region, [10, 10, 40], [10, 50, 30])</code>
    /// </example>
    public static Region GenRegionPolygon(ImageBuffer? canvas, double[] rows, double[] columns)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        return FillPolygon(width, height, rows, columns);
    }

    public static Region GenRegionPolygon(double[] rows, double[] columns) =>
        GenRegionPolygon(null, rows, columns);

    /// <summary>把區域切成矩形格子。沒有像素的格子會丟掉。</summary>
    /// <remarks>矩形分割</remarks>
    /// <example>
    /// <code>Vizion.partition_rectangle (Region, Partitioned, 20, 20)</code>
    /// </example>
    public static Region[] PartitionRectangle(IReadOnlyList<Region> regions, int tileWidth, int tileHeight)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (tileWidth < 1 || tileHeight < 1)
            throw new ArgumentException("格子的寬高至少要 1");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            int width = region.Width;
            int height = region.Height;
            var mask = RegionToBin(region, 255, 0).Pixels;
            for (int top = 0; top < height; top += tileHeight)
            {
                for (int left = 0; left < width; left += tileWidth)
                {
                    int tileH = Math.Min(tileHeight, height - top);
                    int tileW = Math.Min(tileWidth, width - left);
                    bool any = false;
                    for (int row = 0; row < tileH && !any; row++)
                    {
                        for (int col = 0; col < tileW; col++)
                        {
                            if (mask[(top + row) * width + left + col] != 0)
                            {
                                any = true;
                                break;
                            }
                        }
                    }
                    if (!any)
                        continue;
                    var piece = new byte[mask.Length];
                    for (int row = 0; row < tileH; row++)
                    {
                        int dst = (top + row) * width + left;
                        Buffer.BlockCopy(mask, dst * sizeof(byte), piece, dst * sizeof(byte), tileW);
                    }
                    objects.Add(GeomRegionFromMask(width, height, piece));
                }
            }
        }
        return objects.ToArray();
    }

  public static Region[] PartitionRectangle(Region region, int tileWidth, int tileHeight) =>
        PartitionRectangle(new[] { region }, tileWidth, tileHeight);

    /// <summary>依給定的列、行產生點區域。</summary>
    /// <remarks>點區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_points (Region, [1, 2], [3, 4])</code>
    /// </example>
    public static Region GenRegionPoints(ImageBuffer? canvas, int[] rows, int[] columns)
    {
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length != columns.Length)
            throw new ArgumentException("Rows 和 Columns 長度要相同");
        var (width, height) = CanvasSize(canvas, 0, 0);
        if (NativeCore.TryRegionFromPoints(rows, columns, width, height, out Region region))
            return region;
        var mask = new byte[width * height];
        for (int i = 0; i < rows.Length; i++)
        {
            int row = rows[i];
            int col = columns[i];
            if ((uint)row < (uint)height && (uint)col < (uint)width)
                mask[row * width + col] = 255;
        }
        return GeomRegionFromMask(width, height, mask);
    }

    public static Region GenRegionPoints(int[] rows, int[] columns) =>
        GenRegionPoints(null, rows, columns);

    static int CountNonZero(byte[] mask)
    {
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
            if (mask[i] != 0)
                count++;
        return count;
    }

    static Region GeomRegionFromMask(int width, int height, byte[] mask)
    {
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                while (column < width && mask[row * width + column] == 0)
                    column++;
                int start = column;
                while (column < width && mask[row * width + column] != 0)
                    column++;
                if (column > start)
                {
                    rows.Add(row);
                    columns.Add(start);
                    lengths.Add(column - start);
                }
            }
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }
}