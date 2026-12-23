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

    static int RoundInt(double value) =>
        value >= 0 ? (int)Math.Floor(value + 0.5) : (int)Math.Ceiling(value - 0.5);

    static Region AffineRegionCore(Region region, double m00, double m01, double m02, double m10, double m11, double m12)
    {
        if (NativeCore.TryRegionAffine(region, m00, m01, m02, m10, m11, m12, out Region transformed))
            return transformed;
        double det = m00 * m11 - m01 * m10;
        if (Math.Abs(det) < 1e-15)
            throw new ArgumentException("仿射矩陣不可逆");
        double inv00 = m11 / det;
        double inv01 = -m01 / det;
        double inv10 = -m10 / det;
        double inv11 = m00 / det;
        var mask = RegionToBin(region, 255, 0).Pixels;
        var warped = new byte[mask.Length];
        int width = region.Width;
        int height = region.Height;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double dr = row - m02;
                double dc = col - m12;
                int ir = RoundInt(inv00 * dr + inv01 * dc);
                int ic = RoundInt(inv10 * dr + inv11 * dc);
                if ((uint)ic < (uint)width && (uint)ir < (uint)height && mask[ir * width + ic] != 0)
                    warped[row * width + col] = 255;
            }
        }
        return GeomRegionFromMask(width, height, warped);
    }

    /// <summary>用仿射矩陣把區域像素映到新位置。先求反矩陣，再從目的像素回推來源做最近鄰。畫布大小不變，轉出畫布的部分切掉。</summary>
    /// <remarks>仿射轉換區域</remarks>
    /// <example>
    /// <code>Vizion.affine_trans_region (Region, RegionAffineTrans, HomMat2D, 'nearest_neighbor')</code>
    /// </example>
    /// <param name="regions">輸入區域，每個物件各自轉換。</param>
    /// <param name="homMat2D">六個係數，依序是第一列三個、第二列三個。九個數時忽略最後一列。</param>
    /// <param name="interpolation">nearest_neighbor 或 constant。區域只走最近鄰。</param>
    /// <returns>轉換後仍有像素的物件。</returns>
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
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            Region warped = AffineRegionCore(region, m00, m01, m02, m10, m11, m12);
            if (warped.Rows.Length > 0)
                objects.Add(warped);
        }
        return objects.ToArray();
    }

    /// <summary>用仿射矩陣轉換單一區域。</summary>
    /// <remarks>仿射轉換區域</remarks>
    /// <example>
    /// <code>Vizion.affine_trans_region (Region, RegionAffineTrans, HomMat2D, 'nearest_neighbor')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="homMat2D">仿射矩陣。</param>
    /// <param name="interpolation">插值方式。</param>
    /// <returns>轉換後的物件集合。</returns>
    public static Region[] AffineTransRegion(Region region, double[] homMat2D, string interpolation) =>
        AffineTransRegion(new[] { region }, homMat2D, interpolation);

    static Region EmptyRegion(Region region) =>
        new(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());

    static Region ShapeTransCore(Region region, int mode)
    {
        if (NativeCore.TryRegionShapeTrans(region, mode, out Region shaped))
            return shaped;
        if (region.Rows.Length == 0)
            return EmptyRegion(region);
        if (mode == 0)
        {
            AxisRectangle box = Bounds(region)[0];
            return CanvasRectangle(region.Width, region.Height, box.Row1, box.Column1, box.Row2, box.Column2);
        }
        if (mode == 2)
        {
            GetRegionPoints(region, out int[] rowPts, out int[] colPts);
            if (rowPts.Length == 0)
                return EmptyRegion(region);
            double cx = colPts[0];
            double cy = rowPts[0];
            double radius = 0;
            if (rowPts.Length > 1)
            {
                cx = 0;
                cy = 0;
                for (int i = 0; i < rowPts.Length; i++)
                {
                    cx += colPts[i];
                    cy += rowPts[i];
                }
                cx /= rowPts.Length;
                cy /= rowPts.Length;
                for (int i = 0; i < rowPts.Length; i++)
                    radius = Math.Max(radius, Math.Sqrt((colPts[i] - cx) * (colPts[i] - cx) + (rowPts[i] - cy) * (rowPts[i] - cy)));
            }
            return CanvasCircle(region.Width, region.Height, RoundInt(cy), RoundInt(cx), RoundInt(radius));
        }
        if (mode == 3)
        {
            InnerCircle(region, out int row, out int column, out double radius);
            if (radius <= 0)
                return EmptyRegion(region);
            return CanvasCircle(region.Width, region.Height, row, column, (int)Math.Floor(radius));
        }
        if (mode == 1)
        {
            GetRegionPoints(region, out int[] rowPts, out int[] colPts);
            if (rowPts.Length < 3)
            {
                AxisRectangle box = Bounds(region)[0];
                return CanvasRectangle(region.Width, region.Height, box.Row1, box.Column1, box.Row2, box.Column2);
            }
            ConvexHull(rowPts, colPts, out double[] hullRows, out double[] hullCols);
            return FillPolygon(region.Width, region.Height, hullRows, hullCols);
        }
        if (mode == 5)
        {
            GetRegionPoints(region, out int[] rowPts, out int[] colPts);
            EquivalentEllipse(rowPts, colPts, out double er, out double ec, out double ra, out double rb, out double phi);
            if (ra < 0.5)
                return EmptyRegion(region);
            return GenEllipse(er, ec, phi, ra, rb, region.Width, region.Height);
        }
        AxisRectangle fallback = Bounds(region)[0];
        return CanvasRectangle(region.Width, region.Height, fallback.Row1, fallback.Column1, fallback.Row2, fallback.Column2);
    }

    static Region CanvasRectangle(int width, int height, int row1, int column1, int row2, int column2)
    {
        if (NativeCore.TryRegionGenRect(row1, column1, row2, column2, width, height, out Region generated))
            return generated;
        var runs = new List<Run>();
        int top = Math.Max(0, Math.Min(height - 1, row1));
        int left = Math.Max(0, Math.Min(width - 1, column1));
        int bottom = Math.Max(0, Math.Min(height - 1, row2));
        int right = Math.Max(0, Math.Min(width - 1, column2));
        if (row2 < row1 || column2 < column1 || bottom < top || right < left)
            return new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        for (int row = top; row <= bottom; row++)
            runs.Add(new Run(row, left, right));
        return FromRuns(width, height, runs);
    }

    static Region CanvasCircle(int width, int height, int row, int column, int radius)
    {
        if (radius < 0)
            radius = 0;
        if (NativeCore.TryRegionGenCircle(row, column, radius, width, height, out Region generated))
            return generated;
        var mask = new byte[width * height];
        int radiusSq = radius * radius;
        for (int r = -radius; r <= radius; r++)
        {
            int y = row + r;
            if ((uint)y >= (uint)height)
                continue;
            for (int x = -radius; x <= radius; x++)
            {
                int c = column + x;
                if ((uint)c < (uint)width && r * r + x * x <= radiusSq)
                    mask[y * width + c] = 255;
            }
        }
        return GeomRegionFromMask(width, height, mask);
    }

    /// <summary>把每個物件換成規則形狀。inner_circle 用距離轉換，半徑無條件捨去。rectangle2 在沒有原生庫時退回外接矩形。</summary>
    /// <remarks>外形轉換</remarks>
    /// <example>
    /// <code>Vizion.shape_trans (Region, RegionTrans, 'rectangle1')</code>
    /// </example>
    /// <param name="regions">輸入物件。</param>
    /// <param name="type">convex、ellipse、outer_circle、inner_circle、rectangle1 或 rectangle2。</param>
    /// <returns>轉換後仍有像素的物件。</returns>
    public static Region[] ShapeTrans(IReadOnlyList<Region> regions, string type)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        int mode = ShapeMode(type);
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            Region shaped = ShapeTransCore(region, mode);
            if (shaped.Rows.Length > 0)
                objects.Add(shaped);
        }
        return objects.ToArray();
    }

    /// <summary>把單一區域換成規則形狀。</summary>
    /// <remarks>外形轉換</remarks>
    /// <example>
    /// <code>Vizion.shape_trans (Region, RegionTrans, 'rectangle1')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="type">目標形狀。</param>
    /// <returns>轉換後的物件集合。</returns>
    public static Region[] ShapeTrans(Region region, string type) => ShapeTrans(new[] { region }, type);

    static (int Row1, int Col1, int Row2, int Col2) GeomBox(Region region)
    {
        AxisRectangle[] boxes = Bounds(region);
        if (boxes.Length == 0)
            return (0, 0, -1, -1);
        return (boxes[0].Row1, boxes[0].Column1, boxes[0].Row2, boxes[0].Column2);
    }

    static Region[] SortedMasks(IReadOnlyList<Region> objects, string sortMode, string order, string axis)
    {
        var items = new List<(Region Mask, int Row1, int Col1, int Row2, int Col2)>();
        foreach (Region region in objects)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(objects));
            var box = GeomBox(region);
            items.Add((region, box.Row1, box.Col1, box.Row2, box.Col2));
        }
        bool reverse = order == "false";

        int CompareRow((Region Mask, int Row1, int Col1, int Row2, int Col2) left, (Region Mask, int Row1, int Col1, int Row2, int Col2) right)
        {
            int byRow = left.Row1.CompareTo(right.Row1);
            return byRow != 0 ? byRow : left.Col1.CompareTo(right.Col1);
        }
        int CompareCol((Region Mask, int Row1, int Col1, int Row2, int Col2) left, (Region Mask, int Row1, int Col1, int Row2, int Col2) right)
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
        var byColumn = new List<Region>();
        foreach (var column in columns)
        {
            column.Sort((left, right) => reverse ? right.Row1.CompareTo(left.Row1) : left.Row1.CompareTo(right.Row1));
            byColumn.AddRange(column.Select(entry => entry.Mask));
        }
        return byColumn.ToArray();
    }

    /// <summary>依位置排序區域。character 會把同一列重疊超過一半的物件排成一行，再由左到右。upper_left 與 first_point 都用外接矩形左上角。</summary>
    /// <remarks>排序區域</remarks>
    /// <example>
    /// <code>Vizion.sort_region (Regions, SortedRegions, 'character', 'true', 'row')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="sortMode">character、upper_left 或 first_point。</param>
    /// <param name="order">true 由小到大，false 反過來。</param>
    /// <param name="rowOrCol">先比列或先比行。</param>
    /// <returns>排序後的物件。</returns>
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

    /// <summary>用矩形裁切區域。矩形外的像素清掉。裁完是空的物件會去掉。</summary>
    /// <remarks>裁切區域</remarks>
    /// <example>
    /// <code>Vizion.clip_region (Region, RegionClipped, 10, 10, 100, 100)</code>
    /// </example>
    /// <param name="regions">輸入物件。</param>
    /// <param name="row1">上邊界，含。</param>
    /// <param name="column1">左邊界，含。</param>
    /// <param name="row2">下邊界，含。</param>
    /// <param name="column2">右邊界，含。</param>
    /// <returns>裁切後仍有像素的物件。</returns>
    public static Region[] ClipRegion(IReadOnlyList<Region> regions, int row1, int column1, int row2, int column2)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("矩形座標不正確");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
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
            if (row2 < 0 || column2 < 0 || row1 >= height || column1 >= width)
                continue;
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

    /// <summary>用矩形裁切單一區域。</summary>
    /// <remarks>裁切區域</remarks>
    /// <example>
    /// <code>Vizion.clip_region (Region, RegionClipped, 10, 10, 100, 100)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row1">上。</param>
    /// <param name="column1">左。</param>
    /// <param name="row2">下。</param>
    /// <param name="column2">右。</param>
    /// <returns>裁切後的物件集合。</returns>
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

    /// <summary>產生旋轉矩形。Phi 為 0 時 Length1 沿水平方向。正角度在畫面上順時針。尺寸對齊傳入影像，否則用 640×480。</summary>
    /// <remarks>產生旋轉矩形</remarks>
    /// <example>
    /// <code>Vizion.gen_rectangle2 (Rectangle, 100, 150, 0, 40, 15)</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">長邊角度，弳度。</param>
    /// <param name="length1">角度方向的半長。</param>
    /// <param name="length2">垂直方向的半長。</param>
    /// <returns>旋轉矩形區域。</returns>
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

    /// <summary>在預設畫布上產生旋轉矩形。</summary>
    /// <remarks>產生旋轉矩形</remarks>
    /// <example>
    /// <code>Vizion.gen_rectangle2 (Rectangle, 100, 150, 0, 40, 15)</code>
    /// </example>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">角度。</param>
    /// <param name="length1">半長。</param>
    /// <param name="length2">半寬。</param>
    /// <returns>旋轉矩形區域。</returns>
    public static Region GenRectangle2(double row, double column, double phi, double length1, double length2) =>
        GenRectangle2(null, row, column, phi, length1, length2);

    static Region GenEllipse(double row, double column, double phi, double radius1, double radius2, int width, int height)
    {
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

    /// <summary>產生實心橢圓。半徑四捨五入成像素，正角度在畫面上順時針。</summary>
    /// <remarks>產生橢圓</remarks>
    /// <example>
    /// <code>Vizion.gen_ellipse (Ellipse, 120, 160, 0, 40, 20)</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">第一軸角度，弳度。</param>
    /// <param name="radius1">第一軸半徑。</param>
    /// <param name="radius2">第二軸半徑。</param>
    /// <returns>橢圓區域。</returns>
    public static Region GenEllipse(ImageBuffer? canvas, double row, double column, double phi, double radius1, double radius2)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        if (radius1 <= 0 || radius2 <= 0)
            throw new ArgumentOutOfRangeException(nameof(radius1), "半徑必須大於 0");
        return GenEllipse(row, column, phi, radius1, radius2, width, height);
    }

    /// <summary>在預設畫布上產生橢圓。</summary>
    /// <remarks>產生橢圓</remarks>
    /// <example>
    /// <code>Vizion.gen_ellipse (Ellipse, 120, 160, 0, 40, 20)</code>
    /// </example>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">角度。</param>
    /// <param name="radius1">第一軸半徑。</param>
    /// <param name="radius2">第二軸半徑。</param>
    /// <returns>橢圓區域。</returns>
    public static Region GenEllipse(double row, double column, double phi, double radius1, double radius2) =>
        GenEllipse(null, row, column, phi, radius1, radius2);

    /// <summary>讀出區域裡的像素座標。依列再依行排列。多個物件會先合併。</summary>
    /// <remarks>區域像素座標</remarks>
    /// <example>
    /// <code>Vizion.get_region_points (Region, Rows, Columns)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="rows">前景的列。</param>
    /// <param name="columns">前景的行。</param>
    public static void GetRegionPoints(Region region, out int[] rows, out int[] columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (NativeCore.TryRegionEnumeratePoints(region, out rows, out columns))
            return;
        var rowList = new List<int>();
        var colList = new List<int>();
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            int start = region.Columns[i];
            for (int step = 0; step < region.Lengths[i]; step++)
            {
                rowList.Add(row);
                colList.Add(start + step);
            }
        }
        rows = rowList.ToArray();
        columns = colList.ToArray();
    }

    /// <summary>讀出多個物件合併後的像素座標。</summary>
    /// <remarks>區域像素座標</remarks>
    /// <example>
    /// <code>Vizion.get_region_points (Region, Rows, Columns)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="rows">前景的列。</param>
    /// <param name="columns">前景的行。</param>
    public static void GetRegionPoints(IReadOnlyList<Region> regions, out int[] rows, out int[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
        {
            rows = Array.Empty<int>();
            columns = Array.Empty<int>();
            return;
        }
        GetRegionPoints(Union(regions), out rows, out columns);
    }

    static Region FillPolygon(int width, int height, double[] rowPts, double[] colPts)
    {
        if (rowPts.Length != colPts.Length || rowPts.Length < 3)
            throw new ArgumentException("Rows 和 Columns 至少要三個，而且長度要相同");
        if (NativeCore.TryRegionFillPolygon(rowPts, colPts, width, height, out Region region))
            return region;
        var roundedRows = new double[rowPts.Length];
        var roundedCols = new double[colPts.Length];
        for (int i = 0; i < rowPts.Length; i++)
        {
            roundedRows[i] = RoundInt(rowPts[i]);
            roundedCols[i] = RoundInt(colPts[i]);
        }
        var mask = new byte[width * height];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (PointInPolygon(y, x, roundedRows, roundedCols))
                    mask[y * width + x] = 255;
            }
        }
        return GeomRegionFromMask(width, height, mask);
    }

    static bool OnSegment(double row, double col, double r0, double c0, double r1, double c1)
    {
        double cross = (c1 - c0) * (row - r0) - (r1 - r0) * (col - c0);
        if (Math.Abs(cross) > 1e-6)
            return false;
        double dot = (col - c0) * (col - c1) + (row - r0) * (row - r1);
        return dot <= 1e-6;
    }

    static bool PointInPolygon(double row, double col, double[] rows, double[] cols)
    {
        bool inside = false;
        for (int i = 0; i < rows.Length; i++)
        {
            int j = (i + 1) % rows.Length;
            if (OnSegment(row, col, rows[i], cols[i], rows[j], cols[j]))
                return true;
            if ((rows[i] > row) != (rows[j] > row))
            {
                double at = cols[i] + (row - rows[i]) * (cols[j] - cols[i]) / (rows[j] - rows[i]);
                if (col < at)
                    inside = !inside;
            }
        }
        return inside;
    }

    /// <summary>用多邊形頂點產生區域。至少三個點。尺寸對齊傳入影像。</summary>
    /// <remarks>多邊形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon (Region, [10, 10, 40], [10, 50, 30])</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="rows">頂點的列。</param>
    /// <param name="columns">頂點的行。</param>
    /// <returns>填滿的多邊形。</returns>
    public static Region GenRegionPolygon(ImageBuffer? canvas, double[] rows, double[] columns)
    {
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        var (width, height) = CanvasSize(canvas, 0, 0);
        return FillPolygon(width, height, rows, columns);
    }

    /// <summary>在預設畫布上用多邊形產生區域。</summary>
    /// <remarks>多邊形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon (Region, [10, 10, 40], [10, 50, 30])</code>
    /// </example>
    /// <param name="rows">頂點的列。</param>
    /// <param name="columns">頂點的行。</param>
    /// <returns>填滿的多邊形。</returns>
    public static Region GenRegionPolygon(double[] rows, double[] columns) =>
        GenRegionPolygon(null, rows, columns);

    /// <summary>把區域切成矩形格子。沒有像素的格子會丟掉。寬高是每一格的像素數。</summary>
    /// <remarks>矩形分割</remarks>
    /// <example>
    /// <code>Vizion.partition_rectangle (Region, Partitioned, 20, 20)</code>
    /// </example>
    /// <param name="regions">輸入物件，每個物件各自切。</param>
    /// <param name="tileWidth">每一塊的寬。</param>
    /// <param name="tileHeight">每一塊的高。</param>
    /// <returns>切出來的小塊。</returns>
    public static Region[] PartitionRectangle(IReadOnlyList<Region> regions, int tileWidth, int tileHeight)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (tileWidth < 1 || tileHeight < 1)
            throw new ArgumentException("格子的寬高至少要 1");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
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
                        Buffer.BlockCopy(mask, dst, piece, dst, tileW);
                    }
                    objects.Add(GeomRegionFromMask(width, height, piece));
                }
            }
        }
        return objects.ToArray();
    }

    /// <summary>把單一區域切成矩形格子。</summary>
    /// <remarks>矩形分割</remarks>
    /// <example>
    /// <code>Vizion.partition_rectangle (Region, Partitioned, 20, 20)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="tileWidth">每一塊的寬。</param>
    /// <param name="tileHeight">每一塊的高。</param>
    /// <returns>切出來的小塊。</returns>
    public static Region[] PartitionRectangle(Region region, int tileWidth, int tileHeight) =>
        PartitionRectangle(new[] { region }, tileWidth, tileHeight);

    /// <summary>依給定的列、行產生點區域。越界的點略過。所有點合成一個區域。</summary>
    /// <remarks>點區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_points (Region, [1, 2], [3, 4])</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="rows">列。</param>
    /// <param name="columns">行。</param>
    /// <returns>點組成的區域。</returns>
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

    /// <summary>在預設畫布上產生點區域。</summary>
    /// <remarks>點區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_points (Region, [1, 2], [3, 4])</code>
    /// </example>
    /// <param name="rows">列。</param>
    /// <param name="columns">行。</param>
    /// <returns>點組成的區域。</returns>
    public static Region GenRegionPoints(int[] rows, int[] columns) =>
        GenRegionPoints(null, rows, columns);

    static void Plot(byte[] mask, int width, int height, int row, int col)
    {
        if ((uint)row < (uint)height && (uint)col < (uint)width)
            mask[row * width + col] = 255;
    }

    static Region LineFallback(int beginRow, int beginCol, int endRow, int endCol, int width, int height)
    {
        var mask = new byte[width * height];
        int row = beginRow;
        int col = beginCol;
        int drow = Math.Abs(endRow - beginRow);
        int dcol = Math.Abs(endCol - beginCol);
        int srow = beginRow < endRow ? 1 : -1;
        int scol = beginCol < endCol ? 1 : -1;
        int err = dcol - drow;
        while (true)
        {
            Plot(mask, width, height, row, col);
            if (row == endRow && col == endCol)
                break;
            int twice = err * 2;
            if (twice > -drow)
            {
                err -= drow;
                col += scol;
            }
            if (twice < dcol)
            {
                err += dcol;
                row += srow;
            }
        }
        return GeomRegionFromMask(width, height, mask);
    }

    /// <summary>產生一像素寬的線段。用 Bresenham 走格子，超出影像的部分裁掉。</summary>
    /// <remarks>線段區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_line (Region, 0, 0, 10, 0)</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="beginRow">起點列。</param>
    /// <param name="beginCol">起點行。</param>
    /// <param name="endRow">終點列。</param>
    /// <param name="endCol">終點行。</param>
    /// <returns>線段區域。</returns>
    public static Region GenRegionLine(ImageBuffer? canvas, int beginRow, int beginCol, int endRow, int endCol)
    {
        var (width, height) = CanvasSize(canvas, 0, 0);
        if (NativeCore.TryRegionGenLine(beginRow, beginCol, endRow, endCol, width, height, out Region region))
            return region;
        return LineFallback(beginRow, beginCol, endRow, endCol, width, height);
    }

    /// <summary>在預設畫布上產生線段。</summary>
    /// <remarks>線段區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_line (Region, 0, 0, 10, 0)</code>
    /// </example>
    /// <param name="beginRow">起點列。</param>
    /// <param name="beginCol">起點行。</param>
    /// <param name="endRow">終點列。</param>
    /// <param name="endCol">終點行。</param>
    /// <returns>線段區域。</returns>
    public static Region GenRegionLine(int beginRow, int beginCol, int endRow, int endCol) =>
        GenRegionLine(null, beginRow, beginCol, endRow, endCol);

    /// <summary>測試點是否在區域內。多個物件先合併。座標會四捨五入。超出影像算不在裡面。</summary>
    /// <remarks>點是否在區域內</remarks>
    /// <example>
    /// <code>Vizion.test_region_point (Regions, 5, 0, IsInside)</code>
    /// </example>
    /// <param name="regions">區域或物件集合。</param>
    /// <param name="rows">要測的列，可以是多個。</param>
    /// <param name="columns">要測的行，長度要和列相同。</param>
    /// <returns>每個點 1 表示在裡面，0 表示不在。</returns>
    public static int[] TestRegionPoint(IReadOnlyList<Region> regions, double[] rows, double[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length != columns.Length || rows.Length == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        if (regions.Count == 0)
            return new int[rows.Length];
        Region union = Union(regions);
        var queryRows = new int[rows.Length];
        var queryCols = new int[columns.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            queryRows[i] = (int)Math.Round(rows[i]);
            queryCols[i] = (int)Math.Round(columns[i]);
        }
        if (NativeCore.TryRegionTestPoints(union, queryRows, queryCols, out int[] flags))
            return flags;
        flags = new int[rows.Length];
        for (int i = 0; i < rows.Length; i++)
            flags[i] = Contains(union, queryRows[i], queryCols[i]);
        return flags;
    }

    /// <summary>測試點是否在單一區域內。</summary>
    /// <remarks>點是否在區域內</remarks>
    /// <example>
    /// <code>Vizion.test_region_point (Regions, 5, 0, IsInside)</code>
    /// </example>
    /// <param name="region">區域。</param>
    /// <param name="rows">列。</param>
    /// <param name="columns">行。</param>
    /// <returns>每個點是否在裡面。</returns>
    public static int[] TestRegionPoint(Region region, double[] rows, double[] columns) =>
        TestRegionPoint(new[] { region }, rows, columns);

    static Region TransposeFallback(Region region, double originRow, double originCol)
    {
        var mask = new byte[region.Width * region.Height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            int start = region.Columns[i];
            for (int step = 0; step < region.Lengths[i]; step++)
            {
                int col = start + step;
                int nr = (int)Math.Round(originRow + col - originCol);
                int nc = (int)Math.Round(originCol + row - originRow);
                Plot(mask, region.Width, region.Height, nr, nc);
            }
        }
        return GeomRegionFromMask(region.Width, region.Height, mask);
    }

    /// <summary>對一條斜軸做轉置。點 (r, c) 會跑到 (Row + c − Column, Column + r − Row)。軸是 (0, 0) 時，列和行對調。轉出影像的點會被丟掉。</summary>
    /// <remarks>對角轉置區域</remarks>
    /// <example>
    /// <code>Vizion.transpose_region (Region, Transposed, 0, 0)</code>
    /// </example>
    /// <param name="regions">輸入物件，每個各自轉置。</param>
    /// <param name="row">對角軸通過的列。</param>
    /// <param name="column">對角軸通過的行。</param>
    /// <returns>轉置後仍有像素的物件。</returns>
    public static Region[] TransposeRegion(IReadOnlyList<Region> regions, double row, double column)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            Region next = NativeCore.TryRegionTranspose(region, row, column, out Region native)
                ? native
                : TransposeFallback(region, row, column);
            if (next.Rows.Length > 0)
                objects.Add(next);
        }
        return objects.ToArray();
    }

    /// <summary>對單一區域做對角轉置。</summary>
    /// <remarks>對角轉置區域</remarks>
    /// <example>
    /// <code>Vizion.transpose_region (Region, Transposed, 0, 0)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row">軸的列。</param>
    /// <param name="column">軸的行。</param>
    /// <returns>轉置後的物件集合。</returns>
    public static Region[] TransposeRegion(Region region, double row, double column) =>
        TransposeRegion(new[] { region }, row, column);

    /// <summary>產生格線區域。lines 把間距上的橫線和直線畫成一個區域。rects 每一格是獨立物件，最後一格不滿也會留下。間距與寬高至少是 1。</summary>
    /// <remarks>格線區域</remarks>
    /// <example>
    /// <code>Vizion.gen_grid_region (RegionGrid, 10, 10, 'lines', 80, 60)</code>
    /// </example>
    /// <param name="rowSteps">列方向的間距。</param>
    /// <param name="columnSteps">行方向的間距。</param>
    /// <param name="type">lines 或 rects。</param>
    /// <param name="width">影像寬。</param>
    /// <param name="height">影像高。</param>
    /// <returns>格線或格子物件。</returns>
    public static Region[] GenGridRegion(int rowSteps, int columnSteps, string type, int width, int height)
    {
        if (rowSteps < 1 || columnSteps < 1 || width < 1 || height < 1)
            throw new ArgumentException("間距和寬高至少要 1");
        string kind = (type ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind == "lines")
        {
            if (NativeCore.TryRegionGenGridLines(rowSteps, columnSteps, width, height, out Region grid))
                return new[] { grid };
            var mask = new byte[width * height];
            for (int row = 0; row < height; row += rowSteps)
            {
                for (int col = 0; col < width; col++)
                    mask[row * width + col] = 255;
            }
            for (int col = 0; col < width; col += columnSteps)
            {
                for (int row = 0; row < height; row++)
                    mask[row * width + col] = 255;
            }
            return new[] { GeomRegionFromMask(width, height, mask) };
        }
        if (kind != "rects")
            throw new ArgumentException("Type 只能是 lines 或 rects");
        var objects = new List<Region>();
        for (int row = 0; row < height; row += rowSteps)
        {
            for (int col = 0; col < width; col += columnSteps)
            {
                int row2 = Math.Min(height - 1, row + rowSteps - 1);
                int col2 = Math.Min(width - 1, col + columnSteps - 1);
                objects.Add(CanvasRectangle(width, height, row, col, row2, col2));
            }
        }
        return objects.ToArray();
    }

    /// <summary>讀出區域的水平線段。同一列上連續的像素合成一段。多個物件會先合併。結束行含在內。</summary>
    /// <remarks>讀出區域行程</remarks>
    /// <example>
    /// <code>Vizion.get_region_runs (Region, Row, ColumnBegin, ColumnEnd)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="rows">每一段的列。</param>
    /// <param name="columnBegin">每一段的起始行。</param>
    /// <param name="columnEnd">每一段的結束行，含。</param>
    public static void GetRegionRuns(Region region, out int[] rows, out int[] columnBegin, out int[] columnEnd)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        rows = (int[])region.Rows.Clone();
        columnBegin = (int[])region.Columns.Clone();
        columnEnd = new int[region.Rows.Length];
        for (int i = 0; i < region.Rows.Length; i++)
            columnEnd[i] = region.Columns[i] + region.Lengths[i] - 1;
    }

    /// <summary>讀出多個物件合併後的水平線段。</summary>
    /// <remarks>讀出區域行程</remarks>
    /// <example>
    /// <code>Vizion.get_region_runs (Region, Row, ColumnBegin, ColumnEnd)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="rows">每一段的列。</param>
    /// <param name="columnBegin">起始行。</param>
    /// <param name="columnEnd">結束行，含。</param>
    public static void GetRegionRuns(IReadOnlyList<Region> regions, out int[] rows, out int[] columnBegin, out int[] columnEnd)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
        {
            rows = Array.Empty<int>();
            columnBegin = Array.Empty<int>();
            columnEnd = Array.Empty<int>();
            return;
        }
        GetRegionRuns(Union(regions), out rows, out columnBegin, out columnEnd);
    }

    /// <summary>用水平線段畫區域。三段的長度要相同。結束行含在內。超出影像的部分會切掉。若結束小於開始會對調。</summary>
    /// <remarks>用行程產生區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_runs (Region, Row, ColumnBegin, ColumnEnd)</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="rows">每一段的列。</param>
    /// <param name="columnBegin">起始行。</param>
    /// <param name="columnEnd">結束行，含。</param>
    /// <returns>畫出來的區域。</returns>
    public static Region GenRegionRuns(ImageBuffer? canvas, int[] rows, int[] columnBegin, int[] columnEnd)
    {
        if (rows == null || columnBegin == null || columnEnd == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length == 0 || rows.Length != columnBegin.Length || rows.Length != columnEnd.Length)
            throw new ArgumentException("Row、ColumnBegin、ColumnEnd 的長度要相同，而且不能是空的");
        var (width, height) = CanvasSize(canvas, 0, 0);
        if (NativeCore.TryRegionFromRuns(rows, columnBegin, columnEnd, width, height, out Region region))
            return region;
        var mask = new byte[width * height];
        for (int i = 0; i < rows.Length; i++)
        {
            int row = rows[i];
            int begin = columnBegin[i];
            int end = columnEnd[i];
            if (end < begin)
                (begin, end) = (end, begin);
            if ((uint)row >= (uint)height)
                continue;
            int left = Math.Max(0, begin);
            int right = Math.Min(width - 1, end);
            for (int col = left; col <= right; col++)
                mask[row * width + col] = 255;
        }
        return GeomRegionFromMask(width, height, mask);
    }

    /// <summary>在預設畫布上用水平線段畫區域。</summary>
    /// <remarks>用行程產生區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_runs (Region, Row, ColumnBegin, ColumnEnd)</code>
    /// </example>
    /// <param name="rows">每一段的列。</param>
    /// <param name="columnBegin">起始行。</param>
    /// <param name="columnEnd">結束行，含。</param>
    /// <returns>畫出來的區域。</returns>
    public static Region GenRegionRuns(int[] rows, int[] columnBegin, int[] columnEnd) =>
        GenRegionRuns(null, rows, columnBegin, columnEnd);

    /// <summary>依每個物件自己的外接矩形邊距裁切。四個邊距不能是負的。切完沒有像素的物件會去掉。</summary>
    /// <remarks>相對裁切區域</remarks>
    /// <example>
    /// <code>Vizion.clip_region_rel (Region, RegionClipped, 2, 2, 5, 5)</code>
    /// </example>
    /// <param name="regions">輸入物件。</param>
    /// <param name="top">從外接矩形上方去掉的列數。</param>
    /// <param name="bottom">從下方去掉的列數。</param>
    /// <param name="left">從左方去掉的行數。</param>
    /// <param name="right">從右方去掉的行數。</param>
    /// <returns>裁切後仍有像素的物件。</returns>
    public static Region[] ClipRegionRel(IReadOnlyList<Region> regions, int top, int bottom, int left, int right)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (top < 0 || bottom < 0 || left < 0 || right < 0)
            throw new ArgumentException("邊距不能是負的");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            if (region.Rows.Length == 0)
                continue;
            AxisRectangle box = Bounds(region)[0];
            int row1 = box.Row1 + top;
            int row2 = box.Row2 - bottom;
            int col1 = box.Column1 + left;
            int col2 = box.Column2 - right;
            if (row2 < row1 || col2 < col1)
                continue;
            Region[] clipped = ClipRegion(region, row1, col1, row2, col2);
            objects.AddRange(clipped);
        }
        return objects.ToArray();
    }

    /// <summary>依外接矩形邊距裁切單一區域。</summary>
    /// <remarks>相對裁切區域</remarks>
    /// <example>
    /// <code>Vizion.clip_region_rel (Region, RegionClipped, 2, 2, 5, 5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="top">上邊距。</param>
    /// <param name="bottom">下邊距。</param>
    /// <param name="left">左邊距。</param>
    /// <param name="right">右邊距。</param>
    /// <returns>裁切後的物件集合。</returns>
    public static Region[] ClipRegionRel(Region region, int top, int bottom, int left, int right) =>
        ClipRegionRel(new[] { region }, top, bottom, left, right);

    /// <summary>找區域裡最大的內切圓。用歐氏距離轉換找離背景最遠的點。有多個一樣大時，取掃描時遇到的第一個。空區域會失敗。多個物件會先合併。</summary>
    /// <remarks>最大內切圓</remarks>
    /// <example>
    /// <code>Vizion.inner_circle (Region, Row, Column, Radius)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。</param>
    public static void InnerCircle(Region region, out int row, out int column, out double radius)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (region.Rows.Length == 0)
            throw new ArgumentException("區域是空的");
        if (NativeCore.TryRegionInnerCircle(region, out row, out column, out radius))
            return;
        var mask = RegionToBin(region, 255, 0).Pixels;
        double best = -1;
        row = 0;
        column = 0;
        radius = 0;
        for (int r = 0; r < region.Height; r++)
        {
            for (int c = 0; c < region.Width; c++)
            {
                if (mask[r * region.Width + c] == 0)
                    continue;
                double nearest = region.Width + region.Height;
                for (int y = 0; y < region.Height; y++)
                {
                    for (int x = 0; x < region.Width; x++)
                    {
                        if (mask[y * region.Width + x] != 0)
                            continue;
                        double dist = Math.Sqrt((r - y) * (r - y) + (c - x) * (c - x));
                        if (dist < nearest)
                            nearest = dist;
                    }
                }
                if (nearest > best)
                {
                    best = nearest;
                    row = r;
                    column = c;
                    radius = nearest;
                }
            }
        }
        if (best < 0)
            throw new ArgumentException("區域是空的");
    }

    /// <summary>找多個物件合併後的最大內切圓。</summary>
    /// <remarks>最大內切圓</remarks>
    /// <example>
    /// <code>Vizion.inner_circle (Region, Row, Column, Radius)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。</param>
    public static void InnerCircle(IReadOnlyList<Region> regions, out int row, out int column, out double radius)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        InnerCircle(Union(regions), out row, out column, out radius);
    }

    static void ConvexHull(int[] rows, int[] columns, out double[] hullRows, out double[] hullCols)
    {
        int n = rows.Length;
        var order = Enumerable.Range(0, n).ToArray();
        Array.Sort(order, (left, right) =>
        {
            int byCol = columns[left].CompareTo(columns[right]);
            return byCol != 0 ? byCol : rows[left].CompareTo(rows[right]);
        });
        var hr = new List<double>();
        var hc = new List<double>();
        foreach (int index in order)
        {
            double px = columns[index];
            double py = rows[index];
            while (hr.Count >= 2)
            {
                double ax = hc[^2];
                double ay = hr[^2];
                double bx = hc[^1];
                double by = hr[^1];
                if ((bx - ax) * (py - ay) - (by - ay) * (px - ax) <= 0)
                {
                    hr.RemoveAt(hr.Count - 1);
                    hc.RemoveAt(hc.Count - 1);
                }
                else
                    break;
            }
            hr.Add(py);
            hc.Add(px);
        }
        int lower = hr.Count;
        for (int i = n - 2; i >= 0; i--)
        {
            double px = columns[order[i]];
            double py = rows[order[i]];
            while (hr.Count > lower)
            {
                double ax = hc[^2];
                double ay = hr[^2];
                double bx = hc[^1];
                double by = hr[^1];
                if ((bx - ax) * (py - ay) - (by - ay) * (px - ax) <= 0)
                {
                    hr.RemoveAt(hr.Count - 1);
                    hc.RemoveAt(hc.Count - 1);
                }
                else
                    break;
            }
            hr.Add(py);
            hc.Add(px);
        }
        if (hr.Count > 1)
        {
            hr.RemoveAt(hr.Count - 1);
            hc.RemoveAt(hc.Count - 1);
        }
        hullRows = hr.ToArray();
        hullCols = hc.ToArray();
    }

    static void EquivalentEllipse(int[] rows, int[] columns, out double row, out double column, out double ra, out double rb, out double phi)
    {
        double m00 = rows.Length;
        row = 0;
        column = 0;
        ra = 0;
        rb = 0;
        phi = 0;
        if (m00 <= 0)
            return;
        double m10 = 0, m01 = 0, m20 = 0, m02 = 0, m11 = 0;
        for (int i = 0; i < rows.Length; i++)
        {
            double r = rows[i];
            double c = columns[i];
            m10 += c;
            m01 += r;
            m20 += c * c;
            m02 += r * r;
            m11 += c * r;
        }
        column = m10 / m00;
        row = m01 / m00;
        double mu20 = m20 / m00 - column * column;
        double mu02 = m02 / m00 - row * row;
        double mu11 = m11 / m00 - column * row;
        double spread = Math.Sqrt((mu20 - mu02) * (mu20 - mu02) + 4.0 * mu11 * mu11);
        double major = Math.Max(0, (mu20 + mu02 + spread) / m00);
        double minor = Math.Max(0, (mu20 + mu02 - spread) / m00);
        phi = mu20 + mu02 < 1e-6 ? 0 : 0.5 * Math.Atan2(2.0 * mu11, mu20 - mu02);
        ra = Math.Sqrt(2.0 * major);
        rb = Math.Sqrt(2.0 * minor);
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
