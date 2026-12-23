namespace Vizion;

public static partial class Operators
{
    const int FillShift = 16;
    const int FillOne = 1 << FillShift;

    sealed class FillEdge
    {
        public int Y0;
        public int Y1;
        public long X;
        public long Dx;
        public int Next = -1;
    }

    static int FillRound(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException(name + " 必須是數字");
        if (value > int.MaxValue - 1.0 || value < int.MinValue + 1.0)
            throw new ArgumentException(name + " 超出範圍");
        return (int)Math.Round(value, MidpointRounding.ToEven);
    }

    static int FillWhole(double value, string name)
    {
        int rounded = FillRound(value, name);
        return rounded;
    }

    static (int Width, int Height) FillCanvas(ImageBuffer? image)
    {
        if (image != null)
            return (image.Width, image.Height);
        return (640, 480);
    }

    static void FillRequire(double[] rows, double[] columns, int least, string message)
    {
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length != columns.Length || rows.Length < least)
            throw new ArgumentException(message);
    }

    static void FillGrow(double[] rows, double[] columns, ref int width, ref int height)
    {
        double maxRow = rows[0];
        double maxCol = columns[0];
        for (int i = 0; i < rows.Length; i++)
        {
            if (double.IsNaN(rows[i]) || double.IsInfinity(rows[i]) || double.IsNaN(columns[i]) || double.IsInfinity(columns[i]))
                throw new ArgumentException("多邊形座標必須是數字");
            if (rows[i] > maxRow)
                maxRow = rows[i];
            if (columns[i] > maxCol)
                maxCol = columns[i];
        }
        if (maxRow > int.MaxValue - 2.0 || maxCol > int.MaxValue - 2.0)
            throw new ArgumentException("多邊形座標超出範圍");
        int needHeight = (int)Math.Ceiling(maxRow) + 1;
        int needWidth = (int)Math.Ceiling(maxCol) + 1;
        if (needHeight > height)
            height = needHeight;
        if (needWidth > width)
            width = needWidth;
        if (width < 1 || height < 1 || width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
    }

    static bool FillClip(int width, int height, ref int x1, ref int y1, ref int x2, ref int y2)
    {
        if (width <= 0 || height <= 0)
            return false;
        long right = width - 1;
        long bottom = height - 1;
        long px1 = x1;
        long py1 = y1;
        long px2 = x2;
        long py2 = y2;
        int c1 = (px1 < 0 ? 1 : 0) + (px1 > right ? 2 : 0) + (py1 < 0 ? 4 : 0) + (py1 > bottom ? 8 : 0);
        int c2 = (px2 < 0 ? 1 : 0) + (px2 > right ? 2 : 0) + (py2 < 0 ? 4 : 0) + (py2 > bottom ? 8 : 0);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            if ((c1 & 12) != 0)
            {
                if (py2 == py1)
                    return false;
                long a = c1 < 8 ? 0 : bottom;
                px1 += (long)((double)(a - py1) * (px2 - px1) / (py2 - py1));
                py1 = a;
                c1 = (px1 < 0 ? 1 : 0) + (px1 > right ? 2 : 0);
            }
            if ((c2 & 12) != 0)
            {
                if (py2 == py1)
                    return false;
                long a = c2 < 8 ? 0 : bottom;
                px2 += (long)((double)(a - py2) * (px2 - px1) / (py2 - py1));
                py2 = a;
                c2 = (px2 < 0 ? 1 : 0) + (px2 > right ? 2 : 0);
            }
            if ((c1 & c2) == 0 && (c1 | c2) != 0)
            {
                if (c1 != 0)
                {
                    if (px2 == px1)
                        return false;
                    long a = c1 == 1 ? 0 : right;
                    py1 += (long)((double)(a - px1) * (py2 - py1) / (px2 - px1));
                    px1 = a;
                }
                if (c2 != 0)
                {
                    if (px2 == px1)
                        return false;
                    long a = c2 == 1 ? 0 : right;
                    py2 += (long)((double)(a - px2) * (py2 - py1) / (px2 - px1));
                    px2 = a;
                }
            }
            c1 = (px1 < 0 ? 1 : 0) + (px1 > right ? 2 : 0) + (py1 < 0 ? 4 : 0) + (py1 > bottom ? 8 : 0);
            c2 = (px2 < 0 ? 1 : 0) + (px2 > right ? 2 : 0) + (py2 < 0 ? 4 : 0) + (py2 > bottom ? 8 : 0);
        }
        x1 = (int)px1;
        y1 = (int)py1;
        x2 = (int)px2;
        y2 = (int)py2;
        return (c1 | c2) == 0;
    }

    static void FillDrawLine(byte[] mask, int width, int height, int x1, int y1, int x2, int y2)
    {
        if ((uint)x1 >= (uint)width || (uint)y1 >= (uint)height || (uint)x2 >= (uint)width || (uint)y2 >= (uint)height)
        {
            if (!FillClip(width, height, ref x1, ref y1, ref x2, ref y2))
                return;
        }
        int deltaX = 1;
        int deltaY = 1;
        int dx = x2 - x1;
        int dy = y2 - y1;
        if (dx < 0)
        {
            dx = -dx;
            dy = -dy;
            x1 = x2;
            y1 = y2;
        }
        if (dy < 0)
        {
            dy = -dy;
            deltaY = -1;
        }
        bool vert = dy > dx;
        if (vert)
        {
            (dx, dy) = (dy, dx);
            (deltaX, deltaY) = (deltaY, deltaX);
        }
        int err = dx - (dy + dy);
        int plusDelta = dx + dx;
        int minusDelta = -(dy + dy);
        int minusShift = deltaX;
        int plusShift = 0;
        int minusStep = 0;
        int plusStep = deltaY;
        int count = dx + 1;
        if (vert)
        {
            (plusStep, plusShift) = (plusShift, plusStep);
            (minusStep, minusShift) = (minusShift, minusStep);
        }
        int x = x1;
        int y = y1;
        for (int step = 0; step < count; step++)
        {
            if ((uint)x < (uint)width && (uint)y < (uint)height)
                mask[y * width + x] = 255;
            int bit = err < 0 ? -1 : 0;
            err += minusDelta + (plusDelta & bit);
            x += minusShift + (plusShift & bit);
            y += minusStep + (plusStep & bit);
        }
    }

    static void FillPolyMask(byte[] mask, int width, int height, int[] cols, int[] rows)
    {
        int count = rows.Length;
        if (count < 3)
            return;
        var edges = new List<FillEdge>(count);
        long pt0x = (long)cols[count - 1] << FillShift;
        int pt0y = rows[count - 1];
        for (int index = 0; index < count; index++)
        {
            long pt1x = (long)cols[index] << FillShift;
            int pt1y = rows[index];
            int t0x = (int)((pt0x + (FillOne >> 1)) >> FillShift);
            int t1x = (int)((pt1x + (FillOne >> 1)) >> FillShift);
            int t0y = pt0y;
            int t1y = pt1y;
            long pt0cx = pt0x;
            int pt0cy = pt0y;
            long pt1cx = pt1x;
            int pt1cy = pt1y;
            FillDrawLine(mask, width, height, t0x, t0y, t1x, t1y);
            if ((uint)t0x >= (uint)width || (uint)t1x >= (uint)width || (uint)t0y >= (uint)height || (uint)t1y >= (uint)height)
            {
                FillClip(width, height, ref t0x, ref t0y, ref t1x, ref t1y);
                if (t0y != t1y)
                {
                    pt0cy = t0y;
                    pt1cy = t1y;
                }
            }
            pt0cx = (long)t0x << FillShift;
            pt1cx = (long)t1x << FillShift;
            if (pt0y != pt1y)
            {
                long dx = (pt1cx - pt0cx) / (pt1cy - pt0cy);
                var edge = new FillEdge { Dx = dx };
                if (pt0y < pt1y)
                {
                    edge.Y0 = pt0y;
                    edge.Y1 = pt1y;
                    edge.X = pt0cx + (pt0y - pt0cy) * dx;
                }
                else
                {
                    edge.Y0 = pt1y;
                    edge.Y1 = pt0y;
                    edge.X = pt1cx + (pt1y - pt1cy) * dx;
                }
                edges.Add(edge);
            }
            pt0x = pt1x;
            pt0y = pt1y;
        }
        if (edges.Count < 2)
            return;
        int yMin = edges[0].Y0;
        int yMax = edges[0].Y1;
        long xMin = edges[0].X;
        long xMax = edges[0].X;
        foreach (FillEdge edge in edges)
        {
            long x1 = edge.X + (edge.Y1 - edge.Y0) * edge.Dx;
            if (edge.Y0 < yMin)
                yMin = edge.Y0;
            if (edge.Y1 > yMax)
                yMax = edge.Y1;
            if (edge.X < xMin)
                xMin = edge.X;
            if (edge.X > xMax)
                xMax = edge.X;
            if (x1 < xMin)
                xMin = x1;
            if (x1 > xMax)
                xMax = x1;
        }
        if (yMax < 0 || yMin >= height || xMax < 0 || xMin >= ((long)width << FillShift))
            return;
        edges.Sort((left, right) =>
        {
            if (left.Y0 != right.Y0)
                return left.Y0.CompareTo(right.Y0);
            if (left.X != right.X)
                return left.X.CompareTo(right.X);
            return left.Dx.CompareTo(right.Dx);
        });
        var sentinel = new FillEdge { Y0 = int.MaxValue };
        edges.Add(sentinel);
        int total = edges.Count - 1;
        int cursor = 0;
        int head = -1;
        int delta = FillOne - 1;
        if (yMax > height)
            yMax = height;
        int y = edges[0].Y0;
        while (y < yMax)
        {
            int draw = 0;
            bool clipline = y < 0;
            int prelast = -2;
            int last = head;
            while (last >= 0 || edges[cursor].Y0 == y)
            {
                if (last >= 0 && edges[last].Y1 == y)
                {
                    if (prelast == -2)
                        head = edges[last].Next;
                    else
                        edges[prelast].Next = edges[last].Next;
                    last = edges[last].Next;
                    continue;
                }
                int keepPrelast = prelast;
                if (last >= 0 && (edges[cursor].Y0 > y || edges[last].X < edges[cursor].X))
                {
                    prelast = last;
                    last = edges[last].Next;
                }
                else if (cursor < total)
                {
                    edges[cursor].Next = last;
                    if (prelast == -2)
                        head = cursor;
                    else
                        edges[prelast].Next = cursor;
                    prelast = cursor;
                    cursor++;
                }
                else
                    break;
                if (draw != 0)
                {
                    if (!clipline && keepPrelast >= 0)
                    {
                        int x1;
                        int x2;
                        if (edges[keepPrelast].X > edges[prelast].X)
                        {
                            x1 = (int)((edges[prelast].X + delta) >> FillShift);
                            x2 = (int)(edges[keepPrelast].X >> FillShift);
                        }
                        else
                        {
                            x1 = (int)((edges[keepPrelast].X + delta) >> FillShift);
                            x2 = (int)(edges[prelast].X >> FillShift);
                        }
                        if (x1 < width && x2 >= 0)
                        {
                            if (x1 < 0)
                                x1 = 0;
                            if (x2 >= width)
                                x2 = width - 1;
                            for (int col = x1; col <= x2; col++)
                                mask[y * width + col] = 255;
                        }
                    }
                    if (keepPrelast >= 0)
                        edges[keepPrelast].X += edges[keepPrelast].Dx;
                    edges[prelast].X += edges[prelast].Dx;
                }
                draw ^= 1;
            }
            int keep = -3;
            while (true)
            {
                int exchange = -1;
                prelast = -2;
                last = head;
                while (last != keep && last >= 0 && edges[last].Next >= 0)
                {
                    int next = edges[last].Next;
                    if (edges[last].X > edges[next].X)
                    {
                        edges[last].Next = edges[next].Next;
                        edges[next].Next = last;
                        if (prelast == -2)
                            head = next;
                        else
                            edges[prelast].Next = next;
                        prelast = next;
                        exchange = prelast;
                    }
                    else
                    {
                        prelast = last;
                        last = next;
                    }
                }
                if (exchange < 0)
                    break;
                keep = exchange;
                if (keep == head || keep == -2)
                    break;
            }
            y++;
        }
    }

    static Region FillRegionFromMask(int width, int height, byte[] mask)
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

    static byte[] FillPaint(Region region)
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
            if (start >= region.Width)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            for (int step = 0; step < length; step++)
                mask[row * region.Width + start + step] = 255;
        }
        return mask;
    }

    static void FillObjects(IReadOnlyList<Region> regions)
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

    /// <summary>每個點各得到 0 或 1。多個物件先聯集。座標依 Python round 四捨五入，剛好一半取偶數。超出影像的點是 0。</summary>
    /// <remarks>點在不在區域裡</remarks>
    /// <example>
    /// <code>Vizion.test_region_points (Region, 1, 1, IsInside)</code>
    /// </example>
    /// <param name="regions">要測試的區域或物件集合。</param>
    /// <param name="rows">點的列，可以是多個。</param>
    /// <param name="columns">點的行，長度要和列相同。</param>
    /// <returns>每個點 1 表示在裡面，0 表示不在。</returns>
    public static double[] TestRegionPoints(IReadOnlyList<Region> regions, double[] rows, double[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length != columns.Length || rows.Length == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        var flags = new double[rows.Length];
        if (regions.Count == 0)
            return flags;
        FillObjects(regions);
        var queryRows = new int[rows.Length];
        var queryCols = new int[columns.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            queryRows[i] = FillRound(rows[i], "Row");
            queryCols[i] = FillRound(columns[i], "Column");
        }
        if (NativeCore.TryRegionTestPointsUnion(regions, queryRows, queryCols, out int[] native))
        {
            for (int i = 0; i < native.Length; i++)
                flags[i] = native[i];
            return flags;
        }
        Region union = Union(regions);
        byte[] mask = FillPaint(union);
        for (int i = 0; i < rows.Length; i++)
        {
            int row = queryRows[i];
            int col = queryCols[i];
            flags[i] = (uint)row < (uint)union.Height && (uint)col < (uint)union.Width && mask[row * union.Width + col] != 0 ? 1 : 0;
        }
        return flags;
    }

    /// <summary>單一區域也可以測點。</summary>
    /// <remarks>點在不在區域裡</remarks>
    /// <example>
    /// <code>Vizion.test_region_points (Region, 1, 1, IsInside)</code>
    /// </example>
    /// <param name="region">要測試的區域。</param>
    /// <param name="rows">點的列。</param>
    /// <param name="columns">點的行。</param>
    /// <returns>每個點是否在裡面。</returns>
    public static double[] TestRegionPoints(Region region, double[] rows, double[] columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return TestRegionPoints(new[] { region }, rows, columns);
    }

    /// <summary>至少三個點，列和行一樣長，座標不能是負的。頂點先依 Python round 取整，再依 OpenCV 5 的 fillPoly 填滿。畫布至少要裝得下最大的列和行。</summary>
    /// <remarks>用多邊形填出一塊區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon_filled (Region, [1, 1, 4, 4], [1, 5, 5, 1])</code>
    /// </example>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <param name="rows">多邊形的列。</param>
    /// <param name="columns">多邊形的行。</param>
    /// <returns>填滿的多邊形。</returns>
    public static Region GenRegionPolygonFilled(ImageBuffer? canvas, double[] rows, double[] columns)
    {
        FillRequire(rows, columns, 3, "至少要三個點，而且列和行要一樣長");
        for (int i = 0; i < rows.Length; i++)
        {
            if (rows[i] < 0 || columns[i] < 0)
                throw new ArgumentException("多邊形座標不能是負的");
        }
        var (width, height) = FillCanvas(canvas);
        FillGrow(rows, columns, ref width, ref height);
        if (NativeCore.TryRegionFillPolyCv(rows, columns, width, height, out Region native))
            return native;
        var mask = new byte[width * height];
        var irows = new int[rows.Length];
        var icols = new int[columns.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            irows[i] = FillRound(rows[i], "Rows");
            icols[i] = FillRound(columns[i], "Columns");
        }
        FillPolyMask(mask, width, height, icols, irows);
        return FillRegionFromMask(width, height, mask);
    }

    /// <summary>在預設畫布上用多邊形填出區域。</summary>
    /// <remarks>用多邊形填出一塊區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon_filled (Region, [1, 1, 4, 4], [1, 5, 5, 1])</code>
    /// </example>
    /// <param name="rows">多邊形的列。</param>
    /// <param name="columns">多邊形的行。</param>
    /// <returns>填滿的多邊形。</returns>
    public static Region GenRegionPolygonFilled(double[] rows, double[] columns) =>
        GenRegionPolygonFilled(null, rows, columns);

    static void FillClosed(EdgePoint[] contour, out double[] rows, out double[] columns)
    {
        int count = contour.Length;
        if (count >= 2
            && Math.Abs(contour[0].Row - contour[count - 1].Row) < 1e-9
            && Math.Abs(contour[0].Column - contour[count - 1].Column) < 1e-9)
            count--;
        rows = new double[count];
        columns = new double[count];
        for (int i = 0; i < count; i++)
        {
            rows[i] = contour[i].Row;
            columns[i] = contour[i].Column;
        }
    }

    /// <summary>每一條輪廓各自填滿。最後一點若和起點相同就先拿掉，少於三點的輪廓略過。填色規則和 OpenCV 5 的 fillPoly 相同。</summary>
    /// <remarks>把輪廓多邊形填成區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon_xld (Polygon, Region)</code>
    /// </example>
    /// <param name="contours">多邊形輪廓，點是列與行。</param>
    /// <param name="width">畫布寬度。</param>
    /// <param name="height">畫布高度。</param>
    /// <returns>每條還有像素的輪廓各一塊區域。</returns>
    public static Region[] GenRegionPolygonXld(EdgePoint[][] contours, int width, int height)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("輪廓是空的");
        if (width < 1 || height < 1 || width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        if (NativeCore.TryRegionFillPolyXld(contours, width, height, out Region[] native))
            return native;
        var kept = new List<Region>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null)
                throw new ArgumentNullException(nameof(contours));
            FillClosed(contour, out double[] rows, out double[] columns);
            if (rows.Length < 3)
                continue;
            var mask = new byte[width * height];
            var irows = new int[rows.Length];
            var icols = new int[columns.Length];
            for (int i = 0; i < rows.Length; i++)
            {
                irows[i] = FillRound(rows[i], "Row");
                icols[i] = FillRound(columns[i], "Column");
            }
            FillPolyMask(mask, width, height, icols, irows);
            Region piece = FillRegionFromMask(width, height, mask);
            if (piece.Area > 0)
                kept.Add(piece);
        }
        return kept.ToArray();
    }

    /// <summary>用影像或預設畫布填輪廓。點超出畫布時把畫布加大到裝得下。</summary>
    /// <remarks>把輪廓多邊形填成區域</remarks>
    /// <example>
    /// <code>Vizion.gen_region_polygon_xld (Polygon, Region)</code>
    /// </example>
    /// <param name="contours">多邊形輪廓。</param>
    /// <param name="canvas">對齊尺寸的影像，可省略。</param>
    /// <returns>填滿後的區域。</returns>
    public static Region[] GenRegionPolygonXld(EdgePoint[][] contours, ImageBuffer? canvas)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("輪廓是空的");
        var (width, height) = FillCanvas(canvas);
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null)
                throw new ArgumentNullException(nameof(contours));
            if (contour.Length == 0)
                continue;
            var rows = new double[contour.Length];
            var columns = new double[contour.Length];
            for (int i = 0; i < contour.Length; i++)
            {
                rows[i] = contour[i].Row;
                columns[i] = contour[i].Column;
            }
            FillGrow(rows, columns, ref width, ref height);
        }
        return GenRegionPolygonXld(contours, width, height);
    }

    static int FillNoiseMode(string kind)
    {
        string mode = (kind ?? "").Trim().Trim('\'').Trim('"').ToLowerInvariant();
        if (mode == "n_4")
            return 0;
        if (mode == "n_8")
            return 1;
        throw new ArgumentException("Type 只能是 n_4 或 n_8");
    }

    /// <summary>每個物件各自處理。n_4 只看上下左右，n_8 連斜角也算。至少有一個同伴的像素留下，變空的物件丟掉。</summary>
    /// <remarks>去掉沒有鄰居的雜點</remarks>
    /// <example>
    /// <code>Vizion.remove_noise_region (Region, RegionClean, 'n_4')</code>
    /// </example>
    /// <param name="regions">輸入區域或物件集合。</param>
    /// <param name="kind">n_4 或 n_8。</param>
    /// <returns>去掉孤立點之後還在的物件。</returns>
    public static Region[] RemoveNoiseRegion(IReadOnlyList<Region> regions, string kind)
    {
        FillObjects(regions);
        int mode = FillNoiseMode(kind);
        if (NativeCore.TryRegionRemoveNoise(regions, mode, out Region[] native))
            return native;
        var kept = new List<Region>();
        foreach (Region region in regions)
        {
            byte[] src = FillPaint(region);
            var mask = new byte[src.Length];
            for (int row = 0; row < region.Height; row++)
            {
                for (int col = 0; col < region.Width; col++)
                {
                    if (src[row * region.Width + col] == 0)
                        continue;
                    int neighbors = 0;
                    for (int drow = -1; drow <= 1; drow++)
                    {
                        for (int dcol = -1; dcol <= 1; dcol++)
                        {
                            if (drow == 0 && dcol == 0)
                                continue;
                            if (mode == 0 && drow != 0 && dcol != 0)
                                continue;
                            int nr = row + drow;
                            int nc = col + dcol;
                            if ((uint)nr >= (uint)region.Height || (uint)nc >= (uint)region.Width)
                                continue;
                            if (src[nr * region.Width + nc] != 0)
                                neighbors++;
                        }
                    }
                    if (neighbors >= 1)
                        mask[row * region.Width + col] = 255;
                }
            }
            Region piece = FillRegionFromMask(region.Width, region.Height, mask);
            if (piece.Area > 0)
                kept.Add(piece);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域也可以去雜點。</summary>
    /// <remarks>去掉沒有鄰居的雜點</remarks>
    /// <example>
    /// <code>Vizion.remove_noise_region (Region, RegionClean, 'n_4')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="kind">n_4 或 n_8。</param>
    /// <returns>去掉孤立點之後的物件。</returns>
    public static Region[] RemoveNoiseRegion(Region region, string kind)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return RemoveNoiseRegion(new[] { region }, kind);
    }

    /// <summary>線的方程式是行×cos(Phi)＋列×sin(Phi)＝Distance。距離不超過 0.5 的像素留下。Phi 為 0 是垂直線，Phi 為 π/2 是水平線。寬高依 Python round 取整，至少要 1。</summary>
    /// <remarks>畫一條無限長直線</remarks>
    /// <example>
    /// <code>Vizion.gen_region_hline (RegionHline, 1.5708, 2, 4, 5)</code>
    /// </example>
    /// <param name="phi">法線角度，弳度。</param>
    /// <param name="distance">原點到線的距離。</param>
    /// <param name="width">寬度。</param>
    /// <param name="height">高度。</param>
    /// <returns>直線區域。</returns>
    public static Region GenRegionHline(double phi, double distance, double width, double height)
    {
        int wide = FillWhole(width, "Width");
        int high = FillWhole(height, "Height");
        if (wide < 1 || high < 1)
            throw new ArgumentException("寬高至少要 1");
        if (wide > int.MaxValue / high)
            throw new ArgumentException("區域尺寸無效");
        if (double.IsNaN(phi) || double.IsInfinity(phi) || double.IsNaN(distance) || double.IsInfinity(distance))
            throw new ArgumentException("Phi 和 Distance 必須是數字");
        if (NativeCore.TryRegionGenHline(phi, distance, wide, high, out Region native))
            return native;
        var mask = new byte[wide * high];
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        for (int row = 0; row < high; row++)
        {
            for (int col = 0; col < wide; col++)
            {
                double signed = col * cosine + row * sine - distance;
                if (Math.Abs(signed) <= 0.5)
                    mask[row * wide + col] = 255;
            }
        }
        return FillRegionFromMask(wide, high, mask);
    }
}
