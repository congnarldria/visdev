namespace Vizion;

/// <summary>輪廓擬合直線的結果。線段點列和每條線的端點一一對應。</summary>
public readonly record struct ContourLineFit(EdgePoint[][] Lines, double[] RowBegin, double[] ColBegin, double[] RowEnd, double[] ColEnd);

/// <summary>輪廓擬合圓的結果。圓的取樣點和圓心、半徑一一對應。</summary>
public readonly record struct ContourCircleFit(EdgePoint[][] Circles, double[] Row, double[] Column, double[] Radius);

/// <summary>輪廓擬合橢圓的結果。Phi 是長軸方向，單位是弳度。</summary>
public readonly record struct ContourEllipseFit(EdgePoint[][] Ellipses, double[] Row, double[] Column, double[] Phi, double[] Radius1, double[] Radius2);

/// <summary>輪廓擬合旋轉矩形的結果。Length1、Length2 是半長與半寬。</summary>
public readonly record struct ContourRectangleFit(EdgePoint[][] Rectangles, double[] Row, double[] Column, double[] Phi, double[] Length1, double[] Length2);

/// <summary>輪廓面積與質心。每一條輪廓各有一個面積、列與行。</summary>
public readonly record struct ContourAreaCenter(double[] Area, double[] Row, double[] Column);

/// <summary>Sobel 振幅圖與方向圖。方向 0 到 255，朝右是 128。</summary>
public readonly record struct SobelDirResult(ImageBuffer Amplitude, ImageBuffer Direction);

public static partial class Operators
{
    /// <summary>Sobel 振幅。</summary>
    /// <remarks>
    /// Sobel 振幅。原理：先用可分離的 Sobel 核算出水平和垂直梯度，邊界按鏡射且不重複邊緣像素。sum_sqrt 取兩個梯度的斜邊長，其餘 FilterType 取絕對值相加。振幅小於 0 記成 0，大於 255 記成 255，其餘直接截成整數。Size 先四捨五入，必須是 1 到 31 的奇數。Size 為 1 時，有微分的那一軸改用 3。彩色先轉成灰階。
    /// 用途：得到邊緣強度圖，再交給門檻。用法：給影像、sum_abs 或 sum_sqrt、奇數核大小。
    /// </remarks>
    /// <example>
    /// <code>Vizion.sobel_amp (Image, EdgeAmplitude, 'sum_abs', 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="filterType">sum_sqrt 用斜邊長，其他值用絕對值和。</param>
    /// <param name="size">核大小，先四捨五入。</param>
    /// <returns>8 位元振幅圖。</returns>
    public static ImageBuffer SobelAmp(ImageBuffer image, string filterType, double size)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (filterType == null)
            throw new ArgumentNullException(nameof(filterType));
        int kernel = FeatureWhole(size, "Size");
        if (kernel < 1 || kernel % 2 == 0)
            throw new ArgumentException("Size 必須是正奇數");
        if (kernel > 31)
            throw new ArgumentException("The kernel size must be odd and not larger than 31");
        bool sumSqrt = filterType.Trim().Trim('\'', '"').ToLowerInvariant() == "sum_sqrt";
        byte[] gray = image.GrayBytes();
        var output = new byte[image.Width * image.Height];
        if (!NativeCore.TrySobelAmp(gray, image.Width, image.Height, kernel, sumSqrt, output))
            SobelAmpManaged(gray, image.Width, image.Height, kernel, sumSqrt, output);
        return ImageBuffer.Gray(image.Width, image.Height, output);
    }

    /// <summary>把區域轉成輪廓。</summary>
    /// <remarks>
    /// 把區域轉成輪廓。原理：border 只取外輪廓，點落在最外圈的整數像素上，而且不把起點再寫一次。border_holes 連孔洞一起，孔洞接在所屬外輪廓後面。center 走在區域和背景之間的邊上，座標帶半像素，只保留正向面積的閉合圈，不畫孔洞。少於 2 個點的輪廓丟掉。多個區域依物件順序接在一起。Mode 不分大小寫。
    /// 用途：把分割結果交給後續擬合。用法：給區域，Mode 用 border、border_holes 或 center。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_contour_region_xld (Regions, Contours, 'border')</code>
    /// </example>
    /// <param name="regions">輸入區域。</param>
    /// <param name="mode">border、border_holes 或 center。</param>
    /// <returns>輪廓點列，每點是列與行。</returns>
    public static EdgePoint[][] GenContourRegionXld(IReadOnlyList<Region> regions, string mode)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (mode == null)
            throw new ArgumentNullException(nameof(mode));
        string kind = mode.Trim().Trim('\'', '"').ToLowerInvariant();
        int code = kind switch
        {
            "border" => 0,
            "border_holes" => 1,
            "center" => 2,
            _ => -1
        };
        if (code < 0)
            throw new ArgumentException("Mode 只能是 border、border_holes 或 center");
        var contours = new List<EdgePoint[]>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            byte[] mask = FeatureMask(region);
            EdgePoint[][]? native = NativeCore.TryContourRegionXld(mask, region.Width, region.Height, code);
            EdgePoint[][] part = native ?? ContourRegionManaged(mask, region.Width, region.Height, code);
            contours.AddRange(part);
        }
        return contours.ToArray();
    }

    /// <summary>把一個區域轉成輪廓。</summary>
    /// <remarks>
    /// 把一個區域轉成輪廓。原理：和多物件版本相同，只處理這一個區域。
    /// 用途：把單一區域交給後續擬合。用法：給區域和 Mode。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_contour_region_xld (Region, Contours, 'center')</code>
    /// </example>
    /// <param name="region">一個區域。</param>
    /// <param name="mode">border、border_holes 或 center。</param>
    /// <returns>輪廓點列。</returns>
    public static EdgePoint[][] GenContourRegionXld(Region region, string mode) =>
        GenContourRegionXld(new[] { region }, mode);

    /// <summary>用點產生輪廓。</summary>
    /// <remarks>
    /// 用點產生輪廓。原理：Row 與 Col 依序配成點，長度 1 的一邊會重複到和另一邊一樣長。少於兩個點就失敗。點的順序就是輪廓方向，不會自動閉合。
    /// 用途：用手寫座標做出一條輪廓。用法：給列座標和行座標。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_contour_polygon_xld (Contour, [10, 10, 40], [10, 40, 40])</code>
    /// </example>
    /// <param name="rows">列座標。</param>
    /// <param name="columns">行座標。</param>
    /// <returns>只含一條輪廓的點列。</returns>
    public static EdgePoint[][] GenContourPolygonXld(IReadOnlyList<double> rows, IReadOnlyList<double> columns)
    {
        if (rows == null)
            throw new ArgumentNullException(nameof(rows));
        if (columns == null)
            throw new ArgumentNullException(nameof(columns));
        double[] rowList = rows.ToArray();
        double[] colList = columns.ToArray();
        if (rowList.Length == 1 && colList.Length > 1)
            rowList = Enumerable.Repeat(rowList[0], colList.Length).ToArray();
        if (colList.Length == 1 && rowList.Length > 1)
            colList = Enumerable.Repeat(colList[0], rowList.Length).ToArray();
        if (rowList.Length != colList.Length)
            throw new ArgumentException("Row 與 Column 的長度不同");
        if (rowList.Length < 2)
            throw new ArgumentException("至少要兩個點");
        var points = new EdgePoint[rowList.Length];
        for (int i = 0; i < points.Length; i++)
            points[i] = new EdgePoint(rowList[i], colList[i]);
        return new[] { points };
    }

    /// <summary>讀出一條輪廓的點。</summary>
    /// <remarks>
    /// 讀出一條輪廓的點。原理：輸入必須剛好一條輪廓。多條時先用 select_obj 取出。回傳的列座標在前，行座標在後，順序和輪廓相同。
    /// 用途：把輪廓點交給後續計算。用法：給只含一條輪廓的 XLD。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_contour_xld (Contour, Row, Col)</code>
    /// </example>
    /// <param name="contours">輪廓集合。</param>
    /// <returns>列座標與行座標。</returns>
    public static (double[] Row, double[] Col) GetContourXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length != 1)
            throw new ArgumentException("get_contour_xld 只能讀一條輪廓，目前有 " + contours.Length + " 條。請先 select_obj");
        EdgePoint[] points = contours[0] ?? Array.Empty<EdgePoint>();
        var rows = new double[points.Length];
        var cols = new double[points.Length];
        for (int i = 0; i < points.Length; i++)
        {
            rows[i] = points[i].Row;
            cols[i] = points[i].Column;
        }
        return (rows, cols);
    }

    /// <summary>輪廓擬合直線。</summary>
    /// <remarks>
    /// 輪廓擬合直線。原理：每條至少 2 點的輪廓先做直線擬合，再丟掉離直線太遠的點，重擬到方向穩定。線段只覆蓋留下來的點。少於 2 點的輪廓跳過。一條都沒有時失敗。
    /// 用途：把邊緣輪廓收成線段。用法：給輪廓集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.fit_line_contour_xld (Contours, Lines, RowBegin, ColBegin, RowEnd, ColEnd)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>擬合線段與端點。</returns>
    public static ContourLineFit FitLineContourXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        var lines = new List<EdgePoint[]>();
        var row1 = new List<double>();
        var col1 = new List<double>();
        var row2 = new List<double>();
        var col2 = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 2)
                continue;
            var points = new (double Row, double Col)[contour.Length];
            for (int i = 0; i < contour.Length; i++)
                points[i] = (contour[i].Row, contour[i].Column);
            LineSegment line = FitLine(points);
            lines.Add(new[] { new EdgePoint(line.RowBegin, line.ColBegin), new EdgePoint(line.RowEnd, line.ColEnd) });
            row1.Add(line.RowBegin);
            col1.Add(line.ColBegin);
            row2.Add(line.RowEnd);
            col2.Add(line.ColEnd);
        }
        if (lines.Count == 0)
            throw new ArgumentException("沒有可以擬合直線的輪廓");
        return new ContourLineFit(lines.ToArray(), row1.ToArray(), col1.ToArray(), row2.ToArray(), col2.ToArray());
    }

    /// <summary>輪廓擬合圓。</summary>
    /// <remarks>
    /// 輪廓擬合圓。原理：每條至少 3 點的輪廓用 Pratt 擬合，再丟掉離圓太遠的點重擬。擬合不出圓的輪廓跳過。回傳的圓用 72 段取樣，首尾相接。一條都沒有時失敗。
    /// 用途：把圓弧輪廓收成圓。用法：給輪廓集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.fit_circle_contour_xld (Contours, Circles, Row, Column, Radius)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>取樣圓與圓心、半徑。</returns>
    public static ContourCircleFit FitCircleContourXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        var circles = new List<EdgePoint[]>();
        var rows = new List<double>();
        var cols = new List<double>();
        var radii = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 3)
                continue;
            var points = new (double Row, double Col)[contour.Length];
            for (int i = 0; i < contour.Length; i++)
                points[i] = (contour[i].Row, contour[i].Column);
            CircleFit fit;
            try
            {
                fit = FitCircle(points);
            }
            catch (InvalidOperationException)
            {
                continue;
            }
            circles.Add(SampleCircle(fit.Row, fit.Column, fit.Radius));
            rows.Add(fit.Row);
            cols.Add(fit.Column);
            radii.Add(fit.Radius);
        }
        if (circles.Count == 0)
            throw new ArgumentException("沒有可以擬合圓的輪廓");
        return new ContourCircleFit(circles.ToArray(), rows.ToArray(), cols.ToArray(), radii.ToArray());
    }

    /// <summary>輪廓擬合橢圓。</summary>
    /// <remarks>
    /// 輪廓擬合橢圓。原理：每條至少 5 點的輪廓先擬合橢圓。點數至少 6 且最大射線誤差大於 1 時，用固定種子抽 6 點試 48 次，留下中位誤差較小的結果，再丟掉超過門檻的點重擬。Phi 是長軸方向。短於 5 點的輪廓跳過。一條都沒有時失敗。
    /// 用途：把橢圓輪廓收成中心、角度和兩個半徑。用法：給輪廓集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.fit_ellipse_contour_xld (Contours, Ellipses, Row, Column, Phi, Radius1, Radius2)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>取樣橢圓與擬合參數。</returns>
    public static ContourEllipseFit FitEllipseContourXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        var ellipses = new List<EdgePoint[]>();
        var rows = new List<double>();
        var cols = new List<double>();
        var phis = new List<double>();
        var radius1 = new List<double>();
        var radius2 = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 5)
                continue;
            SplitContour(contour, out double[] col, out double[] row);
            int ellipseCode = NativeCore.FitEllipseXldNative(col, row, out double fitRow, out double fitCol, out double phi, out double major, out double minor);
            if (ellipseCode == -99)
            {
                if (!FitEllipseManaged(col, row, out fitRow, out fitCol, out phi, out major, out minor))
                    throw new ArgumentException("這些點擬合不出橢圓");
            }
            else if (ellipseCode != 0)
                throw new ArgumentException("這些點擬合不出橢圓");
            ellipses.Add(SampleEllipse(fitRow, fitCol, phi, major, minor));
            rows.Add(fitRow);
            cols.Add(fitCol);
            phis.Add(phi);
            radius1.Add(major);
            radius2.Add(minor);
        }
        if (ellipses.Count == 0)
            throw new ArgumentException("沒有可以擬合橢圓的輪廓");
        return new ContourEllipseFit(ellipses.ToArray(), rows.ToArray(), cols.ToArray(), phis.ToArray(), radius1.ToArray(), radius2.ToArray());
    }

    /// <summary>輪廓擬合旋轉矩形。</summary>
    /// <remarks>
    /// 輪廓擬合旋轉矩形。原理：每條至少 3 點的輪廓先求最小外接矩形。點數至少 8 且最大邊界誤差大於 1 時，用固定種子抽 8 點試 48 次，半邊小於 1 的候選丟掉，再依中位誤差決定是否丟點重擬。Phi 是長邊方向，Length1 與 Length2 是半長。一條都沒有時失敗。
    /// 用途：把輪廓收成旋轉矩形。用法：給輪廓集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.fit_rectangle2_contour_xld (Contours, Rectangles, Row, Column, Phi, Length1, Length2)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>取樣矩形與擬合參數。</returns>
    public static ContourRectangleFit FitRectangle2ContourXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        var rectangles = new List<EdgePoint[]>();
        var rows = new List<double>();
        var cols = new List<double>();
        var phis = new List<double>();
        var length1 = new List<double>();
        var length2 = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 3)
                continue;
            SplitContour(contour, out double[] col, out double[] row);
            int rectangleCode = NativeCore.FitRectangle2XldNative(col, row, out double fitRow, out double fitCol, out double phi, out double half1, out double half2);
            if (rectangleCode == -99)
                FitRectangleManaged(col, row, out fitRow, out fitCol, out phi, out half1, out half2);
            else if (rectangleCode != 0)
                throw new ArgumentException("沒有可以擬合矩形的輪廓");
            rectangles.Add(SampleRectangle(fitRow, fitCol, phi, half1, half2));
            rows.Add(fitRow);
            cols.Add(fitCol);
            phis.Add(phi);
            length1.Add(half1);
            length2.Add(half2);
        }
        if (rectangles.Count == 0)
            throw new ArgumentException("沒有可以擬合矩形的輪廓");
        return new ContourRectangleFit(rectangles.ToArray(), rows.ToArray(), cols.ToArray(), phis.ToArray(), length1.ToArray(), length2.ToArray());
    }

    /// <summary>把靠近的輪廓接起來。</summary>
    /// <remarks>
    /// 把靠近的輪廓接起來。原理：首尾距離小於 1.5 且至少 3 點的輪廓視為閉合，閉合輪廓原樣留下。開放輪廓會試四種方向，端點距離不超過 MaxDist、方向差不超過 MaxAngle 就可以接。每次接距離最近的一對。接縫小於 0.5 時去掉重複的端點。接成閉合的鏈移到閉合清單。結果先閉合、後開放。少於 2 點的輪廓丟掉。
    /// 用途：把斷開的邊緣接回同一條。用法：給輪廓、最大距離和最大角度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.union_adjacent_contours_xld (Contours, UnionContours, 10, 0.5)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="maxDist">端點最大距離。</param>
    /// <param name="maxAngle">方向差上限，弳度。</param>
    /// <returns>合併後的輪廓。</returns>
    public static EdgePoint[][] UnionAdjacentContoursXld(EdgePoint[][] contours, double maxDist, double maxAngle) =>
        UnionContoursXld(contours, maxDist, maxAngle, false);

    /// <summary>把共線的輪廓接起來。</summary>
    /// <remarks>
    /// 把共線的輪廓接起來。原理：規則和靠近合併相同，另外要求空隙方向和兩端方向的差都不超過 MaxAngle。空隙不大於 0.001 時不檢查空隙方向。已經閉合的輪廓不會被接走。
    /// 用途：把同一條直線上的斷段接起來。用法：給輪廓、最大距離和最大角度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.union_collinear_contours_xld (Contours, UnionContours, 30, 0.26)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="maxDist">端點最大距離。</param>
    /// <param name="maxAngle">共線角度上限，弳度。</param>
    /// <returns>合併後的輪廓。</returns>
    public static EdgePoint[][] UnionCollinearContoursXld(EdgePoint[][] contours, double maxDist, double maxAngle) =>
        UnionContoursXld(contours, maxDist, maxAngle, true);

    static EdgePoint[][] UnionContoursXld(EdgePoint[][] contours, double maxDist, double maxAngle, bool collinear)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        EdgePoint[][]? native = NativeCore.TryUnionContoursXld(cols, rows, lengths, maxDist, maxAngle, collinear);
        return native ?? UnionContoursManaged(contours, maxDist, maxAngle, collinear);
    }

    static void SplitContour(EdgePoint[] contour, out double[] cols, out double[] rows)
    {
        cols = new double[contour.Length];
        rows = new double[contour.Length];
        for (int i = 0; i < contour.Length; i++)
        {
            cols[i] = contour[i].Column;
            rows[i] = contour[i].Row;
        }
    }

    static void PackContours(EdgePoint[][] contours, out double[] cols, out double[] rows, out int[] lengths)
    {
        int points = 0;
        for (int i = 0; i < contours.Length; i++)
            points += contours[i]?.Length ?? 0;
        cols = new double[points];
        rows = new double[points];
        lengths = new int[contours.Length];
        int at = 0;
        for (int i = 0; i < contours.Length; i++)
        {
            EdgePoint[] contour = contours[i] ?? Array.Empty<EdgePoint>();
            lengths[i] = contour.Length;
            for (int k = 0; k < contour.Length; k++)
            {
                cols[at] = contour[k].Column;
                rows[at] = contour[k].Row;
                at++;
            }
        }
    }

    static EdgePoint[] SampleCircle(double row, double col, double radius)
    {
        var points = new EdgePoint[73];
        for (int i = 0; i <= 72; i++)
        {
            double angle = 2.0 * Math.PI * i / 72.0;
            points[i] = new EdgePoint(row + radius * Math.Sin(angle), col + radius * Math.Cos(angle));
        }
        return points;
    }

    static EdgePoint[] SampleEllipse(double row, double col, double phi, double radius1, double radius2)
    {
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        var points = new EdgePoint[73];
        for (int i = 0; i <= 72; i++)
        {
            double angle = 2.0 * Math.PI * i / 72.0;
            double ex = radius1 * Math.Cos(angle);
            double ey = radius2 * Math.Sin(angle);
            points[i] = new EdgePoint(row + ex * sine + ey * cosine, col + ex * cosine - ey * sine);
        }
        return points;
    }

    static EdgePoint[] SampleRectangle(double row, double col, double phi, double length1, double length2)
    {
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        int[] sx = { 1, 1, -1, -1, 1 };
        int[] sy = { 1, -1, -1, 1, 1 };
        var points = new EdgePoint[5];
        for (int i = 0; i < 5; i++)
        {
            double ex = sx[i] * length1;
            double ey = sy[i] * length2;
            points[i] = new EdgePoint(row + ex * sine + ey * cosine, col + ex * cosine - ey * sine);
        }
        return points;
    }
}
