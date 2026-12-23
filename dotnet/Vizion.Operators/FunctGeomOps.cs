namespace Vizion;

public readonly record struct FunctPairs(double[] X, double[] Y);

public readonly record struct FunctExtrema(double[] MinX, double[] MaxX);

public readonly record struct DistancePrResult(double[] Min, double[] Max);

public readonly record struct DistanceRrResult(double Min, double Max);

public static partial class Operators
{
    /// <summary>讀出一維函數建立時的節點。</summary>
    /// <remarks>
    /// 函數節點。原理：把建立函數時的 X 與 Y 原樣讀出來。X 從 0 開始編號的函數也看得到那些 X。
    /// 用途：把函數還原成點，方便後續計算。用法：給一維函數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.funct_1d_to_pairs (Function, X, Y)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <returns>節點的 X 與 Y。</returns>
    public static FunctPairs Funct1DToPairs(Funct1D function)
    {
        Funct1D funct = ExpectFunct(function);
        return new FunctPairs((double[])funct.X.Clone(), (double[])funct.Y.Clone());
    }

    /// <summary>對一維函數做梯形積分。起點和終點都要落在函數的 X 範圍裡。</summary>
    /// <remarks>
    /// 函數積分。原理：把函數看成節點之間的直線，用梯形積分。XMax 不能小於 XMin，積分範圍要在函數的 X 裡面。負的函數值會讓積分變小。
    /// 用途：量函數在一段區間下的面積。用法：給函數、起點與終點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.integrate_funct_1d (Function, 0, 2, Integral)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <param name="xMin">積分起點，含。</param>
    /// <param name="xMax">積分終點，含。</param>
    /// <returns>梯形積分。</returns>
    public static double IntegrateFunct1D(Funct1D function, double xMin, double xMax)
    {
        Funct1D funct = ExpectFunct(function);
        if (xMax < xMin)
            throw new ArgumentException("XMax 不能小於 XMin");
        if (xMin < funct.X[0] || xMax > funct.X[^1])
            throw new ArgumentOutOfRangeException(nameof(xMin), "積分範圍要在函數的 X 裡面");
        if (NativeCore.TryFunctIntegrate(funct.X, funct.Y, xMin, xMax, out double native))
            return native;
        return IntegrateFunctManaged(funct.X, funct.Y, xMin, xMax);
    }

    /// <summary>對一維函數求導。Mode 是 first 或 second。</summary>
    /// <remarks>
    /// 函數導數。原理：導數記在原來的節點上。端點用單側斜率，中間點用左右兩段斜率的平均。second 是再導一次。節點之間仍是直線，所以中間讀到的不是該段的固定斜率。
    /// 用途：看函數升降的快慢。用法：給函數與 Mode。
    /// </remarks>
    /// <example>
    /// <code>Vizion.derivate_funct_1d (Function, 'first', Derivative)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <param name="mode">first 或 second。</param>
    /// <returns>導數函數。</returns>
    public static Funct1D DerivateFunct1D(Funct1D function, string mode)
    {
        Funct1D funct = ExpectFunct(function);
        string kind = MetroToken(mode);
        int second = kind switch
        {
            "first" => 0,
            "second" => 1,
            _ => throw new ArgumentException("Mode 只能是 first 或 second"),
        };
        if (NativeCore.TryFunctDerivative(funct.X, funct.Y, second, out double[] native))
            return new Funct1D((double[])funct.X.Clone(), native);
        return new Funct1D((double[])funct.X.Clone(), DerivativeManaged(funct.X, funct.Y, second));
    }

    /// <summary>求一維函數的反函數。Y 必須嚴格遞增或嚴格遞減。</summary>
    /// <remarks>
    /// 反函數。原理：反函數的 X 是原來的 Y，Y 是原來的 X。Y 不是嚴格單調時會失敗。
    /// 用途：由函數值反查自變數。用法：給一維函數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.invert_funct_1d (Function, FunctionInverted)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <returns>反函數。</returns>
    public static Funct1D InvertFunct1D(Funct1D function)
    {
        Funct1D funct = ExpectFunct(function);
        if (NativeCore.TryFunctInvert(funct.X, funct.Y, out double[] nx, out double[] ny))
            return new Funct1D(nx, ny);
        return InvertFunctManaged(funct.X, funct.Y);
    }

    /// <summary>找函數中間節點的局部最小與最大。端點不算。</summary>
    /// <remarks>
    /// 局部極值。原理：只看中間的節點。要比左右鄰居都低才是最小，都高才是最大。平台與全平函數不會列入。沒有時得到空陣列。
    /// 用途：找函數的峰與谷。用法：給一維函數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.local_min_max_funct_1d (Function, MinX, MaxX)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <returns>局部最小與最大的 X。</returns>
    public static FunctExtrema LocalMinMaxFunct1D(Funct1D function)
    {
        Funct1D funct = ExpectFunct(function);
        if (NativeCore.TryFunctExtrema(funct.X, funct.Y, out FunctExtrema native))
            return native;
        return ExtremaManaged(funct.X, funct.Y);
    }

    /// <summary>取一維函數的絕對值。跨過 0 時補上零點。</summary>
    /// <remarks>
    /// 絕對值函數。原理：每個節點取絕對值。兩點之間跨過 0 時，會補上那個零點，折線才不會把正負直接連起來。
    /// 用途：把函數折到非負。用法：給一維函數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.abs_funct_1d (Function, FunctionAbs)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <returns>絕對值函數。</returns>
    public static Funct1D AbsFunct1D(Funct1D function)
    {
        Funct1D funct = ExpectFunct(function);
        if (NativeCore.TryFunctAbs(funct.X, funct.Y, out Funct1D native))
            return native;
        return AbsFunctManaged(funct.X, funct.Y);
    }

    /// <summary>合成兩個一維函數。新節點沿用內層的 X。</summary>
    /// <remarks>
    /// 函數合成。原理：先取內層在各節點的 Y，再把這些值送進外層。Border 決定內層結果超出外層時的處理，只能是 constant、zero、mirror、cyclic 或 error。外層在中間的轉折如果沒落在這些 X 上，不會被保留。
    /// 用途：把一個函數的輸出再送進另一個函數。用法：給外層、內層與 Border。
    /// </remarks>
    /// <example>
    /// <code>Vizion.compose_funct_1d (Outer, Inner, 'constant', FunctionComposed)</code>
    /// </example>
    /// <param name="outer">外層函數。</param>
    /// <param name="inner">內層函數。</param>
    /// <param name="border">constant、zero、mirror、cyclic 或 error。</param>
    /// <returns>合成函數。</returns>
    public static Funct1D ComposeFunct1D(Funct1D outer, Funct1D inner, string border)
    {
        Funct1D outerFn = ExpectFunct(outer);
        Funct1D innerFn = ExpectFunct(inner);
        int borderCode = FunctBorder(border);
        if (NativeCore.TryFunctCompose(outerFn.X, outerFn.Y, innerFn.X, innerFn.Y, borderCode, out double[] native))
            return new Funct1D((double[])innerFn.X.Clone(), native);
        return new Funct1D((double[])innerFn.X.Clone(), FunctValuesManaged(outerFn.X, outerFn.Y, innerFn.Y, borderCode));
    }

    /// <summary>點到區域的最近和最遠距離。點在區域裡時最近距離是 0。</summary>
    /// <remarks>
    /// 點到區域。原理：區域先聯集。最近距離用和 OpenCV DIST_L2、遮罩 5 相同的倒角距離。最遠距離量到外輪廓凸包頂點。座標依 Python round 取偶數，而且必須落在影像內。空區域會失敗。
    /// 用途：量一個點離一塊區域有多近、多遠。用法：給區域與點的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_pr (Region, 0, 0, DistanceMin, DistanceMax)</code>
    /// </example>
    /// <param name="region">區域。</param>
    /// <param name="rows">列，可以是一個或多個。</param>
    /// <param name="columns">行，長度要和列相同。</param>
    /// <returns>每個點的最近與最遠距離。</returns>
    public static DistancePrResult DistancePr(Region region, double[] rows, double[] columns)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (rows == null || columns == null || rows.Length == 0 || rows.Length != columns.Length)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        var queryRows = new int[rows.Length];
        var queryCols = new int[columns.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            queryRows[i] = (int)Math.Round(rows[i], MidpointRounding.ToEven);
            queryCols[i] = (int)Math.Round(columns[i], MidpointRounding.ToEven);
            if (queryRows[i] < 0 || queryRows[i] >= region.Height || queryCols[i] < 0 || queryCols[i] >= region.Width)
                throw new ArgumentOutOfRangeException(nameof(rows), "座標超出影像");
        }
        if (region.Area == 0)
            throw new InvalidOperationException("區域是空的");
        if (NativeCore.TryDistancePr(region, queryRows, queryCols, out DistancePrResult native))
            return native;
        return DistancePrManaged(region, queryRows, queryCols);
    }

    /// <summary>兩個區域的最近和最遠距離。有重疊時最近距離是 0。</summary>
    /// <remarks>
    /// 區域到區域。原理：兩個區域各自聯集。最近距離是第一個區域像素到第二個區域的最小倒角距離。最遠距離量兩個凸包的頂點。尺寸不同或空區域會失敗。
    /// 用途：量兩塊區域離多遠。用法：給兩個區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_rr (Region1, Region2, DistanceMin, DistanceMax)</code>
    /// </example>
    /// <param name="region1">區域一。</param>
    /// <param name="region2">區域二。</param>
    /// <returns>最近與最遠距離。</returns>
    public static DistanceRrResult DistanceRr(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        if (region1.Width != region2.Width || region1.Height != region2.Height)
            throw new ArgumentException("兩個區域的尺寸不同");
        if (region1.Area == 0 || region2.Area == 0)
            throw new InvalidOperationException("區域是空的");
        if (NativeCore.TryDistanceRr(region1, region2, out DistanceRrResult native))
            return native;
        return DistanceRrManaged(region1, region2);
    }

    /// <summary>無限長直線和輪廓的交點。沒有交點時回傳空陣列。</summary>
    /// <remarks>
    /// 直線與輪廓。原理：用輪廓上相鄰的點組成折線。平行或重疊的線段不回傳。交點依出現順序保留，同一條輪廓裡四捨五入到 6 位小數後重複的點只留第一個。不會自動把輪廓封閉。少於兩個點的輪廓略過。直線兩個點重疊會失敗。
    /// 用途：找一條直線穿過輪廓的位置。用法：給輪廓與直線兩點的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_line_contour_xld (Contour, 0, 20, 40, 20, Row, Column)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。</param>
    /// <param name="row1">直線起點的列。</param>
    /// <param name="column1">直線起點的行。</param>
    /// <param name="row2">直線終點的列。</param>
    /// <param name="column2">直線終點的行。</param>
    /// <returns>交點的列與行。</returns>
    public static IntersectionPoints IntersectionLineContourXld(EdgePoint[][] contours, double row1, double column1, double row2, double column2)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (Math.Sqrt((row2 - row1) * (row2 - row1) + (column2 - column1) * (column2 - column1)) < 1e-9)
            throw new ArgumentException("直線的兩個點重疊");
        var rows = new List<double>();
        var cols = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length == 0)
                throw new ArgumentException("輪廓是空的");
            double[] hitRows;
            double[] hitCols;
            if (NativeCore.TryIntersectionLineContour(contour, row1, column1, row2, column2, out hitRows, out hitCols))
            {
                rows.AddRange(hitRows);
                cols.AddRange(hitCols);
            }
            else
            {
                IntersectionPoints managed = IntersectionLineContourManaged(contour, row1, column1, row2, column2);
                rows.AddRange(managed.Rows);
                cols.AddRange(managed.Columns);
            }
        }
        return new IntersectionPoints(rows.ToArray(), cols.ToArray());
    }

    /// <summary>線段和輪廓的交點。延長出去的交點不算。</summary>
    /// <remarks>
    /// 線段與輪廓。原理：用輪廓上相鄰的點組成折線，只保留同時落在線段與折線段上的交點。平行或重疊不回傳。同一條輪廓裡四捨五入到 6 位小數後重複的點只留第一個。不會自動把輪廓封閉。少於兩個點的輪廓略過。線段兩個點重疊會失敗。
    /// 用途：找一條有限線段碰到輪廓的位置。用法：給輪廓與線段兩點的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_segment_contour_xld (Contour, 0, 20, 15, 20, Row, Column)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。</param>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <returns>交點的列與行。</returns>
    public static IntersectionPoints IntersectionSegmentContourXld(EdgePoint[][] contours, double row1, double column1, double row2, double column2)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (Math.Sqrt((row2 - row1) * (row2 - row1) + (column2 - column1) * (column2 - column1)) < 1e-9)
            throw new ArgumentException("直線的兩個點重疊");
        var rows = new List<double>();
        var cols = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length == 0)
                throw new ArgumentException("輪廓是空的");
            if (NativeCore.TryIntersectionSegmentContour(contour, row1, column1, row2, column2, out double[] hitRows, out double[] hitCols))
            {
                rows.AddRange(hitRows);
                cols.AddRange(hitCols);
            }
            else
            {
                IntersectionPoints managed = IntersectionSegmentContourManaged(contour, row1, column1, row2, column2);
                rows.AddRange(managed.Rows);
                cols.AddRange(managed.Columns);
            }
        }
        return new IntersectionPoints(rows.ToArray(), cols.ToArray());
    }

    /// <summary>輪廓到橢圓的最大距離。每條輪廓一個數。</summary>
    /// <remarks>
    /// 橢圓距離。原理：把點轉到橢圓座標，沿徑向投到橢圓上，再量點到這個投影點的距離。正圓是準的，很扁的橢圓和真正最短距離可能有一點差。點落在中心時取兩軸較短的半徑。Phi 為 0 時 Radius1 沿著行。半徑必須大於 0。空輪廓略過，全部是空的會失敗。
    /// 用途：看輪廓離橢圓最遠有多遠。用法：給輪廓、中心、角度與兩個半徑。
    /// </remarks>
    /// <example>
    /// <code>Vizion.dist_ellipse_contour_xld (Contour, 30, 40, 0, 10, 10, MaxDistance)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。</param>
    /// <param name="row">橢圓中心列。</param>
    /// <param name="column">橢圓中心行。</param>
    /// <param name="phi">第一軸角度，弳度。0 沿著行。</param>
    /// <param name="radius1">第一軸半徑。</param>
    /// <param name="radius2">第二軸半徑。</param>
    /// <returns>每條非空輪廓的最大距離。</returns>
    public static double[] DistEllipseContourXld(EdgePoint[][] contours, double row, double column, double phi, double radius1, double radius2)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (!(radius1 > 0) || !(radius2 > 0))
            throw new ArgumentException("半徑必須大於 0");
        var distances = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length == 0)
                continue;
            if (NativeCore.TryDistEllipseContour(contour, row, column, phi, radius1, radius2, out double native))
                distances.Add(native);
            else
                distances.Add(DistEllipseContourManaged(contour, row, column, phi, radius1, radius2));
        }
        if (distances.Count == 0)
            throw new ArgumentException("輪廓是空的");
        return distances.ToArray();
    }

    /// <summary>輪廓到旋轉矩形邊界的最大距離。每條輪廓一個數。</summary>
    /// <remarks>
    /// 矩形距離。原理：把點轉到矩形座標。在矩形裡面是到最近一邊的距離，在外面是到矩形的距離。Phi 為 0 時 Length1 沿著行。半長必須大於 0。空輪廓略過，全部是空的會失敗。
    /// 用途：看輪廓離旋轉矩形最遠有多遠。用法：給輪廓、中心、角度與兩個半長。
    /// </remarks>
    /// <example>
    /// <code>Vizion.dist_rectangle2_contour_xld (Contour, 30, 40, 0, 10, 5, MaxDistance)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。</param>
    /// <param name="row">矩形中心列。</param>
    /// <param name="column">矩形中心行。</param>
    /// <param name="phi">長邊角度，弳度。0 沿著行。</param>
    /// <param name="length1">角度方向的半長。</param>
    /// <param name="length2">垂直方向的半長。</param>
    /// <returns>每條非空輪廓的最大距離。</returns>
    public static double[] DistRectangle2ContourXld(EdgePoint[][] contours, double row, double column, double phi, double length1, double length2)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (!(length1 > 0) || !(length2 > 0))
            throw new ArgumentException("半長必須大於 0");
        var distances = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length == 0)
                continue;
            if (NativeCore.TryDistRectangle2Contour(contour, row, column, phi, length1, length2, out double native))
                distances.Add(native);
            else
                distances.Add(DistRectangle2ContourManaged(contour, row, column, phi, length1, length2));
        }
        if (distances.Count == 0)
            throw new ArgumentException("輪廓是空的");
        return distances.ToArray();
    }

    /// <summary>輪廓和圓的交點。沒有交點時回傳空陣列。</summary>
    /// <remarks>
    /// 圓與輪廓。原理：每一段折線和圓解二次式。先收各段的一個根，再收另一個根。相切只有一個點。同一條輪廓裡四捨五入到 6 位小數後重複的點只留第一個。不會自動把輪廓封閉。半徑 0 可以，負半徑會失敗。少於兩個點的輪廓略過。
    /// 用途：找圓穿過輪廓的位置。用法：給輪廓、圓心與半徑。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_circle_contour_xld (Contour, 30, 40, 10, Row, Column)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。</param>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。0 可以。</param>
    /// <returns>交點的列與行。</returns>
    public static IntersectionPoints IntersectionCircleContourXld(EdgePoint[][] contours, double row, double column, double radius)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (!(radius >= 0))
            throw new ArgumentException("半徑不能是負的");
        var rows = new List<double>();
        var cols = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length == 0)
                throw new ArgumentException("輪廓是空的");
            if (NativeCore.TryIntersectionCircleContour(contour, row, column, radius, out double[] hitRows, out double[] hitCols))
            {
                rows.AddRange(hitRows);
                cols.AddRange(hitCols);
            }
            else
            {
                IntersectionPoints managed = IntersectionCircleContourManaged(contour, row, column, radius);
                rows.AddRange(managed.Rows);
                cols.AddRange(managed.Columns);
            }
        }
        return new IntersectionPoints(rows.ToArray(), cols.ToArray());
    }

    static double IntegrateFunctManaged(double[] x, double[] y, double xMin, double xMax)
    {
        double total = 0;
        for (int index = 0; index < x.Length - 1; index++)
        {
            double left = x[index];
            double right = x[index + 1];
            if (right <= xMin || left >= xMax)
                continue;
            double begin = Math.Max(left, xMin);
            double end = Math.Min(right, xMax);
            double span = right - left;
            double yBegin = y[index] + (y[index + 1] - y[index]) * (begin - left) / span;
            double yEnd = y[index] + (y[index + 1] - y[index]) * (end - left) / span;
            total += (yBegin + yEnd) * 0.5 * (end - begin);
        }
        return total;
    }

    static double[] DerivativeManaged(double[] x, double[] y, int second)
    {
        double[] first = KnotDerivative(x, y);
        return second == 0 ? first : KnotDerivative(x, first);
    }

    static double[] KnotDerivative(double[] x, double[] y)
    {
        var slope = new double[x.Length];
        slope[0] = (y[1] - y[0]) / (x[1] - x[0]);
        slope[^1] = (y[^1] - y[^2]) / (x[^1] - x[^2]);
        for (int index = 1; index < x.Length - 1; index++)
        {
            double left = (y[index] - y[index - 1]) / (x[index] - x[index - 1]);
            double right = (y[index + 1] - y[index]) / (x[index + 1] - x[index]);
            slope[index] = 0.5 * (left + right);
        }
        return slope;
    }

    static Funct1D InvertFunctManaged(double[] x, double[] y)
    {
        bool rising = true;
        bool falling = true;
        for (int index = 1; index < y.Length; index++)
        {
            if (!(y[index] > y[index - 1]))
                rising = false;
            if (!(y[index] < y[index - 1]))
                falling = false;
        }
        if (!rising && !falling)
            throw new ArgumentException("Y 必須嚴格遞增或嚴格遞減");
        var nx = new double[x.Length];
        var ny = new double[y.Length];
        for (int index = 0; index < x.Length; index++)
        {
            int source = rising ? index : x.Length - 1 - index;
            nx[index] = y[source];
            ny[index] = x[source];
        }
        return new Funct1D(nx, ny);
    }

    static FunctExtrema ExtremaManaged(double[] x, double[] y)
    {
        var minima = new List<double>();
        var maxima = new List<double>();
        for (int index = 1; index < x.Length - 1; index++)
        {
            if (y[index] < y[index - 1] && y[index] < y[index + 1])
                minima.Add(x[index]);
            else if (y[index] > y[index - 1] && y[index] > y[index + 1])
                maxima.Add(x[index]);
        }
        return new FunctExtrema(minima.ToArray(), maxima.ToArray());
    }

    static Funct1D AbsFunctManaged(double[] x, double[] y)
    {
        var outX = new List<double> { x[0] };
        var outY = new List<double> { Math.Abs(y[0]) };
        for (int index = 0; index < x.Length - 1; index++)
        {
            double left = y[index];
            double right = y[index + 1];
            if (left * right < 0)
            {
                double blend = -left / (right - left);
                outX.Add(x[index] + blend * (x[index + 1] - x[index]));
                outY.Add(0);
            }
            outX.Add(x[index + 1]);
            outY.Add(Math.Abs(right));
        }
        return new Funct1D(outX.ToArray(), outY.ToArray());
    }

    static IntersectionPoints IntersectionLineContourManaged(EdgePoint[] contour, double row1, double column1, double row2, double column2)
    {
        if (contour.Length < 2)
            return new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        double lineRow = row2 - row1;
        double lineCol = column2 - column1;
        var rows = new List<double>();
        var cols = new List<double>();
        for (int index = 0; index < contour.Length - 1; index++)
        {
            double startRow = contour[index].Row;
            double startCol = contour[index].Column;
            double edgeRow = contour[index + 1].Row - startRow;
            double edgeCol = contour[index + 1].Column - startCol;
            double den = lineRow * edgeCol - lineCol * edgeRow;
            if (!(Math.Abs(den) > 1e-9))
                continue;
            double originRow = startRow - row1;
            double originCol = startCol - column1;
            double along = (originRow * edgeCol - originCol * edgeRow) / den;
            double across = (originRow * lineCol - originCol * lineRow) / den;
            if (!(across >= -1e-6 && across <= 1.0 + 1e-6))
                continue;
            double hitRow = row1 + along * lineRow;
            double hitCol = column1 + along * lineCol;
            double keyRow = RoundEven6(hitRow);
            double keyCol = RoundEven6(hitCol);
            bool seen = false;
            for (int prior = 0; prior < rows.Count; prior++)
            {
                if (RoundEven6(rows[prior]) == keyRow && RoundEven6(cols[prior]) == keyCol)
                {
                    seen = true;
                    break;
                }
            }
            if (seen)
                continue;
            rows.Add(hitRow);
            cols.Add(hitCol);
        }
        return new IntersectionPoints(rows.ToArray(), cols.ToArray());
    }

    static double RoundEven6(double value) => Math.Round(value, 6, MidpointRounding.ToEven);

    static void RememberHit(List<double> rows, List<double> cols, double hitRow, double hitCol)
    {
        double keyRow = RoundEven6(hitRow);
        double keyCol = RoundEven6(hitCol);
        for (int prior = 0; prior < rows.Count; prior++)
        {
            if (RoundEven6(rows[prior]) == keyRow && RoundEven6(cols[prior]) == keyCol)
                return;
        }
        rows.Add(hitRow);
        cols.Add(hitCol);
    }

    static IntersectionPoints IntersectionSegmentContourManaged(EdgePoint[] contour, double row1, double column1, double row2, double column2)
    {
        if (contour.Length < 2)
            return new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        double lineRow = row2 - row1;
        double lineCol = column2 - column1;
        var rows = new List<double>();
        var cols = new List<double>();
        for (int index = 0; index < contour.Length - 1; index++)
        {
            double startRow = contour[index].Row;
            double startCol = contour[index].Column;
            double edgeRow = contour[index + 1].Row - startRow;
            double edgeCol = contour[index + 1].Column - startCol;
            double den = lineRow * edgeCol - lineCol * edgeRow;
            if (!(Math.Abs(den) > 1e-9))
                continue;
            double originRow = startRow - row1;
            double originCol = startCol - column1;
            double along = (originRow * edgeCol - originCol * edgeRow) / den;
            double across = (originRow * lineCol - originCol * lineRow) / den;
            if (!(across >= -1e-6 && across <= 1.0 + 1e-6))
                continue;
            if (!(along >= -1e-6 && along <= 1.0 + 1e-6))
                continue;
            RememberHit(rows, cols, row1 + along * lineRow, column1 + along * lineCol);
        }
        return new IntersectionPoints(rows.ToArray(), cols.ToArray());
    }

    static IntersectionPoints IntersectionCircleContourManaged(EdgePoint[] contour, double centerRow, double centerCol, double radius)
    {
        if (contour.Length < 2)
            return new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        var rows = new List<double>();
        var cols = new List<double>();
        for (int signIndex = 0; signIndex < 2; signIndex++)
        {
            double sign = signIndex == 0 ? -1.0 : 1.0;
            for (int index = 0; index < contour.Length - 1; index++)
            {
                double startRow = contour[index].Row;
                double startCol = contour[index].Column;
                double deltaRow = contour[index + 1].Row - startRow;
                double deltaCol = contour[index + 1].Column - startCol;
                double offsetRow = startRow - centerRow;
                double offsetCol = startCol - centerCol;
                double quadA = deltaRow * deltaRow + deltaCol * deltaCol;
                double quadB = 2.0 * (offsetRow * deltaRow + offsetCol * deltaCol);
                double quadC = offsetRow * offsetRow + offsetCol * offsetCol - radius * radius;
                if (!(quadA > 1e-12))
                    continue;
                double disc = quadB * quadB - 4.0 * quadA * quadC;
                if (!(disc >= -1e-8))
                    continue;
                double root = Math.Sqrt(disc > 0 ? disc : 0);
                double along = (-quadB + sign * root) / (2.0 * quadA);
                if (!double.IsFinite(along) || !(along >= -1e-6 && along <= 1.0 + 1e-6))
                    continue;
                RememberHit(rows, cols, startRow + along * deltaRow, startCol + along * deltaCol);
            }
        }
        return new IntersectionPoints(rows.ToArray(), cols.ToArray());
    }

    static double DistEllipseContourManaged(EdgePoint[] contour, double centerRow, double centerCol, double phi, double radius1, double radius2)
    {
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        double best = 0;
        for (int index = 0; index < contour.Length; index++)
        {
            double deltaCol = contour[index].Column - centerCol;
            double deltaRow = contour[index].Row - centerRow;
            double localA = cosine * deltaCol + sine * deltaRow;
            double localB = -sine * deltaCol + cosine * deltaRow;
            double unitA = localA / radius1;
            double unitB = localB / radius2;
            double norm = Math.Sqrt(unitA * unitA + unitB * unitB);
            double gap;
            if (norm <= 1e-12)
                gap = Math.Min(radius1, radius2);
            else
            {
                double scale = 1.0 / norm;
                double gapA = localA - unitA * scale * radius1;
                double gapB = localB - unitB * scale * radius2;
                gap = Math.Sqrt(gapA * gapA + gapB * gapB);
            }
            if (index == 0 || gap > best)
                best = gap;
        }
        return best;
    }

    static double DistRectangle2ContourManaged(EdgePoint[] contour, double centerRow, double centerCol, double phi, double length1, double length2)
    {
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        double best = 0;
        for (int index = 0; index < contour.Length; index++)
        {
            double deltaCol = contour[index].Column - centerCol;
            double deltaRow = contour[index].Row - centerRow;
            double along = Math.Abs(deltaCol * cosine + deltaRow * sine);
            double side = Math.Abs(-deltaCol * sine + deltaRow * cosine);
            double outsideAlong = Math.Max(along - length1, 0);
            double outsideSide = Math.Max(side - length2, 0);
            double gap = outsideAlong == 0 && outsideSide == 0
                ? Math.Min(length1 - along, length2 - side)
                : Math.Sqrt(outsideAlong * outsideAlong + outsideSide * outsideSide);
            if (index == 0 || gap > best)
                best = gap;
        }
        return best;
    }

    static DistancePrResult DistancePrManaged(Region region, int[] queryRows, int[] queryCols)
    {
        byte[] mask = ShapeMask(region);
        float[] dist = DistanceField(mask, region.Width, region.Height);
        HullPoints hull = RegionHull(mask, region.Width, region.Height);
        var mins = new double[queryRows.Length];
        var maxs = new double[queryRows.Length];
        for (int i = 0; i < queryRows.Length; i++)
        {
            mins[i] = dist[queryRows[i] * region.Width + queryCols[i]];
            double best = 0;
            for (int vertex = 0; vertex < hull.Columns.Length; vertex++)
            {
                double gap = Math.Sqrt(
                    (hull.Columns[vertex] - queryCols[i]) * (double)(hull.Columns[vertex] - queryCols[i]) +
                    (hull.Rows[vertex] - queryRows[i]) * (double)(hull.Rows[vertex] - queryRows[i]));
                if (vertex == 0 || gap > best)
                    best = gap;
            }
            maxs[i] = best;
        }
        return new DistancePrResult(mins, maxs);
    }

    static DistanceRrResult DistanceRrManaged(Region region1, Region region2)
    {
        byte[] mask1 = ShapeMask(region1);
        byte[] mask2 = ShapeMask(region2);
        float[] dist = DistanceField(mask2, region2.Width, region2.Height);
        float bestMin = float.MaxValue;
        for (int i = 0; i < mask1.Length; i++)
        {
            if (mask1[i] != 0 && dist[i] < bestMin)
                bestMin = dist[i];
        }
        HullPoints hull1 = RegionHull(mask1, region1.Width, region1.Height);
        HullPoints hull2 = RegionHull(mask2, region2.Width, region2.Height);
        double bestMax = 0;
        bool started = false;
        for (int i = 0; i < hull1.Columns.Length; i++)
        {
            for (int j = 0; j < hull2.Columns.Length; j++)
            {
                double gap = Math.Sqrt(
                    (hull1.Columns[i] - hull2.Columns[j]) * (double)(hull1.Columns[i] - hull2.Columns[j]) +
                    (hull1.Rows[i] - hull2.Rows[j]) * (double)(hull1.Rows[i] - hull2.Rows[j]));
                if (!started || gap > bestMax)
                {
                    bestMax = gap;
                    started = true;
                }
            }
        }
        return new DistanceRrResult(bestMin, bestMax);
    }

    static byte[] ShapeMask(Region region)
    {
        var mask = new byte[region.Width * region.Height];
        for (int run = 0; run < region.Rows.Length; run++)
        {
            int row = region.Rows[run];
            int start = region.Columns[run];
            int length = region.Lengths[run];
            if ((uint)row >= (uint)region.Height || length <= 0)
                continue;
            if (start < 0)
            {
                length += start;
                start = 0;
            }
            if (start >= region.Width || length <= 0)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            int origin = row * region.Width;
            for (int step = 0; step < length; step++)
                mask[origin + start + step] = 255;
        }
        return mask;
    }

    static float[] DistanceField(byte[] mask, int width, int height)
    {
        var dist = new float[mask.Length];
        for (int i = 0; i < mask.Length; i++)
            dist[i] = mask[i] != 0 ? 0f : float.MaxValue;
        ChamferL25(dist, width, height);
        return dist;
    }

    static float ChamferTake(float[] dist, int width, int height, int row, int column, float value, float step)
    {
        if ((uint)row >= (uint)height || (uint)column >= (uint)width)
            return value;
        float candidate = dist[row * width + column] + step;
        return candidate < value ? candidate : value;
    }

    static void ChamferL25(float[] dist, int width, int height)
    {
        const float orthogonal = 1f;
        const float diagonal = 1.4f;
        const float knight = 2.1969f;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                float value = dist[row * width + col];
                value = ChamferTake(dist, width, height, row, col - 1, value, orthogonal);
                value = ChamferTake(dist, width, height, row, col - 2, value, orthogonal + orthogonal);
                value = ChamferTake(dist, width, height, row - 1, col, value, orthogonal);
                value = ChamferTake(dist, width, height, row - 1, col - 1, value, diagonal);
                value = ChamferTake(dist, width, height, row - 1, col + 1, value, diagonal);
                value = ChamferTake(dist, width, height, row - 1, col - 2, value, knight);
                value = ChamferTake(dist, width, height, row - 1, col + 2, value, knight);
                value = ChamferTake(dist, width, height, row - 2, col - 1, value, knight);
                value = ChamferTake(dist, width, height, row - 2, col + 1, value, knight);
                dist[row * width + col] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int col = width - 1; col >= 0; col--)
            {
                float value = dist[row * width + col];
                value = ChamferTake(dist, width, height, row, col + 1, value, orthogonal);
                value = ChamferTake(dist, width, height, row, col + 2, value, orthogonal + orthogonal);
                value = ChamferTake(dist, width, height, row + 1, col, value, orthogonal);
                value = ChamferTake(dist, width, height, row + 1, col + 1, value, diagonal);
                value = ChamferTake(dist, width, height, row + 1, col - 1, value, diagonal);
                value = ChamferTake(dist, width, height, row + 1, col + 2, value, knight);
                value = ChamferTake(dist, width, height, row + 1, col - 2, value, knight);
                value = ChamferTake(dist, width, height, row + 2, col + 1, value, knight);
                value = ChamferTake(dist, width, height, row + 2, col - 1, value, knight);
                dist[row * width + col] = value;
            }
        }
    }

    readonly record struct HullPoints(int[] Columns, int[] Rows);

    static HullPoints RegionHull(byte[] mask, int width, int height)
    {
        CollectOuter(mask, width, height, out int[] cols, out int[] rows);
        return ConvexHull(cols, rows);
    }

    static void CollectOuter(byte[] mask, int width, int height, out int[] cols, out int[] rows)
    {
        int padW = width + 2;
        int step = padW;
        var img = new sbyte[padW * (height + 2)];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] != 0)
                    img[(y + 1) * step + (x + 1)] = 1;
            }
        }
        var colList = new List<int>();
        var rowList = new List<int>();
        int lastY = 1;
        int lastX = 0;
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int x = 1;
            while (x <= width)
            {
                int p = img[y * step + x];
                if (p == prev)
                {
                    x++;
                    continue;
                }
                bool hole = false;
                if (!(prev == 0 && p == 1))
                {
                    if (p != 0 || prev < 1)
                    {
                        prev = p;
                        if ((prev & ~1) != 0)
                        {
                            lastX = x;
                            lastY = y;
                        }
                        x++;
                        continue;
                    }
                    if ((prev & ~1) != 0)
                    {
                        lastX = x - 1;
                        lastY = y;
                    }
                    hole = true;
                }
                if (hole || img[lastY * step + lastX] > 0)
                {
                    prev = p;
                    if ((prev & ~1) != 0)
                    {
                        lastX = x;
                        lastY = y;
                    }
                    x++;
                    continue;
                }
                lastY = y;
                lastX = x;
                FetchSimple(img, step, x, y, colList, rowList);
                prev = img[y * step + x];
                x++;
            }
            lastY = y + 1;
            lastX = 0;
        }
        if (colList.Count == 0)
            throw new InvalidOperationException("區域是空的");
        cols = colList.ToArray();
        rows = rowList.ToArray();
    }

    static readonly int[] ShapeChainDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] ShapeChainDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    static void FetchSimple(sbyte[] img, int step, int x, int y, List<int> cols, List<int> rows)
    {
        int i0 = y * step + x;
        int sEnd = 4;
        int s = 4;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + ShapeChainDx[s] + ShapeChainDy[s] * step;
        } while (img[i1] == 0 && s != sEnd);
        if (s == sEnd)
        {
            img[i0] = unchecked((sbyte)(2 | -128));
            cols.Add(x - 1);
            rows.Add(y - 1);
            return;
        }
        int i3 = i0;
        int prevS = s ^ 4;
        int px = x;
        int py = y;
        int guard = 0;
        int limit = step * 8 + 16;
        while (true)
        {
            if (++guard > limit)
                throw new InvalidOperationException("輪廓追蹤沒有結束");
            sEnd = s;
            if (s > 15)
                s = 15;
            int i4 = 0;
            while (s < 15)
            {
                s++;
                i4 = i3 + ShapeChainDx[s & 7] + ShapeChainDy[s & 7] * step;
                if (img[i4] != 0)
                    break;
            }
            s &= 7;
            if ((uint)(s - 1) < (uint)sEnd)
                img[i3] = unchecked((sbyte)(2 | -128));
            else if (img[i3] == 1)
                img[i3] = 2;
            if (s != prevS)
            {
                cols.Add(px - 1);
                rows.Add(py - 1);
                prevS = s;
            }
            px += ShapeChainDx[s];
            py += ShapeChainDy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    }

    static HullPoints ConvexHull(int[] cols, int[] rows)
    {
        int count = cols.Length;
        var order = Enumerable.Range(0, count).ToArray();
        Array.Sort(order, (a, b) => cols[a] != cols[b] ? cols[a].CompareTo(cols[b]) : rows[a].CompareTo(rows[b]));
        var stack = new int[count * 2 + 1];
        int top = 0;
        for (int index = 0; index < count; index++)
        {
            int id = order[index];
            if (index > 0 && cols[id] == cols[order[index - 1]] && rows[id] == rows[order[index - 1]])
                continue;
            while (top >= 2 && Cross(cols, rows, stack[top - 2], stack[top - 1], id) <= 0)
                top--;
            stack[top++] = id;
        }
        int lower = top + 1;
        for (int index = count - 2; index >= 0; index--)
        {
            int id = order[index];
            if (cols[id] == cols[order[index + 1]] && rows[id] == rows[order[index + 1]])
                continue;
            while (top >= lower && Cross(cols, rows, stack[top - 2], stack[top - 1], id) <= 0)
                top--;
            stack[top++] = id;
        }
        if (top > 1)
            top--;
        var hullCols = new int[top];
        var hullRows = new int[top];
        for (int index = 0; index < top; index++)
        {
            hullCols[index] = cols[stack[index]];
            hullRows[index] = rows[stack[index]];
        }
        return new HullPoints(hullCols, hullRows);
    }

    static long Cross(int[] cols, int[] rows, int a, int b, int c) =>
        (long)(cols[b] - cols[a]) * (rows[c] - rows[a]) - (long)(rows[b] - rows[a]) * (cols[c] - cols[a]);
}
