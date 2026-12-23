namespace Vizion;

/// <summary>量測矩形或量測弧。關閉後不能再拿來量。</summary>
public abstract class MeasureObject
{
    protected MeasureObject(double row, double column, int width, int height, string interpolation)
    {
        Row = row;
        Column = column;
        Width = width;
        Height = height;
        Interpolation = interpolation;
    }

    public double Row { get; internal set; }
    public double Column { get; internal set; }
    public int Width { get; }
    public int Height { get; }
    public string Interpolation { get; }
    public bool Closed { get; private set; }

    internal void Close() => Closed = true;
}

/// <summary>gen_measure_rectangle2 建立的量測矩形。關閉後不能再拿來找邊緣。</summary>
public sealed class MeasureRectangle2 : MeasureObject
{
    public MeasureRectangle2(double row, double column, double phi, double length1, double length2, int width, int height, string interpolation)
        : base(row, column, width, height, interpolation)
    {
        Phi = phi;
        Length1 = length1;
        Length2 = length2;
    }

    public double Phi { get; }
    public double Length1 { get; }
    public double Length2 { get; }
}

/// <summary>gen_measure_arc 建立的量測弧。關閉後不能再拿來量。</summary>
public sealed class MeasureArc : MeasureObject
{
    public MeasureArc(double row, double column, double radius, double angleStart, double angleExtent, double annulus, int width, int height, string interpolation)
        : base(row, column, width, height, interpolation)
    {
        Radius = radius;
        AngleStart = angleStart;
        AngleExtent = angleExtent;
        Annulus = annulus;
    }

    public double Radius { get; }
    public double AngleStart { get; }
    public double AngleExtent { get; }
    public double Annulus { get; }
}

/// <summary>create_funct_1d_pairs 或 create_funct_1d_array 建立的一維函數。</summary>
public sealed class Funct1D
{
    public Funct1D(double[] x, double[] y)
    {
        X = x;
        Y = y;
    }

    public double[] X { get; }
    public double[] Y { get; }
}

public readonly record struct MeasureThreshResult(double[] Rows, double[] Columns, double[] Distances);

public readonly record struct LinePositionResult(double RowCenter, double ColumnCenter, double Length, double Phi);

public readonly record struct IntersectionHit(double Row, double Column, int Overlapping);

public readonly record struct IntersectionPoints(double[] Rows, double[] Columns);

public readonly record struct MeasurePosResult(double[] Rows, double[] Columns, double[] Amplitudes, double[] Distances);

public static partial class Operators
{
    /// <summary>直線的中點、長度和有向角。方向和 angle_lx 相同。</summary>
    /// <remarks>
    /// 直線位置。原理：中點是兩端平均，長度是列差與行差的歐氏長度，方向是 atan2(列差, 行差)。兩點重合時沒有方向，會失敗。
    /// 用途：一次取得線段的中心、長度和朝向。用法：給起點與終點的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.line_position (0, 0, 0, 10, RowCenter, ColCenter, Length, Phi)</code>
    /// </example>
    /// <param name="row1">起點的列。</param>
    /// <param name="column1">起點的行。</param>
    /// <param name="row2">終點的列。</param>
    /// <param name="column2">終點的行。</param>
    /// <returns>中點列、中點行、長度與方向。</returns>
    public static LinePositionResult LinePosition(double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryLinePosition(row1, column1, row2, column2, out LinePositionResult native))
            return native;
        return LinePositionManaged(row1, column1, row2, column2);
    }

    /// <summary>兩條線段的交點。只算線段，端點落在另一條上也算相交。沒有交點時座標是 0，旗標是 0。</summary>
    /// <remarks>
    /// 線段交點。原理：方向不平行時，交點參數都落在 0 到 1 才算相交。平行或共線時，改看端點是否落在另一條線段上，並回傳先找到的那個端點。共線但中間有空隙時沒有交點。
    /// 用途：判斷兩條有限邊是否相交，並取得交點。用法：依序給兩條線段的起點與終點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_segments (0, 0, 10, 10, 0, 10, 10, 0, Row, Column, IsOverlapping)</code>
    /// </example>
    /// <param name="row1">第一條起點的列。</param>
    /// <param name="column1">第一條起點的行。</param>
    /// <param name="row2">第一條終點的列。</param>
    /// <param name="column2">第一條終點的行。</param>
    /// <param name="row3">第二條起點的列。</param>
    /// <param name="column3">第二條起點的行。</param>
    /// <param name="row4">第二條終點的列。</param>
    /// <param name="column4">第二條終點的行。</param>
    /// <returns>交點列、交點行，以及是否相交。</returns>
    public static IntersectionHit IntersectionSegments(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryIntersectionSegments(row1, column1, row2, column2, row3, column3, row4, column4, out IntersectionHit native))
            return native;
        return IntersectionSegmentsManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>兩條無限長直線的交點。平行時座標是 0，旗標是 0。兩點重合會失敗。</summary>
    /// <remarks>
    /// 直線交點。原理：用方向向量求交點。這不是線段，交點可以落在給定兩點之外。方向長度小於 1e-9 會失敗。行列式絕對值小於 1e-9 視為平行。
    /// 用途：求兩條邊延長後的交點，並知道是否平行。用法：依序給兩條線的起點與終點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_lines (0, 0, 0, 80, 0, 20, 40, 20, Row, Column, IsOverlapping)</code>
    /// </example>
    /// <param name="row1">第一條起點的列。</param>
    /// <param name="column1">第一條起點的行。</param>
    /// <param name="row2">第一條終點的列。</param>
    /// <param name="column2">第一條終點的行。</param>
    /// <param name="row3">第二條起點的列。</param>
    /// <param name="column3">第二條起點的行。</param>
    /// <param name="row4">第二條終點的列。</param>
    /// <param name="column4">第二條終點的行。</param>
    /// <returns>交點列、交點行，以及是否相交。</returns>
    public static IntersectionHit IntersectionLines(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryIntersectionLines(row1, column1, row2, column2, row3, column3, row4, column4, out IntersectionHit native))
            return native;
        return IntersectionLinesManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>線段和無限長直線的交點。交點不在線段上或兩線平行時，座標是 0，旗標是 0。</summary>
    /// <remarks>
    /// 線段與直線的交點。原理：先求兩條無限長直線的交點，再檢查交點參數是否落在線段的 0 到 1 之間。第一組兩點是線段，第二組是直線。兩點重合會失敗。
    /// 用途：看一條有限邊是否碰到一條基準直線。用法：先給線段兩端，再給直線兩端。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_segment_line (10, 0, 10, 40, 0, 20, 40, 20, Row, Column, IsOverlapping)</code>
    /// </example>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <param name="row3">直線起點的列。</param>
    /// <param name="column3">直線起點的行。</param>
    /// <param name="row4">直線終點的列。</param>
    /// <param name="column4">直線終點的行。</param>
    /// <returns>交點列、交點行，以及交點是否在線段上。</returns>
    public static IntersectionHit IntersectionSegmentLine(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryIntersectionSegmentLine(row1, column1, row2, column2, row3, column3, row4, column4, out IntersectionHit native))
            return native;
        return IntersectionSegmentLineManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>無限長直線和圓的交點。沒有交點時得到空陣列。相切時只有一個點。</summary>
    /// <remarks>
    /// 直線與圓的交點。原理：把直線參數代入圓方程，解一元二次。判別式小於 -1e-6 沒有交點，介於 -1e-6 與 0 之間當成相切。兩個根依參數由小到大排列。半徑不能是負的，零半徑可以。直線兩點重合會失敗。
    /// 用途：求一條邊和一個圓的交點。用法：給直線兩端、圓心和半徑。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_line_circle (0, -10, 0, 10, 0, 0, 5, Row, Column)</code>
    /// </example>
    /// <param name="row1">直線起點的列。</param>
    /// <param name="column1">直線起點的行。</param>
    /// <param name="row2">直線終點的列。</param>
    /// <param name="column2">直線終點的行。</param>
    /// <param name="row">圓心的列。</param>
    /// <param name="column">圓心的行。</param>
    /// <param name="radius">圓的半徑。</param>
    /// <returns>交點的列與行。</returns>
    public static IntersectionPoints IntersectionLineCircle(double row1, double column1, double row2, double column2, double row, double column, double radius)
    {
        if (NativeCore.TryIntersectionLineCircle(row1, column1, row2, column2, row, column, radius, out IntersectionPoints native))
            return native;
        return IntersectionLineCircleManaged(row1, column1, row2, column2, row, column, radius);
    }

    /// <summary>線段到無限長直線的距離。線段穿過直線時距離是 0，否則是兩個端點裡較近的垂直距離。</summary>
    /// <remarks>
    /// 線段到直線的距離。原理：看線段兩端在直線哪一側。兩端異側或落在直線上，距離是 0。否則取兩端垂直距離的較小值。直線兩點重合會失敗。線段可以退化成一點。
    /// 用途：量一條有限邊離基準直線有多遠。用法：先給線段兩端，再給直線兩端。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_sl (0, 0, 0, 10, 5, 0, 5, 20, Distance)</code>
    /// </example>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <param name="row3">直線起點的列。</param>
    /// <param name="column3">直線起點的行。</param>
    /// <param name="row4">直線終點的列。</param>
    /// <param name="column4">直線終點的行。</param>
    /// <returns>線段到直線的距離，像素。</returns>
    public static double DistanceSl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryDistanceSl(row1, column1, row2, column2, row3, column3, row4, column4, out double native))
            return native;
        return DistanceSlManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>兩個圓的交點。沒有交點時得到空陣列。相切時只有一個點。兩圓完全重合會失敗。</summary>
    /// <remarks>
    /// 兩圓交點。原理：用圓心距判斷外離、內含、相切或相交。相交時先求連心線上的垂足，再沿垂直方向加減高度。第一個點是垂足加上這個偏移，第二個點是減去偏移。半徑不能是負的。圓心重合但半徑不同時沒有交點。
    /// 用途：求兩個圓輪廓的交點。用法：給兩個圓心和兩個半徑。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_circles (0, 0, 5, 0, 6, 5, Row, Column)</code>
    /// </example>
    /// <param name="row1">第一個圓心的列。</param>
    /// <param name="column1">第一個圓心的行。</param>
    /// <param name="radius1">第一個半徑。</param>
    /// <param name="row2">第二個圓心的列。</param>
    /// <param name="column2">第二個圓心的行。</param>
    /// <param name="radius2">第二個半徑。</param>
    /// <returns>交點的列與行。</returns>
    public static IntersectionPoints IntersectionCircles(double row1, double column1, double radius1, double row2, double column2, double radius2)
    {
        if (NativeCore.TryIntersectionCircles(row1, column1, radius1, row2, column2, radius2, out IntersectionPoints native))
            return native;
        return IntersectionCirclesManaged(row1, column1, radius1, row2, column2, radius2);
    }

    /// <summary>線段和圓的交點。只算線段，不算無限長直線。沒有交點時得到空陣列。</summary>
    /// <remarks>
    /// 線段與圓的交點。原理：先求直線與圓的交點，再只留下參數落在線段上的點。半徑不能是負的。線段兩點重合會失敗。
    /// 用途：求一條有限邊和一個圓的交點。用法：給線段兩端、圓心和半徑。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_segment_circle (0, -10, 0, 10, 0, 0, 5, Row, Column)</code>
    /// </example>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <param name="row">圓心的列。</param>
    /// <param name="column">圓心的行。</param>
    /// <param name="radius">圓的半徑。</param>
    /// <returns>交點的列與行。</returns>
    public static IntersectionPoints IntersectionSegmentCircle(double row1, double column1, double row2, double column2, double row, double column, double radius)
    {
        if (NativeCore.TryIntersectionSegmentCircle(row1, column1, row2, column2, row, column, radius, out IntersectionPoints native))
            return native;
        return IntersectionSegmentCircleManaged(row1, column1, row2, column2, row, column, radius);
    }

    /// <summary>建立量測矩形。剖面沿 Phi 從中心往兩側各 Length1。Phi 為 0 時沿行方向。</summary>
    /// <remarks>
    /// 量測矩形。原理：記下中心、角度、半長、半寬、影像尺寸與內插方式，之後交給 measure_pos。Length1 至少要 1，Length2 不能是負的。Width 和 Height 至少要 2。Interpolation 只能是 nearest_neighbor、bilinear 或 bicubic。
    /// 用途：準備一條之後要找邊緣的量測帶。用法：給中心、角度、半長、半寬、影像寬高與內插，得到控制代碼。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_measure_rectangle2 (120, 100, 0, 40, 5, 640, 480, 'bilinear', MeasureHandle)</code>
    /// </example>
    /// <param name="row">量測矩形中心的列。</param>
    /// <param name="column">量測矩形中心的行。</param>
    /// <param name="phi">長軸角度，弳度。0 指向右方。</param>
    /// <param name="length1">沿長軸的半長，像素。</param>
    /// <param name="length2">沿短軸的半寬，像素。剖面會在這個寬度裡平均。</param>
    /// <param name="width">影像寬。</param>
    /// <param name="height">影像高。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear 或 bicubic。</param>
    /// <returns>量測矩形控制代碼。</returns>
    public static MeasureRectangle2 GenMeasureRectangle2(double row, double column, double phi, double length1, double length2, int width, int height, string interpolation)
    {
        string mode = (interpolation ?? "bilinear").Trim().Trim('\'').Trim('"').ToLowerInvariant();
        if (mode is not ("nearest_neighbor" or "bilinear" or "bicubic"))
            throw new ArgumentException("Interpolation 只能是 nearest_neighbor、bilinear 或 bicubic");
        if (length1 < 1 || length2 < 0)
            throw new ArgumentOutOfRangeException(nameof(length1), "Length1 至少要 1，Length2 不能是負的");
        if (width < 2 || height < 2)
            throw new ArgumentOutOfRangeException(nameof(width), "Width 和 Height 至少要 2");
        return new MeasureRectangle2(row, column, phi, length1, length2, width, height, mode);
    }

    /// <summary>關閉量測矩形或量測弧。關閉後再量會失敗。</summary>
    /// <remarks>
    /// 量測物件的關閉。原理：只改控制代碼的狀態，不釋放影像。變數還在，只是不能再量。已經關閉的控制代碼再關一次會失敗。矩形和圓弧都可以關。
    /// 用途：結束這條量測，避免後面誤用。用法：把 gen_measure_rectangle2 或 gen_measure_arc 得到的控制代碼交進來。
    /// </remarks>
    /// <example>
    /// <code>Vizion.close_measure (MeasureHandle)</code>
    /// </example>
    /// <param name="handle">gen_measure_rectangle2 或 gen_measure_arc 建立的量測。</param>
    public static void CloseMeasure(MeasureObject handle)
    {
        if (handle == null)
            throw new ArgumentException("MeasureHandle 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
        if (handle.Closed)
            throw new InvalidOperationException("量測物件已經 close_measure");
        handle.Close();
    }

    /// <summary>沿量測矩形或量測弧找邊緣。找不到時回傳空陣列。Select 的 best 是振幅最大的一個。</summary>
    /// <remarks>
    /// 量測邊緣。原理：沿矩形長軸或圓弧以 0.5 像素取樣，並在 Length2 或 AnnulusRadius 寬度裡平均。影像外或定義域外的點不列入平均。剖面再以 0.5 的步長重取，平滑後用中央差分找梯度峰，拋物線收到次像素。第一個 Distance 是離起點的距離，其後是相鄰邊緣的間距。找不到邊緣時回傳空陣列。控制代碼無效、已關閉，或影像尺寸和建立時不同，會失敗。
    /// 用途：在一條量測帶或圓弧上找出邊緣位置、梯度與間距。用法：給影像、量測控制代碼、Sigma、Threshold、Transition 與 Select。
    /// </remarks>
    /// <example>
    /// <code>Vizion.measure_pos (Image, MeasureHandle, 1, 20, 'all', 'all', RowEdge, ColumnEdge, Amplitude, Distance)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="handle">gen_measure_rectangle2 或 gen_measure_arc 建立且尚未關閉的量測。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻，灰階。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、first、last 或 best。</param>
    /// <returns>邊緣的列、行、梯度與距離。</returns>
    public static MeasurePosResult MeasurePos(ImageBuffer image, MeasureObject handle, double sigma, double threshold, string transition, string select)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (handle == null)
            throw new ArgumentException("MeasureHandle 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
        if (handle.Closed)
            throw new InvalidOperationException("量測物件已經 close_measure");
        if (image.Width != handle.Width || image.Height != handle.Height)
            throw new InvalidOperationException($"影像是 {image.Width}×{image.Height}，量測 是 {handle.Width}×{handle.Height}");
        int transitionCode = GaugeTransition(transition);
        int selectCode = GaugeSelect(select);
        int interpolation = MeasureInterpolation(handle.Interpolation);
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : GaugeMask(image.Domain, image.Width, image.Height);
        if (handle is MeasureArc arc)
        {
            if (NativeCore.TryMeasurePosArc(gray, domain, image.Width, image.Height, arc, interpolation, sigma, threshold, transitionCode, selectCode, out MeasurePosResult arcNative))
                return arcNative;
            return MeasurePosArcManaged(gray, domain, image.Width, image.Height, arc, interpolation, sigma, threshold, transitionCode, selectCode);
        }
        if (handle is not MeasureRectangle2 rect)
            throw new ArgumentException("MeasureHandle 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
        if (NativeCore.TryMeasurePos(gray, domain, image.Width, image.Height, rect, interpolation, sigma, threshold, transitionCode, selectCode, out MeasurePosResult native))
            return native;
        return MeasurePosManaged(gray, domain, image.Width, image.Height, rect, interpolation, sigma, threshold, transitionCode, selectCode);
    }

    internal static int MeasureInterpolation(string interpolation) => interpolation switch
    {
        "nearest_neighbor" => 0,
        "bicubic" => 2,
        _ => 1,
    };

    static LinePositionResult LinePositionManaged(double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        if (Math.Abs(drow) < 1e-12 && Math.Abs(dcol) < 1e-12)
            throw new InvalidOperationException("兩個點重合，沒有方向");
        return new LinePositionResult((row1 + row2) / 2.0, (column1 + column2) / 2.0, GaugeHypot(drow, dcol), Math.Atan2(drow, dcol));
    }

    static double MeasureCross(double rowA, double colA, double rowB, double colB) => rowA * colB - colA * rowB;

    static bool MeasureOnSegment(double row, double column, double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double length2 = drow * drow + dcol * dcol;
        double scale = 0;
        if (length2 >= 1e-12)
            scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
        if (scale < -1e-6 || scale > 1 + 1e-6)
            return false;
        if (scale < 0)
            return GaugeHypot(row - row1, column - column1) <= 1e-4;
        if (scale > 1)
            return GaugeHypot(row - row2, column - column2) <= 1e-4;
        return GaugeHypot(row - (row1 + scale * drow), column - (column1 + scale * dcol)) <= 1e-4;
    }

    static IntersectionHit IntersectionSegmentsManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double drow1 = row2 - row1;
        double dcol1 = column2 - column1;
        double drow2 = row4 - row3;
        double dcol2 = column4 - column3;
        double den = MeasureCross(drow1, dcol1, drow2, dcol2);
        if (Math.Abs(den) >= 1e-9)
        {
            double t = MeasureCross(row3 - row1, column3 - column1, drow2, dcol2) / den;
            double u = MeasureCross(row3 - row1, column3 - column1, drow1, dcol1) / den;
            if (t >= -1e-6 && t <= 1 + 1e-6 && u >= -1e-6 && u <= 1 + 1e-6)
                return new IntersectionHit(row1 + t * drow1, column1 + t * dcol1, 1);
            return new IntersectionHit(0, 0, 0);
        }
        if (MeasureOnSegment(row1, column1, row3, column3, row4, column4))
            return new IntersectionHit(row1, column1, 1);
        if (MeasureOnSegment(row2, column2, row3, column3, row4, column4))
            return new IntersectionHit(row2, column2, 1);
        if (MeasureOnSegment(row3, column3, row1, column1, row2, column2))
            return new IntersectionHit(row3, column3, 1);
        if (MeasureOnSegment(row4, column4, row1, column1, row2, column2))
            return new IntersectionHit(row4, column4, 1);
        return new IntersectionHit(0, 0, 0);
    }

    static IntersectionHit IntersectionLinesManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double drow1 = row2 - row1;
        double dcol1 = column2 - column1;
        double drow2 = row4 - row3;
        double dcol2 = column4 - column3;
        if (GaugeHypot(drow1, dcol1) < 1e-9 || GaugeHypot(drow2, dcol2) < 1e-9)
            throw new InvalidOperationException("直線的兩個點重疊");
        double den = MeasureCross(drow1, dcol1, drow2, dcol2);
        if (Math.Abs(den) < 1e-9)
            return new IntersectionHit(0, 0, 0);
        double along = MeasureCross(row3 - row1, column3 - column1, drow2, dcol2) / den;
        return new IntersectionHit(row1 + along * drow1, column1 + along * dcol1, 1);
    }

    static IntersectionHit IntersectionSegmentLineManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double drow1 = row2 - row1;
        double dcol1 = column2 - column1;
        double drow2 = row4 - row3;
        double dcol2 = column4 - column3;
        if (GaugeHypot(drow1, dcol1) < 1e-9 || GaugeHypot(drow2, dcol2) < 1e-9)
            throw new InvalidOperationException("直線的兩個點重疊");
        double den = MeasureCross(drow1, dcol1, drow2, dcol2);
        if (Math.Abs(den) < 1e-9)
            return new IntersectionHit(0, 0, 0);
        double along = MeasureCross(row3 - row1, column3 - column1, drow2, dcol2) / den;
        if (along < -1e-9 || along > 1 + 1e-9)
            return new IntersectionHit(0, 0, 0);
        return new IntersectionHit(row1 + along * drow1, column1 + along * dcol1, 1);
    }

    static List<(double T, double Row, double Column)> MeasureCircleHits(double row1, double column1, double row2, double column2, double centerRow, double centerCol, double radius)
    {
        if (radius < 0)
            throw new InvalidOperationException("半徑不能是負的");
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double quadA = drow * drow + dcol * dcol;
        if (quadA < 1e-12)
            throw new InvalidOperationException("直線的兩個點不能重合");
        double relRow = row1 - centerRow;
        double relCol = column1 - centerCol;
        double quadB = 2.0 * (relRow * drow + relCol * dcol);
        double quadC = relRow * relRow + relCol * relCol - radius * radius;
        double disc = quadB * quadB - 4.0 * quadA * quadC;
        var hits = new List<(double T, double Row, double Column)>();
        if (disc < -1e-6)
            return hits;
        if (disc < 0)
            disc = 0;
        double root = Math.Sqrt(disc);
        double first = (-quadB - root) / (2.0 * quadA);
        hits.Add((first, row1 + first * drow, column1 + first * dcol));
        if (root > 1e-6)
        {
            double second = (-quadB + root) / (2.0 * quadA);
            hits.Add((second, row1 + second * drow, column1 + second * dcol));
        }
        return hits;
    }

    static IntersectionPoints MeasurePackHits(List<(double T, double Row, double Column)> hits)
    {
        return new IntersectionPoints(hits.Select(hit => hit.Row).ToArray(), hits.Select(hit => hit.Column).ToArray());
    }

    static IntersectionPoints IntersectionLineCircleManaged(double row1, double column1, double row2, double column2, double row, double column, double radius)
    {
        return MeasurePackHits(MeasureCircleHits(row1, column1, row2, column2, row, column, radius));
    }

    static IntersectionPoints IntersectionSegmentCircleManaged(double row1, double column1, double row2, double column2, double row, double column, double radius)
    {
        return MeasurePackHits(MeasureCircleHits(row1, column1, row2, column2, row, column, radius).Where(hit => hit.T >= -1e-6 && hit.T <= 1 + 1e-6).ToList());
    }

    static double DistanceSlManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double drow = row4 - row3;
        double dcol = column4 - column3;
        double length = GaugeHypot(drow, dcol);
        if (length < 1e-12)
            throw new InvalidOperationException("直線的兩個點不能重合");
        double side1 = MeasureCross(drow, dcol, row1 - row3, column1 - column3) / length;
        double side2 = MeasureCross(drow, dcol, row2 - row3, column2 - column3) / length;
        if (side1 * side2 <= 0)
            return 0;
        return Math.Min(Math.Abs(side1), Math.Abs(side2));
    }

    static IntersectionPoints IntersectionCirclesManaged(double row1, double column1, double radius1, double row2, double column2, double radius2)
    {
        if (radius1 < 0 || radius2 < 0)
            throw new InvalidOperationException("半徑不能是負的");
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double dist = GaugeHypot(drow, dcol);
        if (dist < 1e-9)
        {
            if (Math.Abs(radius1 - radius2) < 1e-6)
                throw new InvalidOperationException("兩圓重合，交點無限多");
            return new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        }
        if (dist > radius1 + radius2 + 1e-6 || dist < Math.Abs(radius1 - radius2) - 1e-6)
            return new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        double along = (radius1 * radius1 - radius2 * radius2 + dist * dist) / (2.0 * dist);
        double height = Math.Sqrt(Math.Max(radius1 * radius1 - along * along, 0));
        double midRow = row1 + along * drow / dist;
        double midCol = column1 + along * dcol / dist;
        if (height < 1e-6)
            return new IntersectionPoints(new[] { midRow }, new[] { midCol });
        double offRow = -height * dcol / dist;
        double offCol = height * drow / dist;
        return new IntersectionPoints(new[] { midRow + offRow, midRow - offRow }, new[] { midCol + offCol, midCol - offCol });
    }

    static double MeasureCubic(double offset)
    {
        double span = Math.Abs(offset);
        double square = span * span;
        double cube = square * span;
        if (span <= 1)
            return 1.5 * cube - 2.5 * square + 1;
        if (span < 2)
            return -0.5 * cube + 2.5 * square - 4 * span + 2;
        return 0;
    }

    static double MeasureSample(byte[] gray, byte[]? domain, int width, int height, double column, double row, int interpolation)
    {
        if (interpolation == 0)
        {
            column = GaugeRound(column);
            row = GaugeRound(row);
        }
        if (interpolation != 2)
            return GaugeSample(gray, domain, width, height, column, row);
        if (column < 0 || row < 0 || column > width - 1 || row > height - 1)
            return double.NaN;
        if (domain != null)
        {
            int ix = Math.Clamp(GaugeRound(column), 0, width - 1);
            int iy = Math.Clamp(GaugeRound(row), 0, height - 1);
            if (domain[iy * width + ix] <= 0)
                return double.NaN;
        }
        int row0 = (int)Math.Floor(row);
        int col0 = (int)Math.Floor(column);
        double total = 0;
        for (int rowOffset = -1; rowOffset <= 2; rowOffset++)
        {
            int rawRow = row0 + rowOffset;
            int iy = Math.Clamp(rawRow, 0, height - 1);
            double rowWeight = MeasureCubic(rowOffset - (row - row0));
            for (int colOffset = -1; colOffset <= 2; colOffset++)
            {
                int rawCol = col0 + colOffset;
                int ix = Math.Clamp(rawCol, 0, width - 1);
                double colWeight = MeasureCubic(colOffset - (column - col0));
                total += gray[iy * width + ix] * rowWeight * colWeight;
            }
        }
        return total;
    }

    static double ProfileSample(double[] band, int count, double x, double y)
    {
        if (x < 0 || y < 0 || x > count - 1 || y > 2)
            return double.NaN;
        int x0 = (int)Math.Floor(x);
        int y0 = (int)Math.Floor(y);
        int x1 = Math.Min(x0 + 1, count - 1);
        int y1 = Math.Min(y0 + 1, 2);
        double dx = x - x0;
        double dy = y - y0;
        double top = band[y0 * count + x0] * (1 - dx) + band[y0 * count + x1] * dx;
        double bottom = band[y1 * count + x0] * (1 - dx) + band[y1 * count + x1] * dx;
        return top * (1 - dy) + bottom * dy;
    }

    static MeasurePosResult MeasurePosManaged(byte[] gray, byte[]? domain, int width, int height, MeasureRectangle2 handle, int interpolation, double sigma, double threshold, int transition, int select)
    {
        double sine = Math.Sin(handle.Phi);
        double cosine = Math.Cos(handle.Phi);
        double row1 = handle.Row - handle.Length1 * sine;
        double col1 = handle.Column - handle.Length1 * cosine;
        double row2 = handle.Row + handle.Length1 * sine;
        double col2 = handle.Column + handle.Length1 * cosine;
        double real = GaugeHypot(col2 - col1, row2 - row1);
        if (real < 1.5)
            return new MeasurePosResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        int count = (int)(real / 0.5) + 1;
        int half = Math.Max(0, GaugeRound(handle.Length2));
        double dx = (col2 - col1) / real;
        double dy = (row2 - row1) / real;
        var band = new double[count * 3];
        for (int index = 0; index < count; index++)
        {
            double distance = real * index / (count - 1);
            double sampleCol = col1 + dx * distance;
            double sampleRow = row1 + dy * distance;
            double sum = 0;
            int finite = 0;
            for (int offset = -half; offset <= half; offset++)
            {
                double value = MeasureSample(gray, domain, width, height, sampleCol - dy * offset, sampleRow + dx * offset, interpolation);
                if (double.IsFinite(value))
                {
                    sum += value;
                    finite++;
                }
            }
            double profile = finite == 0 ? double.NaN : sum / finite;
            band[index] = profile;
            band[count + index] = profile;
            band[2 * count + index] = profile;
        }
        double locateLength = count - 1;
        int locateCount = (int)(locateLength / 0.5) + 1;
        var xs = new double[locateCount];
        var values = new double[locateCount];
        var gradient = new double[locateCount];
        var stamps = new double[locateCount];
        for (int index = 0; index < locateCount; index++)
        {
            stamps[index] = locateLength * index / (locateCount - 1);
            xs[index] = stamps[index];
            values[index] = ProfileSample(band, count, xs[index], 1);
            gradient[index] = double.NaN;
        }
        double spacing = stamps[1] - stamps[0];
        GaugeSmooth(values, sigma, 0.5);
        for (int index = 1; index < locateCount - 1; index++)
        {
            if (double.IsFinite(values[index - 1]) && double.IsFinite(values[index + 1]))
                gradient[index] = (values[index + 1] - values[index - 1]) / (2 * 0.5);
        }
        var hits = new List<(double Distance, double Amplitude)>();
        for (int index = 2; index < locateCount - 2; index++)
        {
            double left = gradient[index - 1];
            double mid = gradient[index];
            double right = gradient[index + 1];
            if (!double.IsFinite(left) || !double.IsFinite(mid) || !double.IsFinite(right))
                continue;
            bool positive = mid >= threshold && mid >= left && mid > right;
            bool negative = mid <= -threshold && mid <= left && mid < right;
            if (transition == 1 && !positive)
                continue;
            if (transition == 2 && !negative)
                continue;
            if (transition == 0 && !(positive || negative))
                continue;
            double denom = left - 2 * mid + right;
            double delta = Math.Abs(denom) < 1e-9 ? 0 : 0.5 * (left - right) / denom;
            delta = Math.Clamp(delta, -1, 1);
            hits.Add(((index + delta) * spacing, mid));
        }
        hits.Sort((left, right) => left.Distance.CompareTo(right.Distance));
        if (hits.Count == 0)
            return new MeasurePosResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (select == 2)
            hits = hits.GetRange(0, 1);
        else if (select == 3)
            hits = hits.GetRange(hits.Count - 1, 1);
        else if (select != 0)
        {
            int best = 0;
            for (int index = 1; index < hits.Count; index++)
            {
                if (Math.Abs(hits[index].Amplitude) > Math.Abs(hits[best].Amplitude))
                    best = index;
            }
            hits = new List<(double Distance, double Amplitude)> { hits[best] };
        }
        double scale = real / Math.Max(count - 1, 1);
        var rows = new double[hits.Count];
        var columns = new double[hits.Count];
        var amplitudes = new double[hits.Count];
        var distances = new double[hits.Count];
        double previous = 0;
        for (int index = 0; index < hits.Count; index++)
        {
            double distance = hits[index].Distance * scale;
            rows[index] = row1 + dy * distance;
            columns[index] = col1 + dx * distance;
            amplitudes[index] = hits[index].Amplitude;
            distances[index] = index == 0 ? distance : distance - previous;
            previous = distance;
        }
        return new MeasurePosResult(rows, columns, amplitudes, distances);
    }
}
