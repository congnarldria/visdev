namespace Vizion;

/// <summary>折線的條數、最長長度、方向與中心。</summary>
public readonly struct ContourLineFacts
{
    public ContourLineFacts(double count, double length, double phi, double row, double column)
    {
        Count = count;
        Length = length;
        Phi = phi;
        Row = row;
        Column = column;
    }

    public double Count { get; }
    public double Length { get; }
    public double Phi { get; }
    public double Row { get; }
    public double Column { get; }
}

/// <summary>Zernike 次像素邊緣與全部邊緣點。</summary>
public readonly struct ZernikeEdges
{
    public ZernikeEdges(EdgePoint[][] contours, double[] rows, double[] columns)
    {
        Contours = contours;
        Rows = rows;
        Columns = columns;
    }

    public EdgePoint[][] Contours { get; }
    public double[] Rows { get; }
    public double[] Columns { get; }
}

/// <summary>輪廓的最小旋轉外接矩形。</summary>
public readonly struct ContourRectangle2
{
    public ContourRectangle2(double row, double column, double phi, double length1, double length2)
    {
        Row = row;
        Column = column;
        Phi = phi;
        Length1 = length1;
        Length2 = length2;
    }

    public double Row { get; }
    public double Column { get; }
    public double Phi { get; }
    public double Length1 { get; }
    public double Length2 { get; }
}

/// <summary>輪廓點估計的橢圓軸。</summary>
public readonly struct ContourEllipseAxis
{
    public ContourEllipseAxis(double ra, double rb, double phi)
    {
        Ra = ra;
        Rb = rb;
        Phi = phi;
    }

    public double Ra { get; }
    public double Rb { get; }
    public double Phi { get; }
}

public static partial class Operators
{
    /// <summary>細線有幾條、朝哪。</summary>
    /// <remarks>
    /// 細線有幾條、朝哪。原理：和 lines_gauss 同一套 Hessian 脊線中心。MinStrength 不能是負的。LightDark 只接受 light、dark 或 both。Count 不算孤立的一個點。Length 是最長那條相鄰中心的距離和。Phi 收在 −π/2 到 π/2，水平是 0，垂直是 π/2。沒有線時五個數都是 0。同一條線從哪一頭起算都得到同一個方向。彩色先轉成亮度。
    /// 用途：量細線有幾條、最長那條朝哪。用法：給影像、平滑標準差、最小強度和亮暗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.ridge_stats (Image, 1, 8, 'dark', Count, Length, Phi, Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑標準差。</param>
    /// <param name="minStrength">中心至少要多強。</param>
    /// <param name="lightDark">light、dark 或 both。</param>
    /// <returns>條數、最長長度、方向與中心。</returns>
    public static ContourLineFacts RidgeStats(ImageBuffer image, double sigma, double minStrength, string lightDark)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int kind = RidgePolarity(lightDark);
        if (!(sigma > 0))
            throw new ArgumentException("Sigma 必須大於 0");
        if (minStrength < 0)
            throw new ArgumentException("MinStrength 不能是負的");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        if (NativeCore.TryRidgeStats(gray, domain, image.Width, image.Height, sigma, minStrength, kind, out ContourLineFacts native))
            return native;
        return RidgeStatsManaged(gray, domain, image.Width, image.Height, sigma, minStrength, kind);
    }

    /// <summary>Zernike 次像素邊緣。</summary>
    /// <remarks>
    /// Zernike 次像素邊緣。原理：Size 要是 5 以上的奇數。MinAmp 要大於 0。在單位圓上以 5×5 子取樣算 1 階和 2 階 Zernike 矩，得到邊緣離像素中心的距離和法線。視窗裡的階躍要大於 MinAmp，而且邊緣要落在中心像素附近。邊界用複製。視窗碰到影像邊緣的像素不算。輪廓順序與這份 OpenCV 5 的連通標號相同。同一塊 8 連通的點依切線方向排序。彩色先轉成亮度。沒有邊緣時得到空輪廓和空的列、行。
    /// 用途：把邊緣定到次像素。用法：給影像、奇數視窗和最小階躍。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edges_zernike (Image, Edges, 7, 30, Row, Column)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="size">奇數視窗。</param>
    /// <param name="minAmp">階躍至少要多少灰階。</param>
    /// <returns>次像素邊緣，以及全部邊緣的列與行。</returns>
    public static ZernikeEdges EdgesZernike(ImageBuffer image, int size, double minAmp)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (size < 5 || size % 2 == 0)
            throw new ArgumentException("Size 要是 5 以上的奇數");
        if (!(minAmp > 0))
            throw new ArgumentException("MinAmp 要大於 0");
        byte[] gray = image.GrayBytes();
        int native = NativeCore.TryEdgesZernike(gray, image.Width, image.Height, size, minAmp, out ZernikeEdges found);
        if (native == 0)
            return found;
        return EdgesZernikeManaged(gray, image.Width, image.Height, size, minAmp);
    }

    /// <summary>把邊緣強度畫成灰階。</summary>
    /// <remarks>
    /// 把邊緣強度畫成灰階。原理：Alpha 必須大於 0。高斯導數的梯度在法線上做拋物線內插，只有次像素邊緣所在的那個整數像素有值。數字是梯度大小，銀行家捨入後夾到 0 到 255。彩色先轉成亮度。有定義域時，定義域外是 0。平坦影像全部是 0。
    /// 用途：看邊緣強度，用來決定門檻。用法：給影像和平滑標準差。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_response (Image, Response, 1)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="alpha">平滑標準差。</param>
    /// <returns>邊緣強度圖。</returns>
    public static ImageBuffer EdgeResponse(ImageBuffer image, double alpha)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!(alpha > 0))
            throw new ArgumentException("Alpha 必須大於 0");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        var output = new byte[gray.Length];
        if (!NativeCore.TryEdgeResponse(gray, domain, image.Width, image.Height, alpha, output))
            EdgeResponseManaged(gray, domain, image.Width, image.Height, alpha, output);
        return MoreGray(image, output);
    }

    /// <summary>邊緣變成區域。</summary>
    /// <remarks>
    /// 邊緣變成區域。原理：Alpha 必須大於 0。MinAmplitude 不能是負的。區域畫在梯度峰值的整數像素上。不相連的邊各自一個物件，順序與這份 OpenCV 5 的連通標號相同。沒有留下任何點時得到空的物件陣列。彩色先轉成亮度。
    /// 用途：把邊緣收成可量面積的區域。用法：給影像、平滑標準差和最小梯度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_region (Image, Region, 1, 20)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="alpha">平滑標準差。</param>
    /// <param name="minAmplitude">梯度至少要多大。</param>
    /// <returns>每條不相連邊緣一個區域。</returns>
    public static Region[] EdgeRegion(ImageBuffer image, double alpha, double minAmplitude)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!(alpha > 0))
            throw new ArgumentException("Alpha 必須大於 0");
        if (minAmplitude < 0)
            throw new ArgumentException("MinAmplitude 不能是負的");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        if (NativeCore.TryEdgeRegion(gray, domain, image.Width, image.Height, alpha, minAmplitude, out Region[]? native) && native != null)
            return native;
        return EdgeRegionManaged(gray, domain, image.Width, image.Height, alpha, minAmplitude);
    }

    /// <summary>邊緣在哪、朝哪。</summary>
    /// <remarks>
    /// 邊緣在哪、朝哪。原理：Alpha 必須大於 0。MinAmplitude 不能是負的。Row 和 Column 是最長那條的次像素中心，可以落在兩個整數像素中間。Phi 收在 −π/2 到 π/2，垂直是 π/2。沒有邊時五個數都是 0。孤立的一個點不算一條。彩色先轉成亮度。
    /// 用途：量邊緣有幾條、最長那條朝哪。用法：給影像、平滑標準差和最小梯度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_stats (Image, 1, 20, Count, Length, Phi, Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="alpha">平滑標準差。</param>
    /// <param name="minAmplitude">梯度至少要多大。</param>
    /// <returns>條數、最長長度、方向與次像素中心。</returns>
    public static ContourLineFacts EdgeStats(ImageBuffer image, double alpha, double minAmplitude)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!(alpha > 0))
            throw new ArgumentException("Alpha 必須大於 0");
        if (minAmplitude < 0)
            throw new ArgumentException("MinAmplitude 不能是負的");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        if (NativeCore.TryEdgeStats(gray, domain, image.Width, image.Height, alpha, minAmplitude, out ContourLineFacts native))
            return native;
        return EdgeStatsManaged(gray, domain, image.Width, image.Height, alpha, minAmplitude);
    }

    /// <summary>輪廓的最小旋轉外接矩形。</summary>
    /// <remarks>
    /// 輪廓的最小旋轉外接矩形。原理：每一條輪廓一組。點先收成 float32，再求最小外接矩形。長邊是 Length1，短邊是 Length2，都是半長。長邊角度收在 −90 到 90 度，90 度收成 −90 度。沒有輪廓時失敗，訊息是「沒有輪廓」。少於 3 點時失敗，訊息是「旋轉矩形至少要 3 個點」。
    /// 用途：得到包住輪廓的最小旋轉矩形。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_rectangle2_xld (XLD, Row, Column, Phi, Length1, Length2)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>每條輪廓的中心、長邊角度和兩個半長。</returns>
    public static ContourRectangle2[] SmallestRectangle2Xld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("沒有輪廓");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        for (int i = 0; i < lengths.Length; i++)
        {
            if (lengths[i] < 3)
                throw new ArgumentException("旋轉矩形至少要 3 個點");
        }
        if (NativeCore.TrySmallestRectangle2Xld(cols, rows, lengths, out ContourRectangle2[]? native) && native != null)
            return native;
        return Rectangle2XldManaged(cols, rows, lengths);
    }

    /// <summary>把輪廓擬合成直線段。</summary>
    /// <remarks>
    /// 把輪廓擬合成直線段。原理：Mode 只接受 no、drop 或 gauss，不分大小寫。Iterations 不能是負的。每條輪廓換成它在直線上的投影範圍，輸出兩點。no 每個點一樣重。gauss 依離直線的距離做高斯加權，Iterations 為 0 時做 4 次。drop 會把離直線較遠的點拿掉。點都在直線上時，三種結果一樣。沒有輪廓時失敗，訊息是「沒有輪廓」。少於兩點或點都重疊時失敗，訊息是「點太少，不能擬合直線」。
    /// 用途：把彎曲或帶飛點的輪廓收成直線段。用法：給輪廓、模式和次數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.regress_contours_xld (Contours, RegressContours, 'no', 0)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="mode">no、drop 或 gauss。</param>
    /// <param name="iterations">加權或剔除的次數。gauss 填 0 時做 4 次。</param>
    /// <returns>每條輪廓一條兩點直線段。</returns>
    public static EdgePoint[][] RegressContoursXld(EdgePoint[][] contours, string mode, int iterations)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (mode == null)
            throw new ArgumentNullException(nameof(mode));
        if (contours.Length == 0)
            throw new ArgumentException("沒有輪廓");
        string kind = ContourWord(mode);
        int code = kind switch
        {
            "no" => 0,
            "drop" => 1,
            "gauss" => 2,
            _ => -1
        };
        if (code < 0)
            throw new ArgumentException("Mode 只能是 no、drop 或 gauss");
        if (iterations < 0)
            throw new ArgumentException("Iterations 不能是負的");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        int native = NativeCore.TryRegressContoursXld(cols, rows, lengths, code, iterations, out EdgePoint[][]? fitted);
        if (native == -2)
            throw new ArgumentException("點太少，不能擬合直線");
        if (native == 0 && fitted != null)
            return fitted;
        return RegressContoursManaged(cols, rows, lengths, code, iterations);
    }

    /// <summary>輪廓的方向。</summary>
    /// <remarks>
    /// 輪廓的方向。原理：用點的主軸，0 是向右，正值在畫面上往下轉。角度收在 −π/2 到 π/2。不是填滿後的區域方向。一條輪廓一個角度。沒有輪廓時失敗，訊息是「沒有輪廓」。點都重疊時失敗，訊息是「點都重疊，沒有方向」。
    /// 用途：量輪廓朝哪。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.orientation_xld (Contours, Phi)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>每條輪廓的長軸角度。</returns>
    public static double[] OrientationXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("沒有輪廓");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        int native = NativeCore.TryOrientationXld(cols, rows, lengths, out double[]? phis);
        if (native == -2)
            throw new ArgumentException("點都重疊，沒有方向");
        if (native == 0 && phis != null)
            return phis;
        return OrientationXldManaged(cols, rows, lengths);
    }

    /// <summary>用輪廓點估計橢圓。</summary>
    /// <remarks>
    /// 用輪廓點估計橢圓。原理：Ra 和 Rb 是 2 倍的標準差，分母是點數，不是區域版 elliptic_axis 的半徑。點如果只在邊界上，半徑會和填滿的橢圓不同。0 是向右，角度收在 −π/2 到 π/2。每條輪廓一組。沒有輪廓時失敗，訊息是「沒有輪廓」。少於兩點或點都重疊時失敗，訊息是「點太少，不能估計橢圓」。
    /// 用途：用輪廓點估計橢圓的長短軸。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.elliptic_axis_xld (XLD, Ra, Rb, Phi)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>每條輪廓的長軸、短軸和角度。</returns>
    public static ContourEllipseAxis[] EllipticAxisXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("沒有輪廓");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        int native = NativeCore.TryEllipticAxisXld(cols, rows, lengths, out ContourEllipseAxis[]? nativeAxes);
        if (native == -2)
            throw new ArgumentException("點太少，不能估計橢圓");
        if (native == 0 && nativeAxes != null)
            return nativeAxes;
        return EllipticAxisXldManaged(cols, rows, lengths);
    }

    /// <summary>把折線的轉角修成圓弧。</summary>
    /// <remarks>
    /// 把折線的轉角修成圓弧。原理：Row 和 Col 的長度要相同，而且至少兩個點。半徑不能是負的。Sampling 要大於 0，並四捨五入成圓弧上的取點間隔，至少 1。首尾距離小於 1e-6 時當成封閉。半徑 0 或核心少於 3 點時就是原來的折線。圓弧半徑太大時縮到相鄰線段的一半。接近直線或折返的轉角不修。重合點在修圓角時只留一個。
    /// 用途：把折線轉角修圓。用法：給列、行、半徑和取樣間隔。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_contour_polygon_rounded_xld (Contour, [0, 0, 20], [0, 20, 20], 5, 1)</code>
    /// </example>
    /// <param name="rows">折線的列。</param>
    /// <param name="columns">折線的行。</param>
    /// <param name="radius">圓角半徑。</param>
    /// <param name="sampling">圓弧上相鄰點的大約間距。</param>
    /// <returns>圓角後的一條輪廓。</returns>
    public static EdgePoint[][] GenContourPolygonRoundedXld(double[] rows, double[] columns, double radius, double sampling)
    {
        if (rows == null)
            throw new ArgumentNullException(nameof(rows));
        if (columns == null)
            throw new ArgumentNullException(nameof(columns));
        if (rows.Length != columns.Length || rows.Length < 2)
            throw new ArgumentException("Row 和 Col 的長度要相同，而且至少兩個點");
        if (radius < 0 || !(sampling > 0))
            throw new ArgumentException("半徑不能是負的，Sampling 要大於 0");
        int native = NativeCore.TryGenContourPolygonRoundedXld(rows, columns, radius, sampling, out EdgePoint[]? contour);
        if (native == 0 && contour != null)
            return new[] { contour };
        return new[] { RoundedPolygonManaged(rows, columns, radius, sampling) };
    }
}
