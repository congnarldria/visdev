namespace Vizion;

/// <summary>輪廓的正外包矩形，座標可以是小數。</summary>
public readonly struct ContourBox
{
    public ContourBox(double row1, double column1, double row2, double column2)
    {
        Row1 = row1;
        Column1 = column1;
        Row2 = row2;
        Column2 = column2;
    }

    public double Row1 { get; }
    public double Column1 { get; }
    public double Row2 { get; }
    public double Column2 { get; }
}

/// <summary>兩組輪廓的最近距離與最遠點距。</summary>
public readonly struct ContourDistance
{
    public ContourDistance(double min, double max)
    {
        Min = min;
        Max = max;
    }

    public double Min { get; }
    public double Max { get; }
}

public static partial class Operators
{
    /// <summary>輪廓的正外包矩形。</summary>
    /// <remarks>
    /// 輪廓的正外包矩形。原理：每一條輪廓一組，列與行分別取點的最小值和最大值。沒有輪廓時失敗，訊息是「沒有輪廓」。空輪廓失敗，訊息是「輪廓是空的」。只有一個點時，上下左右都是那個點。
    /// 用途：得到輪廓佔住的軸對齊範圍。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_rectangle1_xld (XLD, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>每條輪廓的上、左、下、右。</returns>
    public static ContourBox[] SmallestRectangle1Xld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("沒有輪廓");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        for (int i = 0; i < lengths.Length; i++)
        {
            if (lengths[i] < 1)
                throw new ArgumentException("輪廓是空的");
        }
        if (NativeCore.TrySmallestRectangle1Xld(cols, rows, lengths, out ContourBox[]? native) && native != null)
            return native;
        return Rectangle1XldManaged(cols, rows, lengths);
    }

    /// <summary>輪廓的最小外包圓。</summary>
    /// <remarks>
    /// 輪廓的最小外包圓。原理：點先收成 float32，再走與 OpenCV minEnclosingCircle 相同的 Welzl 步驟。點數大於 10 時，先用點數和首尾座標的位元當種子打亂。單點半徑是 1e-4。沒有輪廓或空輪廓時失敗。
    /// 用途：得到包住輪廓的最小圓。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_circle_xld (XLD, Row, Column, Radius)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>每條輪廓的圓心列、圓心行與半徑。</returns>
    public static EnclosingCircle[] SmallestCircleXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (contours.Length == 0)
            throw new ArgumentException("沒有輪廓");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        for (int i = 0; i < lengths.Length; i++)
        {
            if (lengths[i] < 1)
                throw new ArgumentException("輪廓是空的");
        }
        if (NativeCore.TrySmallestCircleXld(cols, rows, lengths, out EnclosingCircle[]? native) && native != null)
            return native;
        return CircleXldManaged(cols, rows, lengths);
    }

    /// <summary>產生箭頭輪廓。</summary>
    /// <remarks>
    /// 產生箭頭輪廓。原理：兩點距離小於 1e-6 時失敗，訊息是「箭頭的兩點不能重合」。HeadLength 夾在 0 和兩點距離之間。HeadWidth 小於 0 時當 0，再取一半當翼展。輸出三條各兩點的開放輪廓：箭身從起點到終點，左右兩翼從箭頭底部兩側到終點。法線是行進方向轉 90 度，順序是負的列差、行差。
    /// 用途：畫出帶箭頭的指示線。用法：給起點、終點、箭頭長度和寬度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_arrow_contour_xld (Arrow, 5, 5, 5, 25, 6, 3)</code>
    /// </example>
    /// <param name="row1">起點列。</param>
    /// <param name="column1">起點行。</param>
    /// <param name="row2">終點列。</param>
    /// <param name="column2">終點行。</param>
    /// <param name="headLength">箭頭長度。</param>
    /// <param name="headWidth">箭頭寬度。</param>
    /// <returns>箭身和左右兩翼。</returns>
    public static EdgePoint[][] GenArrowContourXld(double row1, double column1, double row2, double column2, double headLength, double headWidth)
    {
        double length = Math.Sqrt((column2 - column1) * (column2 - column1) + (row2 - row1) * (row2 - row1));
        if (length < 1e-6)
            throw new ArgumentException("箭頭的兩點不能重合");
        EdgePoint[][]? native = NativeCore.TryGenArrowContourXld(row1, column1, row2, column2, headLength, headWidth);
        return native ?? ArrowManaged(row1, column1, row2, column2, headLength, headWidth);
    }

    /// <summary>兩條輪廓的距離。</summary>
    /// <remarks>
    /// 兩條輪廓的距離。原理：Mode 只接受 point_to_point 或 point_to_segment，不分大小寫。每一側的多條輪廓先依序接成一串再量，所以前一條的終點會接到下一條的起點。最遠距離一律是頂點之間的最大距離。point_to_point 的最近距離是頂點距。point_to_segment 的最近距離是兩側頂點到對方線段的較小值；某一側少於兩點時，改量到那一側的第一個點。線段長度平方小於 1e-12 時用 1e-12。頂點落在對方線段上或兩點重合時，最近距離是 0。線段在內部交叉、但沒有頂點落在對方線段上時，最近距離仍是頂點到線段的距離。沒有輪廓或空輪廓時失敗，訊息是「輪廓是空的」。
    /// 用途：量兩組輪廓有多近、有多遠。用法：給兩組輪廓和模式。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_cc (Contour1, Contour2, 'point_to_segment', DistanceMin, DistanceMax)</code>
    /// </example>
    /// <param name="contour1">第一組輪廓。</param>
    /// <param name="contour2">第二組輪廓。</param>
    /// <param name="mode">point_to_point 或 point_to_segment。</param>
    /// <returns>最近距離與最遠點距。</returns>
    public static ContourDistance DistanceCc(EdgePoint[][] contour1, EdgePoint[][] contour2, string mode)
    {
        if (contour1 == null)
            throw new ArgumentNullException(nameof(contour1));
        if (contour2 == null)
            throw new ArgumentNullException(nameof(contour2));
        if (mode == null)
            throw new ArgumentNullException(nameof(mode));
        string kind = ContourWord(mode);
        int code = kind switch
        {
            "point_to_point" => 0,
            "point_to_segment" => 1,
            _ => -1
        };
        if (code < 0)
            throw new ArgumentException("Mode 只能是 point_to_point 或 point_to_segment");
        if (contour1.Length == 0 || contour2.Length == 0)
            throw new ArgumentException("輪廓是空的");
        PackContours(contour1, out double[] cols1, out double[] rows1, out int[] len1);
        PackContours(contour2, out double[] cols2, out double[] rows2, out int[] len2);
        for (int i = 0; i < len1.Length; i++)
        {
            if (len1[i] < 1)
                throw new ArgumentException("輪廓是空的");
        }
        for (int i = 0; i < len2.Length; i++)
        {
            if (len2[i] < 1)
                throw new ArgumentException("輪廓是空的");
        }
        if (NativeCore.TryDistanceCc(cols1, rows1, len1, cols2, rows2, len2, code, out ContourDistance native))
            return native;
        return DistanceCcManaged(cols1, rows1, cols2, rows2, code);
    }

    /// <summary>把輪廓畫進影像。</summary>
    /// <remarks>
    /// 把輪廓畫進影像。原理：先複製影像。灰階先用銀行家捨入再夾到 0 到 255。灰階圖只能給一個數。彩色圖給一個數時三個通道相同，給紅、綠、藍時依 BGR 寫入。點先銀行家捨入，再以線寬 1、八連通畫線。少於兩點的輪廓跳過。超出影像的線段會裁掉。後面的輪廓蓋在前面的上面。這會產生新影像，定義域跟著原圖。
    /// 用途：把輪廓畫到底圖上查看。用法：給輪廓、底圖和灰階。
    /// </remarks>
    /// <example>
    /// <code>Vizion.paint_xld (XLD, Image, ImageResult, 200)</code>
    /// </example>
    /// <param name="contours">要畫的輪廓。</param>
    /// <param name="image">底圖。</param>
    /// <param name="grayval">灰階。彩色可給一個數，或紅、綠、藍。</param>
    /// <returns>畫完的新影像。</returns>
    public static ImageBuffer PaintXld(EdgePoint[][] contours, ImageBuffer image, double grayval) =>
        PaintXld(contours, image, new[] { grayval });

    /// <summary>把輪廓畫進影像。</summary>
    /// <remarks>
    /// 把輪廓畫進影像。原理：和單一灰階版本相同。Grayval 不能是空的。
    /// 用途：用彩色把輪廓畫到底圖上。用法：給輪廓、底圖和灰階或紅、綠、藍。
    /// </remarks>
    /// <example>
    /// <code>Vizion.paint_xld (XLD, Image, ImageResult, [255, 0, 0])</code>
    /// </example>
    /// <param name="contours">要畫的輪廓。</param>
    /// <param name="image">底圖。</param>
    /// <param name="grayval">灰階。彩色可給一個數，或紅、綠、藍。</param>
    /// <returns>畫完的新影像。</returns>
    public static ImageBuffer PaintXld(EdgePoint[][] contours, ImageBuffer image, double[] grayval)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (grayval == null)
            throw new ArgumentNullException(nameof(grayval));
        if (grayval.Length == 0)
            throw new ArgumentException("Grayval 不能是空的");
        var color = new byte[grayval.Length];
        for (int i = 0; i < grayval.Length; i++)
        {
            int value = MoreBankers(grayval[i]);
            if (value < 0)
                value = 0;
            if (value > 255)
                value = 255;
            color[i] = (byte)value;
        }
        if (image.Channels == 1 && color.Length != 1)
            throw new ArgumentException("灰階圖只能填一個灰階");
        if (image.Channels != 1 && color.Length != 1 && color.Length != 3)
            throw new ArgumentException("彩色圖要一個灰階，或紅、綠、藍三個數");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        var pixels = new byte[image.Pixels.Length];
        Buffer.BlockCopy(image.Pixels, 0, pixels, 0, pixels.Length);
        if (!NativeCore.TryPaintXld(pixels, image.Width, image.Height, image.Channels, cols, rows, lengths, color))
            PaintXldManaged(pixels, image.Width, image.Height, image.Channels, cols, rows, lengths, color);
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels, image.Domain);
    }

    /// <summary>用投影矩陣轉換輪廓。</summary>
    /// <remarks>
    /// 用投影矩陣轉換輪廓。原理：和 projective_trans_pixel 同一套矩陣。6 個數補成仿射，9 個數是完整投影。點的順序仍是先行、再列。權重絕對值小於 1e-12 時失敗，訊息是「投影後的權重是 0」。結果接近整數且差距小於 1e-8 時收成整數。少於兩點的輪廓跳過。一條都留不下時失敗，訊息是「沒有可以轉換的輪廓」。
    /// 用途：把輪廓依透視矩陣搬到新位置。用法：給輪廓和投影矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.projective_trans_contour_xld (Contours, ContoursProjTrans, HomMat2D)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="homMat2d">投影矩陣，6 個數或 9 個數。</param>
    /// <returns>轉換後的輪廓。</returns>
    public static EdgePoint[][] ProjectiveTransContourXld(EdgePoint[][] contours, double[] homMat2d)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (homMat2d == null)
            throw new ArgumentNullException(nameof(homMat2d));
        if (homMat2d.Length != 6 && homMat2d.Length != 9)
            throw new ArgumentException("投影矩陣要 9 個數。6 個數會補成仿射");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        int native = NativeCore.TryProjectiveTransContourXld(homMat2d, cols, rows, lengths, out EdgePoint[][]? moved);
        if (native == -3)
            throw new ArgumentException("投影後的權重是 0");
        if (native == -2)
            throw new ArgumentException("沒有可以轉換的輪廓");
        if (native == 0 && moved != null)
            return moved;
        return ProjectiveContourManaged(contours, homMat2d);
    }

    /// <summary>把區域骨架轉成輪廓。</summary>
    /// <remarks>
    /// 把區域骨架轉成輪廓。原理：多個物件先合併。再用十字 3×3 做形態學骨架，然後以 RETR_LIST、CHAIN_APPROX_NONE 收輪廓，孔洞也會留下。少於兩點的輪廓丟掉，所以單點骨架不會留下。一條都沒有時失敗，訊息是「骨架沒有可連成線的點」。細線的輪廓會沿著邊界走出去再走回來，交叉處可能拆成幾段。輸出順序與這份 OpenCV 的清單相反於掃描順序。
    /// 用途：把細骨架收成可量測的輪廓。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_contours_skeleton_xld (Region, Contours)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <returns>骨架輪廓。</returns>
    public static EdgePoint[][] GenContoursSkeletonXld(Region region) =>
        GenContoursSkeletonXld(new[] { region });

    /// <summary>把區域骨架轉成輪廓。</summary>
    /// <remarks>
    /// 把區域骨架轉成輪廓。原理：和單一區域版本相同。多個物件先合併成一張遮罩。
    /// 用途：一次把多個區域的骨架收成輪廓。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_contours_skeleton_xld (Region, Contours)</code>
    /// </example>
    /// <param name="regions">輸入區域，可以有多個物件。</param>
    /// <returns>骨架輪廓。</returns>
    public static EdgePoint[][] GenContoursSkeletonXld(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("骨架沒有可連成線的點");
        byte[] mask = FeatureUnionMask(regions);
        int width = regions[0].Width;
        int height = regions[0].Height;
        int native = NativeCore.TryGenContoursSkeletonXld(mask, width, height, out EdgePoint[][]? contours);
        if (native == -2)
            throw new ArgumentException("骨架沒有可連成線的點");
        if (native == 0 && contours != null)
            return contours;
        EdgePoint[][] managed = SkeletonContoursManaged(mask, width, height);
        if (managed.Length == 0)
            throw new ArgumentException("骨架沒有可連成線的點");
        return managed;
    }

    /// <summary>抽出亮線或暗線。</summary>
    /// <remarks>
    /// 抽出亮線或暗線。原理：Sigma 必須大於 0。High 不能小於 Low。LightDark 只接受 light、dark 或 both，不分大小寫。彩色先轉成亮度。用可分離高斯導數做 Hessian，沿法線把脊線收到次像素。中心強度不低於 Low 才相連，而且這一塊 8 連通裡要有一點達到 High 才留下。沒有種子時得到空輪廓。交叉處拆成幾段。有定義域時，定義域外的中心不算。
    /// 用途：抽出影像上的細亮線或細暗線。用法：給影像、平滑標準差、低門檻、高門檻和亮暗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.lines_gauss (Image, Lines, 1.2, 1, 5, 'light')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑標準差。</param>
    /// <param name="low">中心強度的低門檻。</param>
    /// <param name="high">能當種子的高門檻。</param>
    /// <param name="lightDark">light、dark 或 both。</param>
    /// <returns>脊線輪廓。沒有種子時是空的。</returns>
    public static EdgePoint[][] LinesGauss(ImageBuffer image, double sigma, double low, double high, string lightDark)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int kind = RidgePolarity(lightDark);
        if (!(sigma > 0))
            throw new ArgumentException("Sigma 必須大於 0");
        if (high < low)
            throw new ArgumentException("High 不能小於 Low");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        int native = NativeCore.TryLinesGauss(gray, domain, image.Width, image.Height, sigma, low, high, kind, out EdgePoint[][]? lines);
        if (native == 0 && lines != null)
            return lines;
        return LinesGaussManaged(gray, domain, image.Width, image.Height, sigma, low, high, kind);
    }

    /// <summary>把細線強度畫成灰階。</summary>
    /// <remarks>
    /// 把細線強度畫成灰階。原理：Sigma 必須大於 0。LightDark 只接受 light、dark 或 both。只有脊線中心有值，旁邊和平坦處是 0。強度用銀行家捨入再夾到 0 到 255。彩色先轉成亮度。有定義域時，定義域外是 0，輸出仍帶著原定義域。
    /// 用途：看 lines_gauss 的中心強度，用來決定 Low 和 High。用法：給影像、平滑標準差和亮暗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.ridge_response (Image, Response, 1, 'dark')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑標準差。</param>
    /// <param name="lightDark">light、dark 或 both。</param>
    /// <returns>脊線中心強度圖。</returns>
    public static ImageBuffer RidgeResponse(ImageBuffer image, double sigma, string lightDark)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int kind = RidgePolarity(lightDark);
        if (!(sigma > 0))
            throw new ArgumentException("Sigma 必須大於 0");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        var output = new byte[gray.Length];
        if (!NativeCore.TryRidgeResponse(gray, domain, image.Width, image.Height, sigma, kind, output))
            RidgeResponseManaged(gray, domain, image.Width, image.Height, sigma, kind, output);
        return MoreGray(image, output);
    }

    /// <summary>細線中心變成區域。</summary>
    /// <remarks>
    /// 細線中心變成區域。原理：Sigma 必須大於 0。MinStrength 不能是負的，0 表示只要有中心就算。LightDark 只接受 light、dark 或 both。中心強度不低於 MinStrength 的點做 8 連通，每一塊是一個物件。物件順序是掃描時第一次碰到的順序。沒有留下任何點時得到空的物件陣列。彩色先轉成亮度。
    /// 用途：把細線中心收成可量面積的區域。用法：給影像、平滑標準差、最小強度和亮暗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.ridge_region (Image, Region, 1, 8, 'dark')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑標準差。</param>
    /// <param name="minStrength">中心至少要多強。</param>
    /// <param name="lightDark">light、dark 或 both。</param>
    /// <returns>每條不相連細線一個區域。</returns>
    public static Region[] RidgeRegion(ImageBuffer image, double sigma, double minStrength, string lightDark)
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
        if (NativeCore.TryRidgeRegion(gray, domain, image.Width, image.Height, sigma, minStrength, kind, out Region[]? native) && native != null)
            return native;
        return RidgeRegionManaged(gray, domain, image.Width, image.Height, sigma, minStrength, kind);
    }

    static int RidgePolarity(string lightDark)
    {
        if (lightDark == null)
            throw new ArgumentNullException(nameof(lightDark));
        string kind = ContourWord(lightDark);
        if (kind == "light")
            return 0;
        if (kind == "dark")
            return 1;
        if (kind == "both")
            return 2;
        throw new ArgumentException("LightDark 只能是 light、dark 或 both");
    }
}
