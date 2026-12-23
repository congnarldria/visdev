namespace Vizion;

public static partial class Operators
{
    /// <summary>抽出邊緣振幅和方向。</summary>
    /// <remarks>
    /// 抽出邊緣振幅和方向。原理：彩色先轉成亮度。Alpha 必須大於 0。平滑核邊長是 round(Alpha×6) 收成奇數，最小 3、最大 31，再用這個標準差做高斯平滑。接著用 3×3 Sobel 求梯度。Filter 只接受 canny 或 sobel，NMS 只接受 nms 或 none，都不分大小寫。canny 本身會變細並做遲滯，High 不能小於 Low。sobel 且 none 時整張圖都算邊緣，Low、High 不用。sobel 且 nms 時，先沿梯度兩側比較振幅，再留下不低於 Low 的脊線，並只保留碰到 High 種子的 8 連通塊；High 不能小於 Low。有定義域時，定義域外的邊緣清掉。有邊緣的地方，振幅是梯度長度截到 0..255，方向和 sobel_dir 一樣，朝右是 128。沒有邊緣的地方振幅和方向都是 0。
    /// 用途：得到後續輪廓或量測要用的邊緣強度與方向。用法：給影像、canny 或 sobel、平滑標準差、nms 或 none、低門檻與高門檻。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edges_image (Image, Amplitude, Direction, 'sobel', 1, 'nms', 10, 30)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="filter">canny 或 sobel。</param>
    /// <param name="alpha">高斯平滑的標準差。</param>
    /// <param name="nms">nms 會把 sobel 邊緣變細，none 保留整張梯度。</param>
    /// <param name="low">遲滯低門檻。</param>
    /// <param name="high">遲滯高門檻。</param>
    /// <returns>邊緣振幅圖與方向圖。</returns>
    public static SobelDirResult EdgesImage(ImageBuffer image, string filter, double alpha, string nms, double low, double high)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (filter == null)
            throw new ArgumentNullException(nameof(filter));
        if (nms == null)
            throw new ArgumentNullException(nameof(nms));
        string kind = ContourWord(filter);
        if (kind != "canny" && kind != "sobel")
            throw new ArgumentException("Filter 只能是 canny 或 sobel");
        string mode = ContourWord(nms);
        if (mode != "nms" && mode != "none")
            throw new ArgumentException("NMS 只能是 nms 或 none");
        if (!(alpha > 0))
            throw new ArgumentException("Alpha 必須大於 0");
        int filterCode = kind == "canny" ? 0 : 1;
        int nmsCode = mode == "none" ? 0 : 1;
        if ((filterCode == 0 || nmsCode == 1) && high < low)
            throw new ArgumentException("High 不能小於 Low");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        var amp = new byte[image.Width * image.Height];
        var dir = new byte[amp.Length];
        if (!NativeCore.TryEdgesImage(gray, domain, image.Width, image.Height, filterCode, alpha, nmsCode, low, high, amp, dir))
            EdgesImageManaged(gray, domain, image.Width, image.Height, filterCode, alpha, nmsCode, low, high, amp, dir);
        return new SobelDirResult(MoreGray(image, amp), MoreGray(image, dir));
    }

    /// <summary>沿著高梯度補邊緣缺口。</summary>
    /// <remarks>
    /// 沿著高梯度補邊緣缺口。原理：邊緣和影像尺寸要相同。MinAmplitude 不能是負的。對原圖做 3×3 Sobel，梯度長度不低於 MinAmplitude、而且在定義域內的像素才允許補上。原本的邊緣和這些像素相交後當種子。沒有種子就得到空區域。否則在允許的像素上做 8 連通，碰到種子的整塊都留下。平坦的地方不會被補上。這版沒有另外指定缺口長度，也不另外比較方向。彩色先轉成亮度。多個邊緣物件會先合併。
    /// 用途：把斷開但仍沿著高梯度的邊緣接起來。用法：給邊緣區域、原圖和最小振幅。
    /// </remarks>
    /// <example>
    /// <code>Vizion.close_edges (Edges, Image, RegionResult, 20)</code>
    /// </example>
    /// <param name="edges">斷掉的邊緣。</param>
    /// <param name="image">原圖。</param>
    /// <param name="minAmplitude">梯度至少要這麼高。</param>
    /// <returns>補上缺口之後的區域。</returns>
    public static Region CloseEdges(Region edges, ImageBuffer image, double minAmplitude) =>
        CloseEdges(new[] { edges }, image, minAmplitude);

    /// <summary>沿著高梯度補邊緣缺口。</summary>
    /// <remarks>
    /// 沿著高梯度補邊緣缺口。原理：和單一區域版本相同。多個邊緣物件先合併成一張遮罩，再和原圖的高梯度連通。
    /// 用途：一次補上多段邊緣的缺口。用法：給邊緣區域、原圖和最小振幅。
    /// </remarks>
    /// <example>
    /// <code>Vizion.close_edges (Edges, Image, RegionResult, 20)</code>
    /// </example>
    /// <param name="edges">斷掉的邊緣，可以有多個物件。</param>
    /// <param name="image">原圖。</param>
    /// <param name="minAmplitude">梯度至少要這麼高。</param>
    /// <returns>補上缺口之後的區域。</returns>
    public static Region CloseEdges(IReadOnlyList<Region> edges, ImageBuffer image, double minAmplitude)
    {
        if (edges == null)
            throw new ArgumentNullException(nameof(edges));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (edges.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        if (minAmplitude < 0)
            throw new ArgumentException("MinAmplitude 不能是負的");
        Region first = edges[0] ?? throw new ArgumentNullException(nameof(edges));
        if (first.Width != image.Width || first.Height != image.Height)
            throw new ArgumentException("邊緣和影像的尺寸不同");
        byte[] mask = FeatureUnionMask(edges);
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : FeatureMask(image.Domain);
        var output = new byte[mask.Length];
        if (!NativeCore.TryCloseEdges(mask, gray, domain, image.Width, image.Height, minAmplitude, output))
            output = CloseEdgesManaged(mask, gray, domain, image.Width, image.Height, minAmplitude);
        return RegionFromMaskPublic(image.Width, image.Height, output);
    }

    /// <summary>區域的凸包。</summary>
    /// <remarks>
    /// 區域的凸包。原理：每個物件各自取前景像素，座標收成單精度後求凸包。前景少於 3 點的物件沒有輪廓。頂點順序和 OpenCV convexHull 相同，不把起點再寫一次。共線點只留下兩端。空區域得到空輪廓。
    /// 用途：用凸包頂點代表一個區域的外形。用法：給一個區域或一組區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_region_convex (Region, Convex)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <returns>每個物件一條凸包。</returns>
    public static EdgePoint[][] GetRegionConvex(Region region) => GetRegionConvex(new[] { region });

    /// <summary>區域的凸包。</summary>
    /// <remarks>
    /// 區域的凸包。原理：和單一區域版本相同，依物件順序各得到一條凸包。少於 3 個前景點的物件跳過。
    /// 用途：一次求出多個區域的凸包。用法：給一組區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_region_convex (Region, Convex)</code>
    /// </example>
    /// <param name="regions">輸入區域。</param>
    /// <returns>每個留下的物件一條凸包。</returns>
    public static EdgePoint[][] GetRegionConvex(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var contours = new List<EdgePoint[]>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            byte[] mask = FeatureMask(region);
            EdgePoint[]? native = NativeCore.TryGetRegionConvex(mask, region.Width, region.Height);
            EdgePoint[] hull = native ?? RegionConvexManaged(mask, region.Width, region.Height);
            if (hull.Length > 0)
                contours.Add(hull);
        }
        return contours.ToArray();
    }

    /// <summary>用矩形裁切輪廓。</summary>
    /// <remarks>
    /// 用矩形裁切輪廓。原理：右下角必須在左上角的右下方，否則失敗。矩形是閉區間，列與行都含邊界。落在外面的點拿掉；一條輪廓被切開就變成幾條，順序沿原輪廓再沿片段。少於兩個點的片段丟掉。這裡不另外求線段和矩形邊的交點。
    /// 用途：只留下落在矩形裡的輪廓點。用法：給輪廓和矩形的上、左、下、右。
    /// </remarks>
    /// <example>
    /// <code>Vizion.clip_contours_xld (Contours, Clipped, 0, 0, 100, 100)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="row1">上。</param>
    /// <param name="column1">左。</param>
    /// <param name="row2">下。</param>
    /// <param name="column2">右。</param>
    /// <returns>裁切後的輪廓。</returns>
    public static EdgePoint[][] ClipContoursXld(EdgePoint[][] contours, double row1, double column1, double row2, double column2)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("矩形的右下角必須在左上角的右下方");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TryClipContoursXld(cols, rows, lengths, row1, column1, row2, column2)
            ?? ClipContoursManaged(contours, row1, column1, row2, column2);
    }

    /// <summary>把輪廓近似成多邊形。</summary>
    /// <remarks>
    /// 把輪廓近似成多邊形。原理：Type 只接受 ramer 或 douglas，兩者都是 Douglas-Peucker，不分大小寫。Alpha 是頂點可以離開原輪廓的最大距離，不能是負的。少於兩個點的輪廓跳過。首尾距離小於 1.5 視為閉合。近似後少於兩個點的結果丟掉。點先收成單精度，和 OpenCV approxPolyDP 相同。
    /// 用途：用較少的頂點代表一條輪廓。用法：給輪廓、ramer 或 douglas、允許的距離。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_polygons_xld (Contours, Polygons, 'ramer', 2)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="type">ramer 或 douglas。</param>
    /// <param name="alpha">允許偏離原輪廓的最大距離。</param>
    /// <returns>近似後的多邊形。</returns>
    public static EdgePoint[][] GenPolygonsXld(EdgePoint[][] contours, string type, double alpha)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (type == null)
            throw new ArgumentNullException(nameof(type));
        string mode = ContourWord(type);
        if (mode != "ramer" && mode != "douglas")
            throw new ArgumentException("Type 只能是 ramer 或 douglas");
        if (alpha < 0)
            throw new ArgumentException("Alpha 不能是負的");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TryGenPolygonsXld(cols, rows, lengths, alpha) ?? PolygonsManaged(contours, alpha);
    }

    /// <summary>用仿射矩陣轉換輪廓。</summary>
    /// <remarks>
    /// 用仿射矩陣轉換輪廓。原理：HomMat2D 要 6 個數，9 個數時忽略最後一列。x 是列、y 是行：新列 = 第一列三個數點乘 (列, 行, 1)，新行 = 第二列三個數點乘 (列, 行, 1)。點的存放仍是列與行。轉換後少於兩個點的輪廓丟掉。座標保持原值，不把接近整數的結果收成整數。
    /// 用途：把輪廓平移、旋轉或縮放。用法：給輪廓和仿射矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.affine_trans_contour_xld (Contours, ContoursAffineTrans, HomMat2D)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="homMat2d">仿射矩陣。</param>
    /// <returns>轉換後的輪廓。</returns>
    public static EdgePoint[][] AffineTransContourXld(EdgePoint[][] contours, double[] homMat2d)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        double[] matrix = HomMatLoose(homMat2d);
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TryAffineTransContourXld(matrix, cols, rows, lengths) ?? AffineContoursManaged(contours, matrix);
    }

    /// <summary>產生圓或圓弧輪廓。</summary>
    /// <remarks>
    /// 產生圓或圓弧輪廓。原理：半徑和 Resolution 都必須大於 0。PointOrder 只接受 positive 或 negative，不分大小寫。角度 0 朝右，正角度在畫面上順時針。結束角小於等於起始角時會繞過一圈。點數由半徑、角度跨距和 Resolution 決定，最少 2 段、最多 4096 段，並且包含終點。negative 會把點序反過來。
    /// 用途：產生圓或一段圓弧。用法：給圓心、半徑、起迄角、點序和點距。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_circle_contour_xld (ContCircle, 15, 20, 8, 0, 6.283185307179586, 'positive', 1)</code>
    /// </example>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。</param>
    /// <param name="startPhi">起始角，弳度。</param>
    /// <param name="endPhi">結束角，弳度。</param>
    /// <param name="pointOrder">positive 或 negative。</param>
    /// <param name="resolution">相鄰點的大約間距。</param>
    /// <returns>一條圓或圓弧。</returns>
    public static EdgePoint[][] GenCircleContourXld(double row, double column, double radius, double startPhi, double endPhi, string pointOrder, double resolution)
    {
        int order = MorePointOrder(pointOrder);
        if (!(radius > 0))
            throw new ArgumentException("半徑必須大於 0");
        if (!(resolution > 0))
            throw new ArgumentException("Resolution 必須大於 0");
        EdgePoint[]? native = NativeCore.TryGenCircleContourXld(row, column, radius, startPhi, endPhi, order, resolution);
        return new[] { native ?? ArcManaged(row, column, radius, radius, 0, startPhi, endPhi, resolution, order == 1) };
    }

    /// <summary>產生橢圓或橢圓弧輪廓。</summary>
    /// <remarks>
    /// 產生橢圓或橢圓弧輪廓。原理：兩個半徑和 Resolution 都必須大於 0。PointOrder 只接受 positive 或 negative。Phi 是第一軸角度。點距是大約值，用較長的半徑決定點數，最少 2 段、最多 4096 段，並且包含終點。結束角小於等於起始角時會繞過一圈。negative 會把點序反過來。
    /// 用途：產生橢圓或一段橢圓弧。用法：給中心、角度、兩個半徑、起迄角、點序和點距。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_ellipse_contour_xld (ContEllipse, 15, 20, 0, 12, 6, 0, 6.283185307179586, 'positive', 1)</code>
    /// </example>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">第一軸角度，弳度。</param>
    /// <param name="radius1">第一軸半徑。</param>
    /// <param name="radius2">第二軸半徑。</param>
    /// <param name="startPhi">起始角，弳度。</param>
    /// <param name="endPhi">結束角，弳度。</param>
    /// <param name="pointOrder">positive 或 negative。</param>
    /// <param name="resolution">相鄰點的大約間距。</param>
    /// <returns>一條橢圓或橢圓弧。</returns>
    public static EdgePoint[][] GenEllipseContourXld(double row, double column, double phi, double radius1, double radius2, double startPhi, double endPhi, string pointOrder, double resolution)
    {
        int order = MorePointOrder(pointOrder);
        if (!(radius1 > 0) || !(radius2 > 0))
            throw new ArgumentException("半徑必須大於 0");
        if (!(resolution > 0))
            throw new ArgumentException("Resolution 必須大於 0");
        EdgePoint[]? native = NativeCore.TryGenEllipseContourXld(row, column, phi, radius1, radius2, startPhi, endPhi, order, resolution);
        return new[] { native ?? ArcManaged(row, column, radius1, radius2, phi, startPhi, endPhi, resolution, order == 1) };
    }

    /// <summary>產生旋轉矩形輪廓。</summary>
    /// <remarks>
    /// 產生旋轉矩形輪廓。原理：Length1、Length2 是半長與半寬，不能是負的，可以是 0。Phi 0 時長邊水平，正角度在畫面上順時針。輪廓是封閉的五個點，最後一點回到起點。
    /// 用途：產生一個旋轉矩形的邊。用法：給中心、角度和兩個半長。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_rectangle2_contour_xld (Rectangle, 15, 20, 0, 10, 4)</code>
    /// </example>
    /// <param name="row">中心列。</param>
    /// <param name="column">中心行。</param>
    /// <param name="phi">長邊角度，弳度。</param>
    /// <param name="length1">半長。</param>
    /// <param name="length2">半寬。</param>
    /// <returns>一條封閉矩形。</returns>
    public static EdgePoint[][] GenRectangle2ContourXld(double row, double column, double phi, double length1, double length2)
    {
        if (length1 < 0 || length2 < 0)
            throw new ArgumentException("長度不能是負的");
        EdgePoint[]? native = NativeCore.TryGenRectangle2ContourXld(row, column, phi, length1, length2);
        return new[] { native ?? Rectangle2Managed(row, column, phi, length1, length2) };
    }

    /// <summary>把輪廓沿法線平移。</summary>
    /// <remarks>
    /// 把輪廓沿法線平移。原理：Mode 只接受 contour_normal 或 regression_normal，不分大小寫。正距離在行進方向的右側。contour_normal 用前後切線的平均當方向，再取右側法線；長度太小時分母用 1e-9。regression_normal 先把整條輪廓擬合成直線，方向若和行進方向相反就反過來，再沿這條直線的右側法線平移。直線方向退化時退回逐點法線。少於兩個點的輪廓丟掉。一條都留不下時失敗。
    /// 用途：得到一條平行輪廓。用法：給輪廓、模式和距離。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_parallel_contour_xld (Contours, ParallelContours, 'contour_normal', 4)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="mode">contour_normal 或 regression_normal。</param>
    /// <param name="distance">平移距離。正值在行進方向的右側。</param>
    /// <returns>平移後的輪廓。</returns>
    public static EdgePoint[][] GenParallelContourXld(EdgePoint[][] contours, string mode, double distance)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (mode == null)
            throw new ArgumentNullException(nameof(mode));
        string kind = ContourWord(mode);
        int code = kind switch
        {
            "contour_normal" => 0,
            "regression_normal" => 1,
            _ => -1
        };
        if (code < 0)
            throw new ArgumentException("Mode 只能是 contour_normal 或 regression_normal");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        int native = NativeCore.TryGenParallelContourXld(cols, rows, lengths, code, distance, out EdgePoint[][]? moved);
        if (native == -2)
            throw new ArgumentException("沒有可以平移的輪廓");
        if (native == 0 && moved != null)
            return moved;
        return ParallelManaged(contours, code, distance);
    }

    static int MorePointOrder(string pointOrder)
    {
        if (pointOrder == null)
            throw new ArgumentNullException(nameof(pointOrder));
        string mode = ContourWord(pointOrder);
        if (mode == "positive")
            return 0;
        if (mode == "negative")
            return 1;
        throw new ArgumentException("PointOrder 只能是 positive 或 negative");
    }

    static ImageBuffer MoreGray(ImageBuffer source, byte[] pixels)
    {
        var copy = new byte[pixels.Length];
        Buffer.BlockCopy(pixels, 0, copy, 0, pixels.Length);
        return source.Domain == null
            ? ImageBuffer.Gray(source.Width, source.Height, copy)
            : ImageBuffer.Wrap(source.Width, source.Height, 1, copy, source.Domain);
    }
}
