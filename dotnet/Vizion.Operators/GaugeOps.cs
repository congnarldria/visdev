namespace Vizion;

public readonly record struct GaugeHit(double Row, double Column, double Amplitude, double Distance);

public readonly record struct GaugeLineResult(double Row1, double Column1, double Row2, double Column2, double Angle, int Used, EdgePoint[] Contour);

public readonly record struct GaugeCircleResult(double Row, double Column, double Radius, int Used, EdgePoint[] Contour);

public readonly record struct GaugeRectResult(double Row, double Column, double Phi, double Length1, double Length2, int Used, EdgePoint[] Contour);

public readonly record struct GaugeWedgeResult(double Row, double Column, double Radius1, double Radius2, double AngleStart, double AngleExtent, int Used, EdgePoint[] Contour);

public readonly record struct GaugePolygonResult(double[] Rows, double[] Columns, int Used, EdgePoint[] Contour);

public static partial class Operators
{
    /// <summary>沿起點到終點取灰階剖面，找梯度峰，再用拋物線收到次像素。positive 是沿搜尋方向由暗到亮，negative 相反。Select 為 all 時回傳每一個邊緣。</summary>
    /// <remarks>
    /// 點量規。原理：沿搜尋線以 0.5 像素取樣，影像外或定義域外記成無效，Sigma 大於 0.05 且點數足夠時做高斯平滑，再用中央差分求梯度。正峰是沿搜尋方向由暗到亮，負峰相反。拋物線把峰收到次像素，偏移限制在正負 1 個取樣點。
    /// 用途：量一條剖面上的邊緣位置、梯度與離起點的距離。用法：給起點與終點，Transition 選 all、positive 或 negative，Select 選 all、best、first 或 last。
    /// 彩色先轉成亮度。搜尋段短於 1.5 像素或找不到邊緣會失敗。座標是列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gauge_point (Image, Cross, 110, 80, 110, 220, 1, 8, 'all', 'first', Row, Column, Amplitude, Distance)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="row1">搜尋起點的列。</param>
    /// <param name="column1">搜尋起點的行。</param>
    /// <param name="row2">搜尋終點的列。</param>
    /// <param name="column2">搜尋終點的行。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻，灰階／像素。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、best、first 或 last。</param>
    /// <returns>量到的邊緣，以及畫成十字的輪廓。</returns>
    public static (GaugeHit[] Hits, EdgePoint[][] Cross) GaugePoint(
        ImageBuffer image, double row1, double column1, double row2, double column2,
        double sigma = 1, double threshold = 8, string transition = "all", string select = "best")
    {
        GaugeReady(image, sigma, threshold, out byte[] gray, out byte[]? domain);
        int kind = GaugeTransition(transition);
        int choice = GaugeSelect(select);
        GaugeHit[] hits;
        if (!NativeCore.TryGaugePoint(gray, domain, image.Width, image.Height, row1, column1, row2, column2, sigma, threshold, kind, choice, out hits))
            hits = GaugePointManaged(gray, domain, image.Width, image.Height, row1, column1, row2, column2, sigma, threshold, kind, choice);
        if (hits.Length == 0)
            throw new InvalidOperationException("點量規找不到邊緣。請加長搜尋段、放寬 Transition，或降低 Threshold");
        var crosses = new List<EdgePoint[]>();
        foreach (GaugeHit hit in hits)
        {
            crosses.Add(new[] { new EdgePoint(hit.Row, hit.Column - 8), new EdgePoint(hit.Row, hit.Column + 8) });
            crosses.Add(new[] { new EdgePoint(hit.Row - 8, hit.Column), new EdgePoint(hit.Row + 8, hit.Column) });
        }
        return (hits, crosses.ToArray());
    }

    /// <summary>在名義直線上放垂直搜尋線，每條取一個次像素邊緣，再擬合直線。Select 為 all 時仍取每條線上最強的點。角度 0 指向右方，列增加為正。</summary>
    /// <remarks>
    /// 直線量規。原理：名義直線兩端各縮進 min(4, 長度×0.08) 像素，再沿線放垂直搜尋線。每條線取一個次像素邊緣，Select 為 all 時仍取最強點。點集用主軸擬合，離線超過 2 像素的點丟掉後再擬合一次。擬合線再投影回名義端點。
    /// 用途：量一條邊的位置與方向。角度 0 指向右方，列增加為正。Tolerance 不能小於 1。兩端重疊會失敗。邊緣少於兩個會失敗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gauge_line (Image, Line, 200, 380, 200, 480, 12, 1, 8, 'all', 'best', Row1, Column1, Row2, Column2, Angle, Used)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="row1">名義直線起點的列。</param>
    /// <param name="column1">名義直線起點的行。</param>
    /// <param name="row2">名義直線終點的列。</param>
    /// <param name="column2">名義直線終點的行。</param>
    /// <param name="tolerance">垂直於直線的搜尋半長，像素。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、best、first 或 last。</param>
    /// <returns>擬合直線的端點、角度、點數與輪廓。</returns>
    public static GaugeLineResult GaugeLine(
        ImageBuffer image, double row1, double column1, double row2, double column2, double tolerance,
        double sigma = 1, double threshold = 8, string transition = "all", string select = "best")
    {
        GaugeReady(image, sigma, threshold, out byte[] gray, out byte[]? domain);
        if (tolerance < 1)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance 不能小於 1");
        int kind = GaugeTransition(transition);
        int choice = GaugeSelect(select);
        if (!NativeCore.TryGaugeLine(gray, domain, image.Width, image.Height, row1, column1, row2, column2, tolerance, sigma, threshold, kind, choice, out GaugeLineResult native))
            native = GaugeLineManaged(gray, domain, image.Width, image.Height, row1, column1, row2, column2, tolerance, sigma, threshold, kind, choice);
        return native;
    }

    /// <summary>繞名義圓一圈，由內往外取次像素邊緣，再做幾何圓擬合。擬合圓心會被限制在名義圓心的 Tolerance 之內。</summary>
    /// <remarks>
    /// 圓量規。原理：繞名義圓均勻放搜尋線，由內往外取次像素邊緣，再用高斯牛頓做幾何圓擬合。離圓超過 2 像素的點丟掉後再擬合。圓心限制在名義圓心的 Tolerance 內，半徑限制在名義半徑正負 Tolerance。
    /// 用途：量圓孔或圓盤的圓心與半徑。Radius 與 Tolerance 都不能小於 1。邊緣少於三個會失敗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gauge_circle (Image, Circle, 110, 150, 42, 12, 1, 8, 'all', 'best', Row, Column, Radius, Used)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="row">名義圓心的列。</param>
    /// <param name="column">名義圓心的行。</param>
    /// <param name="radius">名義半徑。</param>
    /// <param name="tolerance">沿半徑的搜尋半長，像素。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、best、first 或 last。</param>
    /// <returns>擬合圓心、半徑、點數與輪廓。</returns>
    public static GaugeCircleResult GaugeCircle(
        ImageBuffer image, double row, double column, double radius, double tolerance,
        double sigma = 1, double threshold = 8, string transition = "all", string select = "best")
    {
        GaugeReady(image, sigma, threshold, out byte[] gray, out byte[]? domain);
        if (tolerance < 1)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance 不能小於 1");
        if (radius < 1)
            throw new ArgumentOutOfRangeException(nameof(radius), "Radius 不能小於 1");
        int kind = GaugeTransition(transition);
        int choice = GaugeSelect(select);
        if (!NativeCore.TryGaugeCircle(gray, domain, image.Width, image.Height, row, column, radius, tolerance, sigma, threshold, kind, choice, out GaugeCircleResult native))
            native = GaugeCircleManaged(gray, domain, image.Width, image.Height, row, column, radius, tolerance, sigma, threshold, kind, choice);
        return native;
    }

    /// <summary>矩形四邊各自找邊並擬合直線，交點決定中心、方向與半長。Phi 為 0 時 Length1 沿著行，Length2 沿著列。</summary>
    /// <remarks>
    /// 矩形量規。原理：由中心、Phi、半長半寬算出四角，每邊兩端各縮進邊長的 12%，各自找邊並擬合直線，相鄰直線的交點就是矩形角點。中心取四角平均。Phi 為 0 時 Length1 沿著行，Length2 沿著列。
    /// 用途：量矩形零件的中心、方向與半長。Tolerance、Length1、Length2 都不能小於 1。任一邊找不到邊緣或四邊沒有交點會失敗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gauge_rectangle (Image, Rectangle, 244.5, 429.5, 0, 70, 45, 12, 1, 8, 'all', 'best', Row, Column, Phi, Length1, Length2, Used)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="row">名義中心的列。</param>
    /// <param name="column">名義中心的行。</param>
    /// <param name="phi">長軸方向，弳度。</param>
    /// <param name="length1">沿 Phi 的半長。</param>
    /// <param name="length2">垂直 Phi 的半長。</param>
    /// <param name="tolerance">垂直於各邊的搜尋半長，像素。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、best、first 或 last。</param>
    /// <returns>擬合矩形與輪廓。</returns>
    public static GaugeRectResult GaugeRectangle(
        ImageBuffer image, double row, double column, double phi, double length1, double length2, double tolerance,
        double sigma = 1, double threshold = 8, string transition = "all", string select = "best")
    {
        GaugeReady(image, sigma, threshold, out byte[] gray, out byte[]? domain);
        if (tolerance < 1 || length1 < 1 || length2 < 1)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance、Length1、Length2 不能小於 1");
        int kind = GaugeTransition(transition);
        int choice = GaugeSelect(select);
        if (!NativeCore.TryGaugeRectangle(gray, domain, image.Width, image.Height, row, column, phi, length1, length2, tolerance, sigma, threshold, kind, choice, out GaugeRectResult native))
            native = GaugeRectangleManaged(gray, domain, image.Width, image.Height, row, column, phi, length1, length2, tolerance, sigma, threshold, kind, choice);
        return native;
    }

    /// <summary>扇形分別量外弧、內弧和兩條半徑。外弧擬合圓心，半徑取中位數，角度取兩條半徑上點的平均方向。</summary>
    /// <remarks>
    /// 扇形量規。原理：外弧、內弧沿半徑由內往外搜尋，兩條半徑沿切線搜尋。外弧點擬合圓心，內外半徑取點到圓心距離的中位數，起訖角取兩條半徑上點的平均方向。張角保留原本的正負號。
    /// 用途：量扇形墊片或缺口。角度 0 指向右方，列增加的方向為正。Radius2 必須大於 Radius1，Radius1 不能小於 1。四段邊緣都要找得到。張角要介於正負 0.05 和正負 6.2 弳度之間。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gauge_wedge (Image, Wedge, 340, 170, 24, 58, 0.35, 1.8, 10, 1, 8, 'all', 'best', Row, Column, Radius1, Radius2, AngleStart, AngleExtent, Used)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="row">名義圓心的列。</param>
    /// <param name="column">名義圓心的行。</param>
    /// <param name="radius1">內半徑。</param>
    /// <param name="radius2">外半徑。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleExtent">張角，弳度，逆時針為正。</param>
    /// <param name="tolerance">搜尋半長，像素。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、best、first 或 last。</param>
    /// <returns>擬合扇形與輪廓。</returns>
    public static GaugeWedgeResult GaugeWedge(
        ImageBuffer image, double row, double column, double radius1, double radius2, double angleStart, double angleExtent, double tolerance,
        double sigma = 1, double threshold = 8, string transition = "all", string select = "best")
    {
        GaugeReady(image, sigma, threshold, out byte[] gray, out byte[]? domain);
        if (tolerance < 1 || radius1 < 1 || radius2 < 0)
            throw new ArgumentOutOfRangeException(nameof(radius1), "半徑或 Tolerance 超出範圍");
        if (radius2 <= radius1)
            throw new ArgumentException("Radius2 必須大於 Radius1");
        if (Math.Abs(angleExtent) < 0.05 || Math.Abs(angleExtent) > Math.Tau - 0.05)
            throw new ArgumentOutOfRangeException(nameof(angleExtent), "AngleExtent 要介於 ±0.05 和 ±6.2 弳度之間");
        int kind = GaugeTransition(transition);
        int choice = GaugeSelect(select);
        if (!NativeCore.TryGaugeWedge(gray, domain, image.Width, image.Height, row, column, radius1, radius2, angleStart, angleExtent, tolerance, sigma, threshold, kind, choice, out GaugeWedgeResult native))
            native = GaugeWedgeManaged(gray, domain, image.Width, image.Height, row, column, radius1, radius2, angleStart, angleExtent, tolerance, sigma, threshold, kind, choice);
        return native;
    }

    /// <summary>多邊形每邊找邊並擬合直線，相鄰邊相交成頂點。首尾座標相同時當成封閉。開放多邊形的端點是投影到擬合直線上的位置。</summary>
    /// <remarks>
    /// 多邊形量規。原理：每邊縮進 12% 後找邊並擬合直線。封閉時頂點是相鄰擬合線的交點；平行時退回名義頂點。開放時兩端是名義端點投影到擬合直線上的位置。首尾座標相差小於 0.001 時當成封閉。
    /// 用途：量不規則多邊形輪廓。頂點請沿邊界順序給。Rows 與 Columns 個數要相同。封閉至少 3 點，開放至少 2 點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gauge_polygon (Image, Polygon, [200, 200, 290, 290], [360, 500, 500, 360], 12, 1, 8, 'all', 'best', 1, Rows, Columns, Used)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="rows">名義頂點的列。</param>
    /// <param name="columns">名義頂點的行。</param>
    /// <param name="tolerance">垂直於各邊的搜尋半長，像素。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻。</param>
    /// <param name="transition">all、positive 或 negative。</param>
    /// <param name="select">all、best、first 或 last。</param>
    /// <param name="closed">非 0 表示封閉。</param>
    /// <returns>擬合頂點、點數與輪廓。</returns>
    public static GaugePolygonResult GaugePolygon(
        ImageBuffer image, double[] rows, double[] columns, double tolerance,
        double sigma = 1, double threshold = 8, string transition = "all", string select = "best", int closed = 1)
    {
        GaugeReady(image, sigma, threshold, out byte[] gray, out byte[]? domain);
        if (rows == null || columns == null || rows.Length != columns.Length)
            throw new ArgumentException("Rows 和 Columns 的個數要相同");
        if (tolerance < 1)
            throw new ArgumentOutOfRangeException(nameof(tolerance), "Tolerance 不能小於 1");
        int kind = GaugeTransition(transition);
        int choice = GaugeSelect(select);
        if (!NativeCore.TryGaugePolygon(gray, domain, image.Width, image.Height, rows, columns, tolerance, sigma, threshold, kind, choice, closed != 0, out GaugePolygonResult native))
            native = GaugePolygonManaged(gray, domain, image.Width, image.Height, rows, columns, tolerance, sigma, threshold, kind, choice, closed != 0);
        return native;
    }

    /// <summary>兩點的歐氏距離。列往下、行往右，單位是像素。</summary>
    /// <remarks>
    /// 兩點距離。原理：列差與行差的歐氏長度。用途：量兩個特徵點的像素距離。座標可以是負的或超出影像。NaN 或無限大會傳到結果。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_pp (0, 0, 3, 4, Distance)</code>
    /// </example>
    /// <param name="row1">第一點的列。</param>
    /// <param name="column1">第一點的行。</param>
    /// <param name="row2">第二點的列。</param>
    /// <param name="column2">第二點的行。</param>
    /// <returns>歐氏距離，像素。</returns>
    public static double DistancePp(double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryDistancePp(row1, column1, row2, column2, out double native))
            return native;
        return GaugeHypot(row2 - row1, column2 - column1);
    }

    /// <summary>點到無限長直線的垂直距離。直線由兩個點決定，不是量到線段端點。</summary>
    /// <remarks>
    /// 點到直線的距離。原理：把直線兩點化成單位方向，再取點到無限長直線的垂直距離。點在線段延長線上時距離仍是 0。兩個點距離小於 1e-6 會失敗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_pl (20, 0, 0, 10, 50, 10, Distance)</code>
    /// </example>
    /// <param name="row">點的列。</param>
    /// <param name="column">點的行。</param>
    /// <param name="row1">直線起點的列。</param>
    /// <param name="column1">直線起點的行。</param>
    /// <param name="row2">直線終點的列。</param>
    /// <param name="column2">直線終點的行。</param>
    /// <returns>垂直距離，像素。</returns>
    public static double DistancePl(double row, double column, double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryDistancePl(row, column, row1, column1, row2, column2, out double native))
            return native;
        return DistancePlManaged(row, column, row1, column1, row2, column2);
    }

    /// <summary>點到線段的距離。垂足落在線段外時，改量到較近的端點。線段退化成一點時，距離就是到那一點。</summary>
    /// <remarks>
    /// 點到線段的距離。原理：先把點投影到直線，參數夾在 0 到 1，再量到投影點。垂足落在線段外時，距離改量到較近的端點。線段長度平方小於 1e-12 時，線段退化成一點，距離就是到那一點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_ps (0, 0, 0, 10, 0, 20, Distance)</code>
    /// </example>
    /// <param name="row">點的列。</param>
    /// <param name="column">點的行。</param>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <returns>點到線段的距離，像素。</returns>
    public static double DistancePs(double row, double column, double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryDistancePs(row, column, row1, column1, row2, column2, out double native))
            return native;
        return DistancePsManaged(row, column, row1, column1, row2, column2);
    }

    /// <summary>每個物件一個距離，量區域裡最近的像素到無限長直線的垂直距離。空物件略過；全部是空的就失敗。</summary>
    /// <remarks>
    /// 區域到直線的距離。原理：對每個非空物件，走訪行程裡的每個像素，取到無限長直線的最短垂直距離。空物件略過，全部是空的就失敗。多個物件不會先聯集。直線兩個點重疊會失敗。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_lr (Region, 0, 0, 0, 100, Distance)</code>
    /// </example>
    /// <param name="regions">一個或多個區域物件。</param>
    /// <param name="row1">直線起點的列。</param>
    /// <param name="column1">直線起點的行。</param>
    /// <param name="row2">直線終點的列。</param>
    /// <param name="column2">直線終點的行。</param>
    /// <returns>每個非空物件一個距離。</returns>
    public static double[] DistanceLr(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var distances = new List<double>();
        foreach (Region region in regions)
        {
            if (region.Area == 0)
                continue;
            if (NativeCore.TryDistanceLr(region, row1, column1, row2, column2, out double native))
                distances.Add(native);
            else
                distances.Add(DistanceLrManaged(region, row1, column1, row2, column2));
        }
        if (distances.Count == 0)
            throw new InvalidOperationException("區域是空的");
        return distances.ToArray();
    }

    /// <summary>每個物件一個距離，量區域裡最近的像素到線段。垂足落在線段外時，改量到較近的端點。</summary>
    /// <remarks>
    /// 區域到線段的距離。原理：對每個非空物件，走訪行程裡的每個像素，把投影夾在線段上，取最短距離。空物件略過，全部是空的就失敗。多個物件不會先聯集。線段兩個點的距離小於 1e-6 會失敗。
    /// 用途：量一塊區域離一條有限線段有多遠。用法：給區域和線段兩端的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_sr (Region, 0, 0, 0, 100, Distance)</code>
    /// </example>
    /// <param name="regions">一個或多個區域物件。</param>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <returns>每個非空物件一個距離。</returns>
    public static double[] DistanceSr(IReadOnlyList<Region> regions, double row1, double column1, double row2, double column2)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var distances = new List<double>();
        foreach (Region region in regions)
        {
            if (region.Area == 0)
                continue;
            if (NativeCore.TryDistanceSr(region, row1, column1, row2, column2, out double native))
                distances.Add(native);
            else
                distances.Add(DistanceSrManaged(region, row1, column1, row2, column2));
        }
        if (distances.Count == 0)
            throw new InvalidOperationException("區域是空的");
        return distances.ToArray();
    }

    /// <summary>每條輪廓一個距離，用輪廓上的點量到無限長直線。少於兩個點的輪廓略過。</summary>
    /// <remarks>
    /// 輪廓到直線的距離。原理：對每條至少有兩個點的輪廓，取各點到無限長直線的最短垂直距離。點在延長線上時，該點的距離是 0。全部輪廓都太短就失敗。直線兩個點重疊會失敗。
    /// 用途：量輪廓離一條基準直線有多遠。用法：給輪廓和直線兩端的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_lc (Contour, 0, 0, 0, 100, Distance)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。每個點是列與行。</param>
    /// <param name="row1">直線起點的列。</param>
    /// <param name="column1">直線起點的行。</param>
    /// <param name="row2">直線終點的列。</param>
    /// <param name="column2">直線終點的行。</param>
    /// <returns>每條有效輪廓一個距離。</returns>
    public static double[] DistanceLc(IReadOnlyList<EdgePoint[]> contours, double row1, double column1, double row2, double column2)
    {
        return ContourDistances(contours, row1, column1, row2, column2, segment: false);
    }

    /// <summary>每條輪廓一個距離，量折線到線段。折線和線段嚴格相交時是 0。不會自動把輪廓封閉。</summary>
    /// <remarks>
    /// 輪廓到線段的距離。原理：先取輪廓點到線段的最短距離；若任一段輪廓邊和線段嚴格相交，距離改為 0；再把線段兩端到各輪廓邊的距離納入。端點相碰或共線重疊時，距離仍會算成 0。少於兩個點的輪廓略過。線段兩個點重疊會失敗。
    /// 用途：量輪廓離一條有限線段有多遠。用法：給輪廓和線段兩端的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_sc (Contour, 0, 0, 0, 100, Distance)</code>
    /// </example>
    /// <param name="contours">一條或多條輪廓。每個點是列與行。</param>
    /// <param name="row1">線段起點的列。</param>
    /// <param name="column1">線段起點的行。</param>
    /// <param name="row2">線段終點的列。</param>
    /// <param name="column2">線段終點的行。</param>
    /// <returns>每條有效輪廓一個距離。</returns>
    public static double[] DistanceSc(IReadOnlyList<EdgePoint[]> contours, double row1, double column1, double row2, double column2)
    {
        return ContourDistances(contours, row1, column1, row2, column2, segment: true);
    }

    /// <summary>兩條線段的最短距離。嚴格相交時是 0。這不是無限長直線。</summary>
    /// <remarks>
    /// 兩條線段的距離。原理：兩段嚴格相交就回傳 0；否則取四個端點到另一段的最短距離。端點落在另一段上時距離是 0。線段退化成一點時，改量到那個點。
    /// 用途：量兩條有限線段之間的空隙。用法：依序給兩條線段的起點與終點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_ss (0, 0, 0, 10, 5, 0, 5, 10, Distance)</code>
    /// </example>
    /// <param name="row1">第一條起點的列。</param>
    /// <param name="column1">第一條起點的行。</param>
    /// <param name="row2">第一條終點的列。</param>
    /// <param name="column2">第一條終點的行。</param>
    /// <param name="row3">第二條起點的列。</param>
    /// <param name="column3">第二條起點的行。</param>
    /// <param name="row4">第二條終點的列。</param>
    /// <param name="column4">第二條終點的行。</param>
    /// <returns>兩條線段的最短距離，像素。</returns>
    public static double DistanceSs(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryDistanceSs(row1, column1, row2, column2, row3, column3, row4, column4, out double native))
            return native;
        return DistanceSsManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>點在無限長直線上的垂足。兩個端點重合時，垂足就是那個點。</summary>
    /// <remarks>
    /// 點在直線上的垂足。原理：把點投影到由兩點決定的無限長直線。投影可以落在線段延長線上。兩點距離平方小於 1e-12 時，垂足就是起點。
    /// 用途：找出點到直線的最近位置。用法：給點和直線兩端，得到垂足的列與行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.projection_pl (5, 4, 0, 0, 0, 10, RowProj, ColProj)</code>
    /// </example>
    /// <param name="row">點的列。</param>
    /// <param name="column">點的行。</param>
    /// <param name="row1">直線起點的列。</param>
    /// <param name="column1">直線起點的行。</param>
    /// <param name="row2">直線終點的列。</param>
    /// <param name="column2">直線終點的行。</param>
    /// <returns>垂足的列與行。</returns>
    public static (double Row, double Column) ProjectionPl(double row, double column, double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryProjectionPl(row, column, row1, column1, row2, column2, out double rowProj, out double columnProj))
            return (rowProj, columnProj);
        return ProjectionPlManaged(row, column, row1, column1, row2, column2);
    }

    /// <summary>點到圓周的距離。點在圓內時距離仍是正的，表示離圓周多遠。</summary>
    /// <remarks>
    /// 點到圓周的距離。原理：先量點到圓心的距離，再減去半徑的絕對值，結果取絕對值。負半徑和正半徑相同。半徑為 0 時，距離就是到圓心。
    /// 用途：判斷點離圓周有多遠。用法：給點、圓心和半徑。
    /// </remarks>
    /// <example>
    /// <code>Vizion.distance_pc (110, 160, 110, 150, 42, Distance)</code>
    /// </example>
    /// <param name="row">點的列。</param>
    /// <param name="column">點的行。</param>
    /// <param name="centerRow">圓心的列。</param>
    /// <param name="centerCol">圓心的行。</param>
    /// <param name="radius">圓的半徑。負值會先取絕對值。</param>
    /// <returns>點到圓周的距離，像素。</returns>
    public static double DistancePc(double row, double column, double centerRow, double centerCol, double radius)
    {
        if (NativeCore.TryDistancePc(row, column, centerRow, centerCol, radius, out double native))
            return native;
        return Math.Abs(GaugeHypot(row - centerRow, column - centerCol) - Math.Abs(radius));
    }

    /// <summary>兩直線較小的夾角，範圍 0 到 π/2 弳度。方向相反的兩條線視為平行。</summary>
    /// <remarks>
    /// 兩直線的夾角。原理：把兩條線化成單位方向，取內積的絕對值，再求反餘弦。平行時為 0，垂直時為 π/2。任一條線的兩個點重疊會失敗。
    /// 用途：量兩條邊是否垂直或平行。用法：依序給兩條線的起點與終點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.angle_ll (0, 0, 0, 10, 0, 0, 10, 0, Angle)</code>
    /// </example>
    /// <param name="row1">第一條線起點的列。</param>
    /// <param name="column1">第一條線起點的行。</param>
    /// <param name="row2">第一條線終點的列。</param>
    /// <param name="column2">第一條線終點的行。</param>
    /// <param name="row3">第二條線起點的列。</param>
    /// <param name="column3">第二條線起點的行。</param>
    /// <param name="row4">第二條線終點的列。</param>
    /// <param name="column4">第二條線終點的行。</param>
    /// <returns>夾角，弳度，範圍 0 到 π/2。</returns>
    public static double AngleLl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryAngleLl(row1, column1, row2, column2, row3, column3, row4, column4, out double native))
            return native;
        return AngleLlManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>兩條無限長直線的交點。平行時會失敗。</summary>
    /// <remarks>
    /// 兩直線的交點。原理：用兩條線的方向向量求交點參數。交點可以落在線段延長線上。方向向量的行列式絕對值小於 1e-8 時視為平行，包含其中一條線退化成一點。
    /// 用途：求兩條邊延長後的交點。用法：依序給兩條線的起點與終點，得到交點的列與行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.intersection_ll (0, 10, 50, 10, 20, 0, 20, 40, Row, Column)</code>
    /// </example>
    /// <param name="row1">第一條線起點的列。</param>
    /// <param name="column1">第一條線起點的行。</param>
    /// <param name="row2">第一條線終點的列。</param>
    /// <param name="column2">第一條線終點的行。</param>
    /// <param name="row3">第二條線起點的列。</param>
    /// <param name="column3">第二條線起點的行。</param>
    /// <param name="row4">第二條線終點的列。</param>
    /// <param name="column4">第二條線終點的行。</param>
    /// <returns>交點的列與行。</returns>
    public static (double Row, double Column) IntersectionLl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (NativeCore.TryIntersectionLl(row1, column1, row2, column2, row3, column3, row4, column4, out double row, out double column))
            return (row, column);
        return IntersectionLlManaged(row1, column1, row2, column2, row3, column3, row4, column4);
    }

    /// <summary>有向直線和水平方向的夾角。水平朝右是 0，朝下是 π/2，範圍 −π 到 π。</summary>
    /// <remarks>
    /// 直線的方向。原理：用 atan2(終點列減起點列, 終點行減起點行)。正角度在畫面上順時針。兩個點的列差與行差都小於 1e-12 時沒有方向，會失敗。
    /// 用途：量一條有方向的邊朝哪裡。用法：給起點與終點的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.angle_lx (0, 0, 0, 10, Angle)</code>
    /// </example>
    /// <param name="row1">起點的列。</param>
    /// <param name="column1">起點的行。</param>
    /// <param name="row2">終點的列。</param>
    /// <param name="column2">終點的行。</param>
    /// <returns>和水平方向的夾角，弳度。</returns>
    public static double AngleLx(double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryAngleLx(row1, column1, row2, column2, out double native))
            return native;
        return AngleLxManaged(row1, column1, row2, column2);
    }

    /// <summary>無向直線的方向。把 angle_lx 收到 −π/2 到 π/2。朝右和朝左都是 0，朝下是 π/2。</summary>
    /// <remarks>
    /// 無向直線的方向。原理：先求有向角，再每次加減 π，直到落在 −π/2 到 π/2。兩個點重合時會失敗。
    /// 用途：量一條不分方向的邊的傾角。用法：給起點與終點的列、行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.line_orientation (0, 0, 0, 10, Phi)</code>
    /// </example>
    /// <param name="row1">起點的列。</param>
    /// <param name="column1">起點的行。</param>
    /// <param name="row2">終點的列。</param>
    /// <param name="column2">終點的行。</param>
    /// <returns>無向直線的角度，弳度。</returns>
    public static double LineOrientation(double row1, double column1, double row2, double column2)
    {
        if (NativeCore.TryLineOrientation(row1, column1, row2, column2, out double native))
            return native;
        double phi = AngleLxManaged(row1, column1, row2, column2);
        while (phi > Math.PI / 2)
            phi -= Math.PI;
        while (phi < -Math.PI / 2)
            phi += Math.PI;
        return phi;
    }

    static void GaugeReady(ImageBuffer image, double sigma, double threshold, out byte[] gray, out byte[]? domain)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (sigma < 0)
            throw new ArgumentOutOfRangeException(nameof(sigma), "Sigma 不能小於 0");
        if (threshold < 0)
            throw new ArgumentOutOfRangeException(nameof(threshold), "Threshold 不能小於 0");
        gray = image.GrayBytes();
        domain = image.Domain == null ? null : GaugeMask(image.Domain, image.Width, image.Height);
    }

    static byte[] GaugeMask(Region region, int width, int height)
    {
        var mask = new byte[width * height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
                mask[offset + column] = 255;
        }
        return mask;
    }

    static int GaugeTransition(string transition)
    {
        string mode = (transition ?? "all").Trim().Trim('\'').Trim('"');
        string low = mode.ToLowerInvariant();
        if (low is "all" or "any" || mode is "全部" or "所有")
            return 0;
        if (low is "positive" or "pos" or "+" or "dark_to_light" || mode is "由暗到亮")
            return 1;
        if (low is "negative" or "neg" or "-" or "light_to_dark" || mode is "由亮到暗")
            return 2;
        throw new ArgumentException("Transition 不認得 " + transition);
    }

    static int GaugeSelect(string select)
    {
        string mode = (select ?? "best").Trim().Trim('\'').Trim('"');
        string low = mode.ToLowerInvariant();
        if (low is "all" or "any" || mode is "全部" or "所有")
            return 0;
        if (low is "best" or "strongest" || mode is "最強" or "最大")
            return 1;
        if (low is "first" || mode is "第一" or "第一個")
            return 2;
        if (low is "last" || mode is "最後" or "最後一個")
            return 3;
        throw new ArgumentException("Select 不認得 " + select);
    }

    static int GaugeRound(double value)
    {
        double basis = Math.Floor(value);
        double diff = value - basis;
        int whole = (int)basis;
        if (diff > 0.5)
            return whole + 1;
        if (diff < 0.5)
            return whole;
        return (whole & 1) != 0 ? whole + 1 : whole;
    }

    static double GaugeSample(byte[] gray, byte[]? domain, int width, int height, double x, double y)
    {
        if (x < 0 || y < 0 || x > width - 1 || y > height - 1)
            return double.NaN;
        if (domain != null)
        {
            int ix = Math.Clamp(GaugeRound(x), 0, width - 1);
            int iy = Math.Clamp(GaugeRound(y), 0, height - 1);
            if (domain[iy * width + ix] <= 0)
                return double.NaN;
        }
        int x0 = (int)Math.Floor(x);
        int y0 = (int)Math.Floor(y);
        int x1 = Math.Min(x0 + 1, width - 1);
        int y1 = Math.Min(y0 + 1, height - 1);
        double dx = x - x0;
        double dy = y - y0;
        double top = gray[y0 * width + x0] * (1 - dx) + gray[y0 * width + x1] * dx;
        double bottom = gray[y1 * width + x0] * (1 - dx) + gray[y1 * width + x1] * dx;
        return top * (1 - dy) + bottom * dy;
    }

    static void GaugeSmooth(double[] values, double sigmaPx, double step)
    {
        if (sigmaPx <= 0.05 || values.Length < 5)
            return;
        double sigma = Math.Max(sigmaPx / step, 0.25);
        int radius = GaugeRound(sigma * 3.0);
        if (radius < 1)
            radius = 1;
        if (radius > (values.Length - 1) / 2)
            radius = (values.Length - 1) / 2;
        int kernelLength = radius * 2 + 1;
        var kernel = new double[kernelLength];
        double sum = 0;
        for (int offset = -radius; offset <= radius; offset++)
        {
            double tap = Math.Exp(-0.5 * (offset / sigma) * (offset / sigma));
            kernel[offset + radius] = tap;
            sum += tap;
        }
        for (int i = 0; i < kernelLength; i++)
            kernel[i] /= sum;
        var number = new double[values.Length];
        var weight = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            bool finite = double.IsFinite(values[i]);
            double filled = finite ? values[i] : 0;
            double mask = finite ? 1 : 0;
            for (int offset = -radius; offset <= radius; offset++)
            {
                int at = i + offset;
                if (at < 0 || at >= values.Length)
                    continue;
                number[at] += filled * kernel[offset + radius];
                weight[at] += mask * kernel[offset + radius];
            }
        }
        for (int i = 0; i < values.Length; i++)
            values[i] = weight[i] > 0.5 ? number[i] / weight[i] : double.NaN;
    }

    static GaugeHit[] GaugeLocate(byte[] gray, byte[]? domain, int width, int height, double column1, double row1, double column2, double row2, double sigma, double threshold, int transition)
    {
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1.5)
            return Array.Empty<GaugeHit>();
        const double step = 0.5;
        int count = (int)(length / step) + 1;
        dx /= length;
        dy /= length;
        var xs = new double[count];
        var ys = new double[count];
        var values = new double[count];
        var gradient = new double[count];
        var distance = new double[count];
        for (int i = 0; i < count; i++)
        {
            distance[i] = length * i / (count - 1);
            xs[i] = column1 + dx * distance[i];
            ys[i] = row1 + dy * distance[i];
            values[i] = GaugeSample(gray, domain, width, height, xs[i], ys[i]);
            gradient[i] = double.NaN;
        }
        double spacing = distance[1] - distance[0];
        GaugeSmooth(values, sigma, step);
        for (int i = 1; i < count - 1; i++)
        {
            if (double.IsFinite(values[i - 1]) && double.IsFinite(values[i + 1]))
                gradient[i] = (values[i + 1] - values[i - 1]) / (2 * step);
        }
        var hits = new List<GaugeHit>();
        for (int index = 2; index < count - 2; index++)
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
            double at = index + delta;
            int i0 = (int)Math.Floor(at);
            int i1 = Math.Min(i0 + 1, count - 1);
            double frac = at - i0;
            hits.Add(new GaugeHit(
                ys[i0] * (1 - frac) + ys[i1] * frac,
                xs[i0] * (1 - frac) + xs[i1] * frac,
                mid,
                at * spacing));
        }
        return hits.ToArray();
    }

    static GaugeHit[] GaugePick(GaugeHit[] hits, int select)
    {
        if (hits.Length == 0)
            return hits;
        Array.Sort(hits, (left, right) => left.Distance.CompareTo(right.Distance));
        if (select == 0)
            return hits;
        if (select == 2)
            return new[] { hits[0] };
        if (select == 3)
            return new[] { hits[^1] };
        GaugeHit best = hits[0];
        for (int i = 1; i < hits.Length; i++)
        {
            if (Math.Abs(hits[i].Amplitude) > Math.Abs(best.Amplitude))
                best = hits[i];
        }
        return new[] { best };
    }

    static GaugeHit[] GaugePointManaged(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double sigma, double threshold, int transition, int select)
        => GaugePick(GaugeLocate(gray, domain, width, height, column1, row1, column2, row2, sigma, threshold, transition), select);

    static List<(double X, double Y)> GaugeAlong(byte[] gray, byte[]? domain, int width, int height, double x0, double y0, double x1, double y1, double tolerance, double sigma, double threshold, int transition, int select)
    {
        double dx = x1 - x0;
        double dy = y1 - y0;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("量測段至少要 2 像素");
        dx /= length;
        dy /= length;
        double nx = -dy;
        double ny = dx;
        int count = GaugeRound(length / 3.5);
        if (count < 8)
            count = 8;
        if (count > 56)
            count = 56;
        int choice = select == 0 ? 1 : select;
        var points = new List<(double X, double Y)>();
        for (int index = 0; index < count; index++)
        {
            double t = length * (index + 0.5) / count;
            double cx = x0 + dx * t;
            double cy = y0 + dy * t;
            GaugeHit[] found = GaugePick(GaugeLocate(gray, domain, width, height, cx - nx * tolerance, cy - ny * tolerance, cx + nx * tolerance, cy + ny * tolerance, sigma, threshold, transition), choice);
            if (found.Length > 0)
                points.Add((found[0].Column, found[0].Row));
        }
        return points;
    }

    static void GaugeShrink(double x0, double y0, double x1, double y1, double pixels, out double ox0, out double oy0, out double ox1, out double oy1)
    {
        double dx = x1 - x0;
        double dy = y1 - y0;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6 || length <= pixels * 2 + 2)
        {
            ox0 = x0;
            oy0 = y0;
            ox1 = x1;
            oy1 = y1;
            return;
        }
        dx /= length;
        dy /= length;
        ox0 = x0 + dx * pixels;
        oy0 = y0 + dy * pixels;
        ox1 = x1 - dx * pixels;
        oy1 = y1 - dy * pixels;
    }

    static void GaugeSvd(List<(double X, double Y)> points, double nx, double ny, out double ox, out double oy, out double dx, out double dy)
    {
        double cx = 0, cy = 0;
        foreach (var point in points)
        {
            cx += point.X;
            cy += point.Y;
        }
        cx /= points.Count;
        cy /= points.Count;
        double xx = 0, xy = 0, yy = 0;
        foreach (var point in points)
        {
            double px = point.X - cx;
            double py = point.Y - cy;
            xx += px * px;
            xy += px * py;
            yy += py * py;
        }
        double disc = Math.Sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
        double lambda = 0.5 * (xx + yy + disc);
        if (Math.Sqrt(lambda) < 1e-6)
            throw new InvalidOperationException("邊緣點擠在一起，無法擬合直線");
        double vx, vy;
        if (Math.Abs(xy) > 1e-15 || Math.Abs(lambda - yy) > 1e-15)
        {
            vx = lambda - yy;
            vy = xy;
            if (Math.Abs(vx) < 1e-15 && Math.Abs(vy) < 1e-15)
            {
                vx = xy;
                vy = lambda - xx;
            }
        }
        else if (xx >= yy)
        {
            vx = 1;
            vy = 0;
        }
        else
        {
            vx = 0;
            vy = 1;
        }
        double norm = Math.Sqrt(vx * vx + vy * vy);
        vx /= norm;
        vy /= norm;
        if (vx * nx + vy * ny < 0)
        {
            vx = -vx;
            vy = -vy;
        }
        ox = cx;
        oy = cy;
        dx = vx;
        dy = vy;
    }

    static (double Ox, double Oy, double Dx, double Dy, int Used) GaugeRefit(List<(double X, double Y)> points, double nx, double ny)
    {
        GaugeSvd(points, nx, ny, out double ox, out double oy, out double dx, out double dy);
        var kept = new List<(double X, double Y)>();
        foreach (var point in points)
        {
            double dist = Math.Abs((point.X - ox) * dy - (point.Y - oy) * dx);
            if (dist <= 2)
                kept.Add(point);
        }
        if (kept.Count >= 2 && kept.Count < points.Count)
        {
            GaugeSvd(kept, nx, ny, out ox, out oy, out dx, out dy);
            return (ox, oy, dx, dy, kept.Count);
        }
        return (ox, oy, dx, dy, points.Count);
    }

    static (double X, double Y) GaugeProject(double ox, double oy, double dx, double dy, double x, double y)
    {
        double t = (x - ox) * dx + (y - oy) * dy;
        return (ox + dx * t, oy + dy * t);
    }

    static GaugeLineResult GaugeLineManaged(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double tolerance, double sigma, double threshold, int transition, int select)
    {
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("直線量規至少要 2 像素");
        dx /= length;
        dy /= length;
        GaugeShrink(column1, row1, column2, row2, Math.Min(4, length * 0.08), out double sx0, out double sy0, out double sx1, out double sy1);
        var points = GaugeAlong(gray, domain, width, height, sx0, sy0, sx1, sy1, tolerance, sigma, threshold, transition, select);
        if (points.Count < 2)
            throw new InvalidOperationException("直線量規找不到足夠的邊緣。請加長名義直線、加大 Tolerance，或降低 Threshold");
        var fit = GaugeRefit(points, dx, dy);
        var start = GaugeProject(fit.Ox, fit.Oy, fit.Dx, fit.Dy, column1, row1);
        var end = GaugeProject(fit.Ox, fit.Oy, fit.Dx, fit.Dy, column2, row2);
        return new GaugeLineResult(start.Y, start.X, end.Y, end.X, Math.Atan2(fit.Dy, fit.Dx), fit.Used, new[] { new EdgePoint(start.Y, start.X), new EdgePoint(end.Y, end.X) });
    }

    static void GaugeFitCircle(List<(double X, double Y)> points, double guessRow, double guessCol, double guessRadius, out double row, out double column, out double radius)
    {
        double cx = guessCol;
        double cy = guessRow;
        double rad = guessRadius;
        for (int iter = 0; iter < 12; iter++)
        {
            var ata = new double[3, 3];
            var atb = new double[3];
            foreach (var point in points)
            {
                double px = point.X - cx;
                double py = point.Y - cy;
                double dist = Math.Max(GaugeHypot(px, py), 1e-6);
                double residual = dist - rad;
                double[] jac = { -px / dist, -py / dist, -1 };
                for (int r = 0; r < 3; r++)
                {
                    atb[r] += jac[r] * residual;
                    for (int c = 0; c < 3; c++)
                        ata[r, c] += jac[r] * jac[c];
                }
            }
            if (!GaugeSolve3(ata, atb, out double[] step))
                break;
            double move = GaugeHypot(step[0], step[1]);
            if (move > 6)
            {
                step[0] *= 6 / move;
                step[1] *= 6 / move;
                step[2] *= 6 / move;
                move = 6;
            }
            cx -= step[0];
            cy -= step[1];
            rad = Math.Max(0.5, rad - step[2]);
            if (move < 1e-4 && Math.Abs(step[2]) < 1e-4)
                break;
        }
        row = cy;
        column = cx;
        radius = rad;
    }

    static bool GaugeSolve3(double[,] a, double[] b, out double[] x)
    {
        x = new double[3];
        var m = (double[,])a.Clone();
        var rhs = (double[])b.Clone();
        for (int i = 0; i < 3; i++)
        {
            int pivot = i;
            for (int j = i + 1; j < 3; j++)
            {
                if (Math.Abs(m[j, i]) > Math.Abs(m[pivot, i]))
                    pivot = j;
            }
            if (Math.Abs(m[pivot, i]) < 1e-18)
                return false;
            if (pivot != i)
            {
                for (int k = 0; k < 3; k++)
                    (m[i, k], m[pivot, k]) = (m[pivot, k], m[i, k]);
                (rhs[i], rhs[pivot]) = (rhs[pivot], rhs[i]);
            }
            for (int j = i + 1; j < 3; j++)
            {
                double factor = m[j, i] / m[i, i];
                for (int k = i; k < 3; k++)
                    m[j, k] -= factor * m[i, k];
                rhs[j] -= factor * rhs[i];
            }
        }
        for (int i = 2; i >= 0; i--)
        {
            double sum = rhs[i];
            for (int j = i + 1; j < 3; j++)
                sum -= m[i, j] * x[j];
            x[i] = sum / m[i, i];
        }
        return double.IsFinite(x[0]) && double.IsFinite(x[1]) && double.IsFinite(x[2]);
    }

    static (double Row, double Column, double Radius, int Used) GaugeRefitCircle(List<(double X, double Y)> points, double row, double column, double radius, double tolerance)
    {
        GaugeFitCircle(points, row, column, radius, out double fittedRow, out double fittedColumn, out double fittedRadius);
        var kept = new List<(double X, double Y)>();
        foreach (var point in points)
        {
            double dist = GaugeHypot(point.X - fittedColumn, point.Y - fittedRow);
            if (Math.Abs(dist - fittedRadius) <= 2)
                kept.Add(point);
        }
        int used;
        if (kept.Count >= 3 && kept.Count < points.Count)
        {
            GaugeFitCircle(kept, fittedRow, fittedColumn, fittedRadius, out fittedRow, out fittedColumn, out fittedRadius);
            used = kept.Count;
        }
        else
            used = points.Count;
        double dr = fittedRow - row;
        double dc = fittedColumn - column;
        double distCenter = GaugeHypot(dr, dc);
        if (distCenter > tolerance && distCenter >= 1e-9)
        {
            fittedRow = row + dr * tolerance / distCenter;
            fittedColumn = column + dc * tolerance / distCenter;
        }
        fittedRadius = Math.Clamp(fittedRadius, radius - tolerance, radius + tolerance);
        return (fittedRow, fittedColumn, fittedRadius, used);
    }

    static List<(double X, double Y)> GaugeCirclePoints(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double tolerance, double sigma, double threshold, int transition, int select)
    {
        int count = GaugeRound(Math.Tau * radius / 4);
        if (count < 24)
            count = 24;
        if (count > 72)
            count = 72;
        int choice = select == 0 ? 1 : select;
        double inner = Math.Max(0, radius - tolerance);
        double outer = radius + tolerance;
        var points = new List<(double X, double Y)>();
        for (int index = 0; index < count; index++)
        {
            double angle = Math.Tau * index / count;
            double dx = Math.Cos(angle);
            double dy = Math.Sin(angle);
            GaugeHit[] found = GaugePick(GaugeLocate(gray, domain, width, height, column + dx * inner, row + dy * inner, column + dx * outer, row + dy * outer, sigma, threshold, transition), choice);
            if (found.Length > 0)
                points.Add((found[0].Column, found[0].Row));
        }
        return points;
    }

    static EdgePoint[] GaugeArc(double row, double column, double radius, double start, double extent, int count)
    {
        count = Math.Max(8, count);
        var points = new EdgePoint[count + 1];
        for (int index = 0; index <= count; index++)
        {
            double angle = start + extent * index / count;
            points[index] = new EdgePoint(row + radius * Math.Sin(angle), column + radius * Math.Cos(angle));
        }
        return points;
    }

    static GaugeCircleResult GaugeCircleManaged(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double tolerance, double sigma, double threshold, int transition, int select)
    {
        var points = GaugeCirclePoints(gray, domain, width, height, row, column, radius, tolerance, sigma, threshold, transition, select);
        if (points.Count < 3)
            throw new InvalidOperationException("圓量規找不到足夠的邊緣。請把名義圓心移近真實圓心、加大 Tolerance，或降低 Threshold");
        var fit = GaugeRefitCircle(points, row, column, radius, tolerance);
        return new GaugeCircleResult(fit.Row, fit.Column, fit.Radius, fit.Used, GaugeArc(fit.Row, fit.Column, fit.Radius, 0, Math.Tau, 96));
    }

    static bool GaugeIntersect(double ox1, double oy1, double dx1, double dy1, double ox2, double oy2, double dx2, double dy2, out double x, out double y)
    {
        double det = dx1 * dy2 - dy1 * dx2;
        x = 0;
        y = 0;
        if (Math.Abs(det) < 1e-8)
            return false;
        double t = ((ox2 - ox1) * dy2 - (oy2 - oy1) * dx2) / det;
        x = ox1 + dx1 * t;
        y = oy1 + dy1 * t;
        return true;
    }

    static (double Ox, double Oy, double Dx, double Dy, int Used) GaugeSide(byte[] gray, byte[]? domain, int width, int height, double x0, double y0, double x1, double y1, double tolerance, double sigma, double threshold, int transition, int select, string message)
    {
        double cut = GaugeHypot(x1 - x0, y1 - y0) * 0.12;
        GaugeShrink(x0, y0, x1, y1, cut, out double sx0, out double sy0, out double sx1, out double sy1);
        var points = GaugeAlong(gray, domain, width, height, sx0, sy0, sx1, sy1, tolerance, sigma, threshold, transition, select);
        if (points.Count < 2)
            throw new InvalidOperationException(message);
        double dx = x1 - x0;
        double dy = y1 - y0;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("邊的長度是 0");
        return GaugeRefit(points, dx / length, dy / length);
    }

    static GaugeRectResult GaugeRectangleManaged(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double length1, double length2, double tolerance, double sigma, double threshold, int transition, int select)
    {
        double ux = Math.Cos(phi);
        double uy = Math.Sin(phi);
        double vx = -Math.Sin(phi);
        double vy = Math.Cos(phi);
        (double X, double Y) Corner(int su, int sv) => (column + su * length1 * ux + sv * length2 * vx, row + su * length1 * uy + sv * length2 * vy);
        var corners = new[] { Corner(1, 1), Corner(-1, 1), Corner(-1, -1), Corner(1, -1) };
        var lines = new (double Ox, double Oy, double Dx, double Dy, int Used)[4];
        int used = 0;
        for (int index = 0; index < 4; index++)
        {
            var start = corners[index];
            var end = corners[(index + 1) % 4];
            lines[index] = GaugeSide(gray, domain, width, height, start.X, start.Y, end.X, end.Y, tolerance, sigma, threshold, transition, select, $"矩形的第 {index + 1} 邊找不到邊緣。請把名義矩形移近目標、加大 Tolerance，或降低 Threshold");
            used += lines[index].Used;
        }
        var fitted = new (double X, double Y)[4];
        for (int index = 0; index < 4; index++)
        {
            var prev = lines[(index + 3) % 4];
            var current = lines[index];
            if (!GaugeIntersect(prev.Ox, prev.Oy, prev.Dx, prev.Dy, current.Ox, current.Oy, current.Dx, current.Dy, out double x, out double y))
                throw new InvalidOperationException("矩形的四邊擬合後沒有交點");
            fitted[index] = (x, y);
        }
        double centerX = (fitted[0].X + fitted[1].X + fitted[2].X + fitted[3].X) / 4;
        double centerY = (fitted[0].Y + fitted[1].Y + fitted[2].Y + fitted[3].Y) / 4;
        double uX = (fitted[0].X + fitted[3].X) / 2 - centerX;
        double uY = (fitted[0].Y + fitted[3].Y) / 2 - centerY;
        double vX = (fitted[0].X + fitted[1].X) / 2 - centerX;
        double vY = (fitted[0].Y + fitted[1].Y) / 2 - centerY;
        if (uX * ux + uY * uy < 0)
        {
            uX = -uX;
            uY = -uY;
        }
        var contour = new EdgePoint[5];
        for (int i = 0; i < 4; i++)
            contour[i] = new EdgePoint(fitted[i].Y, fitted[i].X);
        contour[4] = contour[0];
        return new GaugeRectResult(centerY, centerX, Math.Atan2(uY, uX), GaugeHypot(uX, uY), GaugeHypot(vX, vY), used, contour);
    }

    static List<(double X, double Y)> GaugeArcPoints(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double start, double extent, double tolerance, double sigma, double threshold, int transition, int select)
    {
        int count = GaugeRound(Math.Abs(extent) * radius / 4);
        if (count < 8)
            count = 8;
        if (count > 48)
            count = 48;
        int choice = select == 0 ? 1 : select;
        double inner = Math.Max(0, radius - tolerance);
        double outer = radius + tolerance;
        var points = new List<(double X, double Y)>();
        for (int index = 0; index < count; index++)
        {
            double angle = start + extent * (0.08 + 0.84 * (index + 0.5) / count);
            double dx = Math.Cos(angle);
            double dy = Math.Sin(angle);
            GaugeHit[] found = GaugePick(GaugeLocate(gray, domain, width, height, column + dx * inner, row + dy * inner, column + dx * outer, row + dy * outer, sigma, threshold, transition), choice);
            if (found.Length > 0)
                points.Add((found[0].Column, found[0].Row));
        }
        return points;
    }

    static List<(double X, double Y)> GaugeRadialPoints(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius1, double radius2, double angle, double tolerance, double sigma, double threshold, int transition, int select)
    {
        double span = radius2 - radius1;
        double near = radius1 + span * 0.15;
        double far = radius2 - span * 0.15;
        double dx = Math.Cos(angle);
        double dy = Math.Sin(angle);
        double tx = -dy;
        double ty = dx;
        double length = far - near;
        int count = GaugeRound(length / 3.5);
        if (count < 6)
            count = 6;
        if (count > 24)
            count = 24;
        int choice = select == 0 ? 1 : select;
        var points = new List<(double X, double Y)>();
        for (int index = 0; index < count; index++)
        {
            double radius = near + length * (index + 0.5) / count;
            double cx = column + dx * radius;
            double cy = row + dy * radius;
            GaugeHit[] found = GaugePick(GaugeLocate(gray, domain, width, height, cx - tx * tolerance, cy - ty * tolerance, cx + tx * tolerance, cy + ty * tolerance, sigma, threshold, transition), choice);
            if (found.Length > 0)
                points.Add((found[0].Column, found[0].Row));
        }
        return points;
    }

    static double GaugeMedianRadius(List<(double X, double Y)> points, double row, double column)
    {
        var dists = points.Select(point => GaugeHypot(point.X - column, point.Y - row)).OrderBy(value => value).ToArray();
        if (dists.Length == 0)
            return 0;
        if ((dists.Length & 1) == 1)
            return dists[dists.Length / 2];
        return 0.5 * (dists[dists.Length / 2 - 1] + dists[dists.Length / 2]);
    }

    static double GaugeMeanAngle(List<(double X, double Y)> points, double row, double column)
    {
        double sine = 0, cosine = 0;
        foreach (var point in points)
        {
            double angle = Math.Atan2(point.Y - row, point.X - column);
            sine += Math.Sin(angle);
            cosine += Math.Cos(angle);
        }
        return Math.Atan2(sine, cosine);
    }

    static GaugeWedgeResult GaugeWedgeManaged(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius1, double radius2, double angleStart, double angleExtent, double tolerance, double sigma, double threshold, int transition, int select)
    {
        var outer = GaugeArcPoints(gray, domain, width, height, row, column, radius2, angleStart, angleExtent, tolerance, sigma, threshold, transition, select);
        var inner = GaugeArcPoints(gray, domain, width, height, row, column, radius1, angleStart, angleExtent, tolerance, sigma, threshold, transition, select);
        if (outer.Count < 3)
            throw new InvalidOperationException("扇形的外弧找不到足夠的邊緣。請把名義圓心移近、加大 Tolerance，或降低 Threshold");
        if (inner.Count < 3)
            throw new InvalidOperationException("扇形的內弧找不到足夠的邊緣。請把名義圓心移近、加大 Tolerance，或降低 Threshold");
        var begin = GaugeRadialPoints(gray, domain, width, height, row, column, radius1, radius2, angleStart, tolerance, sigma, threshold, transition, select);
        var end = GaugeRadialPoints(gray, domain, width, height, row, column, radius1, radius2, angleStart + angleExtent, tolerance, sigma, threshold, transition, select);
        if (begin.Count < 2)
            throw new InvalidOperationException("扇形的起始邊找不到邊緣。請調整起始角、加大 Tolerance，或降低 Threshold");
        if (end.Count < 2)
            throw new InvalidOperationException("扇形的結束邊找不到邊緣。請調整張角、加大 Tolerance，或降低 Threshold");
        GaugeFitCircle(outer, row, column, radius2, out double fittedRow, out double fittedCol, out double fittedRadius);
        var kept = outer.Where(point => Math.Abs(GaugeHypot(point.X - fittedCol, point.Y - fittedRow) - fittedRadius) <= 2).ToList();
        if (kept.Count >= 3 && kept.Count < outer.Count)
            GaugeFitCircle(kept, fittedRow, fittedCol, fittedRadius, out fittedRow, out fittedCol, out fittedRadius);
        else
            kept = outer;
        double dr = fittedRow - row;
        double dc = fittedCol - column;
        double dist = GaugeHypot(dr, dc);
        if (dist > tolerance && dist >= 1e-9)
        {
            fittedRow = row + dr * tolerance / dist;
            fittedCol = column + dc * tolerance / dist;
        }
        double angle0 = GaugeMeanAngle(begin, fittedRow, fittedCol);
        double angle1 = GaugeMeanAngle(end, fittedRow, fittedCol);
        double sweep = angleExtent >= 0 ? PositiveMod(angle1 - angle0, Math.Tau) : -PositiveMod(angle0 - angle1, Math.Tau);
        double radiusOut = GaugeMedianRadius(kept, fittedRow, fittedCol);
        double radiusIn = GaugeMedianRadius(inner, fittedRow, fittedCol);
        var contour = GaugeArc(fittedRow, fittedCol, radiusOut, angle0, sweep, 48).ToList();
        var innerArc = GaugeArc(fittedRow, fittedCol, radiusIn, angle0, sweep, 32);
        Array.Reverse(innerArc);
        contour.AddRange(innerArc);
        contour.Add(contour[0]);
        return new GaugeWedgeResult(fittedRow, fittedCol, radiusIn, radiusOut, angle0, sweep, kept.Count + inner.Count + begin.Count + end.Count, contour.ToArray());
    }

    static double GaugeHypot(double x, double y)
    {
        if (double.IsInfinity(x) || double.IsInfinity(y))
            return double.PositiveInfinity;
        if (double.IsNaN(x) || double.IsNaN(y))
            return double.NaN;
        DecodeAbs(x, out System.Numerics.BigInteger mx, out int ex);
        DecodeAbs(y, out System.Numerics.BigInteger my, out int ey);
        if (mx.IsZero)
            return Math.Abs(y);
        if (my.IsZero)
            return Math.Abs(x);
        int sx = 2 * ex;
        int sy = 2 * ey;
        int scale = Math.Min(sx, sy);
        System.Numerics.BigInteger total = (mx * mx << (sx - scale)) + (my * my << (sy - scale));
        if ((scale & 1) != 0)
        {
            total <<= 1;
            scale -= 1;
        }
        const int extra = 60;
        System.Numerics.BigInteger rad = IntSqrt(total << (2 * extra));
        if (rad.IsZero)
            return 0;
        int bits = BitLength(rad);
        int exp2 = scale / 2 - extra;
        System.Numerics.BigInteger mant;
        if (bits > 53)
        {
            int drop = bits - 53;
            mant = rad >> drop;
            System.Numerics.BigInteger rest = rad & ((System.Numerics.BigInteger.One << drop) - 1);
            System.Numerics.BigInteger half = System.Numerics.BigInteger.One << (drop - 1);
            if (rest > half || (rest == half && !(mant & 1).IsZero))
                mant += 1;
            exp2 += drop;
            if (mant == (System.Numerics.BigInteger.One << 53))
            {
                mant >>= 1;
                exp2 += 1;
            }
        }
        else
        {
            mant = rad << (53 - bits);
            exp2 -= 53 - bits;
        }
        int unbiased = exp2 + 52;
        if (unbiased >= 1024)
            return double.PositiveInfinity;
        if (unbiased <= -1022)
            return ScalePower2((double)mant, exp2);
        ulong packed = ((ulong)(unbiased + 1023) << 52) | (ulong)(mant - (System.Numerics.BigInteger.One << 52));
        return BitConverter.Int64BitsToDouble(unchecked((long)packed));
    }

    static double ScalePower2(double value, int exp)
    {
        while (exp > 1000)
        {
            value *= Math.Pow(2, 1000);
            exp -= 1000;
        }
        while (exp < -1000)
        {
            value *= Math.Pow(2, -1000);
            exp += 1000;
        }
        return value * Math.Pow(2, exp);
    }

    static void DecodeAbs(double value, out System.Numerics.BigInteger mant, out int exp)
    {
        ulong bits = unchecked((ulong)BitConverter.DoubleToInt64Bits(value)) & 0x7fffffffffffffffUL;
        int biased = (int)(bits >> 52);
        ulong frac = bits & 0xfffffffffffffUL;
        if (biased == 0)
        {
            mant = frac;
            exp = 1 - 1023 - 52;
            return;
        }
        mant = frac | (1UL << 52);
        exp = biased - 1023 - 52;
    }

    static int BitLength(System.Numerics.BigInteger value)
    {
        byte[] bytes = value.ToByteArray();
        int bits = (bytes.Length - 1) * 8;
        byte top = bytes[^1];
        if (top == 0 && bytes.Length > 1)
        {
            bits -= 8;
            top = bytes[^2];
        }
        while (top != 0)
        {
            bits++;
            top >>= 1;
        }
        return bits;
    }

    static System.Numerics.BigInteger IntSqrt(System.Numerics.BigInteger value)
    {
        if (value <= 0)
            return 0;
        System.Numerics.BigInteger guess = System.Numerics.BigInteger.One << ((BitLength(value) + 1) / 2);
        while (true)
        {
            System.Numerics.BigInteger next = (guess + value / guess) >> 1;
            if (next >= guess)
                return guess;
            guess = next;
        }
    }

    static double PositiveMod(double value, double modulus)
    {
        double result = value % modulus;
        return result < 0 ? result + modulus : result;
    }

    static GaugePolygonResult GaugePolygonManaged(byte[] gray, byte[]? domain, int width, int height, double[] rows, double[] columns, double tolerance, double sigma, double threshold, int transition, int select, bool closed)
    {
        var rowList = rows.ToList();
        var colList = columns.ToList();
        if (rowList.Count >= 2 && Math.Abs(rowList[0] - rowList[^1]) < 1e-3 && Math.Abs(colList[0] - colList[^1]) < 1e-3)
        {
            rowList.RemoveAt(rowList.Count - 1);
            colList.RemoveAt(colList.Count - 1);
            closed = true;
        }
        if (rowList.Count < (closed ? 3 : 2))
            throw new InvalidOperationException(closed ? "封閉多邊形至少要 3 個頂點" : "多邊形至少要 2 個頂點");
        int edgeCount = closed ? rowList.Count : rowList.Count - 1;
        var lines = new (double Ox, double Oy, double Dx, double Dy, int Used)[edgeCount];
        int used = 0;
        for (int index = 0; index < edgeCount; index++)
        {
            int next = (index + 1) % rowList.Count;
            lines[index] = GaugeSide(gray, domain, width, height, colList[index], rowList[index], colList[next], rowList[next], tolerance, sigma, threshold, transition, select, $"多邊形的第 {index + 1} 邊找不到邊緣。請把該邊移近目標、加大 Tolerance，或降低 Threshold");
            used += lines[index].Used;
        }
        var vertices = new List<(double X, double Y)>();
        if (closed)
        {
            for (int index = 0; index < edgeCount; index++)
            {
                var prev = lines[(index + edgeCount - 1) % edgeCount];
                var current = lines[index];
                if (!GaugeIntersect(prev.Ox, prev.Oy, prev.Dx, prev.Dy, current.Ox, current.Oy, current.Dx, current.Dy, out double x, out double y))
                {
                    x = colList[index];
                    y = rowList[index];
                }
                vertices.Add((x, y));
            }
        }
        else
        {
            vertices.Add(GaugeProject(lines[0].Ox, lines[0].Oy, lines[0].Dx, lines[0].Dy, colList[0], rowList[0]));
            for (int index = 1; index < edgeCount; index++)
            {
                var prev = lines[index - 1];
                var current = lines[index];
                if (!GaugeIntersect(prev.Ox, prev.Oy, prev.Dx, prev.Dy, current.Ox, current.Oy, current.Dx, current.Dy, out double x, out double y))
                {
                    x = colList[index];
                    y = rowList[index];
                }
                vertices.Add((x, y));
            }
            var last = lines[^1];
            vertices.Add(GaugeProject(last.Ox, last.Oy, last.Dx, last.Dy, colList[^1], rowList[^1]));
        }
        var contour = vertices.Select(point => new EdgePoint(point.Y, point.X)).ToList();
        if (closed)
            contour.Add(contour[0]);
        return new GaugePolygonResult(vertices.Select(point => point.Y).ToArray(), vertices.Select(point => point.X).ToArray(), used, contour.ToArray());
    }

    static double DistancePlManaged(double row, double column, double row1, double column1, double row2, double column2)
    {
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("直線的兩個點重疊");
        dx /= length;
        dy /= length;
        return Math.Abs((column - column1) * dy - (row - row1) * dx);
    }

    static double DistancePsManaged(double row, double column, double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double length2 = drow * drow + dcol * dcol;
        double projRow = row1;
        double projCol = column1;
        if (length2 >= 1e-12)
        {
            double scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
            if (scale < 0)
            {
                projRow = row1;
                projCol = column1;
            }
            else if (scale > 1)
            {
                projRow = row2;
                projCol = column2;
            }
            else
            {
                projRow = row1 + scale * drow;
                projCol = column1 + scale * dcol;
            }
        }
        return GaugeHypot(row - projRow, column - projCol);
    }

    static double DistanceLrManaged(Region region, double row1, double column1, double row2, double column2)
    {
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("直線的兩個點重疊");
        dx /= length;
        dy /= length;
        double best = double.PositiveInfinity;
        for (int run = 0; run < region.Rows.Length; run++)
        {
            for (int column = region.Columns[run]; column < region.Columns[run] + region.Lengths[run]; column++)
            {
                double dist = Math.Abs((column - column1) * dy - (region.Rows[run] - row1) * dx);
                if (dist < best)
                    best = dist;
            }
        }
        if (!double.IsFinite(best))
            throw new InvalidOperationException("區域是空的");
        return best;
    }

    static double[] ContourDistances(IReadOnlyList<EdgePoint[]> contours, double row1, double column1, double row2, double column2, bool segment)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        var distances = new List<double>();
        foreach (EdgePoint[] contour in contours)
        {
            if (contour == null || contour.Length < 2)
                continue;
            if (segment)
            {
                if (NativeCore.TryDistanceSc(contour, row1, column1, row2, column2, out double native))
                    distances.Add(native);
                else
                    distances.Add(DistanceScManaged(contour, row1, column1, row2, column2));
            }
            else if (NativeCore.TryDistanceLc(contour, row1, column1, row2, column2, out double native))
                distances.Add(native);
            else
                distances.Add(DistanceLcManaged(contour, row1, column1, row2, column2));
        }
        if (distances.Count == 0)
            throw new InvalidOperationException("輪廓是空的");
        return distances.ToArray();
    }

    static double PointOnSegment(double row, double column, double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double length = GaugeHypot(drow, dcol);
        if (length < 1e-6)
            throw new InvalidOperationException("直線的兩個點重疊");
        double scale = ((row - row1) * drow + (column - column1) * dcol) / (length * length);
        if (scale < 0)
            scale = 0;
        else if (scale > 1)
            scale = 1;
        return GaugeHypot(row - (row1 + scale * drow), column - (column1 + scale * dcol));
    }

    static double DistanceSrManaged(Region region, double row1, double column1, double row2, double column2)
    {
        double best = double.PositiveInfinity;
        bool found = false;
        for (int run = 0; run < region.Rows.Length; run++)
        {
            for (int column = region.Columns[run]; column < region.Columns[run] + region.Lengths[run]; column++)
            {
                double dist = PointOnSegment(region.Rows[run], column, row1, column1, row2, column2);
                if (!found || dist < best || double.IsNaN(dist))
                {
                    best = dist;
                    found = true;
                }
            }
        }
        if (!found)
            throw new InvalidOperationException("區域是空的");
        return best;
    }

    static double DistanceLcManaged(EdgePoint[] contour, double row1, double column1, double row2, double column2)
    {
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("直線的兩個點重疊");
        dx /= length;
        dy /= length;
        double best = double.PositiveInfinity;
        foreach (EdgePoint point in contour)
        {
            double dist = Math.Abs((point.Column - column1) * dy - (point.Row - row1) * dx);
            if (dist < best || double.IsNaN(dist))
                best = dist;
        }
        return best;
    }

    static double Side(double originRow, double originCol, double aRow, double aCol, double bRow, double bCol)
    {
        return (aRow - originRow) * (bCol - originCol) - (aCol - originCol) * (bRow - originRow);
    }

    static bool SegmentsCross(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double left = Side(row1, column1, row2, column2, row3, column3);
        double right = Side(row1, column1, row2, column2, row4, column4);
        double start = Side(row3, column3, row4, column4, row1, column1);
        double end = Side(row3, column3, row4, column4, row2, column2);
        return left * right < 0 && start * end < 0;
    }

    static double DistanceScManaged(EdgePoint[] contour, double row1, double column1, double row2, double column2)
    {
        double best = PointOnSegment(contour[0].Row, contour[0].Column, row1, column1, row2, column2);
        for (int i = 1; i < contour.Length; i++)
        {
            double dist = PointOnSegment(contour[i].Row, contour[i].Column, row1, column1, row2, column2);
            if (dist < best || double.IsNaN(dist))
                best = dist;
        }
        for (int i = 0; i + 1 < contour.Length; i++)
        {
            if (SegmentsCross(row1, column1, row2, column2, contour[i].Row, contour[i].Column, contour[i + 1].Row, contour[i + 1].Column))
                return 0;
        }
        for (int i = 0; i + 1 < contour.Length; i++)
        {
            double first = PointOnSegment(row1, column1, contour[i].Row, contour[i].Column, contour[i + 1].Row, contour[i + 1].Column);
            double second = PointOnSegment(row2, column2, contour[i].Row, contour[i].Column, contour[i + 1].Row, contour[i + 1].Column);
            if (first < best || double.IsNaN(first))
                best = first;
            if (second < best || double.IsNaN(second))
                best = second;
        }
        return best;
    }

    static double PointGap(double row, double column, double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double length2 = drow * drow + dcol * dcol;
        double projRow = row1;
        double projCol = column1;
        if (length2 >= 1e-12)
        {
            double scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
            if (scale < 0)
            {
                projRow = row1;
                projCol = column1;
            }
            else if (scale > 1)
            {
                projRow = row2;
                projCol = column2;
            }
            else
            {
                projRow = row1 + scale * drow;
                projCol = column1 + scale * dcol;
            }
        }
        return GaugeHypot(row - projRow, column - projCol);
    }

    static double DistanceSsManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        if (SegmentsCross(row1, column1, row2, column2, row3, column3, row4, column4))
            return 0;
        double gap = PointGap(row1, column1, row3, column3, row4, column4);
        double next = PointGap(row2, column2, row3, column3, row4, column4);
        if (next < gap)
            gap = next;
        next = PointGap(row3, column3, row1, column1, row2, column2);
        if (next < gap)
            gap = next;
        next = PointGap(row4, column4, row1, column1, row2, column2);
        if (next < gap)
            gap = next;
        return gap;
    }

    static (double Row, double Column) ProjectionPlManaged(double row, double column, double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        double length2 = drow * drow + dcol * dcol;
        if (length2 < 1e-12)
            return (row1, column1);
        double scale = ((row - row1) * drow + (column - column1) * dcol) / length2;
        return (row1 + scale * drow, column1 + scale * dcol);
    }

    static double AngleLlManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double ax = column2 - column1;
        double ay = row2 - row1;
        double alen = GaugeHypot(ax, ay);
        if (alen < 1e-6)
            throw new InvalidOperationException("第一條線的兩個點重疊");
        double bx = column4 - column3;
        double by = row4 - row3;
        double blen = GaugeHypot(bx, by);
        if (blen < 1e-6)
            throw new InvalidOperationException("第二條線的兩個點重疊");
        double dot = Math.Abs((ax / alen) * (bx / blen) + (ay / alen) * (by / blen));
        if (!(dot > 0))
            dot = 0;
        else if (!(dot < 1))
            dot = 1;
        return Math.Acos(dot);
    }

    static (double Row, double Column) IntersectionLlManaged(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4)
    {
        double d1x = column2 - column1;
        double d1y = row2 - row1;
        double d2x = column4 - column3;
        double d2y = row4 - row3;
        double det = d1x * d2y - d1y * d2x;
        if (Math.Abs(det) < 1e-8)
            throw new InvalidOperationException("兩條線平行，沒有交點");
        double t = ((column3 - column1) * d2y - (row3 - row1) * d2x) / det;
        return (row1 + d1y * t, column1 + d1x * t);
    }

    static double AngleLxManaged(double row1, double column1, double row2, double column2)
    {
        double drow = row2 - row1;
        double dcol = column2 - column1;
        if (Math.Abs(drow) < 1e-12 && Math.Abs(dcol) < 1e-12)
            throw new InvalidOperationException("兩個點重合，沒有方向");
        return Math.Atan2(drow, dcol);
    }
}
