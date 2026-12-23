namespace Vizion;

public static partial class Operators
{
    /// <summary>Förstner 角點。</summary>
    /// <remarks>
    /// Förstner 角點。原理：用高斯導數做結構張量，強度是行列式除以跡，圓度是 4 倍行列式除以跡的平方。3×3 非極大抑制保留不比鄰居小的點。圓度至少 0.5，強度至少是最大強度乘 Threshold，而且強度要大於 0。整數峰再用周圍高斯導數解加權最小二乘，位移超過 1 像素就留在整數位置。角點依強度由強到弱。平坦或沒有角時得到空結果。有定義域時只看定義域裡面。彩色先轉成亮度。Sigma 必須大於 0，Threshold 要在 0 到 1。
    /// 用途：找出影像裡圓度夠高的角點。用法：給影像、Sigma 與 Threshold。
    /// </remarks>
    /// <example>
    /// <code>Vizion.points_foerstner (Image, 1.5, 0.05, Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑尺度。</param>
    /// <param name="threshold">相對最大強度，0 到 1。</param>
    /// <returns>角點的列與行。</returns>
    public static (double[] Rows, double[] Columns) PointsFoerstner(ImageBuffer image, double sigma, double threshold)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!(sigma > 0) || double.IsNaN(sigma))
            throw new ArgumentException("Sigma 必須大於 0");
        if (threshold < 0 || threshold > 1 || double.IsNaN(threshold))
            throw new ArgumentException("Threshold 要在 0 到 1");
        byte[] gray = image.GrayBytes();
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TryPointsFoerstner(gray, domain, image.Width, image.Height, sigma, threshold, out double[] rows, out double[] columns))
            return (rows, columns);
        PointsFoerstnerManaged(gray, domain, image.Width, image.Height, sigma, threshold, out rows, out columns);
        return (rows, columns);
    }

    /// <summary>FAST 角點。</summary>
    /// <remarks>
    /// FAST 角點。原理：看半徑 3 的圓周，連續 9 點都比中心亮或暗過 MinGray 才算角。分數是還能成立的最大對比。NonMax 為 true 時只留不比八鄰域弱的點。整數位置再用 Sigma 1 的高斯導數加權最小二乘修進像素。沒有角點時得到空結果。影像小於 7×7 時沒有角。有定義域時只看定義域裡面。彩色先轉成亮度。MinGray 要在 1 到 255，會先依銀行家捨入取整。NonMax 只能是 true 或 false。
    /// 用途：找出方塊這類直角。用法：給影像、MinGray 與 NonMax。
    /// </remarks>
    /// <example>
    /// <code>Vizion.points_lepetit (Image, 30, 'true', Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="minGray">圓周上至少要差這麼多。</param>
    /// <param name="nonMax">true 會抑制旁邊較弱的點。</param>
    /// <returns>角點的列與行。</returns>
    public static (double[] Rows, double[] Columns) PointsLepetit(ImageBuffer image, double minGray, string nonMax)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int difference = FeatureWhole(minGray, "MinGray");
        if (difference < 1 || difference > 255)
            throw new ArgumentException("MinGray 要在 1 到 255");
        string keep = FeatureToken(nonMax);
        if (keep is not ("true" or "false"))
            throw new ArgumentException("NonMax 只能是 true 或 false");
        byte[] gray = image.GrayBytes();
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TryPointsLepetit(gray, domain, image.Width, image.Height, difference, keep == "true", out double[] rows, out double[] columns))
            return (rows, columns);
        PointsLepetitManaged(gray, domain, image.Width, image.Height, difference, keep == "true", out rows, out columns);
        return (rows, columns);
    }

    /// <summary>次像素局部極大。</summary>
    /// <remarks>
    /// 次像素局部極大。原理：facet 在原圖上找比 3×3 腐蝕更亮、又不比膨脹更暗、而且至少 Threshold 的點，再用 3×3 二次曲面，位移最多 1 像素。二次項不合格時留在整數位置。gauss 先用可分離高斯導數平滑，再在整數峰上解牛頓步，位移最多半個像素。邊界一圈不找。平坦高台不會留下。沒有峰值時得到空結果。極大依亮度由高到低。有定義域時只看定義域裡面。彩色先轉成亮度。Filter 只能是 facet 或 gauss。gauss 的 Sigma 必須大於 0。
    /// 用途：找出亮點的次像素位置。用法：給影像、Filter、Sigma 與 Threshold。
    /// </remarks>
    /// <example>
    /// <code>Vizion.local_max_sub_pix (Image, 'facet', 1, 20, Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="filter">facet 用 3×3，gauss 用高斯導數。</param>
    /// <param name="sigma">gauss 的平滑尺度。</param>
    /// <param name="threshold">峰值至少要這個灰階。</param>
    /// <returns>次像素列與行。</returns>
    public static (double[] Rows, double[] Columns) LocalMaxSubPix(ImageBuffer image, string filter, double sigma, double threshold) =>
        LocalExtremaSubPix(image, filter, sigma, threshold, true);

    /// <summary>次像素局部極小。</summary>
    /// <remarks>
    /// 次像素局部極小。原理：和 local_max_sub_pix 同一套，只是改找谷底。facet 要求谷底不高過 MaxGray，而且比 3×3 膨脹更暗。gauss 用高斯導數的牛頓步。極小依亮度由低到高。平坦低地不會留下。沒有谷底時得到空結果。有定義域時只看定義域裡面。彩色先轉成亮度。Filter 只能是 facet 或 gauss。gauss 的 Sigma 必須大於 0。
    /// 用途：找出暗點的次像素位置。用法：給影像、Filter、Sigma 與 MaxGray。
    /// </remarks>
    /// <example>
    /// <code>Vizion.local_min_sub_pix (Image, 'facet', 1, 40, Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="filter">facet 用 3×3，gauss 用高斯導數。</param>
    /// <param name="sigma">gauss 的平滑尺度。</param>
    /// <param name="maxGray">谷底不能高過這個灰階。</param>
    /// <returns>次像素列與行。</returns>
    public static (double[] Rows, double[] Columns) LocalMinSubPix(ImageBuffer image, string filter, double sigma, double maxGray) =>
        LocalExtremaSubPix(image, filter, sigma, maxGray, false);

    static (double[] Rows, double[] Columns) LocalExtremaSubPix(ImageBuffer image, string filter, double sigma, double limit, bool maxima)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        string kind = FeatureToken(filter);
        if (kind is not ("facet" or "gauss"))
            throw new ArgumentException("Filter 只能是 facet 或 gauss");
        if (double.IsNaN(sigma) || double.IsNaN(limit))
            throw new ArgumentException(maxima ? "Threshold 不是數值" : "MaxGray 不是數值");
        if (kind == "gauss" && !(sigma > 0))
            throw new ArgumentException("Sigma 必須大於 0");
        byte[] gray = image.GrayBytes();
        byte[]? domain = FeatureDomainMask(image);
        int mode = kind == "gauss" ? 1 : 0;
        if (NativeCore.TryLocalExtremaSubPix(gray, domain, image.Width, image.Height, mode, sigma, limit, maxima, out double[] rows, out double[] columns))
            return (rows, columns);
        LocalExtremaSubPixManaged(gray, domain, image.Width, image.Height, mode, sigma, limit, maxima, out rows, out columns);
        return (rows, columns);
    }

    /// <summary>次像素鞍點。</summary>
    /// <remarks>
    /// 次像素鞍點。原理：Sigma 大於 0 時先高斯平滑，0 表示不平滑。內部像素若上下二階差分與左右二階差分異號，就當候選。再用 3×3 二次曲面，兩個二次項必須異號，曲率乘積的絕對值至少 Threshold，位移不超過半個像素。不合格的候選丟掉。結果依曲率乘積由強到弱。平坦斜坡不會留下。影像小於 3×3 或沒有鞍點時得到空結果。有定義域時只看定義域裡面。彩色先轉成亮度。Sigma 與 Threshold 都不能是負的。
    /// 用途：找出一個方向上彎、另一個方向下彎的點。用法：給影像、Sigma 與 Threshold。
    /// </remarks>
    /// <example>
    /// <code>Vizion.saddle_points_sub_pix (Image, 0, 0.2, Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑尺度，0 表示不平滑。</param>
    /// <param name="threshold">曲率乘積至少要這麼大。</param>
    /// <returns>鞍點的列與行。</returns>
    public static (double[] Rows, double[] Columns) SaddlePointsSubPix(ImageBuffer image, double sigma, double threshold)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (sigma < 0 || double.IsNaN(sigma))
            throw new ArgumentException("Sigma 不能是負的");
        if (threshold < 0 || double.IsNaN(threshold))
            throw new ArgumentException("Threshold 不能是負的");
        byte[] gray = image.GrayBytes();
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TrySaddlePointsSubPix(gray, domain, image.Width, image.Height, sigma, threshold, out double[] rows, out double[] columns))
            return (rows, columns);
        SaddlePointsSubPixManaged(gray, domain, image.Width, image.Height, sigma, threshold, out rows, out columns);
        return (rows, columns);
    }

    /// <summary>一個物件的灰階共生矩陣特徵。</summary>
    /// <remarks>
    /// 灰階共生矩陣。原理：灰階先量化成 LdGray 級。0 度看同一列的下一行，45 度看右下，90 度看下一列，135 度看左下。只累加這個方向，矩陣不做對稱化。能量是機率平方和，對比是級差平方的期望，均質是 1 除以 1 加級差絕對值的期望。某一側標準差小於 1e-12 時相關是 0。空區域或沒有配對時四個值都是 0。灰階完全一樣時相關是 0。彩色先轉成亮度。影像和區域尺寸必須相同。LdGray 要在 2 到 32。Direction 只能是 0、45、90 或 135。
    /// 用途：看一個物件的紋理。用法：給區域、影像、LdGray 與 Direction。
    /// </remarks>
    /// <example>
    /// <code>Vizion.cooc_feature_image (Region, Image, 8, '0', Energy, Correlation, Homogeneity, Contrast)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階影像。</param>
    /// <param name="ldGray">灰階要量化成幾級，2 到 32。</param>
    /// <param name="direction">0、45、90 或 135 度。</param>
    /// <returns>能量、相關、均質與對比。</returns>
    public static (double[] Energy, double[] Correlation, double[] Homogeneity, double[] Contrast) CoocFeatureImage(Region region, ImageBuffer image, double ldGray, string direction) =>
        CoocFeatureImage(new[] { region }, image, ldGray, direction);

    /// <summary>每個物件的灰階共生矩陣特徵。</summary>
    /// <remarks>
    /// 灰階共生矩陣。原理：每個物件各自量化、各自依方向累加配對，再算能量、相關、均質與對比。矩陣不做對稱化。空物件四個值都是 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看每個物件的紋理。用法：給物件集合、影像、LdGray 與 Direction。
    /// </remarks>
    /// <example>
    /// <code>Vizion.cooc_feature_image (Regions, Image, 8, '0', Energy, Correlation, Homogeneity, Contrast)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階影像。</param>
    /// <param name="ldGray">灰階要量化成幾級，2 到 32。</param>
    /// <param name="direction">0、45、90 或 135 度。</param>
    /// <returns>每個物件一組能量、相關、均質與對比。</returns>
    public static (double[] Energy, double[] Correlation, double[] Homogeneity, double[] Contrast) CoocFeatureImage(IReadOnlyList<Region> regions, ImageBuffer image, double ldGray, string direction)
    {
        FeatureObjectsSameSize(regions, image);
        int bins = FeatureWhole(ldGray, "LdGray");
        if (bins < 2 || bins > 32)
            throw new ArgumentException("LdGray 要在 2 到 32");
        string angle = FeatureToken(direction);
        (int drow, int dcol) = angle switch
        {
            "0" => (0, 1),
            "45" => (1, 1),
            "90" => (1, 0),
            "135" => (1, -1),
            _ => throw new ArgumentException("Direction 只能是 0、45、90 或 135"),
        };
        byte[] gray = image.GrayBytes();
        var energy = new double[regions.Count];
        var correlation = new double[regions.Count];
        var homogeneity = new double[regions.Count];
        var contrast = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = FeatureMask(regions[i]);
            if (NativeCore.TryCoocFeatureImage(gray, mask, image.Width, image.Height, bins, drow, dcol, out energy[i], out correlation[i], out homogeneity[i], out contrast[i]))
                continue;
            CoocFeatureImageManaged(gray, mask, image.Width, image.Height, bins, drow, dcol, out energy[i], out correlation[i], out homogeneity[i], out contrast[i]);
        }
        return (energy, correlation, homogeneity, contrast);
    }

    /// <summary>一個物件的灰階熵。</summary>
    /// <remarks>
    /// 灰階熵。原理：只統計區域裡的像素，直方圖只累加出現過的灰階。先算以 2 為底的熵，Base 為 e 時再乘 ln(2)。空區域是 0。灰階完全一樣時是 0。兩種灰階各一半、底數 2 時是 1。彩色先轉成亮度。影像和區域尺寸必須相同。Base 只能是 2 或 e。
    /// 用途：看一個物件的灰階雜亂程度。用法：給區域、影像與 Base。
    /// </remarks>
    /// <example>
    /// <code>Vizion.entropy_gray (Region, Image, '2', Entropy)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階影像。</param>
    /// <param name="basis">2 是 bit，e 是自然對數。</param>
    /// <returns>熵。</returns>
    public static double[] EntropyGray(Region region, ImageBuffer image, string basis) =>
        EntropyGray(new[] { region }, image, basis);

    /// <summary>每個物件的灰階熵。</summary>
    /// <remarks>
    /// 灰階熵。原理：每個物件各自統計非零直方圖格子。空物件是 0。彩色先轉成亮度。影像和區域尺寸必須相同。Base 只能是 2 或 e。
    /// 用途：看每個物件的灰階雜亂程度。用法：給物件集合、影像與 Base。
    /// </remarks>
    /// <example>
    /// <code>Vizion.entropy_gray (Regions, Image, Entropy)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階影像。</param>
    /// <param name="basis">2 是 bit，e 是自然對數。</param>
    /// <returns>每個物件一個熵。</returns>
    public static double[] EntropyGray(IReadOnlyList<Region> regions, ImageBuffer image, string basis)
    {
        FeatureObjectsSameSize(regions, image);
        string kind = FeatureToken(basis);
        if (kind is not ("2" or "e"))
            throw new ArgumentException("Base 只能是 2 或 e");
        byte[] gray = image.GrayBytes();
        var values = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = FeatureMask(regions[i]);
            if (NativeCore.TryEntropyGray(gray, mask, kind == "e", out values[i]))
                continue;
            EntropyGrayManaged(gray, mask, kind == "e", out values[i]);
        }
        return values;
    }

    /// <summary>一個物件的灰階平面。</summary>
    /// <remarks>
    /// 灰階平面。原理：重心是區域的面積中心，不是亮度中心。把列、行減去重心後，用最小二乘配 Mean + Alpha×(列-MRow) + Beta×(行-MCol)。空區域五個值都是 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看一個物件的灰階斜坡。用法：給區域與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_gray_plane (Region, Image, MRow, MCol, Alpha, Beta, Mean)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階影像。</param>
    /// <returns>重心列、重心行、列斜率、行斜率與平均灰階。</returns>
    public static (double[] MRow, double[] MCol, double[] Alpha, double[] Beta, double[] Mean) MomentsGrayPlane(Region region, ImageBuffer image) =>
        MomentsGrayPlane(new[] { region }, image);

    /// <summary>每個物件的灰階平面。</summary>
    /// <remarks>
    /// 灰階平面。原理：每個物件各自用面積中心當原點配平面。空物件五個值都是 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看每個物件的灰階斜坡。用法：給物件集合與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_gray_plane (Regions, Image, MRow, MCol, Alpha, Beta, Mean)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階影像。</param>
    /// <returns>每個物件一組重心、斜率與平均灰階。</returns>
    public static (double[] MRow, double[] MCol, double[] Alpha, double[] Beta, double[] Mean) MomentsGrayPlane(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        FeatureObjectsSameSize(regions, image);
        byte[] gray = image.GrayBytes();
        var mrow = new double[regions.Count];
        var mcol = new double[regions.Count];
        var alpha = new double[regions.Count];
        var beta = new double[regions.Count];
        var mean = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            GrayPlaneFit fit = FitGrayPlane(gray, regions[i], image.Width, image.Height);
            mrow[i] = fit.MRow;
            mcol[i] = fit.MCol;
            alpha[i] = fit.Alpha;
            beta[i] = fit.Beta;
            mean[i] = fit.Mean;
        }
        return (mrow, mcol, alpha, beta, mean);
    }

    /// <summary>一個物件離開灰階平面的距離。</summary>
    /// <remarks>
    /// 平面偏差。原理：平面和 moments_gray_plane 一樣，偏差是殘差的均方根。完全是斜坡或平面時接近 0。空區域是 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看一個物件的灰階離平面多遠。用法：給區域與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.plane_deviation (Region, Image, Deviation)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階影像。</param>
    /// <returns>均方根誤差。</returns>
    public static double[] PlaneDeviation(Region region, ImageBuffer image) =>
        PlaneDeviation(new[] { region }, image);

    /// <summary>每個物件離開灰階平面的距離。</summary>
    /// <remarks>
    /// 平面偏差。原理：每個物件各自配平面，再回傳殘差均方根。空物件是 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看每個物件的灰階離平面多遠。用法：給物件集合與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.plane_deviation (Regions, Image, Deviation)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階影像。</param>
    /// <returns>每個物件一個偏差。</returns>
    public static double[] PlaneDeviation(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        FeatureObjectsSameSize(regions, image);
        byte[] gray = image.GrayBytes();
        var values = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
            values[i] = FitGrayPlane(gray, regions[i], image.Width, image.Height).Deviation;
        return values;
    }

    /// <summary>一個物件的灰階加權面積和重心。</summary>
    /// <remarks>
    /// 灰階重心。原理：Area 是區域裡的灰階加總，不是像素數。列與行是灰階加權平均。灰階總和不大於 0 時，列和行回 0。空區域的面積是 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看一個物件的亮度重心。用法：給區域與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.area_center_gray (Region, Image, Area, Row, Column)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階影像。</param>
    /// <returns>灰階總和、亮度重心列與行。</returns>
    public static (double[] Area, double[] Row, double[] Column) AreaCenterGray(Region region, ImageBuffer image) =>
        AreaCenterGray(new[] { region }, image);

    /// <summary>每個物件的灰階加權面積和重心。</summary>
    /// <remarks>
    /// 灰階重心。原理：每個物件各自加總灰階並求加權重心。總和不大於 0 時列和行回 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看每個物件的亮度重心。用法：給物件集合與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.area_center_gray (Regions, Image, Area, Row, Column)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階影像。</param>
    /// <returns>每個物件一組灰階總和與亮度重心。</returns>
    public static (double[] Area, double[] Row, double[] Column) AreaCenterGray(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        FeatureObjectsSameSize(regions, image);
        byte[] gray = image.GrayBytes();
        var area = new double[regions.Count];
        var row = new double[regions.Count];
        var column = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = FeatureMask(regions[i]);
            if (NativeCore.TryAreaCenterGray(gray, mask, image.Width, image.Height, out area[i], out row[i], out column[i]))
                continue;
            AreaCenterGrayManaged(gray, mask, image.Width, image.Height, out area[i], out row[i], out column[i]);
        }
        return (area, row, column);
    }

    readonly struct GrayPlaneFit
    {
        public GrayPlaneFit(double mRow, double mCol, double alpha, double beta, double mean, double deviation)
        {
            MRow = mRow;
            MCol = mCol;
            Alpha = alpha;
            Beta = beta;
            Mean = mean;
            Deviation = deviation;
        }

        public double MRow { get; }
        public double MCol { get; }
        public double Alpha { get; }
        public double Beta { get; }
        public double Mean { get; }
        public double Deviation { get; }
    }

    static GrayPlaneFit FitGrayPlane(byte[] gray, Region region, int width, int height)
    {
        byte[] mask = FeatureMask(region);
        if (NativeCore.TryGrayPlane(gray, mask, width, height, out double mrow, out double mcol, out double alpha, out double beta, out double mean, out double deviation))
            return new GrayPlaneFit(mrow, mcol, alpha, beta, mean, deviation);
        GrayPlaneManaged(gray, mask, width, height, out mrow, out mcol, out alpha, out beta, out mean, out deviation);
        return new GrayPlaneFit(mrow, mcol, alpha, beta, mean, deviation);
    }

    static void FeatureObjectsSameSize(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        for (int i = 0; i < regions.Count; i++)
        {
            if (regions[i].Width != image.Width || regions[i].Height != image.Height)
                throw new ArgumentException("影像和區域的尺寸不同");
        }
    }

    static int FeatureWhole(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException(name + " 不是數值");
        return FeatureBankers(value);
    }
}
