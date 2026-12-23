namespace Vizion;

public static partial class Operators
{
    /// <summary>二維灰階直方圖。</summary>
    /// <remarks>
    /// 二維灰階直方圖。原理：列是第一張的灰階，行是第二張的灰階。同一個位置出現幾次就寫進那個像素，超過 255 記成 255。兩張圖的定義域取交集。沒有定義域時整張都算。彩色先轉成亮度。兩張圖尺寸必須相同。輸出是 256×256 的灰階圖，沒有定義域。
    /// 用途：看兩張圖同一位置的灰階配對。用法：給兩張影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.histo_2dim (Image1, Image2, Histo2Dim)</code>
    /// </example>
    /// <param name="image1">第一張影像，對應輸出的列。</param>
    /// <param name="image2">第二張影像，對應輸出的行。</param>
    /// <returns>256×256 的二維直方圖。</returns>
    public static ImageBuffer Histo2Dim(ImageBuffer image1, ImageBuffer image2)
    {
        if (image1 == null)
            throw new ArgumentNullException(nameof(image1));
        if (image2 == null)
            throw new ArgumentNullException(nameof(image2));
        if (image1.Width != image2.Width || image1.Height != image2.Height)
            throw new ArgumentException("兩張影像的尺寸不同");
        byte[] gray1 = image1.GrayBytes();
        byte[] gray2 = image2.GrayBytes();
        byte[]? domain1 = FeatureDomainMask(image1);
        byte[]? domain2 = FeatureDomainMask(image2);
        var histo = new byte[256 * 256];
        if (NativeCore.TryHisto2Dim(gray1, gray2, domain1, domain2, image1.Width, image1.Height, histo))
            return ImageBuffer.Gray(256, 256, histo);
        Histo2DimManaged(gray1, gray2, domain1, domain2, histo);
        return ImageBuffer.Gray(256, 256, histo);
    }

    /// <summary>Harris 角點回應。</summary>
    /// <remarks>
    /// Harris 角點回應。原理：用 OpenCV 5 的 cornerHarris。Size 是結構張量的視窗，只能是 3、5 或 7，會先用銀行家捨入收成整數。Sobel 的孔徑固定 3，導數乘上 1/(4×Size×255)。Weight 是 Harris 的 k，不能是負的。回應是 det - Weight × trace²。輸出灰階是 round(128 + 回應/Scale)，剛好一半時收到偶數，再裁到 0 到 255。Scale 必須大於 0。128 表示沒有回應，角點比較亮，直線邊緣比較暗。平圖整張都是 128。定義域跟著原圖。彩色先轉成亮度。像素迴圈走純量，對齊 OpenCV 的 float32 中間值。
    /// 用途：把每個像素的角點強度畫成圖。用法：給影像、Size、Weight 與 Scale。
    /// </remarks>
    /// <example>
    /// <code>Vizion.corner_response (Image, ImageCorner, 3, 0.04, 0.001)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="size">平滑視窗，3、5 或 7。</param>
    /// <param name="weight">Harris 的 k，常用 0.04。</param>
    /// <param name="scale">回應除以這個數再加到 128。</param>
    /// <returns>角點回應圖。</returns>
    public static ImageBuffer CornerResponse(ImageBuffer image, double size, double weight, double scale)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int block = FeatureWhole(size, "Size");
        if (block != 3 && block != 5 && block != 7)
            throw new ArgumentException("Size 只能是 3、5 或 7");
        if (double.IsNaN(weight) || double.IsInfinity(weight) || weight < 0)
            throw new ArgumentException("Weight 不能是負的");
        if (!(scale > 0) || double.IsNaN(scale) || double.IsInfinity(scale))
            throw new ArgumentException("Scale 必須大於 0");
        byte[] gray = image.GrayBytes();
        var mapped = new byte[gray.Length];
        if (!NativeCore.TryCornerResponse(gray, image.Width, image.Height, block, weight, scale, mapped))
            CornerResponseManaged(gray, image.Width, image.Height, block, weight, scale, mapped);
        return ImageBuffer.Wrap(image.Width, image.Height, 1, mapped, image.Domain);
    }

    /// <summary>用內插讀灰階。</summary>
    /// <remarks>
    /// 用內插讀灰階。原理：Interpolation 只接受 bilinear、nearest 或 bicubic，大小寫不拘。bilinear 看周圍四個像素。bicubic 用 Keys 三次核，a 是 -0.5，邊界外的取樣點夾回影像，所以半個像素不會被拉成兩點的平均。nearest 用 floor(座標+0.5)，.5 往大的整數靠，結果是整數。bilinear 與 bicubic 的座標必須落在 0 到寬或高減 1；nearest 是捨入後的整數座標必須在影像內。超出會失敗，訊息是「座標超出影像」。Row 和 Column 長度要相同，而且不能是空的。灰階圖一個點而且呼叫端標成單一值時，結果是一個數。彩色回傳紅、綠、藍。多個點時灰階是一串數，彩色是依點排好的紅、綠、藍。只接受單通道灰階或三通道彩色。
    /// 用途：在非整數座標讀亮度或顏色。用法：給影像、列、行與內插方式。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_grayval_interpolated (Image, 10, 10.5, 'bilinear', Grayval)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row">列，可以是一個或一串。</param>
    /// <param name="column">行，可以是一個或一串。</param>
    /// <param name="interpolation">bilinear、nearest 或 bicubic。</param>
    /// <param name="scalar">為 true 時，灰階單點的結果標成單一值。</param>
    /// <returns>灰階或顏色，以及是否為單一值。</returns>
    public static (double[] Values, bool Scalar) GetGrayvalInterpolated(ImageBuffer image, IReadOnlyList<double> row, IReadOnlyList<double> column, string interpolation, bool scalar = false)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (row == null || column == null)
            throw new ArgumentNullException(nameof(row));
        if (row.Count != column.Count || row.Count == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        if (image.Channels != 1 && image.Channels != 3)
            throw new ArgumentException("只接受灰階或彩色影像");
        string mode = (interpolation ?? "").Trim().Trim('\'').ToLowerInvariant();
        int code = mode switch
        {
            "bilinear" => 0,
            "nearest" => 1,
            "bicubic" => 2,
            _ => -1,
        };
        if (code < 0)
            throw new ArgumentException("Interpolation 只能是 bilinear、nearest 或 bicubic");
        var rows = row as double[] ?? row.ToArray();
        var columns = column as double[] ?? column.ToArray();
        int need = image.Channels == 3 ? rows.Length * 3 : rows.Length;
        var values = new double[need];
        if (NativeCore.TryGetGrayvalInterpolated(image.Pixels, image.Width, image.Height, image.Channels, rows, columns, code, values, out int bad))
            return (values, scalar && image.Channels == 1 && rows.Length == 1);
        if (bad == 2)
            throw new ArgumentOutOfRangeException(nameof(row), "座標超出影像");
        GetGrayvalInterpolatedManaged(image, rows, columns, code, values);
        return (values, scalar && image.Channels == 1 && rows.Length == 1);
    }

    /// <summary>一段灰階範圍的直方圖。</summary>
    /// <remarks>
    /// 一段灰階範圍的直方圖。原理：多個物件先合併。只統計 Min 到 Max，含兩端。格子等寬，BinSize 是 (Max-Min)/NumBins。最後一格含 Max。範圍外的灰階略過，不截到邊界。NumBins 至少 1，會先用銀行家捨入收成整數。Max 必須大於 Min。空區域得到全 0。這版不和影像定義域求交，和 Python 參考相同。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：只看某一段亮度的分布。用法：給區域、影像、Min、Max 與 NumBins。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_histo_range (Regions, Image, 0, 255, 16, Histo, BinSize)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">影像。</param>
    /// <param name="minimum">範圍下限，含。</param>
    /// <param name="maximum">範圍上限，含。</param>
    /// <param name="numBins">格子數。</param>
    /// <returns>每一格的像素數，以及格子寬度。</returns>
    public static (int[] Histo, double BinSize) GrayHistoRange(IReadOnlyList<Region> regions, ImageBuffer image, double minimum, double maximum, double numBins)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        if (regions[0].Width != image.Width || regions[0].Height != image.Height)
            throw new ArgumentException("影像和區域的尺寸不同");
        if (double.IsNaN(minimum) || double.IsInfinity(minimum) || double.IsNaN(maximum) || double.IsInfinity(maximum))
            throw new ArgumentException("Min 與 Max 必須是數值");
        int bins = FeatureWhole(numBins, "NumBins");
        if (bins < 1 || maximum <= minimum)
            throw new ArgumentException("NumBins 至少 1，而且 Max 要大於 Min");
        byte[] gray = image.GrayBytes();
        byte[] mask = FeatureUnionMask(regions);
        var counts = new int[bins];
        if (!NativeCore.TryGrayHistoRange(gray, mask, minimum, maximum, bins, counts))
            GrayHistoRangeManaged(gray, mask, minimum, maximum, counts);
        return (counts, (maximum - minimum) / bins);
    }

    /// <summary>一段灰階範圍的直方圖。</summary>
    /// <remarks>
    /// 一段灰階範圍的直方圖。原理：只統計 Min 到 Max。格子等寬，BinSize 是 (Max-Min)/NumBins。範圍外的灰階略過。空區域得到全 0。彩色先轉成亮度。
    /// 用途：只看某一段亮度的分布。用法：給區域、影像、Min、Max 與 NumBins。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_histo_range (Region, Image, 0, 255, 16, Histo, BinSize)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <param name="minimum">範圍下限，含。</param>
    /// <param name="maximum">範圍上限，含。</param>
    /// <param name="numBins">格子數。</param>
    /// <returns>每一格的像素數，以及格子寬度。</returns>
    public static (int[] Histo, double BinSize) GrayHistoRange(Region region, ImageBuffer image, double minimum, double maximum, double numBins) =>
        GrayHistoRange(new[] { region }, image, minimum, maximum, numBins);

    /// <summary>用灰階加權的等效橢圓。</summary>
    /// <remarks>
    /// 用灰階加權的等效橢圓。原理：多個物件先合併，區域外的像素權重是 0。權重是灰階本身。二階中心矩 mu20 沿行、mu02 沿列、mu11 是交叉項。長軸半徑 Ra 與短軸半徑 Rb 來自等效橢圓，不是邊界擬合。Phi 是長軸角度，弳度，0 沿著行往右，正角度在畫面上順時針，範圍大約是 -π/2 到 π/2。總灰階小於或等於 0 時，Ra、Rb、Phi 都是 0。單一亮點的兩個半徑都是 0，角度是 0。這版不和影像定義域求交。彩色先轉成亮度。影像和區域尺寸必須相同。結果是長度 1 的陣列，和 Python 的 tuple 輸出相同。
    /// 用途：看區域裡亮的部分朝哪個方向拉長。用法：給區域與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.elliptic_axis_gray (Regions, Image, Ra, Rb, Phi)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">影像。</param>
    /// <returns>長軸半徑、短軸半徑與角度。</returns>
    public static (double[] Ra, double[] Rb, double[] Phi) EllipticAxisGray(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        if (regions[0].Width != image.Width || regions[0].Height != image.Height)
            throw new ArgumentException("影像和區域的尺寸不同");
        byte[] gray = image.GrayBytes();
        byte[] mask = FeatureUnionMask(regions);
        if (!NativeCore.TryEllipticAxisGray(gray, mask, image.Width, image.Height, out double ra, out double rb, out double phi))
            EllipticAxisGrayManaged(gray, mask, image.Width, image.Height, out ra, out rb, out phi);
        return (new[] { ra }, new[] { rb }, new[] { phi });
    }

    /// <summary>用灰階加權的等效橢圓。</summary>
    /// <remarks>
    /// 用灰階加權的等效橢圓。原理：亮的像素權重比較大。總灰階為 0 時三個輸出都是 0。彩色先轉成亮度。
    /// 用途：看區域裡亮的部分朝哪個方向拉長。用法：給區域與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.elliptic_axis_gray (Region, Image, Ra, Rb, Phi)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <returns>長軸半徑、短軸半徑與角度。</returns>
    public static (double[] Ra, double[] Rb, double[] Phi) EllipticAxisGray(Region region, ImageBuffer image) =>
        EllipticAxisGray(new[] { region }, image);

    /// <summary>灰階出現幾次。</summary>
    /// <remarks>
    /// 灰階出現幾次。原理：多個物件先合併。Quantization 是幾階灰階合成一格，要在 1 到 256，會先用銀行家捨入收成整數。格數是 ceil(256/Quantization)。索引是灰階整除 Quantization。Quantization 為 1 時有 256 格，索引就是灰階。2 的時候 0 和 1 算同一格。空區域得到全 0。這版不和影像定義域求交。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：數每個灰階或每一段灰階出現幾次。用法：給區域、影像與 Quantization。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_histo_abs (Regions, Image, 1, AbsoluteHisto)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">影像。</param>
    /// <param name="quantization">幾階灰階合成一格。</param>
    /// <returns>每一格的像素數。</returns>
    public static int[] GrayHistoAbs(IReadOnlyList<Region> regions, ImageBuffer image, double quantization)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        if (regions[0].Width != image.Width || regions[0].Height != image.Height)
            throw new ArgumentException("影像和區域的尺寸不同");
        int step = FeatureWhole(quantization, "Quantization");
        if (step < 1 || step > 256)
            throw new ArgumentException("Quantization 要在 1 到 256");
        int bins = (256 + step - 1) / step;
        byte[] gray = image.GrayBytes();
        byte[] mask = FeatureUnionMask(regions);
        var counts = new int[bins];
        if (!NativeCore.TryGrayHistoAbs(gray, mask, step, counts))
            GrayHistoAbsManaged(gray, mask, step, counts);
        return counts;
    }

    /// <summary>灰階出現幾次。</summary>
    /// <remarks>
    /// 灰階出現幾次。原理：Quantization 1 時有 256 格。多個物件合併。彩色先轉成亮度。
    /// 用途：數每個灰階出現幾次。用法：給區域、影像與 Quantization。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_histo_abs (Region, Image, 1, AbsoluteHisto)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <param name="quantization">幾階灰階合成一格。</param>
    /// <returns>每一格的像素數。</returns>
    public static int[] GrayHistoAbs(Region region, ImageBuffer image, double quantization) =>
        GrayHistoAbs(new[] { region }, image, quantization);

    /// <summary>依灰階留下物件。</summary>
    /// <remarks>
    /// 依灰階留下物件。原理：每個物件分開算。Features 只接受 mean、deviation、min 或 max，大小寫不拘，可以是一個或一串。deviation 是母體標準差。空物件的四個特徵都是 0。Operation 只接受 and 或 or。Min 與 Max 的個數要是 1，或和 Features 一樣多；只有一個時會套到每個特徵。範圍含兩端。這版不和影像定義域求交。彩色先轉成亮度。影像和區域尺寸必須相同。沒有物件符合時得到空集合。
    /// 用途：留下平均、標準差或灰階範圍符合條件的物件。用法：給區域、影像、特徵、and 或 or、下限與上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_gray (Regions, Image, SelectedRegions, 'mean', 'and', 80, 180)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">影像。</param>
    /// <param name="features">mean、deviation、min 或 max。</param>
    /// <param name="operation">and 或 or。</param>
    /// <param name="minimum">下限，含。</param>
    /// <param name="maximum">上限，含。</param>
    /// <returns>留下的物件。</returns>
    public static Region[] SelectGray(IReadOnlyList<Region> regions, ImageBuffer image, string[] features, string operation, double[] minimum, double[] maximum)
    {
        if (regions == null || features == null || minimum == null || maximum == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (features.Length == 0)
            throw new ArgumentException("Features 不能是空的");
        var names = new string[features.Length];
        for (int i = 0; i < features.Length; i++)
        {
            names[i] = (features[i] ?? "").Trim().Trim('\'').ToLowerInvariant();
            if (names[i] is not ("mean" or "deviation" or "min" or "max"))
                throw new ArgumentException("Features 只能是 mean、deviation、min 或 max");
        }
        string mode = (operation ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (mode != "and" && mode != "or")
            throw new ArgumentException("Operation 只能是 and 或 or");
        double[] lows = minimum;
        double[] highs = maximum;
        if (lows.Length == 1 && names.Length > 1)
            lows = Enumerable.Repeat(lows[0], names.Length).ToArray();
        if (highs.Length == 1 && names.Length > 1)
            highs = Enumerable.Repeat(highs[0], names.Length).ToArray();
        if (lows.Length != names.Length || highs.Length != names.Length)
            throw new ArgumentException("Min、Max 的個數要和 Features 相同");
        byte[] gray = image.GrayBytes();
        var kept = new List<Region>();
        for (int index = 0; index < regions.Count; index++)
        {
            Region region = regions[index] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Width != image.Width || region.Height != image.Height)
                throw new ArgumentException("影像和區域的尺寸不同");
            bool match = mode == "and";
            for (int feature = 0; feature < names.Length; feature++)
            {
                int code = names[feature] switch
                {
                    "min" => 0,
                    "max" => 1,
                    "mean" => 2,
                    _ => 3,
                };
                double value;
                if (!NativeCore.TryGrayFeatures(gray, region, code, out value))
                    value = GrayFeatureManaged(gray, region, code);
                bool inside = lows[feature] <= value && value <= highs[feature];
                if (mode == "and")
                    match &= inside;
                else
                    match |= inside;
            }
            if (match)
                kept.Add(region);
        }
        return kept.ToArray();
    }

    /// <summary>依灰階留下物件。</summary>
    /// <remarks>
    /// 依灰階留下物件。原理：Features 只接受 mean、deviation、min 或 max。空物件的特徵是 0。Operation 是 and 或 or。
    /// 用途：留下灰階符合條件的物件。用法：給區域、影像、特徵、運算與範圍。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_gray (Region, Image, SelectedRegions, 'mean', 'and', 80, 180)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <param name="features">特徵名稱。</param>
    /// <param name="operation">and 或 or。</param>
    /// <param name="minimum">下限。</param>
    /// <param name="maximum">上限。</param>
    /// <returns>留下的物件。</returns>
    public static Region[] SelectGray(Region region, ImageBuffer image, string[] features, string operation, double[] minimum, double[] maximum) =>
        SelectGray(new[] { region }, image, features, operation, minimum, maximum);

    /// <summary>區域的最大直徑。</summary>
    /// <remarks>
    /// 區域的最大直徑。原理：每個物件分開算。先取外輪廓，CHAIN_APPROX_SIMPLE。多條外輪廓時留 contourArea 最大的那條；面積相同時留 OpenCV 5 清單裡較前面的，也就是掃描較後遇到的。再取凸包，在凸包上找最遠的兩個點。距離相同時留凸包順序裡較早的起點，以及該起點之後第一個達到這個距離的點。輸出是 Row1、Column1、Row2、Column2、Diameter。單像素的兩個端點相同，直徑是 0。兩點與共線區域的直徑是兩端距離。空物件五個輸出都是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：量一個區域最遠的兩個點。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.diameter_region (Regions, Row1, Column1, Row2, Column2, Diameter)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的兩個端點與直徑。</returns>
    public static (double[] Row1, double[] Column1, double[] Row2, double[] Column2, double[] Diameter) DiameterRegion(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var row1 = new double[regions.Count];
        var column1 = new double[regions.Count];
        var row2 = new double[regions.Count];
        var column2 = new double[regions.Count];
        var diameter = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (!NativeCore.TryDiameterRegion(region, out row1[i], out column1[i], out row2[i], out column2[i], out diameter[i]))
                DiameterRegionManaged(region, out row1[i], out column1[i], out row2[i], out column2[i], out diameter[i]);
        }
        return (row1, column1, row2, column2, diameter);
    }

    /// <summary>區域的最大直徑。</summary>
    /// <remarks>
    /// 區域的最大直徑。原理：在凸包上找最遠的兩個點。空物件的直徑是 0。
    /// 用途：量一個區域最遠的兩個點。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.diameter_region (Region, Row1, Column1, Row2, Column2, Diameter)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>兩個端點與直徑。</returns>
    public static (double[] Row1, double[] Column1, double[] Row2, double[] Column2, double[] Diameter) DiameterRegion(Region region) =>
        DiameterRegion(new[] { region });

    /// <summary>等效橢圓的兩軸。</summary>
    /// <remarks>
    /// 等效橢圓的兩軸。原理：每個物件用像素的二階中心矩，不是邊界擬合。Ra、Rb 是等效橢圓的半徑。Phi 是長軸角度，弳度，0 沿著行往右，正角度在畫面上順時針。橫條是 0，直條是 1.5708。單像素與空物件的 Ra、Rb、Phi 都是 0，但仍佔一個位置。圓形的兩個半徑接近，角度在矩接近 0 時是 0。沒有物件時得到空陣列。
    /// 用途：讀每個物件的等效橢圓。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.elliptic_axis (Regions, Ra, Rb, Phi)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的長軸、短軸與角度。</returns>
    public static (double[] Ra, double[] Rb, double[] Phi) EllipticAxis(IReadOnlyList<Region> regions)
    {
        double[] packed = RegionFeatures(regions, new[] { "ra", "rb", "phi" });
        int count = regions.Count;
        var ra = new double[count];
        var rb = new double[count];
        var phi = new double[count];
        for (int i = 0; i < count; i++)
        {
            ra[i] = packed[i];
            rb[i] = packed[count + i];
            phi[i] = packed[count * 2 + i];
        }
        return (ra, rb, phi);
    }

    /// <summary>等效橢圓的兩軸。</summary>
    /// <remarks>
    /// 等效橢圓的兩軸。原理：用區域像素的二次矩。橫條是 0，直條是 1.5708。
    /// 用途：讀一個物件的等效橢圓。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.elliptic_axis (Region, Ra, Rb, Phi)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>長軸、短軸與角度。</returns>
    public static (double[] Ra, double[] Rb, double[] Phi) EllipticAxis(Region region) =>
        EllipticAxis(new[] { region });

    /// <summary>區域的方向。</summary>
    /// <remarks>
    /// 區域的方向。原理：和 elliptic_axis 的 Phi 相同，用像素的二階中心矩。0 沿著行往右，正角度在畫面上順時針。橫條是 0，直條是 1.5708。單像素、圓形在矩接近 0 時，以及空物件，角度都是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：讀每個物件的主方向。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.orientation_region (Regions, Phi)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的方向。</returns>
    public static double[] OrientationRegion(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "orientation" });

    /// <summary>區域的方向。</summary>
    /// <remarks>
    /// 區域的方向。原理：和 elliptic_axis 的 Phi 相同。橫條是 0，直條是 1.5708。
    /// 用途：讀一個物件的主方向。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.orientation_region (Region, Phi)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>方向。</returns>
    public static double[] OrientationRegion(Region region) =>
        OrientationRegion(new[] { region });
}
