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

    /// <summary>區域圓度。</summary>
    /// <remarks>
    /// 區域圓度。原理：4π 乘面積除以周長平方，最大是 1。和 region_features 的 circularity 相同。周長取 OpenCV 5 清單第一條外框，用 16 段 float32 開方累加。空物件與單像素的圓度是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：看每個物件有多接近圓。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.circularity (Regions, Circularity)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的圓度。</returns>
    public static double[] Circularity(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "circularity" });

    /// <summary>區域圓度。</summary>
    /// <remarks>
    /// 區域圓度。原理：4π 乘面積除以周長平方，最大是 1。空物件與單像素是 0。
    /// 用途：看一個物件有多接近圓。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.circularity (Region, Circularity)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>圓度。</returns>
    public static double[] Circularity(Region region) =>
        Circularity(new[] { region });

    /// <summary>區域緊實度。</summary>
    /// <remarks>
    /// 區域緊實度。原理：周長平方除以 4π 乘面積，和 region_features 的 compactness 相同。圓接近 1，細長或鋸齒會變大。空物件與面積是 0 的物件得到 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：看每個物件的邊界相對面積有多長。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.compactness (Regions, Compactness)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的緊實度。</returns>
    public static double[] Compactness(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "compactness" });

    /// <summary>區域緊實度。</summary>
    /// <remarks>
    /// 區域緊實度。原理：周長平方除以 4π 乘面積。空物件是 0。
    /// 用途：看一個物件的邊界相對面積有多長。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.compactness (Region, Compactness)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>緊實度。</returns>
    public static double[] Compactness(Region region) =>
        Compactness(new[] { region });

    /// <summary>區域凸度。</summary>
    /// <remarks>
    /// 區域凸度。原理：面積除以凸包面積，和 region_features 的 convexity 相同。沒有凹角時接近 1。凸包面積是 0 時，例如空物件、單像素與共線點，凸度是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：看每個物件離凸包有多遠。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.convexity (Regions, Convexity)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的凸度。</returns>
    public static double[] Convexity(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "convexity" });

    /// <summary>區域凸度。</summary>
    /// <remarks>
    /// 區域凸度。原理：面積除以凸包面積。空物件與共線點是 0。
    /// 用途：看一個物件離凸包有多遠。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.convexity (Region, Convexity)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>凸度。</returns>
    public static double[] Convexity(Region region) =>
        Convexity(new[] { region });

    /// <summary>區域周長。</summary>
    /// <remarks>
    /// 區域周長。原理：外輪廓長度，和 region_features 的 contlength 相同。輪廓取 OpenCV 5 清單第一條外框，也就是掃描最後遇到的那條，並用 16 段 float32 開方累加。空物件與單像素的周長是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：量每個物件的外框長度。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.contlength (Regions, ContLength)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的周長。</returns>
    public static double[] Contlength(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "contlength" });

    /// <summary>區域周長。</summary>
    /// <remarks>
    /// 區域周長。原理：外輪廓長度。空物件與單像素是 0。
    /// 用途：量一個物件的外框長度。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.contlength (Region, ContLength)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>周長。</returns>
    public static double[] Contlength(Region region) =>
        Contlength(new[] { region });

    /// <summary>區域矩形度。</summary>
    /// <remarks>
    /// 區域矩形度。原理：面積除以最小外接矩形的面積，和 region_features 的 rectangularity 相同。外接矩形來自同一條外輪廓。輪廓少於三點或矩形面積是 0 時，矩形度是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：看每個物件有多接近矩形。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.rectangularity (Regions, Rectangularity)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的矩形度。</returns>
    public static double[] Rectangularity(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "rectangularity" });

    /// <summary>區域矩形度。</summary>
    /// <remarks>
    /// 區域矩形度。原理：面積除以最小外接矩形的面積。空物件與共線點是 0。
    /// 用途：看一個物件有多接近矩形。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.rectangularity (Region, Rectangularity)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>矩形度。</returns>
    public static double[] Rectangularity(Region region) =>
        Rectangularity(new[] { region });

    /// <summary>區域圓整度。</summary>
    /// <remarks>
    /// 區域圓整度。原理：外輪廓點到重心的距離，1 減去標準差除以平均距離，小於 0 收成 0。和 region_features 的 roundness 相同。平均距離不大於 1e-6，或沒有輪廓時，圓整度是 0。空物件是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：看每個物件的邊界到重心是否整齊。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.roundness (Regions, Roundness)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的圓整度。</returns>
    public static double[] Roundness(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "roundness" });

    /// <summary>區域圓整度。</summary>
    /// <remarks>
    /// 區域圓整度。原理：邊界到重心的距離有多整齊。空物件是 0。
    /// 用途：看一個物件的邊界到重心是否整齊。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.roundness (Region, Roundness)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>圓整度。</returns>
    public static double[] Roundness(Region region) =>
        Roundness(new[] { region });

    /// <summary>區域偏心率。</summary>
    /// <remarks>
    /// 區域偏心率。原理：等效橢圓的長軸除以短軸，和 region_features 的 anisometry 相同。短軸不大於 1e-6 時是 0。橫條大於 1。空物件、單像素與共線到短軸為 0 的物件得到 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：看每個物件有多扁。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.eccentricity (Regions, Eccentricity)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的偏心率。</returns>
    public static double[] Eccentricity(IReadOnlyList<Region> regions) =>
        RegionFeatures(regions, new[] { "anisometry" });

    /// <summary>區域偏心率。</summary>
    /// <remarks>
    /// 區域偏心率。原理：等效橢圓的長軸除以短軸。橫條大於 1。空物件是 0。
    /// 用途：看一個物件有多扁。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.eccentricity (Region, Eccentricity)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>偏心率。</returns>
    public static double[] Eccentricity(Region region) =>
        Eccentricity(new[] { region });

    /// <summary>用標準形留下物件。</summary>
    /// <remarks>
    /// 用標準形留下物件。原理：Shape 只接受 max_area、rectangle 或 convex，大小寫不拘。Percent 必須在 0 到 100。max_area 留下面積加上 1e-6 仍達到最大面積乘 Percent/100 的物件；沒有物件時最大面積當 0。rectangle 用矩形度，convex 用凸度，門檻是 Percent/100，同樣加上 1e-6。特徵來自 region_features。沒有物件符合時得到空集合。無效形狀名稱會失敗。
    /// 用途：留下夠大、夠方或夠凸的物件。用法：給區域、形狀與百分比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_shape_std (Regions, SelectedRegions, 'max_area', 100)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="shape">max_area、rectangle 或 convex。</param>
    /// <param name="percent">0 到 100。</param>
    /// <returns>留下的物件。</returns>
    public static Region[] SelectShapeStd(IReadOnlyList<Region> regions, string shape, double percent)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (percent < 0 || percent > 100 || double.IsNaN(percent) || double.IsInfinity(percent))
            throw new ArgumentException("Percent 要在 0 到 100");
        string kind = FeatureToken(shape);
        var kept = new List<Region>();
        if (kind == "max_area")
        {
            double[] areas = RegionFeatures(regions, new[] { "area" });
            double peak = 0;
            for (int i = 0; i < areas.Length; i++)
            {
                if (areas[i] > peak)
                    peak = areas[i];
            }
            double limit = peak * percent / 100.0;
            for (int i = 0; i < regions.Count; i++)
            {
                Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
                if (areas[i] + 1e-6 >= limit)
                    kept.Add(region);
            }
            return kept.ToArray();
        }
        string feature;
        if (kind == "rectangle")
            feature = "rectangularity";
        else if (kind == "convex")
            feature = "convexity";
        else
            throw new ArgumentException("Shape 只能是 max_area、rectangle 或 convex");
        double[] values = RegionFeatures(regions, new[] { feature });
        double need = percent / 100.0;
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (values[i] + 1e-6 >= need)
                kept.Add(region);
        }
        return kept.ToArray();
    }

    /// <summary>用標準形留下物件。</summary>
    /// <remarks>
    /// 用標準形留下物件。原理：Shape 是 max_area、rectangle 或 convex。Percent 在 0 到 100。
    /// 用途：留下夠大、夠方或夠凸的物件。用法：給區域、形狀與百分比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_shape_std (Region, SelectedRegions, 'max_area', 100)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="shape">max_area、rectangle 或 convex。</param>
    /// <param name="percent">0 到 100。</param>
    /// <returns>留下的物件。</returns>
    public static Region[] SelectShapeStd(Region region, string shape, double percent) =>
        SelectShapeStd(new[] { region }, shape, percent);

    /// <summary>和範本比對形狀。</summary>
    /// <remarks>
    /// 和範本比對形狀。原理：比值是物件特徵除以範本特徵。範本有多個物件時只用第一個。特徵名稱和 region_features 相同，會去掉空白與引號並轉成小寫。範本特徵的絕對值小於 1e-9 會失敗。範圍含兩端。區域和範本的尺寸必須相同。範本沒有物件會失敗。沒有物件符合時得到空集合。
    /// 用途：留下特徵接近範本的物件。用法：給區域、範本、特徵與比值範圍。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_shape_proto (Regions, Pattern, SelectedRegions, 'area', 0.5, 1.5)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="pattern">範本區域。</param>
    /// <param name="feature">用來比較的特徵。</param>
    /// <param name="minimum">比值下限，含。</param>
    /// <param name="maximum">比值上限，含。</param>
    /// <returns>留下的物件。</returns>
    public static Region[] SelectShapeProto(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string feature, double minimum, double maximum)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        if (pattern.Count == 0)
            throw new ArgumentException("範本是空的");
        Region model = pattern[0] ?? throw new ArgumentNullException(nameof(pattern));
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Width != model.Width || region.Height != model.Height)
                throw new ArgumentException("區域和範本的尺寸不同");
        }
        for (int i = 1; i < pattern.Count; i++)
        {
            Region extra = pattern[i] ?? throw new ArgumentNullException(nameof(pattern));
            if (extra.Width != model.Width || extra.Height != model.Height)
                throw new ArgumentException("區域和範本的尺寸不同");
        }
        double reference = RegionFeatures(model, feature)[0];
        if (Math.Abs(reference) < 1e-9)
            throw new ArgumentException("範本的特徵是 0");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i];
            double ratio = RegionFeatures(region, feature)[0] / reference;
            if (minimum <= ratio && ratio <= maximum)
                kept.Add(region);
        }
        return kept.ToArray();
    }

    /// <summary>和範本比對形狀。</summary>
    /// <remarks>
    /// 和範本比對形狀。原理：比值是物件特徵除以範本特徵。範本特徵是 0 會失敗。
    /// 用途：留下特徵接近範本的物件。用法：給區域、範本、特徵與比值範圍。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_shape_proto (Region, Pattern, SelectedRegions, 'area', 0.5, 1.5)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="pattern">範本區域。</param>
    /// <param name="feature">用來比較的特徵。</param>
    /// <param name="minimum">比值下限。</param>
    /// <param name="maximum">比值上限。</param>
    /// <returns>留下的物件。</returns>
    public static Region[] SelectShapeProto(Region region, Region pattern, string feature, double minimum, double maximum) =>
        SelectShapeProto(new[] { region }, new[] { pattern }, feature, minimum, maximum);

    /// <summary>區域的中心二次矩。</summary>
    /// <remarks>
    /// 區域的中心二次矩。原理：對重心計算，平移不會改變。M11 是行列交叉項。M20 是列的散布，對應 OpenCV 的 mu02。M02 是行的散布，對應 OpenCV 的 mu20。空物件與單像素三個值都是 0，但仍佔一個位置。沒有物件時得到空陣列。像素迴圈走純量，對齊逐點加總的次序。
    /// 用途：讀每個物件的二階中心矩。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_2nd (Regions, M11, M20, M02)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的 M11、M20 與 M02。</returns>
    public static (double[] M11, double[] M20, double[] M02) MomentsRegion2nd(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var m11 = new double[regions.Count];
        var m20 = new double[regions.Count];
        var m02 = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (!NativeCore.TryMomentsRegion2nd(region, out m11[i], out m20[i], out m02[i]))
                MomentsRegion2ndManaged(region, out m11[i], out m20[i], out m02[i]);
        }
        return (m11, m20, m02);
    }

    /// <summary>區域的中心二次矩。</summary>
    /// <remarks>
    /// 區域的中心二次矩。原理：M20 是列的散布，M02 是行的散布。空物件與單像素是 0。
    /// 用途：讀一個物件的二階中心矩。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_2nd (Region, M11, M20, M02)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>M11、M20 與 M02。</returns>
    public static (double[] M11, double[] M20, double[] M02) MomentsRegion2nd(Region region) =>
        MomentsRegion2nd(new[] { region });

    /// <summary>區域的中心三次矩。</summary>
    /// <remarks>
    /// 區域的中心三次矩。原理：對重心計算。輸出順序是 M21、M12、M03、M30。M21 是列平方乘行，對應 OpenCV 的 mu12。M12 是列乘行平方，對應 mu21。M03 是行的三次矩，對應 mu30。M30 是列的三次矩，對應 mu03。左右對稱時 M03 接近 0。空物件與單像素四個值都是 0，但仍佔一個位置。沒有物件時得到空陣列。像素迴圈走純量，對齊逐點加總的次序。
    /// 用途：讀每個物件的三階中心矩。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_3rd (Regions, M21, M12, M03, M30)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的 M21、M12、M03 與 M30。</returns>
    public static (double[] M21, double[] M12, double[] M03, double[] M30) MomentsRegion3rd(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var m21 = new double[regions.Count];
        var m12 = new double[regions.Count];
        var m03 = new double[regions.Count];
        var m30 = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (!NativeCore.TryMomentsRegion3rd(region, out m21[i], out m12[i], out m03[i], out m30[i]))
                MomentsRegion3rdManaged(region, out m21[i], out m12[i], out m03[i], out m30[i]);
        }
        return (m21, m12, m03, m30);
    }

    /// <summary>區域的中心三次矩。</summary>
    /// <remarks>
    /// 區域的中心三次矩。原理：M30 是列的偏斜，M03 是行的偏斜。空物件與單像素是 0。
    /// 用途：讀一個物件的三階中心矩。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_3rd (Region, M21, M12, M03, M30)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>M21、M12、M03 與 M30。</returns>
    public static (double[] M21, double[] M12, double[] M03, double[] M30) MomentsRegion3rd(Region region) =>
        MomentsRegion3rd(new[] { region });

    /// <summary>孔洞的面積。</summary>
    /// <remarks>
    /// 孔洞的面積。原理：每個物件自己算。先在外圈補一圈背景，從角落做 4 連通洪水填充，剩下不連到邊緣的背景像素就是孔。碰到影像邊緣的缺口不算孔洞。沒有孔時是 0。這是孔洞像素數，和 region_features 的 area_holes 輪廓面積不同。空物件是 0，但仍佔一個位置。沒有物件時得到空陣列。
    /// 用途：量每個物件內部孔洞有多少像素。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.area_holes (Regions, Area)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的孔洞像素數。</returns>
    public static double[] AreaHoles(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var areas = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (!NativeCore.TryAreaHoles(region, out areas[i]))
                areas[i] = AreaHolesManaged(region);
        }
        return areas;
    }

    /// <summary>孔洞的面積。</summary>
    /// <remarks>
    /// 孔洞的面積。原理：不碰影像邊緣的孔洞像素數。沒有孔時是 0。
    /// 用途：量一個物件內部孔洞有多少像素。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.area_holes (Region, Area)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>孔洞像素數。</returns>
    public static double[] AreaHoles(Region region) =>
        AreaHoles(new[] { region });

    /// <summary>依特徵排序物件。</summary>
    /// <remarks>
    /// 依特徵排序物件。原理：特徵和 region_features 相同。Order 只接受 down 或 up，大小寫不拘。down 由大到小，up 由小到大。一樣大時維持原來的順序。NaN 排在最後。沒有物件會失敗，訊息是「區域是空的」。無效特徵名稱會失敗。
    /// 用途：把物件依形狀特徵重新排列。用法：給物件、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.sort_feature (Region, Sorted, 'area', 'down')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="feature">用來排序的特徵。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortFeature(IReadOnlyList<Region> regions, string feature, string order)
    {
        double[] values = FeatureRankValues(regions, feature);
        int[] indexes = FeatureRankOrder(values, FeatureRankDown(order));
        return FeatureTake(regions, indexes);
    }

    /// <summary>依特徵排序物件。</summary>
    /// <remarks>
    /// 依特徵排序物件。原理：一樣大時維持原來的順序。
    /// 用途：把物件依形狀特徵重新排列。用法：給物件、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.sort_feature (Region, Sorted, 'area', 'down')</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortFeature(Region region, string feature, string order) =>
        SortFeature(new[] { region }, feature, order);

    /// <summary>留下特徵排在前面的幾個物件。</summary>
    /// <remarks>
    /// 留下特徵排在前面的幾個物件。原理：先依 Order 穩定排序，再留下前面 Count 個。Count 會先用銀行家捨入收成整數，至少要 1，也不能超出物件數。down 時最大的排前面。一樣大時原來排前面的先留下。沒有物件會失敗。
    /// 用途：留下最大或最小的幾個物件。用法：給物件、個數、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_top (Region, Selected, 2, 'area', 'down')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="count">要留下幾個。</param>
    /// <param name="feature">用來排序的特徵。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>排在前面的物件。</returns>
    public static Region[] SelectTop(IReadOnlyList<Region> regions, double count, string feature, string order)
    {
        double[] values = FeatureRankValues(regions, feature);
        int keep = FeatureWhole(count, "Count");
        if (keep < 1)
            throw new ArgumentException("Count 至少要 1");
        if (keep > regions.Count)
            throw new ArgumentException("Count 超出物件數");
        int[] indexes = FeatureRankOrder(values, FeatureRankDown(order));
        return FeatureTake(regions, indexes.AsSpan(0, keep).ToArray());
    }

    /// <summary>留下特徵排在前面的幾個物件。</summary>
    /// <remarks>
    /// 留下特徵排在前面的幾個物件。原理：Count 至少要 1，也不能超出物件數。
    /// 用途：留下最大或最小的幾個物件。用法：給物件、個數、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_top (Region, Selected, 2, 'area', 'down')</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="count">要留下幾個。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>排在前面的物件。</returns>
    public static Region[] SelectTop(Region region, double count, string feature, string order) =>
        SelectTop(new[] { region }, count, feature, order);

    /// <summary>留下特徵最大或最小的物件。</summary>
    /// <remarks>
    /// 留下特徵最大或最小的物件。原理：Which 只接受 max 或 min，大小寫不拘。一樣大時留原來排前面的那個。若出現 NaN，留下第一個 NaN，對齊 numpy 的 argmax 與 argmin。沒有物件會失敗。結果是一個物件。
    /// 用途：留下最大或最小的那一個物件。用法：給物件、max 或 min、特徵。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_extreme (Region, Selected, 'max', 'area')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="which">max 或 min。</param>
    /// <param name="feature">用來比較的特徵。</param>
    /// <returns>最大或最小的物件。</returns>
    public static Region[] SelectExtreme(IReadOnlyList<Region> regions, string which, string feature)
    {
        double[] values = FeatureRankValues(regions, feature);
        string kind = FeatureToken(which);
        if (kind != "max" && kind != "min")
            throw new ArgumentException("Which 只能是 max 或 min");
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (double.IsNaN(values[best]))
                break;
            if (double.IsNaN(values[i]) || (kind == "max" ? values[i] > values[best] : values[i] < values[best]))
                best = i;
        }
        return new[] { regions[best] };
    }

    /// <summary>留下特徵最大或最小的物件。</summary>
    /// <remarks>
    /// 留下特徵最大或最小的物件。原理：一樣大時留原來排前面的那個。
    /// 用途：留下最大或最小的那一個物件。用法：給物件、max 或 min、特徵。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_extreme (Region, Selected, 'max', 'area')</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="which">max 或 min。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <returns>最大或最小的物件。</returns>
    public static Region[] SelectExtreme(Region region, string which, string feature) =>
        SelectExtreme(new[] { region }, which, feature);

    /// <summary>每個物件的名次。</summary>
    /// <remarks>
    /// 每個物件的名次。原理：名次從 1 開始，順序和原來的物件對齊。Order 是 down 或 up。down 時最大是第 1 名。一樣大時，原來排前面的名次較小。沒有物件會失敗。一個結果也是陣列。
    /// 用途：讀每個物件依特徵排出的名次。用法：給物件、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.feature_rank (Region, 'area', 'down', Rank)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="feature">用來排名的特徵。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>每個物件的名次。</returns>
    public static double[] FeatureRank(IReadOnlyList<Region> regions, string feature, string order)
    {
        double[] values = FeatureRankValues(regions, feature);
        int[] placed = FeatureRankOrder(values, FeatureRankDown(order));
        var rank = new double[values.Length];
        for (int i = 0; i < placed.Length; i++)
            rank[placed[i]] = i + 1;
        return rank;
    }

    /// <summary>每個物件的名次。</summary>
    /// <remarks>
    /// 每個物件的名次。原理：名次從 1 開始。一樣大時，原來排前面的名次較小。
    /// 用途：讀每個物件依特徵排出的名次。用法：給物件、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.feature_rank (Region, 'area', 'down', Rank)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>名次。</returns>
    public static double[] FeatureRank(Region region, string feature, string order) =>
        FeatureRank(new[] { region }, feature, order);

    /// <summary>留下指定名次的物件。</summary>
    /// <remarks>
    /// 留下指定名次的物件。原理：Rank 從 1 開始，可以是一個或一串。會先用銀行家捨入收成整數。名次超出 1 到物件數會失敗。名次重複會失敗。依你寫的名次順序留下。一樣大時，原來排前面的名次較小。沒有物件會失敗。
    /// 用途：留下第幾名的物件。用法：給物件、名次、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_rank (Region, Selected, 2, 'area', 'down')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="rank">從 1 開始的名次。</param>
    /// <param name="feature">用來排名的特徵。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>指定名次的物件。</returns>
    public static Region[] SelectRank(IReadOnlyList<Region> regions, IReadOnlyList<double> rank, string feature, string order)
    {
        if (rank == null)
            throw new ArgumentNullException(nameof(rank));
        double[] values = FeatureRankValues(regions, feature);
        int[] placed = FeatureRankOrder(values, FeatureRankDown(order));
        var seen = new HashSet<int>();
        var indexes = new int[rank.Count];
        for (int i = 0; i < rank.Count; i++)
        {
            int pos = FeatureWhole(rank[i], "Rank");
            if (pos < 1 || pos > regions.Count)
                throw new ArgumentException("名次超出範圍");
            if (!seen.Add(pos))
                throw new ArgumentException("名次重複");
            indexes[i] = placed[pos - 1];
        }
        return FeatureTake(regions, indexes);
    }

    /// <summary>留下指定名次的物件。</summary>
    /// <remarks>
    /// 留下指定名次的物件。原理：名次從 1 開始。超出範圍或重複會失敗。
    /// 用途：留下第幾名的物件。用法：給物件、名次、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_rank (Region, Selected, 2, 'area', 'down')</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="rank">名次。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>指定名次的物件。</returns>
    public static Region[] SelectRank(Region region, IReadOnlyList<double> rank, string feature, string order) =>
        SelectRank(new[] { region }, rank, feature, order);

    /// <summary>依特徵排序後的原來編號。</summary>
    /// <remarks>
    /// 依特徵排序後的原來編號。原理：編號從 1 開始。可以拿去 select_obj。Order 是 down 或 up。一樣大時維持原來的順序。沒有物件會失敗。一個結果也是陣列。
    /// 用途：讀排序後每個位置原來是第幾個物件。用法：給物件、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.feature_index (Region, 'area', 'down', Index)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="feature">用來排序的特徵。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>排好後的原來編號。</returns>
    public static double[] FeatureIndex(IReadOnlyList<Region> regions, string feature, string order)
    {
        double[] values = FeatureRankValues(regions, feature);
        int[] placed = FeatureRankOrder(values, FeatureRankDown(order));
        var indexes = new double[placed.Length];
        for (int i = 0; i < placed.Length; i++)
            indexes[i] = placed[i] + 1;
        return indexes;
    }

    /// <summary>依特徵排序後的原來編號。</summary>
    /// <remarks>
    /// 依特徵排序後的原來編號。原理：編號從 1 開始。一樣大時維持原來的順序。
    /// 用途：讀排序後每個位置原來是第幾個物件。用法：給物件、特徵與順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.feature_index (Region, 'area', 'down', Index)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="order">down 或 up。</param>
    /// <returns>原來編號。</returns>
    public static double[] FeatureIndex(Region region, string feature, string order) =>
        FeatureIndex(new[] { region }, feature, order);

    /// <summary>留下高於或低於百分位的物件。</summary>
    /// <remarks>
    /// 留下高於或低於百分位的物件。原理：Percent 必須在 0 到 100。百分位用 numpy 預設的 linear，位置是 (個數-1)×Percent/100，再在相鄰兩值之間內插。50 是中位數。有 NaN 時百分位是 NaN，兩側都不會留下物件。Side 只接受 above 或 below。above 留下特徵加上 1e-9 仍大於等於這個值的物件，below 留下小於等於這個值加 1e-9 的物件。維持原來的順序。只有一個物件時，百分位就是那個值，範圍是 0。沒有物件會失敗。
    /// 用途：留下特徵落在百分位某一側的物件。用法：給物件、百分位、特徵與側邊。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_relative (Region, Selected, 50, 'area', 'above')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="percent">0 到 100 的百分位。</param>
    /// <param name="feature">用來比較的特徵。</param>
    /// <param name="side">above 或 below。</param>
    /// <returns>落在這一側的物件。</returns>
    public static Region[] SelectRelative(IReadOnlyList<Region> regions, double percent, string feature, string side)
    {
        double[] values = FeatureRankValues(regions, feature);
        if (!(percent >= 0) || percent > 100 || double.IsNaN(percent) || double.IsInfinity(percent))
            throw new ArgumentException("Percent 要在 0 到 100");
        string kind = FeatureToken(side);
        if (kind != "above" && kind != "below")
            throw new ArgumentException("Side 只能是 above 或 below");
        double cutoff = FeatureRankPercentile(values, percent);
        var indexes = new List<int>();
        for (int i = 0; i < values.Length; i++)
        {
            bool keep = kind == "above" ? values[i] + 1e-9 >= cutoff : values[i] <= cutoff + 1e-9;
            if (keep)
                indexes.Add(i);
        }
        return FeatureTake(regions, indexes.ToArray());
    }

    /// <summary>留下高於或低於百分位的物件。</summary>
    /// <remarks>
    /// 留下高於或低於百分位的物件。原理：Percent 在 0 到 100。Side 是 above 或 below。
    /// 用途：留下特徵落在百分位某一側的物件。用法：給物件、百分位、特徵與側邊。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_relative (Region, Selected, 50, 'area', 'above')</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="percent">百分位。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="side">above 或 below。</param>
    /// <returns>落在這一側的物件。</returns>
    public static Region[] SelectRelative(Region region, double percent, string feature, string side) =>
        SelectRelative(new[] { region }, percent, feature, side);

    /// <summary>全部物件裡這個特徵的最小和最大。</summary>
    /// <remarks>
    /// 全部物件裡這個特徵的最小和最大。原理：看的是物件之間，不是一個物件裡的像素。只有一個物件時，最小和最大相同，範圍是 0。若出現 NaN，最小和最大都是 NaN。沒有物件會失敗。無效特徵名稱會失敗。
    /// 用途：看一群物件某個特徵的範圍。用法：給物件與特徵。
    /// </remarks>
    /// <example>
    /// <code>Vizion.feature_range (Region, 'area', Minimum, Maximum)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="feature">要看的特徵。</param>
    /// <returns>最小與最大。</returns>
    public static (double Minimum, double Maximum) FeatureRange(IReadOnlyList<Region> regions, string feature)
    {
        double[] values = FeatureRankValues(regions, feature);
        double minimum = values[0];
        double maximum = values[0];
        for (int i = 0; i < values.Length; i++)
        {
            if (double.IsNaN(values[i]))
                return (double.NaN, double.NaN);
            if (values[i] < minimum)
                minimum = values[i];
            if (values[i] > maximum)
                maximum = values[i];
        }
        return (minimum, maximum);
    }

    /// <summary>全部物件裡這個特徵的最小和最大。</summary>
    /// <remarks>
    /// 全部物件裡這個特徵的最小和最大。原理：只有一個物件時，最小和最大相同。
    /// 用途：看一群物件某個特徵的範圍。用法：給物件與特徵。
    /// </remarks>
    /// <example>
    /// <code>Vizion.feature_range (Region, 'area', Minimum, Maximum)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <returns>最小與最大。</returns>
    public static (double Minimum, double Maximum) FeatureRange(Region region, string feature) =>
        FeatureRange(new[] { region }, feature);

    static double[] FeatureRankValues(IReadOnlyList<Region> regions, string feature)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        return RegionFeatures(regions, new[] { feature });
    }

    static bool FeatureRankDown(string order)
    {
        string kind = FeatureToken(order);
        if (kind == "down")
            return true;
        if (kind == "up")
            return false;
        throw new ArgumentException("Order 只能是 down 或 up");
    }

    static int[] FeatureRankOrder(double[] values, bool down)
    {
        var indexes = new int[values.Length];
        if (NativeCore.TryFeatureOrder(values, down, indexes))
            return indexes;
        return FeatureOrderManaged(values, down);
    }

    static double FeatureRankPercentile(double[] values, double percent)
    {
        if (NativeCore.TryFeaturePercentile(values, percent, out double cutoff))
            return cutoff;
        return FeaturePercentileManaged(values, percent);
    }

    static Region[] FeatureTake(IReadOnlyList<Region> regions, int[] indexes)
    {
        var kept = new Region[indexes.Length];
        for (int i = 0; i < indexes.Length; i++)
            kept[i] = regions[indexes[i]] ?? throw new ArgumentNullException(nameof(regions));
        return kept;
    }

    /// <summary>亮度重心偏離形狀中心多少。</summary>
    /// <remarks>
    /// 亮度重心偏離形狀中心多少。原理：先算形狀重心，再以區域內灰階加權算亮度重心。DRow 是亮度重心減形狀中心的列，正的表示偏下。DColumn 是行，正的表示偏右。全黑或灰階總和不大於 1e-9 時兩個值都是 0。彩色先轉成亮度。區域和影像尺寸必須相同。沒有物件或某個物件是空的會失敗。沒有可向量化的像素濾波，加權加總走純量。
    /// 用途：看亮的部分相對形狀中心偏了多少。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_offset (Region, Image, DRow, DColumn)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的列偏移與行偏移。</returns>
    public static (double[] DRow, double[] DColumn) GrayOffset(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        GrayFactSet facts = GrayFactSet.Build(regions, image);
        return (facts.DRow, facts.DColumn);
    }

    /// <summary>亮度重心偏離形狀中心多少。</summary>
    /// <remarks>
    /// 亮度重心偏離形狀中心多少。原理：正的列偏下，正的行偏右。全黑當成在正中間。
    /// 用途：看亮的部分相對形狀中心偏了多少。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_offset (Region, Image, DRow, DColumn)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>列偏移與行偏移。</returns>
    public static (double[] DRow, double[] DColumn) GrayOffset(Region region, ImageBuffer image) =>
        GrayOffset(new[] { region }, image);

    /// <summary>亮度重心偏了多遠。</summary>
    /// <remarks>
    /// 亮度重心偏了多遠。原理：偏移的直線距離，也就是 hypot(DRow, DColumn)。均勻或全黑是 0。一個結果也是陣列。
    /// 用途：看亮度重心離開形狀中心的距離。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_shift (Region, Image, Distance)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的偏移距離。</returns>
    public static double[] GrayShift(IReadOnlyList<Region> regions, ImageBuffer image) =>
        GrayFactSet.Build(regions, image).Distance;

    /// <summary>亮度重心偏了多遠。</summary>
    /// <remarks>
    /// 亮度重心偏了多遠。原理：均勻或全黑是 0。
    /// 用途：看亮度重心離開形狀中心的距離。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_shift (Region, Image, Distance)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>偏移距離。</returns>
    public static double[] GrayShift(Region region, ImageBuffer image) =>
        GrayShift(new[] { region }, image);

    /// <summary>亮度往哪個方向偏。</summary>
    /// <remarks>
    /// 亮度往哪個方向偏。原理：atan2(DRow, DColumn) 轉成度。0 度向右，90 度向下，180 度向左，270 度向上。沒有偏移時是 0。負角會加上 360。
    /// 用途：看偏亮的方向。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_direction (Region, Image, Phi)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的方向，單位是度。</returns>
    public static double[] GrayDirection(IReadOnlyList<Region> regions, ImageBuffer image) =>
        GrayFactSet.Build(regions, image).Phi;

    /// <summary>亮度往哪個方向偏。</summary>
    /// <remarks>
    /// 亮度往哪個方向偏。原理：0 度向右，90 度向下。沒有偏移時是 0。
    /// 用途：看偏亮的方向。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_direction (Region, Image, Phi)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>方向，單位是度。</returns>
    public static double[] GrayDirection(Region region, ImageBuffer image) =>
        GrayDirection(new[] { region }, image);

    /// <summary>亮的部分在哪一側。</summary>
    /// <remarks>
    /// 亮的部分在哪一側。原理：看偏移比較大的那個方向。列和行一樣大時先算 below 或 above。距離小於 1e-9 就是 center。結果是 right、left、below、above 或 center。
    /// 用途：看亮部落在物件的哪一側。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.bright_side (Region, Image, Side)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的側邊名稱。</returns>
    public static string[] BrightSide(IReadOnlyList<Region> regions, ImageBuffer image) =>
        GrayFactSet.Build(regions, image).Side;

    /// <summary>亮的部分在哪一側。</summary>
    /// <remarks>
    /// 亮的部分在哪一側。原理：幾乎沒偏就是 center。
    /// 用途：看亮部落在物件的哪一側。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.bright_side (Region, Image, Side)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>側邊名稱。</returns>
    public static string[] BrightSide(Region region, ImageBuffer image) =>
        BrightSide(new[] { region }, image);

    /// <summary>亮度有多靠中間。</summary>
    /// <remarks>
    /// 亮度有多靠中間。原理：1 是亮度重心和形狀中心重疊，0 是再偏就出了外接矩形。沿偏移方向走到外接框邊緣，用 1 減去距離除以這段可走距離，再夾在 0 到 1。方塊右半邊較亮時大約是 0.68。
    /// 用途：看亮度重心有多靠近形狀中心。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_balance (Region, Image, Balance)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的平衡值。</returns>
    public static double[] GrayBalance(IReadOnlyList<Region> regions, ImageBuffer image) =>
        GrayFactSet.Build(regions, image).Balance;

    /// <summary>亮度有多靠中間。</summary>
    /// <remarks>
    /// 亮度有多靠中間。原理：1 在正中間，0 全擠在邊緣。
    /// 用途：看亮度重心有多靠近形狀中心。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_balance (Region, Image, Balance)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>平衡值。</returns>
    public static double[] GrayBalance(Region region, ImageBuffer image) =>
        GrayBalance(new[] { region }, image);

    /// <summary>留下物件裡較亮的那一半。</summary>
    /// <remarks>
    /// 留下物件裡較亮的那一半。原理：用形狀中心切開，留下偏亮的那一側。right 留下行大於中心行的像素，left、below、above 同樣用嚴格不等。剛好在中心線上的像素不留下。亮度在中間時留下整個物件。切開後沒有像素的物件會略過。
    /// 用途：取出物件裡偏亮的那一半。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.bright_half (Region, Image, Half)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件較亮的那一半。</returns>
    public static Region[] BrightHalf(IReadOnlyList<Region> regions, ImageBuffer image) =>
        GrayHalfSet(regions, image, false);

    /// <summary>留下物件裡較亮的那一半。</summary>
    /// <remarks>
    /// 留下物件裡較亮的那一半。原理：亮度在中間時留下整個物件。
    /// 用途：取出物件裡偏亮的那一半。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.bright_half (Region, Image, Half)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>較亮的那一半。</returns>
    public static Region[] BrightHalf(Region region, ImageBuffer image) =>
        BrightHalf(new[] { region }, image);

    /// <summary>留下物件裡較暗的那一半。</summary>
    /// <remarks>
    /// 留下物件裡較暗的那一半。原理：和 bright_half 相反的那一側。亮度在中間時同樣留下整個物件。切開後沒有像素的物件會略過。
    /// 用途：取出物件裡偏暗的那一半。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.dark_half (Region, Image, Half)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件較暗的那一半。</returns>
    public static Region[] DarkHalf(IReadOnlyList<Region> regions, ImageBuffer image) =>
        GrayHalfSet(regions, image, true);

    /// <summary>留下物件裡較暗的那一半。</summary>
    /// <remarks>
    /// 留下物件裡較暗的那一半。原理：亮度在中間時留下整個物件。
    /// 用途：取出物件裡偏暗的那一半。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.dark_half (Region, Image, Half)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>較暗的那一半。</returns>
    public static Region[] DarkHalf(Region region, ImageBuffer image) =>
        DarkHalf(new[] { region }, image);

    /// <summary>留下亮部在某一側的物件。</summary>
    /// <remarks>
    /// 留下亮部在某一側的物件。原理：Side 只接受 right、left、below、above 或 center，大小寫不拘。MinShift 不能是負的。right 這類方向要側邊相同，而且距離加上 1e-9 仍達到 MinShift。center 則是距離小於 MinShift 加 1e-9。留下的是原來的物件。沒有物件會失敗。
    /// 用途：依亮部位置篩選物件。用法：給物件、影像、側邊與最小偏移。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_bright (Region, Image, Selected, 'right', 1)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="side">right、left、below、above 或 center。</param>
    /// <param name="minShift">方向側至少要偏這麼遠；center 則是不能超過。</param>
    /// <returns>符合條件的原來物件。</returns>
    public static Region[] SelectBright(IReadOnlyList<Region> regions, ImageBuffer image, string side, double minShift)
    {
        GrayFactSet facts = GrayFactSet.Build(regions, image);
        string kind = FeatureToken(side);
        if (kind != "right" && kind != "left" && kind != "below" && kind != "above" && kind != "center")
            throw new ArgumentException("Side 只能是 right、left、below、above 或 center");
        if (!(minShift >= 0) || double.IsNaN(minShift) || double.IsInfinity(minShift))
            throw new ArgumentException("MinShift 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            bool matched = kind == "center"
                ? facts.Distance[i] < minShift + 1e-9
                : facts.Side[i] == kind && facts.Distance[i] + 1e-9 >= minShift;
            if (matched)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下亮部在某一側的物件。</summary>
    /// <remarks>
    /// 留下亮部在某一側的物件。原理：center 看偏移是否小於 MinShift。
    /// 用途：依亮部位置篩選物件。用法：給物件、影像、側邊與最小偏移。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_bright (Region, Image, Selected, 'right', 1)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="side">側邊名稱。</param>
    /// <param name="minShift">最小偏移。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectBright(Region region, ImageBuffer image, string side, double minShift) =>
        SelectBright(new[] { region }, image, side, minShift);

    /// <summary>邊緣內外側差多少灰階。</summary>
    /// <remarks>
    /// 邊緣內外側差多少灰階。原理：用 3×3 全 1 結構元素做侵蝕與膨脹，邊界對齊 OpenCV 預設：侵蝕時圖外當前景，膨脹時圖外當背景。內圈是物件像素且侵蝕後消失的點，外圈是不屬於物件但膨脹後被蓋到的點。對比是內圈平均減外圈平均。正的表示物件比較亮。內圈是空的時候改用整個物件的平均。物件貼滿影像、沒有外圈會失敗。彩色先轉成亮度。
    /// 用途：看物件邊緣內外差多少灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_contrast (Region, Image, Contrast)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的內外圈灰階差。</returns>
    public static double[] EdgeContrast(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeContrastSet(regions, image, false);

    /// <summary>邊緣內外側差多少灰階。</summary>
    /// <remarks>
    /// 邊緣內外側差多少灰階。原理：內圈平均減外圈平均。
    /// 用途：看物件邊緣內外差多少灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_contrast (Region, Image, Contrast)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>內外圈灰階差。</returns>
    public static double[] EdgeContrast(Region region, ImageBuffer image) =>
        EdgeContrast(new[] { region }, image);

    /// <summary>邊緣有多清楚。</summary>
    /// <remarks>
    /// 邊緣有多清楚。原理：內外圈灰階差的絕對值。0 是邊界兩邊一樣。
    /// 用途：看邊緣清楚程度，不管哪一邊比較亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_abs (Region, Image, Contrast)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的灰階差絕對值。</returns>
    public static double[] EdgeAbs(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeContrastSet(regions, image, true);

    /// <summary>邊緣有多清楚。</summary>
    /// <remarks>
    /// 邊緣有多清楚。原理：只看差多少，不管正負。
    /// 用途：看邊緣清楚程度，不管哪一邊比較亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_abs (Region, Image, Contrast)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>灰階差絕對值。</returns>
    public static double[] EdgeAbs(Region region, ImageBuffer image) =>
        EdgeAbs(new[] { region }, image);

    /// <summary>物件最外一圈的平均灰階。</summary>
    /// <remarks>
    /// 物件最外一圈的平均灰階。原理：內圈定義與 edge_contrast 相同，是物件像素且 3×3 侵蝕後消失的點。只看這一圈的平均，不含外面。內圈是空的時候改用整個物件的平均。物件只有一像素厚時，這一圈就是整個物件。貼滿影像、沒有外圈會失敗。彩色先轉成亮度。
    /// 用途：看物件最外一圈有多亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.inner_gray (Region, Image, Mean)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件內圈的平均灰階。</returns>
    public static double[] InnerGray(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeMeanSet(regions, image, true);

    /// <summary>物件最外一圈的平均灰階。</summary>
    /// <remarks>
    /// 物件最外一圈的平均灰階。原理：內圈是空的時候改用整個物件。
    /// 用途：看物件最外一圈有多亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.inner_gray (Region, Image, Mean)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>內圈平均灰階。</returns>
    public static double[] InnerGray(Region region, ImageBuffer image) =>
        InnerGray(new[] { region }, image);

    /// <summary>貼在物件外面那一圈的平均灰階。</summary>
    /// <remarks>
    /// 貼在物件外面那一圈的平均灰階。原理：外圈是不屬於物件、但 3×3 膨脹後被蓋到的點。物件貼滿整張影像時沒有外圈，會失敗。彩色先轉成亮度。
    /// 用途：看物件外側緊鄰一圈有多亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.outer_gray (Region, Image, Mean)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件外圈的平均灰階。</returns>
    public static double[] OuterGray(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeMeanSet(regions, image, false);

    /// <summary>貼在物件外面那一圈的平均灰階。</summary>
    /// <remarks>
    /// 貼在物件外面那一圈的平均灰階。原理：貼滿影像時沒有外圈。
    /// 用途：看物件外側緊鄰一圈有多亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.outer_gray (Region, Image, Mean)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>外圈平均灰階。</returns>
    public static double[] OuterGray(Region region, ImageBuffer image) =>
        OuterGray(new[] { region }, image);

    /// <summary>留下邊緣清楚的物件。</summary>
    /// <remarks>
    /// 留下邊緣清楚的物件。原理：用內外圈灰階差的絕對值。絕對值加上 1e-9 仍達到 MinContrast 才留下。物件較亮或外面較亮都算。MinContrast 不能是負的。留下的是原來的物件。
    /// 用途：依邊緣清楚程度篩選物件。用法：給物件、影像與最小對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_edge (Region, Image, Selected, 10)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="minContrast">內外圈至少要差這麼多。</param>
    /// <returns>邊緣夠清楚的原來物件。</returns>
    public static Region[] SelectEdge(IReadOnlyList<Region> regions, ImageBuffer image, double minContrast)
    {
        double[] absContrast = EdgeAbs(regions, image);
        if (minContrast < 0)
            throw new ArgumentException("MinContrast 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (absContrast[i] + 1e-9 >= minContrast)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下邊緣清楚的物件。</summary>
    /// <remarks>
    /// 留下邊緣清楚的物件。原理：用差的絕對值，門檻含 1e-9。
    /// 用途：依邊緣清楚程度篩選物件。用法：給物件、影像與最小對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_edge (Region, Image, Selected, 10)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="minContrast">最小對比。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectEdge(Region region, ImageBuffer image, double minContrast) =>
        SelectEdge(new[] { region }, image, minContrast);

    /// <summary>留下邊緣不明顯的物件。</summary>
    /// <remarks>
    /// 留下邊緣不明顯的物件。原理：內外圈灰階差的絕對值小於等於 MaxContrast 加 1e-9 才留下。0 表示邊界兩邊完全一樣。MaxContrast 不能是負的。留下的是原來的物件。
    /// 用途：抓沒有對到背景、邊緣不明顯的物件。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_soft (Region, Image, Selected, 10)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">內外圈差不能超過這個值。</param>
    /// <returns>邊緣不明顯的原來物件。</returns>
    public static Region[] SelectSoft(IReadOnlyList<Region> regions, ImageBuffer image, double maxContrast)
    {
        double[] absContrast = EdgeAbs(regions, image);
        if (maxContrast < 0)
            throw new ArgumentException("MaxContrast 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (absContrast[i] <= maxContrast + 1e-9)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下邊緣不明顯的物件。</summary>
    /// <remarks>
    /// 留下邊緣不明顯的物件。原理：絕對值不超過 MaxContrast。
    /// 用途：抓沒有對到背景、邊緣不明顯的物件。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_soft (Region, Image, Selected, 10)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">最大對比。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectSoft(Region region, ImageBuffer image, double maxContrast) =>
        SelectSoft(new[] { region }, image, maxContrast);

    /// <summary>取出邊緣的內圈或外圈。</summary>
    /// <remarks>
    /// 取出邊緣的內圈或外圈。原理：Which 只接受 inner 或 outer，大小寫不拘。inner 是物件自己的最外一像素，outer 是貼在外面的一像素。定義與 edge_contrast 相同。切開後沒有像素的物件會略過。貼滿影像會失敗。
    /// 用途：把邊緣內圈或外圈畫出來。用法：給物件、影像與 inner 或 outer。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_ring (Region, Image, Ring, 'inner')</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="which">inner 或 outer。</param>
    /// <returns>每個物件的內圈或外圈。</returns>
    public static Region[] EdgeRing(IReadOnlyList<Region> regions, ImageBuffer image, string which)
    {
        byte[] gray = GrayImageBytes(regions, image);
        string kind = FeatureToken(which);
        if (kind != "inner" && kind != "outer")
            throw new ArgumentException("Which 只能是 inner 或 outer");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int capacity = region.Width * region.Height;
            var rows = new int[capacity];
            var columns = new int[capacity];
            var lengths = new int[capacity];
            int code = NativeCore.EdgeRingNative(gray, region, kind == "outer", rows, columns, lengths, out int count);
            Region ring;
            if (code == -99)
            {
                code = EdgeRingManaged(gray, region, kind == "outer", out ring);
            }
            else if (code == 0)
            {
                if (count > 0)
                {
                    Array.Resize(ref rows, count);
                    Array.Resize(ref columns, count);
                    Array.Resize(ref lengths, count);
                    ring = new Region(region.Width, region.Height, rows, columns, lengths);
                }
                else
                    ring = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
            }
            else
                ring = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code == 2)
                throw new ArgumentException($"第 {i + 1} 個物件貼滿影像，沒有外側可比較");
            if (code != 0)
                throw new ArgumentException("無法取出邊緣環帶");
            if (ring.Area > 0)
                kept.Add(ring);
        }
        return kept.ToArray();
    }

    /// <summary>取出邊緣的內圈或外圈。</summary>
    /// <remarks>
    /// 取出邊緣的內圈或外圈。原理：inner 是物件最外一圈，outer 是外面那一圈。
    /// 用途：把邊緣內圈或外圈畫出來。用法：給物件、影像與 inner 或 outer。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_ring (Region, Image, Ring, 'inner')</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="which">inner 或 outer。</param>
    /// <returns>內圈或外圈。</returns>
    public static Region[] EdgeRing(Region region, ImageBuffer image, string which) =>
        EdgeRing(new[] { region }, image, which);

    /// <summary>留下邊緣最清楚的那一個。</summary>
    /// <remarks>
    /// 留下邊緣最清楚的那一個。原理：比的是內外圈灰階差的絕對值。一樣清楚時留原來排前面的。沒有物件會失敗。
    /// 用途：找出邊緣最清楚的物件。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.strongest_edge (Region, Image, Selected)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>只含最清楚那一個物件的集合。</returns>
    public static Region[] StrongestEdge(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        double[] absContrast = EdgeAbs(regions, image);
        int best = 0;
        for (int i = 1; i < absContrast.Length; i++)
        {
            if (absContrast[i] > absContrast[best])
                best = i;
        }
        return new[] { regions[best] };
    }

    /// <summary>留下邊緣最清楚的那一個。</summary>
    /// <remarks>
    /// 留下邊緣最清楚的那一個。原理：一樣清楚時留原來排前面的。
    /// 用途：找出邊緣最清楚的物件。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.strongest_edge (Region, Image, Selected)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>這個物件本身。</returns>
    public static Region[] StrongestEdge(Region region, ImageBuffer image) =>
        StrongestEdge(new[] { region }, image);

    /// <summary>邊緣最弱那一點差多少。</summary>
    /// <remarks>
    /// 邊緣最弱那一點差多少。原理：只看物件最外一像素，減掉緊鄰的外側像素。外側只看上、下、左、右四鄰，圖外不算。同一點有好幾個外側時，取絕對差最小的方向；一樣小時先上、下、左、右。一樣弱的點留列最小、再來行最小的。負的表示這一點外面比較亮。沒有外側可比較會失敗。
    /// 用途：找邊緣最弱的那一點差多少。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_min (Region, Image, Contrast)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件最弱點的內減外。</returns>
    public static double[] EdgeMin(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeSpotSet(regions, image).Signed;

    /// <summary>邊緣最弱那一點差多少。</summary>
    /// <remarks>
    /// 邊緣最弱那一點差多少。原理：負的表示這一點外面比較亮。
    /// 用途：找邊緣最弱的那一點差多少。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_min (Region, Image, Contrast)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最弱點的內減外。</returns>
    public static double[] EdgeMin(Region region, ImageBuffer image) =>
        EdgeMin(new[] { region }, image);

    /// <summary>邊緣最弱的地方還差多少。</summary>
    /// <remarks>
    /// 邊緣最弱的地方還差多少。原理：最弱點內外差的絕對值。0 表示這一點兩邊一樣，邊緣在這裡斷掉。
    /// 用途：看邊緣最弱處還差多少，不分誰亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_floor (Region, Image, Floor)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件最弱點的灰階差絕對值。</returns>
    public static double[] EdgeFloor(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeSpotSet(regions, image).Floor;

    /// <summary>邊緣最弱的地方還差多少。</summary>
    /// <remarks>
    /// 邊緣最弱的地方還差多少。原理：只看強度。
    /// 用途：看邊緣最弱處還差多少，不分誰亮。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_floor (Region, Image, Floor)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最弱點的灰階差絕對值。</returns>
    public static double[] EdgeFloor(Region region, ImageBuffer image) =>
        EdgeFloor(new[] { region }, image);

    /// <summary>邊緣最弱的那一點在哪。</summary>
    /// <remarks>
    /// 邊緣最弱的那一點在哪。原理：點在物件自己的最外一像素上，不是外面那一圈。座標是列、行，從 0 起算。一樣弱時留列最小、再來行最小的。
    /// 用途：找出邊緣最弱點的位置。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_min_point (Region, Image, Row, Column)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件最弱點的列與行。</returns>
    public static (double[] Row, double[] Column) EdgeMinPoint(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        EdgeSpotFacts spots = EdgeSpotSet(regions, image);
        return (spots.Row, spots.Column);
    }

    /// <summary>邊緣最弱的那一點在哪。</summary>
    /// <remarks>
    /// 邊緣最弱的那一點在哪。原理：座標是列、行。
    /// 用途：找出邊緣最弱點的位置。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_min_point (Region, Image, Row, Column)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最弱點的列與行。</returns>
    public static (double[] Row, double[] Column) EdgeMinPoint(Region region, ImageBuffer image) =>
        EdgeMinPoint(new[] { region }, image);

    /// <summary>最弱的那一點朝哪邊掉下去。</summary>
    /// <remarks>
    /// 最弱的那一點朝哪邊掉下去。原理：結果是 above、below、left 或 right。above 表示緊鄰的外側在這個點的上方。同一點外側有好幾個一樣弱時，先看上、下、左、右。
    /// 用途：看最弱點朝哪一側落到外面。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_min_side (Region, Image, Side)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件最弱點朝外的方向。</returns>
    public static string[] EdgeMinSide(IReadOnlyList<Region> regions, ImageBuffer image) =>
        EdgeSpotSet(regions, image).Side;

    /// <summary>最弱的那一點朝哪邊掉下去。</summary>
    /// <remarks>
    /// 最弱的那一點朝哪邊掉下去。原理：先看上、下、左、右。
    /// 用途：看最弱點朝哪一側落到外面。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.edge_min_side (Region, Image, Side)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最弱點朝外的方向。</returns>
    public static string[] EdgeMinSide(Region region, ImageBuffer image) =>
        EdgeMinSide(new[] { region }, image);

    /// <summary>邊緣上有幾個弱點。</summary>
    /// <remarks>
    /// 邊緣上有幾個弱點。原理：只看物件最外一像素，四鄰外側取絕對差最小者。強度小於等於 MaxContrast 加 1e-9 就算弱點。0 表示整圈都比這個門檻清楚。MaxContrast 不能是負的。沒有外側可比較會失敗。
    /// 用途：數邊緣上不夠清楚的像素。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.weak_count (Region, Image, 30, Count)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">差不超過這個值就算弱點。</param>
    /// <returns>每個物件的弱點個數。</returns>
    public static double[] WeakCount(IReadOnlyList<Region> regions, ImageBuffer image, double maxContrast)
    {
        EdgeWeakFacts facts = EdgeWeakSet(regions, image, maxContrast, false);
        return facts.Count;
    }

    /// <summary>邊緣上有幾個弱點。</summary>
    /// <remarks>
    /// 邊緣上有幾個弱點。原理：強度不超過 MaxContrast。
    /// 用途：數邊緣上不夠清楚的像素。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.weak_count (Region, Image, 30, Count)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">最大對比。</param>
    /// <returns>弱點個數。</returns>
    public static double[] WeakCount(Region region, ImageBuffer image, double maxContrast) =>
        WeakCount(new[] { region }, image, maxContrast);

    /// <summary>留下邊緣上的弱點。</summary>
    /// <remarks>
    /// 留下邊緣上的弱點。原理：弱點定義與 weak_count 相同。整圈都清楚的物件不會留下。MaxContrast 不能是負的。
    /// 用途：把邊緣弱點畫出來。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.weak_edge (Region, Image, Weak, 30)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">差不超過這個值就算弱點。</param>
    /// <returns>有弱點的物件所留下的弱點像素。</returns>
    public static Region[] WeakEdge(IReadOnlyList<Region> regions, ImageBuffer image, double maxContrast)
    {
        EdgeWeakFacts facts = EdgeWeakSet(regions, image, maxContrast, true);
        return facts.Weak;
    }

    /// <summary>留下邊緣上的弱點。</summary>
    /// <remarks>
    /// 留下邊緣上的弱點。原理：沒有弱點的物件會略過。
    /// 用途：把邊緣弱點畫出來。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.weak_edge (Region, Image, Weak, 30)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">最大對比。</param>
    /// <returns>弱點像素。</returns>
    public static Region[] WeakEdge(Region region, ImageBuffer image, double maxContrast) =>
        WeakEdge(new[] { region }, image, maxContrast);

    /// <summary>留下整圈都清楚的物件。</summary>
    /// <remarks>
    /// 留下整圈都清楚的物件。原理：看最弱那一點，不是整圈平均。最弱強度加上 1e-9 仍達到 MinContrast 才留下。留下的是原來的物件。MinContrast 不能是負的。
    /// 用途：留下邊緣沒有斷掉的物件。用法：給物件、影像與最小對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_closed (Region, Image, Selected, 10)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="minContrast">最弱的地方也至少要差這麼多。</param>
    /// <returns>整圈都清楚的原來物件。</returns>
    public static Region[] SelectClosed(IReadOnlyList<Region> regions, ImageBuffer image, double minContrast)
    {
        double[] floor = EdgeFloor(regions, image);
        if (minContrast < 0)
            throw new ArgumentException("MinContrast 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (floor[i] + 1e-9 >= minContrast)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下整圈都清楚的物件。</summary>
    /// <remarks>
    /// 留下整圈都清楚的物件。原理：最弱點也要達到 MinContrast。
    /// 用途：留下邊緣沒有斷掉的物件。用法：給物件、影像與最小對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_closed (Region, Image, Selected, 10)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="minContrast">最小對比。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectClosed(Region region, ImageBuffer image, double minContrast) =>
        SelectClosed(new[] { region }, image, minContrast);

    /// <summary>留下邊緣有弱點的物件。</summary>
    /// <remarks>
    /// 留下邊緣有弱點的物件。原理：最弱那一點的差小於等於 MaxContrast 加 1e-9 就留下。0 表示有一點兩邊完全一樣。留下的是原來的整個物件。MaxContrast 不能是負的。
    /// 用途：留下邊緣有斷掉的物件。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_broken (Region, Image, Selected, 30)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">最弱的地方不超過這個值。</param>
    /// <returns>邊緣有弱點的原來物件。</returns>
    public static Region[] SelectBroken(IReadOnlyList<Region> regions, ImageBuffer image, double maxContrast)
    {
        double[] floor = EdgeFloor(regions, image);
        if (maxContrast < 0)
            throw new ArgumentException("MaxContrast 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (floor[i] <= maxContrast + 1e-9)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下邊緣有弱點的物件。</summary>
    /// <remarks>
    /// 留下邊緣有弱點的物件。原理：留下的是原來的整個物件。
    /// 用途：留下邊緣有斷掉的物件。用法：給物件、影像與最大對比。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_broken (Region, Image, Selected, 30)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxContrast">最大對比。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectBroken(Region region, ImageBuffer image, double maxContrast) =>
        SelectBroken(new[] { region }, image, maxContrast);

    /// <summary>物件裡有幾個像素落在這個灰階。</summary>
    /// <remarks>
    /// 物件裡有幾個像素落在這個灰階。原理：下限和上限都含在內，寫反了會自動對調。每個物件各自數。0 表示沒有像素落在這個範圍。彩色先轉成亮度。負的門檻可以，因為灰階本身不會是負的。
    /// 用途：數物件裡落在指定灰階範圍的像素。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.band_count (Region, Image, 100, 255, Count)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>每個物件落在範圍裡的像素數。</returns>
    public static double[] BandCount(IReadOnlyList<Region> regions, ImageBuffer image, double low, double high) =>
        BandSet(regions, image, low, high).Count;

    /// <summary>物件裡有幾個像素落在這個灰階。</summary>
    /// <remarks>
    /// 物件裡有幾個像素落在這個灰階。原理：上下限含在內，寫反了會對調。
    /// 用途：數物件裡落在指定灰階範圍的像素。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.band_count (Region, Image, 100, 255, Count)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>落在範圍裡的像素數。</returns>
    public static double[] BandCount(Region region, ImageBuffer image, double low, double high) =>
        BandCount(new[] { region }, image, low, high);

    /// <summary>合格像素佔物件多少。</summary>
    /// <remarks>
    /// 合格像素佔物件多少。原理：合格個數除以物件自己的像素。1 是整個物件都落在這個灰階，0 是完全沒有。上下限含在內，寫反了會對調。
    /// 用途：看物件有多少比例落在指定灰階。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.band_ratio (Region, Image, 100, 255, Ratio)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>每個物件的合格比例。</returns>
    public static double[] BandRatio(IReadOnlyList<Region> regions, ImageBuffer image, double low, double high) =>
        BandSet(regions, image, low, high).Ratio;

    /// <summary>合格像素佔物件多少。</summary>
    /// <remarks>
    /// 合格像素佔物件多少。原理：分母是物件自己的像素。
    /// 用途：看物件有多少比例落在指定灰階。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.band_ratio (Region, Image, 100, 255, Ratio)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>合格比例。</returns>
    public static double[] BandRatio(Region region, ImageBuffer image, double low, double high) =>
        BandRatio(new[] { region }, image, low, high);

    /// <summary>留下物件裡落在這個灰階的像素。</summary>
    /// <remarks>
    /// 留下物件裡落在這個灰階的像素。原理：同一個物件裡合格的像素仍算一個物件，中間可以有洞。完全沒有合格像素的物件不會留下。上下限含在內，寫反了會對調。
    /// 用途：把物件裡指定灰階的像素畫出來。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.band_region (Region, Image, Band, 100, 255)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>各物件落在範圍裡的像素。</returns>
    public static Region[] BandRegion(IReadOnlyList<Region> regions, ImageBuffer image, double low, double high)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            Region band = BandRegionOne(gray, region, low, high, i);
            if (band.Area > 0)
                kept.Add(band);
        }
        return kept.ToArray();
    }

    /// <summary>留下物件裡落在這個灰階的像素。</summary>
    /// <remarks>
    /// 留下物件裡落在這個灰階的像素。原理：沒有合格像素的物件會略過。
    /// 用途：把物件裡指定灰階的像素畫出來。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.band_region (Region, Image, Band, 100, 255)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>落在範圍裡的像素。</returns>
    public static Region[] BandRegion(Region region, ImageBuffer image, double low, double high) =>
        BandRegion(new[] { region }, image, low, high);

    /// <summary>留下合格比例夠高的物件。</summary>
    /// <remarks>
    /// 留下合格比例夠高的物件。原理：比例加上 1e-9 仍達到 MinRatio 才留下。留下的是原來的整個物件。MinRatio 不能是負的。上下限含在內，寫反了會對調。
    /// 用途：留下夠亮比例夠高的物件。用法：給物件、影像、灰階範圍與最小比例。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_band (Region, Image, Selected, 100, 255, 0.8)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <param name="minRatio">至少要佔物件的這個比例。</param>
    /// <returns>比例夠高的原來物件。</returns>
    public static Region[] SelectBand(IReadOnlyList<Region> regions, ImageBuffer image, double low, double high, double minRatio)
    {
        double[] ratio = BandRatio(regions, image, low, high);
        if (minRatio < 0)
            throw new ArgumentException("MinRatio 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (ratio[i] + 1e-9 >= minRatio)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下合格比例夠高的物件。</summary>
    /// <remarks>
    /// 留下合格比例夠高的物件。原理：留下的是原來的整個物件。
    /// 用途：留下夠亮比例夠高的物件。用法：給物件、影像、灰階範圍與最小比例。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_band (Region, Image, Selected, 100, 255, 0.8)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <param name="minRatio">最小比例。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectBand(Region region, ImageBuffer image, double low, double high, double minRatio) =>
        SelectBand(new[] { region }, image, low, high, minRatio);

    /// <summary>物件裡最亮的那一點。</summary>
    /// <remarks>
    /// 物件裡最亮的那一點。原理：一樣亮時留列最小、再來行最小的。座標是列、行，從 0 起算。每個物件一點。整個物件同一個灰階時，這一點就是掃描到的第一個物件像素。彩色先轉成亮度。
    /// 用途：找出物件裡最亮點的位置與灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.bright_point (Region, Image, Row, Column, Gray)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件最亮點的列、行與灰階。</returns>
    public static (double[] Row, double[] Column, double[] Gray) BrightPoint(IReadOnlyList<Region> regions, ImageBuffer image) =>
        ExtremeSet(regions, image, true);

    /// <summary>物件裡最亮的那一點。</summary>
    /// <remarks>
    /// 物件裡最亮的那一點。原理：同分留列最小、再來行最小的。
    /// 用途：找出物件裡最亮點的位置與灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.bright_point (Region, Image, Row, Column, Gray)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最亮點的列、行與灰階。</returns>
    public static (double[] Row, double[] Column, double[] Gray) BrightPoint(Region region, ImageBuffer image) =>
        BrightPoint(new[] { region }, image);

    /// <summary>物件裡最暗的那一點。</summary>
    /// <remarks>
    /// 物件裡最暗的那一點。原理：一樣暗時留列最小、再來行最小的。整個物件同一個灰階時，最暗點和最亮點是同一點。座標是列、行，從 0 起算。
    /// 用途：找出物件裡最暗點的位置與灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.dark_point (Region, Image, Row, Column, Gray)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件最暗點的列、行與灰階。</returns>
    public static (double[] Row, double[] Column, double[] Gray) DarkPoint(IReadOnlyList<Region> regions, ImageBuffer image) =>
        ExtremeSet(regions, image, false);

    /// <summary>物件裡最暗的那一點。</summary>
    /// <remarks>
    /// 物件裡最暗的那一點。原理：同分留列最小、再來行最小的。
    /// 用途：找出物件裡最暗點的位置與灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.dark_point (Region, Image, Row, Column, Gray)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最暗點的列、行與灰階。</returns>
    public static (double[] Row, double[] Column, double[] Gray) DarkPoint(Region region, ImageBuffer image) =>
        DarkPoint(new[] { region }, image);

    /// <summary>留下物件裡最亮的像素。</summary>
    /// <remarks>
    /// 留下物件裡最亮的像素。原理：只留等於這個物件最大灰階的像素。整個物件一樣亮時，就是整個物件。一樣亮的點全部留下，不只是第一點。每個物件各自看。彩色先轉成亮度。
    /// 用途：把物件裡最亮的像素畫出來。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.peak_region (Region, Image, Peak)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>各物件最亮的像素。</returns>
    public static Region[] PeakRegion(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var kept = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            kept[i] = PeakRegionOne(gray, region, i);
        }
        return kept;
    }

    /// <summary>留下物件裡最亮的像素。</summary>
    /// <remarks>
    /// 留下物件裡最亮的像素。原理：一樣亮的點全部留下。
    /// 用途：把物件裡最亮的像素畫出來。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.peak_region (Region, Image, Peak)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>最亮的像素。</returns>
    public static Region[] PeakRegion(Region region, ImageBuffer image) =>
        PeakRegion(new[] { region }, image);

    /// <summary>留下灰階很均勻的物件。</summary>
    /// <remarks>
    /// 留下灰階很均勻的物件。原理：每個物件各自看最亮減最暗。差距小於等於 MaxSpan 加 1e-9 才留下。0 是整個物件同一個灰階。留下的是原來的整個物件。MaxSpan 不能是負的。
    /// 用途：留下灰階幾乎一樣的物件。用法：給物件、影像與最大跨距。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_uniform (Region, Image, Selected, 0)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxSpan">最亮和最暗最多差這麼多。</param>
    /// <returns>灰階夠均勻的原來物件。</returns>
    public static Region[] SelectUniform(IReadOnlyList<Region> regions, ImageBuffer image, double maxSpan)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var spans = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.GraySpanNative(gray, region, out double low, out double high);
            if (code == -99)
                code = GraySpanManaged(gray, region, out low, out high);
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code != 0)
                throw new ArgumentException("無法計算灰階跨距");
            spans[i] = high - low;
        }
        if (maxSpan < 0)
            throw new ArgumentException("MaxSpan 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (spans[i] <= maxSpan + 1e-9)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下灰階很均勻的物件。</summary>
    /// <remarks>
    /// 留下灰階很均勻的物件。原理：0 是整個物件同一個灰階。
    /// 用途：留下灰階幾乎一樣的物件。用法：給物件、影像與最大跨距。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_uniform (Region, Image, Selected, 0)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="maxSpan">最大跨距。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectUniform(Region region, ImageBuffer image, double maxSpan) =>
        SelectUniform(new[] { region }, image, maxSpan);

    /// <summary>物件主要是哪個灰階。</summary>
    /// <remarks>
    /// 物件主要是哪個灰階。原理：數出現最多次的灰階，不是最亮的那一點。兩種灰階一樣多時，留較暗的那個。彩色先轉成亮度。
    /// 用途：看物件主要落在哪個灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_mode (Region, Image, Gray)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件出現最多次的灰階。</returns>
    public static double[] GrayMode(IReadOnlyList<Region> regions, ImageBuffer image) =>
        ModeSet(regions, image).Mode;

    /// <summary>物件主要是哪個灰階。</summary>
    /// <remarks>
    /// 物件主要是哪個灰階。原理：一樣多時留較暗的。
    /// 用途：看物件主要落在哪個灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_mode (Region, Image, Gray)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>出現最多次的灰階。</returns>
    public static double[] GrayMode(Region region, ImageBuffer image) =>
        GrayMode(new[] { region }, image);

    /// <summary>主要灰階佔了幾個像素。</summary>
    /// <remarks>
    /// 主要灰階佔了幾個像素。原理：和 gray_mode 是同一種灰階。一個結果也是 tuple。
    /// 用途：看主要灰階有幾個像素。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_count (Region, Image, Count)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件主要灰階的像素數。</returns>
    public static double[] ModeCount(IReadOnlyList<Region> regions, ImageBuffer image) =>
        ModeSet(regions, image).Count;

    /// <summary>主要灰階佔了幾個像素。</summary>
    /// <remarks>
    /// 主要灰階佔了幾個像素。原理：和 gray_mode 是同一種灰階。
    /// 用途：看主要灰階有幾個像素。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_count (Region, Image, Count)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>主要灰階的像素數。</returns>
    public static double[] ModeCount(Region region, ImageBuffer image) =>
        ModeCount(new[] { region }, image);

    /// <summary>主要灰階佔物件多少。</summary>
    /// <remarks>
    /// 主要灰階佔物件多少。原理：主要個數除以物件自己的像素。1 是整個物件同一個灰階。
    /// 用途：看主要灰階佔物件的比例。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_ratio (Region, Image, Ratio)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件主要灰階的比例。</returns>
    public static double[] ModeRatio(IReadOnlyList<Region> regions, ImageBuffer image) =>
        ModeSet(regions, image).Ratio;

    /// <summary>主要灰階佔物件多少。</summary>
    /// <remarks>
    /// 主要灰階佔物件多少。原理：分母是物件自己的像素。
    /// 用途：看主要灰階佔物件的比例。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_ratio (Region, Image, Ratio)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>主要灰階的比例。</returns>
    public static double[] ModeRatio(Region region, ImageBuffer image) =>
        ModeRatio(new[] { region }, image);

    /// <summary>第二多的是哪個灰階。</summary>
    /// <remarks>
    /// 第二多的是哪個灰階。原理：比的是個數，不是灰階的大小。一樣多時留較暗的。只有一種灰階時，個數是 0，灰階仍回傳那一個，才不會和黑色搞混。
    /// 用途：看物件第二常見的灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.second_mode (Region, Image, Gray, Count)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件次眾數的灰階與個數。</returns>
    public static (double[] Gray, double[] Count) SecondMode(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        ModeFacts facts = ModeSet(regions, image);
        return (facts.Second, facts.SecondCount);
    }

    /// <summary>第二多的是哪個灰階。</summary>
    /// <remarks>
    /// 第二多的是哪個灰階。原理：只有一種灰階時個數是 0。
    /// 用途：看物件第二常見的灰階。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.second_mode (Region, Image, Gray, Count)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>次眾數的灰階與個數。</returns>
    public static (double[] Gray, double[] Count) SecondMode(Region region, ImageBuffer image) =>
        SecondMode(new[] { region }, image);

    /// <summary>兩種主要灰階差多少。</summary>
    /// <remarks>
    /// 兩種主要灰階差多少。原理：第二種灰階減主要灰階。正的表示第二種比較亮。只有一種灰階時是 0。
    /// 用途：看兩種主要灰階差多少。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_gap (Region, Image, Gap)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>每個物件的灰階差。</returns>
    public static double[] ModeGap(IReadOnlyList<Region> regions, ImageBuffer image) =>
        ModeSet(regions, image).Gap;

    /// <summary>兩種主要灰階差多少。</summary>
    /// <remarks>
    /// 兩種主要灰階差多少。原理：只有一種灰階時是 0。
    /// 用途：看兩種主要灰階差多少。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_gap (Region, Image, Gap)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>灰階差。</returns>
    public static double[] ModeGap(Region region, ImageBuffer image) =>
        ModeGap(new[] { region }, image);

    /// <summary>留下主要灰階的像素。</summary>
    /// <remarks>
    /// 留下主要灰階的像素。原理：等於 gray_mode 的那些像素。兩種一樣多時，留較暗的那一種。整個物件同一個灰階時，就是整個物件。
    /// 用途：把主要灰階的像素畫出來。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_region (Region, Image, Main)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>各物件主要灰階的像素。</returns>
    public static Region[] ModeRegion(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var kept = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            kept[i] = ModeRegionOne(gray, region, i);
        }
        return kept;
    }

    /// <summary>留下主要灰階的像素。</summary>
    /// <remarks>
    /// 留下主要灰階的像素。原理：兩種一樣多時留較暗的那一種。
    /// 用途：把主要灰階的像素畫出來。用法：給物件與灰階影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mode_region (Region, Image, Main)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>主要灰階的像素。</returns>
    public static Region[] ModeRegion(Region region, ImageBuffer image) =>
        ModeRegion(new[] { region }, image);

    /// <summary>留下主要灰階在這個範圍的物件。</summary>
    /// <remarks>
    /// 留下主要灰階在這個範圍的物件。原理：看的是出現最多次的灰階，不是平均，也不是最亮。下限和上限含在內，寫反了會自動對調。留下的是原來的整個物件。
    /// 用途：留下主要灰階落在指定範圍的物件。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_mode (Region, Image, Selected, 150, 255)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>主要灰階落在範圍裡的原來物件。</returns>
    public static Region[] SelectMode(IReadOnlyList<Region> regions, ImageBuffer image, double low, double high)
    {
        double[] mode = GrayMode(regions, image);
        BandOrder(ref low, ref high);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (mode[i] >= low && mode[i] <= high)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下主要灰階在這個範圍的物件。</summary>
    /// <remarks>
    /// 留下主要灰階在這個範圍的物件。原理：上下限含在內，寫反了會對調。
    /// 用途：留下主要灰階落在指定範圍的物件。用法：給物件、影像與灰階下限、上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_mode (Region, Image, Selected, 150, 255)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="low">灰階下限，含。</param>
    /// <param name="high">灰階上限，含。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectMode(Region region, ImageBuffer image, double low, double high) =>
        SelectMode(new[] { region }, image, low, high);

    /// <summary>留下灰階混在一起的物件。</summary>
    /// <remarks>
    /// 留下灰階混在一起的物件。原理：第二多的灰階個數加上 1e-9 仍達到 MinCount 才留下。1 表示只要有第二種就算。0 會全部留下。整個物件同一個灰階時不會留下。留下的是原來的整個物件。MinCount 不能是負的。
    /// 用途：留下有兩種主要灰階的物件。用法：給物件、影像與最少個數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_mixed (Region, Image, Selected, 1)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="minCount">第二種至少要有幾個像素。</param>
    /// <returns>灰階混在一起的原來物件。</returns>
    public static Region[] SelectMixed(IReadOnlyList<Region> regions, ImageBuffer image, double minCount)
    {
        double[] second = SecondMode(regions, image).Count;
        if (minCount < 0)
            throw new ArgumentException("MinCount 不能是負的");
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (second[i] + 1e-9 >= minCount)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下灰階混在一起的物件。</summary>
    /// <remarks>
    /// 留下灰階混在一起的物件。原理：整個物件同一個灰階時不會留下。
    /// 用途：留下有兩種主要灰階的物件。用法：給物件、影像與最少個數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_mixed (Region, Image, Selected, 1)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="minCount">最少個數。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectMixed(Region region, ImageBuffer image, double minCount) =>
        SelectMixed(new[] { region }, image, minCount);

    static Region[] GrayHalfSet(IReadOnlyList<Region> regions, ImageBuffer image, bool dark)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            Region half;
            int capacity = region.Width * region.Height;
            var rows = new int[capacity];
            var columns = new int[capacity];
            var lengths = new int[capacity];
            int code = NativeCore.GrayHalfNative(gray, region, dark, rows, columns, lengths, out int count);
            if (code == -99)
            {
                code = GrayHalfManaged(gray, region, dark, out half);
                if (code == 1)
                    throw new ArgumentException($"第 {i + 1} 個物件是空的");
                if (half.Area > 0)
                    kept.Add(half);
                continue;
            }
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code != 0)
                throw new ArgumentException("無法切開亮暗半邊");
            if (count > 0)
            {
                Array.Resize(ref rows, count);
                Array.Resize(ref columns, count);
                Array.Resize(ref lengths, count);
                kept.Add(new Region(region.Width, region.Height, rows, columns, lengths));
            }
        }
        return kept.ToArray();
    }

    static double[] EdgeContrastSet(IReadOnlyList<Region> regions, ImageBuffer image, bool absolute)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var values = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.EdgeContrastNative(gray, region, out double contrast);
            if (code == -99)
                code = EdgeContrastManaged(gray, region, out contrast);
            ThrowEdgeCode(code, i, "無法計算邊緣對比", false);
            values[i] = absolute ? Math.Abs(contrast) : contrast;
        }
        return values;
    }

    static double[] EdgeMeanSet(IReadOnlyList<Region> regions, ImageBuffer image, bool inner)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var values = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.EdgeMeansNative(gray, region, out double innerMean, out double outerMean);
            if (code == -99)
                code = EdgeMeansManaged(gray, region, out innerMean, out outerMean, null, null);
            ThrowEdgeCode(code, i, "無法計算內外圈灰階", false);
            values[i] = inner ? innerMean : outerMean;
        }
        return values;
    }

    static EdgeSpotFacts EdgeSpotSet(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var spots = new EdgeSpotFacts
        {
            Signed = new double[regions.Count],
            Floor = new double[regions.Count],
            Row = new double[regions.Count],
            Column = new double[regions.Count],
            Side = new string[regions.Count],
        };
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.EdgeSpotNative(
                gray, region, out double signedDiff, out double floor, out double row, out double column, out int side);
            if (code == -99)
                code = EdgeSpotManaged(gray, region, out signedDiff, out floor, out row, out column, out side);
            ThrowEdgeCode(code, i, "無法計算最弱邊緣點", true);
            if ((uint)side >= (uint)EdgeSpotSides.Length)
                throw new ArgumentException("無法計算最弱邊緣點");
            spots.Signed[i] = signedDiff;
            spots.Floor[i] = floor;
            spots.Row[i] = row;
            spots.Column[i] = column;
            spots.Side[i] = EdgeSpotSides[side];
        }
        return spots;
    }

    static EdgeWeakFacts EdgeWeakSet(IReadOnlyList<Region> regions, ImageBuffer image, double maxContrast, bool keepWeak)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var facts = new EdgeWeakFacts
        {
            Count = new double[regions.Count],
            Weak = Array.Empty<Region>(),
        };
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int capacity = region.Width * region.Height;
            int[]? rows = keepWeak ? new int[capacity] : null;
            int[]? columns = keepWeak ? new int[capacity] : null;
            int[]? lengths = keepWeak ? new int[capacity] : null;
            int code = NativeCore.EdgeWeakNative(
                gray, region, maxContrast, out double weakCount, out double floor,
                rows, columns, lengths, out int runCount);
            Region weak;
            if (code == -99)
            {
                code = EdgeWeakManaged(gray, region, maxContrast, out weakCount, out floor, out weak);
            }
            else if (code == 0 && keepWeak && runCount > 0)
            {
                Array.Resize(ref rows!, runCount);
                Array.Resize(ref columns!, runCount);
                Array.Resize(ref lengths!, runCount);
                weak = new Region(region.Width, region.Height, rows!, columns!, lengths!);
            }
            else
                weak = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
            ThrowEdgeCode(code, i, "無法計算邊緣弱點", true);
            facts.Count[i] = weakCount;
            if (keepWeak && weak.Area > 0)
                kept.Add(weak);
        }
        if (maxContrast < 0)
            throw new ArgumentException("MaxContrast 不能是負的");
        facts.Weak = kept.ToArray();
        return facts;
    }

    static BandFacts BandSet(IReadOnlyList<Region> regions, ImageBuffer image, double low, double high)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var facts = new BandFacts
        {
            Count = new double[regions.Count],
            Ratio = new double[regions.Count],
        };
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.BandCountNative(gray, region, low, high, out double count, out double area);
            if (code == -99)
                code = BandCountManaged(gray, region, low, high, out count, out area);
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code != 0)
                throw new ArgumentException("無法計算灰階頻帶");
            facts.Count[i] = count;
            facts.Ratio[i] = count / area;
        }
        return facts;
    }

    static Region BandRegionOne(byte[] gray, Region region, double low, double high, int index)
    {
        int capacity = region.Width * region.Height;
        var rows = new int[capacity];
        var columns = new int[capacity];
        var lengths = new int[capacity];
        int code = NativeCore.BandRegionNative(gray, region, low, high, rows, columns, lengths, out int count);
        Region band;
        if (code == -99)
            code = BandRegionManaged(gray, region, low, high, out band);
        else if (code == 0 && count > 0)
        {
            Array.Resize(ref rows, count);
            Array.Resize(ref columns, count);
            Array.Resize(ref lengths, count);
            band = new Region(region.Width, region.Height, rows, columns, lengths);
        }
        else
            band = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (code == 1)
            throw new ArgumentException($"第 {index + 1} 個物件是空的");
        if (code != 0)
            throw new ArgumentException("無法取出灰階頻帶");
        return band;
    }

    static (double[] Row, double[] Column, double[] Gray) ExtremeSet(IReadOnlyList<Region> regions, ImageBuffer image, bool bright)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var rows = new double[regions.Count];
        var columns = new double[regions.Count];
        var values = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.GrayExtremeNative(gray, region, bright, out double row, out double column, out double value);
            if (code == -99)
                code = GrayExtremeManaged(gray, region, bright, out row, out column, out value);
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code != 0)
                throw new ArgumentException(bright ? "無法找出最亮點" : "無法找出最暗點");
            rows[i] = row;
            columns[i] = column;
            values[i] = value;
        }
        return (rows, columns, values);
    }

    static Region PeakRegionOne(byte[] gray, Region region, int index)
    {
        int capacity = region.Width * region.Height;
        var rows = new int[capacity];
        var columns = new int[capacity];
        var lengths = new int[capacity];
        int code = NativeCore.PeakRegionNative(gray, region, rows, columns, lengths, out int count);
        Region peak;
        if (code == -99)
            code = PeakRegionManaged(gray, region, out peak);
        else if (code == 0 && count > 0)
        {
            Array.Resize(ref rows, count);
            Array.Resize(ref columns, count);
            Array.Resize(ref lengths, count);
            peak = new Region(region.Width, region.Height, rows, columns, lengths);
        }
        else
            peak = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (code == 1)
            throw new ArgumentException($"第 {index + 1} 個物件是空的");
        if (code != 0)
            throw new ArgumentException("無法取出最亮像素");
        return peak;
    }

    static Region ModeRegionOne(byte[] gray, Region region, int index)
    {
        int capacity = region.Width * region.Height;
        var rows = new int[capacity];
        var columns = new int[capacity];
        var lengths = new int[capacity];
        int code = NativeCore.ModeRegionNative(gray, region, rows, columns, lengths, out int count);
        Region main;
        if (code == -99)
            code = ModeRegionManaged(gray, region, out main);
        else if (code == 0 && count > 0)
        {
            Array.Resize(ref rows, count);
            Array.Resize(ref columns, count);
            Array.Resize(ref lengths, count);
            main = new Region(region.Width, region.Height, rows, columns, lengths);
        }
        else
            main = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (code == 1)
            throw new ArgumentException($"第 {index + 1} 個物件是空的");
        if (code != 0)
            throw new ArgumentException("無法取出主要灰階像素");
        return main;
    }

    static ModeFacts ModeSet(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        byte[] gray = GrayImageBytes(regions, image);
        var facts = new ModeFacts
        {
            Mode = new double[regions.Count],
            Count = new double[regions.Count],
            Ratio = new double[regions.Count],
            Second = new double[regions.Count],
            SecondCount = new double[regions.Count],
            Gap = new double[regions.Count],
        };
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.GrayModesNative(
                gray, region, out double mode, out double count, out double second, out double secondCount, out double area);
            if (code == -99)
                code = GrayModesManaged(gray, region, out mode, out count, out second, out secondCount, out area);
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code != 0)
                throw new ArgumentException("無法計算灰階眾數");
            facts.Mode[i] = mode;
            facts.Count[i] = count;
            facts.Ratio[i] = count / area;
            facts.Second[i] = second;
            facts.SecondCount[i] = secondCount;
            facts.Gap[i] = secondCount == 0 ? 0 : second - mode;
        }
        return facts;
    }

    static void ThrowEdgeCode(int code, int index, string fallback, bool spot)
    {
        if (code == 1)
            throw new ArgumentException($"第 {index + 1} 個物件是空的");
        if (code == 2)
            throw new ArgumentException(spot
                ? $"第 {index + 1} 個物件沒有外側可比較"
                : $"第 {index + 1} 個物件貼滿影像，沒有外側可比較");
        if (code != 0)
            throw new ArgumentException(fallback);
    }

    static byte[] GrayImageBytes(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Width != image.Width || region.Height != image.Height)
                throw new ArgumentException("區域和影像的尺寸要相同");
        }
        return image.GrayBytes();
    }

    sealed class EdgeWeakFacts
    {
        public double[] Count = Array.Empty<double>();
        public Region[] Weak = Array.Empty<Region>();
    }

    sealed class BandFacts
    {
        public double[] Count = Array.Empty<double>();
        public double[] Ratio = Array.Empty<double>();
    }

    sealed class ModeFacts
    {
        public double[] Mode = Array.Empty<double>();
        public double[] Count = Array.Empty<double>();
        public double[] Ratio = Array.Empty<double>();
        public double[] Second = Array.Empty<double>();
        public double[] SecondCount = Array.Empty<double>();
        public double[] Gap = Array.Empty<double>();
    }

    sealed class EdgeSpotFacts
    {
        public double[] Signed = Array.Empty<double>();
        public double[] Floor = Array.Empty<double>();
        public double[] Row = Array.Empty<double>();
        public double[] Column = Array.Empty<double>();
        public string[] Side = Array.Empty<string>();
    }

    sealed class GrayFactSet
    {
        public double[] DRow = Array.Empty<double>();
        public double[] DColumn = Array.Empty<double>();
        public double[] Distance = Array.Empty<double>();
        public double[] Balance = Array.Empty<double>();
        public double[] Phi = Array.Empty<double>();
        public string[] Side = Array.Empty<string>();

        public static GrayFactSet Build(IReadOnlyList<Region> regions, ImageBuffer image)
        {
            byte[] gray = GrayImageBytes(regions, image);
            var facts = new GrayFactSet
            {
                DRow = new double[regions.Count],
                DColumn = new double[regions.Count],
                Distance = new double[regions.Count],
                Balance = new double[regions.Count],
                Phi = new double[regions.Count],
                Side = new string[regions.Count],
            };
            for (int i = 0; i < regions.Count; i++)
            {
                Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
                int code = NativeCore.GrayFactsNative(
                    gray, region,
                    out double drow, out double dcol, out double distance, out double balance, out double phi,
                    out int side, out _, out _);
                if (code == -99)
                    code = GrayFactsManaged(gray, region, out drow, out dcol, out distance, out balance, out phi, out side, out _, out _);
                if (code == 1)
                    throw new ArgumentException($"第 {i + 1} 個物件是空的");
                if (code != 0)
                    throw new ArgumentException("無法計算亮度偏移");
                facts.DRow[i] = drow;
                facts.DColumn[i] = dcol;
                facts.Distance[i] = distance;
                facts.Balance[i] = balance;
                facts.Phi[i] = phi;
                facts.Side[i] = GraySideNames[side];
            }
            return facts;
        }
    }

    /// <summary>長軸朝哪。</summary>
    /// <remarks>
    /// 長軸朝哪。原理：用像素的二次矩，和 orientation_region、elliptic_axis 的角度相同。0 沿著行往右，正角度在畫面上順時針，直的是 1.5708。範圍在 -π/2 到 π/2 弳度。接近正方形時角度會落在 0，不代表它是橫的，請看 major_ratio。空區域或空物件會失敗。投影與挑端點走純量，對齊逐點掃描的次序。
    /// 用途：讀每個物件的主方向。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.major_phi (Regions, Phi)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的長軸角度，弳度。</returns>
    public static double[] MajorPhi(IReadOnlyList<Region> regions) => AxisFacts(regions).Phi;

    /// <summary>長軸朝哪。</summary>
    /// <remarks>
    /// 長軸朝哪。原理：橫條是 0，直條是 1.5708。接近正方形時角度會落在 0。
    /// 用途：讀一個物件的主方向。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.major_phi (Region, Phi)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>長軸角度，弳度。</returns>
    public static double[] MajorPhi(Region region) => MajorPhi(new[] { region });

    /// <summary>沿著長軸有多長。</summary>
    /// <remarks>
    /// 沿著長軸有多長。原理：兩端像素中心在長軸上的投影距離再加 1。橫向 20 個像素、厚 5 的長條，長度是 20。斜的物件會帶小數。單像素是 1。空區域或空物件會失敗。
    /// 用途：讀每個物件沿著長軸的長度。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.major_length (Regions, Length)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的長軸長度。</returns>
    public static double[] MajorLength(IReadOnlyList<Region> regions) => AxisFacts(regions).Major;

    /// <summary>沿著長軸有多長。</summary>
    /// <remarks>
    /// 沿著長軸有多長。原理：兩端像素中心的距離再加 1。單像素是 1。
    /// 用途：讀一個物件沿著長軸的長度。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.major_length (Region, Length)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>長軸長度。</returns>
    public static double[] MajorLength(Region region) => MajorLength(new[] { region });

    /// <summary>沿著短軸有多厚。</summary>
    /// <remarks>
    /// 沿著短軸有多厚。原理：和 major_length 同一把尺，只是換成短軸。厚 5 的長條是 5。單像素與一條線是 1，不會是 0。空區域或空物件會失敗。
    /// 用途：讀每個物件沿著短軸的厚度。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.minor_length (Regions, Length)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的短軸厚度。</returns>
    public static double[] MinorLength(IReadOnlyList<Region> regions) => AxisFacts(regions).Minor;

    /// <summary>沿著短軸有多厚。</summary>
    /// <remarks>
    /// 沿著短軸有多厚。原理：厚 5 的長條是 5。一條線是 1。
    /// 用途：讀一個物件沿著短軸的厚度。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.minor_length (Region, Length)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>短軸厚度。</returns>
    public static double[] MinorLength(Region region) => MinorLength(new[] { region });

    /// <summary>長軸是短軸的幾倍。</summary>
    /// <remarks>
    /// 長軸是短軸的幾倍。原理：major_length 除以 minor_length。正方形是 1。20×5 的長條是 4。接近 1 時長軸不可靠。短軸至少是 1，所以比值一定算得出來。空區域或空物件會失敗。
    /// 用途：判斷物件細不細長。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.major_ratio (Regions, Ratio)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的長除以厚。</returns>
    public static double[] MajorRatio(IReadOnlyList<Region> regions) => AxisFacts(regions).Ratio;

    /// <summary>長軸是短軸的幾倍。</summary>
    /// <remarks>
    /// 長軸是短軸的幾倍。原理：正方形是 1。接近 1 時長軸不可靠。
    /// 用途：判斷一個物件細不細長。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.major_ratio (Region, Ratio)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>長除以厚。</returns>
    public static double[] MajorRatio(Region region) => MajorRatio(new[] { region });

    /// <summary>長軸的兩個端點。</summary>
    /// <remarks>
    /// 長軸的兩個端點。原理：端點落在物件上。投影落在同一頭、差在 1e-6 以內的像素裡，留離軸線最近的；再同分就留列較小、然後行較小的。先給較上面的端點，同一列再給較左邊的。座標是整數像素，本來就在影像裡。空區域或空物件會失敗。
    /// 用途：讀每個物件長軸的兩端。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.axis_ends (Regions, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件兩端的列與行。</returns>
    public static (double[] Row1, double[] Column1, double[] Row2, double[] Column2) AxisEnds(IReadOnlyList<Region> regions)
    {
        AxisFactSet facts = AxisFacts(regions);
        return (facts.Row1, facts.Column1, facts.Row2, facts.Column2);
    }

    /// <summary>長軸的兩個端點。</summary>
    /// <remarks>
    /// 長軸的兩個端點。原理：先給較上面的端點，同一列再給較左邊的。
    /// 用途：讀一個物件長軸的兩端。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.axis_ends (Region, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>兩端的列與行。</returns>
    public static (double[] Row1, double[] Column1, double[] Row2, double[] Column2) AxisEnds(Region region) =>
        AxisEnds(new[] { region });

    /// <summary>留下長軸上的那一層像素。</summary>
    /// <remarks>
    /// 留下長軸上的那一層像素。原理：每個物件留離長軸最近、距離差在 1e-6 以內的那一層。橫條是中間那一列，直條是中間那一行。正方形會留下中間的兩列。單像素留下自己。這不是另外畫一條線，像素本來就在物件上。空區域或空物件會失敗。
    /// 用途：把長軸畫成區域。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.axis_region (Regions, Axis)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>各物件長軸上的像素。</returns>
    public static Region[] AxisRegion(IReadOnlyList<Region> regions)
    {
        AxisNeed(regions);
        var kept = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            kept[i] = AxisRegionOne(region, i);
        }
        return kept;
    }

    /// <summary>留下長軸上的那一層像素。</summary>
    /// <remarks>
    /// 留下長軸上的那一層像素。原理：橫條是中間那一列。正方形會留下中間的兩列。
    /// 用途：把長軸畫成區域。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.axis_region (Region, Axis)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>長軸上的像素。</returns>
    public static Region[] AxisRegion(Region region) => AxisRegion(new[] { region });

    /// <summary>依長軸方向留下物件。</summary>
    /// <remarks>
    /// 依長軸方向留下物件。原理：horizontal 離 0 度在 Tolerance 以內，vertical 離 90 度在 Tolerance 以內，diagonal 是兩邊都超過。比較時加上 1e-9 弳度。Tolerance 的單位是度，預設 15。Direction 只能是 horizontal、vertical 或 diagonal，大小寫都可以。接近正方形時角度會是 0，要先看 major_ratio。留下的是原來的物件。Direction 與負的 Tolerance 會先檢查，空區域在這之後才失敗。
    /// 用途：留下朝指定方向的物件。用法：給物件、方向與允許差幾度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_axis (Regions, Selected, 'horizontal', 15)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="direction">要留的方向。</param>
    /// <param name="tolerance">允許差幾度。</param>
    /// <returns>方向符合的原來物件。</returns>
    public static Region[] SelectAxis(IReadOnlyList<Region> regions, string direction, double tolerance)
    {
        string kind = AxisDirection(direction);
        if (tolerance < 0)
            throw new ArgumentException("Tolerance 不能是負的");
        double limit = tolerance * Math.PI / 180.0;
        AxisFactSet facts = AxisFacts(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (AxisMatch(facts.Phi[i], kind, limit))
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>依長軸方向留下物件。</summary>
    /// <remarks>
    /// 依長軸方向留下物件。原理：Tolerance 的單位是度。diagonal 是既不水平也不垂直。
    /// 用途：留下朝指定方向的物件。用法：給物件、方向與允許差幾度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_axis (Region, Selected, 'horizontal', 15)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="direction">要留的方向。</param>
    /// <param name="tolerance">允許差幾度。</param>
    /// <returns>方向符合的物件。</returns>
    public static Region[] SelectAxis(Region region, string direction, double tolerance) =>
        SelectAxis(new[] { region }, direction, tolerance);

    /// <summary>留下夠細長的物件。</summary>
    /// <remarks>
    /// 留下夠細長的物件。原理：major_ratio 加上 1e-9 仍達到 MinRatio 才留下。2 表示至少是兩倍長。正方形是 1，不會留下。0 會全部留下。留下的是原來的物件。MinRatio 不能是負的，這項檢查在空區域之前。
    /// 用途：留下夠細長的物件。用法：給物件與最少倍數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_long (Regions, Selected, 2)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="minRatio">長至少是厚的幾倍。</param>
    /// <returns>夠細長的原來物件。</returns>
    public static Region[] SelectLong(IReadOnlyList<Region> regions, double minRatio)
    {
        if (minRatio < 0)
            throw new ArgumentException("MinRatio 不能是負的");
        AxisFactSet facts = AxisFacts(regions);
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (facts.Ratio[i] + 1e-9 >= minRatio)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>留下夠細長的物件。</summary>
    /// <remarks>
    /// 留下夠細長的物件。原理：正方形是 1，不會留下。
    /// 用途：留下夠細長的物件。用法：給物件與最少倍數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_long (Region, Selected, 2)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="minRatio">長至少是厚的幾倍。</param>
    /// <returns>夠細長的物件。</returns>
    public static Region[] SelectLong(Region region, double minRatio) =>
        SelectLong(new[] { region }, minRatio);

    /// <summary>區域的中央矩。</summary>
    /// <remarks>
    /// 區域的中央矩。原理：先減掉這個物件的重心。輸出順序是 Mu20、Mu02、Mu11。Mu20 是行座標的平方和，對應 moments_region_2nd 的 M02。Mu02 是列座標的平方和，對應 M20。Mu11 是兩者相乘的和，對應 M11。左上角 2×2 的方塊，Mu20 和 Mu02 都是 1，Mu11 是 0。單像素三個值都是 0。空物件會略過，不佔位置。沒有物件時得到空陣列。矩的加總走純量，對齊逐點次序。
    /// 用途：讀每個非空物件的中央二階矩。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_central (Regions, Mu20, Mu02, Mu11)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個非空物件的 Mu20、Mu02 與 Mu11。</returns>
    public static (double[] Mu20, double[] Mu02, double[] Mu11) MomentsRegionCentral(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var mu20 = new List<double>();
        var mu02 = new List<double>();
        var mu11 = new List<double>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.MomentsCentralNative(region, out double one20, out double one02, out double one11);
            if (code == -99)
            {
                if (region.Area <= 0)
                    continue;
                MomentsCentralManaged(region, out one20, out one02, out one11);
                code = 0;
            }
            if (code == 1)
                continue;
            if (code != 0)
                throw new ArgumentException("無法計算中央矩");
            mu20.Add(one20);
            mu02.Add(one02);
            mu11.Add(one11);
        }
        return (mu20.ToArray(), mu02.ToArray(), mu11.ToArray());
    }

    /// <summary>區域的中央矩。</summary>
    /// <remarks>
    /// 區域的中央矩。原理：Mu20 是行的平方和，Mu02 是列的平方和。2×2 方塊是 1、1、0。空物件得到空陣列。
    /// 用途：讀一個物件的中央二階矩。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_central (Region, Mu20, Mu02, Mu11)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>Mu20、Mu02 與 Mu11。</returns>
    public static (double[] Mu20, double[] Mu02, double[] Mu11) MomentsRegionCentral(Region region) =>
        MomentsRegionCentral(new[] { region });

    /// <summary>區域的二階不變矩。</summary>
    /// <remarks>
    /// 區域的二階不變矩。原理：先取中央矩。I1 是 μ20＋μ02。I2 是 (μ20−μ02) 的平方加 4×μ11 的平方。平移不改變這兩個數。2×2 方塊的 I1 是 2，I2 是 0。單像素與空物件兩個值都是 0，但仍佔一個位置。沒有物件時得到空陣列。矩的加總走純量，對齊逐點次序。
    /// 用途：讀每個物件的二階不變矩。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_2nd_invar (Regions, I1, I2)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的 I1 與 I2。</returns>
    public static (double[] I1, double[] I2) MomentsRegion2ndInvar(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var first = new double[regions.Count];
        var second = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.MomentsInvarNative(region, out first[i], out second[i]);
            if (code == -99)
            {
                MomentsInvarManaged(region, out first[i], out second[i]);
                code = 0;
            }
            if (code != 0)
                throw new ArgumentException("無法計算二階不變矩");
        }
        return (first, second);
    }

    /// <summary>區域的二階不變矩。</summary>
    /// <remarks>
    /// 區域的二階不變矩。原理：2×2 方塊的 I1 是 2，I2 是 0。空物件是 0。
    /// 用途：讀一個物件的二階不變矩。用法：給區域。
    /// </remarks>
    /// <example>
    /// <code>Vizion.moments_region_2nd_invar (Region, I1, I2)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>I1 與 I2。</returns>
    public static (double[] I1, double[] I2) MomentsRegion2ndInvar(Region region) =>
        MomentsRegion2ndInvar(new[] { region });

    static void AxisNeed(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
    }

    static string AxisDirection(string direction)
    {
        string kind = FeatureToken(direction);
        if (kind is not ("horizontal" or "vertical" or "diagonal"))
            throw new ArgumentException("Direction 只能是 horizontal、vertical 或 diagonal");
        return kind;
    }

    static bool AxisMatch(double phi, string kind, double limit)
    {
        bool horizontal = Math.Abs(phi) <= limit + 1e-9;
        bool vertical = Math.PI / 2 - Math.Abs(phi) <= limit + 1e-9;
        if (kind == "horizontal")
            return horizontal;
        if (kind == "vertical")
            return vertical;
        return !horizontal && !vertical;
    }

    static AxisFactSet AxisFacts(IReadOnlyList<Region> regions)
    {
        AxisNeed(regions);
        var facts = new AxisFactSet
        {
            Phi = new double[regions.Count],
            Major = new double[regions.Count],
            Minor = new double[regions.Count],
            Ratio = new double[regions.Count],
            Row1 = new double[regions.Count],
            Column1 = new double[regions.Count],
            Row2 = new double[regions.Count],
            Column2 = new double[regions.Count],
        };
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            int code = NativeCore.AxisFactsNative(
                region, out double phi, out double major, out double minor,
                out int row1, out int column1, out int row2, out int column2);
            if (code == -99)
                code = AxisFactsManaged(region, out phi, out major, out minor, out row1, out column1, out row2, out column2);
            if (code == 1)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
            if (code != 0)
                throw new ArgumentException("無法計算長軸");
            facts.Phi[i] = phi;
            facts.Major[i] = major;
            facts.Minor[i] = minor;
            facts.Ratio[i] = major / minor;
            facts.Row1[i] = row1;
            facts.Column1[i] = column1;
            facts.Row2[i] = row2;
            facts.Column2[i] = column2;
        }
        return facts;
    }

    static Region AxisRegionOne(Region region, int index)
    {
        int capacity = region.Width * region.Height;
        var rows = new int[capacity];
        var columns = new int[capacity];
        var lengths = new int[capacity];
        int code = NativeCore.AxisRegionNative(region, rows, columns, lengths, out int count);
        Region axis;
        if (code == -99)
            code = AxisRegionManaged(region, out axis);
        else if (code == 0 && count > 0)
        {
            Array.Resize(ref rows, count);
            Array.Resize(ref columns, count);
            Array.Resize(ref lengths, count);
            axis = new Region(region.Width, region.Height, rows, columns, lengths);
        }
        else
            axis = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (code == 1)
            throw new ArgumentException($"第 {index + 1} 個物件是空的");
        if (code != 0)
            throw new ArgumentException("無法取出長軸像素");
        return axis;
    }

    sealed class AxisFactSet
    {
        public double[] Phi = Array.Empty<double>();
        public double[] Major = Array.Empty<double>();
        public double[] Minor = Array.Empty<double>();
        public double[] Ratio = Array.Empty<double>();
        public double[] Row1 = Array.Empty<double>();
        public double[] Column1 = Array.Empty<double>();
        public double[] Row2 = Array.Empty<double>();
        public double[] Column2 = Array.Empty<double>();
    }
}
