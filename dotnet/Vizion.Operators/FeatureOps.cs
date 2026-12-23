namespace Vizion;

public readonly struct OrientedRectangle
{
    public OrientedRectangle(double row, double column, double phi, double length1, double length2)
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

public readonly struct EnclosingCircle
{
    public EnclosingCircle(double row, double column, double radius)
    {
        Row = row;
        Column = column;
        Radius = radius;
    }

    public double Row { get; }
    public double Column { get; }
    public double Radius { get; }
}

public readonly struct GrayReadout
{
    public GrayReadout(int[] values, bool scalar)
    {
        Values = values;
        Scalar = scalar;
    }

    public int[] Values { get; }
    public bool Scalar { get; }
}

public static partial class Operators
{
    public static readonly string[] RegionFeatureNames =
    {
        "area", "row", "column", "width", "height", "ratio",
        "circularity", "compactness", "contlength", "rectangularity", "convexity",
        "ra", "rb", "phi", "anisometry", "bulkiness", "struct_factor",
        "outer_radius", "max_diameter", "orientation",
        "rect2_phi", "rect2_len1", "rect2_len2",
        "holes_num", "area_holes", "roundness", "num_sides", "euler_number",
        "row1", "column1", "row2", "column2", "connect_num",
    };

    public static readonly string[] GrayFeatureNames =
    {
        "gray_min", "gray_max", "gray_mean", "gray_deviation", "gray_median",
    };

    /// <summary>最小外接旋轉矩形。</summary>
    /// <remarks>
    /// 最小外接旋轉矩形。原理：每個物件先取 Suzuki 外輪廓，只在方向改變時留點，對齊 OpenCV CHAIN_APPROX_SIMPLE。多塊連通時取面積最大的外框，面積相同時留掃描較晚的那塊，對齊 OpenCV 5 的清單次序。再用凸包與旋轉卡殼求最小面積矩形，角度先落在 OpenCV 5 的 [-90, 0) 度。若寬小於高就對調並把角度加 90 度，再把角度收進 [-90, 90) 度。輸出中心是列、行，Phi 是長邊方向的弳度，Length1、Length2 是半長。單像素與共線點的半長是 0，Phi 是 -π/2。空物件會跳過，不佔輸出位置。
    /// 用途：量一個區域的方向與長寬。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_rectangle2 (Regions, Row, Column, Phi, Length1, Length2)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>這個物件的旋轉矩形。空區域沒有結果。</returns>
    public static OrientedRectangle[] SmallestRectangle2(Region region) => SmallestRectangle2(new[] { region });

    /// <summary>每個物件一組最小外接旋轉矩形。</summary>
    /// <remarks>
    /// 最小外接旋轉矩形。原理：每個物件先取 Suzuki 外輪廓，只在方向改變時留點，對齊 OpenCV CHAIN_APPROX_SIMPLE。多塊連通時取面積最大的外框，面積相同時留掃描較晚的那塊，對齊 OpenCV 5 的清單次序。再用凸包與旋轉卡殼求最小面積矩形，角度先落在 OpenCV 5 的 [-90, 0) 度。若寬小於高就對調並把角度加 90 度，再把角度收進 [-90, 90) 度。輸出中心是列、行，Phi 是長邊方向的弳度，Length1、Length2 是半長。單像素與共線點的半長是 0，Phi 是 -π/2。空物件會跳過，不佔輸出位置。
    /// 用途：量每個區域的方向與長寬。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_rectangle2 (Regions, Row, Column, Phi, Length1, Length2)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個非空物件的旋轉矩形。</returns>
    public static OrientedRectangle[] SmallestRectangle2(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var found = new List<OrientedRectangle>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (NativeCore.TrySmallestRectangle2(region, out OrientedRectangle native, out bool hit))
            {
                if (hit)
                    found.Add(native);
                continue;
            }
            if (SmallestRectangle2Managed(region, out double row, out double column, out double phi, out double length1, out double length2))
                found.Add(new OrientedRectangle(row, column, phi, length1, length2));
        }
        return found.ToArray();
    }

    /// <summary>最小外接圓。</summary>
    /// <remarks>
    /// 最小外接圓。原理：每個物件取面積最大的 SIMPLE 外輪廓，再在凸包上窮舉兩點直徑圓與三點外接圓，留下能蓋住全部凸包點且半徑最小的圓。圓心收成 float32。半徑先收成 float32，再加 1e-4，對齊 OpenCV minEnclosingCircle。單像素與共線點的半徑是 1e-4 的 float32。空物件會跳過。
    /// 用途：量區域的外接圓。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_circle (Regions, Row, Column, Radius)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>這個物件的外接圓。空區域沒有結果。</returns>
    public static EnclosingCircle[] SmallestCircle(Region region) => SmallestCircle(new[] { region });

    /// <summary>每個物件一組最小外接圓。</summary>
    /// <remarks>
    /// 最小外接圓。原理：每個物件取面積最大的 SIMPLE 外輪廓，再在凸包上窮舉兩點直徑圓與三點外接圓，留下能蓋住全部凸包點且半徑最小的圓。圓心收成 float32。半徑先收成 float32，再加 1e-4，對齊 OpenCV minEnclosingCircle。單像素與共線點的半徑是 1e-4 的 float32。空物件會跳過。
    /// 用途：量每個區域的外接圓。用法：給物件集合。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smallest_circle (Regions, Row, Column, Radius)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個非空物件的外接圓。</returns>
    public static EnclosingCircle[] SmallestCircle(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var found = new List<EnclosingCircle>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (NativeCore.TrySmallestCircle(region, out EnclosingCircle native, out bool hit))
            {
                if (hit)
                    found.Add(native);
                continue;
            }
            if (SmallestCircleManaged(region, out double row, out double column, out double radius))
                found.Add(new EnclosingCircle(row, column, radius));
        }
        return found.ToArray();
    }

    /// <summary>讀取灰階特徵。</summary>
    /// <remarks>
    /// 灰階特徵。原理：可選 gray_min、gray_max、gray_mean、gray_deviation、gray_median。名稱會去掉空白與引號並轉成小寫。單一特徵時依物件排列。多個特徵時先排完第一個特徵的全部物件。平均與標準差用區域內像素，標準差是母體標準差，和 intensity 一樣。中位數在偶數個像素時取中間兩個的平均。區域和影像沒有交集時回 0。彩色先轉成亮度。影像和區域尺寸必須相同。Features 不能是空的。無效名稱會失敗。
    /// 用途：讀每個物件的灰階統計。用法：給區域、影像與特徵名稱。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_features (Regions, Image, 'gray_mean', Value)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="feature">一個灰階特徵名稱。</param>
    /// <returns>特徵值。</returns>
    public static double[] GrayFeatures(Region region, ImageBuffer image, string feature) =>
        GrayFeatures(new[] { region }, image, new[] { feature });

    /// <summary>讀取一個物件的多個灰階特徵。</summary>
    /// <remarks>
    /// 灰階特徵。原理：可選 gray_min、gray_max、gray_mean、gray_deviation、gray_median。名稱會去掉空白與引號並轉成小寫。多個特徵時先排完第一個特徵。平均與標準差用區域內像素，標準差是母體標準差。中位數在偶數個像素時取中間兩個的平均。區域和影像沒有交集時回 0。彩色先轉成亮度。Features 不能是空的。無效名稱會失敗。
    /// 用途：讀一個物件的灰階統計。用法：給區域、影像與特徵名稱串。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_features (Region, Image, ['gray_min', 'gray_max'], Value)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="features">灰階特徵名稱串。</param>
    /// <returns>依特徵排好的特徵值。</returns>
    public static double[] GrayFeatures(Region region, ImageBuffer image, IReadOnlyList<string> features) =>
        GrayFeatures(new[] { region }, image, features);

    /// <summary>讀取一個或多個灰階特徵。</summary>
    /// <remarks>
    /// 灰階特徵。原理：可選 gray_min、gray_max、gray_mean、gray_deviation、gray_median。名稱會去掉空白與引號並轉成小寫。單一特徵時依物件排列。多個特徵時先排完第一個特徵的全部物件。平均與標準差用區域內像素，標準差是母體標準差，和 intensity 一樣。中位數在偶數個像素時取中間兩個的平均。區域和影像沒有交集時回 0。彩色先轉成亮度。影像和區域尺寸必須相同。Features 不能是空的。無效名稱會失敗。
    /// 用途：讀每個物件的灰階統計。用法：給區域、影像與特徵名稱，名稱可以是一個或一串。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_features (Regions, Image, 'gray_mean', Value)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="features">灰階特徵名稱，可以是一個或一串。</param>
    /// <returns>依特徵再依物件排好的特徵值。</returns>
    public static double[] GrayFeatures(IReadOnlyList<Region> regions, ImageBuffer image, IReadOnlyList<string> features)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (features == null || features.Count == 0)
            throw new ArgumentException("Features 不能是空的");
        if (regions.Count > 0 && (regions[0].Width != image.Width || regions[0].Height != image.Height))
            throw new ArgumentException("影像和區域的尺寸不同");
        byte[] gray = image.GrayBytes();
        var values = new double[features.Count * regions.Count];
        int cursor = 0;
        for (int f = 0; f < features.Count; f++)
        {
            int code = GrayFeatureIndex(features[f]);
            for (int i = 0; i < regions.Count; i++)
            {
                Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
                if (region.Width != image.Width || region.Height != image.Height)
                    throw new ArgumentException("影像和區域的尺寸不同");
                if (NativeCore.TryGrayFeatures(gray, region, code, out double native))
                    values[cursor++] = native;
                else
                    values[cursor++] = GrayFeatureManaged(gray, region, code);
            }
        }
        return values;
    }

    /// <summary>讀取區域特徵。</summary>
    /// <remarks>
    /// 區域特徵。原理：支援 area、row、column、width、height、ratio、circularity、compactness、contlength、rectangularity、convexity、ra、rb、phi、anisometry、bulkiness、struct_factor、outer_radius、max_diameter、orientation、rect2_phi、rect2_len1、rect2_len2、holes_num、area_holes、roundness、num_sides、euler_number、row1、column1、row2、column2、connect_num。名稱會去掉空白與引號並轉成小寫，center_row、center_column、center_col 分別當成 row 與 column。形狀輪廓取 OpenCV 5 清單的第一條外框，也就是掃描最後遇到的那條。周長用 OpenCV 的 16 段 float32 開方累加。洞用 RETR_CCOMP，面積是洞輪廓的 contourArea。空物件的特徵都是 0，但仍佔一個位置。單一特徵時依物件排列。多個特徵時先排完第一個特徵的全部物件。Features 是空串時回傳空結果。無效名稱會失敗。
    /// 用途：讀每個物件的形狀數值。用法：給區域與特徵名稱。
    /// </remarks>
    /// <example>
    /// <code>Vizion.region_features (Regions, 'area', Value)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="feature">一個區域特徵名稱。</param>
    /// <returns>特徵值。</returns>
    public static double[] RegionFeatures(Region region, string feature) =>
        RegionFeatures(new[] { region }, new[] { feature });

    /// <summary>讀取一個物件的多個區域特徵。</summary>
    /// <remarks>
    /// 區域特徵。原理：支援 area、row、column、width、height、ratio、circularity、compactness、contlength、rectangularity、convexity、ra、rb、phi、anisometry、bulkiness、struct_factor、outer_radius、max_diameter、orientation、rect2_phi、rect2_len1、rect2_len2、holes_num、area_holes、roundness、num_sides、euler_number、row1、column1、row2、column2、connect_num。名稱會去掉空白與引號並轉成小寫，center_row、center_column、center_col 分別當成 row 與 column。形狀輪廓取 OpenCV 5 清單的第一條外框。空物件的特徵都是 0。Features 是空串時回傳空結果。無效名稱會失敗。
    /// 用途：讀一個物件的形狀數值。用法：給區域與特徵名稱串。
    /// </remarks>
    /// <example>
    /// <code>Vizion.region_features (Region, ['area', 'row'], Value)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="features">區域特徵名稱串。</param>
    /// <returns>依特徵排好的特徵值。</returns>
    public static double[] RegionFeatures(Region region, IReadOnlyList<string> features) =>
        RegionFeatures(new[] { region }, features);

    /// <summary>讀取一個或多個區域特徵。</summary>
    /// <remarks>
    /// 區域特徵。原理：支援 area、row、column、width、height、ratio、circularity、compactness、contlength、rectangularity、convexity、ra、rb、phi、anisometry、bulkiness、struct_factor、outer_radius、max_diameter、orientation、rect2_phi、rect2_len1、rect2_len2、holes_num、area_holes、roundness、num_sides、euler_number、row1、column1、row2、column2、connect_num。名稱會去掉空白與引號並轉成小寫，center_row、center_column、center_col 分別當成 row 與 column。形狀輪廓取 OpenCV 5 清單的第一條外框，也就是掃描最後遇到的那條。周長用 OpenCV 的 16 段 float32 開方累加。洞用 RETR_CCOMP，面積是洞輪廓的 contourArea。空物件的特徵都是 0，但仍佔一個位置。單一特徵時依物件排列。多個特徵時先排完第一個特徵的全部物件。Features 是空串時回傳空結果。無效名稱會失敗。
    /// 用途：讀每個物件的形狀數值。用法：給區域與特徵名稱，名稱可以是一個或一串。
    /// </remarks>
    /// <example>
    /// <code>Vizion.region_features (Regions, 'area', Value)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="features">區域特徵名稱，可以是一個或一串。</param>
    /// <returns>依特徵再依物件排好的特徵值。</returns>
    public static double[] RegionFeatures(IReadOnlyList<Region> regions, IReadOnlyList<string> features)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (features == null)
            throw new ArgumentNullException(nameof(features));
        if (features.Count == 0)
            return Array.Empty<double>();
        var values = new double[features.Count * regions.Count];
        int cursor = 0;
        var cache = new double[regions.Count][];
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (!NativeCore.TryRegionFeatures(region, out cache[i]))
                cache[i] = RegionFeaturesManaged(region);
        }
        for (int f = 0; f < features.Count; f++)
        {
            int index = RegionFeatureIndex(features[f]);
            for (int i = 0; i < regions.Count; i++)
                values[cursor++] = cache[i][index];
        }
        return values;
    }

    /// <summary>讀取影像寬高。</summary>
    /// <remarks>
    /// 影像寬高。原理：寬是行數，高是列數，直接讀影像尺寸。灰階、彩色與多通道都一樣。空指標會失敗。這版影像寬高至少是 1。
    /// 用途：取得後續座標運算要用的寬高。用法：給影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_image_size (Image, Width, Height)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <returns>寬與高。</returns>
    public static (int Width, int Height) GetImageSize(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (NativeCore.TryGetImageSize(image.Width, image.Height, out int width, out int height))
            return (width, height);
        return (image.Width, image.Height);
    }

    /// <summary>讀取像素灰階。</summary>
    /// <remarks>
    /// 讀取像素灰階。原理：座標先用銀行家捨入收到最近像素，剛好一半時收到偶數。超出影像會失敗，訊息是「座標超出影像」。Row 和 Column 長度要相同，而且不能是空的。灰階圖一個點回傳一個數；若呼叫端只給一個列與一個行，結果仍是單一值。彩色圖回傳紅、綠、藍。多個點時灰階是一串數，彩色是依點排好的紅、綠、藍。只接受單通道灰階或三通道彩色。
    /// 用途：讀指定像素的亮度或顏色。用法：給影像與列、行，座標可以是整數或浮點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_grayval (Image, 10, 20, Grayval)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row">列，可以是一個或一串。</param>
    /// <param name="column">行，可以是一個或一串。</param>
    /// <param name="scalar">為 true 時，灰階單點的結果標成單一值。</param>
    /// <returns>灰階值，以及是否為單一值。</returns>
    public static GrayReadout GetGrayval(ImageBuffer image, IReadOnlyList<double> row, IReadOnlyList<double> column, bool scalar = false)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (row == null || column == null)
            throw new ArgumentNullException(nameof(row));
        if (row.Count != column.Count || row.Count == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        var rows = row as double[] ?? row.ToArray();
        var columns = column as double[] ?? column.ToArray();
        if (NativeCore.TryGetGrayval(image, rows, columns, out int[] native, out int bad))
            return new GrayReadout(native, scalar && image.Channels == 1 && rows.Length == 1);
        if (bad == 2)
            throw new ArgumentOutOfRangeException(nameof(row), "座標超出影像");
        int[] values = GetGrayvalManaged(image, rows, columns);
        return new GrayReadout(values, scalar && image.Channels == 1 && rows.Length == 1);
    }

    /// <summary>區域裡的最小和最大灰階。</summary>
    /// <remarks>
    /// 最小最大灰階。原理：多個物件先合併，再和影像定義域求交。Percent 必須在 0 到 100。Percent 0 用真正的最小和最大。其他值用線性分位，兩邊各裁 Percent/2。Range 是最大減最小。空交集失敗，訊息是「區域是空的」。彩色先轉成亮度。影像和區域尺寸必須相同。直方圖、投影與這裡的像素掃描走純量，和 SIMD 整數加總逐位相同。
    /// 用途：看區域裡的亮度範圍。用法：給區域、影像與 Percent。
    /// </remarks>
    /// <example>
    /// <code>Vizion.min_max_gray (Regions, Image, 0, Min, Max, Range)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <param name="percent">兩邊合計要忽略的百分比。</param>
    /// <returns>最小、最大與範圍。</returns>
    public static (double Min, double Max, double Range) MinMaxGray(Region region, ImageBuffer image, double percent) =>
        MinMaxGray(new[] { region }, image, percent);

    /// <summary>合併區域裡的最小和最大灰階。</summary>
    /// <remarks>
    /// 最小最大灰階。原理：多個物件先合併，再和影像定義域求交。Percent 必須在 0 到 100。Percent 0 用真正的最小和最大。其他值用線性分位，兩邊各裁 Percent/2。Range 是最大減最小。空交集失敗，訊息是「區域是空的」。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看合併區域裡的亮度範圍。用法：給物件集合、影像與 Percent。
    /// </remarks>
    /// <example>
    /// <code>Vizion.min_max_gray (Regions, Image, 0, Min, Max, Range)</code>
    /// </example>
    /// <param name="regions">要統計的區域。</param>
    /// <param name="image">影像。</param>
    /// <param name="percent">兩邊合計要忽略的百分比。</param>
    /// <returns>最小、最大與範圍。</returns>
    public static (double Min, double Max, double Range) MinMaxGray(IReadOnlyList<Region> regions, ImageBuffer image, double percent)
    {
        FeatureSameSize(regions, image);
        if (percent < 0 || percent > 100 || double.IsNaN(percent))
            throw new ArgumentException("Percent 要在 0 到 100");
        byte[] gray = image.GrayBytes();
        byte[] mask = FeatureUnionMask(regions);
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TryMinMaxGray(gray, mask, domain, image.Width, image.Height, percent, out double min, out double max, out double range, out int bad))
            return (min, max, range);
        if (bad == 2)
            throw new ArgumentException("區域是空的");
        MinMaxGrayManaged(gray, mask, domain, percent, out min, out max, out range);
        return (min, max, range);
    }

    /// <summary>灰階直方圖。</summary>
    /// <remarks>
    /// 灰階直方圖。原理：固定 256 格，從 0 到 255。多個物件合併計算，並和影像定義域求交。AbsoluteHisto 是每一格的像素數。RelativeHisto 是該格占總數的比例，空區域得到全 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看區域裡的灰階分布。用法：給區域與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_histo (Regions, Image, AbsoluteHisto, RelativeHisto)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <returns>絕對直方圖與相對直方圖。</returns>
    public static (int[] Absolute, double[] Relative) GrayHisto(Region region, ImageBuffer image) =>
        GrayHisto(new[] { region }, image);

    /// <summary>合併區域的灰階直方圖。</summary>
    /// <remarks>
    /// 灰階直方圖。原理：固定 256 格，從 0 到 255。多個物件合併計算，並和影像定義域求交。AbsoluteHisto 是每一格的像素數。RelativeHisto 是該格占總數的比例，空區域得到全 0。彩色先轉成亮度。影像和區域尺寸必須相同。
    /// 用途：看合併區域裡的灰階分布。用法：給物件集合與影像。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_histo (Regions, Image, AbsoluteHisto, RelativeHisto)</code>
    /// </example>
    /// <param name="regions">要統計的區域。</param>
    /// <param name="image">影像。</param>
    /// <returns>絕對直方圖與相對直方圖。</returns>
    public static (int[] Absolute, double[] Relative) GrayHisto(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        FeatureSameSize(regions, image);
        byte[] gray = image.GrayBytes();
        byte[] mask = FeatureUnionMask(regions);
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TryGrayHisto(gray, mask, domain, image.Width, image.Height, out int[] absolute, out double[] relative))
            return (absolute, relative);
        GrayHistoManaged(gray, mask, domain, out absolute, out relative);
        return (absolute, relative);
    }

    /// <summary>灰階投影。</summary>
    /// <remarks>
    /// 灰階投影。原理：Mode 這版只接受 simple，大小寫不拘。水平投影的長度等於影像高度，是每一列在區域內的灰階和。垂直投影的長度等於寬度，是每一行的灰階和。區域外與定義域外的像素不計入。彩色先轉成亮度。空區域得到全 0。影像和區域尺寸必須相同。
    /// 用途：把區域灰階壓成列和與行和。用法：給區域、影像與 Mode。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_projections (Regions, Image, 'simple', HorProjection, VertProjection)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">影像。</param>
    /// <param name="mode">這版只做 simple。</param>
    /// <returns>水平投影與垂直投影。</returns>
    public static (double[] Hor, double[] Vert) GrayProjections(Region region, ImageBuffer image, string mode) =>
        GrayProjections(new[] { region }, image, mode);

    /// <summary>合併區域的灰階投影。</summary>
    /// <remarks>
    /// 灰階投影。原理：Mode 這版只接受 simple，大小寫不拘。水平投影的長度等於影像高度，是每一列在區域內的灰階和。垂直投影的長度等於寬度，是每一行的灰階和。區域外與定義域外的像素不計入。彩色先轉成亮度。空區域得到全 0。影像和區域尺寸必須相同。
    /// 用途：把合併區域的灰階壓成列和與行和。用法：給物件集合、影像與 Mode。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gray_projections (Regions, Image, 'simple', HorProjection, VertProjection)</code>
    /// </example>
    /// <param name="regions">要投影的區域。</param>
    /// <param name="image">影像。</param>
    /// <param name="mode">這版只做 simple。</param>
    /// <returns>水平投影與垂直投影。</returns>
    public static (double[] Hor, double[] Vert) GrayProjections(IReadOnlyList<Region> regions, ImageBuffer image, string mode)
    {
        FeatureSameSize(regions, image);
        if (!string.Equals(FeatureToken(mode), "simple", StringComparison.Ordinal))
            throw new ArgumentException("Mode 這版只接受 simple");
        byte[] gray = image.GrayBytes();
        byte[] mask = FeatureUnionMask(regions);
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TryGrayProjections(gray, mask, domain, image.Width, image.Height, out double[] hor, out double[] vert))
            return (hor, vert);
        GrayProjectionsManaged(gray, mask, domain, image.Width, image.Height, out hor, out vert);
        return (hor, vert);
    }

    /// <summary>Harris 角點。</summary>
    /// <remarks>
    /// Harris 角點。原理：先用高斯導數做結構張量，導數核半徑是 ceil(Sigma*4)，邊界用 REFLECT_101。再用邊長為 round(Sigma*6) 並收成 3 到 31 奇數的高斯平滑結構張量。回應是 det - Alpha * trace^2。3×3 非極大抑制保留和膨脹結果相等的點，所以平坦高台會整片留下。Threshold 是最大回應的比例，而且回應必須大於 0。定義域外的點丟掉。角點依回應由強到弱。SubPixel 為 true、1 時，在整數峰周圍用高斯加權最小二乘修到次像素，偏移超過 1 像素就留在整數位置。Sigma 必須大於 0。Threshold 要在 0 到 1。SubPixel 只能是 true 或 false。平坦或沒有角時得到空結果。彩色先轉成亮度。
    /// 用途：找出影像裡的角點。用法：給影像、Sigma、Threshold、Alpha 與 SubPixel。
    /// </remarks>
    /// <example>
    /// <code>Vizion.points_harris (Image, 1, 0.05, 0.04, 'false', Row, Column)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="sigma">平滑尺度。</param>
    /// <param name="threshold">相對最大回應的門檻，0 到 1。</param>
    /// <param name="alpha">Harris 的 k。</param>
    /// <param name="subpixel">true 會把角點修到次像素。</param>
    /// <returns>角點的列與行。</returns>
    public static (double[] Rows, double[] Columns) PointsHarris(ImageBuffer image, double sigma, double threshold, double alpha, string subpixel)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!(sigma > 0) || double.IsNaN(sigma))
            throw new ArgumentException("Sigma 必須大於 0");
        if (threshold < 0 || threshold > 1 || double.IsNaN(threshold))
            throw new ArgumentException("Threshold 要在 0 到 1");
        string refine = FeatureToken(subpixel);
        if (refine is not ("true" or "false" or "1" or "0"))
            throw new ArgumentException("SubPixel 只能是 true 或 false");
        bool sub = refine is "true" or "1";
        byte[] gray = image.GrayBytes();
        byte[]? domain = FeatureDomainMask(image);
        if (NativeCore.TryPointsHarris(gray, domain, image.Width, image.Height, sigma, threshold, alpha, sub, out double[] rows, out double[] columns))
            return (rows, columns);
        PointsHarrisManaged(gray, domain, image.Width, image.Height, sigma, threshold, alpha, sub, out rows, out columns);
        return (rows, columns);
    }

    static void FeatureSameSize(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        for (int i = 0; i < regions.Count; i++)
        {
            if (regions[i].Width != image.Width || regions[i].Height != image.Height)
                throw new ArgumentException("影像和區域的尺寸不同");
        }
    }

    static string FeatureToken(string? name)
    {
        string text = (name ?? "").Trim().ToLowerInvariant();
        if (text.Length >= 2 && ((text[0] == '\'' && text[^1] == '\'') || (text[0] == '"' && text[^1] == '"')))
            text = text[1..^1];
        return text.Trim().Trim('\'', '"');
    }

    static int GrayFeatureIndex(string name)
    {
        string feature = FeatureToken(name);
        for (int i = 0; i < GrayFeatureNames.Length; i++)
        {
            if (GrayFeatureNames[i] == feature)
                return i;
        }
        throw new ArgumentException("不支援的灰階特徵 " + name + "。可用 " + string.Join(", ", GrayFeatureNames));
    }

    static int RegionFeatureIndex(string name)
    {
        string feature = FeatureToken(name);
        feature = feature switch
        {
            "center_row" => "row",
            "center_column" => "column",
            "center_col" => "column",
            _ => feature,
        };
        for (int i = 0; i < RegionFeatureNames.Length; i++)
        {
            if (RegionFeatureNames[i] == feature)
                return i;
        }
        throw new ArgumentException("不支援的特徵 " + name + "。可用 " + string.Join(", ", RegionFeatureNames));
    }
}
