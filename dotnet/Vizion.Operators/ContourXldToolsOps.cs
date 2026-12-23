namespace Vizion;

public static partial class Operators
{
    /// <summary>把輪廓截成多段。</summary>
    /// <remarks>
    /// 把輪廓截成多段。原理：Mode 只接受 lines 或 angle，不分大小寫。lines 先把點收成單精度，再用多邊形近似；誤差取 MaxDist 與 0.2 的較大值。首尾距離小於 1.5 且至少 3 點視為閉合，近似時會接回起點。近似後每一邊變成兩點線段，短於 0.5 的邊丟掉。一條都切不出來時，原輪廓整條留下。angle 在轉角達到 MaxDist 弳度的地方切開，轉角點同時屬於前後兩段；段長至少 1 才留下。少於 3 點或沒有切點時原樣留下。少於 2 點的結果丟掉。
    /// 用途：把折線拆成直線段或轉角之間的片段。用法：給輪廓、lines 或 angle、門檻。
    /// </remarks>
    /// <example>
    /// <code>Vizion.segment_contours_xld (Contours, ContoursSplit, 'lines', 2)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="mode">lines 或 angle。</param>
    /// <param name="maxDist">lines 是像素誤差，angle 是轉角弳度。</param>
    /// <returns>切開後的輪廓。</returns>
    public static EdgePoint[][] SegmentContoursXld(EdgePoint[][] contours, string mode, double maxDist)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (mode == null)
            throw new ArgumentNullException(nameof(mode));
        string kind = ContourWord(mode);
        int code = kind switch
        {
            "lines" => 0,
            "angle" => 1,
            _ => -1
        };
        if (code < 0)
            throw new ArgumentException("Mode 只能是 lines 或 angle");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TrySegmentContoursXld(cols, rows, lengths, code, maxDist)
            ?? SegmentContoursManaged(contours, code, maxDist);
    }

    /// <summary>用特徵篩選輪廓。</summary>
    /// <remarks>
    /// 用特徵篩選輪廓。原理：特徵名稱和輪廓量測相同，例如 contlength、circularity、row。contour_length 與 length 都當成 contlength，center_row 當成 row，center_column 當成 column。名稱不分大小寫，前後引號會去掉。特徵值落在 Min 與 Max 之間（含兩端）就留下。少於 2 點的輪廓量測全是 0，若 0 落在區間內仍會先被選到，最後再丟掉。不支援的名稱會失敗。空輸入得到空結果。
    /// 用途：只留下長度、面積或形狀符合條件的輪廓。用法：給輪廓、特徵名、下限和上限。
    /// </remarks>
    /// <example>
    /// <code>Vizion.select_contours_xld (Contours, SelectedContours, 'contlength', 20, 99999)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="feature">特徵名稱。</param>
    /// <param name="minValue">下限，含。</param>
    /// <param name="maxValue">上限，含。</param>
    /// <returns>符合條件的輪廓。</returns>
    public static EdgePoint[][] SelectContoursXld(EdgePoint[][] contours, string feature, double minValue, double maxValue)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (feature == null)
            throw new ArgumentNullException(nameof(feature));
        string name = ContourFeatureName(feature);
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TrySelectContoursXld(cols, rows, lengths, name, minValue, maxValue)
            ?? SelectContoursManaged(contours, name, minValue, maxValue);
    }

    /// <summary>平滑輪廓。</summary>
    /// <remarks>
    /// 平滑輪廓。原理：NumPoints 先四捨五入，再收成至少 3 的奇數。權重是高斯，標準差是半寬的一半。首尾距離小於 1.5 且至少 3 點視為閉合，平滑前拿掉重複的尾點，平滑後再把起點補回。工作點少於 3 時原樣留下。開放輪廓在端點做奇數延拓，直線的端點不會往裡縮。少於 2 點的結果丟掉。
    /// 用途：去掉輪廓上的小抖動。用法：給輪廓和窗寬。
    /// </remarks>
    /// <example>
    /// <code>Vizion.smooth_contours_xld (Contours, SmoothedContours, 5)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="numPoints">平滑點數，先四捨五入。</param>
    /// <returns>平滑後的輪廓。</returns>
    public static EdgePoint[][] SmoothContoursXld(EdgePoint[][] contours, double numPoints)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        int width = FeatureWhole(numPoints, "NumPoints");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TrySmoothContoursXld(cols, rows, lengths, width)
            ?? SmoothContoursManaged(contours, width);
    }

    /// <summary>閉合輪廓。</summary>
    /// <remarks>
    /// 閉合輪廓。原理：至少 2 點、而且首尾距離不小於 1.5，或點數少於 3，就視為還沒閉合，把第一個點補到最後。已經閉合的輪廓不重複加點。單點輪廓補完仍不足 2 點，結果丟掉。空輸入得到空結果。
    /// 用途：讓後續面積計算把輪廓當成封閉多邊形。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.close_contours_xld (Contours, ClosedContours)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>閉合後的輪廓。</returns>
    public static EdgePoint[][] CloseContoursXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TryCloseContoursXld(cols, rows, lengths)
            ?? CloseContoursManaged(contours);
    }

    /// <summary>排序輪廓。</summary>
    /// <remarks>
    /// 排序輪廓。原理：少於 2 點的輪廓略過。順序看每條輪廓全部點的平均中心。character 先比列、再比行。其他 SortMode 在 RowOrCol 為 column 時先比行、再比列，否則先比列、再比行。Order 為 false、0 或 desc 時由大到小，其餘由小到大。兩個鍵都相同時保留原來順序。名稱不分大小寫。
    /// 用途：依位置排出輪廓。用法：給輪廓、排序方式、升降序和比較軸。
    /// </remarks>
    /// <example>
    /// <code>Vizion.sort_contours_xld (Contours, SortedContours, 'character', 'true', 'row')</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="sortMode">character 或其他值。</param>
    /// <param name="order">true 由小到大，false 相反。</param>
    /// <param name="rowOrCol">row 或 column。</param>
    /// <returns>排序後的輪廓。</returns>
    public static EdgePoint[][] SortContoursXld(EdgePoint[][] contours, string sortMode, string order, string rowOrCol)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (sortMode == null)
            throw new ArgumentNullException(nameof(sortMode));
        if (order == null)
            throw new ArgumentNullException(nameof(order));
        if (rowOrCol == null)
            throw new ArgumentNullException(nameof(rowOrCol));
        bool character = ContourWord(sortMode) == "character";
        string orderWord = ContourWord(order);
        bool ascending = orderWord is not ("false" or "0" or "desc");
        bool byColumn = ContourWord(rowOrCol) == "column";
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TrySortContoursXld(cols, rows, lengths, character, ascending, byColumn)
            ?? SortContoursManaged(contours, character, ascending, byColumn);
    }

    /// <summary>輪廓轉成區域。</summary>
    /// <remarks>
    /// 輪廓轉成區域。原理：Mode 只接受 filled 或 margin。畫布寬高取所有點向上取整再加 1，至少 1。這一版的輪廓沒有另外保存的畫布，所以尺寸由點決定。點先做銀行家捨入，再依 8 連通線與掃描線填滿來畫。filled 在點數少於 3 時只畫線，否則填滿內部。margin 只畫輪廓線，閉合輪廓會把尾點接回起點。少於 2 點或畫完沒有前景的輪廓不產生區域。每一條留下的輪廓變成一個區域。自交與凹形依掃描線規則填滿。
    /// 用途：把輪廓變成可做形態學的區域。用法：給輪廓，Mode 用 filled 或 margin。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_region_contour_xld (Contour, Region, 'filled')</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <param name="mode">filled 或 margin。</param>
    /// <returns>每條輪廓對應的區域。</returns>
    public static Region[] GenRegionContourXld(EdgePoint[][] contours, string mode)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        if (mode == null)
            throw new ArgumentNullException(nameof(mode));
        string kind = ContourWord(mode);
        int code = kind switch
        {
            "filled" => 0,
            "margin" => 1,
            _ => -1
        };
        if (code < 0)
            throw new ArgumentException("Mode 只能是 filled 或 margin");
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        return NativeCore.TryGenRegionContourXld(cols, rows, lengths, code)
            ?? GenRegionContourManaged(contours, code);
    }

    /// <summary>輪廓長度。</summary>
    /// <remarks>
    /// 輪廓長度。原理：每一條輪廓把相鄰點的距離加總。開放輪廓不會把尾點接回起點。少於 2 點的輪廓長度是 0。每一條一個值，順序和輸入相同。
    /// 用途：量輪廓有多長。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.length_xld (Contours, Length)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>每條輪廓的長度。</returns>
    public static double[] LengthXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        var output = new double[contours.Length];
        if (!NativeCore.TryLengthXld(cols, rows, lengths, output))
            LengthXldManaged(contours, output);
        return output;
    }

    /// <summary>輪廓面積與中心。</summary>
    /// <remarks>
    /// 輪廓面積與中心。原理：首尾距離小於 1.5 視為閉合；若閉合但首尾還沒重合，先把起點補上。點做銀行家捨入後，用鞋帶公式取面積絕對值。質心用同一組整數點的矩；面積矩為 0 時，改用補點後的點平均。開放輪廓也會先看成接到起點。少於 2 點時面積、列、行都是 0。每一條一個值。
    /// 用途：得到輪廓圍成的面積和中心。用法：給輪廓。
    /// </remarks>
    /// <example>
    /// <code>Vizion.area_center_xld (Contours, Area, Row, Column)</code>
    /// </example>
    /// <param name="contours">輸入輪廓。</param>
    /// <returns>面積、中心列與中心行。</returns>
    public static ContourAreaCenter AreaCenterXld(EdgePoint[][] contours)
    {
        if (contours == null)
            throw new ArgumentNullException(nameof(contours));
        PackContours(contours, out double[] cols, out double[] rows, out int[] lengths);
        var areas = new double[contours.Length];
        var outRows = new double[contours.Length];
        var outCols = new double[contours.Length];
        if (!NativeCore.TryAreaCenterXld(cols, rows, lengths, areas, outRows, outCols))
            AreaCenterXldManaged(contours, areas, outRows, outCols);
        return new ContourAreaCenter(areas, outRows, outCols);
    }

    /// <summary>產生十字標記。</summary>
    /// <remarks>
    /// 產生十字標記。原理：半長是 Size 的一半。Angle 是弳度。主軸兩端是中心加減 (cos(Angle), sin(Angle)) 乘半長，垂直軸兩端是中心加減 (-sin(Angle), cos(Angle)) 乘半長。每個中心先輸出主軸，再輸出垂直軸，每條兩個端點。Row 與 Column 必須一樣長。
    /// 用途：在重心或指定點畫十字。用法：給列、行、全長和角度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_cross_contour_xld (Cross, 10, 20, 16, 0)</code>
    /// </example>
    /// <param name="rows">中心列，可多個。</param>
    /// <param name="columns">中心行，可多個。</param>
    /// <param name="size">十字全長。</param>
    /// <param name="angle">旋轉角，弳度。</param>
    /// <returns>十字輪廓，每個中心兩條線。</returns>
    public static EdgePoint[][] GenCrossContourXld(double[] rows, double[] columns, double size, double angle)
    {
        if (rows == null)
            throw new ArgumentNullException(nameof(rows));
        if (columns == null)
            throw new ArgumentNullException(nameof(columns));
        if (rows.Length != columns.Length)
            throw new ArgumentException("Row 與 Column 的長度不同");
        return NativeCore.TryGenCrossContourXld(rows, columns, size, angle)
            ?? GenCrossContourManaged(rows, columns, size, angle);
    }

    /// <summary>Sobel 振幅和方向。</summary>
    /// <remarks>
    /// Sobel 振幅和方向。原理：梯度與 sobel_amp 同一套可分離 Sobel 核，邊界按鏡射且不重複邊緣像素。FilterType 只接受 sum_abs 或 sum_sqrt，不分大小寫。sum_sqrt 取斜邊長，sum_abs 取絕對值相加。振幅小於 0 記成 0，大於 255 記成 255，其餘直接截成整數。方向用 atan2(垂直梯度, 水平梯度)，再把角度從 -π 到 π 線性映到 0 到 255，並做銀行家捨入。朝右與零梯度都是 128。Size 先四捨五入，必須是 1 到 31 的奇數。Size 為 1 時，有微分的那一軸改用 3。彩色先轉成灰階。
    /// 用途：同時得到邊緣強度和方向。用法：給影像、sum_abs 或 sum_sqrt、奇數核大小。
    /// </remarks>
    /// <example>
    /// <code>Vizion.sobel_dir (Image, EdgeAmplitude, EdgeDirection, 'sum_sqrt', 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="filterType">sum_abs 或 sum_sqrt。</param>
    /// <param name="size">核大小，先四捨五入。</param>
    /// <returns>振幅圖與方向圖。</returns>
    public static SobelDirResult SobelDir(ImageBuffer image, string filterType, double size)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (filterType == null)
            throw new ArgumentNullException(nameof(filterType));
        int kernel = FeatureWhole(size, "Size");
        if (kernel < 1 || kernel % 2 == 0)
            throw new ArgumentException("Size 必須是正奇數");
        if (kernel > 31)
            throw new ArgumentException("The kernel size must be odd and not larger than 31");
        string kind = ContourWord(filterType);
        if (kind != "sum_abs" && kind != "sum_sqrt")
            throw new ArgumentException("FilterType 只能是 sum_abs 或 sum_sqrt");
        bool sumSqrt = kind == "sum_sqrt";
        byte[] gray = image.GrayBytes();
        var amp = new byte[image.Width * image.Height];
        var dir = new byte[amp.Length];
        if (!NativeCore.TrySobelDir(gray, image.Width, image.Height, kernel, sumSqrt, amp, dir))
            SobelDirManaged(gray, image.Width, image.Height, kernel, sumSqrt, amp, dir);
        return new SobelDirResult(ImageBuffer.Gray(image.Width, image.Height, amp), ImageBuffer.Gray(image.Width, image.Height, dir));
    }

    static string ContourWord(string value) => value.Trim().Trim('\'', '"').ToLowerInvariant();
}
