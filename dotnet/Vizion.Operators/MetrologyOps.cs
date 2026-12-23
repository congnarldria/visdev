namespace Vizion;

public readonly record struct MeasurePairsResult(
    double[] RowFirst, double[] ColumnFirst, double[] AmplitudeFirst,
    double[] RowSecond, double[] ColumnSecond, double[] AmplitudeSecond,
    double[] IntraDistance, double[] InterDistance);

public sealed class MetrologyObject
{
    internal MetrologyObject(string kind, Dictionary<string, double> nominal, double length1, double length2, double sigma, double threshold)
    {
        Kind = kind;
        Nominal = nominal;
        MeasureLength1 = length1;
        MeasureLength2 = length2;
        Sigma = sigma;
        Threshold = threshold;
    }

    public string Kind { get; }
    internal Dictionary<string, double> Nominal { get; }
    public double MeasureLength1 { get; }
    public double MeasureLength2 { get; }
    public double Sigma { get; }
    public double Threshold { get; }
    internal Dictionary<string, double>? Result { get; set; }
}

/// <summary>create_metrology_model 建立的計量模型。清除後不能再套用或讀結果。</summary>
public sealed class MetrologyModel
{
    public int Width { get; internal set; }
    public int Height { get; internal set; }
    internal List<MetrologyObject> Objects { get; } = new();
    public bool Closed { get; internal set; }
}

public static partial class Operators
{
    /// <summary>沿量測矩形或量測弧找成對邊緣。找不到時回傳空陣列。</summary>
    /// <remarks>
    /// 成對量測。原理：先用 Transition all 找出全部邊緣，再把梯度方向相反的相鄰兩點配成一對。Transition 決定這一對的第一個邊緣是正、負或都可以。IntraDistance 是這一對兩個邊緣的距離。第一對的 InterDistance 是離起點的距離，其後是前一對終點到這一對起點。找不到配對時回傳空陣列，不會中斷。
    /// 用途：量亮條或暗條的兩個邊，以及條與條之間的空隙。用法：給影像、量測矩形或量測弧、Sigma、Threshold、Transition 與 Select。
    /// </remarks>
    /// <example>
    /// <code>Vizion.measure_pairs (Image, MeasureHandle, 1, 20, 'positive', 'all', Row1, Col1, Amp1, Row2, Col2, Amp2, Intra, Inter)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="handle">gen_measure_rectangle2 或 gen_measure_arc 建立且尚未關閉的量測。</param>
    /// <param name="sigma">剖面平滑，單位是像素。</param>
    /// <param name="threshold">梯度門檻，灰階。</param>
    /// <param name="transition">all、positive 或 negative。決定這一對的第一個邊緣。</param>
    /// <param name="select">all、first、last 或 best。</param>
    /// <returns>每一對兩個邊緣的列、行、梯度，以及對內距離與對間距離。</returns>
    public static MeasurePairsResult MeasurePairs(ImageBuffer image, MeasureObject handle, double sigma, double threshold, string transition, string select)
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
            if (NativeCore.TryMeasurePairsArc(gray, domain, image.Width, image.Height, arc, interpolation, sigma, threshold, transitionCode, selectCode, out MeasurePairsResult arcNative))
                return arcNative;
            return MeasurePairsArcManaged(gray, domain, image.Width, image.Height, arc, interpolation, sigma, threshold, transitionCode, selectCode);
        }
        if (handle is not MeasureRectangle2 rect)
            throw new ArgumentException("MeasureHandle 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
        if (NativeCore.TryMeasurePairs(gray, domain, image.Width, image.Height, rect, interpolation, sigma, threshold, transitionCode, selectCode, out MeasurePairsResult native))
            return native;
        return MeasurePairsManaged(gray, domain, image.Width, image.Height, rect, interpolation, sigma, threshold, transitionCode, selectCode);
    }

    /// <summary>建立空的計量模型。接著設定影像大小，加入直線、圓或橢圓，再套用。</summary>
    /// <remarks>
    /// 計量模型。原理：模型先是空的，寬高是 0。寬或高還沒設定時，套用不會檢查影像尺寸。
    /// 用途：準備一組之後要一起量的直線、圓或橢圓。用法：不用輸入，得到控制代碼。
    /// </remarks>
    /// <example>
    /// <code>Vizion.create_metrology_model (MetrologyHandle)</code>
    /// </example>
    /// <returns>空的計量模型。</returns>
    public static MetrologyModel CreateMetrologyModel() => new();

    /// <summary>設定計量模型的影像大小。套用時影像尺寸必須相同。</summary>
    /// <remarks>
    /// 計量模型尺寸。原理：記下 Width 與 Height。兩者都至少要 2。還沒設定時，套用不檢查尺寸。
    /// 用途：讓後面的套用確認影像和模型是同一張圖的大小。用法：給模型、寬與高。
    /// </remarks>
    /// <example>
    /// <code>Vizion.set_metrology_model_image_size (MetrologyHandle, 640, 480)</code>
    /// </example>
    /// <param name="handle">create_metrology_model 建立且尚未清除的計量模型。</param>
    /// <param name="width">影像寬。</param>
    /// <param name="height">影像高。</param>
    public static void SetMetrologyModelImageSize(MetrologyModel handle, int width, int height)
    {
        MetrologyModel model = ExpectMetrology(handle);
        if (width < 2 || height < 2)
            throw new ArgumentOutOfRangeException(nameof(width), "Width 和 Height 至少要 2");
        model.Width = width;
        model.Height = height;
    }

    /// <summary>加入直線計量物件。回傳從 0 開始的索引。</summary>
    /// <remarks>
    /// 直線計量。原理：記下名義線兩端與卡尺參數。MeasureLength1 是垂直搜尋半長，至少要 1。MeasureLength2 是沿直線的卡尺半寬，剖面會在這個寬度裡平均。GenParamName 與 GenParamValue 這版不使用。
    /// 用途：在模型裡放一條之後要擬合的邊。用法：給模型、名義線兩端與量測參數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.add_metrology_object_line_measure (MetrologyHandle, 40, 40, 200, 40, 12, 3, 1, 20, '', '', Index)</code>
    /// </example>
    /// <param name="handle">計量模型。</param>
    /// <param name="rowBegin">名義直線起點的列。</param>
    /// <param name="columnBegin">名義直線起點的行。</param>
    /// <param name="rowEnd">名義直線終點的列。</param>
    /// <param name="columnEnd">名義直線終點的行。</param>
    /// <param name="measureLength1">垂直於直線的搜尋半長。</param>
    /// <param name="measureLength2">沿直線的卡尺半寬。</param>
    /// <param name="measureSigma">平滑，像素。</param>
    /// <param name="measureThreshold">梯度門檻。</param>
    /// <param name="genParamName">這版不使用，留空字串。</param>
    /// <param name="genParamValue">這版不使用，留空字串。</param>
    /// <returns>物件索引，從 0 開始。</returns>
    public static int AddMetrologyObjectLineMeasure(MetrologyModel handle, double rowBegin, double columnBegin, double rowEnd, double columnEnd, double measureLength1, double measureLength2, double measureSigma, double measureThreshold, string genParamName, string genParamValue)
    {
        _ = genParamName;
        _ = genParamValue;
        return AddMetrologyObject(handle, "line", new Dictionary<string, double>
        {
            ["row_begin"] = rowBegin,
            ["column_begin"] = columnBegin,
            ["row_end"] = rowEnd,
            ["column_end"] = columnEnd,
        }, measureLength1, measureLength2, measureSigma, measureThreshold);
    }

    /// <summary>加入圓計量物件。回傳從 0 開始的索引。</summary>
    /// <remarks>
    /// 圓計量。原理：記下名義圓心、半徑與卡尺參數。沿名義圓取樣，每支卡尺沿切向平均 MeasureLength2，再把找到的邊緣重擬合。
    /// 用途：在模型裡放一個之後要擬合的圓。用法：給模型、名義圓與量測參數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.add_metrology_object_circle_measure (MetrologyHandle, 120, 100, 30, 12, 3, 1, 20, '', '', Index)</code>
    /// </example>
    /// <param name="handle">計量模型。</param>
    /// <param name="row">名義圓心的列。</param>
    /// <param name="column">名義圓心的行。</param>
    /// <param name="radius">名義半徑。</param>
    /// <param name="measureLength1">沿半徑方向的搜尋半長。</param>
    /// <param name="measureLength2">沿切向的卡尺半寬。</param>
    /// <param name="measureSigma">平滑，像素。</param>
    /// <param name="measureThreshold">梯度門檻。</param>
    /// <param name="genParamName">這版不使用，留空字串。</param>
    /// <param name="genParamValue">這版不使用，留空字串。</param>
    /// <returns>物件索引，從 0 開始。</returns>
    public static int AddMetrologyObjectCircleMeasure(MetrologyModel handle, double row, double column, double radius, double measureLength1, double measureLength2, double measureSigma, double measureThreshold, string genParamName, string genParamValue)
    {
        _ = genParamName;
        _ = genParamValue;
        return AddMetrologyObject(handle, "circle", new Dictionary<string, double>
        {
            ["row"] = row,
            ["column"] = column,
            ["radius"] = radius,
        }, measureLength1, measureLength2, measureSigma, measureThreshold);
    }

    /// <summary>加入橢圓計量物件。回傳從 0 開始的索引。</summary>
    /// <remarks>
    /// 橢圓計量。原理：記下名義中心、角度、兩軸與卡尺參數。沿名義橢圓的法向找邊緣，每支卡尺沿切向平均 MeasureLength2，再用這些點擬合。擬合出來的 Phi 可能和輸入差 90 度，因為兩軸可以對調。
    /// 用途：在模型裡放一個之後要擬合的橢圓。用法：給模型、名義橢圓與量測參數。Phi 是弳度，0 指向右方。
    /// </remarks>
    /// <example>
    /// <code>Vizion.add_metrology_object_ellipse_measure (MetrologyHandle, 160, 220, 0.436, 36, 22, 12, 3, 1, 20, '', '', Index)</code>
    /// </example>
    /// <param name="handle">計量模型。</param>
    /// <param name="row">名義橢圓中心的列。</param>
    /// <param name="column">名義橢圓中心的行。</param>
    /// <param name="phi">Radius1 那一軸的角度，弳度。</param>
    /// <param name="radius1">第一軸的半長。</param>
    /// <param name="radius2">第二軸的半長。</param>
    /// <param name="measureLength1">沿法向的搜尋半長。</param>
    /// <param name="measureLength2">沿切向的卡尺半寬。</param>
    /// <param name="measureSigma">平滑，像素。</param>
    /// <param name="measureThreshold">梯度門檻。</param>
    /// <param name="genParamName">這版不使用，留空字串。</param>
    /// <param name="genParamValue">這版不使用，留空字串。</param>
    /// <returns>物件索引，從 0 開始。</returns>
    public static int AddMetrologyObjectEllipseMeasure(MetrologyModel handle, double row, double column, double phi, double radius1, double radius2, double measureLength1, double measureLength2, double measureSigma, double measureThreshold, string genParamName, string genParamValue)
    {
        _ = genParamName;
        _ = genParamValue;
        return AddMetrologyObject(handle, "ellipse", new Dictionary<string, double>
        {
            ["row"] = row,
            ["column"] = column,
            ["phi"] = phi,
            ["radius1"] = radius1,
            ["radius2"] = radius2,
        }, measureLength1, measureLength2, measureSigma, measureThreshold);
    }

    /// <summary>對模型裡每個物件量測並擬合。某個物件找不到邊緣時，整個套用失敗。</summary>
    /// <remarks>
    /// 套用計量模型。原理：直線與圓用 Transition all、Select all 的卡尺取點，再做與量規相同的穩健擬合。橢圓沿法向取最強邊緣，至少 5 點才擬合。模型還沒有物件會失敗。已設定尺寸且影像大小不同會失敗。
    /// 用途：一次量完模型裡的直線、圓與橢圓。用法：給影像與計量模型。
    /// </remarks>
    /// <example>
    /// <code>Vizion.apply_metrology_model (Image, MetrologyHandle)</code>
    /// </example>
    /// <param name="image">要量測的影像。</param>
    /// <param name="handle">已經加入物件的計量模型。</param>
    public static void ApplyMetrologyModel(ImageBuffer image, MetrologyModel handle)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        MetrologyModel model = ExpectMetrology(handle);
        if (model.Objects.Count == 0)
            throw new InvalidOperationException("計量模型還沒有物件");
        if (model.Width != 0 && model.Height != 0 && (image.Width != model.Width || image.Height != model.Height))
            throw new InvalidOperationException($"影像是 {image.Width}×{image.Height}，計量模型 是 {model.Width}×{model.Height}");
        byte[] gray = image.GrayBytes();
        byte[]? domain = image.Domain == null ? null : GaugeMask(image.Domain, image.Width, image.Height);
        for (int index = 0; index < model.Objects.Count; index++)
        {
            MetrologyObject obj = model.Objects[index];
            try
            {
                obj.Result = FitMetrologyObject(gray, domain, image.Width, image.Height, obj);
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException or ArgumentOutOfRangeException)
            {
                throw new InvalidOperationException($"計量物件 {index} 失敗：{ex.Message}");
            }
        }
    }

    /// <summary>讀取計量結果。多個物件會依索引接成一條陣列。</summary>
    /// <remarks>
    /// 計量結果。原理：直線的 all_param 是起點列、起點行、終點列、終點行。圓是列、行、半徑。橢圓是列、行、角度、Radius1、Radius2。Index 可以是 all 或從 0 開始的整數。Instance 只接受 all 或 0。還沒套用會失敗。
    /// 用途：取出擬合後的幾何參數。用法：給模型、索引、Instance、result_type 與參數名。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_metrology_object_result (MetrologyHandle, 0, 'all', 'result_type', 'all_param', Parameter)</code>
    /// </example>
    /// <param name="handle">計量模型。</param>
    /// <param name="index">從 0 開始的索引，或 all。</param>
    /// <param name="instance">這版每個物件只有一個結果，填 all 或 0。</param>
    /// <param name="genParamName">結果種類，填 result_type 或空字串。</param>
    /// <param name="genParamValue">all_param 或單一參數名。</param>
    /// <returns>結果數值。</returns>
    public static double[] GetMetrologyObjectResult(MetrologyModel handle, string index, string instance, string genParamName, string genParamValue)
    {
        MetrologyModel model = ExpectMetrology(handle);
        int[] chosen = MetrologyIndices(index, model.Objects.Count);
        string which = MetroToken(instance);
        if (which is not ("all" or "0"))
            throw new ArgumentException("Instance 這版只接受 all 或 0");
        string modeName = MetroToken(genParamName);
        if (modeName is not ("" or "result_type"))
            throw new ArgumentException("GenParamName 目前只做 result_type");
        string mode = MetroToken(genParamValue);
        var values = new List<double>();
        foreach (int item in chosen)
            values.AddRange(MetrologyResultValues(model.Objects[item], mode));
        return values.ToArray();
    }

    /// <summary>把計量結果畫成輪廓。點距是 Resolution。</summary>
    /// <remarks>
    /// 計量輪廓。原理：直線依長度拆點並含終點。圓與橢圓拆成封閉輪廓，最後一點回到起點。Resolution 必須大於 0。還沒套用會失敗。輪廓點是列與行。
    /// 用途：把擬合結果畫出來或交給後續輪廓算子。用法：給模型、索引、Instance 與點距。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_metrology_object_result_contour (Contour, MetrologyHandle, 'all', 'all', 1.5)</code>
    /// </example>
    /// <param name="handle">計量模型。</param>
    /// <param name="index">從 0 開始的索引，或 all。</param>
    /// <param name="instance">這版每個物件只有一個結果，填 all 或 0。</param>
    /// <param name="resolution">輪廓點距，像素。</param>
    /// <returns>每個物件一條輪廓。</returns>
    public static EdgePoint[][] GetMetrologyObjectResultContour(MetrologyModel handle, string index, string instance, double resolution)
    {
        MetrologyModel model = ExpectMetrology(handle);
        int[] chosen = MetrologyIndices(index, model.Objects.Count);
        string which = MetroToken(instance);
        if (which is not ("all" or "0"))
            throw new ArgumentException("Instance 這版只接受 all 或 0");
        if (!(resolution > 0))
            throw new ArgumentOutOfRangeException(nameof(resolution), "Resolution 必須大於 0");
        var contours = new EdgePoint[chosen.Length][];
        for (int i = 0; i < chosen.Length; i++)
            contours[i] = MetrologyContour(model.Objects[chosen[i]], resolution);
        return contours;
    }

    /// <summary>清除計量模型。物件和結果都會清掉。之後不能再套用或讀結果。</summary>
    /// <remarks>
    /// 計量模型的清除。原理：清掉物件並標成已關閉。變數還在。已經清除的模型再清一次仍然成功，和參考實作相同。清除後套用、讀結果或改影像尺寸會失敗。
    /// 用途：結束這個計量模型，避免後面誤用。用法：把 create_metrology_model 得到的控制代碼交進來。
    /// </remarks>
    /// <example>
    /// <code>Vizion.clear_metrology_model (MetrologyHandle)</code>
    /// </example>
    /// <param name="handle">create_metrology_model 建立的計量模型。</param>
    public static void ClearMetrologyModel(MetrologyModel handle)
    {
        if (handle == null)
            throw new ArgumentException("MetrologyHandle 必須是 create_metrology_model 建立的計量模型");
        handle.Objects.Clear();
        handle.Closed = true;
    }

    static MetrologyModel ExpectMetrology(MetrologyModel handle)
    {
        if (handle == null)
            throw new ArgumentException("MetrologyHandle 必須是 create_metrology_model 建立的計量模型");
        if (handle.Closed)
            throw new InvalidOperationException("計量模型已經 clear_metrology_model");
        return handle;
    }

    static int AddMetrologyObject(MetrologyModel handle, string kind, Dictionary<string, double> nominal, double length1, double length2, double sigma, double threshold)
    {
        MetrologyModel model = ExpectMetrology(handle);
        if (length1 < 1 || length2 < 0 || sigma < 0 || threshold < 0)
            throw new ArgumentOutOfRangeException(nameof(length1), "MeasureLength1 至少要 1，其餘量測參數不能是負的");
        model.Objects.Add(new MetrologyObject(kind, nominal, length1, length2, sigma, threshold));
        return model.Objects.Count - 1;
    }

    static string MetroToken(string value) => (value ?? "").Trim().Trim('\'').Trim('"').ToLowerInvariant();

    static int[] MetrologyIndices(string index, int count)
    {
        string token = MetroToken(index);
        if (token == "all")
        {
            var all = new int[count];
            for (int i = 0; i < count; i++)
                all[i] = i;
            return all;
        }
        if (!double.TryParse(token, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double number))
            throw new ArgumentException("Index 要是 all 或從 0 開始的整數");
        int picked = (int)Math.Round(number, MidpointRounding.AwayFromZero);
        if (picked < 0 || picked >= count)
            throw new ArgumentOutOfRangeException(nameof(index), $"Index {picked} 超出範圍 0..{count - 1}");
        return new[] { picked };
    }

    static double[] MetrologyResultValues(MetrologyObject obj, string mode)
    {
        if (obj.Result == null)
            throw new InvalidOperationException("這個計量物件還沒有結果。請先 apply_metrology_model");
        string[] keys = obj.Kind switch
        {
            "line" => new[] { "row_begin", "column_begin", "row_end", "column_end" },
            "circle" => new[] { "row", "column", "radius" },
            _ => new[] { "row", "column", "phi", "radius1", "radius2" },
        };
        if (mode is "" or "all_param" or "all")
            return keys.Select(key => obj.Result[key]).ToArray();
        if (!keys.Contains(mode))
            throw new ArgumentException($"{obj.Kind} 沒有結果 {mode}。可用 {string.Join("、", keys)} 或 all_param");
        return new[] { obj.Result[mode] };
    }

    static Dictionary<string, double> FitMetrologyObject(byte[] gray, byte[]? domain, int width, int height, MetrologyObject obj)
    {
        if (obj.Kind == "line")
        {
            if (!NativeCore.TryMetrologyLine(gray, domain, width, height, obj.Nominal["row_begin"], obj.Nominal["column_begin"], obj.Nominal["row_end"], obj.Nominal["column_end"], obj.MeasureLength1, obj.MeasureLength2, obj.Sigma, obj.Threshold, out double row1, out double col1, out double row2, out double col2))
                MetrologyLineManaged(gray, domain, width, height, obj.Nominal["row_begin"], obj.Nominal["column_begin"], obj.Nominal["row_end"], obj.Nominal["column_end"], obj.MeasureLength1, obj.MeasureLength2, obj.Sigma, obj.Threshold, out row1, out col1, out row2, out col2);
            return new Dictionary<string, double>
            {
                ["row_begin"] = row1,
                ["column_begin"] = col1,
                ["row_end"] = row2,
                ["column_end"] = col2,
            };
        }
        if (obj.Kind == "circle")
        {
            if (!NativeCore.TryMetrologyCircle(gray, domain, width, height, obj.Nominal["row"], obj.Nominal["column"], obj.Nominal["radius"], obj.MeasureLength1, obj.MeasureLength2, obj.Sigma, obj.Threshold, out double row, out double column, out double radius))
                MetrologyCircleManaged(gray, domain, width, height, obj.Nominal["row"], obj.Nominal["column"], obj.Nominal["radius"], obj.MeasureLength1, obj.MeasureLength2, obj.Sigma, obj.Threshold, out row, out column, out radius);
            return new Dictionary<string, double>
            {
                ["row"] = row,
                ["column"] = column,
                ["radius"] = radius,
            };
        }
        if (!NativeCore.TryMetrologyEllipse(gray, domain, width, height, obj.Nominal["row"], obj.Nominal["column"], obj.Nominal["phi"], obj.Nominal["radius1"], obj.Nominal["radius2"], obj.MeasureLength1, obj.MeasureLength2, obj.Sigma, obj.Threshold, out double erow, out double ecol, out double phi, out double radius1, out double radius2))
            MetrologyEllipseManaged(gray, domain, width, height, obj.Nominal["row"], obj.Nominal["column"], obj.Nominal["phi"], obj.Nominal["radius1"], obj.Nominal["radius2"], obj.MeasureLength1, obj.MeasureLength2, obj.Sigma, obj.Threshold, out erow, out ecol, out phi, out radius1, out radius2);
        return new Dictionary<string, double>
        {
            ["row"] = erow,
            ["column"] = ecol,
            ["phi"] = phi,
            ["radius1"] = radius1,
            ["radius2"] = radius2,
        };
    }

    static EdgePoint[] MetrologyContour(MetrologyObject obj, double resolution)
    {
        if (obj.Result == null)
            throw new InvalidOperationException("這個計量物件還沒有結果。請先 apply_metrology_model");
        if (obj.Kind == "line")
        {
            if (NativeCore.TryMetrologyContourLine(obj.Result["row_begin"], obj.Result["column_begin"], obj.Result["row_end"], obj.Result["column_end"], resolution, out EdgePoint[] native))
                return native;
            return MetrologyContourLineManaged(obj.Result["row_begin"], obj.Result["column_begin"], obj.Result["row_end"], obj.Result["column_end"], resolution);
        }
        if (obj.Kind == "circle")
        {
            if (NativeCore.TryMetrologyContourCircle(obj.Result["row"], obj.Result["column"], obj.Result["radius"], resolution, out EdgePoint[] native))
                return native;
            return MetrologyContourCircleManaged(obj.Result["row"], obj.Result["column"], obj.Result["radius"], resolution);
        }
        if (NativeCore.TryMetrologyContourEllipse(obj.Result["row"], obj.Result["column"], obj.Result["phi"], obj.Result["radius1"], obj.Result["radius2"], resolution, out EdgePoint[] ellipse))
            return ellipse;
        return MetrologyContourEllipseManaged(obj.Result["row"], obj.Result["column"], obj.Result["phi"], obj.Result["radius1"], obj.Result["radius2"], resolution);
    }

    static MeasurePairsResult EmptyPairs() => new(
        Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(),
        Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(),
        Array.Empty<double>(), Array.Empty<double>());

    static MeasurePairsResult MeasurePairsManaged(byte[] gray, byte[]? domain, int width, int height, MeasureRectangle2 handle, int interpolation, double sigma, double threshold, int transition, int select)
    {
        var hits = MeasureAbsoluteHits(gray, domain, width, height, handle, interpolation, sigma, threshold);
        hits.Sort((left, right) => left.Distance.CompareTo(right.Distance));
        var pairs = new List<(GaugeHit First, GaugeHit Second)>();
        int index = 0;
        while (index < hits.Count - 1)
        {
            GaugeHit first = hits[index];
            GaugeHit second = hits[index + 1];
            bool opposite = first.Amplitude * second.Amplitude < 0;
            bool wanted = transition == 0 || (transition == 1 && first.Amplitude > 0) || (transition == 2 && first.Amplitude < 0);
            if (opposite && wanted)
            {
                pairs.Add((first, second));
                index += 2;
            }
            else
                index += 1;
        }
        if (pairs.Count == 0)
            return EmptyPairs();
        if (select == 2)
            pairs = pairs.GetRange(0, 1);
        else if (select == 3)
            pairs = pairs.GetRange(pairs.Count - 1, 1);
        else if (select != 0)
        {
            int best = 0;
            for (int i = 1; i < pairs.Count; i++)
            {
                if (Math.Abs(pairs[i].First.Amplitude) > Math.Abs(pairs[best].First.Amplitude))
                    best = i;
            }
            pairs = new List<(GaugeHit First, GaugeHit Second)> { pairs[best] };
        }
        var row1 = new double[pairs.Count];
        var col1 = new double[pairs.Count];
        var amp1 = new double[pairs.Count];
        var row2 = new double[pairs.Count];
        var col2 = new double[pairs.Count];
        var amp2 = new double[pairs.Count];
        var intra = new double[pairs.Count];
        var inter = new double[pairs.Count];
        double previous = 0;
        for (int i = 0; i < pairs.Count; i++)
        {
            row1[i] = pairs[i].First.Row;
            col1[i] = pairs[i].First.Column;
            amp1[i] = pairs[i].First.Amplitude;
            row2[i] = pairs[i].Second.Row;
            col2[i] = pairs[i].Second.Column;
            amp2[i] = pairs[i].Second.Amplitude;
            intra[i] = pairs[i].Second.Distance - pairs[i].First.Distance;
            inter[i] = i == 0 ? pairs[i].First.Distance : pairs[i].First.Distance - previous;
            previous = pairs[i].Second.Distance;
        }
        return new MeasurePairsResult(row1, col1, amp1, row2, col2, amp2, intra, inter);
    }

    static List<GaugeHit> MeasureAbsoluteHits(byte[] gray, byte[]? domain, int width, int height, MeasureRectangle2 handle, int interpolation, double sigma, double threshold)
    {
        double sine = Math.Sin(handle.Phi);
        double cosine = Math.Cos(handle.Phi);
        double row1 = handle.Row - handle.Length1 * sine;
        double col1 = handle.Column - handle.Length1 * cosine;
        double row2 = handle.Row + handle.Length1 * sine;
        double col2 = handle.Column + handle.Length1 * cosine;
        double real = GaugeHypot(col2 - col1, row2 - row1);
        var hits = new List<GaugeHit>();
        if (real < 1.5)
            return hits;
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
        var values = new double[locateCount];
        var gradient = new double[locateCount];
        var stamps = new double[locateCount];
        for (int index = 0; index < locateCount; index++)
        {
            stamps[index] = locateLength * index / (locateCount - 1);
            values[index] = ProfileSample(band, count, stamps[index], 1);
            gradient[index] = double.NaN;
        }
        double spacing = stamps[1] - stamps[0];
        GaugeSmooth(values, sigma, 0.5);
        for (int index = 1; index < locateCount - 1; index++)
        {
            if (double.IsFinite(values[index - 1]) && double.IsFinite(values[index + 1]))
                gradient[index] = (values[index + 1] - values[index - 1]) / (2 * 0.5);
        }
        double scale = real / Math.Max(count - 1, 1);
        for (int index = 2; index < locateCount - 2; index++)
        {
            double left = gradient[index - 1];
            double mid = gradient[index];
            double right = gradient[index + 1];
            if (!double.IsFinite(left) || !double.IsFinite(mid) || !double.IsFinite(right))
                continue;
            bool positive = mid >= threshold && mid >= left && mid > right;
            bool negative = mid <= -threshold && mid <= left && mid < right;
            if (!(positive || negative))
                continue;
            double denom = left - 2 * mid + right;
            double delta = Math.Abs(denom) < 1e-9 ? 0 : 0.5 * (left - right) / denom;
            delta = Math.Clamp(delta, -1, 1);
            double distance = (index + delta) * spacing * scale;
            hits.Add(new GaugeHit(row1 + dy * distance, col1 + dx * distance, mid, distance));
        }
        return hits;
    }

    static GaugeHit[] GaugeLocateWidth(byte[] gray, byte[]? domain, int width, int height, double column1, double row1, double column2, double row2, double sigma, double threshold, int transition, double caliperWidth)
    {
        int half = Math.Max(0, GaugeRound(caliperWidth));
        if (half == 0)
            return GaugeLocate(gray, domain, width, height, column1, row1, column2, row2, sigma, threshold, transition);
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1.5)
            return Array.Empty<GaugeHit>();
        const double step = 0.5;
        int count = (int)(length / step) + 1;
        dx /= length;
        dy /= length;
        double nx = -dy;
        double ny = dx;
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
            double sum = 0;
            int finite = 0;
            for (int offset = -half; offset <= half; offset++)
            {
                double value = GaugeSample(gray, domain, width, height, xs[i] + nx * offset, ys[i] + ny * offset);
                if (double.IsFinite(value))
                {
                    sum += value;
                    finite++;
                }
            }
            values[i] = finite == 0 ? double.NaN : sum / finite;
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

    static List<(double X, double Y)> MetrologyAlong(byte[] gray, byte[]? domain, int width, int height, double x0, double y0, double x1, double y1, double tolerance, double sigma, double threshold, double caliperWidth)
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
        var points = new List<(double X, double Y)>();
        for (int index = 0; index < count; index++)
        {
            double t = length * (index + 0.5) / count;
            double cx = x0 + dx * t;
            double cy = y0 + dy * t;
            GaugeHit[] found = GaugePick(GaugeLocateWidth(gray, domain, width, height, cx - nx * tolerance, cy - ny * tolerance, cx + nx * tolerance, cy + ny * tolerance, sigma, threshold, 0, caliperWidth), 1);
            if (found.Length > 0)
                points.Add((found[0].Column, found[0].Row));
        }
        return points;
    }

    static void MetrologyLineManaged(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double length1, double length2, double sigma, double threshold, out double outRow1, out double outColumn1, out double outRow2, out double outColumn2)
    {
        double dx = column2 - column1;
        double dy = row2 - row1;
        double length = GaugeHypot(dx, dy);
        if (length < 1e-6)
            throw new InvalidOperationException("直線量規至少要 2 像素");
        if (length1 < 1)
            throw new InvalidOperationException("Tolerance 不能小於 1");
        dx /= length;
        dy /= length;
        GaugeShrink(column1, row1, column2, row2, Math.Min(4, length * 0.08), out double sx0, out double sy0, out double sx1, out double sy1);
        var points = MetrologyAlong(gray, domain, width, height, sx0, sy0, sx1, sy1, length1, sigma, threshold, length2);
        if (points.Count < 2)
            throw new InvalidOperationException("直線量規找不到足夠的邊緣。請加長名義直線、加大 Tolerance，或降低 Threshold");
        var fit = GaugeRefit(points, dx, dy);
        var start = GaugeProject(fit.Ox, fit.Oy, fit.Dx, fit.Dy, column1, row1);
        var end = GaugeProject(fit.Ox, fit.Oy, fit.Dx, fit.Dy, column2, row2);
        outRow1 = start.Y;
        outColumn1 = start.X;
        outRow2 = end.Y;
        outColumn2 = end.X;
    }

    static void MetrologyCircleManaged(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double length1, double length2, double sigma, double threshold, out double outRow, out double outColumn, out double outRadius)
    {
        if (radius < 1)
            throw new InvalidOperationException("Radius 不能小於 1");
        if (length1 < 1)
            throw new InvalidOperationException("Tolerance 不能小於 1");
        int count = GaugeRound(Math.Tau * radius / 4);
        if (count < 24)
            count = 24;
        if (count > 72)
            count = 72;
        double inner = Math.Max(0, radius - length1);
        double outer = radius + length1;
        var points = new List<(double X, double Y)>();
        for (int index = 0; index < count; index++)
        {
            double angle = Math.Tau * index / count;
            double dx = Math.Cos(angle);
            double dy = Math.Sin(angle);
            GaugeHit[] found = GaugePick(GaugeLocateWidth(gray, domain, width, height, column + dx * inner, row + dy * inner, column + dx * outer, row + dy * outer, sigma, threshold, 0, length2), 1);
            if (found.Length > 0)
                points.Add((found[0].Column, found[0].Row));
        }
        if (points.Count < 3)
            throw new InvalidOperationException("圓量規找不到足夠的邊緣。請把名義圓心移近真實圓心、加大 Tolerance，或降低 Threshold");
        var fit = GaugeRefitCircle(points, row, column, radius, length1);
        outRow = fit.Row;
        outColumn = fit.Column;
        outRadius = fit.Radius;
    }

    static void MetrologyEllipseManaged(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double radius1, double radius2, double length1, double length2, double sigma, double threshold, out double outRow, out double outColumn, out double outPhi, out double outRadius1, out double outRadius2)
    {
        var points = new List<(float X, float Y)>();
        for (int index = 0; index < 36; index++)
        {
            double theta = index * Math.Tau / 36;
            double edgeRow = row + radius1 * Math.Cos(theta) * Math.Sin(phi) + radius2 * Math.Sin(theta) * Math.Cos(phi);
            double edgeCol = column + radius1 * Math.Cos(theta) * Math.Cos(phi) - radius2 * Math.Sin(theta) * Math.Sin(phi);
            double normalCol = edgeCol - column;
            double normalRow = edgeRow - row;
            double norm = GaugeHypot(normalCol, normalRow);
            if (norm < 1e-12)
                norm = 1;
            normalCol /= norm;
            normalRow /= norm;
            GaugeHit[] hits = GaugeLocateWidth(gray, domain, width, height, edgeCol - normalCol * length1, edgeRow - normalRow * length1, edgeCol + normalCol * length1, edgeRow + normalRow * length1, sigma, threshold, 0, length2);
            if (hits.Length == 0)
                continue;
            GaugeHit best = hits[0];
            for (int i = 1; i < hits.Length; i++)
            {
                if (Math.Abs(hits[i].Amplitude) > Math.Abs(best.Amplitude))
                    best = hits[i];
            }
            points.Add(((float)best.Column, (float)best.Row));
        }
        if (points.Count < 5)
            throw new InvalidOperationException("橢圓量規找不到足夠的邊緣");
        FitEllipseManaged(points, out outRow, out outColumn, out outPhi, out outRadius1, out outRadius2);
    }

    static void FitEllipseManaged(List<(float X, float Y)> points, out double row, out double column, out double phi, out double radius1, out double radius2)
    {
        int n = points.Count;
        float cx = 0;
        float cy = 0;
        foreach (var point in points)
        {
            cx += point.X;
            cy += point.Y;
        }
        cx /= n;
        cy /= n;
        double s = 0;
        foreach (var point in points)
            s += Math.Abs(point.X - cx) + Math.Abs(point.Y - cy);
        const float fltEps = 1.1920928955078125e-07f;
        double scale = 100.0 / (s > fltEps ? s : fltEps);
        var design = new double[n * 5];
        var rhs = new double[n];
        for (int i = 0; i < n; i++)
        {
            double x = (points[i].X - cx) * scale;
            double y = (points[i].Y - cy) * scale;
            rhs[i] = 10000.0;
            design[i * 5] = -x * x;
            design[i * 5 + 1] = -y * y;
            design[i * 5 + 2] = -x * y;
            design[i * 5 + 3] = x;
            design[i * 5 + 4] = y;
        }
        double[] gfp = MetroLstsq(design, n, 5, rhs);
        double[] rp = MetroLstsq(new[] { 2 * gfp[0], gfp[2], gfp[2], 2 * gfp[1] }, 2, 2, new[] { gfp[3], gfp[4] });
        for (int i = 0; i < n; i++)
        {
            double x = (points[i].X - cx) * scale;
            double y = (points[i].Y - cy) * scale;
            double dx = x - rp[0];
            double dy = y - rp[1];
            rhs[i] = 1.0;
            design[i * 3] = dx * dx;
            design[i * 3 + 1] = dy * dy;
            design[i * 3 + 2] = dx * dy;
        }
        gfp = MetroLstsq(design, n, 3, rhs);
        double angle = -0.5 * Math.Atan2(gfp[2], gfp[1] - gfp[0]);
        double t = Math.Abs(gfp[2]) > 1e-8 ? gfp[2] / Math.Sin(-2.0 * angle) : gfp[1] - gfp[0];
        double axis1 = Math.Abs(gfp[0] + gfp[1] - t);
        if (axis1 > 1e-8)
            axis1 = Math.Sqrt(2.0 / axis1);
        double axis2 = Math.Abs(gfp[0] + gfp[1] + t);
        if (axis2 > 1e-8)
            axis2 = Math.Sqrt(2.0 / axis2);
        float boxX = (float)(rp[0] / scale) + cx;
        float boxY = (float)(rp[1] / scale) + cy;
        float boxW = (float)(axis1 * 2.0 / scale);
        float boxH = (float)(axis2 * 2.0 / scale);
        float boxAngle = 0;
        if (boxW > boxH)
        {
            (boxW, boxH) = (boxH, boxW);
            boxAngle = (float)(90.0 + angle * 180.0 / Math.PI);
        }
        if (boxAngle < -180)
            boxAngle += 360;
        if (boxAngle > 360)
            boxAngle -= 360;
        column = boxX;
        row = boxY;
        phi = boxAngle * Math.PI / 180.0;
        radius1 = boxW / 2.0;
        radius2 = boxH / 2.0;
    }

    static double[] MetroLstsq(double[] a, int rows, int cols, double[] b)
    {
        var ata = new double[cols, cols];
        var vec = new double[cols, cols];
        var atb = new double[cols];
        for (int k = 0; k < rows; k++)
        {
            for (int i = 0; i < cols; i++)
            {
                atb[i] += a[k * cols + i] * b[k];
                for (int j = 0; j < cols; j++)
                    ata[i, j] += a[k * cols + i] * a[k * cols + j];
            }
        }
        for (int i = 0; i < cols; i++)
            vec[i, i] = 1;
        for (int iter = 0; iter < 64; iter++)
        {
            double maxv = 0;
            int p = 0;
            int q = 1;
            for (int i = 0; i < cols; i++)
            {
                for (int j = i + 1; j < cols; j++)
                {
                    if (Math.Abs(ata[i, j]) > maxv)
                    {
                        maxv = Math.Abs(ata[i, j]);
                        p = i;
                        q = j;
                    }
                }
            }
            if (maxv < 1e-18)
                break;
            double app = ata[p, p];
            double aqq = ata[q, q];
            double apq = ata[p, q];
            double tau = (aqq - app) / (2.0 * apq);
            double rot = (tau >= 0 ? 1.0 : -1.0) / (Math.Abs(tau) + Math.Sqrt(1.0 + tau * tau));
            double c = 1.0 / Math.Sqrt(1.0 + rot * rot);
            double s = rot * c;
            ata[p, p] = app - rot * apq;
            ata[q, q] = aqq + rot * apq;
            ata[p, q] = 0;
            ata[q, p] = 0;
            for (int i = 0; i < cols; i++)
            {
                if (i == p || i == q)
                    continue;
                double aip = ata[i, p];
                double aiq = ata[i, q];
                ata[i, p] = c * aip - s * aiq;
                ata[p, i] = ata[i, p];
                ata[i, q] = s * aip + c * aiq;
                ata[q, i] = ata[i, q];
            }
            for (int i = 0; i < cols; i++)
            {
                double vip = vec[i, p];
                double viq = vec[i, q];
                vec[i, p] = c * vip - s * viq;
                vec[i, q] = s * vip + c * viq;
            }
        }
        var x = new double[cols];
        for (int j = 0; j < cols; j++)
        {
            double eval = ata[j, j];
            if (eval < 1e-18)
                continue;
            double proj = 0;
            for (int i = 0; i < cols; i++)
                proj += vec[i, j] * atb[i];
            proj /= eval;
            for (int i = 0; i < cols; i++)
                x[i] += vec[i, j] * proj;
        }
        return x;
    }

    static EdgePoint[] MetrologyContourLineManaged(double row1, double column1, double row2, double column2, double resolution)
    {
        double length = GaugeHypot(column2 - column1, row2 - row1);
        double spacing = Math.Max(resolution, 0.5);
        int count = Math.Max(1, (int)Math.Ceiling(length / spacing));
        var points = new EdgePoint[count + 1];
        for (int index = 0; index <= count; index++)
            points[index] = new EdgePoint(row1 + (row2 - row1) * index / count, column1 + (column2 - column1) * index / count);
        return points;
    }

    static EdgePoint[] MetrologyContourCircleManaged(double row, double column, double radius, double resolution)
    {
        double spacing = Math.Max(resolution, 0.5);
        int count = Math.Max(12, (int)Math.Ceiling(Math.Tau * Math.Max(radius, 1.0) / spacing));
        var points = new EdgePoint[count + 1];
        for (int index = 0; index <= count; index++)
        {
            double angle = Math.Tau * index / count;
            points[index] = new EdgePoint(row + radius * Math.Sin(angle), column + radius * Math.Cos(angle));
        }
        return points;
    }

    static EdgePoint[] MetrologyContourEllipseManaged(double row, double column, double phi, double radius1, double radius2, double resolution)
    {
        double spacing = Math.Max(resolution, 0.5);
        double perimeter = Math.Tau * Math.Sqrt((radius1 * radius1 + radius2 * radius2) / 2.0);
        int count = Math.Max(16, (int)Math.Ceiling(Math.Max(perimeter, 1.0) / spacing));
        var points = new EdgePoint[count + 1];
        for (int index = 0; index <= count; index++)
        {
            double theta = Math.Tau * index / count;
            double col = column + radius1 * Math.Cos(theta) * Math.Cos(phi) - radius2 * Math.Sin(theta) * Math.Sin(phi);
            double rowAt = row + radius1 * Math.Cos(theta) * Math.Sin(phi) + radius2 * Math.Sin(theta) * Math.Cos(phi);
            points[index] = new EdgePoint(rowAt, col);
        }
        return points;
    }
}
