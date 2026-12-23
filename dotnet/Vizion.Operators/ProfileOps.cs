namespace Vizion;

public static partial class Operators
{
    /// <summary>建立量測弧。角度 0 朝右，正的掃描角順時針。</summary>
    /// <remarks>
    /// 量測弧。原理：記下圓心、半徑、起始角、掃描角、環半寬、影像尺寸與內插。剖面沿弧長每 0.5 像素取一點，AnnulusRadius 是半徑方向要平均的半寬。半徑必須大於 0，AngleExtent 不能是 0，AnnulusRadius 不能是負的。Width 和 Height 至少要 2。圓弧可以超出影像，超出的取樣是空值。
    /// 用途：準備一條之後要讀剖面、找門檻或找邊緣的圓弧。用法：給圓心、半徑、起始角、掃描角、半寬、影像寬高與內插，得到控制代碼。
    /// </remarks>
    /// <example>
    /// <code>Vizion.gen_measure_arc (30, 40, 10, 0, rad(180), 0, 80, 60, 'bilinear', MeasureHandle)</code>
    /// </example>
    /// <param name="row">圓心的列。</param>
    /// <param name="column">圓心的行。</param>
    /// <param name="radius">半徑，像素。</param>
    /// <param name="angleStart">起始角，弳度。0 朝右。</param>
    /// <param name="angleExtent">掃過的角度，弳度。正值順時針。</param>
    /// <param name="annulus">沿半徑方向的半寬，像素。</param>
    /// <param name="width">影像寬。</param>
    /// <param name="height">影像高。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear 或 bicubic。</param>
    /// <returns>量測弧控制代碼。</returns>
    public static MeasureArc GenMeasureArc(double row, double column, double radius, double angleStart, double angleExtent, double annulus, int width, int height, string interpolation)
    {
        string mode = (interpolation ?? "bilinear").Trim().Trim('\'').Trim('"').ToLowerInvariant();
        if (mode is not ("nearest_neighbor" or "bilinear" or "bicubic"))
            throw new ArgumentException("Interpolation 只能是 nearest_neighbor、bilinear 或 bicubic");
        if (!(radius > 0))
            throw new ArgumentOutOfRangeException(nameof(radius), "半徑必須大於 0");
        if (Math.Abs(angleExtent) < 1e-9)
            throw new ArgumentOutOfRangeException(nameof(angleExtent), "AngleExtent 不能是 0");
        if (annulus < 0)
            throw new ArgumentOutOfRangeException(nameof(annulus), "AnnulusRadius 不能是負的");
        if (width < 2 || height < 2)
            throw new ArgumentOutOfRangeException(nameof(width), "Width 和 Height 至少要 2");
        return new MeasureArc(row, column, radius, angleStart, angleExtent, annulus, width, height, mode);
    }

    /// <summary>讀出量測矩形或量測弧的灰階剖面。</summary>
    /// <remarks>
    /// 量測剖面。原理：直線或弧都沿中心每 0.5 像素取一點，垂直方向用 Length2 或 AnnulusRadius 平均。彩色先轉成亮度。超出影像或定義域的點是 NaN。控制代碼無效、已關閉，或影像尺寸不同，會失敗。
    /// 用途：看量測帶上的灰階變化，再交給一維函數。用法：給影像和量測控制代碼。
    /// </remarks>
    /// <example>
    /// <code>Vizion.measure_projection (Image, MeasureHandle, GrayValues)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="handle">尚未關閉的量測矩形或量測弧。</param>
    /// <returns>沿量測方向的灰階。</returns>
    public static double[] MeasureProjection(ImageBuffer image, MeasureObject handle)
    {
        PrepareMeasure(image, handle, out byte[] gray, out byte[]? domain, out int interpolation, out int kind, out double phi, out double length1, out double length2, out double extent);
        if (NativeCore.TryMeasureProfile(gray, domain, image.Width, image.Height, kind, handle.Row, handle.Column, phi, length1, length2, extent, interpolation, out double[] native))
            return native;
        return MeasureProfileManaged(gray, domain, image.Width, image.Height, kind, handle.Row, handle.Column, phi, length1, length2, extent, interpolation);
    }

    /// <summary>找剖面灰階跨過門檻的位置。找不到時回傳空陣列。</summary>
    /// <remarks>
    /// 門檻交點。原理：先讀剖面，Sigma 大於 0 時平滑，再找由小到大或由大到小經過 Threshold 的位置，交點用線性內插。Distance 是離起點的距離。Select 只能是 all、first 或 last。Sigma 不能是負的。
    /// 用途：找灰階跨過指定值的位置，不是找梯度峰。用法：給影像、量測、Sigma、Threshold 與 Select。
    /// </remarks>
    /// <example>
    /// <code>Vizion.measure_thresh (Image, MeasureHandle, 0, 40, 'all', RowThresh, ColumnThresh, Distance)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <param name="handle">尚未關閉的量測矩形或量測弧。</param>
    /// <param name="sigma">平滑，像素。0 表示不平滑。</param>
    /// <param name="threshold">灰階門檻。</param>
    /// <param name="select">all、first 或 last。</param>
    /// <returns>過門檻的列、行與距離。</returns>
    public static MeasureThreshResult MeasureThresh(ImageBuffer image, MeasureObject handle, double sigma, double threshold, string select)
    {
        if (sigma < 0)
            throw new ArgumentOutOfRangeException(nameof(sigma), "Sigma 不能是負的");
        string choice = MetroToken(select);
        int selectCode = choice switch
        {
            "all" => 0,
            "first" => 1,
            "last" => 2,
            _ => throw new ArgumentException("Select 只能是 all、first 或 last"),
        };
        PrepareMeasure(image, handle, out byte[] gray, out byte[]? domain, out int interpolation, out int kind, out double phi, out double length1, out double length2, out double extent);
        if (NativeCore.TryMeasureThresh(gray, domain, image.Width, image.Height, kind, handle.Row, handle.Column, phi, length1, length2, extent, interpolation, sigma, threshold, selectCode, out MeasureThreshResult native))
            return native;
        return MeasureThreshManaged(gray, domain, image.Width, image.Height, kind, handle.Row, handle.Column, phi, length1, length2, extent, interpolation, sigma, threshold, selectCode);
    }

    /// <summary>移動量測矩形或量測弧的中心。方向、長度和半徑不變。</summary>
    /// <remarks>
    /// 平移量測。原理：直接改這個控制代碼的中心列與中心行，不另建新的量測。原來的變數就是移動後的量測。已關閉的量測不能移動。
    /// 用途：把同一條量測帶移到另一個位置再量。用法：給量測控制代碼與新的中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.translate_measure (MeasureHandle, 30, 50)</code>
    /// </example>
    /// <param name="handle">尚未關閉的量測矩形或量測弧。</param>
    /// <param name="row">新的中心列。</param>
    /// <param name="column">新的中心行。</param>
    public static void TranslateMeasure(MeasureObject handle, double row, double column)
    {
        MeasureObject measure = ExpectMeasure(handle);
        measure.Row = row;
        measure.Column = column;
    }

    /// <summary>用嚴格遞增的 X 與對應的 Y 建立一維函數。</summary>
    /// <remarks>
    /// 一維函數。原理：X 和 Y 等長，至少兩點，X 要一個比一個大。之後用線性內插讀值。長度不符、點數不足或 X 沒有嚴格遞增會失敗。
    /// 用途：把量到的點收成可以內插的函數。用法：給 X 與 Y。
    /// </remarks>
    /// <example>
    /// <code>Vizion.create_funct_1d_pairs ([0, 2], [10, 30], Function)</code>
    /// </example>
    /// <param name="x">自變數，要嚴格遞增。</param>
    /// <param name="y">函數值。</param>
    /// <returns>一維函數。</returns>
    public static Funct1D CreateFunct1DPairs(double[] x, double[] y)
    {
        if (x == null || y == null || x.Length < 2 || x.Length != y.Length)
            throw new ArgumentException("X 和 Y 至少要兩個點，而且長度要相同");
        for (int i = 1; i < x.Length; i++)
        {
            if (x[i] <= x[i - 1])
                throw new ArgumentException("X 要嚴格遞增");
        }
        return new Funct1D((double[])x.Clone(), (double[])y.Clone());
    }

    /// <summary>用一串 Y 建立一維函數。X 自動是 0、1、2。</summary>
    /// <remarks>
    /// 陣列函數。原理：Y 至少要兩個數，X 依序是 0 到最後一個索引。
    /// 用途：把一串取樣值收成函數。用法：給 Y。
    /// </remarks>
    /// <example>
    /// <code>Vizion.create_funct_1d_array ([4, 8, 6], Function)</code>
    /// </example>
    /// <param name="y">函數值，至少兩個。</param>
    /// <returns>一維函數。</returns>
    public static Funct1D CreateFunct1DArray(double[] y)
    {
        if (y == null || y.Length < 2)
            throw new ArgumentException("Y 至少要兩個數");
        var x = new double[y.Length];
        for (int i = 0; i < y.Length; i++)
            x[i] = i;
        return new Funct1D(x, (double[])y.Clone());
    }

    /// <summary>讀一維函數在指定 X 的值。範圍裡用線性內插。</summary>
    /// <remarks>
    /// 函數取值。原理：範圍裡線性內插。constant 沿用端點，zero 在外面是 0，mirror 對折，cyclic 循環，error 超出範圍會失敗。
    /// 用途：在節點之間讀函數值。用法：給函數、X 與 Border。
    /// </remarks>
    /// <example>
    /// <code>Vizion.get_y_value_funct_1d (Function, 1, 'constant', Y)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <param name="x">要讀的自變數。</param>
    /// <param name="border">constant、zero、mirror、cyclic 或 error。</param>
    /// <returns>內插後的函數值。</returns>
    public static double[] GetYValueFunct1D(Funct1D function, double[] x, string border)
    {
        Funct1D funct = ExpectFunct(function);
        if (x == null)
            throw new ArgumentNullException(nameof(x));
        int borderCode = FunctBorder(border);
        if (NativeCore.TryFunctValues(funct.X, funct.Y, x, borderCode, out double[] native))
            return native;
        return FunctValuesManaged(funct.X, funct.Y, x, borderCode);
    }

    /// <summary>從 XMin 走到不超過 XMax，依固定間隔取樣一維函數。</summary>
    /// <remarks>
    /// 函數取樣。原理：點數是 floor((XMax-XMin)/XStep+1e-9)+1，第 i 點是 XMin+i*XStep。XStep 必須大於 0，XMax 不能小於 XMin。超出範圍時依 Border 處理。
    /// 用途：把函數收成等間隔的 Y。用法：給函數、起點、終點、間隔與 Border。
    /// </remarks>
    /// <example>
    /// <code>Vizion.sample_funct_1d (Function, 0, 2, 1, 'constant', Y)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <param name="xMin">起始 X，含。</param>
    /// <param name="xMax">結束 X，含。</param>
    /// <param name="xStep">間隔，必須大於 0。</param>
    /// <param name="border">constant、zero、mirror、cyclic 或 error。</param>
    /// <returns>取樣後的函數值。</returns>
    public static double[] SampleFunct1D(Funct1D function, double xMin, double xMax, double xStep, string border)
    {
        Funct1D funct = ExpectFunct(function);
        if (!(xStep > 0))
            throw new ArgumentOutOfRangeException(nameof(xStep), "XStep 必須大於 0");
        if (xMax < xMin)
            throw new ArgumentException("XMax 不能小於 XMin");
        int borderCode = FunctBorder(border);
        if (NativeCore.TryFunctSample(funct.X, funct.Y, xMin, xMax, xStep, borderCode, out double[] native))
            return native;
        int count = (int)Math.Floor((xMax - xMin) / xStep + 1e-9) + 1;
        var query = new double[count];
        for (int i = 0; i < count; i++)
            query[i] = xMin + i * xStep;
        return FunctValuesManaged(funct.X, funct.Y, query, borderCode);
    }

    /// <summary>找一維函數為 0 的 X。沒有零點時回傳空陣列。</summary>
    /// <remarks>
    /// 零點。原理：剛好是 0 的點會留下；連續 0 只記這一段的起點。兩點之間跨過 0 時用線性內插。最後一點若是 0 且前一點不是 0，也會留下。
    /// 用途：找函數穿過零的位置。用法：給一維函數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.zero_crossings_funct_1d (Function, ZeroCrossings)</code>
    /// </example>
    /// <param name="function">一維函數。</param>
    /// <returns>函數為 0 的 X。</returns>
    public static double[] ZeroCrossingsFunct1D(Funct1D function)
    {
        Funct1D funct = ExpectFunct(function);
        if (NativeCore.TryFunctZeros(funct.X, funct.Y, out double[] native))
            return native;
        return FunctZerosManaged(funct.X, funct.Y);
    }

    static void PrepareMeasure(ImageBuffer image, MeasureObject handle, out byte[] gray, out byte[]? domain, out int interpolation, out int kind, out double phi, out double length1, out double length2, out double extent)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        MeasureObject measure = ExpectMeasure(handle);
        if (image.Width != measure.Width || image.Height != measure.Height)
            throw new InvalidOperationException($"影像是 {image.Width}×{image.Height}，量測 是 {measure.Width}×{measure.Height}");
        interpolation = MeasureInterpolation(measure.Interpolation);
        gray = image.GrayBytes();
        domain = image.Domain == null ? null : GaugeMask(image.Domain, image.Width, image.Height);
        if (measure is MeasureArc arc)
        {
            kind = 1;
            phi = arc.AngleStart;
            length1 = arc.Radius;
            length2 = arc.Annulus;
            extent = arc.AngleExtent;
            return;
        }
        if (measure is not MeasureRectangle2 rect)
            throw new ArgumentException("MeasureHandle 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
        kind = 0;
        phi = rect.Phi;
        length1 = rect.Length1;
        length2 = rect.Length2;
        extent = 0;
    }

    static MeasureObject ExpectMeasure(MeasureObject handle)
    {
        if (handle == null)
            throw new ArgumentException("MeasureHandle 必須是 gen_measure_rectangle2 或 gen_measure_arc 建立的量測");
        if (handle.Closed)
            throw new InvalidOperationException("量測物件已經 close_measure");
        return handle;
    }

    static Funct1D ExpectFunct(Funct1D function)
    {
        if (function == null)
            throw new ArgumentException("Function 必須是 create_funct_1d_pairs 建立的函數");
        return function;
    }

    static int FunctBorder(string border)
    {
        return MetroToken(border) switch
        {
            "constant" => 0,
            "zero" => 1,
            "mirror" => 2,
            "cyclic" => 3,
            "error" => 4,
            _ => throw new ArgumentException("Border 只能是 constant、zero、mirror、cyclic 或 error"),
        };
    }

    static double[] MeasureProfileManaged(byte[] gray, byte[]? domain, int width, int height, int kind, double row, double column, double phi, double length1, double length2, double extent, int interpolation)
    {
        BuildMeasurePath(kind, row, column, phi, length1, length2, extent, out double[] rows, out double[] cols, out _, out double[] nrow, out double[] ncol, out double thickness);
        var profile = new double[rows.Length];
        MeanMeasureProfile(gray, domain, width, height, interpolation, rows, cols, nrow, ncol, thickness, profile);
        return profile;
    }

    static MeasureThreshResult MeasureThreshManaged(byte[] gray, byte[]? domain, int width, int height, int kind, double row, double column, double phi, double length1, double length2, double extent, int interpolation, double sigma, double threshold, int select)
    {
        BuildMeasurePath(kind, row, column, phi, length1, length2, extent, out double[] rows, out double[] cols, out double[] dist, out double[] nrow, out double[] ncol, out double thickness);
        var profile = new double[rows.Length];
        MeanMeasureProfile(gray, domain, width, height, interpolation, rows, cols, nrow, ncol, thickness, profile);
        GaugeSmooth(profile, sigma, 0.5);
        var hitRows = new List<double>();
        var hitCols = new List<double>();
        var hitDist = new List<double>();
        for (int index = 0; index < profile.Length - 1; index++)
        {
            double previous = profile[index];
            double current = profile[index + 1];
            if (!double.IsFinite(previous) || !double.IsFinite(current))
                continue;
            bool crossed = (previous < threshold && current >= threshold) || (previous >= threshold && current < threshold);
            if (!crossed)
                continue;
            double delta = current - previous;
            double blend = Math.Abs(delta) > 1e-12 ? (threshold - previous) / delta : 0;
            blend = Math.Clamp(blend, 0, 1);
            hitRows.Add(rows[index] * (1 - blend) + rows[index + 1] * blend);
            hitCols.Add(cols[index] * (1 - blend) + cols[index + 1] * blend);
            hitDist.Add(dist[index] * (1 - blend) + dist[index + 1] * blend);
        }
        if (hitRows.Count == 0)
            return new MeasureThreshResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (select == 1)
            return new MeasureThreshResult(new[] { hitRows[0] }, new[] { hitCols[0] }, new[] { hitDist[0] });
        if (select == 2)
            return new MeasureThreshResult(new[] { hitRows[^1] }, new[] { hitCols[^1] }, new[] { hitDist[^1] });
        return new MeasureThreshResult(hitRows.ToArray(), hitCols.ToArray(), hitDist.ToArray());
    }

    static void BuildMeasurePath(int kind, double row, double column, double phi, double length1, double length2, double extent, out double[] rows, out double[] cols, out double[] dist, out double[] nrow, out double[] ncol, out double thickness)
    {
        double length;
        if (kind == 0)
        {
            double sine = Math.Sin(phi);
            double cosine = Math.Cos(phi);
            double row1 = row - length1 * sine;
            double col1 = column - length1 * cosine;
            double row2 = row + length1 * sine;
            double col2 = column + length1 * cosine;
            length = GaugeHypot(col2 - col1, row2 - row1);
            if (length < 1e-9)
                throw new InvalidOperationException("量測長度是 0");
            int count = Math.Max((int)(length / 0.5) + 1, 2);
            rows = new double[count];
            cols = new double[count];
            dist = new double[count];
            nrow = new double[count];
            ncol = new double[count];
            for (int index = 0; index < count; index++)
            {
                double blend = (double)index / (count - 1);
                rows[index] = row1 + (row2 - row1) * blend;
                cols[index] = col1 + (col2 - col1) * blend;
                dist[index] = length * blend;
                nrow[index] = (col2 - col1) / length;
                ncol[index] = -((row2 - row1) / length);
            }
            thickness = length2;
            return;
        }
        length = Math.Abs(length1 * extent);
        if (length < 1e-9)
            throw new InvalidOperationException("弧長是 0");
        int arcCount = Math.Max((int)(length / 0.5) + 1, 2);
        rows = new double[arcCount];
        cols = new double[arcCount];
        dist = new double[arcCount];
        nrow = new double[arcCount];
        ncol = new double[arcCount];
        for (int index = 0; index < arcCount; index++)
        {
            double blend = (double)index / (arcCount - 1);
            double angle = phi + extent * blend;
            rows[index] = row + length1 * Math.Sin(angle);
            cols[index] = column + length1 * Math.Cos(angle);
            dist[index] = length * blend;
            nrow[index] = Math.Sin(angle);
            ncol[index] = Math.Cos(angle);
        }
        thickness = length2;
    }

    static void MeanMeasureProfile(byte[] gray, byte[]? domain, int width, int height, int interpolation, double[] rows, double[] cols, double[] nrow, double[] ncol, double thickness, double[] profile)
    {
        int half = Math.Max(0, GaugeRound(thickness));
        for (int index = 0; index < rows.Length; index++)
        {
            double sum = 0;
            int finite = 0;
            for (int offset = -half; offset <= half; offset++)
            {
                double value = MeasureSample(gray, domain, width, height, cols[index] + ncol[index] * offset, rows[index] + nrow[index] * offset, interpolation);
                if (double.IsFinite(value))
                {
                    sum += value;
                    finite++;
                }
            }
            profile[index] = finite == 0 ? double.NaN : sum / finite;
        }
    }

    static MeasurePosResult MeasurePosArcManaged(byte[] gray, byte[]? domain, int width, int height, MeasureArc arc, int interpolation, double sigma, double threshold, int transition, int select)
    {
        List<GaugeHit> hits = ArcAbsoluteHits(gray, domain, width, height, arc, interpolation, sigma, threshold, transition);
        hits.Sort((left, right) => left.Distance.CompareTo(right.Distance));
        if (hits.Count == 0)
            return new MeasurePosResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (select == 2)
            hits = hits.GetRange(0, 1);
        else if (select == 3)
            hits = hits.GetRange(hits.Count - 1, 1);
        else if (select != 0)
        {
            int best = 0;
            for (int index = 1; index < hits.Count; index++)
            {
                if (Math.Abs(hits[index].Amplitude) > Math.Abs(hits[best].Amplitude))
                    best = index;
            }
            hits = new List<GaugeHit> { hits[best] };
        }
        var rows = new double[hits.Count];
        var columns = new double[hits.Count];
        var amplitudes = new double[hits.Count];
        var distances = new double[hits.Count];
        for (int index = 0; index < hits.Count; index++)
        {
            rows[index] = hits[index].Row;
            columns[index] = hits[index].Column;
            amplitudes[index] = hits[index].Amplitude;
            distances[index] = index == 0 ? hits[index].Distance : hits[index].Distance - hits[index - 1].Distance;
        }
        return new MeasurePosResult(rows, columns, amplitudes, distances);
    }

    static MeasurePairsResult MeasurePairsArcManaged(byte[] gray, byte[]? domain, int width, int height, MeasureArc arc, int interpolation, double sigma, double threshold, int transition, int select)
    {
        List<GaugeHit> hits = ArcAbsoluteHits(gray, domain, width, height, arc, interpolation, sigma, threshold, 0);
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

    static List<GaugeHit> ArcAbsoluteHits(byte[] gray, byte[]? domain, int width, int height, MeasureArc arc, int interpolation, double sigma, double threshold, int transition)
    {
        var hits = new List<GaugeHit>();
        double length = Math.Abs(arc.Radius * arc.AngleExtent);
        if (length < 1.5)
            return hits;
        int count = (int)(length / 0.5) + 1;
        int half = Math.Max(0, GaugeRound(arc.Annulus));
        var band = new double[count * 3];
        for (int index = 0; index < count; index++)
        {
            double blend = (double)index / (count - 1);
            double angle = arc.AngleStart + arc.AngleExtent * blend;
            double sampleRow = arc.Row + arc.Radius * Math.Sin(angle);
            double sampleCol = arc.Column + arc.Radius * Math.Cos(angle);
            double sum = 0;
            int finite = 0;
            for (int offset = -half; offset <= half; offset++)
            {
                double value = MeasureSample(gray, domain, width, height, sampleCol + Math.Cos(angle) * offset, sampleRow + Math.Sin(angle) * offset, interpolation);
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
        double scale = length / Math.Max(count - 1, 1);
        for (int index = 2; index < locateCount - 2; index++)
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
            double distance = (index + delta) * spacing * scale;
            double angle = arc.AngleStart + arc.AngleExtent * (distance / length);
            hits.Add(new GaugeHit(arc.Row + arc.Radius * Math.Sin(angle), arc.Column + arc.Radius * Math.Cos(angle), mid, distance));
        }
        return hits;
    }

    static double[] FunctValuesManaged(double[] x, double[] y, double[] query, int border)
    {
        var output = new double[query.Length];
        for (int index = 0; index < query.Length; index++)
        {
            double asked = query[index];
            bool below = asked < x[0];
            bool above = asked > x[^1];
            if ((below || above) && border == 4)
                throw new ArgumentException("X 超出函數範圍");
            if (below || above)
            {
                if (border == 1)
                    output[index] = 0;
                else if (border == 0)
                    output[index] = below ? y[0] : y[^1];
                else
                    output[index] = FunctInterp(x, y, FunctMapBorder(x, asked, border));
            }
            else
                output[index] = FunctInterp(x, y, asked);
        }
        return output;
    }

    static double FunctMapBorder(double[] x, double query, int border)
    {
        double span = x[^1] - x[0];
        double rel = (query - x[0]) / span;
        if (border == 3)
            rel = FunctMod(rel, 1);
        else
        {
            rel = FunctMod(Math.Abs(rel), 2);
            if (rel > 1)
                rel = 2 - rel;
        }
        return x[0] + rel * span;
    }

    static double FunctMod(double value, double modulus)
    {
        double folded = value % modulus;
        if (folded < 0)
            folded += modulus;
        return folded;
    }

    static double FunctInterp(double[] x, double[] y, double query)
    {
        if (query <= x[0])
            return y[0];
        if (query >= x[^1])
            return y[^1];
        int lo = 0;
        int hi = x.Length - 1;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) / 2;
            if (x[mid] <= query)
                lo = mid;
            else
                hi = mid;
        }
        double span = x[lo + 1] - x[lo];
        double blend = span == 0 ? 0 : (query - x[lo]) / span;
        return y[lo] * (1 - blend) + y[lo + 1] * blend;
    }

    static double[] FunctZerosManaged(double[] x, double[] y)
    {
        var hits = new List<double>();
        for (int index = 0; index < x.Length - 1; index++)
        {
            double left = y[index];
            double right = y[index + 1];
            if (left == 0 && (index == 0 || y[index - 1] != 0))
                hits.Add(x[index]);
            if (left * right < 0)
            {
                double blend = -left / (right - left);
                hits.Add(x[index] + blend * (x[index + 1] - x[index]));
            }
        }
        if (y[^1] == 0 && y[^2] != 0)
            hits.Add(x[^1]);
        return hits.ToArray();
    }
}
