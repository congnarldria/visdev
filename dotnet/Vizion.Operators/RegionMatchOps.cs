namespace Vizion;

public static partial class Operators
{
    static readonly int[] MatchDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] MatchDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    static int MatchMethod(string method)
    {
        string kind = (method ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "i1" => 1,
            "i2" => 2,
            "i3" => 3,
            _ => throw new ArgumentException("Method 只能是 i1、i2 或 i3"),
        };
    }

    static string MatchOrder(string order)
    {
        string kind = (order ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind != "near" && kind != "far")
            throw new ArgumentException("Order 只能是 near 或 far");
        return kind;
    }

    static double MatchLimit(double maxScore)
    {
        if (double.IsNaN(maxScore) || double.IsInfinity(maxScore))
            throw new ArgumentException("MaxScore 必須是數字");
        return maxScore;
    }

    static int MatchVisible(Region region)
    {
        byte[] mask = MatchMask(region);
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        return area;
    }

    static byte[] MatchMask(Region region)
    {
        var mask = new byte[region.Width * region.Height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            int start = region.Columns[i];
            int length = region.Lengths[i];
            if ((uint)row >= (uint)region.Height || length <= 0)
                continue;
            if (start < 0)
            {
                length += start;
                start = 0;
            }
            if (start >= region.Width || length <= 0)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            for (int step = 0; step < length; step++)
                mask[row * region.Width + start + step] = 255;
        }
        return mask;
    }

    static void MatchRequireList(IReadOnlyList<Region> regions, string name)
    {
        if (regions == null)
            throw new ArgumentNullException(name);
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        if (width < 1 || height < 1)
            throw new ArgumentException("區域尺寸無效");
        if (width > int.MaxValue / height || width > int.MaxValue - 2 || height > int.MaxValue - 2)
            throw new ArgumentException("區域尺寸無效");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(name);
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static void MatchRequireJobs(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern)
    {
        MatchRequireList(regions, nameof(regions));
        MatchRequireList(pattern, nameof(pattern));
        if (pattern.Count != 1 && pattern.Count != regions.Count)
            throw new ArgumentException("範本要只有一個物件，或兩邊物件數相同");
        for (int i = 0; i < pattern.Count; i++)
        {
            if (MatchVisible(pattern[i]) < 1)
                throw new ArgumentException("第 " + (i + 1) + " 個範本是空的");
        }
        for (int i = 0; i < regions.Count; i++)
        {
            if (MatchVisible(regions[i]) < 1)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
        }
    }

    static int MatchDelta(int s, int step)
    {
        int dir = s & 7;
        return MatchDx[dir] + MatchDy[dir] * step;
    }

    static void MatchFetchSimple(sbyte[] img, int step, int x, int y, List<int> rows, List<int> columns)
    {
        int i0 = y * step + x;
        int sEnd = 4;
        int s = 4;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + MatchDelta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        if (s == sEnd)
        {
            img[i0] = unchecked((sbyte)(2 | -128));
            rows.Add(y - 1);
            columns.Add(x - 1);
            return;
        }
        int i3 = i0;
        int prevS = s ^ 4;
        int px = x;
        int py = y;
        int guard = 0;
        int limit = step * 8 + 16;
        while (true)
        {
            if (++guard > limit)
                throw new InvalidOperationException("輪廓追蹤沒有回到起點");
            sEnd = s;
            if (s > 15)
                s = 15;
            int i4 = i3;
            while (s < 15)
            {
                s++;
                i4 = i3 + MatchDelta(s, step);
                if (img[i4] != 0)
                    break;
            }
            s &= 7;
            if (unchecked((uint)(s - 1)) < (uint)sEnd)
                img[i3] = unchecked((sbyte)(2 | -128));
            else if (img[i3] == 1)
                img[i3] = 2;
            if (s != prevS)
            {
                rows.Add(py - 1);
                columns.Add(px - 1);
                prevS = s;
            }
            px += MatchDx[s];
            py += MatchDy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    }

    static double MatchContourArea(List<int> columns, List<int> rows)
    {
        if (rows.Count < 3)
            return 0;
        double area = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            int j = i + 1 == rows.Count ? 0 : i + 1;
            area += (double)columns[i] * rows[j] - (double)columns[j] * rows[i];
        }
        return Math.Abs(area) * 0.5;
    }

    static void MatchOuterSimple(Region region, string name, int index, out int[] rows, out int[] columns)
    {
        int width = region.Width;
        int height = region.Height;
        if (width < 1 || height < 1 || width > int.MaxValue - 2 || height > int.MaxValue - 2)
            throw new ArgumentException("區域尺寸無效");
        int padW = width + 2;
        int padH = height + 2;
        if (padW > int.MaxValue / padH)
            throw new ArgumentException("區域尺寸無效");
        var img = new sbyte[padW * padH];
        byte[] mask = MatchMask(region);
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] != 0)
                    img[(row + 1) * padW + col + 1] = 1;
            }
        }
        var bestRows = new List<int>();
        var bestCols = new List<int>();
        double bestArea = -1;
        int lastY = 1;
        int lastX = 0;
        for (int y = 1; y <= height; y++)
        {
            int prev = 0;
            int x = 1;
            while (x <= width)
            {
                int p = img[y * padW + x];
                if (p == prev)
                {
                    x++;
                    continue;
                }
                bool hole = false;
                if (!(prev == 0 && p == 1))
                {
                    if (p != 0 || prev < 1)
                    {
                        prev = p;
                        if ((prev & ~1) != 0)
                        {
                            lastX = x;
                            lastY = y;
                        }
                        x++;
                        continue;
                    }
                    if ((prev & ~1) != 0)
                    {
                        lastX = x - 1;
                        lastY = y;
                    }
                    hole = true;
                }
                if (hole || img[lastY * padW + lastX] > 0)
                {
                    prev = p;
                    if ((prev & ~1) != 0)
                    {
                        lastX = x;
                        lastY = y;
                    }
                    x++;
                    continue;
                }
                lastY = y;
                lastX = x;
                var foundRows = new List<int>();
                var foundCols = new List<int>();
                MatchFetchSimple(img, padW, x, y, foundRows, foundCols);
                double area = MatchContourArea(foundCols, foundRows);
                if (bestRows.Count == 0 || area >= bestArea)
                {
                    bestArea = area;
                    bestRows = foundRows;
                    bestCols = foundCols;
                }
                prev = img[y * padW + x];
                x++;
            }
            lastY = y + 1;
            lastX = 0;
        }
        if (bestRows.Count == 0)
            throw new ArgumentException("第 " + (index + 1) + " 個" + name + "太小，無法比較形狀");
        if (bestRows.Count < 3)
            throw new ArgumentException("第 " + (index + 1) + " 個" + name + "太小，無法比較形狀");
        rows = bestRows.ToArray();
        columns = bestCols.ToArray();
    }

    static double[] MatchHu(int[] columns, int[] rows)
    {
        int count = rows.Length;
        double a00 = 0, a10 = 0, a01 = 0, a20 = 0, a11 = 0, a02 = 0, a30 = 0, a21 = 0, a12 = 0, a03 = 0;
        double xi1 = columns[count - 1];
        double yi1 = rows[count - 1];
        double xi12 = xi1 * xi1;
        double yi12 = yi1 * yi1;
        for (int i = 0; i < count; i++)
        {
            double xi = columns[i];
            double yi = rows[i];
            double xi2 = xi * xi;
            double yi2 = yi * yi;
            double dxy = xi1 * yi - xi * yi1;
            double xii1 = xi1 + xi;
            double yii1 = yi1 + yi;
            a00 += dxy;
            a10 += dxy * xii1;
            a01 += dxy * yii1;
            a20 += dxy * (xi1 * xii1 + xi2);
            a11 += dxy * (xi1 * (yii1 + yi1) + xi * (yii1 + yi));
            a02 += dxy * (yi1 * yii1 + yi2);
            a30 += dxy * xii1 * (xi12 + xi2);
            a03 += dxy * yii1 * (yi12 + yi2);
            a21 += dxy * (xi12 * (3 * yi1 + yi) + 2 * xi * xi1 * yii1 + xi2 * (yi1 + 3 * yi));
            a12 += dxy * (yi12 * (3 * xi1 + xi) + 2 * yi * yi1 * xii1 + yi2 * (xi1 + 3 * xi));
            xi1 = xi;
            yi1 = yi;
            xi12 = xi2;
            yi12 = yi2;
        }
        double m00 = 0, m10 = 0, m01 = 0, m20 = 0, m11 = 0, m02 = 0, m30 = 0, m21 = 0, m12 = 0, m03 = 0;
        if (Math.Abs(a00) > 1.1920928955078125e-07)
        {
            double db12, db16, db112, db124, db120, db160;
            if (a00 > 0)
            {
                db12 = 0.5;
                db16 = 0.16666666666666666666666666666667;
                db112 = 0.083333333333333333333333333333333;
                db124 = 0.041666666666666666666666666666667;
                db120 = 0.05;
                db160 = 0.016666666666666666666666666666667;
            }
            else
            {
                db12 = -0.5;
                db16 = -0.16666666666666666666666666666667;
                db112 = -0.083333333333333333333333333333333;
                db124 = -0.041666666666666666666666666666667;
                db120 = -0.05;
                db160 = -0.016666666666666666666666666666667;
            }
            m00 = a00 * db12;
            m10 = a10 * db16;
            m01 = a01 * db16;
            m20 = a20 * db112;
            m11 = a11 * db124;
            m02 = a02 * db112;
            m30 = a30 * db120;
            m21 = a21 * db160;
            m12 = a12 * db160;
            m03 = a03 * db120;
        }
        double cx = 0, cy = 0, inv = 0;
        if (Math.Abs(m00) > 2.220446049250313e-16)
        {
            inv = 1.0 / m00;
            cx = m10 * inv;
            cy = m01 * inv;
        }
        double mu20 = m20 - m10 * cx;
        double mu11 = m11 - m10 * cy;
        double mu02 = m02 - m01 * cy;
        double mu30 = m30 - cx * (3 * mu20 + cx * m10);
        mu11 += mu11;
        double mu21 = m21 - cx * (mu11 + cx * m01) - cy * mu20;
        double mu12 = m12 - cy * (mu11 + cy * m10) - cx * mu02;
        double mu03 = m03 - cy * (3 * mu02 + cy * m01);
        double invSqrt = Math.Sqrt(Math.Abs(inv));
        double s2 = inv * inv;
        double s3 = s2 * invSqrt;
        double nu20 = mu20 * s2;
        double nu11 = mu11 * s2;
        double nu02 = mu02 * s2;
        double nu30 = mu30 * s3;
        double nu21 = mu21 * s3;
        double nu12 = mu12 * s3;
        double nu03 = mu03 * s3;
        double t0 = nu30 + nu12;
        double t1 = nu21 + nu03;
        double q0 = t0 * t0;
        double q1 = t1 * t1;
        double n4 = 4 * nu11;
        double s = nu20 + nu02;
        double d = nu20 - nu02;
        var hu = new double[7];
        hu[0] = s;
        hu[1] = d * d + n4 * nu11;
        hu[3] = q0 + q1;
        hu[5] = d * (q0 - q1) + n4 * t0 * t1;
        t0 *= q0 - 3 * q1;
        t1 *= 3 * q0 - q1;
        q0 = nu30 - 3 * nu12;
        q1 = 3 * nu21 - nu03;
        hu[2] = q0 * q0 + q1 * q1;
        hu[4] = q0 * t0 + q1 * t1;
        hu[6] = q1 * t0 - q0 * t1;
        return hu;
    }

    static double[] MatchObjectHu(Region region, string name, int index)
    {
        MatchOuterSimple(region, name, index, out int[] rows, out int[] columns);
        return MatchHu(columns, rows);
    }

    static double MatchScore(double[] left, double[] right, int method)
    {
        const double eps = 1e-5;
        double result = 0;
        bool anyA = false;
        bool anyB = false;
        for (int i = 0; i < 7; i++)
        {
            double ama = Math.Abs(left[i]);
            double amb = Math.Abs(right[i]);
            if (ama > 0)
                anyA = true;
            if (amb > 0)
                anyB = true;
            int sma = left[i] > 0 ? 1 : left[i] < 0 ? -1 : 0;
            int smb = right[i] > 0 ? 1 : right[i] < 0 ? -1 : 0;
            if (ama > eps && amb > eps)
            {
                if (method == 1)
                {
                    ama = 1.0 / (sma * Math.Log10(ama));
                    amb = 1.0 / (smb * Math.Log10(amb));
                    result += Math.Abs(-ama + amb);
                }
                else if (method == 2)
                {
                    ama = sma * Math.Log10(ama);
                    amb = smb * Math.Log10(amb);
                    result += Math.Abs(-ama + amb);
                }
                else
                {
                    ama = sma * Math.Log10(ama);
                    amb = smb * Math.Log10(amb);
                    double mmm = Math.Abs((ama - amb) / ama);
                    if (result < mmm)
                        result = mmm;
                }
            }
        }
        if (anyA != anyB)
            return double.MaxValue;
        return result;
    }

    static double[] MatchScoresFallback(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, int method)
    {
        var models = new double[pattern.Count][];
        for (int i = 0; i < pattern.Count; i++)
            models[i] = MatchObjectHu(pattern[i], "範本", i);
        var scores = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            double[] hu = MatchObjectHu(regions[i], "物件", i);
            scores[i] = MatchScore(hu, models[pattern.Count == 1 ? 0 : i], method);
        }
        return scores;
    }

    static double[] MatchScores(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string method)
    {
        MatchRequireJobs(regions, pattern);
        int code = MatchMethod(method);
        if (NativeCore.TryRegionShapeScores(regions, pattern, code, out double[] scores))
            return scores;
        return MatchScoresFallback(regions, pattern, code);
    }

    static Region[] MatchTake(IReadOnlyList<Region> regions, IEnumerable<int> indexes)
    {
        var kept = new List<Region>();
        foreach (int index in indexes)
            kept.Add(regions[index]);
        return kept.ToArray();
    }

    static int[] MatchRankOrder(double[] scores, bool near)
    {
        var order = Enumerable.Range(0, scores.Length).ToArray();
        Array.Sort(order, (left, right) =>
        {
            int cmp = near ? scores[left].CompareTo(scores[right]) : scores[right].CompareTo(scores[left]);
            return cmp != 0 ? cmp : left.CompareTo(right);
        });
        return order;
    }

    static double[][] HuFallback(IReadOnlyList<Region> regions)
    {
        var values = new double[7][];
        for (int slot = 0; slot < 7; slot++)
            values[slot] = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            double[] hu = MatchObjectHu(regions[i], "物件", i);
            for (int slot = 0; slot < 7; slot++)
                values[slot][i] = hu[slot];
        }
        return values;
    }

    static double[][] HuCollect(IReadOnlyList<Region> regions)
    {
        MatchRequireList(regions, nameof(regions));
        for (int i = 0; i < regions.Count; i++)
        {
            if (MatchVisible(regions[i]) < 1)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
        }
        if (NativeCore.TryRegionHuMoments(regions, out double[] packed))
        {
            var values = new double[7][];
            for (int slot = 0; slot < 7; slot++)
            {
                values[slot] = new double[regions.Count];
                for (int i = 0; i < regions.Count; i++)
                    values[slot][i] = packed[i * 7 + slot];
            }
            return values;
        }
        return HuFallback(regions);
    }

    /// <summary>分數越小越像，0 是同一種輪廓。搬家、旋轉、放大縮小都不影響。範本只有一個時會比對每一個物件；兩邊個數相同才逐一配對。</summary>
    /// <remarks>每個物件和範本有多像</remarks>
    /// <example>
    /// <code>Vizion.shape_score (Region, Pattern, 'i1', Score)</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>每個物件的分數，越小越像。</returns>
    public static double[] ShapeScore(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string method)
    {
        return MatchScores(regions, pattern, method);
    }

    /// <summary>單一物件也可以比。範本只有一個時會拿去比對這個物件。</summary>
    /// <remarks>每個物件和範本有多像</remarks>
    /// <example>
    /// <code>Vizion.shape_score (Region, Pattern, 'i1', Score)</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>分數，越小越像。</returns>
    public static double[] ShapeScore(Region region, Region pattern, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return ShapeScore(new[] { region }, new[] { pattern }, method);
    }

    /// <summary>留下分數小於等於 MaxScore 的物件。留下的仍是原來的順序。</summary>
    /// <remarks>留下和範本夠像的物件</remarks>
    /// <example>
    /// <code>Vizion.select_similar (Region, Pattern, Selected, 0.1, 'i1')</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="maxScore">分數上限，含。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>夠像的物件。</returns>
    public static Region[] SelectSimilar(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, double maxScore, string method)
    {
        double limit = MatchLimit(maxScore);
        double[] scores = MatchScores(regions, pattern, method);
        var indexes = new List<int>();
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] <= limit + 1e-9)
                indexes.Add(i);
        }
        return MatchTake(regions, indexes);
    }

    /// <summary>單一物件也可以篩。分數超過上限時結果是空的。</summary>
    /// <remarks>留下和範本夠像的物件</remarks>
    /// <example>
    /// <code>Vizion.select_similar (Region, Pattern, Selected, 0.1, 'i1')</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="maxScore">分數上限，含。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>夠像的物件。</returns>
    public static Region[] SelectSimilar(Region region, Region pattern, double maxScore, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return SelectSimilar(new[] { region }, new[] { pattern }, maxScore, method);
    }

    /// <summary>留下分數最小的那一個。一樣像時留原來排前面的。</summary>
    /// <remarks>留下和範本最像的物件</remarks>
    /// <example>
    /// <code>Vizion.most_similar (Region, Pattern, Selected, 'i1')</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>最像的物件。</returns>
    public static Region[] MostSimilar(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string method)
    {
        double[] scores = MatchScores(regions, pattern, method);
        int best = 0;
        for (int i = 1; i < scores.Length; i++)
        {
            if (scores[i] < scores[best])
                best = i;
        }
        return new[] { regions[best] };
    }

    /// <summary>單一物件時就是它自己。</summary>
    /// <remarks>留下和範本最像的物件</remarks>
    /// <example>
    /// <code>Vizion.most_similar (Region, Pattern, Selected, 'i1')</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>最像的物件。</returns>
    public static Region[] MostSimilar(Region region, Region pattern, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return MostSimilar(new[] { region }, new[] { pattern }, method);
    }

    /// <summary>留下分數最大的那一個。一樣不像時留原來排前面的。</summary>
    /// <remarks>留下和範本最不像的物件</remarks>
    /// <example>
    /// <code>Vizion.least_similar (Region, Pattern, Selected, 'i1')</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>最不像的物件。</returns>
    public static Region[] LeastSimilar(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string method)
    {
        double[] scores = MatchScores(regions, pattern, method);
        int worst = 0;
        for (int i = 1; i < scores.Length; i++)
        {
            if (scores[i] > scores[worst])
                worst = i;
        }
        return new[] { regions[worst] };
    }

    /// <summary>單一物件時就是它自己。</summary>
    /// <remarks>留下和範本最不像的物件</remarks>
    /// <example>
    /// <code>Vizion.least_similar (Region, Pattern, Selected, 'i1')</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>最不像的物件。</returns>
    public static Region[] LeastSimilar(Region region, Region pattern, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return LeastSimilar(new[] { region }, new[] { pattern }, method);
    }

    /// <summary>near 最像的排前面，far 反過來。一樣像時維持原來的順序。</summary>
    /// <remarks>依和範本的相似度排序</remarks>
    /// <example>
    /// <code>Vizion.sort_shape (Region, Pattern, Sorted, 'near', 'i1')</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="order">near 或 far。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortShape(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string order, string method)
    {
        string kind = MatchOrder(order);
        double[] scores = MatchScores(regions, pattern, method);
        return MatchTake(regions, MatchRankOrder(scores, kind == "near"));
    }

    /// <summary>單一物件時就是它自己。</summary>
    /// <remarks>依和範本的相似度排序</remarks>
    /// <example>
    /// <code>Vizion.sort_shape (Region, Pattern, Sorted, 'near', 'i1')</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="order">near 或 far。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>排好的物件。</returns>
    public static Region[] SortShape(Region region, Region pattern, string order, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return SortShape(new[] { region }, new[] { pattern }, order, method);
    }

    /// <summary>名次對齊原來的物件。1 代表最像。一樣像時，原來排前面的名次較小。</summary>
    /// <remarks>每個物件和範本的名次</remarks>
    /// <example>
    /// <code>Vizion.shape_rank (Region, Pattern, 'i1', Rank)</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>每個物件的名次。</returns>
    public static double[] ShapeRank(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string method)
    {
        double[] scores = MatchScores(regions, pattern, method);
        int[] placed = MatchRankOrder(scores, true);
        var rank = new double[scores.Length];
        for (int i = 0; i < placed.Length; i++)
            rank[placed[i]] = i + 1;
        return rank;
    }

    /// <summary>單一物件的名次是 1。</summary>
    /// <remarks>每個物件和範本的名次</remarks>
    /// <example>
    /// <code>Vizion.shape_rank (Region, Pattern, 'i1', Rank)</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>名次。</returns>
    public static double[] ShapeRank(Region region, Region pattern, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return ShapeRank(new[] { region }, new[] { pattern }, method);
    }

    /// <summary>由像到不像列出原來的編號，從 1 開始。一樣像時維持原來的順序。</summary>
    /// <remarks>依相似度排序後的原來編號</remarks>
    /// <example>
    /// <code>Vizion.shape_index (Region, Pattern, 'i1', Index)</code>
    /// </example>
    /// <param name="regions">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>由像到不像的原來編號。</returns>
    public static double[] ShapeIndex(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string method)
    {
        int[] placed = MatchRankOrder(MatchScores(regions, pattern, method), true);
        var indexes = new double[placed.Length];
        for (int i = 0; i < placed.Length; i++)
            indexes[i] = placed[i] + 1;
        return indexes;
    }

    /// <summary>單一物件的編號是 1。</summary>
    /// <remarks>依相似度排序後的原來編號</remarks>
    /// <example>
    /// <code>Vizion.shape_index (Region, Pattern, 'i1', Index)</code>
    /// </example>
    /// <param name="region">要比較的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="method">i1、i2 或 i3。</param>
    /// <returns>原來編號。</returns>
    public static double[] ShapeIndex(Region region, Region pattern, string method)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return ShapeIndex(new[] { region }, new[] { pattern }, method);
    }

    /// <summary>七個數描述形狀，不看位置、角度和大小。方塊的第一個不變矩約 0.16667。</summary>
    /// <remarks>區域的七個 Hu 不變矩</remarks>
    /// <example>
    /// <code>Vizion.hu_moments (Region, Hu1, Hu2, Hu3, Hu4, Hu5, Hu6, Hu7)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="hu1">第 1 個不變矩。</param>
    /// <param name="hu2">第 2 個不變矩。</param>
    /// <param name="hu3">第 3 個不變矩。</param>
    /// <param name="hu4">第 4 個不變矩。</param>
    /// <param name="hu5">第 5 個不變矩。</param>
    /// <param name="hu6">第 6 個不變矩。</param>
    /// <param name="hu7">第 7 個不變矩。</param>
    public static void HuMoments(IReadOnlyList<Region> regions, out double[] hu1, out double[] hu2, out double[] hu3, out double[] hu4, out double[] hu5, out double[] hu6, out double[] hu7)
    {
        double[][] values = HuCollect(regions);
        hu1 = values[0];
        hu2 = values[1];
        hu3 = values[2];
        hu4 = values[3];
        hu5 = values[4];
        hu6 = values[5];
        hu7 = values[6];
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>區域的七個 Hu 不變矩</remarks>
    /// <example>
    /// <code>Vizion.hu_moments (Region, Hu1, Hu2, Hu3, Hu4, Hu5, Hu6, Hu7)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="hu1">第 1 個不變矩。</param>
    /// <param name="hu2">第 2 個不變矩。</param>
    /// <param name="hu3">第 3 個不變矩。</param>
    /// <param name="hu4">第 4 個不變矩。</param>
    /// <param name="hu5">第 5 個不變矩。</param>
    /// <param name="hu6">第 6 個不變矩。</param>
    /// <param name="hu7">第 7 個不變矩。</param>
    public static void HuMoments(Region region, out double[] hu1, out double[] hu2, out double[] hu3, out double[] hu4, out double[] hu5, out double[] hu6, out double[] hu7)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        HuMoments(new[] { region }, out hu1, out hu2, out hu3, out hu4, out hu5, out hu6, out hu7);
    }
}
