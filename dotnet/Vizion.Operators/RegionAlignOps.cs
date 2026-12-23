namespace Vizion;

public static partial class Operators
{
    static int AlignMode(string mode)
    {
        string kind = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        return kind switch
        {
            "center" => 0,
            "rigid" => 1,
            _ => throw new ArgumentException("Mode 只能是 center 或 rigid"),
        };
    }

    static double AlignCoverLimit(double minCover)
    {
        if (double.IsNaN(minCover) || double.IsInfinity(minCover))
            throw new ArgumentException("MinCover 必須是數字");
        if (minCover < 0)
            throw new ArgumentException("MinCover 不能是負的");
        return minCover;
    }

    static int AlignRound(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value > int.MaxValue - 1 || value < int.MinValue + 1)
            throw new ArgumentException("對齊位移超出範圍");
        return (int)Math.Round(value, MidpointRounding.ToEven);
    }

    static double AlignFold(double delta)
    {
        int guard = 0;
        if (double.IsNaN(delta) || double.IsInfinity(delta))
            return 0;
        while (delta > Math.PI / 2 && guard < 1000000)
        {
            delta -= Math.PI;
            guard++;
        }
        while (delta < -Math.PI / 2 && guard < 1000000)
        {
            delta += Math.PI;
            guard++;
        }
        return delta;
    }

    static byte[] AlignMask(Region region)
    {
        if (region.Width < 1 || region.Height < 1 || region.Width > int.MaxValue / region.Height)
            throw new ArgumentException("區域尺寸無效");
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
                if (length <= -start)
                    continue;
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

    static int AlignArea(byte[] mask)
    {
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        return area;
    }

    static void AlignRequireList(IReadOnlyList<Region> regions, string name)
    {
        if (regions == null)
            throw new ArgumentNullException(name);
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        if (width < 1 || height < 1 || width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(name);
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static void AlignRequireJobs(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern)
    {
        AlignRequireList(regions, nameof(regions));
        AlignRequireList(pattern, nameof(pattern));
        if (regions[0].Width != pattern[0].Width || regions[0].Height != pattern[0].Height)
            throw new ArgumentException("兩個區域的尺寸要相同");
        if (pattern.Count != 1 && pattern.Count != regions.Count)
            throw new ArgumentException("範本要只有一個物件，或兩邊物件數相同");
        for (int i = 0; i < pattern.Count; i++)
        {
            if (AlignArea(AlignMask(pattern[i])) < 1)
                throw new ArgumentException("第 " + (i + 1) + " 個範本是空的");
        }
        for (int i = 0; i < regions.Count; i++)
        {
            if (AlignArea(AlignMask(regions[i])) < 1)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
        }
    }

    static void AlignPoseOf(byte[] mask, int width, int height, out double row, out double column, out double phi)
    {
        double m00 = 0, m10 = 0, m01 = 0, m20 = 0, m02 = 0, m11 = 0;
        for (int r = 0; r < height; r++)
        {
            for (int c = 0; c < width; c++)
            {
                if (mask[r * width + c] == 0)
                    continue;
                const double value = 255;
                m00 += value;
                m10 += c * value;
                m01 += r * value;
                m20 += c * c * value;
                m02 += r * r * value;
                m11 += c * r * value;
            }
        }
        if (m00 == 0)
            throw new ArgumentException("區域是空的");
        column = m10 / m00;
        row = m01 / m00;
        double mu20 = m20 - column * m10;
        double mu02 = m02 - row * m01;
        double mu11 = m11 - column * m01;
        phi = mu20 + mu02 < 1e-6 ? 0 : 0.5 * Math.Atan2(2.0 * mu11, mu20 - mu02);
    }

    static byte[] AlignShift(byte[] src, int width, int height, int drow, int dcol)
    {
        var dst = new byte[src.Length];
        for (int row = 0; row < height; row++)
        {
            long srcRow = (long)row - drow;
            if (srcRow < 0 || srcRow >= height)
                continue;
            for (int col = 0; col < width; col++)
            {
                long srcCol = (long)col - dcol;
                if (srcCol < 0 || srcCol >= width)
                    continue;
                if (src[(int)srcRow * width + (int)srcCol] != 0)
                    dst[row * width + col] = 255;
            }
        }
        return dst;
    }

    static byte[] AlignWarp(byte[] src, int width, int height, double objRow, double objCol, double patRow, double patCol, double dphi)
    {
        double cosine = Math.Cos(dphi);
        double sine = Math.Sin(dphi);
        double m00 = cosine;
        double m01 = -sine;
        double m02 = patCol - cosine * objCol + sine * objRow;
        double m10 = sine;
        double m11 = cosine;
        double m12 = patRow - sine * objCol - cosine * objRow;
        double det = m00 * m11 - m01 * m10;
        if (Math.Abs(det) < 1e-15)
            throw new ArgumentException("對齊矩陣不可逆");
        double inv00 = m11 / det;
        double inv01 = -m01 / det;
        double inv02 = -(inv00 * m02 + inv01 * m12);
        double inv10 = -m10 / det;
        double inv11 = m00 / det;
        double inv12 = -(inv10 * m02 + inv11 * m12);
        var dst = new byte[src.Length];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double srcCol = inv00 * col + inv01 * row + inv02;
                double srcRow = inv10 * col + inv11 * row + inv12;
                int ic;
                int ir;
                try
                {
                    ic = AlignRound(srcCol);
                    ir = AlignRound(srcRow);
                }
                catch (ArgumentException)
                {
                    continue;
                }
                if ((uint)ic < (uint)width && (uint)ir < (uint)height && src[ir * width + ic] != 0)
                    dst[row * width + col] = 255;
            }
        }
        return dst;
    }

    static Region AlignRegionFromMask(int width, int height, byte[] mask)
    {
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                while (column < width && mask[row * width + column] == 0)
                    column++;
                int start = column;
                while (column < width && mask[row * width + column] != 0)
                    column++;
                if (column > start)
                {
                    rows.Add(row);
                    columns.Add(start);
                    lengths.Add(column - start);
                }
            }
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }

    sealed class AlignJob
    {
        public byte[] Mask = Array.Empty<byte>();
        public byte[] Pattern = Array.Empty<byte>();
        public double Row;
        public double Column;
        public double Phi;
        public double PatternRow;
        public double PatternColumn;
        public double PatternPhi;
        public double DRow;
        public double DColumn;
        public double DPhi;
    }

    static AlignJob[] AlignJobsFallback(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern)
    {
        int width = regions[0].Width;
        int height = regions[0].Height;
        var models = new (byte[] Mask, double Row, double Column, double Phi)[pattern.Count];
        for (int i = 0; i < pattern.Count; i++)
        {
            byte[] mask = AlignMask(pattern[i]);
            AlignPoseOf(mask, width, height, out double row, out double column, out double phi);
            models[i] = (mask, row, column, phi);
        }
        var jobs = new AlignJob[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            byte[] mask = AlignMask(regions[i]);
            AlignPoseOf(mask, width, height, out double row, out double column, out double phi);
            var model = models[pattern.Count == 1 ? 0 : i];
            jobs[i] = new AlignJob
            {
                Mask = mask,
                Pattern = model.Mask,
                Row = row,
                Column = column,
                Phi = phi,
                PatternRow = model.Row,
                PatternColumn = model.Column,
                PatternPhi = model.Phi,
                DRow = model.Row - row,
                DColumn = model.Column - column,
                DPhi = AlignFold(model.Phi - phi),
            };
        }
        return jobs;
    }

    static byte[] AlignPlace(AlignJob job, int width, int height, int mode)
    {
        if (mode == 0)
            return AlignShift(job.Mask, width, height, AlignRound(job.DRow), AlignRound(job.DColumn));
        return AlignWarp(job.Mask, width, height, job.Row, job.Column, job.PatternRow, job.PatternColumn, job.DPhi);
    }

    static void AlignStats(byte[] aligned, byte[] pattern, out double overlap, out double mismatch, out double cover, out byte[] either)
    {
        int both = 0;
        int diff = 0;
        int total = 0;
        either = new byte[aligned.Length];
        for (int i = 0; i < aligned.Length; i++)
        {
            bool left = aligned[i] != 0;
            bool right = pattern[i] != 0;
            if (left && right)
                both++;
            if (left != right)
            {
                diff++;
                either[i] = 255;
            }
            if (right)
                total++;
        }
        overlap = both;
        mismatch = diff;
        cover = total == 0 ? 0 : (double)both / total;
    }

    static void AlignPose(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, out double[] drow, out double[] dcol, out double[] dphi)
    {
        AlignRequireJobs(regions, pattern);
        if (NativeCore.TryRegionAlignPose(regions, pattern, out drow, out dcol, out dphi))
            return;
        AlignJob[] jobs = AlignJobsFallback(regions, pattern);
        drow = new double[jobs.Length];
        dcol = new double[jobs.Length];
        dphi = new double[jobs.Length];
        for (int i = 0; i < jobs.Length; i++)
        {
            drow[i] = jobs[i].DRow;
            dcol[i] = jobs[i].DColumn;
            dphi[i] = jobs[i].DPhi;
        }
    }

    static void AlignApplyFallback(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, int mode,
        out double[] overlap, out double[] mismatch, out double[] cover, out Region[] placed, out Region[] missed)
    {
        AlignJob[] jobs = AlignJobsFallback(regions, pattern);
        int width = regions[0].Width;
        int height = regions[0].Height;
        overlap = new double[jobs.Length];
        mismatch = new double[jobs.Length];
        cover = new double[jobs.Length];
        var placedList = new List<Region>();
        var missedList = new List<Region>();
        for (int i = 0; i < jobs.Length; i++)
        {
            byte[] moved = AlignPlace(jobs[i], width, height, mode);
            AlignStats(moved, jobs[i].Pattern, out overlap[i], out mismatch[i], out cover[i], out byte[] either);
            if (AlignArea(moved) > 0)
                placedList.Add(AlignRegionFromMask(width, height, moved));
            if (AlignArea(either) > 0)
                missedList.Add(AlignRegionFromMask(width, height, either));
        }
        placed = placedList.ToArray();
        missed = missedList.ToArray();
    }

    static void AlignApply(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string mode,
        out double[] overlap, out double[] mismatch, out double[] cover, out Region[] placed, out Region[] missed)
    {
        AlignRequireJobs(regions, pattern);
        int code = AlignMode(mode);
        if (NativeCore.TryRegionAlignApply(regions, pattern, code, out overlap, out mismatch, out cover, out placed, out missed))
            return;
        AlignApplyFallback(regions, pattern, code, out overlap, out mismatch, out cover, out placed, out missed);
    }

    /// <summary>用影像矩求兩邊中心，列差是範本列減物件列，行差是範本行減物件行。還沒有四捨五入。</summary>
    /// <remarks>物件中心要搬多少才對上範本</remarks>
    /// <example>
    /// <code>Vizion.align_delta (Region, Pattern, DRow, DColumn)</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="drow">還要往下搬的列。</param>
    /// <param name="dcolumn">還要往右搬的行。</param>
    public static void AlignDelta(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, out double[] drow, out double[] dcolumn)
    {
        AlignPose(regions, pattern, out drow, out dcolumn, out _);
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>物件中心要搬多少才對上範本</remarks>
    /// <example>
    /// <code>Vizion.align_delta (Region, Pattern, DRow, DColumn)</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="drow">還要往下搬的列。</param>
    /// <param name="dcolumn">還要往右搬的行。</param>
    public static void AlignDelta(Region region, Region pattern, out double[] drow, out double[] dcolumn)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        AlignDelta(new[] { region }, new[] { pattern }, out drow, out dcolumn);
    }

    /// <summary>長軸角是 0.5 atan2(2 μ11, μ20−μ02)。結果折到 −90 度到 90 度，正值表示還要順時針轉。</summary>
    /// <remarks>物件的長軸要轉多少才和範本同向</remarks>
    /// <example>
    /// <code>Vizion.align_angle (Region, Pattern, DPhi)</code>
    /// </example>
    /// <param name="regions">要轉的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <returns>還要順時針轉的角度，弳度。</returns>
    public static double[] AlignAngle(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern)
    {
        AlignPose(regions, pattern, out _, out _, out double[] dphi);
        return dphi;
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>物件的長軸要轉多少才和範本同向</remarks>
    /// <example>
    /// <code>Vizion.align_angle (Region, Pattern, DPhi)</code>
    /// </example>
    /// <param name="region">要轉的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <returns>還要順時針轉的角度，弳度。</returns>
    public static double[] AlignAngle(Region region, Region pattern)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return AlignAngle(new[] { region }, new[] { pattern });
    }

    /// <summary>center 把中心差四捨五入成整數像素再平移。rigid 再依長軸做最近鄰旋轉。移出畫布的部分切掉，搬空的物件不留下。</summary>
    /// <remarks>把物件搬到範本的位置</remarks>
    /// <example>
    /// <code>Vizion.align_region (Region, Pattern, Aligned, 'center')</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>搬到範本上的物件。</returns>
    public static Region[] AlignRegion(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string mode)
    {
        AlignApply(regions, pattern, mode, out _, out _, out _, out Region[] placed, out _);
        return placed;
    }

    /// <summary>單一物件也可以搬。</summary>
    /// <remarks>把物件搬到範本的位置</remarks>
    /// <example>
    /// <code>Vizion.align_region (Region, Pattern, Aligned, 'center')</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>搬到範本上的物件。</returns>
    public static Region[] AlignRegion(Region region, Region pattern, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return AlignRegion(new[] { region }, new[] { pattern }, mode);
    }

    /// <summary>先對齊再算交集像素。完全疊上時等於範本面積。</summary>
    /// <remarks>搬到範本上之後重疊幾個像素</remarks>
    /// <example>
    /// <code>Vizion.align_overlap (Region, Pattern, 'center', Area)</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>每個物件重疊的像素。</returns>
    public static double[] AlignOverlap(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string mode)
    {
        AlignApply(regions, pattern, mode, out double[] overlap, out _, out _, out _, out _);
        return overlap;
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>搬到範本上之後重疊幾個像素</remarks>
    /// <example>
    /// <code>Vizion.align_overlap (Region, Pattern, 'center', Area)</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>重疊的像素。</returns>
    public static double[] AlignOverlap(Region region, Region pattern, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return AlignOverlap(new[] { region }, new[] { pattern }, mode);
    }

    /// <summary>重疊像素除以範本像素。1 是完全蓋住範本，分母不是物件自己的面積。</summary>
    /// <remarks>搬過去之後蓋住範本多少</remarks>
    /// <example>
    /// <code>Vizion.align_cover (Region, Pattern, 'center', Cover)</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>每個物件蓋住範本的比例。</returns>
    public static double[] AlignCover(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string mode)
    {
        AlignApply(regions, pattern, mode, out _, out _, out double[] cover, out _, out _);
        return cover;
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>搬過去之後蓋住範本多少</remarks>
    /// <example>
    /// <code>Vizion.align_cover (Region, Pattern, 'center', Cover)</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>蓋住範本的比例。</returns>
    public static double[] AlignCover(Region region, Region pattern, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return AlignCover(new[] { region }, new[] { pattern }, mode);
    }

    /// <summary>對齊後只在物件或只在範本上的像素都算。完全疊上是 0。</summary>
    /// <remarks>搬過去之後還差幾個像素</remarks>
    /// <example>
    /// <code>Vizion.mismatch_area (Region, Pattern, 'center', Area)</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>每個物件還沒重疊的像素。</returns>
    public static double[] MismatchArea(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string mode)
    {
        AlignApply(regions, pattern, mode, out _, out double[] mismatch, out _, out _, out _);
        return mismatch;
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>搬過去之後還差幾個像素</remarks>
    /// <example>
    /// <code>Vizion.mismatch_area (Region, Pattern, 'center', Area)</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>還沒重疊的像素。</returns>
    public static double[] MismatchArea(Region region, Region pattern, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return MismatchArea(new[] { region }, new[] { pattern }, mode);
    }

    /// <summary>留下對齊後互斥的像素。完全疊上的物件不會留下。</summary>
    /// <remarks>留下對齊後還沒重疊的像素</remarks>
    /// <example>
    /// <code>Vizion.mismatch_region (Region, Pattern, Mismatch, 'center')</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>對齊後沒有重疊的像素。</returns>
    public static Region[] MismatchRegion(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, string mode)
    {
        AlignApply(regions, pattern, mode, out _, out _, out _, out _, out Region[] missed);
        return missed;
    }

    /// <summary>單一物件也可以算。</summary>
    /// <remarks>留下對齊後還沒重疊的像素</remarks>
    /// <example>
    /// <code>Vizion.mismatch_region (Region, Pattern, Mismatch, 'center')</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>對齊後沒有重疊的像素。</returns>
    public static Region[] MismatchRegion(Region region, Region pattern, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return MismatchRegion(new[] { region }, new[] { pattern }, mode);
    }

    /// <summary>蓋住比例加上 1e-9 仍達得到 MinCover 才留下。留下的是原來的物件，不是搬完的結果。</summary>
    /// <remarks>留下搬到範本上之後夠重合的物件</remarks>
    /// <example>
    /// <code>Vizion.select_aligned (Region, Pattern, Selected, 0.95, 'center')</code>
    /// </example>
    /// <param name="regions">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="minCover">至少要蓋住範本的比例。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>夠重合的原來物件。</returns>
    public static Region[] SelectAligned(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, double minCover, string mode)
    {
        double limit = AlignCoverLimit(minCover);
        double[] cover = AlignCover(regions, pattern, mode);
        var kept = new List<Region>();
        for (int i = 0; i < cover.Length; i++)
        {
            if (cover[i] + 1e-9 >= limit)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一物件也可以篩。</summary>
    /// <remarks>留下搬到範本上之後夠重合的物件</remarks>
    /// <example>
    /// <code>Vizion.select_aligned (Region, Pattern, Selected, 0.95, 'center')</code>
    /// </example>
    /// <param name="region">要搬的物件。</param>
    /// <param name="pattern">範本。</param>
    /// <param name="minCover">至少要蓋住範本的比例。</param>
    /// <param name="mode">center 或 rigid。</param>
    /// <returns>夠重合的原來物件。</returns>
    public static Region[] SelectAligned(Region region, Region pattern, double minCover, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (pattern == null)
            throw new ArgumentNullException(nameof(pattern));
        return SelectAligned(new[] { region }, new[] { pattern }, minCover, mode);
    }
}
