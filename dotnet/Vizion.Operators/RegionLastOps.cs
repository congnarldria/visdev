namespace Vizion;

public static partial class Operators
{
    static readonly int[] LastChainDx = { 1, 1, 0, -1, -1, -1, 0, 1 };
    static readonly int[] LastChainDy = { 0, -1, -1, -1, 0, 1, 1, 1 };

    struct LastU128
    {
        public ulong High;
        public ulong Low;
    }

    sealed class LastPcg
    {
        public LastU128 State;
        public LastU128 Inc;
        public bool HasUint32;
        public uint Uinteger;
    }

    static int LastWhole(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value))
            throw new ArgumentException(name + " 必須是數字");
        if (value > int.MaxValue - 1.0 || value < int.MinValue + 1.0)
            throw new ArgumentException(name + " 超出範圍");
        return (int)Math.Round(value, MidpointRounding.ToEven);
    }

    static Region LastFromMask(int width, int height, byte[] mask)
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

    static byte[] LastPaint(Region region)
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
            if (start >= region.Width)
                continue;
            if (length > region.Width - start)
                length = region.Width - start;
            for (int step = 0; step < length; step++)
                mask[row * region.Width + start + step] = 255;
        }
        return mask;
    }

    static LastU128 LastAdd(LastU128 a, LastU128 b)
    {
        ulong low = a.Low + b.Low;
        return new LastU128 { Low = low, High = a.High + b.High + (low < b.Low ? 1UL : 0UL) };
    }

    static LastU128 LastMul(LastU128 a, LastU128 b)
    {
        ulong low = unchecked(a.Low * b.Low);
        ulong high = LastMulHigh(a.Low, b.Low);
        high = unchecked(high + a.High * b.Low + a.Low * b.High);
        return new LastU128 { High = high, Low = low };
    }

    static ulong LastMulHigh(ulong x, ulong y)
    {
        ulong x0 = x & 0xffffffffUL;
        ulong x1 = x >> 32;
        ulong y0 = y & 0xffffffffUL;
        ulong y1 = y >> 32;
        ulong w0 = x0 * y0;
        ulong t = x1 * y0 + (w0 >> 32);
        ulong w1 = t & 0xffffffffUL;
        ulong w2 = t >> 32;
        w1 += x0 * y1;
        return x1 * y1 + w2 + (w1 >> 32);
    }

    static void LastPcgStep(LastPcg rng)
    {
        var mult = new LastU128 { High = 2549297995355413924UL, Low = 4865540595714422341UL };
        rng.State = LastAdd(LastMul(rng.State, mult), rng.Inc);
    }

    static LastPcg LastPcgSeed(ulong seed)
    {
        uint[] pool = LastSeedPool(seed);
        ulong[] words = LastSeedWords(pool);
        var rng = new LastPcg();
        var initState = new LastU128 { High = words[0], Low = words[1] };
        var initSeq = new LastU128 { High = words[2], Low = words[3] };
        rng.Inc = new LastU128
        {
            High = (initSeq.High << 1) | (initSeq.Low >> 63),
            Low = (initSeq.Low << 1) | 1UL,
        };
        LastPcgStep(rng);
        rng.State = LastAdd(rng.State, initState);
        LastPcgStep(rng);
        return rng;
    }

    static ulong LastPcgU64(LastPcg rng)
    {
        LastPcgStep(rng);
        ulong mixed = rng.State.High ^ rng.State.Low;
        int rot = (int)(rng.State.High >> 58);
        return (mixed >> rot) | (mixed << ((-rot) & 63));
    }

    static uint LastPcgU32(LastPcg rng)
    {
        if (rng.HasUint32)
        {
            rng.HasUint32 = false;
            return rng.Uinteger;
        }
        ulong next = LastPcgU64(rng);
        rng.HasUint32 = true;
        rng.Uinteger = (uint)(next >> 32);
        return (uint)(next & 0xffffffffu);
    }

    static uint LastHashMix(uint value, ref uint hashConst)
    {
        value ^= hashConst;
        hashConst *= 0x931e8875u;
        value *= hashConst;
        value ^= value >> 16;
        return value;
    }

    static uint LastSeedMix(uint x, uint y)
    {
        uint result = unchecked(0xca01f9ddu * x - 0x4973f715u * y);
        result ^= result >> 16;
        return result;
    }

    static uint[] LastSeedPool(ulong seed)
    {
        var entropy = new uint[2];
        int count = 0;
        if (seed == 0)
            entropy[count++] = 0;
        else
        {
            ulong value = seed;
            while (value > 0 && count < 2)
            {
                entropy[count++] = (uint)(value & 0xffffffffu);
                value >>= 32;
            }
        }
        uint hashConst = 0x43b0d7e5u;
        var pool = new uint[4];
        for (int i = 0; i < 4; i++)
            pool[i] = LastHashMix(i < count ? entropy[i] : 0, ref hashConst);
        for (int src = 0; src < 4; src++)
        {
            for (int dst = 0; dst < 4; dst++)
            {
                if (src != dst)
                    pool[dst] = LastSeedMix(pool[dst], LastHashMix(pool[src], ref hashConst));
            }
        }
        return pool;
    }

    static ulong[] LastSeedWords(uint[] pool)
    {
        var raw = new uint[8];
        uint hashConst = 0x8b51f9ddu;
        for (int i = 0; i < 8; i++)
        {
            uint data = pool[i % 4];
            data ^= hashConst;
            hashConst *= 0x58f38dedu;
            data *= hashConst;
            data ^= data >> 16;
            raw[i] = data;
        }
        var words = new ulong[4];
        for (int i = 0; i < 4; i++)
            words[i] = raw[i * 2] | ((ulong)raw[i * 2 + 1] << 32);
        return words;
    }

    static ulong LastInterval(LastPcg rng, ulong max)
    {
        if (max == 0)
            return 0;
        ulong mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        ulong value;
        if (max <= 0xffffffffUL)
        {
            do
                value = LastPcgU32(rng) & mask;
            while (value > max);
        }
        else
        {
            do
                value = LastPcgU64(rng) & mask;
            while (value > max);
        }
        return value;
    }

    static int[] LastPermutation(ulong seed, int n)
    {
        var order = new int[n];
        for (int i = 0; i < n; i++)
            order[i] = i;
        if (n <= 1)
            return order;
        LastPcg rng = LastPcgSeed(seed);
        for (int i = n - 1; i >= 1; i--)
        {
            int other = (int)LastInterval(rng, (ulong)i);
            (order[i], order[other]) = (order[other], order[i]);
        }
        return order;
    }

    static Region LastRandomFallback(int width, int height, double percent)
    {
        int pixels = width * height;
        int count = LastWhole(pixels * percent / 100.0, "Percent");
        if (count < 0)
            count = 0;
        if (count > pixels)
            count = pixels;
        var mask = new byte[pixels];
        if (count > 0)
        {
            int share = LastWhole(percent * 1000.0, "Percent");
            ulong seed = (ulong)width * 100000UL + (ulong)height * 100UL + (ulong)share;
            int[] order = LastPermutation(seed, pixels);
            for (int i = 0; i < count; i++)
                mask[order[i]] = 255;
        }
        return LastFromMask(width, height, mask);
    }

    static int LastThicknessOne(Region region)
    {
        byte[] mask = LastPaint(region);
        double m00 = 0, m10 = 0, m01 = 0, m20 = 0, m02 = 0, m11 = 0;
        int minRow = int.MaxValue, maxRow = int.MinValue, minCol = int.MaxValue, maxCol = int.MinValue;
        for (int row = 0; row < region.Height; row++)
        {
            for (int col = 0; col < region.Width; col++)
            {
                if (mask[row * region.Width + col] == 0)
                    continue;
                m00 += 255.0;
                m10 += col * 255.0;
                m01 += row * 255.0;
                m20 += col * (double)col * 255.0;
                m02 += row * (double)row * 255.0;
                m11 += col * (double)row * 255.0;
                if (row < minRow) minRow = row;
                if (row > maxRow) maxRow = row;
                if (col < minCol) minCol = col;
                if (col > maxCol) maxCol = col;
            }
        }
        if (m00 <= 0)
            return 0;
        double mu20 = m20 - m10 * m10 / m00;
        double mu02 = m02 - m01 * m01 / m00;
        double mu11 = m11 - m10 * m01 / m00;
        double phi = mu20 + mu02 < 1e-6 ? 0.0 : 0.5 * Math.Atan2(2.0 * mu11, mu20 - mu02);
        if (Math.Abs(phi) <= Math.PI / 4.0 || Math.Abs(Math.Abs(phi) - Math.PI) <= Math.PI / 4.0)
            return maxRow - minRow + 1;
        return maxCol - minCol + 1;
    }

    static int LastDelta(int s, int step)
    {
        int dir = s & 7;
        return LastChainDx[dir] + LastChainDy[dir] * step;
    }

    static void LastFetch(sbyte[] img, int step, int x, int y, List<int> rows, List<int> columns)
    {
        int i0 = y * step + x;
        int sEnd = 4;
        int s = 4;
        int i1;
        do
        {
            s = (s - 1) & 7;
            i1 = i0 + LastDelta(s, step);
        } while (img[i1] == 0 && s != sEnd);
        if (s == sEnd)
        {
            img[i0] = unchecked((sbyte)(2 | -128));
            rows.Add(y - 1);
            columns.Add(x - 1);
            return;
        }
        int i3 = i0;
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
                i4 = i3 + LastDelta(s, step);
                if (img[i4] != 0)
                    break;
            }
            s &= 7;
            if (unchecked((uint)(s - 1)) < (uint)sEnd)
                img[i3] = unchecked((sbyte)(2 | -128));
            else if (img[i3] == 1)
                img[i3] = 2;
            rows.Add(py - 1);
            columns.Add(px - 1);
            px += LastChainDx[s];
            py += LastChainDy[s];
            if (i4 == i0 && i3 == i1)
                break;
            i3 = i4;
            s = (s + 4) & 7;
        }
    }

    static void LastContour(Region region, out int[] rows, out int[] columns)
    {
        int width = region.Width;
        int height = region.Height;
        int padW = width + 2;
        var img = new sbyte[padW * (height + 2)];
        byte[] mask = LastPaint(region);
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
                LastFetch(img, padW, x, y, foundRows, foundCols);
                bestRows = foundRows;
                bestCols = foundCols;
                prev = img[y * padW + x];
                x++;
            }
            lastY = y + 1;
            lastX = 0;
        }
        rows = bestRows.ToArray();
        columns = bestCols.ToArray();
    }

    static int LastCode(int dcol, int drow)
    {
        if (dcol == 1 && drow == 0) return 0;
        if (dcol == 1 && drow == 1) return 1;
        if (dcol == 0 && drow == 1) return 2;
        if (dcol == -1 && drow == 1) return 3;
        if (dcol == -1 && drow == 0) return 4;
        if (dcol == -1 && drow == -1) return 5;
        if (dcol == 0 && drow == -1) return 6;
        if (dcol == 1 && drow == -1) return 7;
        throw new ArgumentException("鏈碼只接受相鄰的邊界點");
    }

    /// <summary>面積是寬乘高再乘百分比，依 Python round 取整。種子由寬、高和百分比決定，再用和 numpy default_rng 相同的 PCG64 排列挑出像素，所以同一組參數會得到同一塊。</summary>
    /// <remarks>依百分比做隨機區域</remarks>
    /// <example>
    /// <code>Vizion.gen_random_region (RegionRandom, 10, 10, 25)</code>
    /// </example>
    /// <param name="width">寬度，至少 1。</param>
    /// <param name="height">高度，至少 1。</param>
    /// <param name="percent">前景百分比，0 到 100。</param>
    /// <returns>隨機區域。</returns>
    public static Region GenRandomRegion(double width, double height, double percent)
    {
        int wide = LastWhole(width, "Width");
        int high = LastWhole(height, "Height");
        if (wide < 1 || high < 1)
            throw new ArgumentException("寬高至少要 1");
        if (wide > int.MaxValue / high)
            throw new ArgumentException("區域尺寸無效");
        if (double.IsNaN(percent) || double.IsInfinity(percent))
            throw new ArgumentException("Percent 必須是數字");
        if (percent < 0 || percent > 100)
            throw new ArgumentException("百分比要在 0 到 100");
        if (NativeCore.TryRegionGenRandom(wide, high, percent, out Region native))
            return native;
        return LastRandomFallback(wide, high, percent);
    }

    /// <summary>每個物件先算和 OpenCV moments 相同的等效橢圓角度。長軸接近水平時，厚度是列的最大減最小再加 1；接近垂直時改用行。空物件的厚度是 0。</summary>
    /// <remarks>量區域的厚度</remarks>
    /// <example>
    /// <code>Vizion.get_region_thickness (Regions, Thickness)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <returns>這個物件的厚度。</returns>
    public static double[] GetRegionThickness(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return GetRegionThickness(new[] { region });
    }

    /// <summary>每個物件各自量厚度，順序和輸入相同。</summary>
    /// <remarks>量區域的厚度</remarks>
    /// <example>
    /// <code>Vizion.get_region_thickness (Regions, Thickness)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件一個厚度。</returns>
    public static double[] GetRegionThickness(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var values = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            if (regions[i] == null)
                throw new ArgumentNullException(nameof(regions));
            if (NativeCore.TryRegionThickness(regions[i], out int native))
                values[i] = native;
            else
                values[i] = LastThicknessOne(regions[i]);
        }
        return values;
    }

    /// <summary>直方圖每一格先依 Python round 取整，再乘 Scale 後取整。第 1 格畫在 Column，往右一格一行，柱從 Row 往下長。高度是 0 的格子不畫。畫布寬是 Column 加格數，高是 Row 加上最大高度，最大高度至少當 1。</summary>
    /// <remarks>把直方圖畫成一根根的柱</remarks>
    /// <example>
    /// <code>Vizion.gen_region_histo (RegionHisto, [0, 0, 4], 0, 0, 1)</code>
    /// </example>
    /// <param name="histogram">每一格的高度。</param>
    /// <param name="row">第一列，不能是負的。</param>
    /// <param name="column">第一行，不能是負的。</param>
    /// <param name="scale">高度倍率，必須大於 0。</param>
    /// <returns>直方圖畫成的區域。</returns>
    public static Region GenRegionHisto(double[] histogram, double row, double column, double scale)
    {
        if (histogram == null)
            throw new ArgumentNullException(nameof(histogram));
        if (histogram.Length == 0)
            throw new ArgumentException("直方圖不能是空的");
        if (double.IsNaN(scale) || double.IsInfinity(scale) || scale <= 0)
            throw new ArgumentException("Scale 要大於 0");
        int originRow = LastWhole(row, "Row");
        int originCol = LastWhole(column, "Column");
        if (originRow < 0 || originCol < 0)
            throw new ArgumentException("Row 和 Column 不能是負的");
        var heights = new int[histogram.Length];
        int tallest = 1;
        for (int i = 0; i < histogram.Length; i++)
        {
            int bin = LastWhole(histogram[i], "Histogram");
            if (bin < 0)
                throw new ArgumentException("直方圖不能是負的");
            int tall = LastWhole(bin * scale, "Scale");
            if (tall < 0)
                throw new ArgumentException("直方圖不能是負的");
            heights[i] = tall;
            if (tall > tallest)
                tallest = tall;
        }
        if (originCol > int.MaxValue - histogram.Length || originRow > int.MaxValue - tallest)
            throw new ArgumentException("區域尺寸無效");
        int width = originCol + histogram.Length;
        int height = originRow + tallest;
        if (width < 1 || height < 1 || width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        if (NativeCore.TryRegionGenHisto(histogram, row, column, scale, out Region native))
            return native;
        var mask = new byte[width * height];
        for (int i = 0; i < heights.Length; i++)
        {
            int col = originCol + i;
            for (int bar = 0; bar < heights[i]; bar++)
                mask[(originRow + bar) * width + col] = 255;
        }
        return LastFromMask(width, height, mask);
    }

    /// <summary>這版只接受 rectangle。寬和高用 WidthMin、HeightMin，WidthMax、HeightMax 和 Phi 只檢查是不是數字。矩形從左上角往右排，彼此空一像素，畫布寬是數量乘寬再加間隔。</summary>
    /// <remarks>排一列固定大小的矩形</remarks>
    /// <example>
    /// <code>Vizion.gen_random_regions (Regions, 'rectangle', 2, 2, 2, 2, 0, 2)</code>
    /// </example>
    /// <param name="kind">只能是 rectangle。</param>
    /// <param name="widthMin">矩形寬度。</param>
    /// <param name="widthMax">這版不用，但仍要是數字。</param>
    /// <param name="heightMin">矩形高度。</param>
    /// <param name="heightMax">這版不用，但仍要是數字。</param>
    /// <param name="phi">這版不旋轉，但仍要是數字。</param>
    /// <param name="num">矩形個數，至少 1。</param>
    /// <returns>排好的矩形。</returns>
    public static Region[] GenRandomRegions(string kind, double widthMin, double widthMax, double heightMin, double heightMax, double phi, double num)
    {
        if (kind == null)
            throw new ArgumentNullException(nameof(kind));
        string mode = kind.Trim().Trim('\'', '"').ToLowerInvariant();
        if (mode != "rectangle")
            throw new ArgumentException("Type 這版只做 rectangle");
        int wide = LastWhole(widthMin, "WidthMin");
        int tall = LastWhole(heightMin, "HeightMin");
        int count = LastWhole(num, "Num");
        if (double.IsNaN(widthMax) || double.IsInfinity(widthMax))
            throw new ArgumentException("WidthMax 必須是數字");
        if (double.IsNaN(heightMax) || double.IsInfinity(heightMax))
            throw new ArgumentException("HeightMax 必須是數字");
        if (double.IsNaN(phi) || double.IsInfinity(phi))
            throw new ArgumentException("Phi 必須是數字");
        if (wide < 1 || tall < 1 || count < 1)
            throw new ArgumentException("寬、高和數量至少要 1");
        long total = (long)count * wide + count - 1;
        if (total < 1 || total > int.MaxValue || total > int.MaxValue / tall)
            throw new ArgumentException("區域尺寸無效");
        if (NativeCore.TryRegionGenRandomRects(wide, tall, count, out Region[] native))
            return native;
        var pieces = new Region[count];
        int canvas = (int)total;
        for (int index = 0; index < count; index++)
        {
            var rows = new int[tall];
            var columns = new int[tall];
            var lengths = new int[tall];
            int start = index * (wide + 1);
            for (int row = 0; row < tall; row++)
            {
                rows[row] = row;
                columns[row] = start;
                lengths[row] = wide;
            }
            pieces[index] = new Region(canvas, tall, rows, columns, lengths);
        }
        return pieces;
    }

    /// <summary>先把物件聯集，再依列由上到下、同一列由左到右，關掉前面 Distance 個前景像素。Distance 依 Python round 取整，不能是負的，也不能大於面積。</summary>
    /// <remarks>拿掉指定數量的前景像素</remarks>
    /// <example>
    /// <code>Vizion.hamming_change_region (Region, RegionHamming, 3)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="distance">要改掉幾個前景像素。</param>
    /// <returns>改過像素的區域。</returns>
    public static Region HammingChangeRegion(Region region, double distance)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return HammingChangeRegion(new[] { region }, distance);
    }

    /// <summary>多個物件先聯集，再依列優先拿掉前景像素。</summary>
    /// <remarks>拿掉指定數量的前景像素</remarks>
    /// <example>
    /// <code>Vizion.hamming_change_region (Region, RegionHamming, 3)</code>
    /// </example>
    /// <param name="regions">物件集合，先合成一塊再刪點。</param>
    /// <param name="distance">要改掉幾個前景像素。</param>
    /// <returns>改過像素的區域。</returns>
    public static Region HammingChangeRegion(IReadOnlyList<Region> regions, double distance)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域");
        int flips = LastWhole(distance, "Distance");
        if (flips < 0)
            throw new ArgumentException("Distance 不能是負的");
        for (int i = 0; i < regions.Count; i++)
        {
            if (regions[i] == null)
                throw new ArgumentNullException(nameof(regions));
            if (regions[i].Width != regions[0].Width || regions[i].Height != regions[0].Height)
                throw new ArgumentException("區域尺寸要相同");
        }
        Region union = regions.Count == 1 ? regions[0] : Union(regions);
        if (flips > union.Area)
            throw new ArgumentException("Distance 不能大於面積");
        if (NativeCore.TryRegionHammingChange(regions, flips, out Region native))
            return native;
        byte[] mask = LastPaint(union);
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        if (flips > area)
            throw new ArgumentException("Distance 不能大於面積");
        int dropped = 0;
        for (int i = 0; i < mask.Length && dropped < flips; i++)
        {
            if (mask[i] == 0)
                continue;
            mask[i] = 0;
            dropped++;
        }
        return LastFromMask(union.Width, union.Height, mask);
    }

    /// <summary>一次只讀一個物件。外框點序和 OpenCV 5 的 RETR_EXTERNAL、CHAIN_APPROX_NONE 相同，多塊時取清單第一條，也就是掃描最後找到的那條。0 朝右，之後順時針每 45 度加 1，並把最後一點接回起點。單點沒有鏈碼。</summary>
    /// <remarks>區域外框的鏈碼</remarks>
    /// <example>
    /// <code>Vizion.get_region_chain (Region, Row, Column, Chain)</code>
    /// </example>
    /// <param name="region">單一物件。</param>
    /// <param name="row">起點列。</param>
    /// <param name="column">起點行。</param>
    /// <param name="chain">鏈碼。</param>
    public static void GetRegionChain(Region region, out int row, out int column, out int[] chain)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        GetRegionChain(new[] { region }, out row, out column, out chain);
    }

    /// <summary>物件數必須剛好是 1。空區域會失敗。</summary>
    /// <remarks>區域外框的鏈碼</remarks>
    /// <example>
    /// <code>Vizion.get_region_chain (Region, Row, Column, Chain)</code>
    /// </example>
    /// <param name="regions">只能有一個物件。</param>
    /// <param name="row">起點列。</param>
    /// <param name="column">起點行。</param>
    /// <param name="chain">鏈碼。</param>
    public static void GetRegionChain(IReadOnlyList<Region> regions, out int row, out int column, out int[] chain)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count != 1 || regions[0] == null)
            throw new ArgumentException("get_region_chain 一次只讀一個物件");
        Region region = regions[0];
        if (NativeCore.TryRegionChain(region, out row, out column, out chain))
            return;
        LastContour(region, out int[] rows, out int[] columns);
        if (rows.Length == 0)
            throw new ArgumentException("區域是空的");
        row = rows[0];
        column = columns[0];
        if (rows.Length < 2)
        {
            chain = Array.Empty<int>();
            return;
        }
        chain = new int[rows.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            int next = i + 1 == rows.Length ? 0 : i + 1;
            chain[i] = LastCode(columns[next] - columns[i], rows[next] - rows[i]);
        }
    }
}
