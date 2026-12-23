namespace Vizion;

public static partial class Operators
{
    static int SplitRoundEven(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value > int.MaxValue - 1.0 || value < int.MinValue + 1.0)
            return int.MinValue;
        double floor = Math.Floor(value);
        double frac = value - floor;
        int whole = (int)floor;
        if (frac > 0.5)
            return whole + 1;
        if (frac < 0.5)
            return whole;
        return (whole & 1) != 0 ? whole + 1 : whole;
    }

    static byte[] SplitMask(Region region)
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

    static Region SplitRegionFromMask(int width, int height, byte[] mask)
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

    static bool SplitBounds(byte[] mask, int width, int height, out int row1, out int column1, out int row2, out int column2)
    {
        row1 = height;
        column1 = width;
        row2 = -1;
        column2 = -1;
        bool found = false;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                if (mask[row * width + column] == 0)
                    continue;
                if (row < row1)
                    row1 = row;
                if (row > row2)
                    row2 = row;
                if (column < column1)
                    column1 = column;
                if (column > column2)
                    column2 = column;
                found = true;
            }
        }
        return found;
    }

    static Region[] PartitionFallback(Region region, double distance, double percent)
    {
        byte[] mask = SplitMask(region);
        if (!SplitBounds(mask, region.Width, region.Height, out int row1, out int column1, out int row2, out int column2))
            return Array.Empty<Region>();
        bool alongColumns = (column2 - column1) >= (row2 - row1);
        int start = alongColumns ? column1 : row1;
        int end = alongColumns ? column2 : row2;
        var projection = new int[alongColumns ? region.Width : region.Height];
        if (alongColumns)
        {
            for (int column = 0; column < region.Width; column++)
            {
                int sum = 0;
                for (int row = 0; row < region.Height; row++)
                {
                    if (mask[row * region.Width + column] != 0)
                        sum++;
                }
                projection[column] = sum;
            }
        }
        else
        {
            for (int row = 0; row < region.Height; row++)
            {
                int sum = 0;
                for (int column = 0; column < region.Width; column++)
                {
                    if (mask[row * region.Width + column] != 0)
                        sum++;
                }
                projection[row] = sum;
            }
        }
        int low = SplitRoundEven(distance * (1.0 - percent / 100.0));
        if (low < 1)
            low = 1;
        int high = SplitRoundEven(distance * (1.0 + percent / 100.0));
        if (high < low)
            high = low;
        var pieces = new List<Region>();
        int cursor = start;
        int limit = end - start + 2;
        for (int guard = 0; guard < limit; guard++)
        {
            int begin;
            int finish;
            if (cursor > end)
                break;
            if (end - cursor + 1 <= high)
            {
                begin = cursor;
                finish = end;
                cursor = end + 1;
            }
            else
            {
                int windowA = Math.Min(end, cursor + low);
                int windowB = Math.Min(end, cursor + high);
                if (windowA > windowB)
                {
                    begin = cursor;
                    finish = end;
                    cursor = end + 1;
                }
                else
                {
                    int best = projection[windowA];
                    int cut = windowA;
                    for (int axis = windowA + 1; axis <= windowB; axis++)
                    {
                        if (projection[axis] < best)
                        {
                            best = projection[axis];
                            cut = axis;
                        }
                    }
                    if (cut <= cursor)
                    {
                        begin = cursor;
                        finish = end;
                        cursor = end + 1;
                    }
                    else
                    {
                        begin = cursor;
                        finish = cut - 1;
                        cursor = cut;
                        if (projection[cut] == 0)
                        {
                            while (cursor <= end && projection[cursor] == 0)
                                cursor++;
                        }
                    }
                }
            }
            var piece = new byte[mask.Length];
            if (alongColumns)
            {
                for (int row = 0; row < region.Height; row++)
                {
                    for (int column = begin; column <= finish; column++)
                    {
                        if ((uint)column < (uint)region.Width)
                            piece[row * region.Width + column] = mask[row * region.Width + column];
                    }
                }
            }
            else
            {
                for (int row = begin; row <= finish; row++)
                {
                    if ((uint)row < (uint)region.Height)
                        Array.Copy(mask, row * region.Width, piece, row * region.Width, region.Width);
                }
            }
            Region part = SplitRegionFromMask(region.Width, region.Height, piece);
            if (part.Rows.Length > 0)
                pieces.Add(part);
            if (cursor > end)
                break;
        }
        return pieces.ToArray();
    }

    /// <summary>每個物件沿外接框較長的那一邊切開。在 Distance 上下 Percent% 的範圍裡，優先切在投影最小、也就是空隙所在的位置。寬度剛好一半時依偶數捨入，和 Python 的 round 相同。</summary>
    /// <remarks>依大約寬度切開區域</remarks>
    /// <example>
    /// <code>Vizion.partition_dynamic (Region, Partitioned, 20, 40)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="distance">每一段大約的寬度，至少 1。</param>
    /// <param name="percent">寬度可以差幾個百分點，0 到 100。</param>
    /// <returns>切開後的物件。</returns>
    public static Region[] PartitionDynamic(Region region, double distance, double percent)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (double.IsNaN(distance) || double.IsInfinity(distance) || distance < 1)
            throw new ArgumentOutOfRangeException(nameof(distance), "Distance 至少要 1");
        if (double.IsNaN(percent) || double.IsInfinity(percent) || percent < 0 || percent > 100)
            throw new ArgumentOutOfRangeException(nameof(percent), "Percent 要在 0 到 100");
        if (NativeCore.TryRegionPartitionDynamic(region, distance, percent, out Region[] pieces))
            return pieces;
        return PartitionFallback(region, distance, percent);
    }

    /// <summary>每個物件分開切開，空物件略過。</summary>
    /// <remarks>依大約寬度切開區域</remarks>
    /// <example>
    /// <code>Vizion.partition_dynamic (Region, Partitioned, 20, 40)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="distance">每一段大約的寬度，至少 1。</param>
    /// <param name="percent">寬度可以差幾個百分點，0 到 100。</param>
    /// <returns>切開後的物件。</returns>
    public static Region[] PartitionDynamic(IReadOnlyList<Region> regions, double distance, double percent)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var pieces = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            pieces.AddRange(PartitionDynamic(region, distance, percent));
        }
        return pieces.ToArray();
    }

    static Region SymmDifferenceFallback(Region left, Region right)
    {
        byte[] a = SplitMask(left);
        byte[] b = SplitMask(right);
        var mask = new byte[a.Length];
        for (int i = 0; i < a.Length; i++)
            mask[i] = ((a[i] != 0) ^ (b[i] != 0)) ? (byte)255 : (byte)0;
        return SplitRegionFromMask(left.Width, left.Height, mask);
    }

    /// <summary>兩個區域先各自合併，再留下只屬於其中一邊的像素。重疊處會拿掉。</summary>
    /// <remarks>兩個區域的對稱差</remarks>
    /// <example>
    /// <code>Vizion.symm_difference (Region1, Region2, RegionDifference)</code>
    /// </example>
    /// <param name="left">區域一。</param>
    /// <param name="right">區域二，尺寸要相同。</param>
    /// <returns>對稱差區域。</returns>
    public static Region SymmDifference(Region left, Region right)
    {
        if (left == null)
            throw new ArgumentNullException(nameof(left));
        if (right == null)
            throw new ArgumentNullException(nameof(right));
        if (left.Width != right.Width || left.Height != right.Height)
            throw new ArgumentException("兩個區域的尺寸要相同");
        if (NativeCore.TryRegionSymmDifference(left, right, out Region region))
            return region;
        return SymmDifferenceFallback(left, right);
    }

    /// <summary>多個物件先合併再求對稱差。</summary>
    /// <remarks>兩個區域的對稱差</remarks>
    /// <example>
    /// <code>Vizion.symm_difference (Region1, Region2, RegionDifference)</code>
    /// </example>
    /// <param name="left">第一組物件。</param>
    /// <param name="right">第二組物件。</param>
    /// <returns>對稱差區域。</returns>
    public static Region SymmDifference(IReadOnlyList<Region> left, IReadOnlyList<Region> right)
    {
        if (left == null)
            throw new ArgumentNullException(nameof(left));
        if (right == null)
            throw new ArgumentNullException(nameof(right));
        if (left.Count == 0 || right.Count == 0)
            throw new ArgumentException("區域是空的");
        return SymmDifference(left.Count == 1 ? left[0] : Union(left), right.Count == 1 ? right[0] : Union(right));
    }

    static bool ContainsPixel(Region region, int row, int column)
    {
        if ((uint)row >= (uint)region.Height || (uint)column >= (uint)region.Width)
            return false;
        if (NativeCore.TryRegionTestPoints(region, new[] { row }, new[] { column }, out int[] flags))
            return flags.Length == 1 && flags[0] != 0;
        byte[] mask = SplitMask(region);
        return mask[row * region.Width + column] != 0;
    }

    /// <summary>座標先四捨五入。點落在多個物件時回傳編號最小的那個，編號從 1 開始。沒碰到或越界是 0。</summary>
    /// <remarks>點落在第幾個物件</remarks>
    /// <example>
    /// <code>Vizion.get_region_index (Regions, 10, 20, Index)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="rows">點的列，可以是多個。</param>
    /// <param name="columns">點的行，長度要和列相同。</param>
    /// <returns>每個點對應的物件編號。</returns>
    public static int[] GetRegionIndex(IReadOnlyList<Region> regions, double[] rows, double[] columns)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (rows == null || columns == null)
            throw new ArgumentNullException(nameof(rows));
        if (rows.Length != columns.Length || rows.Length == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        var indices = new int[rows.Length];
        for (int point = 0; point < rows.Length; point++)
        {
            int row = SplitRoundEven(rows[point]);
            int column = SplitRoundEven(columns[point]);
            int found = 0;
            for (int index = 0; index < regions.Count; index++)
            {
                Region region = regions[index] ?? throw new ArgumentNullException(nameof(regions));
                if (ContainsPixel(region, row, column))
                {
                    found = index + 1;
                    break;
                }
            }
            indices[point] = found;
        }
        return indices;
    }

    /// <summary>單一區域時，命中回傳 1，否則 0。</summary>
    /// <remarks>點落在第幾個物件</remarks>
    /// <example>
    /// <code>Vizion.get_region_index (Regions, 10, 20, Index)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row">點的列。</param>
    /// <param name="column">點的行。</param>
    /// <returns>命中為 1，否則 0。</returns>
    public static int GetRegionIndex(Region region, double row, double column) =>
        GetRegionIndex(new[] { region }, new[] { row }, new[] { column })[0];

    static float SplitChamferTake(float[] distance, int width, int height, int row, int column, float value, float step)
    {
        if ((uint)row >= (uint)height || (uint)column >= (uint)width)
            return value;
        float candidate = distance[row * width + column] + step;
        return candidate < value ? candidate : value;
    }

    static float[] SplitChamfer(Region region)
    {
        int width = region.Width;
        int height = region.Height;
        float orthogonal = 1f;
        float diagonal = 1.4f;
        float knight = 2.1969f;
        var distance = new float[width * height];
        byte[] mask = SplitMask(region);
        for (int i = 0; i < distance.Length; i++)
            distance[i] = mask[i] != 0 ? 0f : 1e6f;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = distance[row * width + column];
                value = SplitChamferTake(distance, width, height, row, column - 1, value, orthogonal);
                value = SplitChamferTake(distance, width, height, row, column - 2, value, orthogonal + orthogonal);
                value = SplitChamferTake(distance, width, height, row - 1, column, value, orthogonal);
                value = SplitChamferTake(distance, width, height, row - 1, column - 1, value, diagonal);
                value = SplitChamferTake(distance, width, height, row - 1, column + 1, value, diagonal);
                value = SplitChamferTake(distance, width, height, row - 1, column - 2, value, knight);
                value = SplitChamferTake(distance, width, height, row - 1, column + 2, value, knight);
                value = SplitChamferTake(distance, width, height, row - 2, column - 1, value, knight);
                value = SplitChamferTake(distance, width, height, row - 2, column + 1, value, knight);
                distance[row * width + column] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
            {
                float value = distance[row * width + column];
                value = SplitChamferTake(distance, width, height, row, column + 1, value, orthogonal);
                value = SplitChamferTake(distance, width, height, row, column + 2, value, orthogonal + orthogonal);
                value = SplitChamferTake(distance, width, height, row + 1, column, value, orthogonal);
                value = SplitChamferTake(distance, width, height, row + 1, column + 1, value, diagonal);
                value = SplitChamferTake(distance, width, height, row + 1, column - 1, value, diagonal);
                value = SplitChamferTake(distance, width, height, row + 1, column + 2, value, knight);
                value = SplitChamferTake(distance, width, height, row + 1, column - 2, value, knight);
                value = SplitChamferTake(distance, width, height, row + 2, column + 1, value, knight);
                value = SplitChamferTake(distance, width, height, row + 2, column - 1, value, knight);
                distance[row * width + column] = value;
            }
        }
        return distance;
    }

    static bool NearFallback(Region left, Region right, double maxDistance)
    {
        if (left.Rows.Length == 0 || right.Rows.Length == 0)
            return false;
        float[] distance = SplitChamfer(left);
        float best = float.MaxValue;
        for (int i = 0; i < right.Rows.Length; i++)
        {
            int offset = right.Rows[i] * right.Width + right.Columns[i];
            for (int column = 0; column < right.Lengths[i]; column++)
            {
                float value = distance[offset + column];
                if (value < best)
                    best = value;
            }
        }
        return best <= maxDistance + 1e-6;
    }

    static bool RegionsNear(Region left, Region right, double maxDistance)
    {
        if (NativeCore.TryRegionNear(left, right, maxDistance, out bool near))
            return near;
        return NearFallback(left, right, maxDistance);
    }

    /// <summary>某一邊的物件，只要和另一邊任一物件的 5×5 歐氏距離不超過 MaxDistance，就會留下。距離 0 表示要重疊。空物件不會留下。</summary>
    /// <remarks>找出距離夠近的物件</remarks>
    /// <example>
    /// <code>Vizion.find_neighbors (Regions1, Regions2, Neighbors1, Neighbors2, 5)</code>
    /// </example>
    /// <param name="left">第一組物件。</param>
    /// <param name="right">第二組物件，尺寸要相同。</param>
    /// <param name="maxDistance">最遠距離，像素，不能是負的。</param>
    /// <param name="neighbors1">第一組裡有鄰居的物件。</param>
    /// <param name="neighbors2">第二組裡有鄰居的物件。</param>
    public static void FindNeighbors(IReadOnlyList<Region> left, IReadOnlyList<Region> right, double maxDistance, out Region[] neighbors1, out Region[] neighbors2)
    {
        if (left == null)
            throw new ArgumentNullException(nameof(left));
        if (right == null)
            throw new ArgumentNullException(nameof(right));
        if (double.IsNaN(maxDistance) || double.IsInfinity(maxDistance) || maxDistance < 0)
            throw new ArgumentOutOfRangeException(nameof(maxDistance), "MaxDistance 不能是負的");
        if (left.Count > 0 && right.Count > 0 && (left[0].Width != right[0].Width || left[0].Height != right[0].Height))
            throw new ArgumentException("兩個區域的尺寸要相同");
        var kept1 = new List<Region>();
        var kept2 = new List<Region>();
        foreach (Region region in left)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(left));
            bool hit = false;
            foreach (Region other in right)
            {
                if (other == null)
                    throw new ArgumentNullException(nameof(right));
                if (region.Width != other.Width || region.Height != other.Height)
                    throw new ArgumentException("兩個區域的尺寸要相同");
                if (RegionsNear(region, other, maxDistance))
                {
                    hit = true;
                    break;
                }
            }
            if (hit)
                kept1.Add(region);
        }
        foreach (Region region in right)
        {
            bool hit = false;
            foreach (Region other in left)
            {
                if (RegionsNear(other, region, maxDistance))
                {
                    hit = true;
                    break;
                }
            }
            if (hit)
                kept2.Add(region);
        }
        neighbors1 = kept1.ToArray();
        neighbors2 = kept2.ToArray();
    }

    static Region EliminateRunsFallback(Region region, int elimShorter)
    {
        byte[] mask = SplitMask(region);
        var kept = new byte[mask.Length];
        for (int row = 0; row < region.Height; row++)
        {
            int column = 0;
            while (column < region.Width)
            {
                while (column < region.Width && mask[row * region.Width + column] == 0)
                    column++;
                int begin = column;
                while (column < region.Width && mask[row * region.Width + column] != 0)
                    column++;
                int length = column - begin;
                if (length > elimShorter)
                {
                    for (int step = 0; step < length; step++)
                        kept[row * region.Width + begin + step] = 255;
                }
            }
        }
        return SplitRegionFromMask(region.Width, region.Height, kept);
    }

    /// <summary>每一列連續前景是一段。長度小於或等於 ElimShorter 的段整段去掉。直的細線每一列都很短，也會被去掉。</summary>
    /// <remarks>去掉太短的水平行程</remarks>
    /// <example>
    /// <code>Vizion.eliminate_runs (Region, RegionClipped, 3)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="elimShorter">這個長度以下的水平行程會去掉，不能是負的。</param>
    /// <returns>去掉短行程之後的區域。整段被清掉時是空區域。</returns>
    public static Region EliminateRuns(Region region, int elimShorter)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (elimShorter < 0)
            throw new ArgumentOutOfRangeException(nameof(elimShorter), "ElimShorter 不能是負的");
        if (NativeCore.TryRegionEliminateRuns(region, elimShorter, out Region clipped))
            return clipped;
        return EliminateRunsFallback(region, elimShorter);
    }

    /// <summary>每個物件分開去掉短行程。整段被清掉的物件不會留下。</summary>
    /// <remarks>去掉太短的水平行程</remarks>
    /// <example>
    /// <code>Vizion.eliminate_runs (Region, RegionClipped, 3)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="elimShorter">這個長度以下的水平行程會去掉。</param>
    /// <returns>仍有像素的物件。</returns>
    public static Region[] EliminateRuns(IReadOnlyList<Region> regions, double elimShorter)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (double.IsNaN(elimShorter) || double.IsInfinity(elimShorter))
            throw new ArgumentOutOfRangeException(nameof(elimShorter), "ElimShorter 不是數值");
        int limit = SplitRoundEven(elimShorter);
        if (limit < 0)
            throw new ArgumentOutOfRangeException(nameof(elimShorter), "ElimShorter 不能是負的");
        var kept = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            Region clipped = EliminateRuns(region, limit);
            if (clipped.Rows.Length > 0)
                kept.Add(clipped);
        }
        return kept.ToArray();
    }

    static Region HolesFallback(Region region)
    {
        int width = region.Width;
        int height = region.Height;
        byte[] mark = SplitMask(region);
        var stack = new int[width * height];
        int top = 0;
        void Push(int row, int column)
        {
            int at = row * width + column;
            if (mark[at] != 0)
                return;
            mark[at] = 128;
            stack[top++] = at;
        }
        for (int column = 0; column < width; column++)
        {
            Push(0, column);
            if (height > 1)
                Push(height - 1, column);
        }
        for (int row = 1; row < height - 1; row++)
        {
            Push(row, 0);
            if (width > 1)
                Push(row, width - 1);
        }
        int[] dRow = { -1, 1, 0, 0 };
        int[] dCol = { 0, 0, -1, 1 };
        while (top > 0)
        {
            int at = stack[--top];
            int row = at / width;
            int column = at - row * width;
            for (int n = 0; n < 4; n++)
            {
                int nextRow = row + dRow[n];
                int nextCol = column + dCol[n];
                if ((uint)nextRow >= (uint)height || (uint)nextCol >= (uint)width)
                    continue;
                Push(nextRow, nextCol);
            }
        }
        var holes = new byte[mark.Length];
        for (int i = 0; i < mark.Length; i++)
            holes[i] = mark[i] == 0 ? (byte)255 : (byte)0;
        return SplitRegionFromMask(width, height, holes);
    }

    static Region HoleMask(Region region)
    {
        if (NativeCore.TryRegionHoles(region, out Region holes))
            return holes;
        return HolesFallback(region);
    }

    /// <summary>先把物件合成再做八連通。每個物件裡被圍住、而且沒碰到影像邊緣的洞會另外變成物件。碰到邊緣的缺口不算孔。洞與洞之間用八連通合併。</summary>
    /// <remarks>拆開物件並取出孔洞</remarks>
    /// <example>
    /// <code>Vizion.connect_and_holes (Region, ConnectedRegions, Holes)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="connected">拆開的物件。</param>
    /// <param name="holes">這些物件裡的孔。</param>
    public static void ConnectAndHoles(Region region, out Region[] connected, out Region[] holes)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        connected = Connection(region);
        var found = new List<Region>();
        foreach (Region part in connected)
        {
            Region mask = HoleMask(part);
            if (mask.Rows.Length == 0)
                continue;
            found.AddRange(Connection(mask));
        }
        holes = found.ToArray();
    }

    /// <summary>多個物件先合併，再拆開並取出孔洞。</summary>
    /// <remarks>拆開物件並取出孔洞</remarks>
    /// <example>
    /// <code>Vizion.connect_and_holes (Region, ConnectedRegions, Holes)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="connected">拆開的物件。</param>
    /// <param name="holes">這些物件裡的孔。</param>
    public static void ConnectAndHoles(IReadOnlyList<Region> regions, out Region[] connected, out Region[] holes)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
        {
            connected = Array.Empty<Region>();
            holes = Array.Empty<Region>();
            return;
        }
        ConnectAndHoles(regions.Count == 1 ? regions[0] : Union(regions), out connected, out holes);
    }
}
