namespace Vizion;

public static partial class Operators
{
    static void PartitionRequire(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Area == 0)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static Region? PartitionDomainMask(IReadOnlyList<Region> regions, IReadOnlyList<Region>? domain)
    {
        if (domain == null)
            return null;
        if (domain.Count == 0)
            throw new ArgumentException("範圍是空的");
        Region united = Union(domain);
        if (united.Width != regions[0].Width || united.Height != regions[0].Height)
            throw new ArgumentException("兩個區域的尺寸要相同");
        if (united.Area == 0)
            throw new ArgumentException("範圍是空的");
        return united;
    }

    static int[] PartitionOwnerFallback(IReadOnlyList<Region> regions, Region? domain, int metric)
    {
        int width = regions[0].Width;
        int height = regions[0].Height;
        int pixels = width * height;
        var owner = new int[pixels];
        var best = new float[pixels];
        byte[]? allowed = domain == null ? null : SectorMask(domain);
        for (int i = 0; i < pixels; i++)
        {
            owner[i] = -1;
            best[i] = float.MaxValue;
        }
        for (int objectIndex = 0; objectIndex < regions.Count; objectIndex++)
        {
            float[] dist = DistanceToward(regions[objectIndex], metric);
            for (int i = 0; i < pixels; i++)
            {
                if (allowed != null && allowed[i] == 0)
                    continue;
                if (dist[i] < best[i])
                {
                    best[i] = dist[i];
                    owner[i] = objectIndex;
                }
            }
        }
        return owner;
    }

    static int[] PartitionOwner(IReadOnlyList<Region> regions, IReadOnlyList<Region>? domain, string metric)
    {
        PartitionRequire(regions);
        Region? mask = PartitionDomainMask(regions, domain);
        int code = ThickMetric(metric);
        if (NativeCore.TryPartitionOwner(regions, mask, code, out int[] owner))
            return owner;
        return PartitionOwnerFallback(regions, mask, code);
    }

    static Region PartitionMaskRegion(int width, int height, int[] owner, int objectIndex)
    {
        var mask = new byte[owner.Length];
        for (int i = 0; i < owner.Length; i++)
            mask[i] = owner[i] == objectIndex ? (byte)255 : (byte)0;
        return SectorFromMask(width, height, mask);
    }

    static Region[] PartitionPieces(IReadOnlyList<Region> regions, int[] owner)
    {
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region piece = PartitionMaskRegion(regions[0].Width, regions[0].Height, owner, i);
            if (piece.Area != 0)
                kept.Add(piece);
        }
        return kept.ToArray();
    }

    static double[] PartitionAreas(IReadOnlyList<Region> regions, int[] owner)
    {
        var areas = new double[regions.Count];
        for (int i = 0; i < owner.Length; i++)
        {
            if (owner[i] >= 0 && owner[i] < areas.Length)
                areas[owner[i]] += 1.0;
        }
        return areas;
    }

    static byte[] PartitionTiesFallback(IReadOnlyList<Region> regions, int metric)
    {
        int pixels = regions[0].Width * regions[0].Height;
        var best = new float[pixels];
        var hits = new int[pixels];
        for (int i = 0; i < pixels; i++)
            best[i] = float.MaxValue;
        for (int objectIndex = 0; objectIndex < regions.Count; objectIndex++)
        {
            float[] dist = DistanceToward(regions[objectIndex], metric);
            for (int i = 0; i < pixels; i++)
            {
                if (dist[i] < best[i])
                    best[i] = dist[i];
            }
        }
        for (int objectIndex = 0; objectIndex < regions.Count; objectIndex++)
        {
            float[] dist = DistanceToward(regions[objectIndex], metric);
            for (int i = 0; i < pixels; i++)
            {
                if (Math.Abs(dist[i] - best[i]) <= 1e-6)
                    hits[i]++;
            }
        }
        var ties = new byte[pixels];
        for (int i = 0; i < pixels; i++)
            ties[i] = hits[i] >= 2 ? (byte)255 : (byte)0;
        return ties;
    }

    static byte[] PartitionBorderMask(int[] owner, int width, int height)
    {
        var mark = new byte[owner.Length];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                int here = owner[row * width + column];
                if (here < 0)
                    continue;
                if (column + 1 < width)
                {
                    int right = owner[row * width + column + 1];
                    if (right >= 0 && right != here)
                    {
                        mark[row * width + column] = 255;
                        mark[row * width + column + 1] = 255;
                    }
                }
                if (row + 1 < height)
                {
                    int down = owner[(row + 1) * width + column];
                    if (down >= 0 && down != here)
                    {
                        mark[row * width + column] = 255;
                        mark[(row + 1) * width + column] = 255;
                    }
                }
            }
        }
        return mark;
    }

    /// <summary>每個像素分給最近的物件。整張影像都會分完。距離相同時算排前面的物件。沒分到像素的物件不會留下。</summary>
    /// <remarks>把每個像素分給最近的物件</remarks>
    /// <example>
    /// <code>Vizion.partition_nearest (Region, Partitioned, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>長大到交界的地盤。</returns>
    public static Region[] PartitionNearest(IReadOnlyList<Region> regions, string metric) =>
        PartitionPieces(regions, PartitionOwner(regions, null, metric));

    /// <summary>單一區域的地盤就是整張影像。</summary>
    /// <remarks>把每個像素分給最近的物件</remarks>
    /// <example>
    /// <code>Vizion.partition_nearest (Region, Partitioned, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>長大到交界的地盤。</returns>
    public static Region[] PartitionNearest(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return PartitionNearest(new[] { region }, metric);
    }

    /// <summary>每個物件的地盤有幾個像素。和物件一一對應，沒分到是 0。</summary>
    /// <remarks>每個物件的地盤有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.partition_area (Region, 'city-block', Area)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個物件分到的像素數。</returns>
    public static double[] PartitionArea(IReadOnlyList<Region> regions, string metric) =>
        PartitionAreas(regions, PartitionOwner(regions, null, metric));

    /// <summary>單一區域的地盤面積就是整張影像的像素數。</summary>
    /// <remarks>每個物件的地盤有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.partition_area (Region, 'city-block', Area)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>地盤的像素數。</returns>
    public static double[] PartitionArea(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return PartitionArea(new[] { region }, metric);
    }

    /// <summary>把地盤畫成標籤影像。1 是第一個物件的地盤。距離相同時標前面的號碼。超過 255 個物件會失敗。</summary>
    /// <remarks>把地盤畫成標籤影像</remarks>
    /// <example>
    /// <code>Vizion.partition_label (Region, ImageLabel, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>地盤標籤影像。</returns>
    public static ImageBuffer PartitionLabel(IReadOnlyList<Region> regions, string metric)
    {
        PartitionRequire(regions);
        if (regions.Count > 255)
            throw new ArgumentException("物件超過 255 個，灰階影像放不下");
        int[] owner = PartitionOwner(regions, null, metric);
        var labels = new byte[owner.Length];
        for (int i = 0; i < owner.Length; i++)
            labels[i] = owner[i] >= 0 ? (byte)(owner[i] + 1) : (byte)0;
        return ImageBuffer.Gray(regions[0].Width, regions[0].Height, labels);
    }

    /// <summary>單一區域的地盤標籤整張都是 1。</summary>
    /// <remarks>把地盤畫成標籤影像</remarks>
    /// <example>
    /// <code>Vizion.partition_label (Region, ImageLabel, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>地盤標籤影像。</returns>
    public static ImageBuffer PartitionLabel(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return PartitionLabel(new[] { region }, metric);
    }

    /// <summary>這個點分給第幾個物件。編號從 1 開始。距離相同時是排前面的那個。座標會先四捨五入到最近的整數。</summary>
    /// <remarks>這個點分給第幾個物件</remarks>
    /// <example>
    /// <code>Vizion.owner_index (Region, 10, 20, 'city-block', Index)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="rows">列，可以是一個數或 tuple。</param>
    /// <param name="columns">行，可以是一個數或 tuple。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>從 1 開始的物件編號。</returns>
    public static double[] OwnerIndex(IReadOnlyList<Region> regions, IReadOnlyList<double> rows, IReadOnlyList<double> columns, string metric)
    {
        if (rows == null)
            throw new ArgumentNullException(nameof(rows));
        if (columns == null)
            throw new ArgumentNullException(nameof(columns));
        if (rows.Count != columns.Count || rows.Count == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        int[] owner = PartitionOwner(regions, null, metric);
        int width = regions[0].Width;
        int height = regions[0].Height;
        var indexes = new double[rows.Count];
        for (int i = 0; i < rows.Count; i++)
        {
            int row = (int)Math.Round(rows[i], MidpointRounding.ToEven);
            int column = (int)Math.Round(columns[i], MidpointRounding.ToEven);
            if ((uint)row >= (uint)height || (uint)column >= (uint)width)
                throw new ArgumentException("點超出影像範圍");
            indexes[i] = owner[row * width + column] + 1;
        }
        return indexes;
    }

    /// <summary>單一區域也回傳這個點的物件編號。</summary>
    /// <remarks>這個點分給第幾個物件</remarks>
    /// <example>
    /// <code>Vizion.owner_index (Region, 10, 20, 'city-block', Index)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="rows">列，可以是一個數或 tuple。</param>
    /// <param name="columns">行，可以是一個數或 tuple。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>從 1 開始的物件編號。</returns>
    public static double[] OwnerIndex(Region region, IReadOnlyList<double> rows, IReadOnlyList<double> columns, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return OwnerIndex(new[] { region }, rows, columns, metric);
    }

    /// <summary>上下左右有別人的地盤才算交界。每個還有交界的物件各留一層。距離相同時交界算在前面的物件上。</summary>
    /// <remarks>留下地盤相接的那一層像素</remarks>
    /// <example>
    /// <code>Vizion.partition_border (Region, Border, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>每個還有交界的物件的那一層像素。</returns>
    public static Region[] PartitionBorder(IReadOnlyList<Region> regions, string metric)
    {
        int[] owner = PartitionOwner(regions, null, metric);
        byte[] mark = PartitionBorderMask(owner, regions[0].Width, regions[0].Height);
        var kept = new List<Region>();
        for (int objectIndex = 0; objectIndex < regions.Count; objectIndex++)
        {
            var mask = new byte[owner.Length];
            int area = 0;
            for (int i = 0; i < owner.Length; i++)
            {
                if (mark[i] != 0 && owner[i] == objectIndex)
                {
                    mask[i] = 255;
                    area++;
                }
            }
            if (area != 0)
                kept.Add(SectorFromMask(regions[0].Width, regions[0].Height, mask));
        }
        return kept.ToArray();
    }

    /// <summary>單一區域沒有別人的地盤，交界是空的。</summary>
    /// <remarks>留下地盤相接的那一層像素</remarks>
    /// <example>
    /// <code>Vizion.partition_border (Region, Border, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>交界像素。</returns>
    public static Region[] PartitionBorder(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return PartitionBorder(new[] { region }, metric);
    }

    /// <summary>留下地盤最大或最小的物件。留下的是長大之後的地盤，不是原來的形狀。一樣大時留排前面的。</summary>
    /// <remarks>留下地盤最大或最小的物件</remarks>
    /// <example>
    /// <code>Vizion.select_territory (Region, Selected, 'large', 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="which">large 或 small。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>選中的地盤。</returns>
    public static Region[] SelectTerritory(IReadOnlyList<Region> regions, string which, string metric)
    {
        string kind = (which ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind != "large" && kind != "small")
            throw new ArgumentException("Which 只能是 large 或 small");
        int[] owner = PartitionOwner(regions, null, metric);
        double[] areas = PartitionAreas(regions, owner);
        int best = 0;
        for (int i = 1; i < areas.Length; i++)
        {
            if (kind == "large")
            {
                if (areas[i] > areas[best])
                    best = i;
            }
            else if (areas[i] < areas[best])
                best = i;
        }
        Region piece = PartitionMaskRegion(regions[0].Width, regions[0].Height, owner, best);
        return piece.Area == 0 ? Array.Empty<Region>() : new[] { piece };
    }

    /// <summary>單一區域的地盤就是自己長大後的整張影像。</summary>
    /// <remarks>留下地盤最大或最小的物件</remarks>
    /// <example>
    /// <code>Vizion.select_territory (Region, Selected, 'large', 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="which">large 或 small。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>選中的地盤。</returns>
    public static Region[] SelectTerritory(Region region, string which, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectTerritory(new[] { region }, which, metric);
    }

    /// <summary>只把指定範圍分給最近的物件。範圍外不屬於任何人。物件可以在範圍外面，仍然用它來算距離。沒分到像素的物件不會留下。</summary>
    /// <remarks>只把指定範圍分給最近的物件</remarks>
    /// <example>
    /// <code>Vizion.partition_domain (Region, Domain, Partitioned, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="domain">只在這個範圍裡分。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>範圍內的地盤。</returns>
    public static Region[] PartitionDomain(IReadOnlyList<Region> regions, IReadOnlyList<Region> domain, string metric) =>
        PartitionPieces(regions, PartitionOwner(regions, domain, metric));

    /// <summary>單一區域也只在指定範圍裡分地盤。</summary>
    /// <remarks>只把指定範圍分給最近的物件</remarks>
    /// <example>
    /// <code>Vizion.partition_domain (Region, Domain, Partitioned, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="domain">只在這個範圍裡分。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>範圍內的地盤。</returns>
    public static Region[] PartitionDomain(Region region, Region domain, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (domain == null)
            throw new ArgumentNullException(nameof(domain));
        return PartitionDomain(new[] { region }, new[] { domain }, metric);
    }

    public static Region[] PartitionDomain(Region region, IReadOnlyList<Region> domain, string metric) =>
        PartitionDomain(new[] { region ?? throw new ArgumentNullException(nameof(region)) }, domain, metric);

    public static Region[] PartitionDomain(IReadOnlyList<Region> regions, Region domain, string metric) =>
        PartitionDomain(regions, new[] { domain ?? throw new ArgumentNullException(nameof(domain)) }, metric);

    /// <summary>留下距離打成平手的像素。這些像素在分地盤時會算給排前面的物件。沒有平手時區域是空的。</summary>
    /// <remarks>留下距離打成平手的像素</remarks>
    /// <example>
    /// <code>Vizion.tie_region (Region, Ties, 'city-block')</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>平手的像素。沒有平手時是空集合。</returns>
    public static Region[] TieRegion(IReadOnlyList<Region> regions, string metric)
    {
        PartitionRequire(regions);
        int code = ThickMetric(metric);
        Region ties;
        if (!NativeCore.TryTieRegion(regions, code, out ties))
            ties = SectorFromMask(regions[0].Width, regions[0].Height, PartitionTiesFallback(regions, code));
        return ties.Area == 0 ? Array.Empty<Region>() : new[] { ties };
    }

    /// <summary>單一區域沒有平手。</summary>
    /// <remarks>留下距離打成平手的像素</remarks>
    /// <example>
    /// <code>Vizion.tie_region (Region, Ties, 'city-block')</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="metric">chessboard、city-block 或 euclidean。</param>
    /// <returns>平手的像素。</returns>
    public static Region[] TieRegion(Region region, string metric)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return TieRegion(new[] { region }, metric);
    }
}
