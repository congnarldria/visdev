namespace Vizion;

public static partial class Operators
{
    readonly struct NestFacts
    {
        public NestFacts(int[] holders, int[] inside, int[] depth)
        {
            Holders = holders;
            Inside = inside;
            Depth = depth;
        }

        public int[] Holders { get; }
        public int[] Inside { get; }
        public int[] Depth { get; }
    }

    static void NestRequire(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        int width = regions[0]?.Width ?? 0;
        int height = regions[0]?.Height ?? 0;
        if (width < 1 || height < 1)
            throw new ArgumentException("區域尺寸無效");
        if (width > int.MaxValue / height)
            throw new ArgumentException("區域尺寸無效");
        for (int i = 0; i < regions.Count; i++)
        {
            Region region = regions[i] ?? throw new ArgumentNullException(nameof(regions));
            if (region.Area == 0)
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            if (region.Width != width || region.Height != height)
                throw new ArgumentException("兩個區域的尺寸要相同");
        }
    }

    static int NestLevel(double depth)
    {
        if (double.IsNaN(depth) || double.IsInfinity(depth))
            throw new ArgumentException("Depth 必須是數字");
        double rounded = Math.Round(depth);
        if (rounded < int.MinValue || rounded > int.MaxValue)
            throw new ArgumentException("Depth 超出範圍");
        int level = (int)rounded;
        if (level < 0)
            throw new ArgumentException("Depth 不能是負的");
        return level;
    }

    static void NestBounds(byte[] mask, int width, int height, out int top, out int left, out int bottom, out int right)
    {
        top = height;
        left = width;
        bottom = -1;
        right = -1;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                if (mask[row * width + column] == 0)
                    continue;
                if (row < top)
                    top = row;
                if (row > bottom)
                    bottom = row;
                if (column < left)
                    left = column;
                if (column > right)
                    right = column;
            }
        }
    }

    static int NestArea(byte[] mask)
    {
        int area = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                area++;
        }
        return area;
    }

    static byte[] NestSolid(byte[] mask, int width, int height)
    {
        int pixels = width * height;
        var outside = new byte[pixels];
        var stack = new int[pixels];
        int top = 0;
        void Push(int row, int column)
        {
            if ((uint)row >= (uint)height || (uint)column >= (uint)width)
                return;
            int index = row * width + column;
            if (outside[index] != 0 || mask[index] != 0)
                return;
            outside[index] = 1;
            stack[top++] = index;
        }
        for (int column = 0; column < width; column++)
        {
            Push(0, column);
            Push(height - 1, column);
        }
        for (int row = 0; row < height; row++)
        {
            Push(row, 0);
            Push(row, width - 1);
        }
        while (top > 0)
        {
            int index = stack[--top];
            int row = index / width;
            int column = index - row * width;
            Push(row - 1, column);
            Push(row + 1, column);
            Push(row, column - 1);
            Push(row, column + 1);
        }
        var solid = new byte[pixels];
        for (int i = 0; i < pixels; i++)
            solid[i] = mask[i] != 0 || outside[i] == 0 ? (byte)255 : (byte)0;
        return solid;
    }

    static bool NestInside(byte[] inner, byte[] solid)
    {
        for (int i = 0; i < inner.Length; i++)
        {
            if (inner[i] != 0 && solid[i] == 0)
                return false;
        }
        return true;
    }

    static NestFacts NestFallback(IReadOnlyList<Region> regions)
    {
        int count = regions.Count;
        int width = regions[0].Width;
        int height = regions[0].Height;
        var masks = new byte[count][];
        var solids = new byte[count][];
        var objectArea = new int[count];
        var solidArea = new int[count];
        var top = new int[count];
        var left = new int[count];
        var bottom = new int[count];
        var right = new int[count];
        var solidTop = new int[count];
        var solidLeft = new int[count];
        var solidBottom = new int[count];
        var solidRight = new int[count];
        var contains = new bool[count, count];
        for (int i = 0; i < count; i++)
        {
            masks[i] = SectorMask(regions[i]);
            objectArea[i] = NestArea(masks[i]);
            NestBounds(masks[i], width, height, out top[i], out left[i], out bottom[i], out right[i]);
            solids[i] = NestSolid(masks[i], width, height);
            solidArea[i] = NestArea(solids[i]);
            NestBounds(solids[i], width, height, out solidTop[i], out solidLeft[i], out solidBottom[i], out solidRight[i]);
        }
        for (int inner = 0; inner < count; inner++)
        {
            for (int outer = 0; outer < count; outer++)
            {
                if (inner == outer || solidArea[outer] <= objectArea[inner])
                    continue;
                if (top[inner] < solidTop[outer] || left[inner] < solidLeft[outer]
                    || bottom[inner] > solidBottom[outer] || right[inner] > solidRight[outer])
                    continue;
                if (NestInside(masks[inner], solids[outer]))
                    contains[outer, inner] = true;
            }
        }
        var holders = new int[count];
        var inside = new int[count];
        var depth = new int[count];
        for (int inner = 0; inner < count; inner++)
        {
            int best = -1;
            for (int outer = 0; outer < count; outer++)
            {
                if (!contains[outer, inner])
                    continue;
                depth[inner]++;
                inside[outer]++;
                if (best < 0 || solidArea[outer] < solidArea[best]
                    || (solidArea[outer] == solidArea[best] && outer < best))
                    best = outer;
            }
            holders[inner] = best < 0 ? 0 : best + 1;
        }
        return new NestFacts(holders, inside, depth);
    }

    static NestFacts NestCollect(IReadOnlyList<Region> regions)
    {
        NestRequire(regions);
        if (NativeCore.TryRegionNesting(regions, out int[] holders, out int[] inside, out int[] depth))
            return new NestFacts(holders, inside, depth);
        return NestFallback(regions);
    }

    static Region[] NestTake(IReadOnlyList<Region> regions, Func<int, bool> keep)
    {
        var kept = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (keep(i))
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    static double[] NestTuple(int[] values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = values[i];
        return result;
    }

    /// <summary>先把對方的外輪廓填滿，孔洞裡也算裡面。自己不算。兩塊完全一樣大時互不算裡面。維持原來的順序。</summary>
    /// <remarks>留下被別的物件包住的物件</remarks>
    /// <example>
    /// <code>Vizion.select_inner (Region, Selected)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>被別的物件包住的物件。</returns>
    public static Region[] SelectInner(IReadOnlyList<Region> regions)
    {
        NestFacts facts = NestCollect(regions);
        return NestTake(regions, i => facts.Depth[i] > 0);
    }

    /// <summary>單一區域沒有別的物件包住它，結果是空的。</summary>
    /// <remarks>留下被別的物件包住的物件</remarks>
    /// <example>
    /// <code>Vizion.select_inner (Region, Selected)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>被別的物件包住的物件。</returns>
    public static Region[] SelectInner(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectInner(new[] { region });
    }

    /// <summary>最外層，或單獨的一塊，都會留下。維持原來的順序。</summary>
    /// <remarks>留下沒有被包住的物件</remarks>
    /// <example>
    /// <code>Vizion.select_outer (Region, Selected)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>沒有被包住的物件。</returns>
    public static Region[] SelectOuter(IReadOnlyList<Region> regions)
    {
        NestFacts facts = NestCollect(regions);
        return NestTake(regions, i => facts.Depth[i] == 0);
    }

    /// <summary>單一區域沒有被包住，會留下自己。</summary>
    /// <remarks>留下沒有被包住的物件</remarks>
    /// <example>
    /// <code>Vizion.select_outer (Region, Selected)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>沒有被包住的物件。</returns>
    public static Region[] SelectOuter(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectOuter(new[] { region });
    }

    /// <summary>直接包住或透過中間那層包住，都算。維持原來的順序。</summary>
    /// <remarks>留下裡面還有別的物件的物件</remarks>
    /// <example>
    /// <code>Vizion.select_container (Region, Selected)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>裡面還有別的物件的物件。</returns>
    public static Region[] SelectContainer(IReadOnlyList<Region> regions)
    {
        NestFacts facts = NestCollect(regions);
        return NestTake(regions, i => facts.Inside[i] > 0);
    }

    /// <summary>單一區域裡面沒有別的物件，結果是空的。</summary>
    /// <remarks>留下裡面還有別的物件的物件</remarks>
    /// <example>
    /// <code>Vizion.select_container (Region, Selected)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>裡面還有別的物件的物件。</returns>
    public static Region[] SelectContainer(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectContainer(new[] { region });
    }

    /// <summary>它自己被別的物件包住，而且裡面沒有再包別的物件。維持原來的順序。</summary>
    /// <remarks>留下最裡面的物件</remarks>
    /// <example>
    /// <code>Vizion.innermost (Region, Selected)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>被包住、而且裡面是空的物件。</returns>
    public static Region[] Innermost(IReadOnlyList<Region> regions)
    {
        NestFacts facts = NestCollect(regions);
        return NestTake(regions, i => facts.Depth[i] > 0 && facts.Inside[i] == 0);
    }

    /// <summary>單一區域不會是最裡面的物件，結果是空的。</summary>
    /// <remarks>留下最裡面的物件</remarks>
    /// <example>
    /// <code>Vizion.innermost (Region, Selected)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>被包住、而且裡面是空的物件。</returns>
    public static Region[] Innermost(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return Innermost(new[] { region });
    }

    /// <summary>0 是沒有被包住的。1 是只在一層裡面。數字是包住它的物件有幾個。Depth 會先四捨五入成整數。</summary>
    /// <remarks>留下被包住幾層的物件</remarks>
    /// <example>
    /// <code>Vizion.select_depth (Region, Selected, 1)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <param name="depth">0 是最外層。</param>
    /// <returns>這一層的物件。</returns>
    public static Region[] SelectDepth(IReadOnlyList<Region> regions, double depth)
    {
        int level = NestLevel(depth);
        NestFacts facts = NestCollect(regions);
        return NestTake(regions, i => facts.Depth[i] == level);
    }

    /// <summary>單一區域也依被包住的層數篩選。</summary>
    /// <remarks>留下被包住幾層的物件</remarks>
    /// <example>
    /// <code>Vizion.select_depth (Region, Selected, 1)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <param name="depth">0 是最外層。</param>
    /// <returns>這一層的物件。</returns>
    public static Region[] SelectDepth(Region region, double depth)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return SelectDepth(new[] { region }, depth);
    }

    /// <summary>有好幾層時，留實心面積最小的那一個。面積一樣留編號較小的。沒有是 0。編號從 1 開始。一個結果也是 tuple。</summary>
    /// <remarks>每個物件被哪一個包住</remarks>
    /// <example>
    /// <code>Vizion.container_index (Region, Index)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>包住它的最小物件編號。</returns>
    public static double[] ContainerIndex(IReadOnlyList<Region> regions)
    {
        return NestTuple(NestCollect(regions).Holders);
    }

    /// <summary>單一區域沒有被包住，回傳只有一筆的 0。</summary>
    /// <remarks>每個物件被哪一個包住</remarks>
    /// <example>
    /// <code>Vizion.container_index (Region, Index)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>包住它的最小物件編號。</returns>
    public static double[] ContainerIndex(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return ContainerIndex(new[] { region });
    }

    /// <summary>直接或間接包住的都算。沒有是 0。一個結果也是 tuple。</summary>
    /// <remarks>每個物件裡面有幾個物件</remarks>
    /// <example>
    /// <code>Vizion.inner_count (Region, Count)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>每個物件裡面的物件數。</returns>
    public static double[] InnerCount(IReadOnlyList<Region> regions)
    {
        return NestTuple(NestCollect(regions).Inside);
    }

    /// <summary>單一區域裡面沒有別的物件，回傳只有一筆的 0。</summary>
    /// <remarks>每個物件裡面有幾個物件</remarks>
    /// <example>
    /// <code>Vizion.inner_count (Region, Count)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>裡面的物件數。</returns>
    public static double[] InnerCount(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return InnerCount(new[] { region });
    }

    /// <summary>沒有被包住是 0。數字是包住它的物件有幾個。一個結果也是 tuple。</summary>
    /// <remarks>每個物件被幾層包住</remarks>
    /// <example>
    /// <code>Vizion.nesting_depth (Region, Depth)</code>
    /// </example>
    /// <param name="regions">物件。</param>
    /// <returns>每個物件被包住的層數。</returns>
    public static double[] NestingDepth(IReadOnlyList<Region> regions)
    {
        return NestTuple(NestCollect(regions).Depth);
    }

    /// <summary>單一區域沒有被包住，回傳只有一筆的 0。</summary>
    /// <remarks>每個物件被幾層包住</remarks>
    /// <example>
    /// <code>Vizion.nesting_depth (Region, Depth)</code>
    /// </example>
    /// <param name="region">物件。</param>
    /// <returns>被包住的層數。</returns>
    public static double[] NestingDepth(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        return NestingDepth(new[] { region });
    }
}
