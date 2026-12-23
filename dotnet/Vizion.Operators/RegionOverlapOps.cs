namespace Vizion;

public static partial class Operators
{
    static void OverlapRequire(Region region, string name)
    {
        if (region == null)
            throw new ArgumentNullException(name);
        if (region.Area == 0)
            throw new ArgumentException("區域是空的");
    }

    static void OverlapCanvas(Region left, Region right)
    {
        if (left.Width != right.Width || left.Height != right.Height)
            throw new ArgumentException("兩個區域的尺寸要相同");
    }

    static void OverlapPair(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, out Region[] left, out Region[] right)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        if (region1.Count == 0 || region2.Count == 0)
            throw new ArgumentException("區域是空的");
        bool leftEmpty = true;
        bool rightEmpty = true;
        for (int i = 0; i < region1.Count; i++)
        {
            if (region1[i] == null)
                throw new ArgumentNullException(nameof(region1));
            if (region1[i].Area != 0)
                leftEmpty = false;
        }
        for (int i = 0; i < region2.Count; i++)
        {
            if (region2[i] == null)
                throw new ArgumentNullException(nameof(region2));
            if (region2[i].Area != 0)
                rightEmpty = false;
        }
        if (leftEmpty || rightEmpty)
            throw new ArgumentException("區域是空的");
        OverlapCanvas(region1[0], region2[0]);
        for (int i = 1; i < region1.Count; i++)
            OverlapCanvas(region1[0], region1[i]);
        for (int i = 1; i < region2.Count; i++)
            OverlapCanvas(region2[0], region2[i]);
        int leftCount = region1.Count;
        int rightCount = region2.Count;
        if (leftCount == 1 && rightCount > 1)
        {
            left = new Region[rightCount];
            right = new Region[rightCount];
            for (int i = 0; i < rightCount; i++)
            {
                left[i] = region1[0];
                right[i] = region2[i];
            }
        }
        else if (rightCount == 1 && leftCount > 1)
        {
            left = new Region[leftCount];
            right = new Region[leftCount];
            for (int i = 0; i < leftCount; i++)
            {
                left[i] = region1[i];
                right[i] = region2[0];
            }
        }
        else if (leftCount != rightCount)
        {
            throw new ArgumentException("兩個區域的物件數要相同，或其中一邊只有一個物件");
        }
        else
        {
            left = new Region[leftCount];
            right = new Region[rightCount];
            for (int i = 0; i < leftCount; i++)
            {
                left[i] = region1[i];
                right[i] = region2[i];
            }
        }
        for (int i = 0; i < left.Length; i++)
        {
            if (left[i].Area == 0 || right[i].Area == 0)
                throw new ArgumentException($"第 {i + 1} 個物件是空的");
        }
    }

    static void OverlapCount(Region left, Region right, out int inter, out int only, out int unionArea, out int area)
    {
        OverlapRequire(left, nameof(left));
        OverlapRequire(right, nameof(right));
        OverlapCanvas(left, right);
        if (NativeCore.TryRegionOverlap(left, right, out inter, out only, out unionArea, out area))
            return;
        byte[] first = SectorMask(left);
        byte[] second = SectorMask(right);
        inter = 0;
        only = 0;
        unionArea = 0;
        area = 0;
        for (int i = 0; i < first.Length; i++)
        {
            bool one = first[i] != 0;
            bool other = second[i] != 0;
            if (one)
                area++;
            if (one && other)
                inter++;
            if (one && !other)
                only++;
            if (one || other)
                unionArea++;
        }
    }

    static double[] OverlapEach(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, Func<int, int, int, int, double> pick)
    {
        OverlapPair(region1, region2, out Region[] left, out Region[] right);
        var values = new double[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            OverlapCount(left[i], right[i], out int inter, out int only, out int unionArea, out int area);
            values[i] = pick(inter, only, unionArea, area);
        }
        return values;
    }

    static Region OverlapXor(Region left, Region right)
    {
        OverlapRequire(left, nameof(left));
        OverlapRequire(right, nameof(right));
        OverlapCanvas(left, right);
        if (NativeCore.TryRegionXor(left, right, out Region region))
            return region;
        byte[] first = SectorMask(left);
        byte[] second = SectorMask(right);
        var mask = new byte[first.Length];
        for (int i = 0; i < first.Length; i++)
            mask[i] = ((first[i] != 0) ^ (second[i] != 0)) ? (byte)255 : (byte)0;
        return SectorFromMask(left.Width, left.Height, mask);
    }

    /// <summary>依順序配對後，數兩個物件重疊的像素。物件數相同，或其中一邊只有一個物件時，那個物件會配對另一邊的每一個。一個結果也是 tuple。</summary>
    /// <remarks>兩組物件重疊幾個像素</remarks>
    /// <example>
    /// <code>Vizion.area_intersection (Region1, Region2, Area)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對重疊的像素數。</returns>
    public static double[] AreaIntersection(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        OverlapEach(region1, region2, (inter, _, _, _) => inter);

    /// <summary>單一區域也回傳只有一筆的重疊面積。</summary>
    /// <remarks>兩組物件重疊幾個像素</remarks>
    /// <example>
    /// <code>Vizion.area_intersection (Region1, Region2, Area)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>重疊的像素數。</returns>
    public static double[] AreaIntersection(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return AreaIntersection(new[] { region1 }, new[] { region2 });
    }

    public static double[] AreaIntersection(Region region1, IReadOnlyList<Region> region2) =>
        AreaIntersection(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] AreaIntersection(IReadOnlyList<Region> region1, Region region2) =>
        AreaIntersection(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>聯集是任一邊有的像素。配對方式和重疊面積相同。</summary>
    /// <remarks>兩組物件合併後有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.area_union (Region1, Region2, Area)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對聯集的像素數。</returns>
    public static double[] AreaUnion(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        OverlapEach(region1, region2, (_, _, unionArea, _) => unionArea);

    /// <summary>單一區域也回傳只有一筆的聯集面積。</summary>
    /// <remarks>兩組物件合併後有幾個像素</remarks>
    /// <example>
    /// <code>Vizion.area_union (Region1, Region2, Area)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>聯集的像素數。</returns>
    public static double[] AreaUnion(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return AreaUnion(new[] { region1 }, new[] { region2 });
    }

    public static double[] AreaUnion(Region region1, IReadOnlyList<Region> region2) =>
        AreaUnion(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] AreaUnion(IReadOnlyList<Region> region1, Region region2) =>
        AreaUnion(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>只算第一組有、第二組沒有的像素。完全蓋住時是 0。</summary>
    /// <remarks>第一組比第二組多出來的像素</remarks>
    /// <example>
    /// <code>Vizion.area_difference (Region1, Region2, Area)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對只在第一組裡的像素數。</returns>
    public static double[] AreaDifference(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        OverlapEach(region1, region2, (_, only, _, _) => only);

    /// <summary>單一區域也回傳只有一筆的差集面積。</summary>
    /// <remarks>第一組比第二組多出來的像素</remarks>
    /// <example>
    /// <code>Vizion.area_difference (Region1, Region2, Area)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>只在第一個區域裡的像素數。</returns>
    public static double[] AreaDifference(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return AreaDifference(new[] { region1 }, new[] { region2 });
    }

    public static double[] AreaDifference(Region region1, IReadOnlyList<Region> region2) =>
        AreaDifference(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] AreaDifference(IReadOnlyList<Region> region1, Region region2) =>
        AreaDifference(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>重疊像素數除以聯集像素數。完全一樣是 1，完全沒碰到是 0。</summary>
    /// <remarks>兩組物件的重疊比例</remarks>
    /// <example>
    /// <code>Vizion.region_iou (Region1, Region2, IoU)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對的重疊比例。</returns>
    public static double[] RegionIou(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        OverlapEach(region1, region2, (inter, _, unionArea, _) => unionArea == 0 ? 0.0 : (double)inter / unionArea);

    /// <summary>單一區域也回傳只有一筆的重疊比例。</summary>
    /// <remarks>兩組物件的重疊比例</remarks>
    /// <example>
    /// <code>Vizion.region_iou (Region1, Region2, IoU)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>重疊除以聯集。</returns>
    public static double[] RegionIou(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return RegionIou(new[] { region1 }, new[] { region2 });
    }

    public static double[] RegionIou(Region region1, IReadOnlyList<Region> region2) =>
        RegionIou(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] RegionIou(IReadOnlyList<Region> region1, Region region2) =>
        RegionIou(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>重疊像素數除以第一組的面積。第一組整個被蓋住是 1。這和調換兩組的結果不一樣。</summary>
    /// <remarks>第一組有多少落在第二組裡</remarks>
    /// <example>
    /// <code>Vizion.region_cover (Region1, Region2, Cover)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對第一組被蓋住的比例。</returns>
    public static double[] RegionCover(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        OverlapEach(region1, region2, (inter, _, _, area) => area == 0 ? 0.0 : (double)inter / area);

    /// <summary>單一區域也回傳只有一筆的覆蓋比例。</summary>
    /// <remarks>第一組有多少落在第二組裡</remarks>
    /// <example>
    /// <code>Vizion.region_cover (Region1, Region2, Cover)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>第一組被蓋住的比例。</returns>
    public static double[] RegionCover(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return RegionCover(new[] { region1 }, new[] { region2 });
    }

    public static double[] RegionCover(Region region1, IReadOnlyList<Region> region2) =>
        RegionCover(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] RegionCover(IReadOnlyList<Region> region1, Region region2) =>
        RegionCover(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>第一組的每個像素都在第二組裡就是 1，否則是 0。</summary>
    /// <remarks>第一組是否完全落在第二組裡</remarks>
    /// <example>
    /// <code>Vizion.region_inside (Region1, Region2, Inside)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對是否完全被包含。</returns>
    public static double[] RegionInside(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2) =>
        OverlapEach(region1, region2, (_, only, _, _) => only == 0 ? 1.0 : 0.0);

    /// <summary>單一區域也回傳只有一筆的包含結果。</summary>
    /// <remarks>第一組是否完全落在第二組裡</remarks>
    /// <example>
    /// <code>Vizion.region_inside (Region1, Region2, Inside)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>完全落在第二個區域裡就是 1，否則 0。</returns>
    public static double[] RegionInside(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return RegionInside(new[] { region1 }, new[] { region2 });
    }

    public static double[] RegionInside(Region region1, IReadOnlyList<Region> region2) =>
        RegionInside(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static double[] RegionInside(IReadOnlyList<Region> region1, Region region2) =>
        RegionInside(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });

    /// <summary>留下第一組裡、被第二組蓋住的比例在下限和上限之間的物件，兩端都含在內。寫反了會自動對調。第二組若只有一個物件，會拿來比對每一個。沒有符合的就得到空集合。</summary>
    /// <remarks>用被蓋住的比例篩選物件</remarks>
    /// <example>
    /// <code>Vizion.select_cover (Region1, Region2, Selected, 0.9, 1)</code>
    /// </example>
    /// <param name="region1">要篩選的物件。</param>
    /// <param name="region2">對照區域。</param>
    /// <param name="low">比例下限。</param>
    /// <param name="high">比例上限。</param>
    /// <returns>覆蓋比例落在範圍裡的物件。</returns>
    public static Region[] SelectCover(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2, double low, double high)
    {
        if (double.IsNaN(low) || double.IsInfinity(low) || double.IsNaN(high) || double.IsInfinity(high))
            throw new ArgumentOutOfRangeException(nameof(low), "上下限必須是有限的數");
        OverlapPair(region1, region2, out Region[] left, out Region[] right);
        if (region1.Count != left.Length)
            throw new ArgumentException("篩選時第一組的物件會各自保留，請讓兩邊物件數相同，或第二組只有一個物件");
        double floor = low <= high ? low : high;
        double ceiling = low <= high ? high : low;
        var kept = new List<Region>();
        for (int i = 0; i < left.Length; i++)
        {
            OverlapCount(left[i], right[i], out int inter, out _, out _, out int area);
            double cover = area == 0 ? 0.0 : (double)inter / area;
            if (cover >= floor && cover <= ceiling)
                kept.Add(region1[i]);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域依覆蓋比例決定留或不留。</summary>
    /// <remarks>用被蓋住的比例篩選物件</remarks>
    /// <example>
    /// <code>Vizion.select_cover (Region1, Region2, Selected, 0.9, 1)</code>
    /// </example>
    /// <param name="region1">要篩選的區域。</param>
    /// <param name="region2">對照區域。</param>
    /// <param name="low">比例下限。</param>
    /// <param name="high">比例上限。</param>
    /// <returns>符合的物件。</returns>
    public static Region[] SelectCover(Region region1, Region region2, double low, double high)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return SelectCover(new[] { region1 }, new[] { region2 }, low, high);
    }

    public static Region[] SelectCover(Region region1, IReadOnlyList<Region> region2, double low, double high) =>
        SelectCover(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2, low, high);

    public static Region[] SelectCover(IReadOnlyList<Region> region1, Region region2, double low, double high) =>
        SelectCover(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) }, low, high);

    /// <summary>兩邊都有或兩邊都沒有的像素不會留下。完全一樣就略過這一對。配對方式和重疊面積相同。物件不會先合併。</summary>
    /// <remarks>留下只在其中一邊的像素</remarks>
    /// <example>
    /// <code>Vizion.sym_difference (Region1, Region2, RegionDifference)</code>
    /// </example>
    /// <param name="region1">第一組物件。</param>
    /// <param name="region2">第二組物件。</param>
    /// <returns>每一對只在其中一邊的像素。完全相同的配對不會留下。</returns>
    public static Region[] SymDifference(IReadOnlyList<Region> region1, IReadOnlyList<Region> region2)
    {
        OverlapPair(region1, region2, out Region[] left, out Region[] right);
        var kept = new List<Region>();
        for (int i = 0; i < left.Length; i++)
        {
            Region xor = OverlapXor(left[i], right[i]);
            if (xor.Area != 0)
                kept.Add(xor);
        }
        return kept.ToArray();
    }

    /// <summary>單一區域的對稱差。完全相同時得到空集合。</summary>
    /// <remarks>留下只在其中一邊的像素</remarks>
    /// <example>
    /// <code>Vizion.sym_difference (Region1, Region2, RegionDifference)</code>
    /// </example>
    /// <param name="region1">第一個區域。</param>
    /// <param name="region2">第二個區域。</param>
    /// <returns>只在其中一邊的像素。</returns>
    public static Region[] SymDifference(Region region1, Region region2)
    {
        if (region1 == null)
            throw new ArgumentNullException(nameof(region1));
        if (region2 == null)
            throw new ArgumentNullException(nameof(region2));
        return SymDifference(new[] { region1 }, new[] { region2 });
    }

    public static Region[] SymDifference(Region region1, IReadOnlyList<Region> region2) =>
        SymDifference(new[] { region1 ?? throw new ArgumentNullException(nameof(region1)) }, region2);

    public static Region[] SymDifference(IReadOnlyList<Region> region1, Region region2) =>
        SymDifference(region1, new[] { region2 ?? throw new ArgumentNullException(nameof(region2)) });
}
