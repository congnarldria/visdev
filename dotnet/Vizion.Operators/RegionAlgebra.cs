namespace Vizion;

public readonly struct AxisRectangle
{
    public AxisRectangle(int row1, int column1, int row2, int column2)
    {
        Row1 = row1;
        Column1 = column1;
        Row2 = row2;
        Column2 = column2;
    }

    public int Row1 { get; }
    public int Column1 { get; }
    public int Row2 { get; }
    public int Column2 { get; }
    public int Width => Column2 - Column1 + 1;
    public int Height => Row2 - Row1 + 1;
}

public readonly struct Intensity
{
    public Intensity(double mean, double deviation)
    {
        Mean = mean;
        Deviation = deviation;
    }

    public double Mean { get; }
    public double Deviation { get; }
}

public static partial class Operators
{
    /// <summary>結果是單一區域，兩個輸入尺寸要相同。</summary>
    /// <remarks>兩個區域的聯集</remarks>
    /// <example>
    /// <code>Vizion.union2 (Region1, Region2, RegionUnion)</code>
    /// </example>
    /// <param name="left">區域一。</param>
    /// <param name="right">區域二。</param>
    /// <returns>聯集區域。</returns>
    public static Region Union(Region left, Region right) => Combine(left, right, CombineKind.Union);

    /// <summary>把 connection 拆開的物件合成一個區域。</summary>
    /// <remarks>合併全部物件</remarks>
    /// <example>
    /// <code>Vizion.union1 (Region, RegionUnion)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>合併成一個區域。</returns>
    public static Region Union(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("沒有區域可以合併");
        var runs = new List<Run>();
        for (int i = 0; i < regions.Count; i++)
            Append(runs, regions[i]);
        return FromRuns(regions[0].Width, regions[0].Height, runs);
    }

    /// <summary>留下兩個區域都有的像素。尺寸要相同。</summary>
    /// <remarks>區域交集</remarks>
    /// <example>
    /// <code>Vizion.intersection (Region1, Region2, RegionIntersection)</code>
    /// </example>
    /// <param name="left">區域一。</param>
    /// <param name="right">區域二。</param>
    /// <returns>交集區域。</returns>
    public static Region Intersection(Region left, Region right) => Combine(left, right, CombineKind.Intersection);

    public static Region Intersection(Region left, IReadOnlyList<Region> right) => Intersection(left, Union(right));

    public static Region Intersection(IReadOnlyList<Region> left, Region right) => Intersection(Union(left), right);

    public static Region Intersection(IReadOnlyList<Region> left, IReadOnlyList<Region> right) => Intersection(Union(left), Union(right));

    /// <summary>留下只在第一個區域、不在第二個區域的像素。</summary>
    /// <remarks>區域相減</remarks>
    /// <example>
    /// <code>Vizion.difference (Region, Sub, RegionDifference)</code>
    /// </example>
    /// <param name="left">被減的區域。</param>
    /// <param name="right">要減掉的區域。</param>
    /// <returns>只留在第一個區域、不在第二個區域的像素。</returns>
    public static Region Difference(Region left, Region right) => Combine(left, right, CombineKind.Difference);

    public static Region Difference(Region left, IReadOnlyList<Region> right) => Difference(left, Union(right));

    public static Region Difference(IReadOnlyList<Region> left, Region right) => Difference(Union(left), right);

    public static Region Difference(IReadOnlyList<Region> left, IReadOnlyList<Region> right) => Difference(Union(left), Union(right));

    public static Region[] Concat(Region left, Region right) => Concat(new[] { left }, new[] { right });

    public static Region[] Concat(Region left, IReadOnlyList<Region> right) => Concat(new[] { left }, right);

    public static Region[] Concat(IReadOnlyList<Region> left, Region right) => Concat(left, new[] { right });

    public static Region[] Concat(IReadOnlyList<Region> left, IReadOnlyList<Region> right)
    {
        if (left == null || right == null)
            throw new ArgumentNullException(nameof(left));
        if (left.Count == 0)
            return right as Region[] ?? Copy(right);
        if (right.Count == 0)
            return left as Region[] ?? Copy(left);
        if (left[0].Width != right[0].Width || left[0].Height != right[0].Height)
            throw new ArgumentException("兩個區域的尺寸不同");
        var all = new Region[left.Count + right.Count];
        for (int i = 0; i < left.Count; i++)
            all[i] = left[i];
        for (int i = 0; i < right.Count; i++)
            all[left.Count + i] = right[i];
        return all;
    }

    /// <summary>把兩組物件接起來。原來的物件不會被合併成一塊。兩邊的寬高必須相同。</summary>
    /// <remarks>物件串接。</remarks>
    /// <example>
    /// <code>Vizion.concat_obj (Objects1, Objects2, ObjectsConcat)</code>
    /// </example>
    /// <param name="first">第一組物件。</param>
    /// <param name="second">第二組物件。</param>
    /// <returns>接在一起的物件。</returns>
    public static Region[] ConcatObj(IReadOnlyList<Region> first, IReadOnlyList<Region> second)
    {
        if (first == null || second == null)
            throw new ArgumentNullException(nameof(first));
        if (first.Count == 0)
            return Copy(second);
        if (second.Count == 0)
            return Copy(first);
        if (first[0].Width != second[0].Width || first[0].Height != second[0].Height)
            throw new ArgumentException("兩個區域的尺寸不同");
        PackObjects(first, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        PackObjects(second, out int[] addRows, out int[] addColumns, out int[] addLengths, out int[] addOffsets, out int[] addCounts);
        if (NativeCore.TryObjectsSplice(rows, columns, lengths, offsets, counts, first.Count, 0, addRows, addColumns, addLengths, addOffsets, addCounts, first[0].Width, first[0].Height, out Region[] native))
            return native;
        return Concat(first, second);
    }

    /// <summary>複製連續的幾個物件。索引從 1 開始。超出範圍會失敗。</summary>
    /// <remarks>複製物件。</remarks>
    /// <example>
    /// <code>Vizion.copy_obj (Objects, CopiedObjects, 1, 1)</code>
    /// </example>
    /// <param name="objects">物件集合。</param>
    /// <param name="index">從 1 開始。</param>
    /// <param name="number">要複製幾個。</param>
    /// <returns>複製出來的物件。</returns>
    public static Region[] CopyObj(IReadOnlyList<Region> objects, int index, int number)
    {
        if (objects == null)
            throw new ArgumentNullException(nameof(objects));
        if (index < 1 || number < 1)
            throw new ArgumentException("Index 從 1 開始，NumObj 至少要 1");
        if (index - 1 + number > objects.Count)
            throw new ArgumentOutOfRangeException(nameof(index), $"物件索引超出範圍 1..{objects.Count}");
        PackObjects(objects, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        if (NativeCore.TryObjectsCopy(rows, columns, lengths, offsets, counts, index - 1, number, objects[0].Width, objects[0].Height, out Region[] native))
            return native;
        var picked = new Region[number];
        for (int i = 0; i < number; i++)
            picked[i] = objects[index - 1 + i];
        return picked;
    }

    /// <summary>拿掉指定物件。索引從 1 開始，可以一次給多個。其餘物件的順序不變。</summary>
    /// <remarks>拿掉物件。</remarks>
    /// <example>
    /// <code>Vizion.remove_obj (Objects, ObjectsReduced, 2)</code>
    /// </example>
    /// <param name="objects">物件集合。</param>
    /// <param name="index">從 1 開始的索引。</param>
    /// <returns>拿掉之後的物件。</returns>
    public static Region[] RemoveObj(IReadOnlyList<Region> objects, double[] index)
    {
        if (objects == null || index == null)
            throw new ArgumentNullException(nameof(objects));
        if (index.Length == 0)
            throw new ArgumentException("Index 不能是空的");
        var drop = new List<int>();
        foreach (double item in index)
        {
            int pos = (int)Math.Round(item);
            if (pos < 1 || pos > objects.Count)
                throw new ArgumentOutOfRangeException(nameof(index), $"物件索引 {pos} 超出範圍 1..{objects.Count}");
            if (!drop.Contains(pos - 1))
                drop.Add(pos - 1);
        }
        PackObjects(objects, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        if (NativeCore.TryObjectsRemove(rows, columns, lengths, offsets, counts, drop.ToArray(), objects[0].Width, objects[0].Height, out Region[] native))
            return native;
        var kept = new List<Region>();
        for (int i = 0; i < objects.Count; i++)
            if (!drop.Contains(i))
                kept.Add(objects[i]);
        return kept.ToArray();
    }

    /// <summary>替換一個物件。索引從 1 開始。那個位置換成新的物件，後面的順序跟著往後。</summary>
    /// <remarks>替換物件。</remarks>
    /// <example>
    /// <code>Vizion.replace_obj (Objects, ObjectsReplace, ObjectsReplaced, 2)</code>
    /// </example>
    /// <param name="objects">物件集合。</param>
    /// <param name="incoming">換上去的物件。</param>
    /// <param name="index">從 1 開始。</param>
    /// <returns>替換後的物件。</returns>
    public static Region[] ReplaceObj(IReadOnlyList<Region> objects, IReadOnlyList<Region> incoming, int index)
    {
        if (objects == null || incoming == null)
            throw new ArgumentNullException(nameof(objects));
        if (index < 1 || index > objects.Count)
            throw new ArgumentOutOfRangeException(nameof(index), $"物件索引 {index} 超出範圍 1..{objects.Count}");
        return SpliceObj(objects, incoming, index - 1, 1);
    }

    /// <summary>在指定位置插入物件。索引從 1 開始。索引等於物件數加 1 時接在最後。</summary>
    /// <remarks>插入物件。</remarks>
    /// <example>
    /// <code>Vizion.insert_obj (Objects, ObjectsInsert, ObjectsExtended, 1)</code>
    /// </example>
    /// <param name="objects">物件集合。</param>
    /// <param name="incoming">要插入的物件。</param>
    /// <param name="index">從 1 開始，可以是物件數加 1。</param>
    /// <returns>插入後的物件。</returns>
    public static Region[] InsertObj(IReadOnlyList<Region> objects, IReadOnlyList<Region> incoming, int index)
    {
        if (objects == null || incoming == null)
            throw new ArgumentNullException(nameof(objects));
        if (index < 1 || index > objects.Count + 1)
            throw new ArgumentOutOfRangeException(nameof(index), $"物件索引 {index} 超出範圍 1..{objects.Count + 1}");
        return SpliceObj(objects, incoming, index - 1, 0);
    }

    static Region[] SpliceObj(IReadOnlyList<Region> objects, IReadOnlyList<Region> incoming, int start, int remove)
    {
        if (objects.Count > 0 && incoming.Count > 0 && (objects[0].Width != incoming[0].Width || objects[0].Height != incoming[0].Height))
            throw new ArgumentException("兩個區域的尺寸不同");
        int width = objects.Count > 0 ? objects[0].Width : incoming[0].Width;
        int height = objects.Count > 0 ? objects[0].Height : incoming[0].Height;
        PackObjects(objects.Count == 0 ? new[] { new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>()) } : objects, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        if (objects.Count == 0)
        {
            counts = Array.Empty<int>();
            offsets = Array.Empty<int>();
            rows = Array.Empty<int>();
            columns = Array.Empty<int>();
            lengths = Array.Empty<int>();
        }
        PackObjects(incoming.Count == 0 ? Array.Empty<Region>() : incoming, out int[] addRows, out int[] addColumns, out int[] addLengths, out int[] addOffsets, out int[] addCounts);
        if (incoming.Count == 0)
        {
            addCounts = Array.Empty<int>();
            addOffsets = Array.Empty<int>();
            addRows = Array.Empty<int>();
            addColumns = Array.Empty<int>();
            addLengths = Array.Empty<int>();
        }
        if (NativeCore.TryObjectsSplice(rows, columns, lengths, offsets, counts, start, remove, addRows, addColumns, addLengths, addOffsets, addCounts, width, height, out Region[] native))
            return native;
        var result = new List<Region>();
        for (int i = 0; i < start; i++)
            result.Add(objects[i]);
        result.AddRange(incoming);
        for (int i = start + remove; i < objects.Count; i++)
            result.Add(objects[i]);
        return result.ToArray();
    }

    static Region[] Copy(IReadOnlyList<Region> regions)
    {
        var copy = new Region[regions.Count];
        for (int i = 0; i < regions.Count; i++)
            copy[i] = regions[i];
        return copy;
    }

    public static Region Select(Region region, int index)
    {
        int count = region == null ? 0 : (region.Rows.Length == 0 ? 0 : 1);
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (index != 1 || count == 0)
            throw new IndexOutOfRangeException($"物件索引 {index} 超出範圍 1..{count}");
        return region;
    }

    public static Region Select(IReadOnlyList<Region> regions, int index)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (index < 1 || index > regions.Count)
            throw new IndexOutOfRangeException($"物件索引 {index} 超出範圍 1..{regions.Count}");
        return regions[index - 1];
    }

    public static Region[] Select(IReadOnlyList<Region> regions, int[] indexes)
    {
        if (regions == null || indexes == null)
            throw new ArgumentNullException(nameof(regions));
        var picked = new Region[indexes.Length];
        for (int i = 0; i < indexes.Length; i++)
            picked[i] = Select(regions, indexes[i]);
        return picked;
    }

    /// <summary>可用特徵和圖形視窗的勾選清單相同，包含 area、circularity、ra、rb、holes_num、euler_number 等。多個特徵時 Min/Max 也要是等長 tuple。</summary>
    /// <remarks>用形狀特徵篩選</remarks>
    /// <example>
    /// <code>Vizion.select_shape (Regions, SelectedRegions, 'area', 'and', 150, 99999)</code>
    /// </example>
    /// <param name="region">物件集合。還沒拆開時當成一個物件。</param>
    /// <param name="features">特徵名稱，例如 area。</param>
    /// <param name="operation">and 或 or。</param>
    /// <param name="minimum">下限，含。</param>
    /// <param name="maximum">上限，含。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectShape(Region region, string[] features, string operation, double[] minimum, double[] maximum) =>
        SelectShape(new[] { region }, features, operation, minimum, maximum);

    /// <summary>可用特徵和圖形視窗的勾選清單相同，包含 area、circularity、ra、rb、holes_num、euler_number 等。多個特徵時 Min/Max 也要是等長 tuple。</summary>
    /// <remarks>用形狀特徵篩選</remarks>
    /// <example>
    /// <code>Vizion.select_shape (Regions, SelectedRegions, 'area', 'and', 150, 99999)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="features">特徵名稱，例如 area。</param>
    /// <param name="operation">and 或 or。</param>
    /// <param name="minimum">下限，含。</param>
    /// <param name="maximum">上限，含。</param>
    /// <returns>符合條件的物件。</returns>
    public static Region[] SelectShape(IReadOnlyList<Region> regions, string[] features, string operation, double[] minimum, double[] maximum)
    {
        if (regions == null || features == null || minimum == null || maximum == null)
            throw new ArgumentNullException(nameof(regions));
        string mode = (operation ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (mode != "and" && mode != "or")
            throw new ArgumentException("Operation 只能是 and 或 or");
        if (features.Length == 0)
            throw new ArgumentException("Features 不能是空的");
        if (minimum.Length != features.Length || maximum.Length != features.Length)
            throw new ArgumentException("Min 和 Max 的長度要和特徵一樣");
        var kept = new List<Region>();
        for (int index = 0; index < regions.Count; index++)
        {
            bool match = mode == "and";
            for (int feature = 0; feature < features.Length; feature++)
            {
                double value = Feature(regions[index], features[feature]);
                bool inside = minimum[feature] <= value && value <= maximum[feature];
                if (mode == "and")
                    match &= inside;
                else
                    match |= inside;
            }
            if (match)
                kept.Add(regions[index]);
        }
        return kept.ToArray();
    }

    /// <summary>尺寸對齊最近一張影像時請傳影像；否則以座標推算畫布，或預設 480×640。</summary>
    /// <remarks>產生矩形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_rectangle1 (Rectangle, 40, 40, 200, 300)</code>
    /// </example>
    /// <param name="row1">上邊界，含。</param>
    /// <param name="column1">左邊界，含。</param>
    /// <param name="row2">下邊界，含。</param>
    /// <param name="column2">右邊界，含。</param>
    /// <returns>軸對齊矩形區域。</returns>
    public static Region Rectangle(int row1, int column1, int row2, int column2) =>
        RectangleCore(row1, column1, row2, column2, 0, 0);

    /// <summary>矩形座標會夾在影像範圍內。</summary>
    /// <remarks>產生矩形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_rectangle1 (Rectangle, 40, 40, 200, 300)</code>
    /// </example>
    /// <param name="image">對齊尺寸的影像。</param>
    /// <param name="row1">上邊界，含。</param>
    /// <param name="column1">左邊界，含。</param>
    /// <param name="row2">下邊界，含。</param>
    /// <param name="column2">右邊界，含。</param>
    /// <returns>軸對齊矩形區域。</returns>
    public static Region Rectangle(ImageBuffer image, int row1, int column1, int row2, int column2)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        return RectangleCore(row1, column1, row2, column2, image.Width, image.Height);
    }

    /// <summary>尺寸對齊最近一張影像時請傳影像；否則預設 480×640 畫布。</summary>
    /// <remarks>產生圓形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_circle (Circle, 120, 160, 40)</code>
    /// </example>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。</param>
    /// <returns>實心圓區域。</returns>
    public static Region Circle(int row, int column, int radius) =>
        CircleCore(row, column, radius, 0, 0);

    /// <summary>圓會夾在影像範圍內。</summary>
    /// <remarks>產生圓形區域</remarks>
    /// <example>
    /// <code>Vizion.gen_circle (Circle, 120, 160, 40)</code>
    /// </example>
    /// <param name="image">對齊尺寸的影像。</param>
    /// <param name="row">圓心列。</param>
    /// <param name="column">圓心行。</param>
    /// <param name="radius">半徑。</param>
    /// <returns>實心圓區域。</returns>
    public static Region Circle(ImageBuffer image, int row, int column, int radius)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        return CircleCore(row, column, radius, image.Width, image.Height);
    }

    /// <summary>每個物件一組座標，四個輸出都是 tuple。</summary>
    /// <remarks>最小軸對齊外接矩形</remarks>
    /// <example>
    /// <code>Vizion.smallest_rectangle1 (Regions, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <returns>軸對齊外接矩形。空區域沒有結果。</returns>
    public static AxisRectangle[] Bounds(Region region) =>
        region.Rows.Length == 0 ? Array.Empty<AxisRectangle>() : new[] { BoundsOf(region) };

    /// <summary>每個物件一組座標，四個輸出都是 tuple。</summary>
    /// <remarks>最小軸對齊外接矩形</remarks>
    /// <example>
    /// <code>Vizion.smallest_rectangle1 (Regions, Row1, Column1, Row2, Column2)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <returns>每個物件的軸對齊外接矩形。</returns>
    public static AxisRectangle[] Bounds(IReadOnlyList<Region> regions)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var found = new List<AxisRectangle>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (regions[i].Rows.Length == 0)
                continue;
            found.Add(BoundsOf(regions[i]));
        }
        return found.ToArray();
    }

    public static int[] GrayAt(ImageBuffer image, int row, int column) => GrayAt(image, new[] { row }, new[] { column });

    public static int[] GrayAt(ImageBuffer image, int[] rows, int[] columns)
    {
        if (image == null || rows == null || columns == null)
            throw new ArgumentNullException(nameof(image));
        if (rows.Length != columns.Length || rows.Length == 0)
            throw new ArgumentException("Row 和 Column 的長度要相同，而且不能是空的");
        for (int i = 0; i < rows.Length; i++)
        {
            if (rows[i] < 0 || columns[i] < 0 || rows[i] >= image.Height || columns[i] >= image.Width)
                throw new ArgumentOutOfRangeException(nameof(rows), "座標超出影像");
        }
        if (image.Channels != 3)
        {
            var values = new int[rows.Length];
            for (int i = 0; i < rows.Length; i++)
                values[i] = image.Pixels[(rows[i] * image.Width + columns[i]) * image.Channels];
            return values;
        }
        var color = new int[rows.Length * 3];
        for (int i = 0; i < rows.Length; i++)
        {
            int pixel = (rows[i] * image.Width + columns[i]) * 3;
            color[i * 3] = image.Pixels[pixel + 2];
            color[i * 3 + 1] = image.Pixels[pixel + 1];
            color[i * 3 + 2] = image.Pixels[pixel];
        }
        return color;
    }

    public static int Contains(Region region, int row, int column) => Hit(region, row, column);

    public static int Contains(IReadOnlyList<Region> regions, int row, int column)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        for (int i = 0; i < regions.Count; i++)
        {
            if (Hit(regions[i], row, column) == 1)
                return 1;
        }
        return 0;
    }

    /// <summary>每個物件的平均亮度與標準差。</summary>
    /// <remarks>區域灰階統計</remarks>
    /// <example>
    /// <code>Vizion.intensity (Regions, Image, Mean, Deviation)</code>
    /// </example>
    /// <param name="region">一個物件。</param>
    /// <param name="image">用來量灰階的影像。</param>
    /// <returns>平均灰階與標準差。</returns>
    public static Intensity[] IntensityOf(Region region, ImageBuffer image) => IntensityOf(new[] { region }, image);

    /// <summary>每個物件的平均亮度與標準差。</summary>
    /// <remarks>區域灰階統計</remarks>
    /// <example>
    /// <code>Vizion.intensity (Regions, Image, Mean, Deviation)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">用來量灰階的影像。</param>
    /// <returns>每個物件的平均灰階與標準差。</returns>
    public static Intensity[] IntensityOf(IReadOnlyList<Region> regions, ImageBuffer image)
    {
        if (regions == null || image == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count > 0 && (regions[0].Width != image.Width || regions[0].Height != image.Height))
            throw new ArgumentException("影像和區域的尺寸不同");
        byte[] gray = image.GrayBytes();
        var found = new Intensity[regions.Count];
        for (int index = 0; index < regions.Count; index++)
        {
            var region = regions[index];
            if (NativeCore.TryIntensity(gray, image.Width, region.Rows, region.Columns, region.Lengths, out double nativeMean, out double nativeDeviation))
            {
                found[index] = new Intensity(nativeMean, nativeDeviation);
                continue;
            }
            long count = 0;
            double sum = 0;
            for (int i = 0; i < region.Rows.Length; i++)
            {
                int offset = region.Rows[i] * image.Width + region.Columns[i];
                for (int column = 0; column < region.Lengths[i]; column++)
                {
                    sum += gray[offset + column];
                    count++;
                }
            }
            if (count == 0)
            {
                found[index] = new Intensity(0, 0);
                continue;
            }
            double mean = sum / count;
            double square = 0;
            for (int i = 0; i < region.Rows.Length; i++)
            {
                int offset = region.Rows[i] * image.Width + region.Columns[i];
                for (int column = 0; column < region.Lengths[i]; column++)
                {
                    double delta = gray[offset + column] - mean;
                    square += delta * delta;
                }
            }
            found[index] = new Intensity(mean, Math.Sqrt(square / count));
        }
        return found;
    }

    /// <summary>填上區域內部的洞。結果是單一區域，要再拆開請呼叫 connection。</summary>
    /// <remarks>填滿孔洞</remarks>
    /// <example>
    /// <code>Vizion.fill_up (Region, RegionFillUp)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <returns>補滿孔洞後的單一區域。</returns>
    public static Region FillUp(Region region) => Fill(region);

    /// <summary>填上區域內部的洞。結果是單一區域，要再拆開請呼叫 connection。</summary>
    /// <remarks>填滿孔洞</remarks>
    /// <example>
    /// <code>Vizion.fill_up (Region, RegionFillUp)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再補洞。</param>
    /// <returns>補滿孔洞後的單一區域。</returns>
    public static Region FillUp(IReadOnlyList<Region> regions) => Fill(Union(regions));

    /// <summary>在同一張畫布上，把有像素和沒像素的地方對調。</summary>
    /// <remarks>區域補集</remarks>
    /// <example>
    /// <code>Vizion.complement (Region, RegionComplement)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <returns>補集區域。</returns>
    public static Region Complement(Region region) => Invert(region);

    public static Region Complement(IReadOnlyList<Region> regions) => Invert(Union(regions));

    /// <summary>實心矩形蓋到的像素都留下。偶數寬高會加 1，讓中心對齊像素。運算在行程上做。</summary>
    /// <remarks>矩形膨脹。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.dilation_rectangle1 (Region, RegionDilation, 5, 5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>膨脹後的單一區域。</returns>
    public static Region DilateRectangle(Region region, int width, int height) =>
        Morphology(new[] { region }, width, height, "dilate");

    /// <summary>實心矩形蓋到的像素都留下。偶數寬高會加 1，讓中心對齊像素。運算在行程上做。</summary>
    /// <remarks>矩形膨脹。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.dilation_rectangle1 (Region, RegionDilation, 5, 5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再膨脹。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>膨脹後的單一區域。</returns>
    public static Region DilateRectangle(IReadOnlyList<Region> regions, int width, int height) =>
        Morphology(regions, width, height, "dilate");

    /// <summary>實心矩形完全落在區域裡才留下。偶數寬高會加 1，讓中心對齊像素。運算在行程上做。</summary>
    /// <remarks>矩形侵蝕。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.erosion_rectangle1 (Region, RegionErosion, 5, 5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>侵蝕後的單一區域。</returns>
    public static Region ErodeRectangle(Region region, int width, int height) =>
        Morphology(new[] { region }, width, height, "erode");

    /// <summary>實心矩形完全落在區域裡才留下。偶數寬高會加 1，讓中心對齊像素。運算在行程上做。</summary>
    /// <remarks>矩形侵蝕。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.erosion_rectangle1 (Region, RegionErosion, 5, 5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再侵蝕。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>侵蝕後的單一區域。</returns>
    public static Region ErodeRectangle(IReadOnlyList<Region> regions, int width, int height) =>
        Morphology(regions, width, height, "erode");

    /// <summary>先用實心矩形侵蝕再膨脹。比矩形小的突出會去掉。偶數寬高會加 1。</summary>
    /// <remarks>矩形開運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.opening_rectangle1 (Region, RegionOpening, 5, 5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>開運算後的單一區域。</returns>
    public static Region OpenRectangle(Region region, int width, int height) =>
        DilateRectangle(ErodeRectangle(region, width, height), width, height);

    /// <summary>先用實心矩形侵蝕再膨脹。比矩形小的突出會去掉。偶數寬高會加 1。</summary>
    /// <remarks>矩形開運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.opening_rectangle1 (Region, RegionOpening, 5, 5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再開運算。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>開運算後的單一區域。</returns>
    public static Region OpenRectangle(IReadOnlyList<Region> regions, int width, int height) =>
        DilateRectangle(ErodeRectangle(regions, width, height), width, height);

    /// <summary>先用實心矩形膨脹再侵蝕。比矩形小的缺口會補上。偶數寬高會加 1。</summary>
    /// <remarks>矩形閉運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.closing_rectangle1 (Region, RegionClosing, 5, 5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>閉運算後的單一區域。</returns>
    public static Region CloseRectangle(Region region, int width, int height) =>
        ErodeRectangle(DilateRectangle(region, width, height), width, height);

    /// <summary>先用實心矩形膨脹再侵蝕。比矩形小的缺口會補上。偶數寬高會加 1。</summary>
    /// <remarks>矩形閉運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.closing_rectangle1 (Region, RegionClosing, 5, 5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再閉運算。</param>
    /// <param name="width">矩形寬。</param>
    /// <param name="height">矩形高。</param>
    /// <returns>閉運算後的單一區域。</returns>
    public static Region CloseRectangle(IReadOnlyList<Region> regions, int width, int height) =>
        ErodeRectangle(DilateRectangle(regions, width, height), width, height);

    /// <summary>實心圓蓋到的像素都留下。半徑乘 2 後偶數捨入，再補成奇數邊長。運算在行程上做。</summary>
    /// <remarks>圓形膨脹。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.dilation_circle (Region, RegionDilation, 2.5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>膨脹後的單一區域。</returns>
    public static Region DilateCircle(Region region, double radius) => Circle(new[] { region }, radius, "dilate");

    /// <summary>實心圓蓋到的像素都留下。半徑乘 2 後偶數捨入，再補成奇數邊長。運算在行程上做。</summary>
    /// <remarks>圓形膨脹。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.dilation_circle (Region, RegionDilation, 2.5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再膨脹。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>膨脹後的單一區域。</returns>
    public static Region DilateCircle(IReadOnlyList<Region> regions, double radius) => Circle(regions, radius, "dilate");

    /// <summary>實心圓完全落在區域裡才留下。半徑乘 2 後偶數捨入，再補成奇數邊長。運算在行程上做。</summary>
    /// <remarks>圓形侵蝕。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.erosion_circle (Region, RegionErosion, 2.5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>侵蝕後的單一區域。</returns>
    public static Region ErodeCircle(Region region, double radius) => Circle(new[] { region }, radius, "erode");

    /// <summary>實心圓完全落在區域裡才留下。半徑乘 2 後偶數捨入，再補成奇數邊長。運算在行程上做。</summary>
    /// <remarks>圓形侵蝕。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.erosion_circle (Region, RegionErosion, 2.5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再侵蝕。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>侵蝕後的單一區域。</returns>
    public static Region ErodeCircle(IReadOnlyList<Region> regions, double radius) => Circle(regions, radius, "erode");

    /// <summary>先用實心圓侵蝕再膨脹。比圓小的突出會去掉。半徑乘 2 後偶數捨入，再補成奇數邊長。</summary>
    /// <remarks>圓形開運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.opening_circle (Region, RegionOpening, 3.5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>開運算後的單一區域。</returns>
    public static Region OpenCircle(Region region, double radius) =>
        DilateCircle(ErodeCircle(region, radius), radius);

    /// <summary>先用實心圓侵蝕再膨脹。比圓小的突出會去掉。半徑乘 2 後偶數捨入，再補成奇數邊長。</summary>
    /// <remarks>圓形開運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.opening_circle (Region, RegionOpening, 3.5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再開運算。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>開運算後的單一區域。</returns>
    public static Region OpenCircle(IReadOnlyList<Region> regions, double radius) =>
        DilateCircle(ErodeCircle(regions, radius), radius);

    /// <summary>先用實心圓膨脹再侵蝕。比圓小的缺口會補上。半徑乘 2 後偶數捨入，再補成奇數邊長。</summary>
    /// <remarks>圓形閉運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.closing_circle (Region, RegionClosing, 3.5)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>閉運算後的單一區域。</returns>
    public static Region CloseCircle(Region region, double radius) =>
        ErodeCircle(DilateCircle(region, radius), radius);

    /// <summary>先用實心圓膨脹再侵蝕。比圓小的缺口會補上。半徑乘 2 後偶數捨入，再補成奇數邊長。</summary>
    /// <remarks>圓形閉運算。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.closing_circle (Region, RegionClosing, 3.5)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再閉運算。</param>
    /// <param name="radius">圓形結構元素半徑。</param>
    /// <returns>閉運算後的單一區域。</returns>
    public static Region CloseCircle(IReadOnlyList<Region> regions, double radius) =>
        ErodeCircle(DilateCircle(regions, radius), radius);

    /// <summary>視窗裡的前景像素達到 Rank 就留下。偶數寬高不補成奇數，原點在 k/2，圖外當 0。Rank 為 1 時和同樣奇數寬高的矩形膨脹相同，Rank 等於寬乘高時和矩形侵蝕相同。</summary>
    /// <remarks>區域的排序濾波。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.rank_region (Region, RegionRank, 3, 3, 1)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="width">視窗寬。</param>
    /// <param name="height">視窗高。</param>
    /// <param name="rank">視窗裡至少要幾個前景像素。</param>
    /// <returns>排序濾波後的單一區域。</returns>
    public static Region RankRegion(Region region, int width, int height, int rank) =>
        RankOf(new[] { region }, width, height, rank);

    /// <summary>視窗裡的前景像素達到 Rank 就留下。偶數寬高不補成奇數，原點在 k/2，圖外當 0。Rank 為 1 時和同樣奇數寬高的矩形膨脹相同，Rank 等於寬乘高時和矩形侵蝕相同。</summary>
    /// <remarks>區域的排序濾波。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.rank_region (Region, RegionRank, 3, 3, 1)</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再做排序濾波。</param>
    /// <param name="width">視窗寬。</param>
    /// <param name="height">視窗高。</param>
    /// <param name="rank">視窗裡至少要幾個前景像素。</param>
    /// <returns>排序濾波後的單一區域。</returns>
    public static Region RankRegion(IReadOnlyList<Region> regions, int width, int height, int rank) =>
        RankOf(regions, width, height, rank);

    /// <summary>inner 是原區域減去 3×3 侵蝕，outer 是 3×3 膨脹再減去原區域。</summary>
    /// <remarks>區域邊界。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.boundary (Region, RegionBorder, 'inner')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="kind">inner 或 outer。</param>
    /// <returns>邊界區域。</returns>
    public static Region Boundary(Region region, string kind) => BoundaryOf(new[] { region }, kind);

    /// <summary>inner 是原區域減去 3×3 侵蝕，outer 是 3×3 膨脹再減去原區域。</summary>
    /// <remarks>區域邊界。作用在區域聯集上，結果是單一區域。</remarks>
    /// <example>
    /// <code>Vizion.boundary (Region, RegionBorder, 'inner')</code>
    /// </example>
    /// <param name="regions">物件集合。先合併再取邊界。</param>
    /// <param name="kind">inner 或 outer。</param>
    /// <returns>邊界區域。</returns>
    public static Region Boundary(IReadOnlyList<Region> regions, string kind) => BoundaryOf(regions, kind);

    static Region[] MergeWithin(Region[] objects, double distance)
    {
        int count = objects.Length;
        var boxes = new AxisRectangle[count];
        for (int i = 0; i < count; i++)
            boxes[i] = BoundsOf(objects[i]);
        var parent = new int[count];
        for (int i = 0; i < count; i++)
            parent[i] = i;
        int Find(int index)
        {
            while (parent[index] != index)
            {
                parent[index] = parent[parent[index]];
                index = parent[index];
            }
            return index;
        }
        void Union(int left, int right)
        {
            int rootLeft = Find(left);
            int rootRight = Find(right);
            if (rootLeft == rootRight)
                return;
            if (rootLeft < rootRight)
                parent[rootRight] = rootLeft;
            else
                parent[rootLeft] = rootRight;
        }
        var maps = new float[count][];
        for (int left = 0; left < count; left++)
        {
            for (int right = left + 1; right < count; right++)
            {
                if (Find(left) == Find(right))
                    continue;
                if (!BoxesWithin(boxes[left], boxes[right], distance))
                    continue;
                if (maps[left] == null)
                    maps[left] = Chamfer(objects[left]);
                if (Nearest(maps[left], objects[right]) <= distance + 1e-3)
                    Union(left, right);
            }
        }
        var groups = new Dictionary<int, List<int>>();
        for (int index = 0; index < count; index++)
        {
            int root = Find(index);
            if (!groups.TryGetValue(root, out var list))
            {
                list = new List<int>();
                groups.Add(root, list);
            }
            list.Add(index);
        }
        var keys = new List<int>(groups.Keys);
        keys.Sort();
        var merged = new Region[keys.Count];
        for (int index = 0; index < keys.Count; index++)
        {
            var runs = new List<Run>();
            foreach (int member in groups[keys[index]])
                Append(runs, objects[member]);
            merged[index] = FromRuns(objects[0].Width, objects[0].Height, runs);
        }
        return merged;
    }

    static bool BoxesWithin(AxisRectangle left, AxisRectangle right, double distance)
    {
        double gapColumn = 0;
        if (left.Column2 < right.Column1)
            gapColumn = right.Column1 - left.Column2;
        else if (right.Column2 < left.Column1)
            gapColumn = left.Column1 - right.Column2;
        double gapRow = 0;
        if (left.Row2 < right.Row1)
            gapRow = right.Row1 - left.Row2;
        else if (right.Row2 < left.Row1)
            gapRow = left.Row1 - right.Row2;
        return Math.Sqrt(gapColumn * gapColumn + gapRow * gapRow) <= distance;
    }

    static float Nearest(float[] distance, Region region)
    {
        float best = float.MaxValue;
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * region.Width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
            {
                float value = distance[offset + column];
                if (value < best)
                    best = value;
            }
        }
        return best;
    }

    /// <summary>和 cv2.distanceTransform(..., DIST_L2, 5) 相同的 5×5 權重。</summary>
    static float[] Chamfer(Region region)
    {
        int width = region.Width;
        int height = region.Height;
        float orthogonal = 1f;
        float diagonal = 1.4f;
        float knight = 2.1969f;
        float far = 1e6f;
        var distance = new float[width * height];
        for (int i = 0; i < distance.Length; i++)
            distance[i] = far;
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
                distance[offset + column] = 0f;
        }
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
                distance[row * width + column] = Relax(distance, width, height, row, column, orthogonal, diagonal, knight, forward: true);
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
                distance[row * width + column] = Relax(distance, width, height, row, column, orthogonal, diagonal, knight, forward: false);
        }
        return distance;
    }

    static float Relax(float[] distance, int width, int height, int row, int column, float orthogonal, float diagonal, float knight, bool forward)
    {
        float value = distance[row * width + column];
        int direction = forward ? -1 : 1;
        value = Take(distance, width, height, row, column + direction, value, orthogonal);
        value = Take(distance, width, height, row, column + 2 * direction, value, orthogonal + orthogonal);
        value = Take(distance, width, height, row + direction, column, value, orthogonal);
        value = Take(distance, width, height, row + direction, column - 1, value, diagonal);
        value = Take(distance, width, height, row + direction, column + 1, value, diagonal);
        value = Take(distance, width, height, row + direction, column - 2, value, knight);
        value = Take(distance, width, height, row + direction, column + 2, value, knight);
        value = Take(distance, width, height, row + 2 * direction, column - 1, value, knight);
        value = Take(distance, width, height, row + 2 * direction, column + 1, value, knight);
        return value;
    }

    static float Take(float[] distance, int width, int height, int row, int column, float value, float step)
    {
        if ((uint)row >= (uint)height || (uint)column >= (uint)width)
            return value;
        float candidate = distance[row * width + column] + step;
        return candidate < value ? candidate : value;
    }

    enum CombineKind { Union, Intersection, Difference }

    static Region Combine(Region left, Region right, CombineKind kind)
    {
        if (left == null || right == null)
            throw new ArgumentNullException(nameof(left));
        if (left.Width != right.Width || left.Height != right.Height)
            throw new ArgumentException("兩個區域的尺寸不同");
        int mode = kind switch
        {
            CombineKind.Intersection => 0,
            CombineKind.Union => 1,
            _ => 2,
        };
        if (NativeCore.TryRegionCombine(left, right, mode, out Region combined))
            return combined;
        var leftRows = Intervals(left);
        var rightRows = Intervals(right);
        var runs = new List<Run>();
        var keys = new SortedSet<int>(leftRows.Keys);
        foreach (int key in rightRows.Keys)
            keys.Add(key);
        foreach (int row in keys)
        {
            leftRows.TryGetValue(row, out var leftRuns);
            rightRows.TryGetValue(row, out var rightRuns);
            leftRuns ??= new List<(int, int)>();
            rightRuns ??= new List<(int, int)>();
            IEnumerable<(int Start, int End)> produced = kind switch
            {
                CombineKind.Union => MergeIntervals(leftRuns, rightRuns),
                CombineKind.Intersection => IntersectIntervals(leftRuns, rightRuns),
                _ => SubtractIntervals(leftRuns, rightRuns),
            };
            foreach (var interval in produced)
                runs.Add(new Run(row, interval.Start, interval.End));
        }
        return FromRuns(left.Width, left.Height, runs);
    }

    static Dictionary<int, List<(int Start, int End)>> Intervals(Region region)
    {
        var rows = new Dictionary<int, List<(int Start, int End)>>();
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            if (!rows.TryGetValue(row, out var list))
            {
                list = new List<(int, int)>();
                rows.Add(row, list);
            }
            list.Add((region.Columns[i], region.Columns[i] + region.Lengths[i] - 1));
        }
        foreach (var list in rows.Values)
            list.Sort((left, right) => left.Start.CompareTo(right.Start));
        return rows;
    }

    static List<(int Start, int End)> MergeIntervals(List<(int Start, int End)> left, List<(int Start, int End)> right)
    {
        var all = new List<(int Start, int End)>(left.Count + right.Count);
        all.AddRange(left);
        all.AddRange(right);
        all.Sort((a, b) => a.Start.CompareTo(b.Start));
        var merged = new List<(int Start, int End)>();
        foreach (var interval in all)
        {
            if (merged.Count == 0 || interval.Start > merged[merged.Count - 1].End + 1)
                merged.Add(interval);
            else
            {
                var last = merged[merged.Count - 1];
                merged[merged.Count - 1] = (last.Start, Math.Max(last.End, interval.End));
            }
        }
        return merged;
    }

    static List<(int Start, int End)> IntersectIntervals(List<(int Start, int End)> left, List<(int Start, int End)> right)
    {
        var found = new List<(int Start, int End)>();
        int index = 0;
        foreach (var interval in left)
        {
            while (index < right.Count && right[index].End < interval.Start)
                index++;
            int probe = index;
            while (probe < right.Count && right[probe].Start <= interval.End)
            {
                int start = Math.Max(interval.Start, right[probe].Start);
                int end = Math.Min(interval.End, right[probe].End);
                if (start <= end)
                    found.Add((start, end));
                probe++;
            }
        }
        return found;
    }

    static List<(int Start, int End)> SubtractIntervals(List<(int Start, int End)> left, List<(int Start, int End)> right)
    {
        var found = new List<(int Start, int End)>();
        foreach (var interval in left)
        {
            int cursor = interval.Start;
            foreach (var cut in right)
            {
                if (cut.End < cursor)
                    continue;
                if (cut.Start > interval.End)
                    break;
                if (cut.Start > cursor)
                    found.Add((cursor, Math.Min(interval.End, cut.Start - 1)));
                cursor = Math.Max(cursor, cut.End + 1);
                if (cursor > interval.End)
                    break;
            }
            if (cursor <= interval.End)
                found.Add((cursor, interval.End));
        }
        return found;
    }

    static Region Fill(Region region)
    {
        int width = region.Width;
        int height = region.Height;
        var foreground = new byte[width * height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
                foreground[offset + column] = 1;
        }
        var outside = new byte[width * height];
        var stack = new Stack<int>();
        void Push(int row, int column)
        {
            if ((uint)row >= (uint)height || (uint)column >= (uint)width)
                return;
            int index = row * width + column;
            if (outside[index] != 0 || foreground[index] != 0)
                return;
            outside[index] = 1;
            stack.Push(index);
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
        while (stack.Count > 0)
        {
            int index = stack.Pop();
            int row = index / width;
            int column = index - row * width;
            Push(row - 1, column);
            Push(row + 1, column);
            Push(row, column - 1);
            Push(row, column + 1);
        }
        var runs = new List<Run>();
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                int index = row * width + column;
                if (foreground[index] == 0 && outside[index] != 0)
                {
                    column++;
                    continue;
                }
                int start = column;
                column++;
                while (column < width)
                {
                    int next = row * width + column;
                    if (foreground[next] == 0 && outside[next] != 0)
                        break;
                    column++;
                }
                runs.Add(new Run(row, start, column - 1));
            }
        }
        return FromRuns(width, height, runs);
    }

    static Region Invert(Region region)
    {
        if (NativeCore.TryRegionComplement(region, out Region native))
            return native;
        var runs = new List<Run>();
        var rows = Intervals(region);
        for (int row = 0; row < region.Height; row++)
        {
            rows.TryGetValue(row, out var foreground);
            int cursor = 0;
            if (foreground != null)
            {
                foreach (var interval in foreground)
                {
                    if (interval.Start > cursor)
                        runs.Add(new Run(row, cursor, interval.Start - 1));
                    cursor = interval.End + 1;
                }
            }
            if (cursor < region.Width)
                runs.Add(new Run(row, cursor, region.Width - 1));
        }
        return FromRuns(region.Width, region.Height, runs);
    }

    static bool TryNativeRuns(List<Run> source, int width, int height, int kernelWidth, int kernelHeight, bool dilate, out Region region)
    {
        int count = source.Count;
        var rows = new int[count];
        var columns = new int[count];
        var lengths = new int[count];
        for (int index = 0; index < count; index++)
        {
            rows[index] = source[index].Row;
            columns[index] = source[index].Start;
            lengths[index] = source[index].End - source[index].Start + 1;
        }
        return NativeCore.TryRegionRect(rows, columns, lengths, width, height, kernelWidth, kernelHeight, dilate, out region);
    }

    static bool TryNativeDisk(List<Run> source, int width, int height, double radius, bool dilate, out Region region)
    {
        int count = source.Count;
        var rows = new int[count];
        var columns = new int[count];
        var lengths = new int[count];
        for (int index = 0; index < count; index++)
        {
            rows[index] = source[index].Row;
            columns[index] = source[index].Start;
            lengths[index] = source[index].End - source[index].Start + 1;
        }
        return NativeCore.TryRegionDisk(rows, columns, lengths, width, height, radius, dilate, out region);
    }

    static Region Morphology(IReadOnlyList<Region> regions, int width, int height, string mode)
    {
        if (regions == null || regions.Count == 0)
            throw new ArgumentException("沒有區域");
        int wide = OddSize(width, "Width");
        int high = OddSize(height, "Height");
        int radiusColumn = wide / 2;
        int radiusRow = high / 2;
        var source = RunsOf(Union(regions));
        if (TryNativeRuns(source, regions[0].Width, regions[0].Height, wide, high, mode == "dilate", out Region nativeRect))
            return nativeRect;
        List<Run> result = mode switch
        {
            "dilate" => Dilate(source, regions[0].Width, regions[0].Height, radiusColumn, radiusRow),
            "erode" => Erode(source, regions[0].Width, regions[0].Height, radiusColumn, radiusRow),
            _ => throw new ArgumentException(mode),
        };
        return FromRuns(regions[0].Width, regions[0].Height, result);
    }

    static Region Circle(IReadOnlyList<Region> regions, double radius, string mode)
    {
        if (regions == null || regions.Count == 0)
            throw new ArgumentException("沒有區域");
        if (radius < 0)
            throw new ArgumentOutOfRangeException(nameof(radius), "半徑不能是負的");
        var offsets = DiskOffsets(radius);
        int width = regions[0].Width;
        int height = regions[0].Height;
        var source = RunsOf(regions.Count == 1 ? regions[0] : Union(regions));
        if (TryNativeDisk(source, width, height, radius, mode == "dilate", out Region nativeDisk))
            return nativeDisk;
        List<Run> result = mode switch
        {
            "dilate" => DilateOffsets(source, offsets, width, height),
            "erode" => ErodeOffsets(source, offsets, width, height),
            _ => throw new ArgumentException(mode),
        };
        return FromRuns(width, height, result);
    }

    static Region RankOf(IReadOnlyList<Region> regions, int width, int height, int rank)
    {
        if (regions == null || regions.Count == 0)
            throw new ArgumentException("沒有區域");
        if (width < 1 || height < 1)
            throw new ArgumentException("Width 和 Height 至少要 1");
        if (rank < 1 || rank > width * height)
            throw new ArgumentException("Rank 要在 1 到 Width 乘 Height");
        Region source = regions.Count == 1 ? regions[0] : Union(regions);
        var runs = RunsOf(source);
        int count = runs.Count;
        var rows = new int[count];
        var columns = new int[count];
        var lengths = new int[count];
        for (int index = 0; index < count; index++)
        {
            rows[index] = runs[index].Row;
            columns[index] = runs[index].Start;
            lengths[index] = runs[index].End - runs[index].Start + 1;
        }
        if (NativeCore.TryRegionRank(rows, columns, lengths, source.Width, source.Height, width, height, rank, out Region native))
            return native;
        return RankManaged(source, width, height, rank);
    }

    static Region RankManaged(Region source, int maskWidth, int maskHeight, int rank)
    {
        int width = source.Width;
        int height = source.Height;
        var mask = new byte[width * height];
        for (int i = 0; i < source.Rows.Length; i++)
        {
            int offset = source.Rows[i] * width + source.Columns[i];
            for (int column = 0; column < source.Lengths[i]; column++)
                mask[offset + column] = 1;
        }
        int anchorX = maskWidth / 2;
        int anchorY = maskHeight / 2;
        var output = new byte[mask.Length];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                int sum = 0;
                for (int dy = 0; dy < maskHeight; dy++)
                {
                    int yy = row + dy - anchorY;
                    if ((uint)yy >= (uint)height)
                        continue;
                    for (int dx = 0; dx < maskWidth; dx++)
                    {
                        int xx = column + dx - anchorX;
                        if ((uint)xx < (uint)width)
                            sum += mask[yy * width + xx];
                    }
                }
                output[row * width + column] = sum >= rank ? (byte)255 : (byte)0;
            }
        }
        return Threshold(ImageBuffer.Gray(width, height, output), 255, 255);
    }

    static Region BoundaryOf(IReadOnlyList<Region> regions, string kind)
    {
        if (regions == null || regions.Count == 0)
            throw new ArgumentException("沒有區域");
        string mode = (kind ?? "").Trim().Trim('\'').ToLowerInvariant();
        Region source = regions.Count == 1 ? regions[0] : Union(regions);
        if (mode is not ("inner" or "outer"))
            throw new ArgumentException("BoundaryType 只能是 inner 或 outer");
        var runs = RunsOf(source);
        int count = runs.Count;
        var rows = new int[count];
        var columns = new int[count];
        var lengths = new int[count];
        for (int index = 0; index < count; index++)
        {
            rows[index] = runs[index].Row;
            columns[index] = runs[index].Start;
            lengths[index] = runs[index].End - runs[index].Start + 1;
        }
        if (NativeCore.TryRegionBoundary(rows, columns, lengths, source.Width, source.Height, mode == "outer", out Region native))
            return native;
        if (mode == "inner")
            return Difference(source, ErodeRectangle(source, 3, 3));
        return Difference(DilateRectangle(source, 3, 3), source);
    }

    static List<(int Dy, int Dx)> DiskOffsets(double radius)
    {
        int size = (int)Math.Round(radius * 2.0, MidpointRounding.ToEven);
        if (size < 1)
            size = 1;
        if (size % 2 == 0)
            size += 1;
        int center = size / 2;
        double inverse = center == 0 ? 0 : 1.0 / (center * center);
        var offsets = new List<(int, int)>();
        for (int row = 0; row < size; row++)
        {
            double dy = row - center;
            if (Math.Abs(dy) > center)
                continue;
            int reach = center == 0 ? 0 : (int)Math.Round(center * Math.Sqrt(Math.Max(0, 1.0 - dy * dy * inverse)), MidpointRounding.ToEven);
            int start = Math.Max(center - reach, 0);
            int end = Math.Min(center + reach + 1, size);
            for (int column = start; column < end; column++)
                offsets.Add((row - center, column - center));
        }
        return offsets;
    }

    static List<Run> ShiftRuns(List<Run> runs, int dy, int dx, int width, int height)
    {
        var shifted = new List<Run>();
        foreach (var run in runs)
        {
            int row = run.Row + dy;
            if ((uint)row >= (uint)height)
                continue;
            int start = Math.Max(0, run.Start + dx);
            int end = Math.Min(width - 1, run.End + dx);
            if (start <= end)
                shifted.Add(new Run(row, start, end));
        }
        return shifted;
    }

    static List<Run> DilateOffsets(List<Run> runs, List<(int Dy, int Dx)> offsets, int width, int height)
    {
        var expanded = new List<Run>();
        foreach (var offset in offsets)
            expanded.AddRange(ShiftRuns(runs, offset.Dy, offset.Dx, width, height));
        return expanded;
    }

    static List<Run> ErodeOffsets(List<Run> runs, List<(int Dy, int Dx)> offsets, int width, int height)
    {
        if (offsets.Count == 0 || runs.Count == 0)
            return new List<Run>();
        Region current = FromRuns(width, height, ShiftRuns(runs, -offsets[0].Dy, -offsets[0].Dx, width, height));
        for (int index = 1; index < offsets.Count; index++)
        {
            var shifted = FromRuns(width, height, ShiftRuns(runs, -offsets[index].Dy, -offsets[index].Dx, width, height));
            current = Intersection(current, shifted);
        }
        return RunsOf(current);
    }

    static int OddSize(int size, string name)
    {
        if (size < 1)
            throw new ArgumentOutOfRangeException(name, "矩形寬高至少要 1");
        return size % 2 == 0 ? size + 1 : size;
    }

    static List<Run> Dilate(List<Run> runs, int width, int height, int radiusColumn, int radiusRow)
    {
        var expanded = new List<Run>();
        foreach (var run in runs)
        {
            int start = Math.Max(0, run.Start - radiusColumn);
            int end = Math.Min(width - 1, run.End + radiusColumn);
            if (start > end)
                continue;
            int row1 = Math.Max(0, run.Row - radiusRow);
            int row2 = Math.Min(height - 1, run.Row + radiusRow);
            for (int row = row1; row <= row2; row++)
                expanded.Add(new Run(row, start, end));
        }
        return expanded;
    }

    static List<Run> Erode(List<Run> runs, int width, int height, int radiusColumn, int radiusRow)
    {
        var perRow = new List<(int Start, int End)>[height];
        for (int row = 0; row < height; row++)
            perRow[row] = new List<(int, int)>();
        foreach (var run in runs)
        {
            int start = run.Start + radiusColumn;
            int end = run.End - radiusColumn;
            if (start <= end && (uint)run.Row < (uint)height)
                perRow[run.Row].Add((start, end));
        }
        for (int row = 0; row < height; row++)
            perRow[row] = MergeIntervals(perRow[row], new List<(int, int)>());
        var result = new List<Run>();
        for (int row = radiusRow; row < height - radiusRow; row++)
        {
            var current = perRow[row - radiusRow];
            for (int other = row - radiusRow + 1; other <= row + radiusRow; other++)
                current = IntersectIntervals(current, perRow[other]);
            foreach (var interval in current)
                result.Add(new Run(row, interval.Start, interval.End));
        }
        return result;
    }

    static double Feature(Region region, string name)
    {
        string feature = (name ?? "").Trim().Trim('\'').Trim('"').ToLowerInvariant();
        if (feature == "center_row")
            feature = "row";
        if (feature == "center_column" || feature == "center_col")
            feature = "column";
        if (region.Rows.Length == 0)
        {
            if (feature is "area" or "row" or "column" or "width" or "height" or "ratio")
                return 0;
            throw new ArgumentException($"匯出的 select_shape 還沒有做特徵 {name}");
        }
        var box = BoundsOf(region);
        var center = CenterOf(region);
        return feature switch
        {
            "area" => region.Area,
            "row" => center.Row,
            "column" => center.Column,
            "width" => box.Width,
            "height" => box.Height,
            "ratio" => box.Height == 0 ? 0 : (double)box.Width / box.Height,
            _ => throw new ArgumentException($"匯出的 select_shape 還沒有做特徵 {name}"),
        };
    }

    static AxisRectangle BoundsOf(Region region)
    {
        if (NativeCore.TryBounds(region, out int nativeRow1, out int nativeColumn1, out int nativeRow2, out int nativeColumn2))
            return new AxisRectangle(nativeRow1, nativeColumn1, nativeRow2, nativeColumn2);
        int row1 = int.MaxValue;
        int column1 = int.MaxValue;
        int row2 = int.MinValue;
        int column2 = int.MinValue;
        for (int i = 0; i < region.Rows.Length; i++)
        {
            row1 = Math.Min(row1, region.Rows[i]);
            row2 = Math.Max(row2, region.Rows[i]);
            column1 = Math.Min(column1, region.Columns[i]);
            column2 = Math.Max(column2, region.Columns[i] + region.Lengths[i] - 1);
        }
        return new AxisRectangle(row1, column1, row2, column2);
    }

    static int Hit(Region region, int row, int column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (row < 0 || column < 0 || row >= region.Height || column >= region.Width)
            return 0;
        for (int i = 0; i < region.Rows.Length; i++)
        {
            if (region.Rows[i] != row)
                continue;
            int start = region.Columns[i];
            if (column >= start && column < start + region.Lengths[i])
                return 1;
        }
        return 0;
    }

    static Region RectangleCore(int row1, int column1, int row2, int column2, int imageWidth, int imageHeight)
    {
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("矩形座標不正確");
        int width = imageWidth;
        int height = imageHeight;
        if (width <= 0 || height <= 0)
        {
            width = column2 + 1;
            height = row2 + 1;
        }
        if (width > 0 && height > 0 && NativeCore.TryRegionGenRect(row1, column1, row2, column2, width, height, out Region generated))
            return generated;
        int top = Math.Max(0, Math.Min(height - 1, row1));
        int left = Math.Max(0, Math.Min(width - 1, column1));
        int bottom = Math.Max(0, Math.Min(height - 1, row2));
        int right = Math.Max(0, Math.Min(width - 1, column2));
        var runs = new List<Run>();
        for (int row = top; row <= bottom; row++)
            runs.Add(new Run(row, left, right));
        return FromRuns(width, height, runs);
    }

    static Region CircleCore(int row, int column, int radius, int imageWidth, int imageHeight)
    {
        if (radius < 0)
            throw new ArgumentOutOfRangeException(nameof(radius));
        int width = imageWidth;
        int height = imageHeight;
        if (width <= 0 || height <= 0)
        {
            width = 640;
            height = 480;
        }
        if (NativeCore.TryRegionGenCircle(row, column, radius, width, height, out Region generated))
            return generated;
        var runs = new List<Run>();
        int radiusSq = radius * radius;
        for (int r = -radius; r <= radius; r++)
        {
            int y = row + r;
            if ((uint)y >= (uint)height)
                continue;
            int start = width;
            int end = -1;
            for (int x = -radius; x <= radius; x++)
            {
                if (r * r + x * x > radiusSq)
                    continue;
                int c = column + x;
                if ((uint)c >= (uint)width)
                    continue;
                if (c < start)
                    start = c;
                if (c > end)
                    end = c;
            }
            if (end >= start)
                runs.Add(new Run(y, start, end));
        }
        return FromRuns(width, height, runs);
    }

    readonly struct Run
    {
        public Run(int row, int start, int end)
        {
            Row = row;
            Start = start;
            End = end;
        }

        public int Row { get; }
        public int Start { get; }
        public int End { get; }
    }

    static List<Run> RunsOf(Region region)
    {
        var runs = new List<Run>(region.Rows.Length);
        Append(runs, region);
        return runs;
    }

    static void Append(List<Run> runs, Region region)
    {
        for (int i = 0; i < region.Rows.Length; i++)
            runs.Add(new Run(region.Rows[i], region.Columns[i], region.Columns[i] + region.Lengths[i] - 1));
    }

    static Region FromRuns(int width, int height, List<Run> runs)
    {
        runs.Sort((left, right) =>
        {
            int byRow = left.Row.CompareTo(right.Row);
            return byRow != 0 ? byRow : left.Start.CompareTo(right.Start);
        });
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        foreach (var run in runs)
        {
            if (run.End < run.Start || run.Row < 0 || run.Row >= height)
                continue;
            int start = Math.Max(0, run.Start);
            int end = Math.Min(width - 1, run.End);
            if (start > end)
                continue;
            if (rows.Count > 0 && rows[rows.Count - 1] == run.Row && start <= columns[columns.Count - 1] + lengths[lengths.Count - 1])
            {
                int lastStart = columns[columns.Count - 1];
                lengths[lengths.Count - 1] = Math.Max(lastStart + lengths[lengths.Count - 1] - 1, end) - lastStart + 1;
                continue;
            }
            rows.Add(run.Row);
            columns.Add(start);
            lengths.Add(end - start + 1);
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }

    /// <summary>移出影像的部分會被切掉。每個物件各自平移。</summary>
    /// <remarks>平移區域</remarks>
    /// <example>
    /// <code>Vizion.move_region (Region, RegionMoved, 10, 0)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row">往下的列數，負數往上。</param>
    /// <param name="column">往右的行數，負數往左。</param>
    /// <returns>平移後區域。</returns>
    public static Region MoveRegion(Region region, int row, int column)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (NativeCore.TryRegionMove(region, row, column, out Region moved))
            return moved;
        var runs = new List<Run>();
        for (int i = 0; i < region.Rows.Length; i++)
            runs.Add(new Run(region.Rows[i] + row, region.Columns[i] + column, region.Columns[i] + column + region.Lengths[i] - 1));
        return FromRuns(region.Width, region.Height, runs);
    }

    public static Region[] MoveRegion(IReadOnlyList<Region> regions, int row, int column)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var moved = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region next = MoveRegion(regions[i], row, column);
            if (next.Rows.Length > 0)
                moved.Add(next);
        }
        return moved.ToArray();
    }

    /// <summary>row 上下對調，column 左右對調，diagonal 轉置。轉置後寬高交換。</summary>
    /// <remarks>區域鏡像</remarks>
    /// <example>
    /// <code>Vizion.mirror_region (Region, RegionMirror, 'row')</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="mode">row、column 或 diagonal。</param>
    /// <returns>鏡像後區域。</returns>
    public static Region MirrorRegion(Region region, string mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        string kind = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        int code = kind switch
        {
            "row" => 0,
            "column" => 1,
            "diagonal" => 2,
            _ => throw new ArgumentException("Mode 只能是 row、column 或 diagonal"),
        };
        if (NativeCore.TryRegionMirror(region, code, out Region mirrored))
            return mirrored;
        return MirrorFallback(region, code);
    }

    public static Region[] MirrorRegion(IReadOnlyList<Region> regions, string mode)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var mirrored = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region next = MirrorRegion(regions[i], mode);
            if (next.Rows.Length > 0)
                mirrored.Add(next);
        }
        return mirrored.ToArray();
    }

    /// <summary>ScaleWidth 乘行數，ScaleHeight 乘列數。用最近鄰，所以邊緣是像素級。</summary>
    /// <remarks>依倍率縮放區域</remarks>
    /// <example>
    /// <code>Vizion.zoom_region (Region, RegionZoom, 2, 2)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="scaleWidth">寬度倍率。</param>
    /// <param name="scaleHeight">高度倍率。</param>
    /// <returns>縮放後區域。</returns>
    public static Region ZoomRegion(Region region, double scaleWidth, double scaleHeight)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (!(scaleWidth > 0) || !(scaleHeight > 0))
            throw new ArgumentException("縮放倍率必須大於 0");
        if (NativeCore.TryRegionZoom(region, scaleWidth, scaleHeight, out Region zoomed))
            return zoomed;
        return ZoomFallback(region, scaleWidth, scaleHeight);
    }

    public static Region[] ZoomRegion(IReadOnlyList<Region> regions, double scaleWidth, double scaleHeight)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        var zoomed = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            Region next = ZoomRegion(regions[i], scaleWidth, scaleHeight);
            if (next.Rows.Length > 0)
                zoomed.Add(next);
        }
        return zoomed.ToArray();
    }

    static Region MirrorFallback(Region region, int mode)
    {
        int width = mode == 2 ? region.Height : region.Width;
        int height = mode == 2 ? region.Width : region.Height;
        var mask = new byte[width * height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            for (int column = 0; column < region.Lengths[i]; column++)
            {
                int source = region.Columns[i] + column;
                int destRow = mode == 0 ? region.Height - 1 - row : mode == 2 ? source : row;
                int destCol = mode == 1 ? region.Width - 1 - source : mode == 2 ? row : source;
                mask[destRow * width + destCol] = 1;
            }
        }
        return MaskRegion(mask, width, height);
    }

    static Region ZoomFallback(Region region, double scaleWidth, double scaleHeight)
    {
        int width = Math.Max(1, (int)Math.Round(region.Width * scaleWidth));
        int height = Math.Max(1, (int)Math.Round(region.Height * scaleHeight));
        var source = new byte[region.Width * region.Height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * region.Width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
                source[offset + column] = 1;
        }
        var mask = new byte[width * height];
        for (int row = 0; row < height; row++)
        {
            int srcRow = Math.Min(region.Height - 1, (int)Math.Floor(row * (double)region.Height / height));
            for (int column = 0; column < width; column++)
            {
                int srcCol = Math.Min(region.Width - 1, (int)Math.Floor(column * (double)region.Width / width));
                if (source[srcRow * region.Width + srcCol] != 0)
                    mask[row * width + column] = 1;
            }
        }
        return MaskRegion(mask, width, height);
    }

    static Region MaskRegion(byte[] mask, int width, int height)
    {
        var runs = new List<Run>();
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                if (mask[row * width + column] == 0)
                {
                    column++;
                    continue;
                }
                int start = column;
                column++;
                while (column < width && mask[row * width + column] != 0)
                    column++;
                runs.Add(new Run(row, start, column - 1));
            }
        }
        return FromRuns(width, height, runs);
    }
}
