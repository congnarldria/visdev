namespace Vizion;

public static partial class Operators
{
    /// <summary>用任意結構元素侵蝕。結構元素只取形狀，原點放在它的外接框中心。</summary>
    /// <remarks>用二值結構元素把區域往內縮。</remarks>
    /// <example>
    /// <code>Vizion.erosion1 (Region, StructElement, RegionErosion)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="structElement">結構元素區域。</param>
    /// <returns>侵蝕結果。</returns>
    public static Region Erosion1(Region region, Region structElement) =>
        RegionKernelMorph(region, structElement, 0);

    /// <summary>用任意結構元素膨脹。結構元素只取形狀，原點放在它的外接框中心。</summary>
    /// <remarks>用二值結構元素把區域往外擴。</remarks>
    /// <example>
    /// <code>Vizion.dilation1 (Region, StructElement, RegionDilation)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="structElement">結構元素區域。</param>
    /// <returns>膨脹結果。</returns>
    public static Region Dilation1(Region region, Region structElement) =>
        RegionKernelMorph(region, structElement, 1);

    /// <summary>用任意結構元素做開運算。先侵蝕再膨脹。</summary>
    /// <remarks>去掉比結構元素小的前景。</remarks>
    /// <example>
    /// <code>Vizion.opening (Region, StructElement, RegionOpening)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="structElement">結構元素區域。</param>
    /// <returns>開運算結果。</returns>
    public static Region Opening(Region region, Region structElement) =>
        RegionKernelMorph(region, structElement, 2);

    /// <summary>用任意結構元素做閉運算。先膨脹再侵蝕。</summary>
    /// <remarks>補上比結構元素小的空洞。</remarks>
    /// <example>
    /// <code>Vizion.closing (Region, StructElement, RegionClosing)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="structElement">結構元素區域。</param>
    /// <returns>閉運算結果。</returns>
    public static Region Closing(Region region, Region structElement) =>
        RegionKernelMorph(region, structElement, 3);

    /// <summary>區域骨架。用形態學細化，留下一條大致在區域中線的骨架。結果是單一區域。</summary>
    /// <remarks>十字 3×3 細化。</remarks>
    /// <example>
    /// <code>Vizion.skeleton (Region, Skeleton)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <returns>骨架區域。</returns>
    public static Region Skeleton(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (NativeCore.TryRegionSkeleton(region, out Region native))
            return native;
        return SkeletonManaged(region);
    }

    /// <summary>把骨架從交叉點拆開。先數八鄰域，三個以上鄰居的點拿掉，剩下的 8 連通各自成一個物件。</summary>
    /// <remarks>骨架交叉拆分。</remarks>
    /// <example>
    /// <code>Vizion.split_skeleton (Skeleton, Parts)</code>
    /// </example>
    /// <param name="skeleton">骨架區域。</param>
    /// <returns>拆開後的骨架物件。</returns>
    public static Region[] SplitSkeleton(Region skeleton)
    {
        if (skeleton == null)
            throw new ArgumentNullException(nameof(skeleton));
        if (NativeCore.TryRegionSplitSkeleton(skeleton, out Region arms))
            return Connection(arms, 1).Where(part => part.Area > 0).ToArray();
        Region split = SplitSkeletonManaged(skeleton);
        return Connection(split, 1).Where(part => part.Area > 0).ToArray();
    }

    /// <summary>把區域往外長，或只拆開重疊。image 每次用八鄰域長一像素，不進入 ForbiddenRegion，物件也不會互相覆蓋。region 不往外長，只把重疊像素分給距離自己獨占區較近的物件。</summary>
    /// <remarks>區域擴張或重疊拆分。</remarks>
    /// <example>
    /// <code>Vizion.expand_region (Regions, ForbiddenRegion, RegionExpanded, 2, 'image')</code>
    /// </example>
    /// <param name="regions">要處理的物件。</param>
    /// <param name="forbidden">不能進入的區域。</param>
    /// <param name="iterations">長大次數，region 模式時用來做距離迭代。</param>
    /// <param name="mode">image 或 region。</param>
    /// <returns>處理後的物件集合。</returns>
    public static Region[] ExpandRegion(IReadOnlyList<Region> regions, Region forbidden, int iterations, string mode)
    {
        if (regions == null || regions.Count == 0)
            throw new ArgumentException("沒有區域");
        if (forbidden == null)
            throw new ArgumentNullException(nameof(forbidden));
        if (iterations < 0)
            throw new ArgumentOutOfRangeException(nameof(iterations), "Iterations 不能是負的");
        string modeName = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (modeName is not ("image" or "region"))
            throw new ArgumentException("Mode 只接受 image 或 region");
        int width = regions[0].Width;
        int height = regions[0].Height;
        for (int i = 1; i < regions.Count; i++)
        {
            if (regions[i].Width != width || regions[i].Height != height)
                throw new ArgumentException("兩個區域的尺寸不同");
        }
        if (forbidden.Width != width || forbidden.Height != height)
            throw new ArgumentException("兩個區域的尺寸不同");
        bool regionMode = modeName == "region";
        int objectN = regions.Count;
        var offsets = new int[objectN];
        var counts = new int[objectN];
        int runTotal = 0;
        for (int i = 0; i < objectN; i++)
        {
            offsets[i] = runTotal;
            counts[i] = regions[i].Rows.Length;
            runTotal += counts[i];
        }
        var rows = new int[runTotal];
        var columns = new int[runTotal];
        var lengths = new int[runTotal];
        int cursor = 0;
        for (int i = 0; i < objectN; i++)
        {
            Array.Copy(regions[i].Rows, 0, rows, cursor, counts[i]);
            Array.Copy(regions[i].Columns, 0, columns, cursor, counts[i]);
            Array.Copy(regions[i].Lengths, 0, lengths, cursor, counts[i]);
            cursor += counts[i];
        }
        if (NativeCore.TryRegionExpand(rows, columns, lengths, offsets, counts, forbidden, width, height, iterations, regionMode, out Region[] native))
            return native.Where(part => part.Area > 0).ToArray();
        return ExpandRegionManaged(regions, forbidden, iterations, regionMode);
    }

    static Region RegionKernelMorph(Region region, Region structElement, int mode)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        (byte[] kernel, int kh, int kw) = StructKernelOf(structElement);
        if (NativeCore.TryRegionKernel(region, kernel, kh, kw, mode, out Region native))
            return native;
        return RegionKernelManaged(region, kernel, kh, kw, mode);
    }

    static (byte[] Kernel, int Height, int Width) StructKernelOf(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        int top = int.MaxValue;
        int bottom = int.MinValue;
        int left = int.MaxValue;
        int right = int.MinValue;
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int length = region.Lengths[i];
            if (length <= 0)
                continue;
            int row = region.Rows[i];
            int column = region.Columns[i];
            int end = column + length - 1;
            if (row < top)
                top = row;
            if (row > bottom)
                bottom = row;
            if (column < left)
                left = column;
            if (end > right)
                right = end;
        }
        if (top == int.MaxValue)
            throw new ArgumentException("結構元素是空的");
        int height = bottom - top + 1;
        int width = right - left + 1;
        var kernel = new byte[height * width];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int length = region.Lengths[i];
            if (length <= 0)
                continue;
            int y = region.Rows[i] - top;
            int x = region.Columns[i] - left;
            for (int step = 0; step < length; step++)
                kernel[y * width + x + step] = 1;
        }
        return (kernel, height, width);
    }

    static Region RegionKernelManaged(Region region, byte[] kernel, int kh, int kw, int mode)
    {
        int width = region.Width;
        int height = region.Height;
        byte[] mask = RegionMask(region);
        byte[] work = mode switch
        {
            0 => MaskErode(mask, width, height, kernel, kh, kw),
            1 => MaskDilate(mask, width, height, kernel, kh, kw),
            2 => MaskDilate(MaskErode(mask, width, height, kernel, kh, kw), width, height, kernel, kh, kw),
            3 => MaskErode(MaskDilate(mask, width, height, kernel, kh, kw), width, height, kernel, kh, kw),
            _ => throw new ArgumentOutOfRangeException(nameof(mode)),
        };
        return Threshold(ImageBuffer.Gray(width, height, work), 255, 255);
    }

    static Region SkeletonManaged(Region region)
    {
        int width = region.Width;
        int height = region.Height;
        byte[] image = RegionMask(region);
        byte[] skel = new byte[image.Length];
        byte[] element = CrossKernel3();
        while (HasForeground(image))
        {
            byte[] opened = MaskMorphOpen(image, width, height, element);
            for (int i = 0; i < image.Length; i++)
                if (image[i] != 0 && opened[i] == 0)
                    skel[i] = 255;
            byte[] eroded = MaskErode(image, width, height, element, 3, 3);
            if (CountForeground(eroded) == CountForeground(image))
                break;
            image = eroded;
        }
        return Threshold(ImageBuffer.Gray(width, height, skel), 255, 255);
    }

    static Region SplitSkeletonManaged(Region skeleton)
    {
        int width = skeleton.Width;
        int height = skeleton.Height;
        byte[] foreground = RegionMask(skeleton);
        var arms = new byte[foreground.Length];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (foreground[row * width + col] == 0)
                    continue;
                int neighbors = 0;
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (dy == 0 && dx == 0)
                            continue;
                        int nr = row + dy;
                        int nc = col + dx;
                        if ((uint)nr < (uint)height && (uint)nc < (uint)width && foreground[nr * width + nc] != 0)
                            neighbors++;
                    }
                }
                if (neighbors < 3)
                    arms[row * width + col] = 255;
            }
        }
        return Threshold(ImageBuffer.Gray(width, height, arms), 255, 255);
    }

    static Region[] ExpandRegionManaged(IReadOnlyList<Region> regions, Region forbidden, int iterations, bool regionMode)
    {
        int width = regions[0].Width;
        int height = regions[0].Height;
        if (regionMode)
        {
            byte[][] masks = regions.Select(RegionMask).ToArray();
            SplitOverlapManaged(masks, width, height, iterations);
            var kept = new List<Region>();
            foreach (byte[] mask in masks)
            {
                if (CountForeground(mask) > 0)
                    kept.Add(Threshold(ImageBuffer.Gray(width, height, mask), 255, 255));
            }
            return kept.ToArray();
        }
        byte[] wall = RegionMask(forbidden);
        byte[][] objects = regions.Select(RegionMask).ToArray();
        for (int step = 0; step < iterations; step++)
        {
            byte[] occupied = (byte[])wall.Clone();
            foreach (byte[] mask in objects)
            {
                for (int i = 0; i < occupied.Length; i++)
                    if (mask[i] != 0)
                        occupied[i] = 255;
            }
            for (int index = 0; index < objects.Length; index++)
            {
                byte[] grown = Dilate8(objects[index], width, height);
                for (int i = 0; i < grown.Length; i++)
                    if (occupied[i] != 0 && objects[index][i] == 0)
                        grown[i] = 0;
                objects[index] = grown;
            }
        }
        return objects.Where(mask => CountForeground(mask) > 0).Select(mask => Threshold(ImageBuffer.Gray(width, height, mask), 255, 255)).ToArray();
    }

    static void SplitOverlapManaged(byte[][] masks, int width, int height, int steps)
    {
        int pixels = width * height;
        int objectN = masks.Length;
        var count = new int[pixels];
        var owner = new int[pixels];
        for (int i = 0; i < pixels; i++)
            owner[i] = -1;
        for (int index = 0; index < objectN; index++)
        {
            for (int i = 0; i < pixels; i++)
            {
                if (masks[index][i] == 0)
                    continue;
                count[i]++;
                if (owner[i] < 0)
                    owner[i] = index;
            }
        }
        bool overlap = false;
        for (int i = 0; i < pixels; i++)
            if (count[i] > 1)
                overlap = true;
        if (!overlap)
            return;
        var dist = new int[objectN][];
        for (int index = 0; index < objectN; index++)
        {
            dist[index] = new int[pixels];
            for (int i = 0; i < pixels; i++)
                dist[index][i] = int.MaxValue;
            var queue = new Queue<int>();
            for (int i = 0; i < pixels; i++)
            {
                if (masks[index][i] != 0 && count[i] == 1)
                {
                    dist[index][i] = 0;
                    queue.Enqueue(i);
                }
            }
            while (queue.Count > 0)
            {
                int at = queue.Dequeue();
                int row = at / width;
                int col = at % width;
                int nextDist = dist[index][at] + 1;
                if (steps > 0 && nextDist > steps)
                    continue;
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        if (dy == 0 && dx == 0)
                            continue;
                        int nr = row + dy;
                        int nc = col + dx;
                        if ((uint)nr >= (uint)height || (uint)nc >= (uint)width)
                            continue;
                        int neighbor = nr * width + nc;
                        if (masks[index][neighbor] == 0)
                            continue;
                        if (nextDist < dist[index][neighbor])
                        {
                            dist[index][neighbor] = nextDist;
                            queue.Enqueue(neighbor);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < pixels; i++)
        {
            if (count[i] <= 1)
                continue;
            int best = owner[i];
            int bestDist = dist[best][i];
            for (int index = 1; index < objectN; index++)
            {
                if (dist[index][i] < bestDist)
                {
                    bestDist = dist[index][i];
                    best = index;
                }
            }
            owner[i] = best;
        }
        for (int index = 0; index < objectN; index++)
        {
            for (int i = 0; i < pixels; i++)
            {
                bool keep = owner[i] == index;
                if (steps <= 0)
                    keep &= count[i] == 1;
                masks[index][i] = keep ? (byte)255 : (byte)0;
            }
        }
    }

    static byte[] RegionMask(Region region)
    {
        int width = region.Width;
        int height = region.Height;
        var mask = new byte[width * height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * width + region.Columns[i];
            for (int step = 0; step < region.Lengths[i]; step++)
                mask[offset + step] = 255;
        }
        return mask;
    }

    static byte[] CrossKernel3()
    {
        byte[] kernel = new byte[9];
        kernel[1] = kernel[3] = kernel[4] = kernel[5] = kernel[7] = 1;
        return kernel;
    }

    static byte[] MaskMorphOpen(byte[] mask, int width, int height, byte[] cross)
    {
        byte[] eroded = MaskErode(mask, width, height, cross, 3, 3);
        return MaskDilate(eroded, width, height, cross, 3, 3);
    }

    static byte[] MaskErode(byte[] src, int width, int height, byte[] kernel, int kh, int kw)
    {
        int ay = kh / 2;
        int ax = kw / 2;
        var dst = new byte[src.Length];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int keep = 1;
                for (int ky = 0; ky < kh && keep != 0; ky++)
                {
                    for (int kx = 0; kx < kw; kx++)
                    {
                        if (kernel[ky * kw + kx] == 0)
                            continue;
                        int yy = row + ky - ay;
                        int xx = col + kx - ax;
                        if ((uint)yy >= (uint)height || (uint)xx >= (uint)width || src[yy * width + xx] == 0)
                        {
                            keep = 0;
                            break;
                        }
                    }
                }
                if (keep != 0)
                    dst[row * width + col] = 255;
            }
        }
        return dst;
    }

    static byte[] MaskDilate(byte[] src, int width, int height, byte[] kernel, int kh, int kw)
    {
        int ay = kh / 2;
        int ax = kw / 2;
        var dst = new byte[src.Length];
        for (int ky = 0; ky < kh; ky++)
        {
            for (int kx = 0; kx < kw; kx++)
            {
                if (kernel[ky * kw + kx] == 0)
                    continue;
                int dy = ky - ay;
                int dx = kx - ax;
                for (int row = 0; row < height; row++)
                {
                    int srcRow = row - dy;
                    if ((uint)srcRow >= (uint)height)
                        continue;
                    for (int col = 0; col < width; col++)
                    {
                        int srcCol = col - dx;
                        if ((uint)srcCol < (uint)width && src[srcRow * width + srcCol] != 0)
                            dst[row * width + col] = 255;
                    }
                }
            }
        }
        return dst;
    }

    static byte[] Dilate8(byte[] mask, int width, int height)
    {
        var next = (byte[])mask.Clone();
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] == 0)
                    continue;
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int nr = row + dy;
                        int nc = col + dx;
                        if ((uint)nr < (uint)height && (uint)nc < (uint)width)
                            next[nr * width + nc] = 255;
                    }
                }
            }
        }
        return next;
    }

    static bool HasForeground(byte[] mask)
    {
        for (int i = 0; i < mask.Length; i++)
            if (mask[i] != 0)
                return true;
        return false;
    }

    static int CountForeground(byte[] mask)
    {
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
            if (mask[i] != 0)
                count++;
        return count;
    }

    /// <summary>只填不連到影像邊緣、而且特徵落在範圍裡的洞。可用 area、circularity、compactness、ra、rb、anisometry。結果是單一區域。</summary>
    /// <remarks>依特徵填孔洞。</remarks>
    /// <example>
    /// <code>Vizion.fill_up_shape (Region, RegionFillUp, 'area', 1, 99999)</code>
    /// </example>
    /// <param name="region">輸入區域。多個物件會先合併。</param>
    /// <param name="feature">判斷孔洞的特徵。</param>
    /// <param name="minimum">下限，含。</param>
    /// <param name="maximum">上限，含。</param>
    /// <returns>補上符合條件的孔洞。</returns>
    public static Region FillUpShape(Region region, string feature, double minimum, double maximum)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        int code = FillFeatureCode(feature);
        if (maximum < minimum)
            (minimum, maximum) = (maximum, minimum);
        if (NativeCore.TryFillUpShape(region, code, minimum, maximum, out Region native))
            return native;
        return FillUpShapeManaged(region, code, minimum, maximum);
    }

    /// <summary>每一輪拿掉只有一個鄰居的端點。迴圈沒有端點，不會變短。單獨一點也留著。次數 0 到 100。</summary>
    /// <remarks>剪掉細線的端點。</remarks>
    /// <example>
    /// <code>Vizion.prune (Region, RegionPrune, 3)</code>
    /// </example>
    /// <param name="region">輸入區域。還沒拆開時當成一個物件。</param>
    /// <param name="iterations">拿掉端點的次數。</param>
    /// <returns>修剪後的物件。</returns>
    public static Region[] Prune(Region region, int iterations) => Prune(new[] { region }, iterations);

    /// <summary>每一輪拿掉只有一個鄰居的端點。每個物件各自剪。次數 0 到 100。</summary>
    /// <remarks>剪掉細線的端點。</remarks>
    /// <example>
    /// <code>Vizion.prune (Region, RegionPrune, 3)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="iterations">拿掉端點的次數。</param>
    /// <returns>修剪後仍有像素的物件。</returns>
    public static Region[] Prune(IReadOnlyList<Region> regions, int iterations)
    {
        if (regions == null || regions.Count == 0)
            throw new ArgumentException("沒有區域");
        if (iterations < 0 || iterations > 100)
            throw new ArgumentOutOfRangeException(nameof(iterations), "Iterations 要在 0 到 100");
        PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        if (NativeCore.TryRegionPrune(rows, columns, lengths, offsets, counts, regions[0].Width, regions[0].Height, iterations, out Region[] native))
            return native.Where(part => part.Area > 0).ToArray();
        return PruneManaged(regions, iterations);
    }

    /// <summary>前景結構要對上區域，背景結構要對上區域外。原點放在兩個結構合起來的外接框中心。兩者重疊會失敗。</summary>
    /// <remarks>命中不中。</remarks>
    /// <example>
    /// <code>Vizion.hit_or_miss (Region, Foreground, Background, RegionHitMiss)</code>
    /// </example>
    /// <param name="region">輸入區域。多個物件先合成再找。</param>
    /// <param name="foreground">必須是前景的結構。</param>
    /// <param name="background">必須是背景的結構。</param>
    /// <returns>對上的位置。</returns>
    public static Region HitOrMiss(Region region, Region foreground, Region background)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        (sbyte[] kernel, int height, int width) = HitMissKernel(foreground, background);
        if (NativeCore.TryRegionHitMiss(region, kernel, height, width, out Region native))
            return native;
        return HitOrMissManaged(region, kernel, height, width);
    }

    /// <summary>原區域減去開運算。小亮塊會留下，大塊的內部不會。結構元素只取形狀，原點放在它的外接框中心。</summary>
    /// <remarks>頂帽。</remarks>
    /// <example>
    /// <code>Vizion.top_hat (Region, StructElement, RegionTopHat)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="structElement">結構元素區域。</param>
    /// <returns>開運算去掉的部分。</returns>
    public static Region TopHat(Region region, Region structElement) =>
        Difference(region, Opening(region, structElement));

    /// <summary>閉運算減去原區域。比結構元素小的缺口會被補出來。結構元素只取形狀，原點放在它的外接框中心。</summary>
    /// <remarks>底帽。</remarks>
    /// <example>
    /// <code>Vizion.bottom_hat (Region, StructElement, RegionBottomHat)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="structElement">結構元素區域。</param>
    /// <returns>閉運算補上的部分。</returns>
    public static Region BottomHat(Region region, Region structElement) =>
        Difference(Closing(region, structElement), region);

    static int FillFeatureCode(string feature)
    {
        string name = (feature ?? "").Trim().Trim('\'').Trim('"').ToLowerInvariant();
        return name switch
        {
            "area" => 0,
            "circularity" => 1,
            "compactness" => 2,
            "ra" => 3,
            "rb" => 4,
            "anisometry" => 5,
            _ => throw new ArgumentException("Feature 只能是 area、circularity、compactness、ra、rb 或 anisometry"),
        };
    }

    static (sbyte[] Kernel, int Height, int Width) HitMissKernel(Region foreground, Region background)
    {
        if (foreground == null)
            throw new ArgumentNullException(nameof(foreground));
        if (background == null)
            throw new ArgumentNullException(nameof(background));
        if (foreground.Width != background.Width || foreground.Height != background.Height)
            throw new ArgumentException("兩個結構元素的尺寸不同");
        byte[] hit = RegionMask(foreground);
        byte[] miss = RegionMask(background);
        for (int i = 0; i < hit.Length; i++)
            if (hit[i] != 0 && miss[i] != 0)
                throw new ArgumentException("前景和背景結構不能重疊");
        int top = int.MaxValue, bottom = int.MinValue, left = int.MaxValue, right = int.MinValue;
        int width = foreground.Width;
        int height = foreground.Height;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (hit[row * width + col] == 0 && miss[row * width + col] == 0)
                    continue;
                if (row < top) top = row;
                if (row > bottom) bottom = row;
                if (col < left) left = col;
                if (col > right) right = col;
            }
        }
        if (top == int.MaxValue)
            throw new ArgumentException("結構元素是空的");
        int kh = bottom - top + 1;
        int kw = right - left + 1;
        var kernel = new sbyte[kh * kw];
        for (int row = 0; row < kh; row++)
        {
            for (int col = 0; col < kw; col++)
            {
                int at = (row + top) * width + col + left;
                if (hit[at] != 0)
                    kernel[row * kw + col] = 1;
                else if (miss[at] != 0)
                    kernel[row * kw + col] = -1;
            }
        }
        return (kernel, kh, kw);
    }

    static Region FillUpShapeManaged(Region region, int feature, double minimum, double maximum)
    {
        int width = region.Width;
        int height = region.Height;
        byte[] foreground = RegionMask(region);
        var outside = new byte[foreground.Length];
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
        var holes = new byte[foreground.Length];
        for (int i = 0; i < holes.Length; i++)
            holes[i] = foreground[i] == 0 && outside[i] == 0 ? (byte)255 : (byte)0;
        Region holeRegion = Threshold(ImageBuffer.Gray(width, height, holes), 255, 255);
        byte[] filled = (byte[])foreground.Clone();
        foreach (Region hole in Connection(holeRegion, 1))
        {
            double value = HoleFeature(hole, feature);
            if (value < minimum || value > maximum)
                continue;
            byte[] mask = RegionMask(hole);
            for (int i = 0; i < filled.Length; i++)
                if (mask[i] != 0)
                    filled[i] = 255;
        }
        return Threshold(ImageBuffer.Gray(width, height, filled), 255, 255);
    }

    static double HoleFeature(Region hole, int feature)
    {
        if (feature == 0)
            return hole.Area;
        int width = hole.Width;
        int height = hole.Height;
        byte[] mask = RegionMask(hole);
        double area = hole.Area;
        if (area <= 0)
            return 0;
        double sumRow = 0, sumCol = 0;
        for (int i = 0; i < hole.Rows.Length; i++)
        {
            for (int step = 0; step < hole.Lengths[i]; step++)
            {
                sumRow += hole.Rows[i];
                sumCol += hole.Columns[i] + step;
            }
        }
        double meanRow = sumRow / area;
        double meanCol = sumCol / area;
        double mu20 = 0, mu02 = 0, mu11 = 0;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (mask[row * width + col] == 0)
                    continue;
                double dr = row - meanRow;
                double dc = col - meanCol;
                mu20 += dc * dc;
                mu02 += dr * dr;
                mu11 += dc * dr;
            }
        }
        double peri = HolePerimeter(mask, width, height);
        double circ = peri <= 0 ? 0 : Math.Min(1.0, (4 * Math.PI * area) / (peri * peri));
        double compact = (peri * peri) / (4 * Math.PI * area);
        double spread = Math.Sqrt((mu20 - mu02) * (mu20 - mu02) + 4 * mu11 * mu11);
        double major = Math.Max(0, (mu20 + mu02 + spread) / area);
        double minor = Math.Max(0, (mu20 + mu02 - spread) / area);
        double ra = Math.Sqrt(2.0 * major);
        double rb = Math.Sqrt(2.0 * minor);
        return feature switch
        {
            1 => circ,
            2 => compact,
            3 => ra,
            4 => rb,
            5 => rb > 1e-6 ? ra / rb : 0,
            _ => 0,
        };
    }

    static double HolePerimeter(byte[] mask, int width, int height)
    {
        int[] dx = { 1, 1, 0, -1, -1, -1, 0, 1 };
        int[] dy = { 0, 1, 1, 1, 0, -1, -1, -1 };
        int startRow = -1, startCol = -1;
        for (int row = 0; row < height && startRow < 0; row++)
            for (int col = 0; col < width; col++)
                if (mask[row * width + col] != 0)
                {
                    startRow = row;
                    startCol = col;
                    break;
                }
        if (startRow < 0)
            return 0;
        int curRow = startRow, curCol = startCol, dir = 0, guard = 0;
        double peri = 0;
        do
        {
            bool found = false;
            int back = (dir + 6) & 7;
            for (int step = 0; step < 8; step++)
            {
                int look = (back + step) & 7;
                int nr = curRow + dy[look];
                int nc = curCol + dx[look];
                if ((uint)nr < (uint)height && (uint)nc < (uint)width && mask[nr * width + nc] != 0)
                {
                    peri += Math.Sqrt((nc - curCol) * (nc - curCol) + (nr - curRow) * (nr - curRow));
                    curRow = nr;
                    curCol = nc;
                    dir = look;
                    found = true;
                    break;
                }
            }
            if (!found)
                break;
            guard++;
        } while ((curRow != startRow || curCol != startCol) && guard < mask.Length * 4);
        return peri;
    }

    static Region[] PruneManaged(IReadOnlyList<Region> regions, int iterations)
    {
        var kept = new List<Region>();
        foreach (Region region in regions)
        {
            int width = region.Width;
            int height = region.Height;
            byte[] mask = RegionMask(region);
            for (int step = 0; step < iterations; step++)
            {
                var next = new byte[mask.Length];
                for (int row = 0; row < height; row++)
                {
                    for (int col = 0; col < width; col++)
                    {
                        if (mask[row * width + col] == 0)
                            continue;
                        int neighbors = 0;
                        for (int dy = -1; dy <= 1; dy++)
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                if (dy == 0 && dx == 0)
                                    continue;
                                int nr = row + dy, nc = col + dx;
                                if ((uint)nr < (uint)height && (uint)nc < (uint)width && mask[nr * width + nc] != 0)
                                    neighbors++;
                            }
                        if (neighbors != 1)
                            next[row * width + col] = 255;
                    }
                }
                mask = next;
            }
            if (CountForeground(mask) > 0)
                kept.Add(Threshold(ImageBuffer.Gray(width, height, mask), 255, 255));
        }
        return kept.ToArray();
    }

    static Region HitOrMissManaged(Region region, sbyte[] kernel, int kh, int kw)
    {
        int width = region.Width;
        int height = region.Height;
        byte[] src = RegionMask(region);
        var dst = new byte[src.Length];
        int ay = kh / 2, ax = kw / 2;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int keep = 1;
                for (int ky = 0; ky < kh && keep != 0; ky++)
                {
                    for (int kx = 0; kx < kw; kx++)
                    {
                        int need = kernel[ky * kw + kx];
                        if (need == 0)
                            continue;
                        int yy = row + ky - ay, xx = col + kx - ax;
                        int on = (uint)yy < (uint)height && (uint)xx < (uint)width && src[yy * width + xx] != 0 ? 1 : 0;
                        if ((need > 0 && on == 0) || (need < 0 && on != 0))
                        {
                            keep = 0;
                            break;
                        }
                    }
                }
                if (keep != 0)
                    dst[row * width + col] = 255;
            }
        }
        return Threshold(ImageBuffer.Gray(width, height, dst), 255, 255);
    }

    internal static void PackObjects(IReadOnlyList<Region> regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts)
    {
        int objectN = regions.Count;
        offsets = new int[objectN];
        counts = new int[objectN];
        int runTotal = 0;
        for (int i = 0; i < objectN; i++)
        {
            offsets[i] = runTotal;
            counts[i] = regions[i].Rows.Length;
            runTotal += counts[i];
        }
        rows = new int[runTotal];
        columns = new int[runTotal];
        lengths = new int[runTotal];
        int cursor = 0;
        for (int i = 0; i < objectN; i++)
        {
            Array.Copy(regions[i].Rows, 0, rows, cursor, counts[i]);
            Array.Copy(regions[i].Columns, 0, columns, cursor, counts[i]);
            Array.Copy(regions[i].Lengths, 0, lengths, cursor, counts[i]);
            cursor += counts[i];
        }
    }
}