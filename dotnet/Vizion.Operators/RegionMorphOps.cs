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
}