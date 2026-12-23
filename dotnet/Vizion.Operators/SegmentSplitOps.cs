namespace Vizion;

public static partial class Operators
{
    /// <summary>對應 OpenCV connectedComponents。4 連通只看上下左右，8 連通斜角也算同一個物件。標號依掃描第一次遇到的前景由 1 往上編。Distance 小於 2 時不再合併；達到 2 以後，最近前景像素距離不超過這個值的物件會併起來。合併用和 OpenCV DIST_L2、遮罩 5 相同的倒角距離。</summary>
    /// <remarks>OpenCV 連通。空區域回傳空集合。Connectivity 只能是 4 或 8，Distance 不能是負數。Distance 是 NaN 時不額外合併；無限大或超大距離會把夠近的物件併起來。</remarks>
    /// <example>
    /// <code>Vizion.opencv_connection (Region, ConnectedRegions, 8, 1)</code>
    /// </example>
    /// <param name="region">輸入區域。多個物件會先聯集成一張遮罩再拆。</param>
    /// <param name="connectivity">4 或 8。</param>
    /// <param name="distance">連通距離，像素。1 表示不額外合併。</param>
    /// <returns>拆開後的物件，順序和 OpenCV 標號相同。</returns>
    public static Region[] OpencvConnection(Region region, int connectivity, double distance = 1)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (connectivity != 4 && connectivity != 8)
            throw new ArgumentOutOfRangeException(nameof(connectivity), "Connectivity 只能是 4 或 8");
        if (distance < 0)
            throw new ArgumentOutOfRangeException(nameof(distance), "Distance 不能是負數");
        if (region.Rows.Length == 0)
            return Array.Empty<Region>();
        byte[] mask = SegmentMask(region);
        if (NativeCore.TryOpencvConnection(mask, region.Width, region.Height, connectivity, distance, out Region[] native))
            return native;
        return OpencvConnectionScalar(mask, region.Width, region.Height, connectivity, distance);
    }

    /// <summary>把灰階當成高度。像素等於 3×3 最小值、而且落在定義域裡，就是局部最低點。這些最低點用 8 連通編成種子，再依 OpenCV 5 的 Meyer 分水嶺，用四連通佇列由小灰階差先長。影像外框固定是分水嶺。定義域外的標號最後清成 0。平坦或雜訊多的圖會切得很碎。</summary>
    /// <remarks>灰階影像的分水嶺。彩色先轉成亮度。盆地依種子標號輸出，分水嶺另外收成一個區域。</remarks>
    /// <example>
    /// <code>Vizion.watersheds (Image, Basins, Watersheds)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <returns>集水區，以及分水嶺區域。</returns>
    public static (Region[] Basins, Region Lines) Watersheds(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        byte[] gray = image.GrayBytes();
        byte[]? domain = SplitDomain(image);
        int[] markers = new int[image.Width * image.Height];
        int count;
        if (!NativeCore.TryWatershedMarkers(gray, domain, image.Width, image.Height, markers, out count))
            count = WatershedMarkersScalar(gray, domain, image.Width, image.Height, markers);
        return SplitBasins(markers, image.Width, image.Height, count);
    }

    /// <summary>先做 watersheds。每個分水嶺像素看八鄰域裡的正標號；若至少碰到兩個盆地，交界灰階減去兩邊較低的盆地底，小過 Threshold 就把這兩個盆地併起來。之後交界像素改併進相鄰盆地裡盆地底最低、標號又較小的那一個。Threshold 0 幾乎不合併。負的 Threshold 會拒絕。</summary>
    /// <remarks>把太淺的分水嶺合併。彩色先轉成亮度。輸出依合併後的標號由小到大。Threshold 是 NaN 時不合併；無限大或超大門檻會把相鄰盆地併起來。</remarks>
    /// <example>
    /// <code>Vizion.watersheds_threshold (Image, Basins, 40)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="threshold">低過這個高度差就合併。</param>
    /// <returns>合併後的集水區。</returns>
    public static Region[] WatershedsThreshold(ImageBuffer image, double threshold)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (threshold < 0)
            throw new ArgumentOutOfRangeException(nameof(threshold), "Threshold 不能是負的");
        byte[] gray = image.GrayBytes();
        byte[]? domain = SplitDomain(image);
        int[] markers = new int[image.Width * image.Height];
        if (!NativeCore.TryWatershedsThreshold(gray, domain, image.Width, image.Height, threshold, markers))
        {
            int count = WatershedMarkersScalar(gray, domain, image.Width, image.Height, markers);
            MergeBasinsScalar(markers, gray, image.Width, image.Height, count, threshold);
        }
        return SplitPositive(markers, image.Width, image.Height);
    }

    static byte[] SegmentMask(Region region)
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
            if (start + length > region.Width)
                length = region.Width - start;
            int offset = row * region.Width + start;
            for (int column = 0; column < length; column++)
                mask[offset + column] = 255;
        }
        return mask;
    }

    static byte[]? SplitDomain(ImageBuffer image)
    {
        if (image.Domain == null)
            return null;
        return SegmentMask(image.Domain);
    }

    static Region[] OpencvConnectionScalar(byte[] mask, int width, int height, int connectivity, double distance)
    {
        int[] labels = new int[width * height];
        int count = connectivity == 4 ? CclBolelli4(mask, width, height, labels) : CclBolelli8(mask, width, height, labels);
        if (distance >= 2 && count > 2)
            count = SplitMergeDistance(labels, width, height, count, distance);
        return SplitLabelObjects(labels, width, height, count);
    }

    static int SplitComponents(byte[] mask, int width, int height, int connectivity, int[] labels)
    {
        int pixels = width * height;
        var parent = new int[pixels + 1];
        for (int i = 0; i <= pixels; i++)
            parent[i] = i;
        int next = 1;
        Array.Clear(labels);
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                if (mask[at] == 0)
                    continue;
                int best = 0;
                if (col > 0 && labels[at - 1] > 0)
                    best = labels[at - 1];
                if (row > 0 && labels[at - width] > 0)
                    best = SplitTake(parent, best, labels[at - width]);
                if (connectivity == 8 && row > 0 && col > 0 && labels[at - width - 1] > 0)
                    best = SplitTake(parent, best, labels[at - width - 1]);
                if (connectivity == 8 && row > 0 && col + 1 < width && labels[at - width + 1] > 0)
                    best = SplitTake(parent, best, labels[at - width + 1]);
                if (best == 0)
                {
                    labels[at] = next;
                    next++;
                }
                else
                    labels[at] = SplitFind(parent, best);
            }
        }
        var remap = new int[next];
        int assigned = 0;
        for (int i = 0; i < pixels; i++)
        {
            int label = labels[i];
            if (label <= 0)
                continue;
            int root = SplitFind(parent, label);
            if (remap[root] == 0)
                remap[root] = ++assigned;
            labels[i] = remap[root];
        }
        return assigned + 1;
    }

    static int SplitTake(int[] parent, int best, int other)
    {
        if (best == 0)
            return other;
        SplitUnionMin(parent, best, other);
        return best;
    }

    static int SplitFind(int[] parent, int index)
    {
        int root = index;
        while (parent[root] != root)
            root = parent[root];
        while (parent[index] != index)
        {
            int next = parent[index];
            parent[index] = root;
            index = next;
        }
        return root;
    }

    static void SplitUnionMin(int[] parent, int left, int right)
    {
        int rootLeft = SplitFind(parent, left);
        int rootRight = SplitFind(parent, right);
        if (rootLeft == rootRight)
            return;
        if (rootLeft < rootRight)
            parent[rootRight] = rootLeft;
        else
            parent[rootLeft] = rootRight;
    }

    static int SplitMergeDistance(int[] labels, int width, int height, int count, double distance)
    {
        int objects = count - 1;
        var parent = new int[objects];
        var boxes = new int[objects * 4];
        var maps = new float[objects][];
        for (int i = 0; i < objects; i++)
        {
            parent[i] = i;
            SplitLabelBox(labels, width, height, i + 1, boxes, i * 4);
        }
        int pixels = width * height;
        for (int left = 0; left < objects; left++)
        {
            for (int right = left + 1; right < objects; right++)
            {
                if (SplitFind(parent, left) == SplitFind(parent, right))
                    continue;
                if (!SplitBoxesWithin(boxes, left, right, distance))
                    continue;
                if (maps[left] == null)
                {
                    maps[left] = new float[pixels];
                    for (int pixel = 0; pixel < pixels; pixel++)
                        maps[left][pixel] = labels[pixel] == left + 1 ? 0f : float.MaxValue;
                    SplitChamfer(maps[left], width, height);
                }
                float nearest = float.MaxValue;
                for (int pixel = 0; pixel < pixels; pixel++)
                {
                    if (labels[pixel] == right + 1 && maps[left][pixel] < nearest)
                        nearest = maps[left][pixel];
                }
                if (nearest <= distance + 1e-3)
                    SplitUnionMin(parent, left, right);
            }
        }
        var remap = new int[count];
        int assigned = 0;
        for (int i = 0; i < objects; i++)
        {
            int root = SplitFind(parent, i);
            if (remap[root + 1] == 0)
                remap[root + 1] = ++assigned;
            remap[i + 1] = remap[root + 1];
        }
        for (int i = 0; i < pixels; i++)
        {
            if (labels[i] > 0)
                labels[i] = remap[labels[i]];
        }
        return assigned + 1;
    }

    static void SplitLabelBox(int[] labels, int width, int height, int label, int[] boxes, int at)
    {
        int column1 = width, row1 = height, column2 = -1, row2 = -1;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                if (labels[row * width + col] != label)
                    continue;
                if (col < column1) column1 = col;
                if (col > column2) column2 = col;
                if (row < row1) row1 = row;
                if (row > row2) row2 = row;
            }
        }
        boxes[at] = column1;
        boxes[at + 1] = row1;
        boxes[at + 2] = column2;
        boxes[at + 3] = row2;
    }

    static bool SplitBoxesWithin(int[] boxes, int left, int right, double distance)
    {
        int leftC1 = boxes[left * 4], leftR1 = boxes[left * 4 + 1], leftC2 = boxes[left * 4 + 2], leftR2 = boxes[left * 4 + 3];
        int rightC1 = boxes[right * 4], rightR1 = boxes[right * 4 + 1], rightC2 = boxes[right * 4 + 2], rightR2 = boxes[right * 4 + 3];
        double gapX = 0;
        double gapY = 0;
        if (leftC2 < rightC1)
            gapX = rightC1 - leftC2;
        else if (rightC2 < leftC1)
            gapX = leftC1 - rightC2;
        if (leftR2 < rightR1)
            gapY = rightR1 - leftR2;
        else if (rightR2 < leftR1)
            gapY = leftR1 - rightR2;
        return Math.Sqrt(gapX * gapX + gapY * gapY) <= distance;
    }

    static void SplitChamfer(float[] dist, int width, int height)
    {
        const float orthogonal = 1f;
        const float diagonal = 1.4f;
        const float knight = 2.1969f;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                float value = dist[row * width + col];
                value = SegmentChamferTake(dist, width, height, row, col - 1, value, orthogonal);
                value = SegmentChamferTake(dist, width, height, row, col - 2, value, orthogonal + orthogonal);
                value = SegmentChamferTake(dist, width, height, row - 1, col, value, orthogonal);
                value = SegmentChamferTake(dist, width, height, row - 1, col - 1, value, diagonal);
                value = SegmentChamferTake(dist, width, height, row - 1, col + 1, value, diagonal);
                value = SegmentChamferTake(dist, width, height, row - 1, col - 2, value, knight);
                value = SegmentChamferTake(dist, width, height, row - 1, col + 2, value, knight);
                value = SegmentChamferTake(dist, width, height, row - 2, col - 1, value, knight);
                value = SegmentChamferTake(dist, width, height, row - 2, col + 1, value, knight);
                dist[row * width + col] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int col = width - 1; col >= 0; col--)
            {
                float value = dist[row * width + col];
                value = SegmentChamferTake(dist, width, height, row, col + 1, value, orthogonal);
                value = SegmentChamferTake(dist, width, height, row, col + 2, value, orthogonal + orthogonal);
                value = SegmentChamferTake(dist, width, height, row + 1, col, value, orthogonal);
                value = SegmentChamferTake(dist, width, height, row + 1, col + 1, value, diagonal);
                value = SegmentChamferTake(dist, width, height, row + 1, col - 1, value, diagonal);
                value = SegmentChamferTake(dist, width, height, row + 1, col + 2, value, knight);
                value = SegmentChamferTake(dist, width, height, row + 1, col - 2, value, knight);
                value = SegmentChamferTake(dist, width, height, row + 2, col + 1, value, knight);
                value = SegmentChamferTake(dist, width, height, row + 2, col - 1, value, knight);
                dist[row * width + col] = value;
            }
        }
    }

    static float SegmentChamferTake(float[] dist, int width, int height, int row, int column, float value, float step)
    {
        if ((uint)row >= (uint)height || (uint)column >= (uint)width)
            return value;
        float candidate = dist[row * width + column] + step;
        return candidate < value ? candidate : value;
    }

    static int WatershedMarkersScalar(byte[] gray, byte[]? domain, int width, int height, int[] markers)
    {
        var minima = new byte[width * height];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                bool inside = domain == null || domain[at] != 0;
                minima[at] = inside && gray[at] == SplitErode3(gray, width, height, row, col) ? (byte)1 : (byte)0;
            }
        }
        int count = CclBolelli8(minima, width, height, markers);
        SplitWatershed(gray, markers, width, height);
        if (domain != null)
        {
            for (int i = 0; i < markers.Length; i++)
            {
                if (domain[i] == 0)
                    markers[i] = 0;
            }
        }
        return count;
    }

    static byte SplitErode3(byte[] gray, int width, int height, int row, int col)
    {
        byte value = gray[row * width + col];
        for (int drow = -1; drow <= 1; drow++)
        {
            int rr = row + drow;
            if ((uint)rr >= (uint)height)
                continue;
            for (int dcol = -1; dcol <= 1; dcol++)
            {
                int cc = col + dcol;
                if ((uint)cc >= (uint)width)
                    continue;
                byte sample = gray[rr * width + cc];
                if (sample < value)
                    value = sample;
            }
        }
        return value;
    }

    static void SplitWatershed(byte[] gray, int[] markers, int width, int height)
    {
        const int inQueue = -2;
        const int line = -1;
        for (int col = 0; col < width; col++)
        {
            markers[col] = line;
            markers[(height - 1) * width + col] = line;
        }
        var queues = new Queue<int>[256];
        for (int i = 0; i < queues.Length; i++)
            queues[i] = new Queue<int>();
        for (int row = 1; row < height - 1; row++)
        {
            markers[row * width] = line;
            markers[row * width + width - 1] = line;
            for (int col = 1; col < width - 1; col++)
            {
                int at = row * width + col;
                if (markers[at] < 0)
                    markers[at] = 0;
                if (markers[at] != 0)
                    continue;
                if (!(markers[at - 1] > 0 || markers[at + 1] > 0 || markers[at - width] > 0 || markers[at + width] > 0))
                    continue;
                int best = 256;
                if (markers[at - 1] > 0)
                    best = Math.Abs(gray[at] - gray[at - 1]);
                if (markers[at + 1] > 0)
                    best = Math.Min(best, Math.Abs(gray[at] - gray[at + 1]));
                if (markers[at - width] > 0)
                    best = Math.Min(best, Math.Abs(gray[at] - gray[at - width]));
                if (markers[at + width] > 0)
                    best = Math.Min(best, Math.Abs(gray[at] - gray[at + width]));
                queues[best].Enqueue(at);
                markers[at] = inQueue;
            }
        }
        int active = 0;
        while (active < 256 && queues[active].Count == 0)
            active++;
        if (active == 256)
            return;
        int[] delta = { -1, 1, -width, width };
        while (true)
        {
            if (queues[active].Count == 0)
            {
                int nextQueue = active + 1;
                while (nextQueue < 256 && queues[nextQueue].Count == 0)
                    nextQueue++;
                if (nextQueue == 256)
                    break;
                active = nextQueue;
            }
            int at = queues[active].Dequeue();
            int lab = 0;
            foreach (int step in delta)
            {
                int neighbor = markers[at + step];
                if (neighbor <= 0)
                    continue;
                if (lab == 0)
                    lab = neighbor;
                else if (neighbor != lab)
                    lab = line;
            }
            if (lab == 0)
                throw new InvalidOperationException("分水嶺遇到沒有盆地的像素");
            markers[at] = lab;
            if (lab == line)
                continue;
            foreach (int step in delta)
            {
                int next = at + step;
                if (markers[next] != 0)
                    continue;
                int diff = Math.Abs(gray[at] - gray[next]);
                queues[diff].Enqueue(next);
                if (diff < active)
                    active = diff;
                markers[next] = inQueue;
            }
        }
    }

    static void MergeBasinsScalar(int[] markers, byte[] gray, int width, int height, int count, double threshold)
    {
        var parent = new int[count];
        var mins = new int[count];
        for (int i = 0; i < count; i++)
        {
            parent[i] = i;
            mins[i] = 255;
        }
        int[] source = (int[])markers.Clone();
        for (int i = 0; i < source.Length; i++)
        {
            int label = source[i];
            if (label > 0 && label < count && gray[i] < mins[label])
                mins[label] = gray[i];
        }
        int[][] shifts =
        {
            new[] { -1, -1 }, new[] { -1, 0 }, new[] { -1, 1 }, new[] { 0, 1 },
            new[] { 1, 1 }, new[] { 1, 0 }, new[] { 1, -1 }, new[] { 0, -1 },
        };
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                if (source[at] != -1)
                    continue;
                var labels = new List<int>();
                foreach (int[] shift in shifts)
                {
                    int rr = row + shift[0];
                    int cc = col + shift[1];
                    if ((uint)rr >= (uint)height || (uint)cc >= (uint)width)
                        continue;
                    int value = source[rr * width + cc];
                    if (value > 0 && !labels.Contains(value))
                        labels.Add(value);
                }
                if (labels.Count < 2)
                    continue;
                labels.Sort();
                for (int i = 0; i < labels.Count; i++)
                {
                    for (int j = i + 1; j < labels.Count; j++)
                    {
                        int left = labels[i];
                        int right = labels[j];
                        int floor = Math.Min(mins[left], mins[right]);
                        if (gray[at] - floor < threshold)
                            parent[SplitFind(parent, right)] = SplitFind(parent, left);
                    }
                }
            }
        }
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                if (source[at] != -1)
                    continue;
                int best = 0;
                foreach (int[] shift in shifts)
                {
                    int rr = row + shift[0];
                    int cc = col + shift[1];
                    if ((uint)rr >= (uint)height || (uint)cc >= (uint)width)
                        continue;
                    int value = source[rr * width + cc];
                    if (value <= 0)
                        continue;
                    if (best == 0 || mins[value] < mins[best] || (mins[value] == mins[best] && value < best))
                        best = value;
                }
                if (best > 0)
                    markers[at] = best;
            }
        }
        for (int i = 0; i < markers.Length; i++)
        {
            int label = markers[i];
            if (label > 0 && label < count)
                markers[i] = SplitFind(parent, label);
        }
    }

    static (Region[] Basins, Region Lines) SplitBasins(int[] markers, int width, int height, int count)
    {
        var basins = new List<Region>();
        for (int label = 1; label < count; label++)
        {
            Region piece = SplitLabelRegion(markers, width, height, label);
            if (piece.Rows.Length > 0)
                basins.Add(piece);
        }
        return (basins.ToArray(), SplitLabelRegion(markers, width, height, -1));
    }

    static Region[] SplitPositive(int[] markers, int width, int height)
    {
        var labels = new SortedSet<int>();
        foreach (int label in markers)
        {
            if (label > 0)
                labels.Add(label);
        }
        var objects = new List<Region>();
        foreach (int label in labels)
        {
            Region piece = SplitLabelRegion(markers, width, height, label);
            if (piece.Rows.Length > 0)
                objects.Add(piece);
        }
        return objects.ToArray();
    }

    static Region[] SplitLabelObjects(int[] labels, int width, int height, int count)
    {
        var objects = new List<Region>();
        for (int label = 1; label < count; label++)
        {
            Region piece = SplitLabelRegion(labels, width, height, label);
            if (piece.Rows.Length > 0)
                objects.Add(piece);
        }
        return objects.ToArray();
    }

    static Region SplitLabelRegion(int[] labels, int width, int height, int label)
    {
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int row = 0; row < height; row++)
        {
            int col = 0;
            while (col < width)
            {
                while (col < width && labels[row * width + col] != label)
                    col++;
                int start = col;
                while (col < width && labels[row * width + col] == label)
                    col++;
                if (col > start)
                {
                    rows.Add(row);
                    columns.Add(start);
                    lengths.Add(col - start);
                }
            }
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }
}
