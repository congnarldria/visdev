namespace Vizion;

public static partial class Operators
{
    public static ImageBuffer Constant(int width, int height)
    {
        if (width < 1 || height < 1)
            throw new ArgumentOutOfRangeException(nameof(width), "寬高至少要 1");
        return ImageBuffer.Wrap(width, height, 1, new byte[width * height]);
    }

    public static ImageBuffer Proto(ImageBuffer image, int gray)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int value = ClampByte(gray);
        var pixels = new byte[image.Pixels.Length];
        for (int i = 0; i < pixels.Length; i++)
            pixels[i] = (byte)value;
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels);
    }

    /// <summary>像素不會被裁掉。已經有定義域時會和這個區域取交集；change_domain 才是整段換掉。定義域以外之後不會被 threshold 使用，顯示時也會變暗。</summary>
    /// <remarks>用區域限制影像</remarks>
    /// <example>
    /// <code>Vizion.reduce_domain (Image, Region, ImageReduced)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="region">要留下的範圍。</param>
    /// <returns>套上定義域的影像。像素不裁掉。已有定義域時取交集。</returns>
    public static ImageBuffer ReduceDomain(ImageBuffer image, Region region) => Restrict(image, region, replace: false);

    /// <summary>像素不會被裁掉。已經有定義域時會和這個區域取交集；change_domain 才是整段換掉。定義域以外之後不會被 threshold 使用，顯示時也會變暗。</summary>
    /// <remarks>用區域限制影像</remarks>
    /// <example>
    /// <code>Vizion.reduce_domain (Image, Region, ImageReduced)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="regions">要留下的範圍。先合併成一個區域。</param>
    /// <returns>套上定義域的影像。像素不裁掉。</returns>
    public static ImageBuffer ReduceDomain(ImageBuffer image, IReadOnlyList<Region> regions) => Restrict(image, Union(regions), replace: false);

    /// <summary>直接換成這個區域，不和舊的定義域做交集。reduce_domain 會和現有定義域取交集。</summary>
    /// <remarks>換成新的定義域</remarks>
    /// <example>
    /// <code>Vizion.change_domain (Image, Region, ImageNew)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="region">新的定義域。</param>
    /// <returns>換過定義域的影像。</returns>
    public static ImageBuffer ChangeDomain(ImageBuffer image, Region region) => Restrict(image, region, replace: true);

    /// <summary>直接換成這個區域，不和舊的定義域做交集。</summary>
    /// <remarks>換成新的定義域</remarks>
    /// <example>
    /// <code>Vizion.change_domain (Image, Region, ImageNew)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="regions">新的定義域。先合併成一個區域。</param>
    /// <returns>換過定義域的影像。</returns>
    public static ImageBuffer ChangeDomain(ImageBuffer image, IReadOnlyList<Region> regions) => Restrict(image, Union(regions), replace: true);

    /// <summary>沒有做過 reduce_domain 時，domain 就是整張影像。</summary>
    /// <remarks>取得 domain</remarks>
    /// <example>
    /// <code>Vizion.get_domain (Image, Domain)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <returns>影像定義域區域。</returns>
    public static Region GetDomain(ImageBuffer image) => DomainOf(image);

    public static Region DomainOf(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (image.Domain != null)
            return image.Domain;
        return Rectangle(0, 0, image.Height - 1, image.Width - 1);
    }

    /// <summary>座標和 HALCON 一樣含頭含尾。超出影像的部分會被夾住。</summary>
    /// <remarks>用矩形裁切</remarks>
    /// <example>
    /// <code>Vizion.crop_rectangle1 (Image, ImagePart, 0, 0, 100, 100)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row1">上邊界，含。</param>
    /// <param name="column1">左邊界，含。</param>
    /// <param name="row2">下邊界，含。</param>
    /// <param name="column2">右邊界，含。</param>
    /// <returns>裁切後的影像。</returns>
    public static ImageBuffer CropRectangle1(ImageBuffer image, int row1, int column1, int row2, int column2) =>
        Crop(image, row1, column1, row2, column2);

    /// <summary>像素不變，只拿掉 reduce_domain 或 change_domain 設過的範圍。</summary>
    /// <remarks>恢復整張定義域</remarks>
    /// <example>
    /// <code>Vizion.full_domain (Image, ImageFull)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <returns>定義域恢復成整張圖的影像。</returns>
    public static ImageBuffer FullDomain(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, CopyPixels(image), null);
    }

    /// <summary>沒有限制定義域時，結果就是原圖。定義域是空的會失敗。</summary>
    /// <remarks>裁切到定義域</remarks>
    /// <example>
    /// <code>Vizion.crop_domain (Image, ImagePart)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <returns>外接框裁到定義域的影像。</returns>
    public static ImageBuffer CropDomain(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (image.Domain == null)
            return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, CopyPixels(image), null);
        if (!NativeCore.TryBounds(image.Domain, out int row1, out int column1, out int row2, out int column2))
        {
            var boxes = Bounds(image.Domain);
            if (boxes.Length == 0)
                throw new ArgumentException("定義域是空的");
            row1 = boxes[0].Row1;
            column1 = boxes[0].Column1;
            row2 = boxes[0].Row2;
            column2 = boxes[0].Column2;
        }
        return Crop(image, row1, column1, row2, column2);
    }

    public static ImageBuffer Crop(ImageBuffer image, int row1, int column1, int row2, int column2)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int top = Math.Max(0, row1);
        int left = Math.Max(0, column1);
        int bottom = Math.Min(image.Height - 1, row2);
        int right = Math.Min(image.Width - 1, column2);
        if (bottom < top || right < left)
            throw new ArgumentException("裁切範圍是空的");
        int height = bottom - top + 1;
        int width = right - left + 1;
        var pixels = new byte[height * width * image.Channels];
        if (!NativeCore.TryCropImage(image.Pixels, image.Width, image.Height, image.Channels, top, left, width, height, pixels))
        {
            int rowBytes = width * image.Channels;
            for (int row = 0; row < height; row++)
            {
                int source = ((top + row) * image.Width + left) * image.Channels;
                Buffer.BlockCopy(image.Pixels, source, pixels, row * rowBytes, rowBytes);
            }
        }
        Region? domain = image.Domain == null ? null : CropRuns(image.Domain, top, left, bottom, right, width, height);
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

    /// <summary>矩形必須完全落在影像裡，所以結果的寬高就是指定的寬高。crop_rectangle1 是用兩個對角。</summary>
    /// <remarks>依寬高裁切</remarks>
    /// <example>
    /// <code>Vizion.crop_part (Image, ImagePart, 0, 0, 10, 8)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row">左上角的列。</param>
    /// <param name="column">左上角的行。</param>
    /// <param name="width">寬度。</param>
    /// <param name="height">高度。</param>
    /// <returns>裁切後的影像。</returns>
    public static ImageBuffer CropPart(ImageBuffer image, int row, int column, int width, int height)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentOutOfRangeException(nameof(width), "寬高至少要 1");
        if (row < 0 || column < 0 || row + height > image.Height || column + width > image.Width)
            throw new ArgumentException("裁切範圍超出影像");
        return Crop(image, row, column, row + height - 1, column + width - 1);
    }

    /// <summary>四個數是要去掉的像素。沒有限制定義域時，就從整張圖的四邊裁。裁完沒有像素會失敗。</summary>
    /// <remarks>依定義域四周裁掉一圈</remarks>
    /// <example>
    /// <code>Vizion.crop_domain_rel (Image, ImagePart, 1, 1, 1, 1)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="top">上面去掉幾列。</param>
    /// <param name="bottom">下面去掉幾列。</param>
    /// <param name="left">左邊去掉幾行。</param>
    /// <param name="right">右邊去掉幾行。</param>
    /// <returns>裁完的影像。</returns>
    public static ImageBuffer CropDomainRel(ImageBuffer image, int top, int bottom, int left, int right)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (top < 0 || bottom < 0 || left < 0 || right < 0)
            throw new ArgumentException("要去掉的圈不能是負的");
        int row1;
        int column1;
        int row2;
        int column2;
        if (image.Domain == null)
        {
            row1 = 0;
            column1 = 0;
            row2 = image.Height - 1;
            column2 = image.Width - 1;
        }
        else if (!NativeCore.TryBounds(image.Domain, out row1, out column1, out row2, out column2))
        {
            var boxes = Bounds(image.Domain);
            if (boxes.Length == 0)
                throw new ArgumentException("定義域是空的");
            row1 = boxes[0].Row1;
            column1 = boxes[0].Column1;
            row2 = boxes[0].Row2;
            column2 = boxes[0].Column2;
        }
        row1 += top;
        row2 -= bottom;
        column1 += left;
        column2 -= right;
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("裁完沒有像素");
        return Crop(image, row1, column1, row2, column2);
    }

    /// <summary>矩形含邊界，而且會和原本的定義域取交集。矩形外的像素還在，只是不屬於定義域。</summary>
    /// <remarks>把定義域收成一個矩形</remarks>
    /// <example>
    /// <code>Vizion.rectangle1_domain (Image, ImageReduced, 1, 1, 4, 5)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row1">上。</param>
    /// <param name="column1">左。</param>
    /// <param name="row2">下。</param>
    /// <param name="column2">右。</param>
    /// <returns>定義域變成這個矩形的影像。</returns>
    public static ImageBuffer Rectangle1Domain(ImageBuffer image, int row1, int column1, int row2, int column2)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("矩形座標不正確");
        int top = Math.Min(Math.Max(row1, 0), image.Height);
        int bottom = Math.Min(Math.Max(row2, -1), image.Height - 1);
        int left = Math.Min(Math.Max(column1, 0), image.Width);
        int right = Math.Min(Math.Max(column2, -1), image.Width - 1);
        Region window = bottom >= top && right >= left
            ? Rectangle(image, top, left, bottom, right)
            : new Region(image.Width, image.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        return ReduceDomain(image, window);
    }

    /// <summary>多個物件先合成一塊。灰階超出 0 到 255 會被截掉。畫布沿用區域的寬高。</summary>
    /// <remarks>把區域畫成影像</remarks>
    /// <example>
    /// <code>Vizion.region_to_bin (Region, BinImage, 255, 0)</code>
    /// </example>
    /// <param name="region">前景區域。</param>
    /// <param name="foregroundGray">區域裡的灰階。</param>
    /// <param name="backgroundGray">區域外的灰階。</param>
    /// <returns>二值影像。</returns>
    public static ImageBuffer RegionToBin(Region region, int foregroundGray, int backgroundGray)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        var pixels = new byte[region.Width * region.Height];
        int foreground = ClampByte(foregroundGray);
        int background = ClampByte(backgroundGray);
        if (!NativeCore.TryRegionToBin(region, pixels, foreground, background))
        {
            for (int i = 0; i < pixels.Length; i++)
                pixels[i] = (byte)background;
            for (int i = 0; i < region.Rows.Length; i++)
            {
                int offset = region.Rows[i] * region.Width + region.Columns[i];
                for (int column = 0; column < region.Lengths[i]; column++)
                    pixels[offset + column] = (byte)foreground;
            }
        }
        return ImageBuffer.Wrap(region.Width, region.Height, 1, pixels);
    }

    public static ImageBuffer RegionToBin(IReadOnlyList<Region> regions, int foregroundGray, int backgroundGray) =>
        RegionToBin(Union(regions), foregroundGray, backgroundGray);

    /// <summary>畫布沿用區域的寬高，不另外指定。距離超過 255 會截成 255。多個物件先合成一塊。這是 OpenCV 的距離轉換。</summary>
    /// <remarks>算到區域邊界的距離</remarks>
    /// <example>
    /// <code>Vizion.distance_transform (Region, Distance, 'euclidean', 'true')</code>
    /// </example>
    /// <param name="region">前景區域。</param>
    /// <param name="metric">euclidean、city-block 或 chessboard。</param>
    /// <param name="foreground">true 時區域是距離 0，false 時量區域到背景的距離。</param>
    /// <returns>距離影像。</returns>
    public static ImageBuffer DistanceTransform(Region region, string metric, string foreground)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        string kind = (metric ?? "").Trim().Trim('\'').ToLowerInvariant();
        int code = kind switch
        {
            "euclidean" => 0,
            "city-block" => 1,
            "chessboard" => 2,
            _ => throw new ArgumentException("Metric 只能是 euclidean、city-block 或 chessboard"),
        };
        string near = (foreground ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (near != "true" && near != "false")
            throw new ArgumentException("Foreground 只能是 true 或 false");
        var pixels = new byte[region.Width * region.Height];
        if (!NativeCore.TryDistanceTransform(region, code, near == "true", pixels))
            DistanceFallback(region, code, near == "true", pixels);
        return ImageBuffer.Wrap(region.Width, region.Height, 1, pixels);
    }

    public static ImageBuffer DistanceTransform(IReadOnlyList<Region> regions, string metric, string foreground) =>
        DistanceTransform(Union(regions), metric, foreground);

    public static ImageBuffer SetGray(ImageBuffer image, int row, int column, int gray)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (row < 0 || column < 0 || row >= image.Height || column >= image.Width)
            throw new ArgumentOutOfRangeException(nameof(row), "座標超出影像");
        var pixels = CopyPixels(image);
        int value = ClampByte(gray);
        if (image.Channels == 1)
            pixels[row * image.Width + column] = (byte)value;
        else if (image.Channels == 3)
        {
            int offset = (row * image.Width + column) * 3;
            pixels[offset] = pixels[offset + 1] = pixels[offset + 2] = (byte)value;
        }
        else
        {
            int offset = (row * image.Width + column) * image.Channels;
            for (int channel = 0; channel < image.Channels; channel++)
                pixels[offset + channel] = (byte)value;
        }
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels, image.Domain);
    }

    /// <summary>區域和影像的寬高要相同。margin 用一像素的外框。</summary>
    /// <remarks>把區域畫進影像</remarks>
    /// <example>
    /// <code>Vizion.paint_region (Region, Image, ImageResult, 255, 'fill')</code>
    /// </example>
    /// <param name="region">要畫的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="gray">填入的灰階。</param>
    /// <param name="mode">fill 填滿，margin 只畫邊。</param>
    /// <returns>畫過區域的影像。</returns>
    public static ImageBuffer Paint(Region region, ImageBuffer image, int gray, string mode) =>
        Paint(new[] { region }, image, gray, mode, respectDomain: false);

    public static ImageBuffer Paint(IReadOnlyList<Region> regions, ImageBuffer image, int gray, string mode) =>
        Paint(regions, image, gray, mode, respectDomain: false);

    /// <summary>和 paint_region 一樣填色，但定義域外面不改。結果的定義域維持原樣。沒有定義域時就整張畫。</summary>
    /// <remarks>只在定義域裡塗色</remarks>
    /// <example>
    /// <code>Vizion.overpaint_region (Region, Image, ImageResult, 200, 'fill')</code>
    /// </example>
    /// <param name="region">要畫上去的區域。</param>
    /// <param name="image">底圖。</param>
    /// <param name="gray">填入的灰階。</param>
    /// <param name="mode">fill 填滿，margin 只畫邊。</param>
    /// <returns>畫完的影像。</returns>
    public static ImageBuffer Overpaint(Region region, ImageBuffer image, int gray, string mode) =>
        Paint(new[] { region }, image, gray, mode, respectDomain: true);

    public static ImageBuffer Overpaint(IReadOnlyList<Region> regions, ImageBuffer image, int gray, string mode) =>
        Paint(regions, image, gray, mode, respectDomain: true);

    static ImageBuffer Restrict(ImageBuffer image, Region region, bool replace)
    {
        if (image == null || region == null)
            throw new ArgumentNullException(nameof(image));
        if (image.Width != region.Width || image.Height != region.Height)
            throw new ArgumentException("影像和區域的尺寸不同");
        Region domain = replace || image.Domain == null ? region : Intersection(image.Domain, region);
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, CopyPixels(image), domain);
    }

    static ImageBuffer Paint(IReadOnlyList<Region> regions, ImageBuffer image, int gray, string mode, bool respectDomain)
    {
        if (regions == null || regions.Count == 0 || image == null)
            throw new ArgumentNullException(nameof(image));
        if (regions[0].Width != image.Width || regions[0].Height != image.Height)
            throw new ArgumentException("區域和影像的尺寸要相同");
        string kind = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind != "fill" && kind != "margin")
            throw new ArgumentException("Type 只能是 fill 或 margin");
        Region area = regions.Count == 1 ? regions[0] : Union(regions);
        if (respectDomain && image.Domain != null)
            area = Intersection(area, image.Domain);
        bool margin = kind == "margin";
        var pixels = CopyPixels(image);
        int value = ClampByte(gray);
        if (NativeCore.TryPaintRegionRuns(pixels, image.Width, image.Height, image.Channels, area, value, margin))
            return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels, image.Domain);
        Region paintArea = margin ? Outline(area) : area;
        for (int i = 0; i < paintArea.Rows.Length; i++)
        {
            int row = paintArea.Rows[i];
            int start = paintArea.Columns[i];
            int length = paintArea.Lengths[i];
            if (image.Channels == 1)
            {
                int offset = row * image.Width + start;
                for (int column = 0; column < length; column++)
                    pixels[offset + column] = (byte)value;
            }
            else
            {
                int offset = (row * image.Width + start) * 3;
                for (int column = 0; column < length; column++)
                {
                    pixels[offset + column * 3] = (byte)value;
                    pixels[offset + column * 3 + 1] = (byte)value;
                    pixels[offset + column * 3 + 2] = (byte)value;
                }
            }
        }
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels, image.Domain);
    }

    static Region Outline(Region region)
    {
        if (region.Rows.Length == 0)
            return region;
        var mask = new byte[region.Width * region.Height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * region.Width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
                mask[offset + column] = 1;
        }
        var runs = new List<(int Row, int Start, int End)>();
        int width = region.Width;
        int height = region.Height;
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                if (!Edge(mask, width, height, row, column))
                {
                    column++;
                    continue;
                }
                int start = column;
                column++;
                while (column < width && Edge(mask, width, height, row, column))
                    column++;
                runs.Add((row, start, column - 1));
            }
        }
        var rows = new int[runs.Count];
        var columns = new int[runs.Count];
        var lengths = new int[runs.Count];
        for (int i = 0; i < runs.Count; i++)
        {
            rows[i] = runs[i].Row;
            columns[i] = runs[i].Start;
            lengths[i] = runs[i].End - runs[i].Start + 1;
        }
        return new Region(width, height, rows, columns, lengths);
    }

    static bool Edge(byte[] mask, int width, int height, int row, int column)
    {
        int index = row * width + column;
        if (mask[index] == 0)
            return false;
        if (row == 0 || mask[index - width] == 0)
            return true;
        if (row == height - 1 || mask[index + width] == 0)
            return true;
        if (column == 0 || mask[index - 1] == 0)
            return true;
        if (column == width - 1 || mask[index + 1] == 0)
            return true;
        return false;
    }

    static Region CropRuns(Region domain, int top, int left, int bottom, int right, int width, int height)
    {
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int i = 0; i < domain.Rows.Length; i++)
        {
            int row = domain.Rows[i];
            if (row < top || row > bottom)
                continue;
            int start = Math.Max(domain.Columns[i], left);
            int end = Math.Min(domain.Columns[i] + domain.Lengths[i] - 1, right);
            if (start > end)
                continue;
            rows.Add(row - top);
            columns.Add(start - left);
            lengths.Add(end - start + 1);
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }

    static byte[] CopyPixels(ImageBuffer image)
    {
        var copy = new byte[image.Pixels.Length];
        Buffer.BlockCopy(image.Pixels, 0, copy, 0, copy.Length);
        return copy;
    }

    static int ClampByte(int value)
    {
        if (value < 0)
            return 0;
        if (value > 255)
            return 255;
        return value;
    }

    static void DistanceFallback(Region region, int metric, bool foreground, byte[] pixels)
    {
        int width = region.Width;
        int height = region.Height;
        var mask = new byte[width * height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int offset = region.Rows[i] * width + region.Columns[i];
            for (int column = 0; column < region.Lengths[i]; column++)
                mask[offset + column] = 1;
        }
        var dist = new float[mask.Length];
        int seeds = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            bool on = mask[i] != 0;
            bool seed = foreground ? on : !on;
            dist[i] = seed ? 0f : 1e12f;
            if (seed)
                seeds++;
        }
        if (seeds == 0)
        {
            for (int i = 0; i < pixels.Length; i++)
                pixels[i] = 255;
            return;
        }
        if (metric == 1)
            CityDistance(dist, width, height);
        else if (metric == 2)
            ChessDistance(dist, width, height);
        else
            EuclidDistance(dist, width, height);
        for (int i = 0; i < dist.Length; i++)
        {
            float value = dist[i];
            if (!(value > 0f))
                pixels[i] = 0;
            else if (value >= 255f)
                pixels[i] = 255;
            else
                pixels[i] = (byte)Math.Min(255, (int)(value + 0.5f));
        }
    }

    static void CityDistance(float[] dist, int width, int height)
    {
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = dist[row * width + column];
                if (column > 0)
                    value = Math.Min(value, dist[row * width + column - 1] + 1f);
                if (row > 0)
                    value = Math.Min(value, dist[(row - 1) * width + column] + 1f);
                dist[row * width + column] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
            {
                float value = dist[row * width + column];
                if (column + 1 < width)
                    value = Math.Min(value, dist[row * width + column + 1] + 1f);
                if (row + 1 < height)
                    value = Math.Min(value, dist[(row + 1) * width + column] + 1f);
                dist[row * width + column] = value;
            }
        }
    }

    static void ChessDistance(float[] dist, int width, int height)
    {
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = dist[row * width + column];
                if (column > 0)
                    value = Math.Min(value, dist[row * width + column - 1] + 1f);
                if (row > 0)
                {
                    value = Math.Min(value, dist[(row - 1) * width + column] + 1f);
                    if (column > 0)
                        value = Math.Min(value, dist[(row - 1) * width + column - 1] + 1f);
                    if (column + 1 < width)
                        value = Math.Min(value, dist[(row - 1) * width + column + 1] + 1f);
                }
                dist[row * width + column] = value;
            }
        }
        for (int row = height - 1; row >= 0; row--)
        {
            for (int column = width - 1; column >= 0; column--)
            {
                float value = dist[row * width + column];
                if (column + 1 < width)
                    value = Math.Min(value, dist[row * width + column + 1] + 1f);
                if (row + 1 < height)
                {
                    value = Math.Min(value, dist[(row + 1) * width + column] + 1f);
                    if (column + 1 < width)
                        value = Math.Min(value, dist[(row + 1) * width + column + 1] + 1f);
                    if (column > 0)
                        value = Math.Min(value, dist[(row + 1) * width + column - 1] + 1f);
                }
                dist[row * width + column] = value;
            }
        }
    }

    static void EuclidDistance(float[] dist, int width, int height)
    {
        int n = Math.Max(width, height);
        var column = new float[n];
        var work = new float[n];
        var envelope = new float[n + 1];
        var sites = new int[n];
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
                column[y] = dist[y * width + x];
            Distance1D(column, height, work, sites, envelope);
            for (int y = 0; y < height; y++)
                dist[y * width + x] = work[y];
        }
        for (int y = 0; y < height; y++)
        {
            Distance1D(dist.AsSpan(y * width, width), width, work, sites, envelope);
            for (int x = 0; x < width; x++)
                dist[y * width + x] = work[x];
        }
        for (int i = 0; i < dist.Length; i++)
            dist[i] = MathF.Sqrt(dist[i]);
    }

    static void Distance1D(ReadOnlySpan<float> f, int n, float[] d, int[] v, float[] z)
    {
        int k = 0;
        v[0] = 0;
        z[0] = -1e20f;
        z[1] = 1e20f;
        for (int q = 1; q < n; q++)
        {
            int r = v[k];
            float s = ((f[q] + q * q) - (f[r] + r * r)) / (2f * (q - r));
            while (s <= z[k])
            {
                k--;
                r = v[k];
                s = ((f[q] + q * q) - (f[r] + r * r)) / (2f * (q - r));
            }
            k++;
            v[k] = q;
            z[k] = s;
            z[k + 1] = 1e20f;
        }
        k = 0;
        for (int q = 0; q < n; q++)
        {
            while (z[k + 1] < q)
                k++;
            int r = v[k];
            d[q] = (q - r) * (q - r) + f[r];
        }
    }

    static void Distance1D(float[] f, int n, float[] d, int[] v, float[] z) =>
        Distance1D(f.AsSpan(0, n), n, d, v, z);
}
