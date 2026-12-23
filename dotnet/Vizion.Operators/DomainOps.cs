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

    public static ImageBuffer ChangeDomain(ImageBuffer image, Region region) => Restrict(image, region, replace: true);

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
        int rowBytes = width * image.Channels;
        for (int row = 0; row < height; row++)
        {
            int source = ((top + row) * image.Width + left) * image.Channels;
            Buffer.BlockCopy(image.Pixels, source, pixels, row * rowBytes, rowBytes);
        }
        Region? domain = image.Domain == null ? null : CropRuns(image.Domain, top, left, bottom, right, width, height);
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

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
        else
        {
            int offset = (row * image.Width + column) * 3;
            pixels[offset] = pixels[offset + 1] = pixels[offset + 2] = (byte)value;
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
}
