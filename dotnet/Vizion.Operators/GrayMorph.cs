namespace Vizion;

public static partial class Operators
{
    /// <summary>灰階矩形侵蝕。每個像素換成遮罩裡最暗的值。原點在 k/2，偶數不補成奇數。圖外當成 255。</summary>
    public static ImageBuffer GrayErosion(ImageBuffer image, int maskHeight, int maskWidth)
    {
        if (maskHeight < 1 || maskWidth < 1)
            throw new ArgumentOutOfRangeException(nameof(maskHeight), "遮罩至少要 1x1");
        return ApplyRectangle(image, maskHeight, maskWidth, dark: true);
    }

    /// <summary>灰階矩形膨脹。每個像素換成遮罩裡最亮的值。原點在 k/2。圖外當成 0。</summary>
    public static ImageBuffer GrayDilation(ImageBuffer image, int maskHeight, int maskWidth)
    {
        if (maskHeight < 1 || maskWidth < 1)
            throw new ArgumentOutOfRangeException(nameof(maskWidth), "遮罩至少要 1x1");
        return ApplyRectangle(image, maskHeight, maskWidth, dark: false);
    }

    /// <summary>灰階圓形侵蝕。半徑 1 是十字。圖外當成 255。</summary>
    public static ImageBuffer GrayErosionCircle(ImageBuffer image, int radius) =>
        ApplyCircle(image, radius, dark: true);

    /// <summary>灰階圓形膨脹。半徑 1 是十字。圖外當成 0。</summary>
    public static ImageBuffer GrayDilationCircle(ImageBuffer image, int radius) =>
        ApplyCircle(image, radius, dark: false);

    /// <summary>實心圓裡取最暗的灰階。半徑會四捨五入。定義域外先當成 255，結果再清成 0。彩色每個通道各自做。</summary>
    /// <remarks>灰階圓形侵蝕。把暗部往外擴。</remarks>
    /// <example>
    /// <code>Vizion.gray_erosion_circle (Image, ImageMorph, 2)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="radius">圓形遮罩半徑。</param>
    /// <returns>侵蝕後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayErosionCircleImage(ImageBuffer image, int radius) =>
        MorphCircle(image, radius, "erode");

    /// <summary>實心圓裡取最亮的灰階。半徑會四捨五入。定義域外的結果清成 0。彩色每個通道各自做。</summary>
    /// <remarks>灰階圓形膨脹。把亮部往外擴。</remarks>
    /// <example>
    /// <code>Vizion.gray_dilation_circle (Image, ImageMorph, 2)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="radius">圓形遮罩半徑。</param>
    /// <returns>膨脹後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayDilationCircleImage(ImageBuffer image, int radius) =>
        MorphCircle(image, radius, "dilate");

    /// <summary>先用實心圓侵蝕再膨脹。比圓小的亮點會去掉。半徑會四捨五入。</summary>
    /// <remarks>灰階圓形開運算。去掉比圓小的亮點。</remarks>
    /// <example>
    /// <code>Vizion.gray_opening_circle (Image, ImageMorph, 2)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="radius">圓形遮罩半徑。</param>
    /// <returns>開運算後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayOpeningCircle(ImageBuffer image, int radius) =>
        MorphCircle(image, radius, "open");

    /// <summary>先用實心圓膨脹再侵蝕。比圓小的暗洞會補上。半徑會四捨五入。</summary>
    /// <remarks>灰階圓形閉運算。補上比圓小的暗洞。</remarks>
    /// <example>
    /// <code>Vizion.gray_closing_circle (Image, ImageMorph, 2)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="radius">圓形遮罩半徑。</param>
    /// <returns>閉運算後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayClosingCircle(ImageBuffer image, int radius) =>
        MorphCircle(image, radius, "close");

    /// <summary>原圖減去開運算。留下比結構元素小的亮點。原點是結構元素外框的中心，圖外不參與最小最大。定義域外當成 0。</summary>
    /// <remarks>灰階頂帽。抓比結構元素小的亮點。</remarks>
    /// <example>
    /// <code>Vizion.gray_tophat (Image, StructElement, ImageTopHat)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="structElement">結構元素區域。空的區域不能用。</param>
    /// <returns>頂帽影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayTophat(ImageBuffer image, Region structElement) =>
        GrayHat(image, structElement, bothat: false);

    /// <summary>閉運算減去原圖。留下比結構元素小的暗點。原點是結構元素外框的中心，圖外不參與最小最大。定義域外當成 0。</summary>
    /// <remarks>灰階底帽。抓比結構元素小的暗點。</remarks>
    /// <example>
    /// <code>Vizion.gray_bothat (Image, StructElement, ImageBotHat)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="structElement">結構元素區域。空的區域不能用。</param>
    /// <returns>底帽影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayBothat(ImageBuffer image, Region structElement) =>
        GrayHat(image, structElement, bothat: true);

    /// <summary>大於 0 的像素當成區域，用十字細化，再把原灰階留在骨架上。旁邊被消掉的像素變成 0。彩色先轉成亮度。</summary>
    /// <remarks>把亮的區域細成骨架。</remarks>
    /// <example>
    /// <code>Vizion.gray_skeleton (Image, ImageSkeleton)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <returns>灰階骨架。沿用原來的定義域。</returns>
    public static ImageBuffer GraySkeleton(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        byte[] gray = image.GrayBytes();
        var destination = new byte[gray.Length];
        if (!NativeCore.TryGraySkeleton(gray, destination, image.Width, image.Height))
            destination = SkeletonManaged(gray, image.Width, image.Height);
        return ImageBuffer.Wrap(image.Width, image.Height, 1, destination, image.Domain);
    }

    /// <summary>原圖減去正方形開運算。比遮罩小的亮點會留下。邊長要是正奇數。彩色先轉成亮度。定義域不改。</summary>
    /// <remarks>抓比遮罩小的亮點。</remarks>
    /// <example>
    /// <code>Vizion.gray_spot_white (Image, ImageWhite, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>小亮點影像。沿用原來的定義域。</returns>
    public static ImageBuffer GraySpotWhite(ImageBuffer image, int maskSize) =>
        GraySpot(image, maskSize, black: false);

    /// <summary>正方形閉運算減去原圖。比遮罩小的暗點會留下。邊長要是正奇數。彩色先轉成亮度。定義域不改。</summary>
    /// <remarks>抓比遮罩小的暗點。</remarks>
    /// <example>
    /// <code>Vizion.gray_spot_black (Image, ImageBlack, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>小暗點影像。沿用原來的定義域。</returns>
    public static ImageBuffer GraySpotBlack(ImageBuffer image, int maskSize) =>
        GraySpot(image, maskSize, black: true);

    /// <summary>white 加總比開運算更亮的部分，black 加總比閉運算更暗的部分。區域先合併，定義域外不算。平坦是 0。</summary>
    /// <remarks>區域裡小亮點或小暗點的總量。</remarks>
    /// <example>
    /// <code>Vizion.spot_volume (Region, Image, 'white', 3, Volume)</code>
    /// </example>
    /// <param name="region">要加總的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="mode">white 或 black。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>亮點或暗點的灰階總和。</returns>
    public static double SpotVolume(Region region, ImageBuffer image, string mode, int maskSize)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (region.Width != image.Width || region.Height != image.Height)
            throw new ArgumentException("區域和影像的尺寸要相同");
        string kind = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind is not ("white" or "black"))
            throw new ArgumentException("Mode 只能是 white 或 black");
        ImageBuffer hat = GraySpot(image, maskSize, kind == "black");
        byte[]? domain = OwnDomain(image);
        Region used = region;
        if (domain != null)
        {
            var runsRegion = RegionFromMask(image.Width, image.Height, domain);
            used = Intersection(region, runsRegion);
        }
        if (used.Area == 0)
            throw new ArgumentException("區域是空的");
        if (NativeCore.TrySpotVolume(hat.Pixels, image.Width, image.Height, used, null, out double native))
            return native;
        double sum = 0;
        for (int i = 0; i < used.Rows.Length; i++)
        {
            int offset = used.Rows[i] * image.Width + used.Columns[i];
            for (int step = 0; step < used.Lengths[i]; step++)
                sum += hat.Pixels[offset + step];
        }
        return sum;
    }

    /// <summary>灰階矩形開運算。先侵蝕再膨脹。比遮罩小的亮點會消失。</summary>
    public static ImageBuffer GrayOpenRectangle(ImageBuffer image, int maskHeight, int maskWidth) =>
        GrayDilation(GrayErosion(image, maskHeight, maskWidth), maskHeight, maskWidth);

    /// <summary>灰階矩形閉運算。先膨脹再侵蝕。比遮罩小的暗點會補上。</summary>
    public static ImageBuffer GrayCloseRectangle(ImageBuffer image, int maskHeight, int maskWidth) =>
        GrayErosion(GrayDilation(image, maskHeight, maskWidth), maskHeight, maskWidth);

    /// <summary>灰階圓形開運算。先用圓侵蝕再膨脹。比圓小的亮點會消失。</summary>
    public static ImageBuffer GrayOpenCircle(ImageBuffer image, int radius) =>
        GrayDilationCircle(GrayErosionCircle(image, radius), radius);

    /// <summary>灰階圓形閉運算。先用圓膨脹再侵蝕。比圓小的暗點會補上。</summary>
    public static ImageBuffer GrayCloseCircle(ImageBuffer image, int radius) =>
        GrayErosionCircle(GrayDilationCircle(image, radius), radius);

    /// <summary>每個像素換成矩形遮罩裡最暗的值。偶數遮罩的原點在 k/2。定義域外先當成 255，結果再清成 0。</summary>
    /// <remarks>灰階矩形侵蝕。彩色每個通道各自做。</remarks>
    /// <example>
    /// <code>Vizion.gray_erosion_rect (Image, ImageMorph, 5, 5)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskHeight">遮罩高度，像素。</param>
    /// <param name="maskWidth">遮罩寬度，像素。</param>
    /// <returns>侵蝕後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayErosionRect(ImageBuffer image, int maskHeight, int maskWidth)
    {
        if (maskHeight < 1 || maskWidth < 1)
            throw new ArgumentException("遮罩的高和寬至少要 1");
        return MorphRect(image, maskHeight, maskWidth, erode: true);
    }

    /// <summary>每個像素換成矩形遮罩裡最亮的值。偶數遮罩的原點在 k/2。定義域外的結果清成 0。</summary>
    /// <remarks>灰階矩形膨脹。彩色每個通道各自做。</remarks>
    /// <example>
    /// <code>Vizion.gray_dilation_rect (Image, ImageMorph, 5, 5)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskHeight">遮罩高度，像素。</param>
    /// <param name="maskWidth">遮罩寬度，像素。</param>
    /// <returns>膨脹後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayDilationRect(ImageBuffer image, int maskHeight, int maskWidth)
    {
        if (maskHeight < 1 || maskWidth < 1)
            throw new ArgumentException("遮罩的高和寬至少要 1");
        return MorphRect(image, maskHeight, maskWidth, erode: false);
    }

    static ImageBuffer ApplyCircle(ImageBuffer image, int radius, bool dark)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (radius < 0)
            throw new ArgumentOutOfRangeException(nameof(radius), "半徑不能是負的");
        byte[] gray = image.GrayBytes();
        var native = new byte[gray.Length];
        if (NativeCore.TryGrayEllipse(gray, image.Width, image.Height, radius, !dark, native))
            return ImageBuffer.Gray(image.Width, image.Height, native);
        byte[] result = FilterOffsets(gray, image.Width, image.Height, EllipseOffsets(radius), dark);
        return ImageBuffer.Gray(image.Width, image.Height, result);
    }

    static ImageBuffer ApplyRectangle(ImageBuffer image, int maskHeight, int maskWidth, bool dark)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        byte[] gray = image.GrayBytes();
        var native = new byte[gray.Length];
        if (NativeCore.TryGrayRect(gray, image.Width, image.Height, maskHeight, maskWidth, !dark, native))
            return ImageBuffer.Gray(image.Width, image.Height, native);
        byte[] result = Filter(gray, image.Width, image.Height, maskHeight, maskWidth, dark);
        return ImageBuffer.Gray(image.Width, image.Height, result);
    }

    static ImageBuffer MorphRect(ImageBuffer image, int maskHeight, int maskWidth, bool erode)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int channels = image.Channels;
        int pixels = image.Width * image.Height;
        var work = new byte[image.Pixels.Length];
        Buffer.BlockCopy(image.Pixels, 0, work, 0, work.Length);
        byte[]? domain = OwnDomain(image);
        if (erode && domain != null)
            FillOutside(work, channels, domain, 255);
        var output = new byte[work.Length];
        for (int channel = 0; channel < channels; channel++)
        {
            var plane = new byte[pixels];
            var morphed = new byte[pixels];
            for (int i = 0; i < pixels; i++)
                plane[i] = work[i * channels + channel];
            if (!NativeCore.TryGrayRect(plane, image.Width, image.Height, maskHeight, maskWidth, !erode, morphed))
                morphed = Filter(plane, image.Width, image.Height, maskHeight, maskWidth, erode);
            for (int i = 0; i < pixels; i++)
                output[i * channels + channel] = morphed[i];
        }
        if (domain != null)
            FillOutside(output, channels, domain, 0);
        return ImageBuffer.Wrap(image.Width, image.Height, channels, output, image.Domain);
    }

    static void FillOutside(byte[] pixels, int channels, byte[] domain, byte value)
    {
        for (int i = 0; i < domain.Length; i++)
        {
            if (domain[i] != 0)
                continue;
            int offset = i * channels;
            for (int channel = 0; channel < channels; channel++)
                pixels[offset + channel] = value;
        }
    }

    static List<(int Row, int Column)> EllipseOffsets(int radius)
    {
        int size = radius * 2 + 1;
        int center = radius;
        double inverse = center == 0 ? 0 : 1.0 / (center * center);
        var offsets = new List<(int Row, int Column)>();
        for (int row = 0; row < size; row++)
        {
            int dy = row - center;
            if (Math.Abs(dy) > center)
                continue;
            int reach = center == 0 ? 0 : (int)Math.Round(center * Math.Sqrt(Math.Max(0, 1.0 - dy * dy * inverse)), MidpointRounding.AwayFromZero);
            int start = Math.Max(center - reach, 0);
            int end = Math.Min(center + reach + 1, size);
            for (int column = start; column < end; column++)
                offsets.Add((row - center, column - center));
        }
        return offsets;
    }

    static byte[] FilterOffsets(byte[] source, int width, int height, List<(int Row, int Column)> offsets, bool dark)
    {
        var result = new byte[source.Length];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                byte value = dark ? byte.MaxValue : byte.MinValue;
                foreach (var offset in offsets)
                {
                    int sampleRow = row + offset.Row;
                    int sampleColumn = column + offset.Column;
                    byte sample = dark ? byte.MaxValue : byte.MinValue;
                    if ((uint)sampleRow < (uint)height && (uint)sampleColumn < (uint)width)
                        sample = source[sampleRow * width + sampleColumn];
                    if (dark)
                    {
                        if (sample < value)
                            value = sample;
                    }
                    else if (sample > value)
                    {
                        value = sample;
                    }
                }
                result[row * width + column] = value;
            }
        }
        return result;
    }

    static byte[] Filter(byte[] source, int width, int height, int maskHeight, int maskWidth, bool dark)
    {
        int anchorRow = maskHeight / 2;
        int anchorColumn = maskWidth / 2;
        var result = new byte[source.Length];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                byte value = dark ? byte.MaxValue : byte.MinValue;
                for (int maskRow = 0; maskRow < maskHeight; maskRow++)
                {
                    int sampleRow = row + maskRow - anchorRow;
                    for (int maskColumn = 0; maskColumn < maskWidth; maskColumn++)
                    {
                        int sampleColumn = column + maskColumn - anchorColumn;
                        byte sample = dark ? byte.MaxValue : byte.MinValue;
                        if ((uint)sampleRow < (uint)height && (uint)sampleColumn < (uint)width)
                            sample = source[sampleRow * width + sampleColumn];
                        if (dark)
                        {
                            if (sample < value)
                                value = sample;
                        }
                        else if (sample > value)
                        {
                            value = sample;
                        }
                    }
                }
                result[row * width + column] = value;
            }
        }
        return result;
    }

    static ImageBuffer MorphCircle(ImageBuffer image, int radius, string mode)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (radius < 0)
            throw new ArgumentOutOfRangeException(nameof(radius), "半徑不能是負的");
        int channels = image.Channels;
        int pixels = image.Width * image.Height;
        var work = new byte[image.Pixels.Length];
        Buffer.BlockCopy(image.Pixels, 0, work, 0, work.Length);
        byte[]? domain = OwnDomain(image);
        if ((mode is "erode" or "open") && domain != null)
            FillOutside(work, channels, domain, 255);
        byte[] output = CirclePass(work, image.Width, image.Height, channels, radius, mode);
        if (domain != null)
            FillOutside(output, channels, domain, 0);
        return ImageBuffer.Wrap(image.Width, image.Height, channels, output, image.Domain);
    }

    static byte[] CirclePass(byte[] source, int width, int height, int channels, int radius, string mode)
    {
        int pixels = width * height;
        var output = new byte[source.Length];
        for (int channel = 0; channel < channels; channel++)
        {
            var plane = new byte[pixels];
            for (int i = 0; i < pixels; i++)
                plane[i] = source[i * channels + channel];
            byte[] morphed = mode switch
            {
                "erode" => EllipsePlane(plane, width, height, radius, dilate: false),
                "dilate" => EllipsePlane(plane, width, height, radius, dilate: true),
                "open" => EllipsePlane(EllipsePlane(plane, width, height, radius, dilate: false), width, height, radius, dilate: true),
                "close" => EllipsePlane(EllipsePlane(plane, width, height, radius, dilate: true), width, height, radius, dilate: false),
                _ => throw new ArgumentException(mode),
            };
            for (int i = 0; i < pixels; i++)
                output[i * channels + channel] = morphed[i];
        }
        return output;
    }

    static byte[] EllipsePlane(byte[] plane, int width, int height, int radius, bool dilate)
    {
        var native = new byte[plane.Length];
        if (NativeCore.TryGrayEllipse(plane, width, height, radius, dilate, native))
            return native;
        return FilterOffsets(plane, width, height, EllipseOffsets(radius), dark: !dilate);
    }

    static ImageBuffer GrayHat(ImageBuffer image, Region structElement, bool bothat)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        (byte[] kernel, int height, int width) = CropKernel(structElement);
        var destination = new byte[image.Pixels.Length];
        if (!NativeCore.TryGrayHat(image.Pixels, destination, image.Width, image.Height, image.Channels, kernel, height, width, bothat))
            HatManaged(image.Pixels, destination, image.Width, image.Height, image.Channels, kernel, height, width, bothat);
        byte[]? domain = OwnDomain(image);
        if (domain != null)
            FillOutside(destination, image.Channels, domain, 0);
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, destination, image.Domain);
    }

    static ImageBuffer GraySpot(ImageBuffer image, int maskSize, bool black)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (maskSize < 1 || (maskSize & 1) == 0)
            throw new ArgumentException("遮罩邊長要是正的奇數");
        byte[] gray = image.GrayBytes();
        var destination = new byte[gray.Length];
        if (!NativeCore.TryGraySpot(gray, destination, image.Width, image.Height, maskSize, black))
        {
            byte[] opened = black
                ? Filter(Filter(gray, image.Width, image.Height, maskSize, maskSize, dark: false), image.Width, image.Height, maskSize, maskSize, dark: true)
                : Filter(Filter(gray, image.Width, image.Height, maskSize, maskSize, dark: true), image.Width, image.Height, maskSize, maskSize, dark: false);
            for (int i = 0; i < gray.Length; i++)
                destination[i] = black
                    ? (opened[i] > gray[i] ? (byte)(opened[i] - gray[i]) : (byte)0)
                    : (gray[i] > opened[i] ? (byte)(gray[i] - opened[i]) : (byte)0);
        }
        return ImageBuffer.Wrap(image.Width, image.Height, 1, destination, image.Domain);
    }

    static (byte[] Kernel, int Height, int Width) CropKernel(Region region)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        int top = int.MaxValue, bottom = int.MinValue, left = int.MaxValue, right = int.MinValue;
        for (int i = 0; i < region.Rows.Length; i++)
        {
            if (region.Lengths[i] <= 0)
                continue;
            top = Math.Min(top, region.Rows[i]);
            bottom = Math.Max(bottom, region.Rows[i]);
            left = Math.Min(left, region.Columns[i]);
            right = Math.Max(right, region.Columns[i] + region.Lengths[i] - 1);
        }
        if (top == int.MaxValue)
            throw new ArgumentException("結構元素是空的");
        int height = bottom - top + 1;
        int width = right - left + 1;
        var kernel = new byte[height * width];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int y = region.Rows[i] - top;
            int x = region.Columns[i] - left;
            for (int step = 0; step < region.Lengths[i]; step++)
                kernel[y * width + x + step] = 1;
        }
        return (kernel, height, width);
    }

    static void HatManaged(byte[] source, byte[] destination, int width, int height, int channels, byte[] kernel, int kernelHeight, int kernelWidth, bool bothat)
    {
        int pixels = width * height;
        for (int channel = 0; channel < channels; channel++)
        {
            var plane = new byte[pixels];
            for (int i = 0; i < pixels; i++)
                plane[i] = source[i * channels + channel];
            byte[] morph = bothat
                ? KernelPlane(KernelPlane(plane, width, height, kernel, kernelHeight, kernelWidth, dilate: true), width, height, kernel, kernelHeight, kernelWidth, dilate: false)
                : KernelPlane(KernelPlane(plane, width, height, kernel, kernelHeight, kernelWidth, dilate: false), width, height, kernel, kernelHeight, kernelWidth, dilate: true);
            for (int i = 0; i < pixels; i++)
            {
                int delta = bothat ? morph[i] - plane[i] : plane[i] - morph[i];
                destination[i * channels + channel] = delta > 0 ? (byte)delta : (byte)0;
            }
        }
    }

    static byte[] KernelPlane(byte[] source, int width, int height, byte[] kernel, int kernelHeight, int kernelWidth, bool dilate)
    {
        int anchorY = kernelHeight / 2;
        int anchorX = kernelWidth / 2;
        var result = new byte[source.Length];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                int value = dilate ? 0 : 255;
                for (int ky = 0; ky < kernelHeight; ky++)
                {
                    for (int kx = 0; kx < kernelWidth; kx++)
                    {
                        if (kernel[ky * kernelWidth + kx] == 0)
                            continue;
                        int sampleRow = row + ky - anchorY;
                        int sampleColumn = column + kx - anchorX;
                        int sample = dilate ? 0 : 255;
                        if ((uint)sampleRow < (uint)height && (uint)sampleColumn < (uint)width)
                            sample = source[sampleRow * width + sampleColumn];
                        if (dilate)
                        {
                            if (sample > value)
                                value = sample;
                        }
                        else if (sample < value)
                        {
                            value = sample;
                        }
                    }
                }
                result[row * width + column] = (byte)value;
            }
        }
        return result;
    }

    static byte[] SkeletonManaged(byte[] gray, int width, int height)
    {
        int pixels = width * height;
        var work = new byte[pixels];
        var skel = new byte[pixels];
        for (int i = 0; i < pixels; i++)
            work[i] = gray[i] > 0 ? (byte)255 : (byte)0;
        var cross = EllipseOffsets(1);
        while (CountOn(work) > 0)
        {
            byte[] opened = FilterOffsets(FilterOffsets(work, width, height, cross, dark: true), width, height, cross, dark: false);
            byte[] eroded = FilterOffsets(work, width, height, cross, dark: true);
            for (int i = 0; i < pixels; i++)
            {
                if (work[i] > opened[i])
                    skel[i] = 255;
            }
            if (CountOn(eroded) == CountOn(work))
                break;
            work = eroded;
        }
        var output = new byte[pixels];
        for (int i = 0; i < pixels; i++)
            output[i] = skel[i] != 0 ? gray[i] : (byte)0;
        return output;
    }

    static int CountOn(byte[] mask)
    {
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 0)
                count++;
        }
        return count;
    }

    static Region RegionFromMask(int width, int height, byte[] mask)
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
}
