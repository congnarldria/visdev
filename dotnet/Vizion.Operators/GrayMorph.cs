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

    /// <summary>把頂帽或底帽的灰階在區域裡取平均。區域先合併，定義域外不算。平坦是 0。</summary>
    /// <remarks>區域裡小亮點或小暗點的平均。</remarks>
    /// <example>
    /// <code>Vizion.spot_mean (Region, Image, 'white', 3, Mean)</code>
    /// </example>
    /// <param name="region">要平均的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="mode">white 或 black。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>亮點或暗點的平均強度。</returns>
    public static double SpotMean(Region region, ImageBuffer image, string mode, int maskSize)
    {
        (ImageBuffer hat, Region used) = SpotUsed(region, image, mode, maskSize);
        if (NativeCore.TrySpotMean(hat.Pixels, image.Width, image.Height, used, null, out double native))
            return native;
        double sum = 0;
        int count = 0;
        for (int i = 0; i < used.Rows.Length; i++)
        {
            int offset = used.Rows[i] * image.Width + used.Columns[i];
            for (int step = 0; step < used.Lengths[i]; step++)
            {
                sum += hat.Pixels[offset + step];
                count++;
            }
        }
        return sum / count;
    }

    /// <summary>每個物件各自加總頂帽或底帽。不會把物件合併。平坦的物件是 0。一個物件也回傳陣列。</summary>
    /// <remarks>每個物件的小亮點或小暗點總量。</remarks>
    /// <example>
    /// <code>Vizion.spot_volume_objects (Region, Image, 'white', 3, Volume)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="mode">white 或 black。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>每個物件的灰階總和，依物件排列。</returns>
    public static double[] SpotVolumeObjects(IReadOnlyList<Region> regions, ImageBuffer image, string mode, int maskSize)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (regions.Count == 0)
            throw new ArgumentException("區域是空的");
        var volumes = new double[regions.Count];
        for (int i = 0; i < regions.Count; i++)
        {
            try
            {
                volumes[i] = SpotVolume(regions[i], image, mode, maskSize);
            }
            catch (ArgumentException ex) when (ex.Message == "區域是空的")
            {
                throw new ArgumentException("第 " + (i + 1) + " 個物件是空的");
            }
        }
        return volumes;
    }

    /// <summary>留下總量在下限和上限之間的物件，兩端都含在內。寫反了會自動對調。沒有符合的就得到空的物件集合。</summary>
    /// <remarks>用小亮點或小暗點的總量篩選物件。</remarks>
    /// <example>
    /// <code>Vizion.select_spot (Region, Image, Selected, 1, 100, 'white', 3)</code>
    /// </example>
    /// <param name="regions">物件集合。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="minimum">總量下限。</param>
    /// <param name="maximum">總量上限。</param>
    /// <param name="mode">white 或 black。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>總量落在範圍裡的物件。</returns>
    public static Region[] SelectSpot(IReadOnlyList<Region> regions, ImageBuffer image, double minimum, double maximum, string mode, int maskSize)
    {
        double[] volumes = SpotVolumeObjects(regions, image, mode, maskSize);
        if (maximum < minimum)
            (minimum, maximum) = (maximum, minimum);
        var kept = new List<Region>();
        for (int i = 0; i < volumes.Length; i++)
        {
            if (volumes[i] >= minimum && volumes[i] <= maximum)
                kept.Add(regions[i]);
        }
        return kept.ToArray();
    }

    /// <summary>white 找頂帽最高的像素，black 找底帽最高的像素。一樣高時留列最小、再來行最小的那一點。區域先合併，定義域外不算。</summary>
    /// <remarks>找區域裡最亮的小亮點或最暗的小暗點。</remarks>
    /// <example>
    /// <code>Vizion.extreme_spot (Region, Image, 'white', 3, Row, Column, Height)</code>
    /// </example>
    /// <param name="region">要搜尋的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="mode">white 或 black。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>列、行，以及這一點比周圍突出多少。</returns>
    public static (int Row, int Column, double Height) ExtremeSpot(Region region, ImageBuffer image, string mode, int maskSize)
    {
        (ImageBuffer hat, Region used) = SpotUsed(region, image, mode, maskSize);
        if (NativeCore.TrySpotExtreme(hat.Pixels, image.Width, image.Height, used, null, out int nativeRow, out int nativeColumn, out double nativePeak))
            return (nativeRow, nativeColumn, nativePeak);
        int bestRow = 0;
        int bestColumn = 0;
        int best = -1;
        for (int i = 0; i < used.Rows.Length; i++)
        {
            int row = used.Rows[i];
            int offset = row * image.Width + used.Columns[i];
            for (int step = 0; step < used.Lengths[i]; step++)
            {
                int column = used.Columns[i] + step;
                int value = hat.Pixels[offset + step];
                if (best < 0 || value > best || (value == best && (row < bestRow || (row == bestRow && column < bestColumn))))
                {
                    best = value;
                    bestRow = row;
                    bestColumn = column;
                }
            }
        }
        return (bestRow, bestColumn, best);
    }

    /// <summary>white 看頂帽，black 看底帽。下限和上限含在內，寫反了會自動對調。區域外面的像素不會留下。定義域外不算。</summary>
    /// <remarks>留下小亮點或小暗點落在範圍內的像素。</remarks>
    /// <example>
    /// <code>Vizion.band_spot (Region, Image, RegionBand, 20, 40, 'white', 3)</code>
    /// </example>
    /// <param name="region">要檢查的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="minimum">強度下限。</param>
    /// <param name="maximum">強度上限。</param>
    /// <param name="mode">white 或 black。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>強度落在範圍裡的像素。</returns>
    public static Region BandSpot(Region region, ImageBuffer image, double minimum, double maximum, string mode, int maskSize)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (region.Width != image.Width || region.Height != image.Height)
            throw new ArgumentException("區域和影像的尺寸要相同");
        string kind = SpotMode(mode);
        if (maximum < minimum)
            (minimum, maximum) = (maximum, minimum);
        ImageBuffer hat = GraySpot(image, maskSize, kind == "black");
        byte[]? domain = OwnDomain(image);
        if (NativeCore.TrySpotBand(hat.Pixels, image.Width, image.Height, region, domain, minimum, maximum, out Region native))
            return native;
        Region used = region;
        if (domain != null)
            used = Intersection(region, RegionFromMask(image.Width, image.Height, domain));
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int i = 0; i < used.Rows.Length; i++)
        {
            int row = used.Rows[i];
            int start = used.Columns[i];
            int column = start;
            int end = start + used.Lengths[i];
            while (column < end)
            {
                while (column < end && (hat.Pixels[row * image.Width + column] < minimum || hat.Pixels[row * image.Width + column] > maximum))
                    column++;
                int run = column;
                while (column < end && hat.Pixels[row * image.Width + column] >= minimum && hat.Pixels[row * image.Width + column] <= maximum)
                    column++;
                if (column > run)
                {
                    rows.Add(row);
                    columns.Add(run);
                    lengths.Add(column - run);
                }
            }
        }
        return new Region(image.Width, image.Height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }

    /// <summary>先用正方形侵蝕再膨脹。比遮罩細的亮部會消失。邊長要是正奇數。彩色先轉成亮度。定義域不改。</summary>
    /// <remarks>正方形開運算。</remarks>
    /// <example>
    /// <code>Vizion.gray_opening_rect (Image, ImageOpening, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>開運算後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayOpeningRect(ImageBuffer image, int maskSize) =>
        SquareMorph(image, maskSize, opening: true);

    /// <summary>先用正方形膨脹再侵蝕。比遮罩細的暗部會被填上。邊長要是正奇數。彩色先轉成亮度。定義域不改。</summary>
    /// <remarks>正方形閉運算。</remarks>
    /// <example>
    /// <code>Vizion.gray_closing_rect (Image, ImageClosing, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>閉運算後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayClosingRect(ImageBuffer image, int maskSize) =>
        SquareMorph(image, maskSize, opening: false);

    /// <summary>先用正方形侵蝕，再以 3x3 沿著原圖膨脹。還連著留下的大塊的細亮部會長回來。單獨的小點不會回來。邊長要是正奇數。彩色先轉成亮度。定義域不改。</summary>
    /// <remarks>開運算後沿著原圖長回亮部。</remarks>
    /// <example>
    /// <code>Vizion.gray_opening_reconstruct (Image, ImageRestored, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>重建後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayOpeningReconstruct(ImageBuffer image, int maskSize) =>
        SquareReconstruct(image, maskSize, closing: false);

    /// <summary>先用正方形膨脹，再以 3x3 沿著原圖侵蝕。還連著留下的大塊暗區的細暗部會長回來。單獨的小洞會被填上。邊長要是正奇數。彩色先轉成亮度。定義域不改。</summary>
    /// <remarks>閉運算後沿著原圖長回暗部。</remarks>
    /// <example>
    /// <code>Vizion.gray_closing_reconstruct (Image, ImageRestored, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>重建後的影像。沿用原來的定義域。</returns>
    public static ImageBuffer GrayClosingReconstruct(ImageBuffer image, int maskSize) =>
        SquareReconstruct(image, maskSize, closing: true);

    /// <summary>留下重建比開運算更亮的像素。這些像素被正方形開運算削掉，但因為連著比較大的亮塊，重建時又長了回來。定義域外不算。</summary>
    /// <remarks>留下重建長回來的亮部。</remarks>
    /// <example>
    /// <code>Vizion.region_opening_gain (Image, RegionGain, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>重建長回來的亮部。</returns>
    public static Region RegionOpeningGain(ImageBuffer image, int maskSize)
    {
        ImageBuffer opened = GrayOpeningRect(image, maskSize);
        ImageBuffer restored = GrayOpeningReconstruct(image, maskSize);
        byte[]? domain = OwnDomain(image);
        if (NativeCore.TryOpeningGain(opened.Pixels, restored.Pixels, image.Width, image.Height, domain, out Region native))
            return native;
        var mask = new byte[image.Width * image.Height];
        for (int i = 0; i < mask.Length; i++)
        {
            if (restored.Pixels[i] > opened.Pixels[i] && (domain == null || domain[i] != 0))
                mask[i] = 255;
        }
        return RegionFromMask(image.Width, image.Height, mask);
    }

    /// <summary>留下重建比閉運算更暗的像素。這些像素被正方形閉運算填亮，但因為連著比較大的暗塊，重建時又回到原來的暗色。定義域外不算。</summary>
    /// <remarks>留下閉運算填上的細縫。</remarks>
    /// <example>
    /// <code>Vizion.region_closing_gain (Image, RegionGain, 3)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>閉運算比重建更亮的像素。</returns>
    public static Region RegionClosingGain(ImageBuffer image, int maskSize)
    {
        ImageBuffer closed = GrayClosingRect(image, maskSize);
        ImageBuffer restored = GrayClosingReconstruct(image, maskSize);
        byte[]? domain = OwnDomain(image);
        if (NativeCore.TryClosingGain(closed.Pixels, restored.Pixels, image.Width, image.Height, domain, out Region native))
            return native;
        var mask = new byte[image.Width * image.Height];
        for (int i = 0; i < mask.Length; i++)
        {
            if (closed.Pixels[i] > restored.Pixels[i] && (domain == null || domain[i] != 0))
                mask[i] = 255;
        }
        return RegionFromMask(image.Width, image.Height, mask);
    }

    /// <summary>區域裡重建比開運算多出來的灰階總和。每個像素是重建減去開運算，再加總。沒有長回來的部分是 0。定義域外不算。</summary>
    /// <remarks>區域裡小亮點長回來的總灰階。</remarks>
    /// <example>
    /// <code>Vizion.volume_opening_gain (Region, Image, 3, Volume)</code>
    /// </example>
    /// <param name="region">要加總的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>長回來的灰階總和。</returns>
    public static double VolumeOpeningGain(Region region, ImageBuffer image, int maskSize)
    {
        ImageBuffer opened = GrayOpeningRect(image, maskSize);
        ImageBuffer restored = GrayOpeningReconstruct(image, maskSize);
        return GainVolume(region, image, restored.Pixels, opened.Pixels);
    }

    /// <summary>區域裡閉運算比重建多填上的灰階總和。每個像素是閉運算減去重建，再加總。細縫若連著大塊暗區，這個差就是被填上的量。定義域外不算。</summary>
    /// <remarks>區域裡閉運算填上的總灰階。</remarks>
    /// <example>
    /// <code>Vizion.volume_closing_gain (Region, Image, 3, Volume)</code>
    /// </example>
    /// <param name="region">要加總的區域。</param>
    /// <param name="image">輸入影像。</param>
    /// <param name="maskSize">正方形遮罩的邊長，奇數。</param>
    /// <returns>被填上的灰階總和。</returns>
    public static double VolumeClosingGain(Region region, ImageBuffer image, int maskSize)
    {
        ImageBuffer closed = GrayClosingRect(image, maskSize);
        ImageBuffer restored = GrayClosingReconstruct(image, maskSize);
        return GainVolume(region, image, closed.Pixels, restored.Pixels);
    }

    static double GainVolume(Region region, ImageBuffer image, byte[] left, byte[] right)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (region.Width != image.Width || region.Height != image.Height)
            throw new ArgumentException("區域和影像的尺寸要相同");
        byte[]? domain = OwnDomain(image);
        Region used = region;
        if (domain != null)
            used = Intersection(region, RegionFromMask(image.Width, image.Height, domain));
        if (used.Area == 0)
            throw new ArgumentException("區域是空的");
        if (NativeCore.TryGainVolume(left, right, image.Width, image.Height, used, null, out double native))
            return native;
        double sum = 0;
        for (int i = 0; i < used.Rows.Length; i++)
        {
            int offset = used.Rows[i] * image.Width + used.Columns[i];
            for (int step = 0; step < used.Lengths[i]; step++)
            {
                int index = offset + step;
                int delta = left[index] - right[index];
                if (delta > 0)
                    sum += delta;
            }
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

    static string SpotMode(string mode)
    {
        string kind = (mode ?? "").Trim().Trim('\'').ToLowerInvariant();
        if (kind is not ("white" or "black"))
            throw new ArgumentException("Mode 只能是 white 或 black");
        return kind;
    }

    static (ImageBuffer Hat, Region Used) SpotUsed(Region region, ImageBuffer image, string mode, int maskSize)
    {
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (region.Width != image.Width || region.Height != image.Height)
            throw new ArgumentException("區域和影像的尺寸要相同");
        string kind = SpotMode(mode);
        ImageBuffer hat = GraySpot(image, maskSize, kind == "black");
        byte[]? domain = OwnDomain(image);
        Region used = region;
        if (domain != null)
            used = Intersection(region, RegionFromMask(image.Width, image.Height, domain));
        if (used.Area == 0)
            throw new ArgumentException("區域是空的");
        return (hat, used);
    }

    static ImageBuffer SquareMorph(ImageBuffer image, int maskSize, bool opening)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (maskSize < 1 || (maskSize & 1) == 0)
            throw new ArgumentException("遮罩邊長要是正的奇數");
        byte[] gray = image.GrayBytes();
        byte[] first = RectPlane(gray, image.Width, image.Height, maskSize, dilate: !opening);
        byte[] second = RectPlane(first, image.Width, image.Height, maskSize, dilate: opening);
        return ImageBuffer.Wrap(image.Width, image.Height, 1, second, image.Domain);
    }

    static ImageBuffer SquareReconstruct(ImageBuffer image, int maskSize, bool closing)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (maskSize < 1 || (maskSize & 1) == 0)
            throw new ArgumentException("遮罩邊長要是正的奇數");
        byte[] gray = image.GrayBytes();
        var destination = new byte[gray.Length];
        if (!NativeCore.TryGrayReconstruct(gray, destination, image.Width, image.Height, maskSize, closing))
            destination = ReconstructManaged(gray, image.Width, image.Height, maskSize, closing);
        return ImageBuffer.Wrap(image.Width, image.Height, 1, destination, image.Domain);
    }

    static byte[] RectPlane(byte[] source, int width, int height, int maskSize, bool dilate)
    {
        var native = new byte[source.Length];
        if (NativeCore.TryGrayRect(source, width, height, maskSize, maskSize, dilate, native))
            return native;
        return Filter(source, width, height, maskSize, maskSize, dark: !dilate);
    }

    static byte[] ReconstructManaged(byte[] source, int width, int height, int maskSize, bool closing)
    {
        byte[] current = RectPlane(source, width, height, maskSize, dilate: closing);
        int limit = width + height;
        for (int step = 0; step < limit; step++)
        {
            byte[] moved = RectPlane(current, width, height, 3, dilate: !closing);
            var next = new byte[source.Length];
            bool same = true;
            for (int i = 0; i < source.Length; i++)
            {
                next[i] = closing
                    ? (moved[i] > source[i] ? moved[i] : source[i])
                    : (moved[i] < source[i] ? moved[i] : source[i]);
                if (next[i] != current[i])
                    same = false;
            }
            if (same)
                return next;
            current = next;
        }
        throw new InvalidOperationException("重建沒有收斂");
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

    internal static Region RegionFromMaskPublic(int width, int height, byte[] mask) => RegionFromMask(width, height, mask);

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
