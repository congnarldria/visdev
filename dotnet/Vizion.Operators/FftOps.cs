namespace Vizion;

public static partial class Operators
{
    /// <summary>對灰階做二維離散傅立葉轉換。正向不除以點數，低頻留在左上角。彩色先轉成亮度。奇數與非 2 的次方尺寸用 Bluestein 補成 2 的次方再卷積，不另外補零。</summary>
    /// <remarks>做傅立葉轉換。反轉換會再除以點數，灰階可以回到原來的值。</remarks>
    /// <example>
    /// <code>Vizion.fft_image (Image, Complex)</code>
    /// </example>
    /// <param name="image">灰階或彩色影像。</param>
    /// <returns>複數頻譜。實部與虛部分開存放，原點在左上角。</returns>
    public static ComplexBuffer FftImage(ImageBuffer image)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        byte[] gray = image.GrayBytes();
        int count = checked(image.Width * image.Height);
        var real = new double[count];
        var imag = new double[count];
        if (!NativeCore.TryFftImage(gray, real, imag, image.Width, image.Height))
            FftImageScalar(gray, real, imag, image.Width, image.Height);
        return ComplexBuffer.Wrap(image.Width, image.Height, real, imag);
    }

    /// <summary>對複數頻譜做二維反轉換，只取實部。結果除以寬乘高，再依四捨六入五成雙收成整數，並裁到 0 到 255。輸出尺寸就是頻譜尺寸。</summary>
    /// <remarks>傅立葉反轉換。結果會變成之後區域的參考尺寸。</remarks>
    /// <example>
    /// <code>Vizion.fft_image_inv (Image, Complex)</code>
    /// </example>
    /// <param name="spectrum">複數頻譜。</param>
    /// <returns>回到空間的灰階影像。不保留定義域。</returns>
    public static ImageBuffer FftImageInv(ComplexBuffer spectrum)
    {
        if (spectrum == null)
            throw new ArgumentNullException(nameof(spectrum));
        var gray = new byte[spectrum.Real.Length];
        if (!NativeCore.TryFftImageInv(spectrum.Real, spectrum.Imag, gray, spectrum.Width, spectrum.Height))
            FftImageInvScalar(spectrum.Real, spectrum.Imag, gray, spectrum.Width, spectrum.Height);
        return ImageBuffer.Wrap(spectrum.Width, spectrum.Height, 1, gray, null);
    }

    /// <summary>兩張同尺寸灰階先各自做傅立葉，交叉頻譜除以自己的絕對值，絕對值不大於 1e-8 的頻率當成 0。反轉換後取第一個最大峰，再用峰值上下左右的 Foroosh 比例收到次像素。小於 0.02 像素的零頭收成整數。回傳的是把第一張對到第二張要加的列和行，超過半張會捲到另一邊。</summary>
    /// <remarks>相位相關找位移。兩張尺寸要相同，彩色先轉成亮度。沒有加窗。</remarks>
    /// <example>
    /// <code>Vizion.phase_correlation (Image1, Image2, Row, Column, Score)</code>
    /// </example>
    /// <param name="image1">第一張影像。</param>
    /// <param name="image2">第二張影像。寬高要和第一張相同。</param>
    /// <returns>列位移、行位移與相關峰值。</returns>
    public static (double Row, double Column, double Score) PhaseCorrelation(ImageBuffer image1, ImageBuffer image2)
    {
        if (image1 == null)
            throw new ArgumentNullException(nameof(image1));
        if (image2 == null)
            throw new ArgumentNullException(nameof(image2));
        if (image1.Width != image2.Width || image1.Height != image2.Height)
            throw new ArgumentException("兩張影像的尺寸要相同");
        byte[] first = image1.GrayBytes();
        byte[] second = image2.GrayBytes();
        if (!NativeCore.TryPhaseCorrelation(first, second, image1.Width, image1.Height, out double row, out double column, out double score))
            PhaseCorrelationScalar(first, second, image1.Width, image1.Height, out row, out column, out score);
        return (row, column, score);
    }

    /// <summary>先用相位相關量 Image 相對 Reference 移了多少，再把 Image 依這個位移用 16 點 Keys 三次內插拉回去。取樣位置是輸出座標加上位移，影像外補 0，再四捨五入裁到 0 到 255。半個像素時，單獨一個 200 的點會變成 112。定義域用最近鄰一起移，外面的像素清成 0。</summary>
    /// <remarks>把平移拉回基準。位移超過半張時，拉回用的是捲過一邊的那個數，大平移不要用這個。兩張尺寸要相同。</remarks>
    /// <example>
    /// <code>Vizion.align_translation (Image, Reference, Aligned, Row, Column, Score)</code>
    /// </example>
    /// <param name="image">要拉回去的影像。</param>
    /// <param name="reference">對準的基準。寬高要和影像相同。</param>
    /// <returns>平移後的影像，以及影像相對基準的列位移、行位移與相關峰值。</returns>
    public static (ImageBuffer Aligned, double Row, double Column, double Score) AlignTranslation(ImageBuffer image, ImageBuffer reference)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (reference == null)
            throw new ArgumentNullException(nameof(reference));
        if (image.Width != reference.Width || image.Height != reference.Height)
            throw new ArgumentException("兩張影像的尺寸要相同");
        var peak = PhaseCorrelation(reference, image);
        var aligned = new byte[image.Pixels.Length];
        if (!NativeCore.TryTranslateCubic(image.Pixels, aligned, image.Width, image.Height, image.Channels, peak.Row, peak.Column))
            TranslateCubicScalar(image.Pixels, aligned, image.Width, image.Height, image.Channels, peak.Row, peak.Column);
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = FftDomainMask(image);
            var warped = new byte[mask.Length];
            if (!NativeCore.TryTranslateNearest(mask, warped, image.Width, image.Height, peak.Row, peak.Column))
                TranslateNearestScalar(mask, warped, image.Width, image.Height, peak.Row, peak.Column);
            int channels = image.Channels;
            for (int i = 0; i < warped.Length; i++)
            {
                if (warped[i] != 0)
                    continue;
                int offset = i * channels;
                for (int channel = 0; channel < channels; channel++)
                    aligned[offset + channel] = 0;
            }
            domain = FftRegionFromMask(image.Width, image.Height, warped);
        }
        return (ImageBuffer.Wrap(image.Width, image.Height, image.Channels, aligned, domain), peak.Row, peak.Column, peak.Score);
    }

    /// <summary>樣板的左上角對到搜尋位置，比較小時其餘當成 0。每個位置把樣板灰階和影像灰階相乘再加總，超出邊界的部分從對面捲回來。回傳分數最高的位置；平局取先掃到的那一個。分數是乘積和，不會飽和。</summary>
    /// <remarks>用循環相關找樣板。樣板不能比影像大。彩色先轉成亮度。</remarks>
    /// <example>
    /// <code>Vizion.locate_template (Image, Template, Row, Column, Score)</code>
    /// </example>
    /// <param name="image">要搜尋的影像。</param>
    /// <param name="template">樣板，灰階就是權重。</param>
    /// <returns>樣板左上角的列、行與相關分數。</returns>
    public static (int Row, int Column, double Score) LocateTemplate(ImageBuffer image, ImageBuffer template)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (template == null)
            throw new ArgumentNullException(nameof(template));
        if (template.Height > image.Height || template.Width > image.Width)
            throw new ArgumentException("樣板不能比影像大");
        byte[] source = image.GrayBytes();
        byte[] weights = template.GrayBytes();
        if (!NativeCore.TryLocateTemplate(source, image.Width, image.Height, weights, template.Width, template.Height, out int row, out int column, out double score))
            LocateTemplateScalar(source, image.Width, image.Height, weights, template.Width, template.Height, out row, out column, out score);
        return (row, column, score);
    }

    internal static void FftImageScalar(byte[] gray, double[] real, double[] imag, int width, int height)
    {
        int count = width * height;
        for (int i = 0; i < count; i++)
        {
            real[i] = gray[i];
            imag[i] = 0;
        }
        Fft2Forward(real, imag, width, height);
    }

    internal static void FftImageInvScalar(double[] real, double[] imag, byte[] gray, int width, int height)
    {
        int count = width * height;
        var workReal = new double[count];
        var workImag = new double[count];
        for (int i = 0; i < count; i++)
        {
            workReal[i] = double.IsFinite(real[i]) ? real[i] : 0;
            workImag[i] = double.IsFinite(imag[i]) ? imag[i] : 0;
        }
        Fft2Inverse(workReal, workImag, width, height);
        for (int i = 0; i < count; i++)
            gray[i] = FftRoundD(workReal[i]);
    }

    internal static void PhaseCorrelationScalar(
        byte[] first, byte[] second, int width, int height, out double row, out double column, out double score)
    {
        int count = width * height;
        var firstReal = new double[count];
        var firstImag = new double[count];
        var secondReal = new double[count];
        var secondImag = new double[count];
        FftImageScalar(first, firstReal, firstImag, width, height);
        FftImageScalar(second, secondReal, secondImag, width, height);
        for (int i = 0; i < count; i++)
        {
            double ar = secondReal[i];
            double ai = secondImag[i];
            double br = firstReal[i];
            double bi = -firstImag[i];
            double cr = ar * br - ai * bi;
            double ci = ar * bi + ai * br;
            double magnitude = FftHypot(cr, ci);
            if (magnitude > 1e-8)
            {
                firstReal[i] = cr / magnitude;
                firstImag[i] = ci / magnitude;
            }
            else
            {
                firstReal[i] = 0;
                firstImag[i] = 0;
            }
        }
        Fft2Inverse(firstReal, firstImag, width, height);
        int peakRow = 0;
        int peakCol = 0;
        double peak = firstReal[0];
        for (int i = 1; i < count; i++)
        {
            if (firstReal[i] > peak)
            {
                peak = firstReal[i];
                peakRow = i / width;
                peakCol = i % width;
            }
        }
        double above = firstReal[FftWrap(peakRow - 1, height) * width + peakCol];
        double below = firstReal[FftWrap(peakRow + 1, height) * width + peakCol];
        double left = firstReal[peakRow * width + FftWrap(peakCol - 1, width)];
        double right = firstReal[peakRow * width + FftWrap(peakCol + 1, width)];
        double rowPart = FftFraction(below, above, peak);
        double colPart = FftFraction(right, left, peak);
        if (Math.Abs(rowPart) < 0.02)
            rowPart = 0;
        if (Math.Abs(colPart) < 0.02)
            colPart = 0;
        row = FftPlace(peakRow, rowPart, height);
        column = FftPlace(peakCol, colPart, width);
        score = peak;
    }

    internal static void LocateTemplateScalar(
        byte[] image, int width, int height, byte[] templ, int templWidth, int templHeight,
        out int row, out int column, out double score)
    {
        int bestRow = 0;
        int bestCol = 0;
        long best = 0;
        bool have = false;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                long acc = 0;
                for (int i = 0; i < templHeight; i++)
                {
                    int rr = y + i;
                    if (rr >= height)
                        rr -= height;
                    for (int j = 0; j < templWidth; j++)
                    {
                        int cc = x + j;
                        if (cc >= width)
                            cc -= width;
                        acc += (long)templ[i * templWidth + j] * image[rr * width + cc];
                    }
                }
                if (!have || acc > best)
                {
                    best = acc;
                    bestRow = y;
                    bestCol = x;
                    have = true;
                }
            }
        }
        row = bestRow;
        column = bestCol;
        score = best;
    }

    internal static void TranslateCubicScalar(
        byte[] src, byte[] dst, int width, int height, int channels, double rowShift, double colShift)
    {
        if (!double.IsFinite(rowShift) || !double.IsFinite(colShift))
            throw new ArgumentException("位移必須是有限值");
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double srcRow = row + rowShift;
                double srcCol = col + colShift;
                for (int channel = 0; channel < channels; channel++)
                {
                    double sampled = FftSampleCubic(src, width, height, channels, channel, srcRow, srcCol);
                    dst[(row * width + col) * channels + channel] = FftRoundD(sampled);
                }
            }
        }
    }

    internal static void TranslateNearestScalar(
        byte[] src, byte[] dst, int width, int height, double rowShift, double colShift)
    {
        if (!double.IsFinite(rowShift) || !double.IsFinite(colShift))
            throw new ArgumentException("位移必須是有限值");
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int srcRow = FftRoundEven(row + rowShift);
                int srcCol = FftRoundEven(col + colShift);
                if (srcRow >= 0 && srcRow < height && srcCol >= 0 && srcCol < width)
                    dst[row * width + col] = src[srcRow * width + srcCol];
                else
                    dst[row * width + col] = 0;
            }
        }
    }

    static void Fft2Forward(double[] real, double[] imag, int width, int height)
    {
        for (int row = 0; row < height; row++)
            Fft1Forward(real, imag, row * width, width);
        var colReal = new double[height];
        var colImag = new double[height];
        for (int col = 0; col < width; col++)
        {
            for (int row = 0; row < height; row++)
            {
                colReal[row] = real[row * width + col];
                colImag[row] = imag[row * width + col];
            }
            Fft1Forward(colReal, colImag, 0, height);
            for (int row = 0; row < height; row++)
            {
                real[row * width + col] = colReal[row];
                imag[row * width + col] = colImag[row];
            }
        }
    }

    static void Fft2Inverse(double[] real, double[] imag, int width, int height)
    {
        int count = width * height;
        for (int i = 0; i < count; i++)
            imag[i] = -imag[i];
        Fft2Forward(real, imag, width, height);
        double scale = 1.0 / count;
        for (int i = 0; i < count; i++)
        {
            real[i] *= scale;
            imag[i] = -imag[i] * scale;
        }
    }

    static void Fft1Forward(double[] real, double[] imag, int offset, int n)
    {
        if (n == 1)
            return;
        if (FftPow2(n))
        {
            FftRadix2(real, imag, offset, n);
            return;
        }
        FftBluestein(real, imag, offset, n);
    }

    static bool FftPow2(int n) => n > 0 && (n & (n - 1)) == 0;

    static void FftRadix2(double[] real, double[] imag, int offset, int n)
    {
        int j = 0;
        for (int i = 1; i < n; i++)
        {
            int bit = n >> 1;
            while ((j & bit) != 0)
            {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j)
            {
                double tr = real[offset + i];
                double ti = imag[offset + i];
                real[offset + i] = real[offset + j];
                imag[offset + i] = imag[offset + j];
                real[offset + j] = tr;
                imag[offset + j] = ti;
            }
        }
        double pi = Math.Acos(-1.0);
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            for (int start = 0; start < n; start += len)
            {
                for (int k = 0; k < half; k++)
                {
                    double theta = -2.0 * pi * k / len;
                    double wr = Math.Cos(theta);
                    double wi = Math.Sin(theta);
                    int even = offset + start + k;
                    int odd = even + half;
                    double tr = wr * real[odd] - wi * imag[odd];
                    double ti = wr * imag[odd] + wi * real[odd];
                    real[odd] = real[even] - tr;
                    imag[odd] = imag[even] - ti;
                    real[even] += tr;
                    imag[even] += ti;
                }
            }
        }
    }

    static void FftRadix2Inverse(double[] real, double[] imag, int n)
    {
        double scale = 1.0 / n;
        for (int i = 0; i < n; i++)
            imag[i] = -imag[i];
        FftRadix2(real, imag, 0, n);
        for (int i = 0; i < n; i++)
        {
            real[i] *= scale;
            imag[i] = -imag[i] * scale;
        }
    }

    static void FftBluestein(double[] real, double[] imag, int offset, int n)
    {
        int m = 1;
        while (m < 2 * n - 1)
            m <<= 1;
        var chirpReal = new double[n];
        var chirpImag = new double[n];
        var ar = new double[m];
        var ai = new double[m];
        var br = new double[m];
        var bi = new double[m];
        double pi = Math.Acos(-1.0);
        long period = 2L * n;
        for (int k = 0; k < n; k++)
        {
            long square = (long)k * k;
            long reduced = square % period;
            double theta = -pi * reduced / n;
            chirpReal[k] = Math.Cos(theta);
            chirpImag[k] = Math.Sin(theta);
            ar[k] = real[offset + k] * chirpReal[k] - imag[offset + k] * chirpImag[k];
            ai[k] = real[offset + k] * chirpImag[k] + imag[offset + k] * chirpReal[k];
        }
        br[0] = chirpReal[0];
        bi[0] = -chirpImag[0];
        for (int k = 1; k < n; k++)
        {
            br[k] = chirpReal[k];
            bi[k] = -chirpImag[k];
            br[m - k] = chirpReal[k];
            bi[m - k] = -chirpImag[k];
        }
        FftRadix2(ar, ai, 0, m);
        FftRadix2(br, bi, 0, m);
        for (int k = 0; k < m; k++)
        {
            double tr = ar[k] * br[k] - ai[k] * bi[k];
            double ti = ar[k] * bi[k] + ai[k] * br[k];
            ar[k] = tr;
            ai[k] = ti;
        }
        FftRadix2Inverse(ar, ai, m);
        for (int k = 0; k < n; k++)
        {
            real[offset + k] = chirpReal[k] * ar[k] - chirpImag[k] * ai[k];
            imag[offset + k] = chirpReal[k] * ai[k] + chirpImag[k] * ar[k];
        }
    }

    static double FftCubic(double offset)
    {
        double span = Math.Abs(offset);
        double square = span * span;
        double cube = square * span;
        if (span <= 1.0)
            return 1.5 * cube - 2.5 * square + 1.0;
        if (span < 2.0)
            return -0.5 * cube + 2.5 * square - 4.0 * span + 2.0;
        return 0;
    }

    static double FftSampleCubic(byte[] src, int width, int height, int channels, int channel, double srcRow, double srcCol)
    {
        int row0 = (int)Math.Floor(srcRow);
        int col0 = (int)Math.Floor(srcCol);
        double rowFrac = srcRow - row0;
        double colFrac = srcCol - col0;
        double total = 0;
        for (int rowOffset = -1; rowOffset <= 2; rowOffset++)
        {
            double rowWeight = FftCubic(rowOffset - rowFrac);
            int rawRow = row0 + rowOffset;
            for (int colOffset = -1; colOffset <= 2; colOffset++)
            {
                double colWeight = FftCubic(colOffset - colFrac);
                int rawCol = col0 + colOffset;
                if (rawRow >= 0 && rawRow < height && rawCol >= 0 && rawCol < width)
                    total += src[(rawRow * width + rawCol) * channels + channel] * rowWeight * colWeight;
            }
        }
        return total;
    }

    static double FftFraction(double positive, double negative, double peak)
    {
        if (positive >= negative)
        {
            double denom = peak + positive;
            return denom != 0 ? positive / denom : 0;
        }
        double other = peak + negative;
        return other != 0 ? -negative / other : 0;
    }

    static double FftPlace(int index, double part, int size)
    {
        double value = index + part;
        if (!double.IsFinite(value) || size < 1)
            return 0;
        double wrapped = value % size;
        if (wrapped < 0)
            wrapped += size;
        double nearest = FftRoundEven(wrapped);
        if (Math.Abs(wrapped - nearest) < 1e-6)
            return FftWrap((int)nearest, size);
        return wrapped;
    }

    static int FftWrap(int value, int size)
    {
        int wrapped = value % size;
        if (wrapped < 0)
            wrapped += size;
        return wrapped;
    }

    static int FftRoundEven(double value)
    {
        if (!double.IsFinite(value))
            return 0;
        if (value >= int.MaxValue)
            return int.MaxValue;
        if (value <= int.MinValue)
            return int.MinValue;
        double truncated = Math.Floor(value);
        double frac = value - truncated;
        int whole = (int)truncated;
        if (frac > 0.5)
            return whole + 1;
        if (frac < 0.5)
            return whole;
        if ((whole & 1) == 0)
            return whole;
        return whole + 1;
    }

    static byte FftRoundD(double value)
    {
        if (!(value > 0.0))
            return 0;
        if (value >= 255.0)
            return 255;
        int whole = (int)value;
        double frac = value - whole;
        int rounded = frac > 0.5 ? whole + 1 : frac < 0.5 ? whole : ((whole & 1) != 0 ? whole + 1 : whole);
        return rounded > 255 ? (byte)255 : (byte)rounded;
    }

    static double FftHypot(double x, double y)
    {
        double ax = Math.Abs(x);
        double ay = Math.Abs(y);
        if (ax < ay)
        {
            double swap = ax;
            ax = ay;
            ay = swap;
        }
        if (ax == 0)
            return 0;
        double ratio = ay / ax;
        return ax * Math.Sqrt(1 + ratio * ratio);
    }

    static byte[] FftDomainMask(ImageBuffer image)
    {
        var mask = new byte[image.Width * image.Height];
        Region domain = image.Domain!;
        for (int index = 0; index < domain.Rows.Length; index++)
        {
            int row = domain.Rows[index];
            int column = domain.Columns[index];
            int length = domain.Lengths[index];
            int offset = row * image.Width + column;
            for (int step = 0; step < length; step++)
                mask[offset + step] = 255;
        }
        return mask;
    }

    static Region FftRegionFromMask(int width, int height, byte[] mask)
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
