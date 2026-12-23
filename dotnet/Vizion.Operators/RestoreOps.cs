namespace Vizion;

public static partial class Operators
{
    /// <summary>每個像素把原本的通道依序寫出，最後再接上第二張同一位置的灰階。灰階加灰階得到兩通道，三通道彩色再接一通道得到四通道，排列和 OpenCV 的 merge／dstack 相同。</summary>
    /// <remarks>在後面加一個通道。第二張必須是相同尺寸的灰階。彩色圖再加一通道後，access_channel 的紅綠藍編號不再適用。</remarks>
    /// <example>
    /// <code>Vizion.append_channel (Image, Gray, Extended)</code>
    /// </example>
    /// <param name="image">原本的影像。</param>
    /// <param name="extra">要接上的灰階通道。</param>
    /// <returns>多一個通道的影像。定義域沿用第一張。</returns>
    public static ImageBuffer AppendChannel(ImageBuffer image, ImageBuffer extra)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (extra == null)
            throw new ArgumentNullException(nameof(extra));
        if (extra.Channels != 1)
            throw new ArgumentException("加上的通道必須是灰階");
        if (extra.Width != image.Width || extra.Height != image.Height)
            throw new ArgumentException("加上的通道必須是相同尺寸");
        if (image.Channels != 1 && image.Channels != 3)
            throw new ArgumentException("原本的影像只能是灰階或三通道彩色");
        int channels = image.Channels + 1;
        var merged = new byte[image.Width * image.Height * channels];
        if (!NativeCore.TryAppendChannel(image.Pixels, image.Channels, extra.Pixels, merged, image.Width, image.Height))
        {
            int plane = image.Width * image.Height;
            for (int index = 0; index < plane; index++)
            {
                for (int channel = 0; channel < image.Channels; channel++)
                    merged[index * channels + channel] = image.Pixels[index * image.Channels + channel];
                merged[index * channels + image.Channels] = extra.Pixels[index];
            }
        }
        return ImageBuffer.Wrap(image.Width, image.Height, channels, merged, image.Domain);
    }

    /// <summary>三張相同尺寸的灰階依色彩空間做 OpenCV 8 位元反轉換。hsv 的 H 是 0 到 180，先除以 255 再依扇區內插，最後五成雙捨入。lab 走 OpenCV 5 的整數查表。yuv 用全範圍 BT.601 固定點。輸出依序是紅、綠、藍。</summary>
    /// <remarks>把其他色彩空間轉回紅綠藍。輸入範圍要和 trans_from_rgb 相同。</remarks>
    /// <example>
    /// <code>Vizion.trans_to_rgb (H, S, V, Red, Green, Blue, 'hsv')</code>
    /// </example>
    /// <param name="first">第一通道。</param>
    /// <param name="second">第二通道。</param>
    /// <param name="third">第三通道。</param>
    /// <param name="colorSpace">hsv、lab 或 yuv。</param>
    /// <returns>依序是紅、綠、藍。定義域取第一張。</returns>
    public static ImageBuffer[] TransToRgb(ImageBuffer first, ImageBuffer second, ImageBuffer third, string colorSpace)
    {
        RequireGray(first, second, third, "三張輸入都要是相同尺寸的灰階");
        int space = ColorSpace(colorSpace);
        int plane = first.Width * first.Height;
        var red = new byte[plane];
        var green = new byte[plane];
        var blue = new byte[plane];
        if (!NativeCore.TryTransToRgb(first.Pixels, second.Pixels, third.Pixels, red, green, blue, plane, space))
            ConvertToRgb(first.Pixels, second.Pixels, third.Pixels, red, green, blue, plane, space);
        return new[]
        {
            ImageBuffer.Wrap(first.Width, first.Height, 1, red, first.Domain),
            ImageBuffer.Wrap(first.Width, first.Height, 1, green, first.Domain),
            ImageBuffer.Wrap(first.Width, first.Height, 1, blue, first.Domain),
        };
    }

    /// <summary>灰階 Bayer 圖用 OpenCV 預設的雙線性內插補齊缺少的顏色。名稱描述左上兩像素的排列：bayer_rg 對應 OpenCV 的 BG2BGR。高或寬不超過 2 時結果全 0。輸出以 BGR 存放，通道 1 是紅。</summary>
    /// <remarks>把 Bayer 圖轉成彩色。邊緣像素比較不可靠。</remarks>
    /// <example>
    /// <code>Vizion.cfa_to_rgb (CFAImage, RGBImage, 'bayer_rg')</code>
    /// </example>
    /// <param name="image">Bayer 灰階圖。</param>
    /// <param name="cfaType">bayer_rg、bayer_gr、bayer_bg 或 bayer_gb。</param>
    /// <returns>彩色影像。定義域沿用輸入。</returns>
    public static ImageBuffer CfaToRgb(ImageBuffer image, string cfaType)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (image.Channels != 1)
            throw new ArgumentException("CFA 輸入要是灰階圖");
        int kind = CfaKind(cfaType);
        var color = new byte[image.Width * image.Height * 3];
        if (!NativeCore.TryCfaToRgb(image.Pixels, color, image.Width, image.Height, kind))
            Demosaic(image.Pixels, color, image.Width, image.Height, kind);
        return ImageBuffer.Wrap(image.Width, image.Height, 3, color, image.Domain);
    }

    /// <summary>區域裡的像素用 OpenCV Telea、半徑 3 修補。先在洞緣做快速推進得到距離，再由外向內用已知鄰域的加權平均加上正規化梯度。空區域直接複製原圖。這不是調和函數，數值和 HALCON 不同。</summary>
    /// <remarks>修補區域裡的像素。影像和區域的尺寸要相同。</remarks>
    /// <example>
    /// <code>Vizion.harmonic_interpolation (Image, Region, ImageInpainted)</code>
    /// </example>
    /// <param name="image">輸入影像，灰階或三通道彩色。</param>
    /// <param name="region">要修補的區域。</param>
    /// <returns>修補後影像。定義域沿用輸入。</returns>
    public static ImageBuffer HarmonicInterpolation(ImageBuffer image, Region region)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (region == null)
            throw new ArgumentNullException(nameof(region));
        if (image.Channels != 1 && image.Channels != 3)
            throw new ArgumentException("修補只接受灰階或三通道彩色");
        if (image.Width != region.Width || image.Height != region.Height)
            throw new ArgumentException("影像和區域的尺寸不同");
        byte[] mask = MaskFromRegion(region);
        var filled = new byte[image.Pixels.Length];
        if (!NativeCore.TryTelea(image.Pixels, mask, filled, image.Width, image.Height, image.Channels, 3))
            Telea(image.Pixels, mask, filled, image.Width, image.Height, image.Channels, 3);
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, filled, image.Domain);
    }

    /// <summary>每個像素用空間高斯與灰階高斯的乘積加權平均。半徑是空間標準差乘 1.5 再五成雙捨入，至少 1，對應 OpenCV 的 d=0。邊界用 REFLECT_101。彩色三通道一起算，灰階差是三通道絕對差的和。</summary>
    /// <remarks>雙邊濾波。平滑時保留灰階差很大的邊緣。兩個標準差都要是有限的正數。</remarks>
    /// <example>
    /// <code>Vizion.bilateral_filter (Image, ImageBilateral, 3, 20)</code>
    /// </example>
    /// <param name="image">輸入影像，灰階或三通道彩色。</param>
    /// <param name="sigmaSpatial">空間標準差，像素。</param>
    /// <param name="sigmaRange">灰階標準差。</param>
    /// <returns>濾波後影像。定義域沿用輸入。</returns>
    public static ImageBuffer BilateralFilter(ImageBuffer image, double sigmaSpatial, double sigmaRange)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (image.Channels != 1 && image.Channels != 3)
            throw new ArgumentException("雙邊濾波只接受灰階或三通道彩色");
        if (!double.IsFinite(sigmaSpatial) || !double.IsFinite(sigmaRange) || sigmaSpatial <= 0 || sigmaRange <= 0)
            throw new ArgumentOutOfRangeException(nameof(sigmaSpatial), "SigmaSpatial 和 SigmaRange 都要大於 0");
        var filtered = new byte[image.Pixels.Length];
        if (!NativeCore.TryBilateral(image.Pixels, filtered, image.Width, image.Height, image.Channels, sigmaSpatial, sigmaRange))
            Bilateral(image.Pixels, filtered, image.Width, image.Height, image.Channels, sigmaSpatial, sigmaRange);
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, filtered, image.Domain);
    }

    static int CfaKind(string cfaType)
    {
        if (cfaType == null)
            throw new ArgumentNullException(nameof(cfaType));
        string name = cfaType.Trim().ToLowerInvariant().Replace(" ", "").Replace("-", "");
        if (name == "bayer_rg")
            return 0;
        if (name == "bayer_gr")
            return 1;
        if (name == "bayer_bg")
            return 2;
        if (name == "bayer_gb")
            return 3;
        throw new ArgumentException("CFAType 只能是 bayer_rg、bayer_gr、bayer_bg 或 bayer_gb");
    }

    static byte[] MaskFromRegion(Region region)
    {
        var mask = new byte[region.Width * region.Height];
        for (int i = 0; i < region.Rows.Length; i++)
        {
            int row = region.Rows[i];
            int column = region.Columns[i];
            int length = region.Lengths[i];
            if ((uint)row >= (uint)region.Height || length <= 0)
                continue;
            if (column < 0)
            {
                length += column;
                column = 0;
            }
            if (column >= region.Width || length <= 0)
                continue;
            if (column + length > region.Width)
                length = region.Width - column;
            int offset = row * region.Width + column;
            for (int step = 0; step < length; step++)
                mask[offset + step] = 255;
        }
        return mask;
    }

    static int RestoreRoundEven(double value)
    {
        double floor = Math.Floor(value);
        double frac = value - floor;
        int whole = (int)floor;
        if (frac > 0.5)
            return whole + 1;
        if (frac < 0.5)
            return whole;
        return (whole & 1) != 0 ? whole + 1 : whole;
    }

    static byte SatRound(float value)
    {
        int rounded = RestoreRoundEven(value);
        if (rounded < 0)
            return 0;
        if (rounded > 255)
            return 255;
        return (byte)rounded;
    }

    static int RestoreDescale(int value, int shift) => (value + (1 << (shift - 1))) >> shift;

    static byte ClipByte(int value)
    {
        if (value < 0)
            return 0;
        if (value > 255)
            return 255;
        return (byte)value;
    }

    static void ConvertToRgb(byte[] first, byte[] second, byte[] third, byte[] red, byte[] green, byte[] blue, int count, int space)
    {
        if (space == 1)
            EnsureLab();
        for (int index = 0; index < count; index++)
        {
            if (space == 0)
                HsvToRgb(first[index], second[index], third[index], out red[index], out green[index], out blue[index]);
            else if (space == 1)
                LabToRgb(first[index], second[index], third[index], out red[index], out green[index], out blue[index]);
            else
                YuvToRgb(first[index], second[index], third[index], out red[index], out green[index], out blue[index]);
        }
    }

    static void HsvToRgb(byte hue, byte sat, byte val, out byte red, out byte green, out byte blue)
    {
        float h = hue;
        float s = sat * (1f / 255f);
        float v = val * (1f / 255f);
        float b, g, r;
        if (s == 0f)
        {
            b = g = r = v;
        }
        else
        {
            int[][] sectorData = { new[] { 1, 3, 0 }, new[] { 1, 0, 2 }, new[] { 3, 0, 1 }, new[] { 0, 2, 1 }, new[] { 0, 1, 3 }, new[] { 2, 1, 0 } };
            h *= 6f / 180f;
            int sector = (int)MathF.Floor(h);
            h -= sector;
            sector %= 6;
            if (sector < 0)
                sector += 6;
            float[] tab = { v, v * (1f - s), v * (1f - s * h), v * (1f - s * (1f - h)) };
            b = tab[sectorData[sector][0]];
            g = tab[sectorData[sector][1]];
            r = tab[sectorData[sector][2]];
        }
        blue = SatRound(b * 255f);
        green = SatRound(g * 255f);
        red = SatRound(r * 255f);
    }

    static void YuvToRgb(byte y, byte u, byte v, out byte red, out byte green, out byte blue)
    {
        int uu = u - 128;
        int vv = v - 128;
        blue = ClipByte(y + RestoreDescale(uu * 33292, 14));
        green = ClipByte(y + RestoreDescale(uu * -6472 + vv * -9519, 14));
        red = ClipByte(y + RestoreDescale(vv * 18678, 14));
    }

    static ushort[]? labYf;
    static int[]? labAb;
    static ushort[]? labInv;

    static void EnsureLab()
    {
        if (labYf != null)
            return;
        var yf = new ushort[512];
        for (int i = 0; i < 256; i++)
        {
            int y, ify;
            if (i <= 20)
            {
                y = RestoreRoundEven(i * 16384.0 * 20.0 * 9.0 / (17.0 * 29.0 * 29.0 * 29.0));
                ify = RestoreRoundEven(16384.0 * (16.0 / 116.0 + i * 5.0 / (3.0 * 17.0 * 29.0)));
            }
            else
            {
                double fy = i * 100.0 * 16384.0 / (255.0 * 116.0) + 16.0 * 16384.0 / 116.0;
                ify = RestoreRoundEven(fy);
                y = RestoreRoundEven(fy * fy * fy / (16384.0 * 16384.0));
            }
            yf[i * 2] = (ushort)y;
            yf[i * 2 + 1] = (ushort)ify;
        }
        var ab = new int[16384 * 9 / 4];
        for (int i = -8145; i < 16384 * 9 / 4 - 8145; i++)
        {
            int v = i <= 3390
                ? i * 108 / 841 - (16384 * 16 / 116) * 108 / 841
                : i * i / 16384 * i / 16384;
            ab[i + 8145] = v;
        }
        var inv = new ushort[4096];
        for (int i = 0; i < 4096; i++)
        {
            double x = i / 4096.0;
            double y = x <= 0.0031308 ? x * 12.92 : 1.055 * Math.Pow(x, 1.0 / 2.4) - 0.055;
            int rounded = RestoreRoundEven(255.0 * y);
            if (rounded < 0)
                rounded = 0;
            if (rounded > 255)
                rounded = 255;
            inv[i] = (ushort)rounded;
        }
        labYf = yf;
        labAb = ab;
        labInv = inv;
    }

    static void LabToRgb(byte lightness, byte aa, byte bb, out byte red, out byte green, out byte blue)
    {
        int[] coeffs = { 217, -836, 4715, -3773, 7684, 185, 12615, -6296, -2223 };
        int y = labYf![lightness * 2];
        int ify = labYf[lightness * 2 + 1];
        int adiv = ((5 * aa * 53687 + (1 << 7)) >> 13) - 128 * 16384 / 500;
        int bdiv = ((bb * 41943 + (1 << 4)) >> 9) - 128 * 16384 / 200 + 1;
        int ix = Math.Clamp(ify + adiv + 8145, 0, labAb!.Length - 1);
        int iz = Math.Clamp(ify - bdiv + 8145, 0, labAb.Length - 1);
        int x = labAb[ix];
        int z = labAb[iz];
        blue = LabChannel(RestoreDescale(coeffs[0] * x + coeffs[1] * y + coeffs[2] * z, 14));
        green = LabChannel(RestoreDescale(coeffs[3] * x + coeffs[4] * y + coeffs[5] * z, 14));
        red = LabChannel(RestoreDescale(coeffs[6] * x + coeffs[7] * y + coeffs[8] * z, 14));
    }

    static byte LabChannel(int value)
    {
        if (value < 0)
            value = 0;
        if (value > 4095)
            value = 4095;
        return (byte)labInv![value];
    }

    static void Demosaic(byte[] src, byte[] dst, int width, int height, int kind)
    {
        int blue = kind == 0 || kind == 1 ? -1 : 1;
        int startGreen = kind == 1 || kind == 3 ? 1 : 0;
        Array.Clear(dst);
        int innerW = width - 2;
        int innerH = height - 2;
        if (innerH > 0 && innerW > 0)
        {
            for (int row = 0; row < innerH; row++)
            {
                int bayer = row * width;
                int outp = ((row + 1) * width + 1) * 3 + 1;
                int end = bayer + innerW;
                int green = startGreen;
                int blueSign = blue;
                if ((row & 1) != 0)
                {
                    blueSign = -blueSign;
                    green = green == 0 ? 1 : 0;
                }
                if (green != 0)
                {
                    int t0 = (src[bayer + 1] + src[bayer + width * 2 + 1] + 1) >> 1;
                    int t1 = (src[bayer + width] + src[bayer + width + 2] + 1) >> 1;
                    dst[outp - blueSign] = (byte)t0;
                    dst[outp] = src[bayer + width + 1];
                    dst[outp + blueSign] = (byte)t1;
                    bayer++;
                    outp += 3;
                }
                if (blueSign > 0)
                {
                    while (bayer <= end - 2)
                    {
                        int t0 = (src[bayer] + src[bayer + 2] + src[bayer + width * 2] + src[bayer + width * 2 + 2] + 2) >> 2;
                        int t1 = (src[bayer + 1] + src[bayer + width] + src[bayer + width + 2] + src[bayer + width * 2 + 1] + 2) >> 2;
                        dst[outp - 1] = (byte)t0;
                        dst[outp] = (byte)t1;
                        dst[outp + 1] = src[bayer + width + 1];
                        t0 = (src[bayer + 2] + src[bayer + width * 2 + 2] + 1) >> 1;
                        t1 = (src[bayer + width + 1] + src[bayer + width + 3] + 1) >> 1;
                        dst[outp + 2] = (byte)t0;
                        dst[outp + 3] = src[bayer + width + 2];
                        dst[outp + 4] = (byte)t1;
                        bayer += 2;
                        outp += 6;
                    }
                }
                else
                {
                    while (bayer <= end - 2)
                    {
                        int t0 = (src[bayer] + src[bayer + 2] + src[bayer + width * 2] + src[bayer + width * 2 + 2] + 2) >> 2;
                        int t1 = (src[bayer + 1] + src[bayer + width] + src[bayer + width + 2] + src[bayer + width * 2 + 1] + 2) >> 2;
                        dst[outp + 1] = (byte)t0;
                        dst[outp] = (byte)t1;
                        dst[outp - 1] = src[bayer + width + 1];
                        t0 = (src[bayer + 2] + src[bayer + width * 2 + 2] + 1) >> 1;
                        t1 = (src[bayer + width + 1] + src[bayer + width + 3] + 1) >> 1;
                        dst[outp + 4] = (byte)t0;
                        dst[outp + 3] = src[bayer + width + 2];
                        dst[outp + 2] = (byte)t1;
                        bayer += 2;
                        outp += 6;
                    }
                }
                if (bayer < end)
                {
                    int t0 = (src[bayer] + src[bayer + 2] + src[bayer + width * 2] + src[bayer + width * 2 + 2] + 2) >> 2;
                    int t1 = (src[bayer + 1] + src[bayer + width] + src[bayer + width + 2] + src[bayer + width * 2 + 1] + 2) >> 2;
                    dst[outp - blueSign] = (byte)t0;
                    dst[outp] = (byte)t1;
                    dst[outp + blueSign] = src[bayer + width + 1];
                }
                int rowDst = ((row + 1) * width + 1) * 3 + 1;
                dst[rowDst - 4] = dst[rowDst - 1];
                dst[rowDst - 3] = dst[rowDst];
                dst[rowDst - 2] = dst[rowDst + 1];
                dst[rowDst + innerW * 3 - 1] = dst[rowDst + innerW * 3 - 4];
                dst[rowDst + innerW * 3] = dst[rowDst + innerW * 3 - 3];
                dst[rowDst + innerW * 3 + 1] = dst[rowDst + innerW * 3 - 2];
            }
        }
        if (height > 2)
        {
            Buffer.BlockCopy(dst, width * 3, dst, 0, width * 3);
            Buffer.BlockCopy(dst, (height - 2) * width * 3, dst, (height - 1) * width * 3, width * 3);
        }
    }

    static void Bilateral(byte[] src, byte[] dst, int width, int height, int channels, double sigmaSpatial, double sigmaRange)
    {
        if (sigmaRange <= 1e-6 || sigmaSpatial <= 1e-6)
        {
            Buffer.BlockCopy(src, 0, dst, 0, src.Length);
            return;
        }
        if (sigmaSpatial > 1000000.0)
            throw new ArgumentOutOfRangeException(nameof(sigmaSpatial), "SigmaSpatial 太大");
        int radius = RestoreRoundEven(sigmaSpatial * 1.5);
        if (radius < 1)
            radius = 1;
        if (radius > 1000000)
            throw new ArgumentOutOfRangeException(nameof(sigmaSpatial), "SigmaSpatial 太大");
        int diameter = radius * 2 + 1;
        int tempW = width + radius * 2;
        int tempH = height + radius * 2;
        var temp = new byte[tempW * tempH * channels];
        for (int row = 0; row < tempH; row++)
        {
            int srcRow = RestoreReflect101(row - radius, height);
            for (int col = 0; col < tempW; col++)
            {
                int srcCol = RestoreReflect101(col - radius, width);
                for (int channel = 0; channel < channels; channel++)
                    temp[(row * tempW + col) * channels + channel] = src[(srcRow * width + srcCol) * channels + channel];
            }
        }
        float colorCoeff = (float)(-0.5 / (sigmaRange * sigmaRange));
        float spaceCoeff = (float)(-0.5 / (sigmaSpatial * sigmaSpatial));
        var colorWeight = new float[channels * 256];
        for (int i = 0; i < colorWeight.Length; i++)
            colorWeight[i] = (float)Math.Exp(i * (double)i * colorCoeff);
        var spaceWeight = new float[diameter * diameter];
        var spaceOfs = new int[diameter * diameter];
        int maxk = 0;
        for (int i = -radius; i <= radius; i++)
        {
            for (int j = -radius; j <= radius; j++)
            {
                double r = Math.Sqrt(i * (double)i + j * (double)j);
                if (r > radius)
                    continue;
                spaceWeight[maxk] = (float)Math.Exp(r * r * spaceCoeff);
                spaceOfs[maxk] = (i * tempW + j) * channels;
                maxk++;
            }
        }
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int center = ((row + radius) * tempW + (col + radius)) * channels;
                if (channels == 1)
                {
                    float wsum = 0f;
                    float sum = 0f;
                    for (int k = 0; k < maxk; k++)
                    {
                        byte value = temp[center + spaceOfs[k]];
                        float weight = spaceWeight[k] * colorWeight[Math.Abs(value - temp[center])];
                        wsum += weight;
                        sum += value * weight;
                    }
                    dst[row * width + col] = SatRound(sum / wsum);
                }
                else
                {
                    float wsum = 0f, sumB = 0f, sumG = 0f, sumR = 0f;
                    for (int k = 0; k < maxk; k++)
                    {
                        int sample = center + spaceOfs[k];
                        int diff = Math.Abs(temp[sample] - temp[center]) + Math.Abs(temp[sample + 1] - temp[center + 1]) + Math.Abs(temp[sample + 2] - temp[center + 2]);
                        float weight = spaceWeight[k] * colorWeight[diff];
                        wsum += weight;
                        sumB += temp[sample] * weight;
                        sumG += temp[sample + 1] * weight;
                        sumR += temp[sample + 2] * weight;
                    }
                    wsum = 1f / wsum;
                    int pixel = (row * width + col) * 3;
                    dst[pixel] = SatRound(sumB * wsum);
                    dst[pixel + 1] = SatRound(sumG * wsum);
                    dst[pixel + 2] = SatRound(sumR * wsum);
                }
            }
        }
    }

    static int RestoreReflect101(int position, int length)
    {
        if (length <= 1)
            return 0;
        while (position < 0 || position >= length)
        {
            if (position < 0)
                position = -position;
            else
                position = length * 2 - position - 2;
        }
        return position;
    }

    const int TeleaKnown = 0;
    const int TeleaBand = 1;
    const int TeleaInside = 2;
    const int TeleaChange = 3;

    static void Telea(byte[] src, byte[] mask, byte[] dst, int width, int height, int channels, int radius)
    {
        Buffer.BlockCopy(src, 0, dst, 0, src.Length);
        int rows = height + 2;
        int cols = width + 2;
        int padded = rows * cols;
        var flags = new byte[padded];
        var dist = new float[padded];
        for (int i = 0; i < padded; i++)
            dist[i] = 1e6f;
        bool any = false;
        for (int i = 0; i < height; i++)
        {
            for (int j = 0; j < width; j++)
            {
                if (mask[i * width + j] != 0)
                {
                    flags[(i + 1) * cols + j + 1] = TeleaInside;
                    any = true;
                }
            }
        }
        if (!any)
            return;
        var band = new byte[padded];
        CrossDilate(flags, band, rows, cols);
        for (int i = 0; i < padded; i++)
            band[i] = band[i] != 0 && flags[i] == 0 ? (byte)1 : (byte)0;
        ClearBorder(band, rows, cols);
        var heap = new TeleaHeap();
        var outer = new TeleaHeap();
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (band[i * cols + j] == 0)
                    continue;
                heap.Push(i, j, 0f);
                outer.Push(i, j, 0f);
                dist[i * cols + j] = 0f;
            }
        }
        var ring = new byte[padded];
        RectDilate(flags, ring, rows, cols, radius);
        for (int i = 0; i < padded; i++)
            ring[i] = ring[i] != 0 && flags[i] == 0 && band[i] == 0 ? (byte)TeleaInside : (byte)0;
        ClearBorder(ring, rows, cols);
        while (outer.Pop(out int oi, out int oj))
        {
            ring[oi * cols + oj] = TeleaChange;
            TryOuter(ring, dist, rows, cols, oi - 1, oj, outer);
            TryOuter(ring, dist, rows, cols, oi, oj - 1, outer);
            TryOuter(ring, dist, rows, cols, oi + 1, oj, outer);
            TryOuter(ring, dist, rows, cols, oi, oj + 1, outer);
        }
        for (int i = 0; i < padded; i++)
        {
            if (ring[i] == TeleaChange)
                dist[i] = -dist[i];
        }
        while (heap.Pop(out int hi, out int hj))
        {
            flags[hi * cols + hj] = TeleaKnown;
            TryFill(dst, flags, dist, width, height, channels, rows, cols, hi - 1, hj, radius, heap);
            TryFill(dst, flags, dist, width, height, channels, rows, cols, hi, hj - 1, radius, heap);
            TryFill(dst, flags, dist, width, height, channels, rows, cols, hi + 1, hj, radius, heap);
            TryFill(dst, flags, dist, width, height, channels, rows, cols, hi, hj + 1, radius, heap);
        }
    }

    static void TryOuter(byte[] ring, float[] dist, int rows, int cols, int i, int j, TeleaHeap heap)
    {
        if (i <= 0 || j <= 0 || i > rows - 1 || j > cols - 1)
            return;
        if (ring[i * cols + j] != TeleaInside)
            return;
        float step = FmmMin(i, j, ring, dist, cols);
        dist[i * cols + j] = step;
        ring[i * cols + j] = TeleaBand;
        heap.Push(i, j, step);
    }

    static void TryFill(byte[] image, byte[] flags, float[] dist, int width, int height, int channels, int rows, int cols, int i, int j, int radius, TeleaHeap heap)
    {
        if (i <= 0 || j <= 0 || i > rows - 1 || j > cols - 1)
            return;
        if (flags[i * cols + j] != TeleaInside)
            return;
        float step = FmmMin(i, j, flags, dist, cols);
        dist[i * cols + j] = step;
        for (int channel = 0; channel < channels; channel++)
            TeleaFill(image, width, height, channels, channel, flags, dist, rows, cols, i, j, radius, channels == 3);
        flags[i * cols + j] = TeleaBand;
        heap.Push(i, j, step);
    }

    static float FmmMin(int i, int j, byte[] flags, float[] dist, int cols)
    {
        float a = FmmSolve(i - 1, j, i, j - 1, flags, dist, cols);
        float b = FmmSolve(i + 1, j, i, j - 1, flags, dist, cols);
        float c = FmmSolve(i - 1, j, i, j + 1, flags, dist, cols);
        float d = FmmSolve(i + 1, j, i, j + 1, flags, dist, cols);
        return Math.Min(Math.Min(a, b), Math.Min(c, d));
    }

    static float FmmSolve(int i1, int j1, int i2, int j2, byte[] flags, float[] dist, int cols)
    {
        double a11 = dist[i1 * cols + j1];
        double a22 = dist[i2 * cols + j2];
        double m12 = Math.Min(a11, a22);
        double sol;
        if (flags[i1 * cols + j1] != TeleaInside)
        {
            if (flags[i2 * cols + j2] != TeleaInside)
                sol = Math.Abs(a11 - a22) >= 1.0 ? 1.0 + m12 : (a11 + a22 + Math.Sqrt(2.0 - (a11 - a22) * (a11 - a22))) * 0.5;
            else
                sol = 1.0 + a11;
        }
        else if (flags[i2 * cols + j2] != TeleaInside)
            sol = 1.0 + a22;
        else
            sol = 1.0 + m12;
        return (float)sol;
    }

    static void TeleaFill(byte[] image, int width, int height, int channels, int channel, byte[] flags, float[] dist, int rows, int cols, int i, int j, int radius, bool color)
    {
        float gx, gy;
        if (flags[i * cols + j + 1] != TeleaInside)
            gx = flags[i * cols + j - 1] != TeleaInside ? (dist[i * cols + j + 1] - dist[i * cols + j - 1]) * 0.5f : dist[i * cols + j + 1] - dist[i * cols + j];
        else
            gx = flags[i * cols + j - 1] != TeleaInside ? dist[i * cols + j] - dist[i * cols + j - 1] : 0f;
        if (flags[(i + 1) * cols + j] != TeleaInside)
            gy = flags[(i - 1) * cols + j] != TeleaInside ? (dist[(i + 1) * cols + j] - dist[(i - 1) * cols + j]) * 0.5f : dist[(i + 1) * cols + j] - dist[i * cols + j];
        else
            gy = flags[(i - 1) * cols + j] != TeleaInside ? dist[i * cols + j] - dist[(i - 1) * cols + j] : 0f;
        float ia = 0f, jx = 0f, jy = 0f, sum = 1e-20f;
        for (int k = i - radius; k <= i + radius; k++)
        {
            int km = RestoreClampIndex(k - 1 + (k == 1 ? 1 : 0), height);
            int kp = RestoreClampIndex(k - 1 - (k == rows - 2 ? 1 : 0), height);
            for (int l = j - radius; l <= j + radius; l++)
            {
                int lm = RestoreClampIndex(l - 1 + (l == 1 ? 1 : 0), width);
                int lp = RestoreClampIndex(l - 1 - (l == cols - 2 ? 1 : 0), width);
                if (!(k > 0 && l > 0 && k < rows - 1 && l < cols - 1))
                    continue;
                if (flags[k * cols + l] == TeleaInside)
                    continue;
                if ((l - j) * (l - j) + (k - i) * (k - i) > radius * radius)
                    continue;
                float ry = i - k;
                float rx = j - l;
                float length = rx * rx + ry * ry;
                if (length <= 0f)
                    continue;
                float dstW = (float)(1.0 / (length * Math.Sqrt(length)));
                float lev = (float)(1.0 / (1.0 + Math.Abs(dist[k * cols + l] - dist[i * cols + j])));
                float dir = rx * gx + ry * gy;
                if (Math.Abs(dir) <= 0.01f)
                    dir = 0.000001f;
                float weight = Math.Abs(dstW * lev * dir);
                float gix, giy;
                if (flags[k * cols + l + 1] != TeleaInside)
                {
                    if (flags[k * cols + l - 1] != TeleaInside)
                        gix = (image[(km * width + RestoreClampIndex(lp + 1, width)) * channels + channel] - image[(km * width + RestoreClampIndex(lm - 1, width)) * channels + channel]) * 2f;
                    else
                        gix = image[(km * width + RestoreClampIndex(lp + 1, width)) * channels + channel] - image[(km * width + lm) * channels + channel];
                }
                else
                    gix = flags[k * cols + l - 1] != TeleaInside ? image[(km * width + lp) * channels + channel] - image[(km * width + RestoreClampIndex(lm - 1, width)) * channels + channel] : 0f;
                if (flags[(k + 1) * cols + l] != TeleaInside)
                {
                    if (flags[(k - 1) * cols + l] != TeleaInside)
                        giy = (image[(RestoreClampIndex(kp + 1, height) * width + lm) * channels + channel] - image[(RestoreClampIndex(km - 1, height) * width + lm) * channels + channel]) * 2f;
                    else
                        giy = image[(RestoreClampIndex(kp + 1, height) * width + lm) * channels + channel] - image[(km * width + lm) * channels + channel];
                }
                else
                    giy = flags[(k - 1) * cols + l] != TeleaInside ? image[(kp * width + lm) * channels + channel] - image[(RestoreClampIndex(km - 1, height) * width + lm) * channels + channel] : 0f;
                ia += weight * image[((k - 1) * width + (l - 1)) * channels + channel];
                jx -= weight * (gix * rx);
                jy -= weight * (giy * ry);
                sum += weight;
            }
        }
        float sat = ia / sum + (jx + jy) / ((float)Math.Sqrt(jx * jx + jy * jy) + 1e-20f);
        int rounded = RestoreRoundEven(sat + 0.5);
        if (rounded < 0)
            rounded = 0;
        if (rounded > 255)
            rounded = 255;
        image[((i - 1) * width + (j - 1)) * channels + channel] = (byte)rounded;
        _ = color;
    }

    static int RestoreClampIndex(int value, int limit)
    {
        if (value < 0)
            return 0;
        if (value >= limit)
            return limit - 1;
        return value;
    }

    static void CrossDilate(byte[] src, byte[] dst, int rows, int cols)
    {
        Array.Clear(dst);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (src[i * cols + j] == 0)
                    continue;
                dst[i * cols + j] = 1;
                if (i > 0) dst[(i - 1) * cols + j] = 1;
                if (i + 1 < rows) dst[(i + 1) * cols + j] = 1;
                if (j > 0) dst[i * cols + j - 1] = 1;
                if (j + 1 < cols) dst[i * cols + j + 1] = 1;
            }
        }
    }

    static void RectDilate(byte[] src, byte[] dst, int rows, int cols, int radius)
    {
        Array.Clear(dst);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (src[i * cols + j] == 0)
                    continue;
                for (int y = i - radius; y <= i + radius; y++)
                {
                    if ((uint)y >= (uint)rows)
                        continue;
                    for (int x = j - radius; x <= j + radius; x++)
                    {
                        if ((uint)x >= (uint)cols)
                            continue;
                        dst[y * cols + x] = 1;
                    }
                }
            }
        }
    }

    static void ClearBorder(byte[] image, int rows, int cols)
    {
        for (int j = 0; j < cols; j++)
        {
            image[j] = 0;
            image[(rows - 1) * cols + j] = 0;
        }
        for (int i = 0; i < rows; i++)
        {
            image[i * cols] = 0;
            image[i * cols + cols - 1] = 0;
        }
    }

    sealed class TeleaHeap
    {
        readonly List<(float T, int Order, int I, int J)> items = new();
        int nextOrder;

        public void Push(int i, int j, float t)
        {
            items.Add((t, nextOrder++, i, j));
            int index = items.Count - 1;
            while (index > 0)
            {
                int parent = (index - 1) / 2;
                if (!Less(items[index], items[parent]))
                    break;
                (items[index], items[parent]) = (items[parent], items[index]);
                index = parent;
            }
        }

        public bool Pop(out int i, out int j)
        {
            i = 0;
            j = 0;
            if (items.Count == 0)
                return false;
            i = items[0].I;
            j = items[0].J;
            items[0] = items[^1];
            items.RemoveAt(items.Count - 1);
            int index = 0;
            while (true)
            {
                int left = index * 2 + 1;
                int right = left + 1;
                int best = index;
                if (left < items.Count && Less(items[left], items[best]))
                    best = left;
                if (right < items.Count && Less(items[right], items[best]))
                    best = right;
                if (best == index)
                    break;
                (items[index], items[best]) = (items[best], items[index]);
                index = best;
            }
            return true;
        }

        static bool Less((float T, int Order, int I, int J) left, (float T, int Order, int I, int J) right)
        {
            if (left.T < right.T)
                return true;
            if (left.T > right.T)
                return false;
            return left.Order < right.Order;
        }
    }
}
