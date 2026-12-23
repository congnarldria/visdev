namespace Vizion;

public static partial class Operators
{
    /// <summary>用 OpenCV 5 的 Farneback 稠密光流估計兩張圖之間的位移。金字塔縮放 0.5，最多 3 層，視窗 21，迭代 3 次，多項式鄰域 5、標準差 1.2。列位移與行位移各自收成 8 位元：128 代表沒有移動，大於 128 是往下或往右。超過 0 到 255 會截斷。</summary>
    /// <remarks>用光流估計位移。這是 Farneback，不是 HALCON 的 multigrid。兩張圖的寬高要相同。彩色先轉成亮度。Scale 是一個灰階代表幾像素，必須大於 0。</remarks>
    /// <example>
    /// <code>Vizion.optical_flow_mg (Image1, Image2, RowFlow, ColFlow, 1)</code>
    /// </example>
    /// <param name="image1">前一張影像。</param>
    /// <param name="image2">後一張影像。寬高要和前一張相同。</param>
    /// <param name="scale">一個灰階代表幾像素。</param>
    /// <returns>列方向位移與行方向位移。定義域沿用前一張。</returns>
    public static (ImageBuffer RowFlow, ImageBuffer ColFlow) OpticalFlowMg(ImageBuffer image1, ImageBuffer image2, double scale)
    {
        if (image1 == null)
            throw new ArgumentNullException(nameof(image1));
        if (image2 == null)
            throw new ArgumentNullException(nameof(image2));
        if (image1.Width != image2.Width || image1.Height != image2.Height)
            throw new ArgumentException("兩張影像的寬高要相同");
        if (!double.IsFinite(scale) || scale <= 0)
            throw new ArgumentOutOfRangeException(nameof(scale), "Scale 必須大於 0");
        int pixels = checked(image1.Width * image1.Height);
        var row = new byte[pixels];
        var col = new byte[pixels];
        byte[] first = image1.GrayBytes();
        byte[] second = image2.GrayBytes();
        if (!NativeCore.TryOpticalFlowMg(first, second, row, col, image1.Width, image1.Height, scale))
            FlowFallback(first, second, row, col, image1.Width, image1.Height, scale);
        return (
            ImageBuffer.Wrap(image1.Width, image1.Height, 1, row, image1.Domain),
            ImageBuffer.Wrap(image1.Width, image1.Height, 1, col, image1.Domain));
    }

    internal static void FlowFallback(byte[] first, byte[] second, byte[] rowFlow, byte[] colFlow, int width, int height, double scale)
    {
        var flow = new float[checked(width * height * 2)];
        FlowFarneback(first, second, flow, width, height);
        int pixels = width * height;
        for (int i = 0; i < pixels; i++)
        {
            colFlow[i] = FlowEncode(flow[i * 2], scale);
            rowFlow[i] = FlowEncode(flow[i * 2 + 1], scale);
        }
    }

    static byte FlowEncode(float displacement, double scale)
    {
        if (!float.IsFinite(displacement) || !double.IsFinite(scale) || scale <= 0)
            return 0;
        double value = 128.0 + displacement / scale;
        if (!double.IsFinite(value))
            return value > 0 ? (byte)255 : (byte)0;
        int rounded = FlowRoundEven(value);
        if (rounded < 0)
            return 0;
        if (rounded > 255)
            return 255;
        return (byte)rounded;
    }

    static int FlowRoundEven(double value)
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

    static int FlowFloor(float value)
    {
        int whole = (int)value;
        if (whole > value)
            whole--;
        return whole;
    }

    static int FlowReflect101(int p, int n)
    {
        if (n <= 1)
            return 0;
        while (p < 0 || p >= n)
            p = p < 0 ? -p : 2 * (n - 1) - p;
        return p;
    }

    static void FlowFarneback(byte[] first, byte[] second, float[] flowXy, int width, int height)
    {
        int pixels = width * height;
        var full0 = new float[pixels];
        var full1 = new float[pixels];
        var blur0 = new float[pixels];
        var blur1 = new float[pixels];
        var tmp = new float[pixels];
        for (int i = 0; i < pixels; i++)
        {
            full0[i] = first[i];
            full1[i] = second[i];
        }
        int levels = 3;
        double scale = 1;
        for (int k = 0; k < 3; k++)
        {
            scale *= 0.5;
            if (width * scale < 32 || height * scale < 32)
            {
                levels = k;
                break;
            }
            levels = k + 1;
        }
        float[]? prevFlow = null;
        int prevW = 0;
        int prevH = 0;
        for (int k = levels; k >= 0; k--)
        {
            scale = 1;
            for (int i = 0; i < k; i++)
                scale *= 0.5;
            double sigma = (1.0 / scale - 1.0) * 0.5;
            int smooth = FlowRoundEven(sigma * 5.0) | 1;
            if (smooth < 3)
                smooth = 3;
            int levelW = Math.Max(1, FlowRoundEven(width * scale));
            int levelH = Math.Max(1, FlowRoundEven(height * scale));
            int levelPixels = levelW * levelH;
            var levelPrev = new float[levelPixels];
            var levelNext = new float[levelPixels];
            var r0 = new float[levelPixels * 5];
            var r1 = new float[levelPixels * 5];
            var mat = new float[levelPixels * 5];
            var flow = new float[levelPixels * 2];
            if (prevFlow != null)
            {
                var planeX = new float[prevW * prevH];
                var planeY = new float[prevW * prevH];
                var upX = new float[levelPixels];
                var upY = new float[levelPixels];
                for (int i = 0; i < prevW * prevH; i++)
                {
                    planeX[i] = prevFlow[i * 2];
                    planeY[i] = prevFlow[i * 2 + 1];
                }
                FlowResize(planeX, prevW, prevH, upX, levelW, levelH);
                FlowResize(planeY, prevW, prevH, upY, levelW, levelH);
                for (int i = 0; i < levelPixels; i++)
                {
                    flow[i * 2] = upX[i] * 2f;
                    flow[i * 2 + 1] = upY[i] * 2f;
                }
            }
            FlowGaussianBlur(full0, blur0, tmp, width, height, smooth, sigma);
            FlowGaussianBlur(full1, blur1, tmp, width, height, smooth, sigma);
            FlowResize(blur0, width, height, levelPrev, levelW, levelH);
            FlowResize(blur1, width, height, levelNext, levelW, levelH);
            FlowPolyExp(levelPrev, r0, levelW, levelH);
            FlowPolyExp(levelNext, r1, levelW, levelH);
            FlowUpdateMatrices(r0, r1, flow, mat, levelW, levelH, 0, levelH);
            for (int i = 0; i < 3; i++)
                FlowUpdateBlur(r0, r1, flow, mat, levelW, levelH, 21, i < 2);
            prevFlow = flow;
            prevW = levelW;
            prevH = levelH;
        }
        if (prevFlow == null || prevW != width || prevH != height)
            throw new InvalidOperationException("光流金字塔沒有回到原尺寸");
        Array.Copy(prevFlow, flowXy, pixels * 2);
    }

    static void FlowGaussKernel(int n, double sigma, float[] kernel)
    {
        if (sigma <= 0)
        {
            if (n == 3)
            {
                kernel[0] = 0.25f; kernel[1] = 0.5f; kernel[2] = 0.25f;
                return;
            }
            if (n == 5)
            {
                kernel[0] = 0.0625f; kernel[1] = 0.25f; kernel[2] = 0.375f; kernel[3] = 0.25f; kernel[4] = 0.0625f;
                return;
            }
            if (n == 7)
            {
                kernel[0] = 0.03125f; kernel[1] = 0.109375f; kernel[2] = 0.21875f; kernel[3] = 0.28125f;
                kernel[4] = 0.21875f; kernel[5] = 0.109375f; kernel[6] = 0.03125f;
                return;
            }
            if (n == 9)
            {
                kernel[0] = 4f / 256f; kernel[1] = 13f / 256f; kernel[2] = 30f / 256f; kernel[3] = 51f / 256f; kernel[4] = 60f / 256f;
                kernel[5] = 51f / 256f; kernel[6] = 30f / 256f; kernel[7] = 13f / 256f; kernel[8] = 4f / 256f;
                return;
            }
            sigma = ((n - 1) * 0.5 - 1.0) * 0.3 + 0.8;
        }
        double scale2 = -0.125 / (sigma * sigma);
        int n2 = (n - 1) / 2;
        var values = new double[n2];
        double sum = 0;
        for (int i = 0; i < n2; i++)
        {
            int x = 1 - n + i * 2;
            values[i] = Math.Exp(scale2 * (x * x));
            sum += values[i];
        }
        sum = sum * 2.0 + 1.0;
        double mul = 1.0 / sum;
        for (int i = 0; i < n2; i++)
        {
            kernel[i] = (float)(values[i] * mul);
            kernel[n - 1 - i] = kernel[i];
        }
        kernel[n2] = (float)mul;
    }

    static void FlowGaussianBlur(float[] src, float[] dst, float[] tmp, int width, int height, int ksize, double sigma)
    {
        var kernel = new float[ksize];
        FlowGaussKernel(ksize, sigma, kernel);
        int radius = ksize / 2;
        for (int y = 0; y < height; y++)
        {
            int row = y * width;
            for (int x = 0; x < width; x++)
            {
                float sum;
                if (ksize <= 5)
                {
                    sum = src[row + x] * kernel[radius];
                    for (int t = 1; t <= radius; t++)
                    {
                        float pair = src[row + FlowReflect101(x - t, width)] + src[row + FlowReflect101(x + t, width)];
                        sum = sum + kernel[radius + t] * pair;
                    }
                }
                else
                {
                    sum = kernel[0] * src[row + FlowReflect101(x - radius, width)];
                    for (int t = 1; t < ksize; t++)
                        sum = sum + kernel[t] * src[row + FlowReflect101(x - radius + t, width)];
                }
                tmp[row + x] = sum;
            }
        }
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float sum;
                if (ksize == 3)
                {
                    float pair = tmp[FlowReflect101(y - 1, height) * width + x] + tmp[FlowReflect101(y + 1, height) * width + x];
                    sum = pair * kernel[2] + tmp[y * width + x] * kernel[1];
                }
                else
                {
                    sum = kernel[radius] * tmp[y * width + x];
                    for (int t = 1; t <= radius; t++)
                    {
                        float pair = tmp[FlowReflect101(y - t, height) * width + x] + tmp[FlowReflect101(y + t, height) * width + x];
                        sum = sum + kernel[radius + t] * pair;
                    }
                }
                dst[y * width + x] = sum;
            }
        }
    }

    static void FlowResize(float[] src, int sw, int sh, float[] dst, int dw, int dh)
    {
        if (sw == dw && sh == dh)
        {
            Array.Copy(src, dst, sw * sh);
            return;
        }
        double scaleX = (double)sw / dw;
        double scaleY = (double)sh / dh;
        var xofs = new int[dw];
        var alpha = new float[dw * 2];
        int xmin = 0;
        int xmax = dw;
        for (int dx = 0; dx < dw; dx++)
        {
            float fx = (float)((dx + 0.5) * scaleX - 0.5);
            int sx = FlowFloor(fx);
            fx -= sx;
            if (sx < 0)
            {
                xmin = dx + 1;
                fx = 0;
                sx = 0;
            }
            if (sx + 1 >= sw)
            {
                if (dx < xmax)
                    xmax = dx;
                if (sx >= sw - 1)
                {
                    fx = 0;
                    sx = sw - 1;
                }
            }
            xofs[dx] = sx;
            alpha[dx * 2] = 1f - fx;
            alpha[dx * 2 + 1] = fx;
        }
        var buf0 = new float[dw];
        var buf1 = new float[dw];
        for (int dy = 0; dy < dh; dy++)
        {
            float fy = (float)((dy + 0.5) * scaleY - 0.5);
            int sy = FlowFloor(fy);
            fy -= sy;
            if (sy < 0)
            {
                fy = 0;
                sy = 0;
            }
            if (sy >= sh - 1)
            {
                fy = 0;
                sy = sh - 1;
            }
            float b0 = 1f - fy;
            float b1 = fy;
            for (int k = 0; k < 2; k++)
            {
                int ssy = sy + k;
                if (ssy < 0)
                    ssy = 0;
                if (ssy >= sh)
                    ssy = sh - 1;
                int row = ssy * sw;
                float[] buf = k == 0 ? buf0 : buf1;
                for (int dx = 0; dx < dw; dx++)
                {
                    int sx = xofs[dx];
                    if (dx < xmin || dx >= xmax)
                        buf[dx] = src[row + sx];
                    else
                        buf[dx] = src[row + sx] * alpha[dx * 2] + src[row + sx + 1] * alpha[dx * 2 + 1];
                }
            }
            int dest = dy * dw;
            for (int dx = 0; dx < dw; dx++)
                dst[dest + dx] = buf0[dx] * b0 + buf1[dx] * b1;
        }
    }

    static bool FlowInvert6(double[,] g, double[,] inv)
    {
        var a = new double[6, 12];
        for (int i = 0; i < 6; i++)
        {
            for (int j = 0; j < 6; j++)
            {
                a[i, j] = g[i, j];
                a[i, j + 6] = i == j ? 1.0 : 0.0;
            }
        }
        for (int i = 0; i < 6; i++)
        {
            int pivot = i;
            double best = Math.Abs(a[i, i]);
            for (int k = i + 1; k < 6; k++)
            {
                double mag = Math.Abs(a[k, i]);
                if (mag > best)
                {
                    best = mag;
                    pivot = k;
                }
            }
            if (best < 1e-18)
                return false;
            if (pivot != i)
            {
                for (int j = 0; j < 12; j++)
                    (a[i, j], a[pivot, j]) = (a[pivot, j], a[i, j]);
            }
            double diag = a[i, i];
            for (int j = 0; j < 12; j++)
                a[i, j] /= diag;
            for (int k = 0; k < 6; k++)
            {
                if (k == i)
                    continue;
                double factor = a[k, i];
                for (int j = 0; j < 12; j++)
                    a[k, j] -= factor * a[i, j];
            }
        }
        for (int i = 0; i < 6; i++)
        {
            for (int j = 0; j < 6; j++)
                inv[i, j] = a[i, j + 6];
        }
        return true;
    }

    static void FlowPolyExp(float[] src, float[] dst, int width, int height)
    {
        const int n = 5;
        var g = new float[n * 2 + 1];
        var xg = new float[n * 2 + 1];
        var xxg = new float[n * 2 + 1];
        double sigma = 1.2;
        if (sigma < 1.1920928955078125e-07)
            sigma = n * 0.3;
        double sum = 0;
        for (int x = -n; x <= n; x++)
        {
            g[x + n] = (float)Math.Exp(-(x * x) / (2.0 * sigma * sigma));
            sum += g[x + n];
        }
        sum = 1.0 / sum;
        for (int x = -n; x <= n; x++)
        {
            g[x + n] = (float)(g[x + n] * sum);
            xg[x + n] = x * g[x + n];
            xxg[x + n] = (x * x) * g[x + n];
        }
        var matrix = new double[6, 6];
        for (int y = -n; y <= n; y++)
        {
            for (int x = -n; x <= n; x++)
            {
                float gyx = g[y + n] * g[x + n];
                matrix[0, 0] += gyx;
                matrix[1, 1] += gyx * x * x;
                matrix[3, 3] += gyx * x * x * x * x;
                matrix[5, 5] += gyx * x * x * y * y;
            }
        }
        matrix[2, 2] = matrix[0, 3] = matrix[0, 4] = matrix[3, 0] = matrix[4, 0] = matrix[1, 1];
        matrix[4, 4] = matrix[3, 3];
        matrix[3, 4] = matrix[4, 3] = matrix[5, 5];
        var inv = new double[6, 6];
        if (!FlowInvert6(matrix, inv))
            throw new InvalidOperationException("多項式展開的矩陣無法求逆");
        double ig11 = inv[1, 1];
        double ig03 = inv[0, 3];
        double ig33 = inv[3, 3];
        double ig55 = inv[5, 5];
        var row = new float[width * 3];
        var buf = new float[(width + n * 2) * 3];
        for (int y = 0; y < height; y++)
        {
            float g0 = g[n];
            for (int x = 0; x < width; x++)
            {
                row[x * 3] = src[y * width + x] * g0;
                row[x * 3 + 1] = 0;
                row[x * 3 + 2] = 0;
            }
            for (int k = 1; k <= n; k++)
            {
                int y0 = Math.Max(y - k, 0);
                int y1 = Math.Min(y + k, height - 1);
                float gk = g[n + k];
                float g1 = xg[n + k];
                float g2 = xxg[n + k];
                for (int x = 0; x < width; x++)
                {
                    float s0 = src[y0 * width + x];
                    float s1 = src[y1 * width + x];
                    float p = s0 + s1;
                    row[x * 3] = row[x * 3] + gk * p;
                    row[x * 3 + 1] = row[x * 3 + 1] + g1 * (s1 - s0);
                    row[x * 3 + 2] = row[x * 3 + 2] + g2 * p;
                }
            }
            int baseIndex = n * 3;
            Array.Copy(row, 0, buf, baseIndex, width * 3);
            for (int x = 0; x < n * 3; x++)
            {
                buf[baseIndex - 1 - x] = buf[baseIndex + 2 - x];
                buf[baseIndex + width * 3 + x] = buf[baseIndex + width * 3 + x - 3];
            }
            for (int x = 0; x < width; x++)
            {
                g0 = g[n];
                double b1 = (float)(buf[baseIndex + x * 3] * g0);
                double b2 = 0;
                double b3 = (float)(buf[baseIndex + x * 3 + 1] * g0);
                double b4 = 0;
                double b5 = (float)(buf[baseIndex + x * 3 + 2] * g0);
                double b6 = 0;
                for (int k = 1; k <= n; k++)
                {
                    double tg = (float)(buf[baseIndex + (x + k) * 3] + buf[baseIndex + (x - k) * 3]);
                    g0 = g[n + k];
                    b1 += tg * g0;
                    b4 += tg * xxg[n + k];
                    b2 += (float)((buf[baseIndex + (x + k) * 3] - buf[baseIndex + (x - k) * 3]) * xg[n + k]);
                    b3 += (float)((buf[baseIndex + (x + k) * 3 + 1] + buf[baseIndex + (x - k) * 3 + 1]) * g0);
                    b6 += (float)((buf[baseIndex + (x + k) * 3 + 1] - buf[baseIndex + (x - k) * 3 + 1]) * xg[n + k]);
                    b5 += (float)((buf[baseIndex + (x + k) * 3 + 2] + buf[baseIndex + (x - k) * 3 + 2]) * g0);
                }
                int o = (y * width + x) * 5;
                dst[o + 1] = (float)(b2 * ig11);
                dst[o] = (float)(b3 * ig11);
                dst[o + 3] = (float)(b1 * ig03 + b4 * ig33);
                dst[o + 2] = (float)(b1 * ig03 + b5 * ig33);
                dst[o + 4] = (float)(b6 * ig55);
            }
        }
    }

    static readonly float[] FlowBorderWeight = { 0.14f, 0.14f, 0.4472f, 0.4472f, 0.4472f };

    static void FlowUpdateMatrices(float[] r0, float[] r1, float[] flow, float[] mat, int width, int height, int y0, int y1)
    {
        const int border = 5;
        for (int y = y0; y < y1; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int pixel = y * width + x;
                float dx = flow[pixel * 2];
                float dy = flow[pixel * 2 + 1];
                float fx = x + dx;
                float fy = y + dy;
                int x1 = FlowFloor(fx);
                int y1i = FlowFloor(fy);
                fx -= x1;
                fy -= y1i;
                float r2, r3, r4, r5, r6;
                int base0 = pixel * 5;
                if ((uint)x1 < (uint)(width - 1) && (uint)y1i < (uint)(height - 1))
                {
                    int ptr = (y1i * width + x1) * 5;
                    int step = width * 5;
                    float a00 = (1f - fx) * (1f - fy);
                    float a01 = fx * (1f - fy);
                    float a10 = (1f - fx) * fy;
                    float a11 = fx * fy;
                    r2 = a00 * r1[ptr] + a01 * r1[ptr + 5] + a10 * r1[ptr + step] + a11 * r1[ptr + step + 5];
                    r3 = a00 * r1[ptr + 1] + a01 * r1[ptr + 6] + a10 * r1[ptr + step + 1] + a11 * r1[ptr + step + 6];
                    r4 = a00 * r1[ptr + 2] + a01 * r1[ptr + 7] + a10 * r1[ptr + step + 2] + a11 * r1[ptr + step + 7];
                    r5 = a00 * r1[ptr + 3] + a01 * r1[ptr + 8] + a10 * r1[ptr + step + 3] + a11 * r1[ptr + step + 8];
                    r6 = a00 * r1[ptr + 4] + a01 * r1[ptr + 9] + a10 * r1[ptr + step + 4] + a11 * r1[ptr + step + 9];
                    r4 = (r0[base0 + 2] + r4) * 0.5f;
                    r5 = (r0[base0 + 3] + r5) * 0.5f;
                    r6 = (r0[base0 + 4] + r6) * 0.25f;
                }
                else
                {
                    r2 = 0;
                    r3 = 0;
                    r4 = r0[base0 + 2];
                    r5 = r0[base0 + 3];
                    r6 = r0[base0 + 4] * 0.5f;
                }
                r2 = (r0[base0] - r2) * 0.5f;
                r3 = (r0[base0 + 1] - r3) * 0.5f;
                r2 += r4 * dy + r6 * dx;
                r3 += r6 * dy + r5 * dx;
                if ((uint)(x - border) >= (uint)(width - border * 2) || (uint)(y - border) >= (uint)(height - border * 2))
                {
                    float scale = x < border ? FlowBorderWeight[x] : 1f;
                    scale *= x >= width - border ? FlowBorderWeight[width - x - 1] : 1f;
                    scale *= y < border ? FlowBorderWeight[y] : 1f;
                    scale *= y >= height - border ? FlowBorderWeight[height - y - 1] : 1f;
                    r2 *= scale;
                    r3 *= scale;
                    r4 *= scale;
                    r5 *= scale;
                    r6 *= scale;
                }
                int o = pixel * 5;
                mat[o] = r4 * r4 + r6 * r6;
                mat[o + 1] = (r4 + r5) * r6;
                mat[o + 2] = r5 * r5 + r6 * r6;
                mat[o + 3] = r4 * r2 + r6 * r3;
                mat[o + 4] = r6 * r2 + r5 * r3;
            }
        }
    }

    static void FlowUpdateBlur(float[] r0, float[] r1, float[] flow, float[] mat, int width, int height, int block, bool update)
    {
        int m = block / 2;
        int y0 = 0;
        int minStripe = Math.Max((1 << 10) / width, block);
        double scale = 1.0 / (block * block);
        var raw = new double[(width + m * 2 + 2) * 5];
        int off = (m + 1) * 5;
        for (int x = 0; x < width * 5; x++)
            raw[off + x] = (float)(mat[x] * (float)(m + 2));
        for (int y = 1; y < m; y++)
        {
            int row = Math.Min(y, height - 1) * width * 5;
            for (int x = 0; x < width * 5; x++)
                raw[off + x] += mat[row + x];
        }
        for (int y = 0; y < height; y++)
        {
            int row0 = Math.Max(y - m - 1, 0) * width * 5;
            int row1 = Math.Min(y + m, height - 1) * width * 5;
            for (int x = 0; x < width * 5; x++)
                raw[off + x] += (float)(mat[row1 + x] - mat[row0 + x]);
            for (int x = 0; x < (m + 1) * 5; x++)
            {
                raw[off - 1 - x] = raw[off + 4 - x];
                raw[off + width * 5 + x] = raw[off + width * 5 + x - 5];
            }
            double g11 = raw[off] * (m + 2);
            double g12 = raw[off + 1] * (m + 2);
            double g22 = raw[off + 2] * (m + 2);
            double h1 = raw[off + 3] * (m + 2);
            double h2 = raw[off + 4] * (m + 2);
            for (int x = 1; x < m; x++)
            {
                g11 += raw[off + x * 5];
                g12 += raw[off + x * 5 + 1];
                g22 += raw[off + x * 5 + 2];
                h1 += raw[off + x * 5 + 3];
                h2 += raw[off + x * 5 + 4];
            }
            for (int x = 0; x < width; x++)
            {
                g11 += raw[off + (x + m) * 5] - raw[off + (x - m) * 5 - 5];
                g12 += raw[off + (x + m) * 5 + 1] - raw[off + (x - m) * 5 - 4];
                g22 += raw[off + (x + m) * 5 + 2] - raw[off + (x - m) * 5 - 3];
                h1 += raw[off + (x + m) * 5 + 3] - raw[off + (x - m) * 5 - 2];
                h2 += raw[off + (x + m) * 5 + 4] - raw[off + (x - m) * 5 - 1];
                double g11s = g11 * scale;
                double g12s = g12 * scale;
                double g22s = g22 * scale;
                double h1s = h1 * scale;
                double h2s = h2 * scale;
                double idet = 1.0 / (g11s * g22s - g12s * g12s + 1e-3);
                int pixel = (y * width + x) * 2;
                flow[pixel] = (float)((g11s * h2s - g12s * h1s) * idet);
                flow[pixel + 1] = (float)((g22s * h1s - g12s * h2s) * idet);
            }
            int next = y == height - 1 ? height : y - block;
            if (update && (next == height || next >= y0 + minStripe))
            {
                if (next > y0)
                    FlowUpdateMatrices(r0, r1, flow, mat, width, height, y0, next);
                y0 = next;
            }
        }
    }
}
