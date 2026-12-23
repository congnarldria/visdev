namespace Vizion;

public static partial class Operators
{
    static readonly int[] FastDcol = { 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1 };
    static readonly int[] FastDrow = { 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3 };
    static readonly int[] FacetDrow = { -1, -1, -1, 0, 0, 0, 1, 1, 1 };
    static readonly int[] FacetDcol = { -1, 0, 1, -1, 0, 1, -1, 0, 1 };
    static readonly double[][] FacetPinv =
    {
        new[] { 1.6666666666666691e-01, -3.3333333333333331e-01, 1.6666666666666669e-01, 1.6666666666666693e-01, -3.3333333333333343e-01, 1.6666666666666674e-01, 1.6666666666666663e-01, -3.3333333333333365e-01, 1.6666666666666663e-01 },
        new[] { 1.6666666666666741e-01, 1.6666666666666696e-01, 1.6666666666666657e-01, -3.3333333333333298e-01, -3.3333333333333337e-01, -3.3333333333333365e-01, 1.6666666666666638e-01, 1.6666666666666638e-01, 1.6666666666666632e-01 },
        new[] { 2.4999999999999992e-01, 5.6492960310516228e-17, -2.4999999999999967e-01, -2.1403898467405331e-16, -1.5017220827387876e-16, 9.8250088746085712e-17, -2.5000000000000011e-01, -1.2257900555508195e-16, 2.5000000000000000e-01 },
        new[] { -1.6666666666666663e-01, 8.7075967266538354e-17, 1.6666666666666674e-01, -1.6666666666666663e-01, 3.8652012644445977e-17, 1.6666666666666669e-01, -1.6666666666666677e-01, -1.2510753849623153e-17, 1.6666666666666657e-01 },
        new[] { -1.6666666666666666e-01, -1.6666666666666657e-01, -1.6666666666666666e-01, 7.9583688854054567e-17, 3.6085627032048971e-17, -5.0676163149586661e-17, 1.6666666666666660e-01, 1.6666666666666663e-01, 1.6666666666666657e-01 },
        new[] { -1.1111111111111173e-01, 2.2222222222222188e-01, -1.1111111111111094e-01, 2.2222222222222177e-01, 5.5555555555555558e-01, 2.2222222222222243e-01, -1.1111111111111074e-01, 2.2222222222222263e-01, -1.1111111111111072e-01 },
    };

    static float[] GrayToF32(byte[] gray)
    {
        var image = new float[gray.Length];
        for (int i = 0; i < gray.Length; i++)
            image[i] = gray[i];
        return image;
    }

    static int GaussKsize(double sigma)
    {
        int ksize = FeatureBankers(sigma * 6.0) | 1;
        if (ksize < 3) ksize = 3;
        if (ksize > 31) ksize = 31;
        return ksize;
    }

    static void GaussKernels3(double sigma, out float[] smooth, out float[] first, out float[]? second, out int radius, bool wantSecond)
    {
        radius = (int)Math.Ceiling(sigma * 4.0);
        if (radius < 1) radius = 1;
        int n = radius * 2 + 1;
        var smooth64 = new double[n];
        double sum = 0;
        double variance = sigma * sigma;
        for (int i = 0; i < n; i++)
        {
            double axis = i - radius;
            smooth64[i] = Math.Exp(-0.5 * axis * axis / variance);
            sum += smooth64[i];
        }
        smooth = new float[n];
        first = new float[n];
        second = wantSecond ? new float[n] : null;
        for (int i = 0; i < n; i++)
        {
            double axis = i - radius;
            double value = smooth64[i] / sum;
            smooth[i] = (float)value;
            first[i] = (float)((axis / variance) * value);
            if (second != null)
                second[i] = (float)(((axis * axis / (variance * variance)) - (1.0 / variance)) * value);
        }
    }

    static void GaussBlurManaged(float[] src, float[] dst, int width, int height, int ksize, double sigma)
    {
        var kernel = new float[ksize];
        var raw = new double[ksize];
        double scale = -0.5 / (sigma * sigma);
        double half = (ksize - 1) * 0.5;
        double sum = 0;
        for (int i = 0; i < ksize; i++)
        {
            double x = i - half;
            raw[i] = Math.Exp(scale * x * x);
            sum += raw[i];
        }
        for (int i = 0; i < ksize; i++)
            kernel[i] = (float)(raw[i] / sum);
        FeatureSepFilter(src, dst, width, height, kernel, kernel, ksize / 2);
    }

    static float NeighMax(float[] src, int width, int height, int y, int x)
    {
        float best = src[y * width + x];
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int yy = y + dy, xx = x + dx;
                if ((uint)yy >= (uint)height || (uint)xx >= (uint)width)
                    continue;
                if (src[yy * width + xx] > best)
                    best = src[yy * width + xx];
            }
        }
        return best;
    }

    static float NeighMin(float[] src, int width, int height, int y, int x)
    {
        float best = src[y * width + x];
        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int yy = y + dy, xx = x + dx;
                if ((uint)yy >= (uint)height || (uint)xx >= (uint)width)
                    continue;
                if (src[yy * width + xx] < best)
                    best = src[yy * width + xx];
            }
        }
        return best;
    }

    static void SortPeaks(List<int> rows, List<int> cols, List<float> values, bool descending)
    {
        for (int i = 1; i < values.Count; i++)
        {
            int rr = rows[i], cc = cols[i];
            float vv = values[i];
            int j = i;
            while (j > 0 && (descending ? values[j - 1] < vv : values[j - 1] > vv))
            {
                rows[j] = rows[j - 1];
                cols[j] = cols[j - 1];
                values[j] = values[j - 1];
                j--;
            }
            rows[j] = rr;
            cols[j] = cc;
            values[j] = vv;
        }
    }

    static void RefineCorner(float[] gx, float[] gy, int width, int height, int row, int col, double sigma, out double outRow, out double outCol)
    {
        int radius = (int)Math.Ceiling(sigma * 2.0);
        if (radius < 2) radius = 2;
        int row0 = Math.Max(0, row - radius);
        int row1 = Math.Min(height, row + radius + 1);
        int col0 = Math.Max(0, col - radius);
        int col1 = Math.Min(width, col + radius + 1);
        double sxx = 0, syy = 0, sxy = 0, bx = 0, by = 0;
        for (int y = row0; y < row1; y++)
        {
            for (int x = col0; x < col1; x++)
            {
                double offsetRow = y - row;
                double offsetCol = x - col;
                double weight = Math.Exp(-0.5 * (offsetRow * offsetRow + offsetCol * offsetCol) / (sigma * sigma));
                double gxv = gx[y * width + x];
                double gyv = gy[y * width + x];
                sxx += weight * gxv * gxv;
                syy += weight * gyv * gyv;
                sxy += weight * gxv * gyv;
                bx += weight * (gxv * gxv * x + gxv * gyv * y);
                by += weight * (gxv * gyv * x + gyv * gyv * y);
            }
        }
        double det = sxx * syy - sxy * sxy;
        if (Math.Abs(det) < 1e-6)
        {
            outRow = row;
            outCol = col;
            return;
        }
        outCol = (syy * bx - sxy * by) / det;
        outRow = (sxx * by - sxy * bx) / det;
        if (Math.Abs(outRow - row) > 1.0 || Math.Abs(outCol - col) > 1.0)
        {
            outRow = row;
            outCol = col;
        }
    }

    static double[] FacetCoeff(float[] gray, int width, int row, int col)
    {
        var patch = new double[9];
        for (int i = 0; i < 9; i++)
            patch[i] = gray[(row + FacetDrow[i]) * width + (col + FacetDcol[i])];
        var coeff = new double[6];
        for (int j = 0; j < 6; j++)
        {
            double sum = 0;
            for (int i = 0; i < 9; i++)
                sum += patch[i] * FacetPinv[j][i];
            coeff[j] = sum;
        }
        return coeff;
    }

    static double ClipShift(double value, double limit)
    {
        if (value < -limit) return -limit;
        if (value > limit) return limit;
        return value;
    }

    static void PointsFoerstnerManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, out double[] rows, out double[] columns)
    {
        int pixels = width * height;
        float[] image = GrayToF32(gray);
        GaussKernels3(sigma, out float[] smooth, out float[] first, out _, out int radius, false);
        var gx = new float[pixels];
        var gy = new float[pixels];
        FeatureSepFilter(image, gx, width, height, first, smooth, radius);
        FeatureSepFilter(image, gy, width, height, smooth, first, radius);
        var gxx = new float[pixels];
        var gyy = new float[pixels];
        var gxy = new float[pixels];
        for (int i = 0; i < pixels; i++)
        {
            gxx[i] = gx[i] * gx[i];
            gyy[i] = gy[i] * gy[i];
            gxy[i] = gx[i] * gy[i];
        }
        int ksize = GaussKsize(sigma);
        var sxx = new float[pixels];
        var syy = new float[pixels];
        var sxy = new float[pixels];
        GaussBlurManaged(gxx, sxx, width, height, ksize, sigma);
        GaussBlurManaged(gyy, syy, width, height, ksize, sigma);
        GaussBlurManaged(gxy, sxy, width, height, ksize, sigma);
        var strength = new float[pixels];
        var roundness = new float[pixels];
        float peak = 0;
        for (int i = 0; i < pixels; i++)
        {
            float det = sxx[i] * syy[i] - sxy[i] * sxy[i];
            float trace = sxx[i] + syy[i];
            if (trace > 1e-6f)
            {
                strength[i] = det / trace;
                roundness[i] = 4.0f * det / (trace * trace);
            }
            if (strength[i] > peak)
                peak = strength[i];
        }
        double limit = peak * threshold;
        var peakR = new List<int>();
        var peakC = new List<int>();
        var peakV = new List<float>();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float here = strength[y * width + x];
                if (!(roundness[y * width + x] >= 0.5f) || !(here >= limit) || !(here > 0f))
                    continue;
                if (domain != null && domain[y * width + x] == 0)
                    continue;
                if (here != NeighMax(strength, width, height, y, x))
                    continue;
                peakR.Add(y);
                peakC.Add(x);
                peakV.Add(here);
            }
        }
        SortPeaks(peakR, peakC, peakV, true);
        rows = new double[peakR.Count];
        columns = new double[peakC.Count];
        for (int i = 0; i < peakR.Count; i++)
            RefineCorner(gx, gy, width, height, peakR[i], peakC[i], sigma, out rows[i], out columns[i]);
    }

    static float FastArc(float[] delta)
    {
        float best = 0;
        for (int start = 0; start < 16; start++)
        {
            float window = delta[start];
            for (int k = 1; k < 9; k++)
            {
                float value = delta[(start + k) & 15];
                if (value < window)
                    window = value;
            }
            if (start == 0 || window > best)
                best = window;
        }
        return best;
    }

    static void PointsLepetitManaged(byte[] gray, byte[]? domain, int width, int height, int minGray, bool nonmax, out double[] rows, out double[] columns)
    {
        float[] image = GrayToF32(gray);
        var score = new float[width * height];
        if (height >= 7 && width >= 7)
        {
            for (int y = 3; y < height - 3; y++)
            {
                for (int x = 3; x < width - 3; x++)
                {
                    float center = image[y * width + x];
                    var bright = new float[16];
                    var dark = new float[16];
                    for (int i = 0; i < 16; i++)
                    {
                        float sample = image[(y + FastDrow[i]) * width + (x + FastDcol[i])];
                        bright[i] = sample - center;
                        dark[i] = center - sample;
                    }
                    score[y * width + x] = Math.Max(FastArc(bright), FastArc(dark));
                }
            }
        }
        var peakR = new List<int>();
        var peakC = new List<int>();
        var peakV = new List<float>();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float here = score[y * width + x];
                if (!(here >= minGray))
                    continue;
                if (domain != null && domain[y * width + x] == 0)
                    continue;
                if (nonmax && here < NeighMax(score, width, height, y, x))
                    continue;
                peakR.Add(y);
                peakC.Add(x);
                peakV.Add(here);
            }
        }
        SortPeaks(peakR, peakC, peakV, true);
        rows = new double[peakR.Count];
        columns = new double[peakC.Count];
        if (peakR.Count == 0)
            return;
        GaussKernels3(1.0, out float[] smooth, out float[] first, out _, out int radius, false);
        var gx = new float[image.Length];
        var gy = new float[image.Length];
        FeatureSepFilter(image, gx, width, height, first, smooth, radius);
        FeatureSepFilter(image, gy, width, height, smooth, first, radius);
        for (int i = 0; i < peakR.Count; i++)
            RefineCorner(gx, gy, width, height, peakR[i], peakC[i], 1.0, out rows[i], out columns[i]);
    }

    static void CollectExtrema(float[] gray, byte[]? domain, int width, int height, double limit, bool maxima, List<int> peakR, List<int> peakC, List<float> peakV)
    {
        if (height < 3 || width < 3)
            return;
        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                float here = gray[y * width + x];
                if (maxima)
                {
                    if (here != NeighMax(gray, width, height, y, x) || !(here > NeighMin(gray, width, height, y, x)) || !(here >= limit))
                        continue;
                }
                else
                {
                    if (here != NeighMin(gray, width, height, y, x) || !(here < NeighMax(gray, width, height, y, x)) || !(here <= limit))
                        continue;
                }
                if (domain != null && domain[y * width + x] == 0)
                    continue;
                peakR.Add(y);
                peakC.Add(x);
                peakV.Add(here);
            }
        }
    }

    static void LocalExtremaSubPixManaged(byte[] gray, byte[]? domain, int width, int height, int filter, double sigma, double limit, bool maxima, out double[] rows, out double[] columns)
    {
        float[] image = GrayToF32(gray);
        var peakR = new List<int>();
        var peakC = new List<int>();
        var peakV = new List<float>();
        if (filter == 0)
        {
            CollectExtrema(image, domain, width, height, limit, maxima, peakR, peakC, peakV);
            SortPeaks(peakR, peakC, peakV, maxima);
            rows = new double[peakR.Count];
            columns = new double[peakC.Count];
            for (int i = 0; i < peakR.Count; i++)
            {
                double[] coeff = FacetCoeff(image, width, peakR[i], peakC[i]);
                double disc = 4.0 * coeff[0] * coeff[1] - coeff[2] * coeff[2];
                double shiftX = 0, shiftY = 0;
                if (disc > 1e-6 && ((maxima && coeff[0] < 0 && coeff[1] < 0) || (!maxima && coeff[0] > 0 && coeff[1] > 0)))
                {
                    shiftX = (coeff[2] * coeff[4] - 2.0 * coeff[1] * coeff[3]) / disc;
                    shiftY = (coeff[2] * coeff[3] - 2.0 * coeff[0] * coeff[4]) / disc;
                }
                rows[i] = peakR[i] + ClipShift(shiftY, 1.0);
                columns[i] = peakC[i] + ClipShift(shiftX, 1.0);
            }
            return;
        }
        GaussKernels3(sigma, out float[] smooth, out float[] first, out float[]? second, out int radius, true);
        int pixels = width * height;
        var value = new float[pixels];
        var slopeCol = new float[pixels];
        var slopeRow = new float[pixels];
        var curveCol = new float[pixels];
        var curveRow = new float[pixels];
        var curveCross = new float[pixels];
        FeatureSepFilter(image, value, width, height, smooth, smooth, radius);
        FeatureSepFilter(image, slopeCol, width, height, first, smooth, radius);
        FeatureSepFilter(image, slopeRow, width, height, smooth, first, radius);
        FeatureSepFilter(image, curveCol, width, height, second!, smooth, radius);
        FeatureSepFilter(image, curveRow, width, height, smooth, second!, radius);
        FeatureSepFilter(image, curveCross, width, height, first, first, radius);
        CollectExtrema(value, domain, width, height, limit, maxima, peakR, peakC, peakV);
        SortPeaks(peakR, peakC, peakV, maxima);
        rows = new double[peakR.Count];
        columns = new double[peakC.Count];
        for (int i = 0; i < peakR.Count; i++)
        {
            int row = peakR[i], col = peakC[i];
            float lx = slopeCol[row * width + col];
            float ly = slopeRow[row * width + col];
            float lxx = curveCol[row * width + col];
            float lyy = curveRow[row * width + col];
            float lxy = curveCross[row * width + col];
            float det = lxx * lyy - lxy * lxy;
            float shiftCol = 0, shiftRow = 0;
            if (det > 1e-6f && ((maxima && lxx < 0 && lyy < 0) || (!maxima && lxx > 0 && lyy > 0)))
            {
                shiftCol = (lxy * ly - lyy * lx) / det;
                shiftRow = (lxy * lx - lxx * ly) / det;
            }
            rows[i] = row + ClipShift(shiftRow, 0.5);
            columns[i] = col + ClipShift(shiftCol, 0.5);
        }
    }

    static void SaddlePointsSubPixManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, out double[] rows, out double[] columns)
    {
        float[] image = GrayToF32(gray);
        if (sigma > 0)
        {
            var blurred = new float[image.Length];
            GaussBlurManaged(image, blurred, width, height, GaussKsize(sigma), sigma);
            image = blurred;
        }
        var foundR = new List<double>();
        var foundC = new List<double>();
        var strength = new List<double>();
        if (height >= 3 && width >= 3)
        {
            for (int y = 1; y < height - 1; y++)
            {
                for (int x = 1; x < width - 1; x++)
                {
                    float center = image[y * width + x];
                    float curveRow = image[(y + 1) * width + x] - 2f * center + image[(y - 1) * width + x];
                    float curveCol = image[y * width + (x + 1)] - 2f * center + image[y * width + (x - 1)];
                    if (!(curveRow * curveCol < 0f))
                        continue;
                    if (domain != null && domain[y * width + x] == 0)
                        continue;
                    double[] coeff = FacetCoeff(image, width, y, x);
                    double disc = 4.0 * coeff[0] * coeff[1] - coeff[2] * coeff[2];
                    if (!(Math.Abs(disc) > 1e-6))
                        continue;
                    double shiftX = (coeff[2] * coeff[4] - 2.0 * coeff[1] * coeff[3]) / disc;
                    double shiftY = (coeff[2] * coeff[3] - 2.0 * coeff[0] * coeff[4]) / disc;
                    double power = Math.Abs(coeff[0] * coeff[1]);
                    if (!(coeff[0] * coeff[1] < 0) || !(power >= threshold) || !(Math.Abs(shiftX) <= 0.5) || !(Math.Abs(shiftY) <= 0.5))
                        continue;
                    foundR.Add(y + ClipShift(shiftY, 0.5));
                    foundC.Add(x + ClipShift(shiftX, 0.5));
                    strength.Add(power);
                }
            }
        }
        for (int i = 1; i < strength.Count; i++)
        {
            double rr = foundR[i], cc = foundC[i], vv = strength[i];
            int j = i;
            while (j > 0 && strength[j - 1] < vv)
            {
                foundR[j] = foundR[j - 1];
                foundC[j] = foundC[j - 1];
                strength[j] = strength[j - 1];
                j--;
            }
            foundR[j] = rr;
            foundC[j] = cc;
            strength[j] = vv;
        }
        rows = foundR.ToArray();
        columns = foundC.ToArray();
    }

    static int QuantizeGray(byte value, int bins)
    {
        float scaled32 = value * (float)(bins - 1);
        int level = FeatureBankers(scaled32 / 255.0);
        if (level < 0) return 0;
        if (level > bins - 1) return bins - 1;
        return level;
    }

    static void CoocFeatureImageManaged(byte[] gray, byte[] mask, int width, int height, int bins, int drow, int dcol, out double energy, out double correlation, out double homogeneity, out double contrast)
    {
        var levels = new int[gray.Length];
        for (int i = 0; i < gray.Length; i++)
            levels[i] = QuantizeGray(gray[i], bins);
        var matrix = new double[bins * bins];
        double total = 0;
        int row0 = drow < 0 ? -drow : 0;
        int row1 = height - (drow > 0 ? drow : 0);
        int col0 = dcol < 0 ? -dcol : 0;
        int col1 = width - (dcol > 0 ? dcol : 0);
        for (int y = row0; y < row1; y++)
        {
            for (int x = col0; x < col1; x++)
            {
                int yb = y + drow, xb = x + dcol;
                if (mask[y * width + x] == 0 || mask[yb * width + xb] == 0)
                    continue;
                matrix[levels[y * width + x] * bins + levels[yb * width + xb]] += 1;
                total += 1;
            }
        }
        if (total <= 0)
        {
            energy = correlation = homogeneity = contrast = 0;
            return;
        }
        energy = 0;
        homogeneity = 0;
        contrast = 0;
        double meanRow = 0, meanCol = 0;
        for (int i = 0; i < bins; i++)
        {
            for (int j = 0; j < bins; j++)
            {
                double p = matrix[i * bins + j] / total;
                int delta = i - j;
                energy += p * p;
                contrast += delta * delta * p;
                homogeneity += p / (1.0 + Math.Abs(delta));
                meanRow += i * p;
                meanCol += j * p;
            }
        }
        double stdRow = 0, stdCol = 0, cov = 0;
        for (int i = 0; i < bins; i++)
        {
            for (int j = 0; j < bins; j++)
            {
                double p = matrix[i * bins + j] / total;
                stdRow += (i - meanRow) * (i - meanRow) * p;
                stdCol += (j - meanCol) * (j - meanCol) * p;
                cov += (i - meanRow) * (j - meanCol) * p;
            }
        }
        stdRow = Math.Sqrt(stdRow);
        stdCol = Math.Sqrt(stdCol);
        correlation = (stdRow < 1e-12 || stdCol < 1e-12) ? 0 : cov / (stdRow * stdCol);
    }

    static void EntropyGrayManaged(byte[] gray, byte[] mask, bool natural, out double entropy)
    {
        var counts = new int[256];
        int total = 0;
        for (int i = 0; i < gray.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            counts[gray[i]]++;
            total++;
        }
        if (total == 0)
        {
            entropy = 0;
            return;
        }
        double value = 0;
        for (int i = 0; i < 256; i++)
        {
            if (counts[i] == 0)
                continue;
            double p = counts[i] / (double)total;
            value -= p * (Math.Log(p) / Math.Log(2.0));
        }
        entropy = natural ? value * Math.Log(2.0) : value;
    }

    static void LstsqCentered(double[] rows, double[] cols, double[] values, int n, double centerRow, double centerCol, double mean, out double alpha, out double beta)
    {
        alpha = 0;
        beta = 0;
        if (n <= 0)
            return;
        double aa = 0, ab = 0, bb = 0, ay = 0, by = 0;
        for (int i = 0; i < n; i++)
        {
            double ar = rows[i] - centerRow;
            double ac = cols[i] - centerCol;
            double v = values[i] - mean;
            aa += ar * ar;
            ab += ar * ac;
            bb += ac * ac;
            ay += ar * v;
            by += ac * v;
        }
        double trace = aa + bb;
        double disc = Math.Sqrt(Math.Max(0, (aa - bb) * (aa - bb) + 4.0 * ab * ab));
        double l1 = 0.5 * (trace + disc);
        double l2 = 0.5 * (trace - disc);
        double rcond = (n > 2 ? n : 2) * 2.220446049250313e-16;
        if (l1 <= 0)
            return;
        if (l2 > rcond * l1)
        {
            double det = aa * bb - ab * ab;
            alpha = (bb * ay - ab * by) / det;
            beta = (aa * by - ab * ay) / det;
            return;
        }
        double vx, vy;
        if (Math.Abs(ab) > 0 || Math.Abs(aa - l1) > Math.Abs(bb - l1))
        {
            vx = l1 - bb;
            vy = ab;
            if (Math.Abs(vx) + Math.Abs(vy) == 0)
            {
                vx = ab;
                vy = l1 - aa;
            }
        }
        else
        {
            vx = ab;
            vy = l1 - aa;
        }
        double denom = vx * vx + vy * vy;
        if (denom <= 0)
            return;
        double scale = (vx * ay + vy * by) / (l1 * denom);
        alpha = scale * vx;
        beta = scale * vy;
    }

    static void GrayPlaneManaged(byte[] gray, byte[] mask, int width, int height, out double mrow, out double mcol, out double alpha, out double beta, out double mean, out double deviation)
    {
        var rows = new List<double>();
        var cols = new List<double>();
        var values = new List<double>();
        double sumR = 0, sumC = 0, sumV = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0)
                    continue;
                rows.Add(y);
                cols.Add(x);
                values.Add(gray[y * width + x]);
                sumR += y;
                sumC += x;
                sumV += gray[y * width + x];
            }
        }
        if (rows.Count == 0)
        {
            mrow = mcol = alpha = beta = mean = deviation = 0;
            return;
        }
        mrow = sumR / rows.Count;
        mcol = sumC / rows.Count;
        mean = sumV / rows.Count;
        LstsqCentered(rows.ToArray(), cols.ToArray(), values.ToArray(), rows.Count, mrow, mcol, mean, out alpha, out beta);
        double acc = 0;
        for (int i = 0; i < rows.Count; i++)
        {
            double residual = values[i] - mean - alpha * (rows[i] - mrow) - beta * (cols[i] - mcol);
            acc += residual * residual;
        }
        deviation = Math.Sqrt(acc / rows.Count);
    }

    static void AreaCenterGrayManaged(byte[] gray, byte[] mask, int width, int height, out double area, out double row, out double column)
    {
        double total = 0, sumR = 0, sumC = 0;
        bool any = false;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (mask[y * width + x] == 0)
                    continue;
                any = true;
                double value = gray[y * width + x];
                total += value;
                sumR += y * value;
                sumC += x * value;
            }
        }
        area = total;
        if (!any || total <= 0)
        {
            row = 0;
            column = 0;
            return;
        }
        row = sumR / total;
        column = sumC / total;
    }
}
