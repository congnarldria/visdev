namespace Vizion;

public static partial class Operators
{
    static double XformRoundEven(double value)
    {
        double sign = value < 0 ? -1 : 1;
        double absolute = Math.Abs(value);
        double bas = Math.Floor(absolute);
        double diff = absolute - bas;
        double whole = bas;
        if (diff > 0.5)
            whole = bas + 1;
        else if (diff == 0.5)
            whole = bas % 2 == 0 ? bas : bas + 1;
        return sign * whole;
    }

    static byte SatByteEven(float value)
    {
        double rounded = XformRoundEven(value);
        if (rounded < 0)
            return 0;
        if (rounded > 255)
            return 255;
        return (byte)rounded;
    }

    static double KeysHalf(double offset)
    {
        double span = Math.Abs(offset);
        double square = span * span;
        double cube = square * span;
        if (span <= 1)
            return 1.5 * cube - 2.5 * square + 1;
        if (span < 2)
            return -0.5 * cube + 2.5 * square - 4 * span + 2;
        return 0;
    }

    static double KeysOpenCv(double offset)
    {
        double span = Math.Abs(offset);
        double square = span * span;
        double cube = square * span;
        if (span <= 1)
            return 1.25 * cube - 2.25 * square + 1;
        if (span < 2)
            return -0.75 * cube + 3.75 * square - 6 * span + 3;
        return 0;
    }

    static void SampleCubic(byte[] src, int width, int height, int channels, double row, double col, bool opencv, double[] sampled)
    {
        int row0 = (int)Math.Floor(row);
        int col0 = (int)Math.Floor(col);
        for (int channel = 0; channel < channels; channel++)
            sampled[channel] = 0;
        for (int rowOffset = -1; rowOffset <= 2; rowOffset++)
        {
            double rowWeight = opencv ? KeysOpenCv(rowOffset - (row - row0)) : KeysHalf(rowOffset - (row - row0));
            int rawRow = row0 + rowOffset;
            int rowIndex = rawRow < 0 ? 0 : rawRow >= height ? height - 1 : rawRow;
            for (int colOffset = -1; colOffset <= 2; colOffset++)
            {
                double colWeight = opencv ? KeysOpenCv(colOffset - (col - col0)) : KeysHalf(colOffset - (col - col0));
                int rawCol = col0 + colOffset;
                int colIndex = rawCol < 0 ? 0 : rawCol >= width ? width - 1 : rawCol;
                double weight = rowWeight * colWeight;
                if (rawRow < 0 || rawRow >= height || rawCol < 0 || rawCol >= width)
                    weight = 0;
                int pixel = (rowIndex * width + colIndex) * channels;
                for (int channel = 0; channel < channels; channel++)
                    sampled[channel] += src[pixel + channel] * weight;
            }
        }
    }

    static byte SampleNearest(byte[] src, int width, int height, int channels, int channel, double col, double row)
    {
        int ix = (int)Math.Round(col, MidpointRounding.ToEven);
        int iy = (int)Math.Round(row, MidpointRounding.ToEven);
        if (ix < 0 || iy < 0 || ix >= width || iy >= height)
            return 0;
        return src[(iy * width + ix) * channels + channel];
    }

    static byte SampleLinear(byte[] src, int width, int height, int channels, int channel, double col, double row)
    {
        float sx = (float)col;
        float sy = (float)row;
        int x0 = (int)Math.Floor(sx);
        int y0 = (int)Math.Floor(sy);
        float ax = sx - x0;
        float ay = sy - y0;
        float acc = 0;
        for (int dy = 0; dy <= 1; dy++)
        {
            float wy = dy == 1 ? ay : 1 - ay;
            for (int dx = 0; dx <= 1; dx++)
            {
                float wx = dx == 1 ? ax : 1 - ax;
                int yy = y0 + dy;
                int xx = x0 + dx;
                if (yy >= 0 && xx >= 0 && yy < height && xx < width)
                    acc += wy * wx * src[(yy * width + xx) * channels + channel];
            }
        }
        return SatByteEven(acc);
    }

    static void WriteCubic(byte[] dst, int offset, int channels, double[] sampled)
    {
        for (int channel = 0; channel < channels; channel++)
        {
            double rounded = XformRoundEven(sampled[channel]);
            if (rounded < 0)
                rounded = 0;
            if (rounded > 255)
                rounded = 255;
            dst[offset + channel] = (byte)rounded;
        }
    }

    static void AdaptAffine(double[] hom, int width, int height, out int outW, out int outH, double[] shifted)
    {
        double minRow = double.PositiveInfinity, minCol = double.PositiveInfinity;
        double maxRow = double.NegativeInfinity, maxCol = double.NegativeInfinity;
        int[] rows = { 0, 0, height - 1, height - 1 };
        int[] cols = { 0, width - 1, 0, width - 1 };
        for (int i = 0; i < 4; i++)
        {
            double row = hom[0] * rows[i] + hom[1] * cols[i] + hom[2];
            double col = hom[3] * rows[i] + hom[4] * cols[i] + hom[5];
            minRow = Math.Min(minRow, row);
            maxRow = Math.Max(maxRow, row);
            minCol = Math.Min(minCol, col);
            maxCol = Math.Max(maxCol, col);
        }
        outH = Math.Max(1, (int)Math.Floor(maxRow - minRow) + 1);
        outW = Math.Max(1, (int)Math.Floor(maxCol - minCol) + 1);
        shifted[0] = hom[0];
        shifted[1] = hom[1];
        shifted[2] = hom[2] - minRow;
        shifted[3] = hom[3];
        shifted[4] = hom[4];
        shifted[5] = hom[5] - minCol;
    }

    static void WarpAffineManaged(byte[] src, int srcW, int srcH, int channels, double[] hom, int interp, int adapt, out byte[] dst, out int width, out int height)
    {
        double[] used = (double[])hom.Clone();
        width = srcW;
        height = srcH;
        if (adapt != 0)
            AdaptAffine(hom, srcW, srcH, out width, out height, used);
        dst = new byte[width * height * channels];
        double[] opencv = { used[4], used[3], used[5], used[1], used[0], used[2] };
        double[] sampled = new double[channels];
        if (interp == 2)
        {
            double det = opencv[0] * opencv[4] - opencv[1] * opencv[3];
            if (Math.Abs(det) < 1e-12)
                throw new ArgumentException("這個仿射把影像壓成一條線，沒辦法取樣");
            double inv00 = opencv[4] / det;
            double inv01 = -opencv[1] / det;
            double inv10 = -opencv[3] / det;
            double inv11 = opencv[0] / det;
            for (int row = 0; row < height; row++)
            {
                for (int col = 0; col < width; col++)
                {
                    double deltaCol = col - opencv[2];
                    double deltaRow = row - opencv[5];
                    double srcCol = inv00 * deltaCol + inv01 * deltaRow;
                    double srcRow = inv10 * deltaCol + inv11 * deltaRow;
                    SampleCubic(src, srcW, srcH, channels, srcRow, srcCol, false, sampled);
                    WriteCubic(dst, (row * width + col) * channels, channels, sampled);
                }
            }
            return;
        }
        double det2 = opencv[0] * opencv[4] - opencv[1] * opencv[3];
        double scale = det2 != 0 ? 1 / det2 : 0;
        float a11 = (float)(opencv[4] * scale);
        float a12 = (float)(-opencv[1] * scale);
        float a21 = (float)(-opencv[3] * scale);
        float a22 = (float)(opencv[0] * scale);
        float tx = (float)(-a11 * opencv[2] - a12 * opencv[5]);
        float ty = (float)(-a21 * opencv[2] - a22 * opencv[5]);
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                float sx = col * a11 + row * a12 + tx;
                float sy = col * a21 + row * a22 + ty;
                int offset = (row * width + col) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[offset + channel] = interp == 0
                        ? SampleNearest(src, srcW, srcH, channels, channel, sx, sy)
                        : SampleLinear(src, srcW, srcH, channels, channel, sx, sy);
            }
        }
    }

    static bool XformInvert3(double[] m, double[] inv)
    {
        double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if (!double.IsFinite(det) || Math.Abs(det) < 1e-12)
            return false;
        inv[0] = (m[4] * m[8] - m[5] * m[7]) / det;
        inv[1] = (m[2] * m[7] - m[1] * m[8]) / det;
        inv[2] = (m[1] * m[5] - m[2] * m[4]) / det;
        inv[3] = (m[5] * m[6] - m[3] * m[8]) / det;
        inv[4] = (m[0] * m[8] - m[2] * m[6]) / det;
        inv[5] = (m[2] * m[3] - m[0] * m[5]) / det;
        inv[6] = (m[3] * m[7] - m[4] * m[6]) / det;
        inv[7] = (m[1] * m[6] - m[0] * m[7]) / det;
        inv[8] = (m[0] * m[4] - m[1] * m[3]) / det;
        return true;
    }

    static void WarpProjManaged(byte[] src, int srcW, int srcH, int channels, double[] hom, int interp, int adapt, out byte[] dst, out int width, out int height)
    {
        double[] used = (double[])hom.Clone();
        width = srcW;
        height = srcH;
        if (adapt != 0)
        {
            double minRow = double.PositiveInfinity, minCol = double.PositiveInfinity;
            double maxRow = double.NegativeInfinity, maxCol = double.NegativeInfinity;
            int[] rows = { 0, 0, srcH - 1, srcH - 1 };
            int[] cols = { 0, srcW - 1, 0, srcW - 1 };
            for (int i = 0; i < 4; i++)
            {
                if (!ApplyProj(hom, rows[i], cols[i], out double row, out double col))
                    throw new ArgumentException("這個投影矩陣不能用來轉換影像");
                minRow = Math.Min(minRow, row);
                maxRow = Math.Max(maxRow, row);
                minCol = Math.Min(minCol, col);
                maxCol = Math.Max(maxCol, col);
            }
            height = Math.Max(1, (int)Math.Floor(maxRow - minRow) + 1);
            width = Math.Max(1, (int)Math.Floor(maxCol - minCol) + 1);
            used[0] = hom[0] - minRow * hom[6];
            used[1] = hom[1] - minRow * hom[7];
            used[2] = hom[2] - minRow * hom[8];
            used[3] = hom[3] - minCol * hom[6];
            used[4] = hom[4] - minCol * hom[7];
            used[5] = hom[5] - minCol * hom[8];
        }
        double[] opencv =
        {
            used[4], used[3], used[5],
            used[1], used[0], used[2],
            used[7], used[6], used[8],
        };
        double[] inverse = new double[9];
        if (!XformInvert3(opencv, inverse))
            throw new ArgumentException("這個投影矩陣不能用來轉換影像");
        dst = new byte[width * height * channels];
        double[] sampled = new double[channels];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double weight = inverse[6] * col + inverse[7] * row + inverse[8];
                int offset = (row * width + col) * channels;
                if (Math.Abs(weight) < 1e-12)
                    continue;
                double srcCol = (inverse[0] * col + inverse[1] * row + inverse[2]) / weight;
                double srcRow = (inverse[3] * col + inverse[4] * row + inverse[5]) / weight;
                if (interp == 2)
                {
                    SampleCubic(src, srcW, srcH, channels, srcRow, srcCol, true, sampled);
                    WriteCubic(dst, offset, channels, sampled);
                }
                else
                {
                    for (int channel = 0; channel < channels; channel++)
                        dst[offset + channel] = interp == 0
                            ? SampleNearest(src, srcW, srcH, channels, channel, srcCol, srcRow)
                            : SampleLinear(src, srcW, srcH, channels, channel, srcCol, srcRow);
                }
            }
        }
    }

    static float LinspaceOpen(double start, double stop, int count, int index)
    {
        double step = (stop - start) / count;
        return (float)(start + step * index);
    }

    static void PolarManaged(byte[] src, int srcW, int srcH, int channels, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, int interp, byte[] dst)
    {
        double[] sampled = new double[channels];
        for (int outRow = 0; outRow < height; outRow++)
        {
            float radius = LinspaceOpen(radiusStart, radiusEnd, height, outRow);
            for (int outCol = 0; outCol < width; outCol++)
            {
                float angle = LinspaceOpen(angleStart, angleEnd, width, outCol);
                float mapX = (float)(column + radius * MathF.Cos(angle));
                float mapY = (float)(row + radius * MathF.Sin(angle));
                int offset = (outRow * width + outCol) * channels;
                if (interp == 2)
                {
                    SampleCubic(src, srcW, srcH, channels, mapY, mapX, true, sampled);
                    WriteCubic(dst, offset, channels, sampled);
                }
                else
                {
                    for (int channel = 0; channel < channels; channel++)
                        dst[offset + channel] = interp == 0
                            ? SampleNearest(src, srcW, srcH, channels, channel, mapX, mapY)
                            : SampleLinear(src, srcW, srcH, channels, channel, mapX, mapY);
                }
            }
        }
    }

    static double[] ReflectManaged(double[] matrix, double px, double py, double qx, double qy)
    {
        double phi = Math.Atan2(qy - py, qx - px);
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        double[] linear = { cosine * cosine - sine * sine, 2 * cosine * sine, 0, 2 * cosine * sine, sine * sine - cosine * cosine, 0, 0, 0, 1 };
        double[] toOrigin = { 1, 0, -px, 0, 1, -py, 0, 0, 1 };
        double[] back = { 1, 0, px, 0, 1, py, 0, 0, 1 };
        double[] basis = { matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5], 0, 0, 1 };
        var mid = new double[9];
        var piece = new double[9];
        var result = new double[9];
        Mul3(linear, toOrigin, mid);
        Mul3(back, mid, piece);
        Mul3(piece, basis, result);
        return new[] { TidyHom(result[0]), TidyHom(result[1]), TidyHom(result[2]), TidyHom(result[3]), TidyHom(result[4]), TidyHom(result[5]) };
    }

    static bool SolveLinear(double[] a, double[] b, int n)
    {
        for (int i = 0; i < n; i++)
        {
            int pivot = i;
            for (int j = i + 1; j < n; j++)
            {
                if (Math.Abs(a[j * n + i]) > Math.Abs(a[pivot * n + i]))
                    pivot = j;
            }
            if (Math.Abs(a[pivot * n + i]) < 1e-10)
                return false;
            if (pivot != i)
            {
                for (int k = i; k < n; k++)
                    (a[i * n + k], a[pivot * n + k]) = (a[pivot * n + k], a[i * n + k]);
                (b[i], b[pivot]) = (b[pivot], b[i]);
            }
            for (int j = i + 1; j < n; j++)
            {
                double factor = a[j * n + i] / a[i * n + i];
                for (int k = i; k < n; k++)
                    a[j * n + k] -= factor * a[i * n + k];
                b[j] -= factor * b[i];
            }
        }
        for (int i = n - 1; i >= 0; i--)
        {
            double acc = b[i];
            for (int k = i + 1; k < n; k++)
                acc -= a[i * n + k] * b[k];
            b[i] = acc / a[i * n + i];
        }
        return true;
    }

    static bool LstSq(double[] design, double[] target, int rows, int cols, double[] solution)
    {
        if (rows < cols)
            return false;
        var ata = new double[cols * cols];
        var atb = new double[cols];
        for (int i = 0; i < cols; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                double acc = 0;
                for (int k = 0; k < rows; k++)
                    acc += design[k * cols + i] * design[k * cols + j];
                ata[i * cols + j] = acc;
            }
            double sum = 0;
            for (int k = 0; k < rows; k++)
                sum += design[k * cols + i] * target[k];
            atb[i] = sum;
        }
        var ataCopy = (double[])ata.Clone();
        var atbCopy = (double[])atb.Clone();
        if (SolveLinear(ataCopy, atbCopy, cols))
        {
            Array.Copy(atbCopy, solution, cols);
            return true;
        }
        var vec = new double[cols * cols];
        var work = (double[])ata.Clone();
        for (int i = 0; i < cols; i++)
            vec[i * cols + i] = 1;
        for (int iter = 0; iter < 64; iter++)
        {
            bool changed = false;
            for (int p = 0; p < cols - 1; p++)
            {
                for (int q = p + 1; q < cols; q++)
                {
                    double apq = work[p * cols + q];
                    double app = work[p * cols + p];
                    double aqq = work[q * cols + q];
                    if (Math.Abs(apq) <= 1e-15 * (Math.Abs(app) + Math.Abs(aqq) + 1e-30))
                        continue;
                    changed = true;
                    double tau = (aqq - app) / (2 * apq);
                    double t = (tau >= 0 ? 1 : -1) / (Math.Abs(tau) + Math.Sqrt(1 + tau * tau));
                    double c = 1 / Math.Sqrt(1 + t * t);
                    double s = t * c;
                    for (int k = 0; k < cols; k++)
                    {
                        if (k == p || k == q)
                            continue;
                        double wkp = work[k * cols + p];
                        double wkq = work[k * cols + q];
                        work[k * cols + p] = work[p * cols + k] = c * wkp - s * wkq;
                        work[k * cols + q] = work[q * cols + k] = s * wkp + c * wkq;
                    }
                    work[p * cols + p] = c * c * app - 2 * s * c * apq + s * s * aqq;
                    work[q * cols + q] = s * s * app + 2 * s * c * apq + c * c * aqq;
                    work[p * cols + q] = work[q * cols + p] = 0;
                    for (int k = 0; k < cols; k++)
                    {
                        double vkp = vec[k * cols + p];
                        double vkq = vec[k * cols + q];
                        vec[k * cols + p] = c * vkp - s * vkq;
                        vec[k * cols + q] = s * vkp + c * vkq;
                    }
                }
            }
            if (!changed)
                break;
        }
        var eval = new double[cols];
        double maxEval = 0;
        for (int j = 0; j < cols; j++)
        {
            eval[j] = work[j * cols + j];
            if (eval[j] > maxEval)
                maxEval = eval[j];
            solution[j] = 0;
        }
        for (int j = 0; j < cols; j++)
        {
            if (eval[j] <= 1e-12 * (maxEval + 1e-30))
                continue;
            double proj = 0;
            for (int k = 0; k < cols; k++)
                proj += vec[k * cols + j] * atb[k];
            proj /= eval[j];
            for (int k = 0; k < cols; k++)
                solution[k] += proj * vec[k * cols + j];
        }
        return true;
    }

    static double[] FitAffineManaged(double[] px, double[] py, double[] qx, double[] qy)
        => RobustFit(px, py, qx, qy, 3, FitAffineOnce);

    static double[] FitSimilarityManaged(double[] px, double[] py, double[] qx, double[] qy)
        => RobustFit(px, py, qx, qy, 2, FitSimilarityOnce);

    static double[] FitRigidManaged(double[] px, double[] py, double[] qx, double[] qy)
        => RobustFit(px, py, qx, qy, 2, FitRigidOnce);

    delegate double[] OnceFit(double[] px, double[] py, double[] qx, double[] qy);

    static double[] RobustFit(double[] px, double[] py, double[] qx, double[] qy, int minimum, OnceFit fit)
    {
        double[] matrix = fit(px, py, qx, qy);
        int count = px.Length;
        if (count <= minimum)
            return Tidy6(matrix);
        var srcR = (double[])px.Clone();
        var srcC = (double[])py.Clone();
        var dstR = (double[])qx.Clone();
        var dstC = (double[])qy.Clone();
        for (int turn = 0; turn < 3; turn++)
        {
            var error = new double[count];
            for (int i = 0; i < count; i++)
            {
                double row = matrix[0] * srcR[i] + matrix[1] * srcC[i] + matrix[2];
                double col = matrix[3] * srcR[i] + matrix[4] * srcC[i] + matrix[5];
                error[i] = Math.Sqrt((row - dstR[i]) * (row - dstR[i]) + (col - dstC[i]) * (col - dstC[i]));
            }
            double median = XformMedian(error);
            double limit = median > 0.4 ? 2.5 * median : 1.0;
            int kept = 0;
            bool all = true;
            for (int i = 0; i < count; i++)
            {
                if (error[i] <= limit + 1e-9)
                    kept++;
                else
                    all = false;
            }
            if (kept < minimum || all)
                break;
            var nextR = new double[kept];
            var nextC = new double[kept];
            var nextQr = new double[kept];
            var nextQc = new double[kept];
            int write = 0;
            for (int i = 0; i < count; i++)
            {
                if (error[i] > limit + 1e-9)
                    continue;
                nextR[write] = srcR[i];
                nextC[write] = srcC[i];
                nextQr[write] = dstR[i];
                nextQc[write] = dstC[i];
                write++;
            }
            srcR = nextR;
            srcC = nextC;
            dstR = nextQr;
            dstC = nextQc;
            count = kept;
            matrix = fit(srcR, srcC, dstR, dstC);
        }
        return Tidy6(matrix);
    }

    static double XformMedian(double[] values)
    {
        var copy = (double[])values.Clone();
        Array.Sort(copy);
        if (copy.Length % 2 == 1)
            return copy[copy.Length / 2];
        return 0.5 * (copy[copy.Length / 2 - 1] + copy[copy.Length / 2]);
    }

    static double[] Tidy6(double[] matrix)
    {
        var tidy = new double[6];
        for (int i = 0; i < 6; i++)
            tidy[i] = TidyHom(matrix[i]);
        return tidy;
    }

    static double[] FitAffineOnce(double[] px, double[] py, double[] qx, double[] qy)
    {
        int count = px.Length;
        var design = new double[count * 2 * 6];
        var target = new double[count * 2];
        for (int i = 0; i < count; i++)
        {
            design[(i * 2) * 6 + 0] = px[i];
            design[(i * 2) * 6 + 1] = py[i];
            design[(i * 2) * 6 + 2] = 1;
            design[(i * 2 + 1) * 6 + 3] = px[i];
            design[(i * 2 + 1) * 6 + 4] = py[i];
            design[(i * 2 + 1) * 6 + 5] = 1;
            target[i * 2] = qx[i];
            target[i * 2 + 1] = qy[i];
        }
        var solved = new double[6];
        if (!LstSq(design, target, count * 2, 6, solved))
            throw new ArgumentException("這些點估計不出仿射矩陣");
        return solved;
    }

    static double[] FitSimilarityOnce(double[] px, double[] py, double[] qx, double[] qy)
    {
        int count = px.Length;
        var design = new double[count * 2 * 4];
        var target = new double[count * 2];
        for (int i = 0; i < count; i++)
        {
            design[(i * 2) * 4 + 0] = px[i];
            design[(i * 2) * 4 + 1] = -py[i];
            design[(i * 2) * 4 + 2] = 1;
            design[(i * 2 + 1) * 4 + 0] = py[i];
            design[(i * 2 + 1) * 4 + 1] = px[i];
            design[(i * 2 + 1) * 4 + 3] = 1;
            target[i * 2] = qx[i];
            target[i * 2 + 1] = qy[i];
        }
        var solved = new double[4];
        if (!LstSq(design, target, count * 2, 4, solved))
            throw new ArgumentException("這些點估計不出相似變換");
        return new[] { solved[0], -solved[1], solved[2], solved[1], solved[0], solved[3] };
    }

    static double[] FitRigidOnce(double[] px, double[] py, double[] qx, double[] qy)
    {
        int count = px.Length;
        double srcR = 0, srcC = 0, dstR = 0, dstC = 0;
        for (int i = 0; i < count; i++)
        {
            srcR += px[i];
            srcC += py[i];
            dstR += qx[i];
            dstC += qy[i];
        }
        srcR /= count;
        srcC /= count;
        dstR /= count;
        dstC /= count;
        double c00 = 0, c01 = 0, c10 = 0, c11 = 0;
        for (int i = 0; i < count; i++)
        {
            double sr = px[i] - srcR, sc = py[i] - srcC, dr = qx[i] - dstR, dc = qy[i] - dstC;
            c00 += sr * dr;
            c01 += sr * dc;
            c10 += sc * dr;
            c11 += sc * dc;
        }
        Svd2(c00, c01, c10, c11, out double[] u, out double[] vt);
        double r00 = vt[0] * u[0] + vt[2] * u[1];
        double r01 = vt[0] * u[2] + vt[2] * u[3];
        double r10 = vt[1] * u[0] + vt[3] * u[1];
        double r11 = vt[1] * u[2] + vt[3] * u[3];
        if (r00 * r11 - r01 * r10 < 0)
        {
            vt[2] = -vt[2];
            vt[3] = -vt[3];
            r00 = vt[0] * u[0] + vt[2] * u[1];
            r01 = vt[0] * u[2] + vt[2] * u[3];
            r10 = vt[1] * u[0] + vt[3] * u[1];
            r11 = vt[1] * u[2] + vt[3] * u[3];
        }
        return new[]
        {
            r00, r01, dstR - (r00 * srcR + r01 * srcC),
            r10, r11, dstC - (r10 * srcR + r11 * srcC),
        };
    }

    static void Svd2(double a00, double a01, double a10, double a11, out double[] u, out double[] vt)
    {
        double ata00 = a00 * a00 + a10 * a10;
        double ata01 = a00 * a01 + a10 * a11;
        double ata11 = a01 * a01 + a11 * a11;
        double trace = ata00 + ata11;
        double det = ata00 * ata11 - ata01 * ata01;
        double disc = Math.Sqrt(Math.Max(0, trace * trace * 0.25 - det));
        double l0 = trace * 0.5 + disc;
        double l1 = trace * 0.5 - disc;
        double v00, v10;
        if (Math.Abs(ata01) > 1e-18)
        {
            v00 = l0 - ata11;
            v10 = ata01;
        }
        else if (ata00 >= ata11)
        {
            v00 = 1;
            v10 = 0;
        }
        else
        {
            v00 = 0;
            v10 = 1;
        }
        double n0 = Math.Sqrt(v00 * v00 + v10 * v10);
        if (n0 < 1e-18)
        {
            v00 = 1;
            v10 = 0;
            n0 = 1;
        }
        v00 /= n0;
        v10 /= n0;
        double v01 = -v10;
        double v11 = v00;
        vt = new[] { v00, v10, v01, v11 };
        u = new double[4];
        n0 = Math.Sqrt(Math.Max(0, l0));
        double n1 = Math.Sqrt(Math.Max(0, l1));
        if (n0 > 1e-15)
        {
            u[0] = (a00 * v00 + a01 * v10) / n0;
            u[2] = (a10 * v00 + a11 * v10) / n0;
        }
        else
        {
            u[0] = 1;
            u[2] = 0;
        }
        if (n1 > 1e-15)
        {
            u[1] = (a00 * v01 + a01 * v11) / n1;
            u[3] = (a10 * v01 + a11 * v11) / n1;
        }
        else
        {
            u[1] = -u[2];
            u[3] = u[0];
        }
    }

    static double[] FitProjectiveManaged(double[] px, double[] py, double[] pw, double[] qx, double[] qy, double[] qw)
    {
        int count = px.Length;
        var src = new float[count * 2];
        var dst = new float[count * 2];
        for (int i = 0; i < count; i++)
        {
            src[i * 2] = (float)(py[i] / pw[i]);
            src[i * 2 + 1] = (float)(px[i] / pw[i]);
            dst[i * 2] = (float)(qy[i] / qw[i]);
            dst[i * 2 + 1] = (float)(qx[i] / qw[i]);
        }
        double[] mapped;
        if (count <= 4)
        {
            if (!PerspectiveFit(src, dst, count, out mapped))
                throw new ArgumentException("這些點估計不出投影矩陣");
        }
        else
        {
            double best = double.PositiveInfinity;
            double[]? bestError = null;
            void Consider(int[] idx)
            {
                var cs = new float[8];
                var cd = new float[8];
                for (int k = 0; k < 4; k++)
                {
                    cs[k * 2] = src[idx[k] * 2];
                    cs[k * 2 + 1] = src[idx[k] * 2 + 1];
                    cd[k * 2] = dst[idx[k] * 2];
                    cd[k * 2 + 1] = dst[idx[k] * 2 + 1];
                }
                if (!PerspectiveFit(cs, cd, 4, out double[] trial))
                    return;
                double[] error = ProjError(trial, src, dst, count);
                double score = XformMedian(error);
                if (score < best)
                {
                    best = score;
                    bestError = error;
                }
            }
            if (count <= 12)
            {
                var idx = new[] { 0, 1, 2, 3 };
                do
                    Consider(idx);
                while (NextCombination(idx, count, 4));
            }
            else
            {
                var rng = Pcg64.Seed0();
                for (int sample = 0; sample < 80; sample++)
                    Consider(rng.Choice4(count));
            }
            if (bestError == null)
                throw new ArgumentException("這些點估計不出投影矩陣");
            double limit = best > 0.4 ? 2.5 * best : 1.0;
            var keep = new bool[count];
            int kept = 0;
            for (int i = 0; i < count; i++)
            {
                keep[i] = bestError[i] <= limit + 1e-9;
                if (keep[i])
                    kept++;
            }
            if (kept < 4)
            {
                Array.Clear(keep);
                for (int n = 0; n < 4; n++)
                {
                    int bestIndex = -1;
                    for (int i = 0; i < count; i++)
                    {
                        if (keep[i])
                            continue;
                        if (bestIndex < 0 || bestError[i] < bestError[bestIndex])
                            bestIndex = i;
                    }
                    keep[bestIndex] = true;
                }
                kept = 4;
            }
            var ks = new float[kept * 2];
            var kd = new float[kept * 2];
            int write = 0;
            for (int i = 0; i < count; i++)
            {
                if (!keep[i])
                    continue;
                ks[write * 2] = src[i * 2];
                ks[write * 2 + 1] = src[i * 2 + 1];
                kd[write * 2] = dst[i * 2];
                kd[write * 2 + 1] = dst[i * 2 + 1];
                write++;
            }
            if (!PerspectiveFit(ks, kd, kept, out mapped))
                throw new ArgumentException("這些點估計不出投影矩陣");
        }
        return new[]
        {
            TidyHom(mapped[4]), TidyHom(mapped[3]), TidyHom(mapped[5]),
            TidyHom(mapped[1]), TidyHom(mapped[0]), TidyHom(mapped[2]),
            TidyHom(mapped[7]), TidyHom(mapped[6]), TidyHom(mapped[8]),
        };
    }

    static bool NextCombination(int[] idx, int n, int k)
    {
        int i = k - 1;
        while (i >= 0 && idx[i] == n - k + i)
            i--;
        if (i < 0)
            return false;
        idx[i]++;
        for (i = i + 1; i < k; i++)
            idx[i] = idx[i - 1] + 1;
        return true;
    }

    static bool PerspectiveFit(float[] src, float[] dst, int count, out double[] mapped)
    {
        mapped = new double[9];
        if (count == 4 && Perspective4(src, dst, mapped))
            return true;
        return FindHomography(src, dst, count, mapped);
    }

    static bool Perspective4(float[] src, float[] dst, double[] mapped)
    {
        var a = new double[64];
        var b = new double[8];
        for (int i = 0; i < 4; i++)
        {
            double x = src[i * 2], y = src[i * 2 + 1], u = dst[i * 2], v = dst[i * 2 + 1];
            a[(i * 2) * 8 + 0] = x;
            a[(i * 2) * 8 + 1] = y;
            a[(i * 2) * 8 + 2] = 1;
            a[(i * 2) * 8 + 6] = -x * u;
            a[(i * 2) * 8 + 7] = -y * u;
            b[i * 2] = u;
            a[(i * 2 + 1) * 8 + 3] = x;
            a[(i * 2 + 1) * 8 + 4] = y;
            a[(i * 2 + 1) * 8 + 5] = 1;
            a[(i * 2 + 1) * 8 + 6] = -x * v;
            a[(i * 2 + 1) * 8 + 7] = -y * v;
            b[i * 2 + 1] = v;
        }
        if (!SolveLinear(a, b, 8))
            return false;
        for (int i = 0; i < 8; i++)
            mapped[i] = b[i];
        mapped[8] = 1;
        return true;
    }

    static void Hartley(float[] pts, int count, double[] t, float[] output)
    {
        double cx = 0, cy = 0, dist = 0;
        for (int i = 0; i < count; i++)
        {
            cx += pts[i * 2];
            cy += pts[i * 2 + 1];
        }
        cx /= count;
        cy /= count;
        for (int i = 0; i < count; i++)
            dist += Math.Sqrt((pts[i * 2] - cx) * (pts[i * 2] - cx) + (pts[i * 2 + 1] - cy) * (pts[i * 2 + 1] - cy));
        dist /= count;
        double scale = dist > 1e-12 ? Math.Sqrt(2) / dist : 1;
        t[0] = scale; t[1] = 0; t[2] = -scale * cx;
        t[3] = 0; t[4] = scale; t[5] = -scale * cy;
        t[6] = 0; t[7] = 0; t[8] = 1;
        for (int i = 0; i < count; i++)
        {
            output[i * 2] = (float)(scale * (pts[i * 2] - cx));
            output[i * 2 + 1] = (float)(scale * (pts[i * 2 + 1] - cy));
        }
    }

    static void Mul3(double[] left, double[] right, double[] output)
    {
        var sum = new double[9];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                double acc = 0;
                for (int k = 0; k < 3; k++)
                    acc += left[row * 3 + k] * right[k * 3 + col];
                sum[row * 3 + col] = acc;
            }
        }
        Array.Copy(sum, output, 9);
    }

    static bool FindHomography(float[] src, float[] dst, int count, double[] mapped)
    {
        var ns = new float[count * 2];
        var nd = new float[count * 2];
        var ts = new double[9];
        var td = new double[9];
        var tdInv = new double[9];
        Hartley(src, count, ts, ns);
        Hartley(dst, count, td, nd);
        var design = new double[count * 2 * 9];
        for (int i = 0; i < count; i++)
        {
            double x = ns[i * 2], y = ns[i * 2 + 1], u = nd[i * 2], v = nd[i * 2 + 1];
            design[(i * 2) * 9 + 0] = -x;
            design[(i * 2) * 9 + 1] = -y;
            design[(i * 2) * 9 + 2] = -1;
            design[(i * 2) * 9 + 6] = u * x;
            design[(i * 2) * 9 + 7] = u * y;
            design[(i * 2) * 9 + 8] = u;
            design[(i * 2 + 1) * 9 + 3] = -x;
            design[(i * 2 + 1) * 9 + 4] = -y;
            design[(i * 2 + 1) * 9 + 5] = -1;
            design[(i * 2 + 1) * 9 + 6] = v * x;
            design[(i * 2 + 1) * 9 + 7] = v * y;
            design[(i * 2 + 1) * 9 + 8] = v;
        }
        var vt = new double[81];
        if (!JacobiVt(design, count * 2, 9, vt) || !XformInvert3(td, tdInv))
            return false;
        var hn = new double[9];
        for (int i = 0; i < 9; i++)
            hn[i] = vt[8 * 9 + i];
        if (Math.Abs(hn[8]) > 1e-15)
        {
            for (int i = 0; i < 9; i++)
                hn[i] /= hn[8];
        }
        var mid = new double[9];
        Mul3(tdInv, hn, mid);
        Mul3(mid, ts, mapped);
        if (Math.Abs(mapped[8]) > 1e-15)
        {
            for (int i = 0; i < 9; i++)
                mapped[i] /= mapped[8];
        }
        return true;
    }

    static bool JacobiVt(double[] src, int rows, int cols, double[] vt)
    {
        var a = (double[])src.Clone();
        var v = new double[cols * cols];
        for (int i = 0; i < cols; i++)
            v[i * cols + i] = 1;
        for (int iter = 0; iter < 80; iter++)
        {
            bool changed = false;
            for (int p = 0; p < cols - 1; p++)
            {
                for (int q = p + 1; q < cols; q++)
                {
                    double app = 0, aqq = 0, apq = 0;
                    for (int i = 0; i < rows; i++)
                    {
                        double ap = a[i * cols + p];
                        double aq = a[i * cols + q];
                        app += ap * ap;
                        aqq += aq * aq;
                        apq += ap * aq;
                    }
                    if (Math.Abs(apq) <= 1e-15 * Math.Sqrt(app * aqq + 1e-30))
                        continue;
                    changed = true;
                    double tau = (aqq - app) / (2 * apq);
                    double t = (tau >= 0 ? 1 : -1) / (Math.Abs(tau) + Math.Sqrt(1 + tau * tau));
                    double c = 1 / Math.Sqrt(1 + t * t);
                    double s = t * c;
                    for (int i = 0; i < rows; i++)
                    {
                        double ap = a[i * cols + p];
                        double aq = a[i * cols + q];
                        a[i * cols + p] = c * ap - s * aq;
                        a[i * cols + q] = s * ap + c * aq;
                    }
                    for (int i = 0; i < cols; i++)
                    {
                        double vp = v[i * cols + p];
                        double vq = v[i * cols + q];
                        v[i * cols + p] = c * vp - s * vq;
                        v[i * cols + q] = s * vp + c * vq;
                    }
                }
            }
            if (!changed)
                break;
        }
        var norms = new double[cols];
        var order = new int[cols];
        for (int p = 0; p < cols; p++)
        {
            double acc = 0;
            for (int i = 0; i < rows; i++)
                acc += a[i * cols + p] * a[i * cols + p];
            norms[p] = acc;
            order[p] = p;
        }
        for (int p = 0; p < cols; p++)
        {
            for (int q = p + 1; q < cols; q++)
            {
                if (norms[order[q]] > norms[order[p]])
                    (order[p], order[q]) = (order[q], order[p]);
            }
        }
        for (int p = 0; p < cols; p++)
        {
            for (int q = 0; q < cols; q++)
                vt[p * cols + q] = v[q * cols + order[p]];
        }
        return true;
    }

    static double[] ProjError(double[] mapped, float[] src, float[] dst, int count)
    {
        var error = new double[count];
        for (int i = 0; i < count; i++)
        {
            double x = src[i * 2], y = src[i * 2 + 1];
            double w = mapped[6] * x + mapped[7] * y + mapped[8];
            if (Math.Abs(w) < 1e-12)
            {
                error[i] = double.PositiveInfinity;
                continue;
            }
            double u = (mapped[0] * x + mapped[1] * y + mapped[2]) / w;
            double v = (mapped[3] * x + mapped[4] * y + mapped[5]) / w;
            error[i] = Math.Sqrt((u - dst[i * 2]) * (u - dst[i * 2]) + (v - dst[i * 2 + 1]) * (v - dst[i * 2 + 1]));
        }
        return error;
    }

    sealed class Pcg64
    {
        ulong stateHi, stateLo, incHi, incLo;
        bool has;
        uint held;

        public static Pcg64 Seed0() => new()
        {
            stateHi = 0x1aa1b5345996452dUL,
            stateLo = 0x09585eb7a69561e3UL,
            incHi = 0x418ddadb3af71a82UL,
            incLo = 0x588133bc447873a9UL,
        };

        static void Mul64(ulong left, ulong right, out ulong hi, out ulong lo)
        {
            ulong left0 = (uint)left, left1 = left >> 32, right0 = (uint)right, right1 = right >> 32;
            ulong low = left0 * right0;
            ulong mid1 = left0 * right1;
            ulong mid2 = left1 * right0;
            ulong high = left1 * right1;
            ulong mid = (low >> 32) + (uint)mid1 + (uint)mid2;
            lo = (low & 0xffffffffUL) | (mid << 32);
            hi = high + (mid1 >> 32) + (mid2 >> 32) + (mid >> 32);
        }

        ulong Next64()
        {
            Mul64(stateLo, 0x4385df649fccf645UL, out ulong lowHigh, out ulong lowLow);
            Mul64(stateLo, 0x2360ed051fc65da4UL, out _, out ulong midALow);
            Mul64(stateHi, 0x4385df649fccf645UL, out _, out ulong midBLow);
            ulong nextLo = lowLow + incLo;
            ulong nextHi = lowHigh + midALow + midBLow + incHi + (nextLo < lowLow ? 1UL : 0UL);
            stateLo = nextLo;
            stateHi = nextHi;
            ulong mixed = stateHi ^ stateLo;
            int rot = (int)(stateHi >> 58);
            return (mixed >> rot) | (mixed << ((-rot) & 63));
        }

        uint Next32()
        {
            if (has)
            {
                has = false;
                return held;
            }
            ulong raw = Next64();
            held = (uint)(raw >> 32);
            has = true;
            return (uint)raw;
        }

        uint Bounded(uint inclusive)
        {
            if (inclusive == 0)
                return 0;
            uint range = inclusive + 1;
            ulong scaled = (ulong)Next32() * range;
            uint leftover = (uint)scaled;
            if (leftover < range)
            {
                uint threshold = (0xffffffffu - inclusive) % range;
                while (leftover < threshold)
                {
                    scaled = (ulong)Next32() * range;
                    leftover = (uint)scaled;
                }
            }
            return (uint)(scaled >> 32);
        }

        public int[] Choice4(int count)
        {
            var idx = new int[4];
            var seen = new int[4];
            for (int slot = 0; slot < 4; slot++)
            {
                int value = (int)Bounded((uint)(count - 4 + slot));
                bool found = false;
                for (int step = 0; step < slot; step++)
                {
                    if (seen[step] == value)
                        found = true;
                }
                if (!found)
                {
                    seen[slot] = value;
                    idx[slot] = value;
                }
                else
                {
                    seen[slot] = count - 4 + slot;
                    idx[slot] = count - 4 + slot;
                }
            }
            for (int slot = 3; slot >= 1; slot--)
            {
                int pick = (int)Bounded((uint)slot);
                (idx[pick], idx[slot]) = (idx[slot], idx[pick]);
            }
            return idx;
        }
    }
}
