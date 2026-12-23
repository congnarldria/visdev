namespace Vizion;

public static partial class Operators
{
    static void Histo2DimManaged(byte[] gray1, byte[] gray2, byte[]? domain1, byte[]? domain2, byte[] histo)
    {
        var counts = new int[256 * 256];
        for (int i = 0; i < gray1.Length; i++)
        {
            if (domain1 != null && domain1[i] == 0)
                continue;
            if (domain2 != null && domain2[i] == 0)
                continue;
            counts[gray1[i] * 256 + gray2[i]]++;
        }
        for (int i = 0; i < counts.Length; i++)
            histo[i] = counts[i] > 255 ? (byte)255 : (byte)counts[i];
    }

    static int FeatureStatsReflect101(int index, int length)
    {
        if (length <= 1)
            return 0;
        while (index < 0 || index >= length)
        {
            if (index < 0)
                index = -index;
            if (index >= length)
                index = 2 * length - 2 - index;
        }
        return index;
    }

    static void FeatureStatsSepFilter(float[] src, int width, int height, float[] kx, float[] ky, float[] dst, float[] tmp)
    {
        int rx = kx.Length / 2;
        int ry = ky.Length / 2;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int k = 0; k < kx.Length; k++)
                    sum += src[y * width + FeatureStatsReflect101(x + k - rx, width)] * kx[k];
                tmp[y * width + x] = (float)sum;
            }
        }
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int k = 0; k < ky.Length; k++)
                    sum += tmp[FeatureStatsReflect101(y + k - ry, height) * width + x] * ky[k];
                dst[y * width + x] = (float)sum;
            }
        }
    }

    static void FeatureBoxSum(float[] src, int width, int height, int block, float[] dst)
    {
        int radius = block / 2;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double sum = 0;
                for (int yy = -radius; yy <= radius; yy++)
                {
                    for (int xx = -radius; xx <= radius; xx++)
                        sum += src[FeatureStatsReflect101(y + yy, height) * width + FeatureStatsReflect101(x + xx, width)];
                }
                dst[y * width + x] = (float)sum;
            }
        }
    }

    static void CornerResponseManaged(byte[] gray, int width, int height, int block, double weight, double scale, byte[] mapped)
    {
        int pixels = width * height;
        var src = new float[pixels];
        var dx = new float[pixels];
        var dy = new float[pixels];
        var tmp = new float[pixels];
        var xx = new float[pixels];
        var xy = new float[pixels];
        var yy = new float[pixels];
        var boxX = new float[pixels];
        var boxY = new float[pixels];
        var boxXy = new float[pixels];
        for (int i = 0; i < pixels; i++)
            src[i] = gray[i];
        double sobelScale = 1.0 / (4.0 * block * 255.0);
        float[] kx = { (float)(-sobelScale), 0f, (float)sobelScale };
        float[] ky = { 1f, 2f, 1f };
        float[] sx = { 1f, 2f, 1f };
        float[] sy = { (float)(-sobelScale), 0f, (float)sobelScale };
        FeatureStatsSepFilter(src, width, height, kx, ky, dx, tmp);
        FeatureStatsSepFilter(src, width, height, sx, sy, dy, tmp);
        for (int i = 0; i < pixels; i++)
        {
            xx[i] = dx[i] * dx[i];
            xy[i] = dx[i] * dy[i];
            yy[i] = dy[i] * dy[i];
        }
        FeatureBoxSum(xx, width, height, block, boxX);
        FeatureBoxSum(xy, width, height, block, boxXy);
        FeatureBoxSum(yy, width, height, block, boxY);
        for (int i = 0; i < pixels; i++)
        {
            float a = boxX[i];
            float b = boxXy[i];
            float c = boxY[i];
            float response = (float)(a * c - b * b - weight * (a + c) * (a + c));
            double value = FeatureBankersRound(128.0 + response / scale);
            if (value < 0) value = 0;
            if (value > 255) value = 255;
            mapped[i] = (byte)value;
        }
    }

    static double FeatureBankersRound(double value)
    {
        double sign = value < 0 ? -1 : 1;
        double mag = Math.Abs(value);
        double bas = Math.Floor(mag);
        double frac = mag - bas;
        double rounded;
        if (frac > 0.5) rounded = bas + 1;
        else if (frac < 0.5) rounded = bas;
        else rounded = (((long)bas) & 1) != 0 ? bas + 1 : bas;
        return sign * rounded;
    }

    static double FeatureCubicWeight(double offset)
    {
        double span = Math.Abs(offset);
        double square = span * span;
        double cube = square * span;
        if (span <= 1.0)
            return 1.5 * cube - 2.5 * square + 1.0;
        if (span < 2.0)
            return -0.5 * cube + 2.5 * square - 4.0 * span + 2.0;
        return 0.0;
    }

    static int FeatureStatsClamp(int value, int low, int high)
    {
        if (value < low) return low;
        if (value > high) return high;
        return value;
    }

    static double FeatureSamplePlane(byte[] plane, int width, int height, double row, double column, int mode)
    {
        if (mode == 1)
        {
            int rr = (int)Math.Floor(row + 0.5);
            int cc = (int)Math.Floor(column + 0.5);
            return plane[rr * width + cc];
        }
        if (mode == 2)
        {
            int row0 = (int)Math.Floor(row);
            int col0 = (int)Math.Floor(column);
            double total = 0;
            for (int ro = -1; ro <= 2; ro++)
            {
                double rw = FeatureCubicWeight(ro - (row - row0));
                int ri = FeatureStatsClamp(row0 + ro, 0, height - 1);
                for (int co = -1; co <= 2; co++)
                {
                    double cw = FeatureCubicWeight(co - (column - col0));
                    int ci = FeatureStatsClamp(col0 + co, 0, width - 1);
                    total += plane[ri * width + ci] * rw * cw;
                }
            }
            return total;
        }
        int y0 = (int)Math.Floor(row);
        int x0 = (int)Math.Floor(column);
        int y1 = y0 + 1 < height ? y0 + 1 : height - 1;
        int x1 = x0 + 1 < width ? x0 + 1 : width - 1;
        double dr = row - y0;
        double dc = column - x0;
        double top = plane[y0 * width + x0] * (1.0 - dc) + plane[y0 * width + x1] * dc;
        double bottom = plane[y1 * width + x0] * (1.0 - dc) + plane[y1 * width + x1] * dc;
        return top * (1.0 - dr) + bottom * dr;
    }

    static void GetGrayvalInterpolatedManaged(ImageBuffer image, double[] rows, double[] columns, int mode, double[] values)
    {
        for (int i = 0; i < rows.Length; i++)
        {
            double row = rows[i];
            double column = columns[i];
            if (mode == 1)
            {
                int rr = (int)Math.Floor(row + 0.5);
                int cc = (int)Math.Floor(column + 0.5);
                if (rr < 0 || cc < 0 || rr >= image.Height || cc >= image.Width)
                    throw new ArgumentOutOfRangeException(nameof(rows), "座標超出影像");
            }
            else if (row < 0 || column < 0 || row > image.Height - 1 || column > image.Width - 1)
            {
                throw new ArgumentOutOfRangeException(nameof(rows), "座標超出影像");
            }
        }
        if (image.Channels == 1)
        {
            for (int i = 0; i < rows.Length; i++)
                values[i] = FeatureSamplePlane(image.Pixels, image.Width, image.Height, rows[i], columns[i], mode);
            return;
        }
        int plane = image.Width * image.Height;
        var reds = new byte[plane];
        var greens = new byte[plane];
        var blues = new byte[plane];
        for (int i = 0; i < plane; i++)
        {
            blues[i] = image.Pixels[i * 3];
            greens[i] = image.Pixels[i * 3 + 1];
            reds[i] = image.Pixels[i * 3 + 2];
        }
        for (int i = 0; i < rows.Length; i++)
        {
            values[i * 3] = FeatureSamplePlane(reds, image.Width, image.Height, rows[i], columns[i], mode);
            values[i * 3 + 1] = FeatureSamplePlane(greens, image.Width, image.Height, rows[i], columns[i], mode);
            values[i * 3 + 2] = FeatureSamplePlane(blues, image.Width, image.Height, rows[i], columns[i], mode);
        }
    }

    static void GrayHistoRangeManaged(byte[] gray, byte[] mask, double low, double high, int[] counts)
    {
        Array.Clear(counts);
        double width = (high - low) / counts.Length;
        for (int i = 0; i < gray.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            double value = gray[i];
            if (value < low || value > high)
                continue;
            int bin;
            if (value == high)
                bin = counts.Length - 1;
            else
            {
                bin = (int)Math.Floor((value - low) / width);
                if (bin < 0) bin = 0;
                if (bin >= counts.Length) bin = counts.Length - 1;
            }
            counts[bin]++;
        }
    }

    static void GrayHistoAbsManaged(byte[] gray, byte[] mask, int step, int[] counts)
    {
        Array.Clear(counts);
        for (int i = 0; i < gray.Length; i++)
        {
            if (mask[i] == 0)
                continue;
            counts[gray[i] / step]++;
        }
    }

    static void EllipticAxisGrayManaged(byte[] gray, byte[] mask, int width, int height, out double ra, out double rb, out double phi)
    {
        double total = 0, sumRow = 0, sumCol = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int index = y * width + x;
                if (mask[index] == 0)
                    continue;
                double weight = gray[index];
                total += weight;
                sumRow += weight * y;
                sumCol += weight * x;
            }
        }
        if (total <= 0)
        {
            ra = rb = phi = 0;
            return;
        }
        double meanRow = sumRow / total;
        double meanCol = sumCol / total;
        double mu20 = 0, mu02 = 0, mu11 = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int index = y * width + x;
                if (mask[index] == 0)
                    continue;
                double weight = gray[index];
                double drow = y - meanRow;
                double dcol = x - meanCol;
                mu20 += weight * dcol * dcol;
                mu02 += weight * drow * drow;
                mu11 += weight * drow * dcol;
            }
        }
        double spread = Math.Sqrt((mu20 - mu02) * (mu20 - mu02) + 4.0 * mu11 * mu11);
        double major = (mu20 + mu02 + spread) / total;
        double minor = (mu20 + mu02 - spread) / total;
        if (major < 0) major = 0;
        if (minor < 0) minor = 0;
        ra = Math.Sqrt(2.0 * major);
        rb = Math.Sqrt(2.0 * minor);
        phi = mu20 + mu02 < 1e-6 ? 0 : 0.5 * Math.Atan2(2.0 * mu11, mu20 - mu02);
    }

    static int FeatureHullSign(int value) => value > 0 ? 1 : value < 0 ? -1 : 0;

    static int FeatureSklansky(int[] cols, int[] rows, int start, int end, int[] stack, int stackBase, int nsign, int sign2)
    {
        int incr = end > start ? 1 : -1;
        int pprev = start;
        int pcur = pprev + incr;
        int pnext = pcur + incr;
        int stacksize = 3;
        if (start == end || (cols[start] == cols[end] && rows[start] == rows[end]))
        {
            stack[stackBase] = start;
            return 1;
        }
        stack[stackBase] = pprev;
        stack[stackBase + 1] = pcur;
        stack[stackBase + 2] = pnext;
        int after = end + incr;
        while (pnext != after)
        {
            int by = rows[pnext] - rows[pcur];
            if (FeatureHullSign(by) != nsign)
            {
                int ax = cols[pcur] - cols[pprev];
                int ay = rows[pcur] - rows[pprev];
                int bx = cols[pnext] - cols[pcur];
                long convexity = (long)ay * bx - (long)ax * by;
                int convexSign = convexity > 0 ? 1 : convexity < 0 ? -1 : 0;
                if (convexSign == sign2 && (ax != 0 || ay != 0))
                {
                    pprev = pcur;
                    pcur = pnext;
                    pnext += incr;
                    stack[stackBase + stacksize] = pnext;
                    stacksize++;
                }
                else if (pprev == start)
                {
                    pcur = pnext;
                    stack[stackBase + 1] = pcur;
                    pnext += incr;
                    stack[stackBase + 2] = pnext;
                }
                else
                {
                    stack[stackBase + stacksize - 2] = pnext;
                    pcur = pprev;
                    pprev = stack[stackBase + stacksize - 4];
                    stacksize--;
                }
            }
            else
            {
                pnext += incr;
                stack[stackBase + stacksize - 1] = pnext;
            }
        }
        return stacksize - 1;
    }

    static int FeatureOpenCvHull(int[] cols, int[] rows, int[] hullCols, int[] hullRows)
    {
        int count = cols.Length;
        if (count <= 0)
            return 0;
        if (count == 1)
        {
            hullCols[0] = cols[0];
            hullRows[0] = rows[0];
            return 1;
        }
        var order = new int[count];
        for (int i = 0; i < count; i++)
            order[i] = i;
        Array.Sort(order, (left, right) =>
        {
            if (cols[left] != cols[right]) return cols[left].CompareTo(cols[right]);
            if (rows[left] != rows[right]) return rows[left].CompareTo(rows[right]);
            return left.CompareTo(right);
        });
        var sortedC = new int[count];
        var sortedR = new int[count];
        for (int i = 0; i < count; i++)
        {
            sortedC[i] = cols[order[i]];
            sortedR[i] = rows[order[i]];
        }
        int miny = 0, maxy = 0;
        for (int i = 1; i < count; i++)
        {
            if (sortedR[miny] > sortedR[i]) miny = i;
            if (sortedR[maxy] < sortedR[i]) maxy = i;
        }
        var hull = new int[count];
        int nout = 0;
        if (sortedC[0] == sortedC[count - 1] && sortedR[0] == sortedR[count - 1])
        {
            hull[nout++] = 0;
        }
        else
        {
            var stack = new int[count * 4 + 8];
            int tlCount = FeatureSklansky(sortedC, sortedR, 0, maxy, stack, 0, -1, 1);
            int trBase = tlCount;
            int trCount = FeatureSklansky(sortedC, sortedR, count - 1, maxy, stack, trBase, -1, -1);
            int tlBase = trBase;
            int swapCount = tlCount;
            tlCount = trCount;
            trCount = swapCount;
            trBase = 0;
            for (int i = 0; i < tlCount - 1; i++)
                hull[nout++] = stack[tlBase + i];
            for (int i = trCount - 1; i > 0; i--)
                hull[nout++] = stack[trBase + i];
            int stop = trCount > 2 ? stack[trBase + 1] : tlCount > 2 ? stack[tlBase + tlCount - 2] : -1;
            int blCount = FeatureSklansky(sortedC, sortedR, 0, miny, stack, 0, 1, -1);
            int brBase = blCount;
            int brCount = FeatureSklansky(sortedC, sortedR, count - 1, miny, stack, brBase, 1, 1);
            if (stop >= 0)
            {
                int check = blCount > 2 ? stack[1] : blCount + brCount > 2 ? stack[brBase + 2 - blCount] : -1;
                if (check == stop || (check >= 0 && sortedC[check] == sortedC[stop] && sortedR[check] == sortedR[stop]))
                {
                    if (blCount > 2) blCount = 2;
                    if (brCount > 2) brCount = 2;
                }
            }
            for (int i = 0; i < blCount - 1; i++)
                hull[nout++] = stack[i];
            for (int i = brCount - 1; i > 0; i--)
                hull[nout++] = stack[brBase + i];
            for (int i = 0; i < nout; i++)
                hull[i] = order[hull[i]];
            if (nout >= 3)
            {
                int minIdx = 0, maxIdx = 0, lt = 0;
                for (int i = 1; i < nout; i++)
                {
                    int idx = hull[i];
                    lt += hull[i - 1] < idx ? 1 : 0;
                    if (lt > 1 && lt <= i - 2)
                        break;
                    if (idx < hull[minIdx]) minIdx = i;
                    if (idx > hull[maxIdx]) maxIdx = i;
                }
                int mmdist = Math.Abs(maxIdx - minIdx);
                if ((mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt >= nout - 2))
                {
                    bool ascending = (maxIdx + 1) % nout == minIdx;
                    int i0 = ascending ? minIdx : maxIdx;
                    int j = i0;
                    if (i0 > 0)
                    {
                        var scratch = new int[nout];
                        bool ok = true;
                        for (int i = 0; i < nout; i++)
                        {
                            int curr = hull[j];
                            int nextJ = j + 1 < nout ? j + 1 : 0;
                            scratch[i] = curr;
                            if (i < nout - 1 && ascending != (curr < hull[nextJ]))
                            {
                                ok = false;
                                break;
                            }
                            j = nextJ;
                        }
                        if (ok)
                            Array.Copy(scratch, hull, nout);
                    }
                }
            }
        }
        for (int i = 0; i < nout; i++)
        {
            hullCols[i] = cols[hull[i]];
            hullRows[i] = rows[hull[i]];
        }
        return nout;
    }

    static void DiameterRegionManaged(Region region, out double row1, out double column1, out double row2, out double column2, out double diameter)
    {
        row1 = column1 = row2 = column2 = diameter = 0;
        byte[] mask = FeatureMask(region);
        FeatureLargestOuter(mask, region.Width, region.Height, out int[] cols, out int[] rows);
        if (cols.Length == 0)
            return;
        var hullC = new int[cols.Length];
        var hullR = new int[cols.Length];
        int hn = FeatureOpenCvHull(cols, rows, hullC, hullR);
        if (hn <= 0)
            return;
        if (hn == 1)
        {
            row1 = row2 = hullR[0];
            column1 = column2 = hullC[0];
            return;
        }
        double best = -1;
        int firstC = hullC[0], firstR = hullR[0], secondC = hullC[0], secondR = hullR[0];
        for (int index = 0; index < hn; index++)
        {
            for (int other = index + 1; other < hn; other++)
            {
                double dist = Math.Sqrt((hullC[other] - hullC[index]) * (double)(hullC[other] - hullC[index]) + (hullR[other] - hullR[index]) * (double)(hullR[other] - hullR[index]));
                if (dist > best)
                {
                    best = dist;
                    firstC = hullC[index];
                    firstR = hullR[index];
                    secondC = hullC[other];
                    secondR = hullR[other];
                }
            }
        }
        row1 = firstR;
        column1 = firstC;
        row2 = secondR;
        column2 = secondC;
        diameter = best < 0 ? 0 : best;
    }
}
