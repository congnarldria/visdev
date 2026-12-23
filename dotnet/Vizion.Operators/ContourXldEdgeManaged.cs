namespace Vizion;

public static partial class Operators
{
    static double Hypot2(double x, double y) => Math.Sqrt(x * x + y * y);

    static ContourLineFacts RidgeStatsManaged(byte[] gray, byte[]? domain, int width, int height, double sigma, double minimum, int kind)
    {
        RidgeFields(gray, domain, width, height, sigma, kind, out float[] strength, out float[] nx, out float[] ny, out float[] shift, out byte[] center);
        var mask = new byte[center.Length];
        for (int i = 0; i < center.Length; i++)
            mask[i] = center[i] != 0 && strength[i] >= (float)minimum ? (byte)255 : (byte)0;
        return LineFacts(LinkRidge(mask, shift, nx, ny, width, height));
    }

    static ContourLineFacts LineFacts(EdgePoint[][] polylines)
    {
        if (polylines.Length == 0)
            return new ContourLineFacts(0, 0, 0, 0, 0);
        int best = -1;
        double bestLength = 0;
        double bestRow = 0;
        double bestCol = 0;
        double bestPhi = 0;
        for (int chain = 0; chain < polylines.Length; chain++)
        {
            EdgePoint[] polyline = polylines[chain];
            if (polyline.Length < 1)
                continue;
            double length = 0;
            for (int i = 0; i + 1 < polyline.Length; i++)
            {
                double dc = polyline[i + 1].Column - polyline[i].Column;
                double dr = polyline[i + 1].Row - polyline[i].Row;
                length += Hypot2(dc, dr);
            }
            double sumRow = 0;
            double sumCol = 0;
            for (int i = 0; i < polyline.Length; i++)
            {
                sumRow += polyline[i].Row;
                sumCol += polyline[i].Column;
            }
            double meanRow = sumRow / polyline.Length;
            double meanCol = sumCol / polyline.Length;
            double phi = Math.Atan2(polyline[^1].Row - polyline[0].Row, polyline[^1].Column - polyline[0].Column);
            if (phi <= -Math.PI / 2)
                phi += Math.PI;
            else if (phi > Math.PI / 2)
                phi -= Math.PI;
            if (best < 0 || length > bestLength || (length == bestLength && (meanRow < bestRow || (meanRow == bestRow && meanCol < bestCol))))
            {
                best = chain;
                bestLength = length;
                bestRow = meanRow;
                bestCol = meanCol;
                bestPhi = phi;
            }
        }
        if (best < 0)
            return new ContourLineFacts(0, 0, 0, 0, 0);
        return new ContourLineFacts(polylines.Length, bestLength, bestPhi, bestRow, bestCol);
    }

    static void EdgeFields(byte[] gray, byte[]? domain, int width, int height, double sigma, out float[] magnitude, out float[] nx, out float[] ny, out float[] shift, out byte[] center)
    {
        int count = width * height;
        RidgeKernels(sigma, out float[] smooth, out float[] first, out _, out int radius);
        var image = new float[count];
        for (int i = 0; i < count; i++)
            image[i] = gray[i];
        var dx = new float[count];
        var dy = new float[count];
        RidgeSep(image, dx, width, height, first, smooth, radius);
        RidgeSep(image, dy, width, height, smooth, first, radius);
        magnitude = new float[count];
        nx = new float[count];
        ny = new float[count];
        shift = new float[count];
        center = new byte[count];
        for (int i = 0; i < count; i++)
        {
            float mag = MathF.Sqrt(dx[i] * dx[i] + dy[i] * dy[i]);
            float scale = mag > 1e-6f ? mag : 1e-6f;
            magnitude[i] = mag;
            nx[i] = dx[i] / scale;
            ny[i] = dy[i] / scale;
        }
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                float ahead = RidgeSample(magnitude, width, height, col + nx[at], row + ny[at]);
                float behind = RidgeSample(magnitude, width, height, col - nx[at], row - ny[at]);
                float denom = behind + ahead - 2f * magnitude[at];
                float moved = MathF.Abs(denom) > 1e-6f ? 0.5f * (behind - ahead) / denom : 9f;
                bool on = magnitude[at] >= ahead && magnitude[at] >= behind && magnitude[at] > 0f && moved > -0.5f && moved <= 0.5f;
                shift[at] = moved;
                if (domain != null && domain[at] == 0)
                    on = false;
                center[at] = on ? (byte)255 : (byte)0;
            }
        }
    }

    static void EdgeResponseManaged(byte[] gray, byte[]? domain, int width, int height, double alpha, byte[] output)
    {
        EdgeFields(gray, domain, width, height, alpha, out float[] magnitude, out _, out _, out _, out byte[] center);
        for (int i = 0; i < center.Length; i++)
        {
            if (center[i] == 0)
            {
                output[i] = 0;
                continue;
            }
            int value = MoreBankers(magnitude[i]);
            if (value < 0) value = 0;
            if (value > 255) value = 255;
            output[i] = (byte)value;
        }
    }

    static Region[] EdgeRegionManaged(byte[] gray, byte[]? domain, int width, int height, double alpha, double minimum)
    {
        EdgeFields(gray, domain, width, height, alpha, out float[] magnitude, out _, out _, out _, out byte[] center);
        var mask = new byte[center.Length];
        for (int i = 0; i < center.Length; i++)
            mask[i] = center[i] != 0 && magnitude[i] >= (float)minimum ? (byte)255 : (byte)0;
        var labels = new int[mask.Length];
        int count = CclBolelli8(mask, width, height, labels) - 1;
        var regions = new Region[count];
        for (int label = 1; label <= count; label++)
        {
            var piece = new byte[mask.Length];
            for (int i = 0; i < labels.Length; i++)
                piece[i] = labels[i] == label ? (byte)255 : (byte)0;
            regions[label - 1] = RegionFromMaskPublic(width, height, piece);
        }
        return regions;
    }

    static ContourLineFacts EdgeStatsManaged(byte[] gray, byte[]? domain, int width, int height, double alpha, double minimum)
    {
        EdgeFields(gray, domain, width, height, alpha, out float[] magnitude, out float[] nx, out float[] ny, out float[] shift, out byte[] center);
        var mask = new byte[center.Length];
        for (int i = 0; i < center.Length; i++)
            mask[i] = center[i] != 0 && magnitude[i] >= (float)minimum ? (byte)255 : (byte)0;
        return LineFacts(LinkRidge(mask, shift, nx, ny, width, height));
    }

    static void ZernikeMasks(int size, out double[] real11, out double[] imag11, out double[] moment20)
    {
        double radius = size / 2.0;
        const int samples = 5;
        double subArea = (1.0 / radius) * (1.0 / radius) / (samples * samples);
        double center = (size - 1) / 2.0;
        real11 = new double[size * size];
        imag11 = new double[size * size];
        moment20 = new double[size * size];
        for (int row = 0; row < size; row++)
        {
            for (int col = 0; col < size; col++)
            {
                double totalX = 0;
                double totalY = 0;
                double totalR = 0;
                for (int sy = 0; sy < samples; sy++)
                {
                    for (int sx = 0; sx < samples; sx++)
                    {
                        double yy = row + (sy + 0.5) / samples - center;
                        double xx = col + (sx + 0.5) / samples - center;
                        double x = xx / radius;
                        double y = -yy / radius;
                        if (x * x + y * y > 1.0)
                            continue;
                        totalX += x;
                        totalY += y;
                        totalR += 2.0 * (x * x + y * y) - 1.0;
                    }
                }
                real11[row * size + col] = totalX * subArea;
                imag11[row * size + col] = (-totalY) * subArea;
                moment20[row * size + col] = totalR * subArea;
            }
        }
    }

    static void ZernikeFilter(double[] gray, int width, int height, double[] kernel, int size, double[] output)
    {
        int anchor = size / 2;
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                double sum = 0;
                for (int ky = 0; ky < size; ky++)
                {
                    int sy = MoreReplicate(row + ky - anchor, height);
                    for (int kx = 0; kx < size; kx++)
                    {
                        int sx = MoreReplicate(col + kx - anchor, width);
                        sum += gray[sy * width + sx] * kernel[ky * size + kx];
                    }
                }
                output[row * width + col] = sum;
            }
        }
    }

    static ZernikeEdges EdgesZernikeManaged(byte[] grayBytes, int width, int height, int size, double minAmp)
    {
        int count = width * height;
        var gray = new double[count];
        for (int i = 0; i < count; i++)
            gray[i] = grayBytes[i];
        ZernikeMasks(size, out double[] real11, out double[] imag11, out double[] moment20);
        var momentReal = new double[count];
        var momentImag = new double[count];
        var momentR = new double[count];
        ZernikeFilter(gray, width, height, real11, size, momentReal);
        ZernikeFilter(gray, width, height, imag11, size, momentImag);
        ZernikeFilter(gray, width, height, moment20, size, momentR);
        var strength = new double[count];
        var distance = new double[count];
        var step = new double[count];
        var angle = new double[count];
        double limit = 1.0 / Math.Sqrt(2.0);
        double radius = size / 2.0;
        int margin = size / 2;
        for (int i = 0; i < count; i++)
        {
            strength[i] = Hypot2(momentReal[i], momentImag[i]);
            angle[i] = Math.Atan2(momentImag[i], momentReal[i]);
            if (strength[i] > 1e-8)
                distance[i] = momentR[i] / strength[i];
            if (strength[i] > 1e-8 && Math.Abs(distance[i]) < limit)
            {
                double heightTerm = Math.Pow(Math.Max(1.0 - distance[i] * distance[i], 1e-8), 1.5);
                step[i] = 3.0 * strength[i] / (2.0 * heightTerm);
            }
        }
        var keep = new byte[count];
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int at = row * width + col;
                if (!(strength[at] > 1e-8 && Math.Abs(distance[at]) < limit))
                    continue;
                if (row < margin || col < margin || row >= height - margin || col >= width - margin)
                    continue;
                if (step[at] < minAmp)
                    continue;
                int stepRow = MoreBankers(Math.Sin(angle[at]));
                int stepCol = MoreBankers(Math.Cos(angle[at]));
                if (stepRow == 0 && stepCol == 0)
                    continue;
                int aheadRow = row + stepRow;
                int aheadCol = col + stepCol;
                int backRow = row - stepRow;
                int backCol = col - stepCol;
                double ahead = aheadRow >= 0 && aheadCol >= 0 && aheadRow < height && aheadCol < width ? strength[aheadRow * width + aheadCol] : 0.0;
                double back = backRow >= 0 && backCol >= 0 && backRow < height && backCol < width ? strength[backRow * width + backCol] : 0.0;
                if (strength[at] >= ahead && strength[at] > back)
                    keep[at] = 255;
            }
        }
        var labels = new int[keep.Length];
        int objects = CclBolelli8(keep, width, height, labels) - 1;
        var contours = new List<EdgePoint[]>();
        var outRows = new List<double>();
        var outCols = new List<double>();
        for (int label = 1; label <= objects; label++)
        {
            var subCol = new List<double>();
            var subRow = new List<double>();
            var phis = new List<double>();
            double tangentCol = 0;
            double tangentRow = 0;
            for (int i = 0; i < count; i++)
            {
                if (labels[i] != label)
                    continue;
                int row = i / width;
                int col = i - row * width;
                double moved = distance[i] * radius;
                double phi = angle[i];
                subCol.Add(col + moved * Math.Cos(phi));
                subRow.Add(row + moved * Math.Sin(phi));
                phis.Add(phi);
                tangentCol += -Math.Sin(phi);
                tangentRow += Math.Cos(phi);
            }
            int n = subCol.Count;
            if (n < 1)
                continue;
            tangentCol /= n;
            tangentRow /= n;
            var order = Enumerable.Range(0, n).ToArray();
            Array.Sort(order, (a, b) =>
            {
                double ka = subCol[a] * tangentCol + subRow[a] * tangentRow;
                double kb = subCol[b] * tangentCol + subRow[b] * tangentRow;
                int cmp = ka.CompareTo(kb);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var contour = new EdgePoint[n];
            for (int k = 0; k < n; k++)
            {
                int index = order[k];
                contour[k] = new EdgePoint(subRow[index], subCol[index]);
                outRows.Add(subRow[index]);
                outCols.Add(subCol[index]);
            }
            contours.Add(contour);
        }
        return new ZernikeEdges(contours.ToArray(), outRows.ToArray(), outCols.ToArray());
    }

    static ContourRectangle2[] Rectangle2XldManaged(double[] cols, double[] rows, int[] lengths)
    {
        var boxes = new ContourRectangle2[lengths.Length];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            int n = lengths[chain];
            var pieceC = new double[n];
            var pieceR = new double[n];
            Array.Copy(cols, at, pieceC, 0, n);
            Array.Copy(rows, at, pieceR, 0, n);
            MinAreaRect(pieceC, pieceR, out double cx, out double cy, out double width, out double height, out double angle);
            if (width < height)
            {
                double tmp = width;
                width = height;
                height = tmp;
                angle += 90.0;
            }
            while (angle >= 90.0)
                angle -= 180.0;
            while (angle < -90.0)
                angle += 180.0;
            boxes[chain] = new ContourRectangle2(cy, cx, angle * Math.PI / 180.0, width / 2.0, height / 2.0);
            at += n;
        }
        return boxes;
    }

    static double WrapAxisPhi(double phi)
    {
        if (phi > Math.PI / 2)
            phi -= Math.PI;
        else if (phi <= -Math.PI / 2)
            phi += Math.PI;
        return phi;
    }

    static bool PrincipalAxis(double[] cols, double[] rows, double[]? weights, int offset, int n, out double centerC, out double centerR, out double dirC, out double dirR)
    {
        centerC = 0;
        centerR = 0;
        dirC = 1;
        dirR = 0;
        double wsum = 0;
        double sumC = 0;
        double sumR = 0;
        for (int i = 0; i < n; i++)
        {
            double w = weights == null ? 1.0 : weights[i];
            wsum += w;
            sumC += w * cols[offset + i];
            sumR += w * rows[offset + i];
        }
        if (wsum < 1e-8)
            return false;
        centerC = sumC / wsum;
        centerR = sumR / wsum;
        double sxx = 0;
        double sxy = 0;
        double syy = 0;
        double maxAbs = 0;
        for (int i = 0; i < n; i++)
        {
            double w = weights == null ? 1.0 : weights[i];
            double scale = Math.Sqrt(w);
            double dc = (cols[offset + i] - centerC) * scale;
            double dr = (rows[offset + i] - centerR) * scale;
            maxAbs = Math.Max(maxAbs, Math.Max(Math.Abs(dc), Math.Abs(dr)));
            sxx += dc * dc;
            sxy += dc * dr;
            syy += dr * dr;
        }
        if (maxAbs < 1e-9)
            return false;
        double trace = sxx + syy;
        double det = sxx * syy - sxy * sxy;
        double disc = Math.Sqrt(Math.Max(trace * trace * 0.25 - det, 0.0));
        double lambda = trace * 0.5 + disc;
        double vx;
        double vy;
        if (Math.Abs(sxy) > 1e-15)
        {
            vx = lambda - syy;
            vy = sxy;
        }
        else if (sxx >= syy)
        {
            vx = 1;
            vy = 0;
        }
        else
        {
            vx = 0;
            vy = 1;
        }
        double norm = Hypot2(vx, vy);
        if (norm < 1e-15)
        {
            vx = 1;
            vy = 0;
            norm = 1;
        }
        dirC = vx / norm;
        dirR = vy / norm;
        return true;
    }

    static double MedianCopy(double[] values, int n)
    {
        var copy = new double[n];
        Array.Copy(values, copy, n);
        Array.Sort(copy);
        if ((n & 1) != 0)
            return copy[n / 2];
        return 0.5 * (copy[n / 2 - 1] + copy[n / 2]);
    }

    static void SegmentOf(double[] cols, double[] rows, int offset, int n, double centerC, double centerR, double dirC, double dirR, bool[]? keep, out EdgePoint start, out EdgePoint end)
    {
        int kept = 0;
        if (keep != null)
        {
            for (int i = 0; i < n; i++)
            {
                if (keep[i])
                    kept++;
            }
        }
        double minOff = 0;
        double maxOff = 0;
        bool first = true;
        for (int i = 0; i < n; i++)
        {
            if (keep != null && kept >= 2 && !keep[i])
                continue;
            double offsetValue = (cols[offset + i] - centerC) * dirC + (rows[offset + i] - centerR) * dirR;
            if (first || offsetValue < minOff)
                minOff = offsetValue;
            if (first || offsetValue > maxOff)
                maxOff = offsetValue;
            first = false;
        }
        start = new EdgePoint(centerR + dirR * minOff, centerC + dirC * minOff);
        end = new EdgePoint(centerR + dirR * maxOff, centerC + dirC * maxOff);
    }

    static EdgePoint[] LineThrough(double[] cols, double[] rows, int offset, int n, int mode, int iterations)
    {
        if (n < 2)
            throw new ArgumentException("點太少，不能擬合直線");
        var workC = new double[n];
        var workR = new double[n];
        Array.Copy(cols, offset, workC, 0, n);
        Array.Copy(rows, offset, workR, 0, n);
        int current = n;
        if (mode == 2)
        {
            int passes = iterations > 0 ? iterations : 4;
            var weights = new double[current];
            Array.Fill(weights, 1.0);
            if (!PrincipalAxis(workC, workR, weights, 0, current, out double centerC, out double centerR, out double dirC, out double dirR))
                throw new ArgumentException("點太少，不能擬合直線");
            for (int step = 0; step < passes; step++)
            {
                var distance = new double[current];
                double maxD = 0;
                for (int i = 0; i < current; i++)
                {
                    distance[i] = Math.Abs((workC[i] - centerC) * (-dirR) + (workR[i] - centerR) * dirC);
                    if (distance[i] > maxD)
                        maxD = distance[i];
                }
                if (maxD < 1e-8)
                    break;
                double med = MedianCopy(distance, current);
                var absDev = new double[current];
                for (int i = 0; i < current; i++)
                    absDev[i] = Math.Abs(distance[i] - med);
                double deviation = MedianCopy(absDev, current);
                double sigma = deviation > 0.05 ? 1.4826 * deviation : 1.0;
                for (int i = 0; i < current; i++)
                    weights[i] = Math.Exp(-0.5 * (distance[i] / sigma) * (distance[i] / sigma));
                if (!PrincipalAxis(workC, workR, weights, 0, current, out centerC, out centerR, out dirC, out dirR))
                    throw new ArgumentException("點太少，不能擬合直線");
            }
            var keep = new bool[current];
            for (int i = 0; i < current; i++)
                keep[i] = weights[i] > 0.05;
            SegmentOf(workC, workR, 0, current, centerC, centerR, dirC, dirR, keep, out EdgePoint start, out EdgePoint end);
            return new[] { start, end };
        }
        int rounds = mode == 1 ? iterations : 0;
        for (int step = 0; step < rounds + 1; step++)
        {
            if (current < 2)
                throw new ArgumentException("點太少，不能擬合直線");
            if (!PrincipalAxis(workC, workR, null, 0, current, out double centerC, out double centerR, out double dirC, out double dirR))
                throw new ArgumentException("點太少，不能擬合直線");
            var distance = new double[current];
            for (int i = 0; i < current; i++)
                distance[i] = Math.Abs((workC[i] - centerC) * dirR - (workR[i] - centerR) * dirC);
            if (mode == 1 && step < rounds && current > 4)
            {
                double limit = Math.Max(MedianCopy(distance, current) * 2.0, 0.5);
                int kept = 0;
                var nextC = new double[current];
                var nextR = new double[current];
                for (int i = 0; i < current; i++)
                {
                    if (distance[i] <= limit)
                    {
                        nextC[kept] = workC[i];
                        nextR[kept] = workR[i];
                        kept++;
                    }
                }
                if (kept >= 2 && kept < current)
                {
                    workC = nextC;
                    workR = nextR;
                    current = kept;
                    continue;
                }
            }
            SegmentOf(workC, workR, 0, current, centerC, centerR, dirC, dirR, null, out EdgePoint start, out EdgePoint end);
            return new[] { start, end };
        }
        throw new ArgumentException("點太少，不能擬合直線");
    }

    static EdgePoint[][] RegressContoursManaged(double[] cols, double[] rows, int[] lengths, int mode, int iterations)
    {
        var pieces = new EdgePoint[lengths.Length][];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            pieces[chain] = LineThrough(cols, rows, at, lengths[chain], mode, iterations);
            at += lengths[chain];
        }
        return pieces;
    }

    static double[] OrientationXldManaged(double[] cols, double[] rows, int[] lengths)
    {
        var phis = new double[lengths.Length];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            if (lengths[chain] < 1 || !PrincipalAxis(cols, rows, null, at, lengths[chain], out _, out _, out double dirC, out double dirR))
                throw new ArgumentException("點都重疊，沒有方向");
            phis[chain] = WrapAxisPhi(Math.Atan2(dirR, dirC));
            at += lengths[chain];
        }
        return phis;
    }

    static ContourEllipseAxis[] EllipticAxisXldManaged(double[] cols, double[] rows, int[] lengths)
    {
        var axes = new ContourEllipseAxis[lengths.Length];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            int n = lengths[chain];
            if (n < 2)
                throw new ArgumentException("點太少，不能估計橢圓");
            double meanC = 0;
            double meanR = 0;
            for (int i = 0; i < n; i++)
            {
                meanC += cols[at + i];
                meanR += rows[at + i];
            }
            meanC /= n;
            meanR /= n;
            double maxAbs = 0;
            double sxx = 0;
            double sxy = 0;
            double syy = 0;
            for (int i = 0; i < n; i++)
            {
                double dc = cols[at + i] - meanC;
                double dr = rows[at + i] - meanR;
                maxAbs = Math.Max(maxAbs, Math.Max(Math.Abs(dc), Math.Abs(dr)));
                sxx += dc * dc;
                sxy += dc * dr;
                syy += dr * dr;
            }
            if (maxAbs < 1e-9)
                throw new ArgumentException("點太少，不能估計橢圓");
            sxx /= n;
            sxy /= n;
            syy /= n;
            double trace = sxx + syy;
            double det = sxx * syy - sxy * sxy;
            double disc = Math.Sqrt(Math.Max(trace * trace * 0.25 - det, 0.0));
            double larger = trace * 0.5 + disc;
            double smaller = trace * 0.5 - disc;
            double vx;
            double vy;
            if (Math.Abs(sxy) > 1e-15)
            {
                vx = larger - syy;
                vy = sxy;
            }
            else if (sxx >= syy)
            {
                vx = 1;
                vy = 0;
            }
            else
            {
                vx = 0;
                vy = 1;
            }
            double norm = Hypot2(vx, vy);
            if (norm < 1e-15)
            {
                vx = 1;
                vy = 0;
                norm = 1;
            }
            axes[chain] = new ContourEllipseAxis(2.0 * Math.Sqrt(Math.Max(larger, 0.0)), 2.0 * Math.Sqrt(Math.Max(smaller, 0.0)), WrapAxisPhi(Math.Atan2(vy / norm, vx / norm)));
            at += n;
        }
        return axes;
    }

    static void EmitRounded(List<EdgePoint> points, double column, double row)
    {
        if (points.Count > 0)
        {
            double dc = column - points[^1].Column;
            double dr = row - points[^1].Row;
            if (Hypot2(dc, dr) <= 1e-6)
                return;
        }
        points.Add(new EdgePoint(row, column));
    }

    static EdgePoint[]? FilletManaged(EdgePoint previous, EdgePoint current, EdgePoint following, double radius)
    {
        double backC = previous.Column - current.Column;
        double backR = previous.Row - current.Row;
        double fwdC = following.Column - current.Column;
        double fwdR = following.Row - current.Row;
        double lengthBack = Hypot2(backC, backR);
        double lengthFwd = Hypot2(fwdC, fwdR);
        if (lengthBack < 1e-6 || lengthFwd < 1e-6)
            return null;
        double unitBc = backC / lengthBack;
        double unitBr = backR / lengthBack;
        double unitFc = fwdC / lengthFwd;
        double unitFr = fwdR / lengthFwd;
        double cosine = unitBc * unitFc + unitBr * unitFr;
        if (cosine > 1) cosine = 1;
        if (cosine < -1) cosine = -1;
        double angle = Math.Acos(cosine);
        if (angle < 1e-3 || Math.Abs(Math.PI - angle) < 1e-3)
            return null;
        double half = angle / 2.0;
        double inset = radius / Math.Tan(half);
        inset = Math.Min(inset, Math.Min(lengthBack * 0.5, lengthFwd * 0.5));
        if (inset < 1e-6)
            return null;
        double used = inset * Math.Tan(half);
        double bisC = unitBc + unitFc;
        double bisR = unitBr + unitFr;
        double bisN = Hypot2(bisC, bisR);
        double centerC = current.Column + bisC / bisN * (used / Math.Sin(half));
        double centerR = current.Row + bisR / bisN * (used / Math.Sin(half));
        double startC = current.Column + unitBc * inset;
        double startR = current.Row + unitBr * inset;
        double stopC = current.Column + unitFc * inset;
        double stopR = current.Row + unitFr * inset;
        double angleStart = Math.Atan2(startR - centerR, startC - centerC);
        double angleStop = Math.Atan2(stopR - centerR, stopC - centerC);
        double turn = angleStop - angleStart + Math.PI;
        double period = 2.0 * Math.PI;
        turn -= Math.Floor(turn / period) * period;
        double sweep = turn - Math.PI;
        int steps = (int)Math.Ceiling(Math.Abs(sweep) * used);
        if (steps < 2)
            steps = 2;
        var arc = new EdgePoint[steps + 1];
        for (int step = 0; step <= steps; step++)
        {
            double theta = angleStart + sweep * step / steps;
            arc[step] = new EdgePoint(centerR + used * Math.Sin(theta), centerC + used * Math.Cos(theta));
        }
        return arc;
    }

    static EdgePoint[] RoundedPolygonManaged(double[] rows, double[] cols, double radius, double sampling)
    {
        int count = rows.Length;
        double close = Hypot2(cols[0] - cols[count - 1], rows[0] - rows[count - 1]);
        bool closed = close < 1e-6;
        int core = closed && count > 2 ? count - 1 : count;
        if (radius == 0 || core < 3)
        {
            var same = new EdgePoint[count];
            for (int i = 0; i < count; i++)
                same[i] = new EdgePoint(rows[i], cols[i]);
            return same;
        }
        var rounded = new List<EdgePoint>();
        int gap = MoreBankers(sampling);
        if (gap < 1)
            gap = 1;
        if (!closed)
            EmitRounded(rounded, cols[0], rows[0]);
        int cornerCount = closed ? core : core - 2;
        for (int index = 0; index < cornerCount; index++)
        {
            int vertex = closed ? index : index + 1;
            int prev = (vertex - 1 + core) % core;
            int next = (vertex + 1) % core;
            EdgePoint[]? arc = FilletManaged(new EdgePoint(rows[prev], cols[prev]), new EdgePoint(rows[vertex], cols[vertex]), new EdgePoint(rows[next], cols[next]), radius);
            if (arc == null)
                EmitRounded(rounded, cols[vertex], rows[vertex]);
            else
            {
                for (int k = 0; k < arc.Length; k += gap)
                    EmitRounded(rounded, arc[k].Column, arc[k].Row);
                EmitRounded(rounded, arc[^1].Column, arc[^1].Row);
            }
        }
        if (!closed)
            EmitRounded(rounded, cols[core - 1], rows[core - 1]);
        else if (rounded.Count > 0)
            EmitRounded(rounded, rounded[0].Column, rounded[0].Row);
        return rounded.ToArray();
    }
}
