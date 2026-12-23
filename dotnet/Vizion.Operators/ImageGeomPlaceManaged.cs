namespace Vizion;

public static partial class Operators
{
    static double[] AffineParManaged(double[] matrix)
    {
        double scaleY = Math.Sqrt(matrix[1] * matrix[1] + matrix[4] * matrix[4]);
        if (scaleY < 1e-12)
            throw new ArgumentException("這個矩陣的 y 倍率是 0，不能拆開");
        double cosPhi = matrix[4] / scaleY;
        double sinPhi = -matrix[1] / scaleY;
        double phi = Math.Atan2(sinPhi, cosPhi);
        double scaleX = matrix[0] * cosPhi + matrix[3] * sinPhi;
        if (Math.Abs(scaleX) < 1e-12)
            throw new ArgumentException("這個矩陣的 x 倍率是 0，不能拆開");
        double theta = Math.Atan((matrix[3] * cosPhi - matrix[0] * sinPhi) / scaleX);
        return new[] { TidyHom(scaleX), TidyHom(scaleY), TidyHom(phi), TidyHom(theta), TidyHom(matrix[2]), TidyHom(matrix[5]) };
    }

    static void PolarInvManaged(
        byte[] src, int srcW, int srcH, int channels,
        double row, double column, double angleStart, double angleEnd,
        double radiusStart, double radiusEnd, int width, int height, int interp, byte[] dst)
    {
        double span = angleEnd - angleStart;
        double radial = radiusEnd - radiusStart;
        double[] sampled = new double[channels];
        for (int outRow = 0; outRow < height; outRow++)
        {
            for (int outCol = 0; outCol < width; outCol++)
            {
                double deltaRow = outRow - row;
                double deltaCol = outCol - column;
                double radius = Math.Sqrt(deltaRow * deltaRow + deltaCol * deltaCol);
                double angle = Math.Atan2(deltaRow, deltaCol);
                if (span > 0)
                {
                    if (angle < angleStart - 1e-6)
                        angle += 2.0 * Math.PI;
                }
                else if (angle > angleStart + 1e-6)
                {
                    angle -= 2.0 * Math.PI;
                }
                float mapX = (float)((angle - angleStart) / span * srcW);
                float mapY = (float)((radius - radiusStart) / radial * srcH);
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

    static int WrapIndex(int value, int size)
    {
        int wrapped = value % size;
        return wrapped < 0 ? wrapped + size : wrapped;
    }

    static void ShiftManaged(byte[] src, int width, int height, int channels, int drow, int dcol, byte[] dst)
    {
        for (int row = 0; row < height; row++)
        {
            int sourceRow = WrapIndex(row - drow, height);
            for (int col = 0; col < width; col++)
            {
                int sourceCol = WrapIndex(col - dcol, width);
                int from = (sourceRow * width + sourceCol) * channels;
                int to = (row * width + col) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = src[from + channel];
            }
        }
    }

    static int ReflectIndex(int output, int padBefore, int size)
    {
        int source = output - padBefore;
        if (source < 0)
            return -source;
        if (source >= size)
            return size + size - 2 - source;
        return source;
    }

    static void PadManaged(
        byte[] src, int srcW, int srcH, int channels,
        int top, int left, int bottom, int right, int gray, int mode,
        out byte[] dst, out int width, out int height)
    {
        width = srcW + left + right;
        height = srcH + top + bottom;
        dst = new byte[width * height * channels];
        if (mode == 0)
        {
            for (int i = 0; i < dst.Length; i++)
                dst[i] = (byte)gray;
        }
        for (int row = 0; row < height; row++)
        {
            for (int col = 0; col < width; col++)
            {
                int to = (row * width + col) * channels;
                int sourceRow, sourceCol;
                if (mode == 0)
                {
                    if (row < top || row >= top + srcH || col < left || col >= left + srcW)
                        continue;
                    sourceRow = row - top;
                    sourceCol = col - left;
                }
                else if (mode == 1)
                {
                    sourceRow = ReflectIndex(row, top, srcH);
                    sourceCol = ReflectIndex(col, left, srcW);
                }
                else
                {
                    sourceRow = WrapIndex(row - top, srcH);
                    sourceCol = WrapIndex(col - left, srcW);
                }
                int from = (sourceRow * srcW + sourceCol) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = src[from + channel];
            }
        }
    }

    static void WarpAffineSizeManaged(byte[] src, int srcW, int srcH, int channels, double[] hom, int interp, int width, int height, byte[] dst)
    {
        double[] opencv = { hom[4], hom[3], hom[5], hom[1], hom[0], hom[2] };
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

    static void TileManaged(
        byte[] src, int srcW, int srcH, int channels,
        int offsetRow, int offsetCol, int row1, int column1, int row2, int column2,
        int width, int height, byte[] dst)
    {
        Array.Clear(dst);
        int destRow = offsetRow;
        int destCol = offsetCol;
        int srcRow = 0;
        int srcCol = 0;
        if (destRow < 0)
        {
            srcRow = -destRow;
            destRow = 0;
        }
        if (destCol < 0)
        {
            srcCol = -destCol;
            destCol = 0;
        }
        int copyH = Math.Min(row2 - row1 + 1 - srcRow, height - destRow);
        int copyW = Math.Min(column2 - column1 + 1 - srcCol, width - destCol);
        if (copyH <= 0 || copyW <= 0)
            return;
        for (int row = 0; row < copyH; row++)
        {
            for (int col = 0; col < copyW; col++)
            {
                int from = ((row1 + srcRow + row) * srcW + column1 + srcCol + col) * channels;
                int to = ((destRow + row) * width + destCol + col) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = src[from + channel];
            }
        }
    }

    static void WarpProjSizeManaged(byte[] src, int srcW, int srcH, int channels, double[] hom, int interp, int width, int height, byte[] dst)
    {
        double[] opencv =
        {
            hom[4], hom[3], hom[5],
            hom[1], hom[0], hom[2],
            hom[7], hom[6], hom[8],
        };
        double[] inverse = new double[9];
        if (!XformInvert3(opencv, inverse))
        {
            Array.Clear(dst);
            return;
        }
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

    static double[] VectorAngleManaged(double row1, double column1, double angle1, double row2, double column2, double angle2)
    {
        double delta = angle2 - angle1;
        double cosine = Math.Cos(delta);
        double sine = Math.Sin(delta);
        double tx = row2 - (cosine * row1 - sine * column1);
        double ty = column2 - (sine * row1 + cosine * column1);
        return new[] { TidyHom(cosine), TidyHom(-sine), TidyHom(tx), TidyHom(sine), TidyHom(cosine), TidyHom(ty) };
    }

    static void RotationGba(double rx, double ry, double rz, double[] rotation)
    {
        double cx = Math.Cos(rx), sx = Math.Sin(rx);
        double cy = Math.Cos(ry), sy = Math.Sin(ry);
        double cz = Math.Cos(rz), sz = Math.Sin(rz);
        double[] rxm = { 1, 0, 0, 0, cx, -sx, 0, sx, cx };
        double[] rym = { cy, 0, sy, 0, 1, 0, -sy, 0, cy };
        double[] rzm = { cz, -sz, 0, sz, cz, 0, 0, 0, 1 };
        double[] mid = new double[9];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                double acc = 0;
                for (int k = 0; k < 3; k++)
                    acc += rxm[row * 3 + k] * rym[k * 3 + col];
                mid[row * 3 + col] = acc;
            }
        }
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                double acc = 0;
                for (int k = 0; k < 3; k++)
                    acc += mid[row * 3 + k] * rzm[k * 3 + col];
                rotation[row * 3 + col] = acc;
            }
        }
    }

    static void AnglesGba(double[] rotation, out double rx, out double ry, out double rz)
    {
        double sine = rotation[2];
        if (sine > 1)
            sine = 1;
        if (sine < -1)
            sine = -1;
        ry = Math.Asin(sine);
        double cosine = Math.Cos(ry);
        if (Math.Abs(cosine) > 1e-8)
        {
            rx = Math.Atan2(-rotation[5], rotation[8]);
            rz = Math.Atan2(-rotation[1], rotation[0]);
        }
        else
        {
            rx = 0;
            rz = Math.Atan2(rotation[3], rotation[4]);
        }
    }

    static void PoseMul3(double[] matrix, double[] vector, double[] output)
    {
        output[0] = matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2];
        output[1] = matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2];
        output[2] = matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2];
    }

    static void Transpose3(double[] matrix, double[] output)
    {
        output[0] = matrix[0];
        output[1] = matrix[3];
        output[2] = matrix[6];
        output[3] = matrix[1];
        output[4] = matrix[4];
        output[5] = matrix[7];
        output[6] = matrix[2];
        output[7] = matrix[5];
        output[8] = matrix[8];
    }

    static double[] CreatePoseManaged(double tx, double ty, double tz, double rx, double ry, double rz, int order, int view)
    {
        double[] rotation = new double[9];
        double[] transposed = new double[9];
        double[] translation = { tx, ty, tz };
        double[] moved = new double[3];
        RotationGba(rx, ry, rz, rotation);
        if (order == 1)
        {
            PoseMul3(rotation, translation, moved);
            translation[0] = -moved[0];
            translation[1] = -moved[1];
            translation[2] = -moved[2];
        }
        if (view == 1)
        {
            Transpose3(rotation, transposed);
            PoseMul3(transposed, translation, moved);
            translation[0] = -moved[0];
            translation[1] = -moved[1];
            translation[2] = -moved[2];
            Array.Copy(transposed, rotation, 9);
            AnglesGba(rotation, out rx, out ry, out rz);
        }
        return new[] { TidyHom(translation[0]), TidyHom(translation[1]), TidyHom(translation[2]), TidyHom(rx), TidyHom(ry), TidyHom(rz), 0 };
    }

    static double[] ConvertPoseManaged(double[] pose, int order, int view)
    {
        double[] rotation = new double[9];
        double[] linear = new double[9];
        double[] transposed = new double[9];
        double[] translation = { pose[0], pose[1], pose[2] };
        double[] moved = new double[3];
        RotationGba(pose[3], pose[4], pose[5], rotation);
        Array.Copy(rotation, linear, 9);
        if (view == 1)
        {
            Transpose3(linear, transposed);
            Array.Copy(transposed, linear, 9);
            PoseMul3(linear, translation, moved);
            translation[0] = -moved[0];
            translation[1] = -moved[1];
            translation[2] = -moved[2];
        }
        AnglesGba(linear, out double rx, out double ry, out double rz);
        int code = view == 1 && order == 0 ? 2 : 0;
        if (order == 1)
        {
            Transpose3(linear, transposed);
            PoseMul3(transposed, translation, moved);
            translation[0] = -moved[0];
            translation[1] = -moved[1];
            translation[2] = -moved[2];
            code = 1;
        }
        return new[] { TidyHom(translation[0]), TidyHom(translation[1]), TidyHom(translation[2]), TidyHom(rx), TidyHom(ry), TidyHom(rz), code };
    }
}
