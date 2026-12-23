namespace Vizion;

public static partial class Operators
{
    static double[] AxisAngleToQuatManaged(double axisX, double axisY, double axisZ, double angle)
    {
        double length = Math.Sqrt(axisX * axisX + axisY * axisY + axisZ * axisZ);
        if (length < 1e-12)
            throw new ArgumentException("旋轉軸長度是 0");
        axisX /= length;
        axisY /= length;
        axisZ /= length;
        double half = angle * 0.5;
        double scale = Math.Sin(half);
        return QuatStore(new[] { axisX * scale, axisY * scale, axisZ * scale, Math.Cos(half) });
    }

    static double[] QuatComposeManaged(double[] left, double[] right)
    {
        return QuatStore(QuatMul(QuatUnit(left), QuatUnit(right)));
    }

    static double[] QuatConjugateManaged(double[] quaternion)
    {
        return QuatStore(new[] { -quaternion[0], -quaternion[1], -quaternion[2], quaternion[3] });
    }

    static double[] QuatNormalizeManaged(double[] quaternion)
    {
        return QuatStore(quaternion);
    }

    static double[] QuatInvertManaged(double[] quaternion)
    {
        double length2 = quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1]
            + quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3];
        if (length2 < 1e-12)
            throw new ArgumentException("四元數長度是 0");
        return QuatStore(new[]
        {
            -quaternion[0] / length2,
            -quaternion[1] / length2,
            -quaternion[2] / length2,
            quaternion[3] / length2,
        });
    }

    static double[] QuatToHomMat3dManaged(double[] quaternion)
    {
        double[] rotation = QuatToRotation(QuatUnit(quaternion));
        var matrix = new double[12];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
                matrix[row * 4 + col] = rotation[row * 3 + col];
        }
        return HomMat3dTidy(matrix);
    }

    static double[] PoseToQuatManaged(double[] pose)
    {
        double[] matrix = PoseMatrixManaged(pose);
        double[] rotation =
        {
            matrix[0], matrix[1], matrix[2],
            matrix[4], matrix[5], matrix[6],
            matrix[8], matrix[9], matrix[10],
        };
        return QuatStore(RotationToQuat(rotation));
    }

    static double[] QuatToPoseManaged(double[] quaternion)
    {
        double[] rotation = QuatToRotation(QuatUnit(quaternion));
        AnglesGba(rotation, out double rx, out double ry, out double rz);
        return new[] { 0.0, 0.0, 0.0, TidyHom(rx), TidyHom(ry), TidyHom(rz), 0.0 };
    }

    static double[] QuatUnit(double[] quaternion)
    {
        double length = Math.Sqrt(
            quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1]
            + quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]);
        if (length < 1e-12)
            throw new ArgumentException("四元數長度是 0");
        return new[]
        {
            quaternion[0] / length,
            quaternion[1] / length,
            quaternion[2] / length,
            quaternion[3] / length,
        };
    }

    static double[] QuatStore(double[] quaternion)
    {
        double[] unit = QuatUnit(quaternion);
        return new[] { TidyHom(unit[0]), TidyHom(unit[1]), TidyHom(unit[2]), TidyHom(unit[3]) };
    }

    static double[] QuatMul(double[] left, double[] right)
    {
        double lx = left[0], ly = left[1], lz = left[2], lw = left[3];
        double rx = right[0], ry = right[1], rz = right[2], rw = right[3];
        return new[]
        {
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        };
    }

    static double[] QuatToRotation(double[] quaternion)
    {
        double x = quaternion[0], y = quaternion[1], z = quaternion[2], w = quaternion[3];
        return new[]
        {
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        };
    }

    static double[] RotationToQuat(double[] rotation)
    {
        double trace = rotation[0] + rotation[4] + rotation[8];
        double scale, x, y, z, w;
        if (trace > 0)
        {
            scale = Math.Sqrt(trace + 1) * 2;
            w = 0.25 * scale;
            x = (rotation[7] - rotation[5]) / scale;
            y = (rotation[2] - rotation[6]) / scale;
            z = (rotation[3] - rotation[1]) / scale;
        }
        else if (rotation[0] > rotation[4] && rotation[0] > rotation[8])
        {
            scale = Math.Sqrt(1 + rotation[0] - rotation[4] - rotation[8]) * 2;
            w = (rotation[7] - rotation[5]) / scale;
            x = 0.25 * scale;
            y = (rotation[1] + rotation[3]) / scale;
            z = (rotation[2] + rotation[6]) / scale;
        }
        else if (rotation[4] > rotation[8])
        {
            scale = Math.Sqrt(1 + rotation[4] - rotation[0] - rotation[8]) * 2;
            w = (rotation[2] - rotation[6]) / scale;
            x = (rotation[1] + rotation[3]) / scale;
            y = 0.25 * scale;
            z = (rotation[5] + rotation[7]) / scale;
        }
        else
        {
            scale = Math.Sqrt(1 + rotation[8] - rotation[0] - rotation[4]) * 2;
            w = (rotation[3] - rotation[1]) / scale;
            x = (rotation[2] + rotation[6]) / scale;
            y = (rotation[5] + rotation[7]) / scale;
            z = 0.25 * scale;
        }
        return QuatUnit(new[] { x, y, z, w });
    }
}
