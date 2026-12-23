namespace Vizion;

public static partial class Operators
{
    static double[] PoseToHomManaged(double[] pose)
    {
        double[] matrix = PoseMatrixManaged(pose);
        return HomMat3dTidy(matrix);
    }

    static double[] HomMat3dToPoseManaged(double[] matrix)
    {
        if (!RotationIsRigid(matrix))
            throw new ArgumentException("這個矩陣不是剛性變換，不能轉成姿態");
        return PoseStorePoint(matrix);
    }

    static double[] PoseInvertManaged(double[] pose)
    {
        double[] matrix = PoseMatrixManaged(pose);
        return PoseStorePoint(HomMat3dInvertManaged(matrix));
    }

    static double[] PoseComposeManaged(double[] left, double[] right)
    {
        return PoseStorePoint(HomMat3dComposeManaged(PoseMatrixManaged(left), PoseMatrixManaged(right)));
    }

    static double[] HomMat3dIdentityManaged()
    {
        return HomMat3dTidy(new[] { 1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 });
    }

    static double[] HomMat3dTranslateManaged(double[] matrix, double tx, double ty, double tz)
    {
        double[] piece = { 1, 0, 0, tx, 0, 1, 0, ty, 0, 0, 1, tz };
        return HomMat3dTidy(HomMat3dMul(piece, matrix));
    }

    static double[] HomMat3dRotateManaged(double[] matrix, double phi, int axis, double px, double py, double pz)
    {
        double cosine = Math.Cos(phi), sine = Math.Sin(phi);
        double[] rotation = axis switch
        {
            0 => new[] { 1.0, 0, 0, 0, cosine, -sine, 0, sine, cosine },
            1 => new[] { cosine, 0, sine, 0, 1, 0, -sine, 0, cosine },
            _ => new[] { cosine, -sine, 0, sine, cosine, 0, 0, 0, 1 },
        };
        double[] center = { px, py, pz };
        double[] moved = new double[3];
        PoseMul3(rotation, center, moved);
        double[] piece = new double[12];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
                piece[row * 4 + col] = rotation[row * 3 + col];
            piece[row * 4 + 3] = center[row] - moved[row];
        }
        return HomMat3dTidy(HomMat3dMul(piece, matrix));
    }

    static double[] HomMat3dComposeManaged(double[] left, double[] right)
    {
        return HomMat3dTidy(HomMat3dMul(left, right));
    }

    static double[] HomMat3dInvertManaged(double[] matrix)
    {
        double[] full = new double[16];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 4; col++)
                full[row * 4 + col] = matrix[row * 4 + col];
        }
        full[15] = 1;
        double[] inverse = Invert4(full);
        var packed = new double[12];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 4; col++)
                packed[row * 4 + col] = inverse[row * 4 + col];
        }
        return HomMat3dTidy(packed);
    }

    static AffinePoint3d AffineTransPoint3dManaged(double[] matrix, double[] px, double[] py, double[] pz)
    {
        var qx = new double[px.Length];
        var qy = new double[px.Length];
        var qz = new double[px.Length];
        for (int i = 0; i < px.Length; i++)
        {
            double x = matrix[0] * px[i] + matrix[1] * py[i] + matrix[2] * pz[i] + matrix[3];
            double y = matrix[4] * px[i] + matrix[5] * py[i] + matrix[6] * pz[i] + matrix[7];
            double z = matrix[8] * px[i] + matrix[9] * py[i] + matrix[10] * pz[i] + matrix[11];
            const double w = 1;
            if (Math.Abs(w) > 1e-12)
            {
                x /= w;
                y /= w;
                z /= w;
            }
            qx[i] = TidyHom(x);
            qy[i] = TidyHom(y);
            qz[i] = TidyHom(z);
        }
        return new AffinePoint3d(qx, qy, qz);
    }

    static double[] PoseMatrixManaged(double[] pose)
    {
        if (!double.IsFinite(pose[6]))
            throw new ArgumentException("Pose 型別只接受 0、1 或 2");
        int code = (int)Math.Round(pose[6], MidpointRounding.ToEven);
        double[] rotation = new double[9];
        double[] translation = { pose[0], pose[1], pose[2] };
        double[] moved = new double[3];
        RotationGba(pose[3], pose[4], pose[5], rotation);
        if (code == 1)
        {
            PoseMul3(rotation, translation, moved);
            translation[0] = -moved[0];
            translation[1] = -moved[1];
            translation[2] = -moved[2];
        }
        else if (code == 2)
        {
            double[] transposed = new double[9];
            Transpose3(rotation, transposed);
            PoseMul3(transposed, translation, moved);
            translation[0] = -moved[0];
            translation[1] = -moved[1];
            translation[2] = -moved[2];
            Array.Copy(transposed, rotation, 9);
        }
        else if (code != 0)
        {
            throw new ArgumentException("Pose 型別只接受 0、1 或 2");
        }
        var matrix = new double[12];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
                matrix[row * 4 + col] = rotation[row * 3 + col];
            matrix[row * 4 + 3] = translation[row];
        }
        return matrix;
    }

    static bool RotationIsRigid(double[] matrix)
    {
        double[] rotation =
        {
            matrix[0], matrix[1], matrix[2],
            matrix[4], matrix[5], matrix[6],
            matrix[8], matrix[9], matrix[10],
        };
        double det = rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7])
            - rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6])
            + rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
        if (!(Math.Abs(det - 1) <= 1e-4))
            return false;
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                double acc = 0;
                double want = row == col ? 1 : 0;
                for (int k = 0; k < 3; k++)
                    acc += rotation[row * 3 + k] * rotation[col * 3 + k];
                if (!(Math.Abs(acc - want) <= 1e-4 + 1e-5 * Math.Abs(want)))
                    return false;
            }
        }
        return true;
    }

    static double[] PoseStorePoint(double[] matrix)
    {
        double[] rotation =
        {
            matrix[0], matrix[1], matrix[2],
            matrix[4], matrix[5], matrix[6],
            matrix[8], matrix[9], matrix[10],
        };
        AnglesGba(rotation, out double rx, out double ry, out double rz);
        return new[] { TidyHom(matrix[3]), TidyHom(matrix[7]), TidyHom(matrix[11]), TidyHom(rx), TidyHom(ry), TidyHom(rz), 0 };
    }

    static double[] HomMat3dMul(double[] left, double[] right)
    {
        var result = new double[12];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 4; col++)
            {
                double acc = col == 3 ? left[row * 4 + 3] : 0;
                for (int k = 0; k < 3; k++)
                    acc += left[row * 4 + k] * right[k * 4 + col];
                result[row * 4 + col] = acc;
            }
        }
        return result;
    }

    static double[] HomMat3dTidy(double[] matrix)
    {
        var tidy = new double[12];
        for (int i = 0; i < 12; i++)
            tidy[i] = TidyHom(matrix[i]);
        return tidy;
    }

    static double[] Invert4(double[] matrix)
    {
        double[] work = (double[])matrix.Clone();
        double[] ident = new double[16];
        for (int i = 0; i < 4; i++)
            ident[i * 4 + i] = 1;
        for (int col = 0; col < 4; col++)
        {
            int pivot = col;
            double best = 0;
            bool found = false;
            for (int row = col; row < 4; row++)
            {
                double magnitude = Math.Abs(work[row * 4 + col]);
                if (!found || magnitude > best)
                {
                    best = magnitude;
                    pivot = row;
                    found = true;
                }
            }
            if (pivot != col)
            {
                for (int k = 0; k < 4; k++)
                {
                    (work[col * 4 + k], work[pivot * 4 + k]) = (work[pivot * 4 + k], work[col * 4 + k]);
                    (ident[col * 4 + k], ident[pivot * 4 + k]) = (ident[pivot * 4 + k], ident[col * 4 + k]);
                }
            }
            if (work[col * 4 + col] == 0)
                throw new ArgumentException("這個三維矩陣不能取反");
            double diag = work[col * 4 + col];
            for (int k = 0; k < 4; k++)
            {
                work[col * 4 + k] /= diag;
                ident[col * 4 + k] /= diag;
            }
            for (int row = 0; row < 4; row++)
            {
                if (row == col)
                    continue;
                double factor = work[row * 4 + col];
                for (int k = 0; k < 4; k++)
                {
                    work[row * 4 + k] -= factor * work[col * 4 + k];
                    ident[row * 4 + k] -= factor * ident[col * 4 + k];
                }
            }
        }
        return ident;
    }
}
