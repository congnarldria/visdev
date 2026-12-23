namespace Vizion;

public static partial class Operators
{
    /// <summary>把姿態轉成三維矩陣。</summary>
    /// <remarks>
    /// 姿態轉矩陣。原理：七個數是 Tx、Ty、Tz、Rx、Ry、Rz、型別碼。旋轉順序是 gba，也就是 Rx×Ry×Rz，角度單位是弳度。型別碼先用偶數捨入收成整數：0 是 Rp+T，點的新座標是 R×p+T；1 是 R(p-T)，平移改成 −R×T；2 是 coordinate_system，旋轉改成轉置，平移改成 −Rᵀ×T。輸出 12 個數，三列、每列四個，列優先。Pose 必須剛好 7 個數。型別碼不是 0、1 或 2 時失敗。這 10 個三維運算都是矩陣與逐點純量，沒有像素迴圈，所以不開 SIMD。
    /// 用途：把姿態交給後續的三維點變換。用法：給姿態。
    /// </remarks>
    /// <example>
    /// <code>Vizion.pose_to_hom_mat3d (Pose, HomMat3D)</code>
    /// </example>
    /// <param name="pose">姿態，7 個數。</param>
    /// <returns>12 個數的三維矩陣。</returns>
    public static double[] PoseToHomMat3d(double[] pose)
    {
        double[] nums = PoseSeven(pose);
        if (NativeCore.TryPoseToHomMat3d(nums, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw PoseMatrixError(bad);
        return PoseToHomManaged(nums);
    }

    /// <summary>把剛性三維矩陣轉成姿態。</summary>
    /// <remarks>
    /// 矩陣轉姿態。原理：HomMat3D 必須剛好 12 個數。左上 3×3 的行列式離 1 超過 1e-4，或 R×Rᵀ 超出參考實作 allclose 的容差（絕對 1e-4，相對 1e-5）時，視為不是剛性變換並失敗。通過後用 gba 拆出 Rx、Ry、Rz。平移直接取矩陣的第四欄，表示法是 Rp+T、point，型別碼是 0。萬向節鎖時 |cos(Ry)| 不大於 1e-8，Rx 記成 0，Rz 改由矩陣其他元素決定。
    /// 用途：從剛性矩陣讀回平移與旋轉。用法：給三維矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat3d_to_pose (HomMat3D, Pose)</code>
    /// </example>
    /// <param name="homMat3d">三維矩陣，12 個數。</param>
    /// <returns>七個數的姿態。</returns>
    public static double[] HomMat3dToPose(double[] homMat3d)
    {
        double[] matrix = HomMat3Strict(homMat3d);
        if (NativeCore.TryHomMat3dToPose(matrix, out double[] native, out bool rigid))
            return native;
        if (rigid)
            throw new ArgumentException("這個矩陣不是剛性變換，不能轉成姿態");
        return HomMat3dToPoseManaged(matrix);
    }

    /// <summary>姿態取反。</summary>
    /// <remarks>
    /// 反姿態。原理：先依型別碼把姿態還原成點變換矩陣，再取這個三維矩陣的反矩陣。反過來的旋轉用 gba 重拆，平移是 Rp+T，型別碼仍是 0。型別碼 1 與 2 也可以取反，因為會先還原成同一套點變換。矩陣不能取反時失敗。Pose 必須剛好 7 個數。
    /// 用途：把點從姿態之後的座標拉回原來的座標。用法：給姿態。
    /// </remarks>
    /// <example>
    /// <code>Vizion.pose_invert (Pose, PoseInvert)</code>
    /// </example>
    /// <param name="pose">姿態，7 個數。</param>
    /// <returns>反姿態，型別碼 0。</returns>
    public static double[] PoseInvert(double[] pose)
    {
        double[] nums = PoseSeven(pose);
        if (NativeCore.TryPoseInvert(nums, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw PoseMatrixError(bad);
        return PoseInvertManaged(nums);
    }

    /// <summary>合成兩個姿態。</summary>
    /// <remarks>
    /// 姿態合成。原理：兩個姿態都先還原成點變換矩陣，再做左邊乘右邊。點會先經過右邊的姿態，再經過左邊的姿態。合成後的旋轉用 gba 拆開，平移是 Rp+T，型別碼是 0。兩個 Pose 都必須剛好 7 個數。型別碼 0、1、2 都可以合成。
    /// 用途：把兩段剛體運動收成一段。用法：給後套用的姿態與先套用的姿態。
    /// </remarks>
    /// <example>
    /// <code>Vizion.pose_compose (PoseLeft, PoseRight, PoseCompose)</code>
    /// </example>
    /// <param name="poseLeft">後套用的姿態。</param>
    /// <param name="poseRight">先套用的姿態。</param>
    /// <returns>合成姿態，型別碼 0。</returns>
    public static double[] PoseCompose(double[] poseLeft, double[] poseRight)
    {
        double[] left = PoseSeven(poseLeft);
        double[] right = PoseSeven(poseRight);
        if (NativeCore.TryPoseCompose(left, right, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw PoseMatrixError(bad);
        return PoseComposeManaged(left, right);
    }

    /// <summary>建立三維單位矩陣。</summary>
    /// <remarks>
    /// 單位矩陣。原理：十二個數依列排出。旋轉是單位矩陣，平移是 0。點經過它之後座標不變。
    /// 用途：當作後續平移、旋轉與合成的起點。用法：不用輸入。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat3d_identity (HomMat3D)</code>
    /// </example>
    /// <returns>12 個數的單位矩陣。</returns>
    public static double[] HomMat3dIdentity()
    {
        if (NativeCore.TryHomMat3dIdentity(out double[] native))
            return native;
        return HomMat3dIdentityManaged();
    }

    /// <summary>在固定座標系加上三維平移。</summary>
    /// <remarks>
    /// 三維平移。原理：先做原來的矩陣，再把結果加上 Tx、Ty、Tz。這是固定座標系的平移，不是跟著目前軸走的平移。HomMat3D 必須剛好 12 個數。平移量是 NaN 時，結果跟著是非有限數。
    /// 用途：在已有的三維變換後面再移動一段。用法：給矩陣與三個平移量。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat3d_translate (HomMat3D, 1, 0, 0, HomMat3DTranslate)</code>
    /// </example>
    /// <param name="homMat3d">原本的矩陣。</param>
    /// <param name="tx">x 方向平移。</param>
    /// <param name="ty">y 方向平移。</param>
    /// <param name="tz">z 方向平移。</param>
    /// <returns>平移後的 12 個數。</returns>
    public static double[] HomMat3dTranslate(double[] homMat3d, double tx, double ty, double tz)
    {
        double[] matrix = HomMat3Strict(homMat3d);
        if (NativeCore.TryHomMat3dTranslate(matrix, tx, ty, tz, out double[] native))
            return native;
        return HomMat3dTranslateManaged(matrix, tx, ty, tz);
    }

    /// <summary>繞一條座標軸旋轉三維矩陣。</summary>
    /// <remarks>
    /// 三維旋轉。原理：先做原來的矩陣，再繞指定軸轉。軸只接受 x、y 或 z，大小寫都可以，也可以帶引號。這版不接受任意軸向量。角度單位是弳度。旋轉中心是 (Px, Py, Pz)。繞中心轉等於先移到原點、旋轉、再移回去，所以平移是中心減去旋轉後的中心。正角度依右手系。HomMat3D 必須剛好 12 個數。
    /// 用途：讓已有的三維變換再繞一軸轉一個角度。用法：給矩陣、角度、軸與中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat3d_rotate (HomMat3D, rad(90), 'z', 0, 0, 0, HomMat3DRotate)</code>
    /// </example>
    /// <param name="homMat3d">原本的矩陣。</param>
    /// <param name="phi">角度，弳度。</param>
    /// <param name="axis">旋轉軸，x、y 或 z。</param>
    /// <param name="px">中心 x。</param>
    /// <param name="py">中心 y。</param>
    /// <param name="pz">中心 z。</param>
    /// <returns>旋轉後的 12 個數。</returns>
    public static double[] HomMat3dRotate(double[] homMat3d, double phi, string axis, double px, double py, double pz)
    {
        double[] matrix = HomMat3Strict(homMat3d);
        int code = HomMat3dAxis(axis);
        if (NativeCore.TryHomMat3dRotate(matrix, phi, code, px, py, pz, out double[] native))
            return native;
        return HomMat3dRotateManaged(matrix, phi, code, px, py, pz);
    }

    /// <summary>兩個三維矩陣相乘。</summary>
    /// <remarks>
    /// 矩陣合成。原理：結果是左邊乘右邊。點會先經過右邊的矩陣，再經過左邊的矩陣。兩邊都必須剛好 12 個數。輸出仍是 12 個數。
    /// 用途：把兩段三維變換收成一段。用法：給後套用的矩陣與先套用的矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat3d_compose (HomMat3DLeft, HomMat3DRight, HomMat3DCompose)</code>
    /// </example>
    /// <param name="homMat3dLeft">後套用的矩陣。</param>
    /// <param name="homMat3dRight">先套用的矩陣。</param>
    /// <returns>合成後的 12 個數。</returns>
    public static double[] HomMat3dCompose(double[] homMat3dLeft, double[] homMat3dRight)
    {
        double[] left = HomMat3Strict(homMat3dLeft);
        double[] right = HomMat3Strict(homMat3dRight);
        if (NativeCore.TryHomMat3dCompose(left, right, out double[] native))
            return native;
        return HomMat3dComposeManaged(left, right);
    }

    /// <summary>三維矩陣取反。</summary>
    /// <remarks>
    /// 反矩陣。原理：把 12 個數補成最後一列為 0、0、0、1 的 4×4，再用部分主元消去法取反，最後仍只留前三列。主元是 0 時失敗，訊息是「這個三維矩陣不能取反」。接近奇異但主元不是 0 的矩陣仍會取反，和參考實作相同。反矩陣再乘回去應接近單位矩陣。HomMat3D 必須剛好 12 個數，16 個數會被拒絕。
    /// 用途：把點從轉換後的座標拉回原來的座標。用法：給矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat3d_invert (HomMat3D, HomMat3DInvert)</code>
    /// </example>
    /// <param name="homMat3d">矩陣，12 個數。</param>
    /// <returns>反矩陣的 12 個數。</returns>
    public static double[] HomMat3dInvert(double[] homMat3d)
    {
        double[] matrix = HomMat3Strict(homMat3d);
        if (NativeCore.TryHomMat3dInvert(matrix, out double[] native, out bool singular))
            return native;
        if (singular)
            throw new ArgumentException("這個三維矩陣不能取反");
        return HomMat3dInvertManaged(matrix);
    }

    /// <summary>用三維矩陣轉換點。</summary>
    /// <remarks>
    /// 三維點轉換。原理：這是 x、y、z，不是影像的列和行。新座標是矩陣乘上 (Px, Py, Pz, 1) 的前三個分量。HomMat3D 補上的最後一列是 0、0、0、1，所以齊次分量是 1；若這個分量的絕對值大於 1e-12，會再除回去。Px、Py、Pz 可以是一個數或一串數。只有一邊長度是 1、其他邊比較長時，長度 1 的那邊會重複。三邊長度仍不同時失敗。三邊都是空陣列時回傳三個空陣列。座標或矩陣是 NaN 或無限大時，結果跟著是非有限數。HomMat3D 必須剛好 12 個數。
    /// 用途：看一個點或一批點經過三維矩陣後落在哪裡。用法：給矩陣與 x、y、z。
    /// </remarks>
    /// <example>
    /// <code>Vizion.affine_trans_point_3d (HomMat3D, 1, 0, 0, Qx, Qy, Qz)</code>
    /// </example>
    /// <param name="homMat3d">矩陣，12 個數。</param>
    /// <param name="px">x，可以是一個數或一串數。</param>
    /// <param name="py">y，可以是一個數或一串數。</param>
    /// <param name="pz">z，可以是一個數或一串數。</param>
    /// <returns>轉換後的 x、y、z。</returns>
    public static AffinePoint3d AffineTransPoint3d(double[] homMat3d, double[] px, double[] py, double[] pz)
    {
        double[] matrix = HomMat3Strict(homMat3d);
        if (px == null)
            throw new ArgumentNullException(nameof(px));
        if (py == null)
            throw new ArgumentNullException(nameof(py));
        if (pz == null)
            throw new ArgumentNullException(nameof(pz));
        BroadcastPoint3d(ref px, ref py, ref pz);
        if (NativeCore.TryAffineTransPoint3d(matrix, px, py, pz, out double[] qx, out double[] qy, out double[] qz))
            return new AffinePoint3d(qx, qy, qz);
        return AffineTransPoint3dManaged(matrix, px, py, pz);
    }

    static double[] PoseSeven(double[] pose)
    {
        if (pose == null)
            throw new ArgumentNullException(nameof(pose));
        if (pose.Length != 7)
            throw new ArgumentException("Pose 需要 7 個數：Tx、Ty、Tz、Rx、Ry、Rz、型別");
        return pose;
    }

    static double[] HomMat3Strict(double[] matrix)
    {
        if (matrix == null)
            throw new ArgumentNullException(nameof(matrix));
        if (matrix.Length != 12)
            throw new ArgumentException("HomMat3D 需要 12 個數：每一列四個，共三列");
        return matrix;
    }

    static int HomMat3dAxis(string axis)
    {
        return PoseToken(axis).ToLowerInvariant() switch
        {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => throw new ArgumentException("Axis 只能是 x、y 或 z"),
        };
    }

    static void BroadcastPoint3d(ref double[] px, ref double[] py, ref double[] pz)
    {
        int span = Math.Max(px.Length, Math.Max(py.Length, pz.Length));
        if (px.Length == 1 && span > 1)
            px = RepeatPoint(px[0], span);
        if (py.Length == 1 && Math.Max(px.Length, pz.Length) > 1)
            py = RepeatPoint(py[0], Math.Max(px.Length, pz.Length));
        if (pz.Length == 1 && Math.Max(px.Length, py.Length) > 1)
            pz = RepeatPoint(pz[0], Math.Max(px.Length, py.Length));
        if (px.Length != py.Length || px.Length != pz.Length)
            throw new ArgumentException("Px、Py、Pz 的長度要相同");
    }

    static double[] RepeatPoint(double value, int count)
    {
        var repeated = new double[count];
        for (int i = 0; i < count; i++)
            repeated[i] = value;
        return repeated;
    }

    static ArgumentException PoseMatrixError(int bad)
    {
        if (bad == 3)
            return new ArgumentException("這個三維矩陣不能取反");
        return new ArgumentException("Pose 型別只接受 0、1 或 2");
    }
}

/// <summary>三維點轉換後的 x、y、z。</summary>
public readonly record struct AffinePoint3d(double[] Qx, double[] Qy, double[] Qz);
