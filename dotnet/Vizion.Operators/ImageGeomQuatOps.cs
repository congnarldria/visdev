namespace Vizion;

public static partial class Operators
{
    /// <summary>用軸和角度建立四元數。</summary>
    /// <remarks>
    /// 軸角轉四元數。原理：四元數是 [x, y, z, w]，不是 [w, x, y, z]。軸不必先歸一化，長度小於 1e-12 時失敗。角度單位是弳度。先把軸收成單位向量，再取半角的正弦與餘弦：向量部分是軸乘 sin(Angle/2)，純量部分是 cos(Angle/2)。正角度和 pose 的 gba 一樣。角度 0 得到 [0, 0, 0, 1]，角度 π 繞 z 得到 [0, 0, 1, 0]，負角度讓向量部分變號。軸或角度是 NaN 或無限大時，結果跟著是非有限數。這 9 個四元數運算都是純量，沒有像素迴圈，所以不開 SIMD。
    /// 用途：用旋轉軸和角度準備後續的四元數合成或點旋轉。用法：給軸的三個分量與角度。
    /// </remarks>
    /// <example>
    /// <code>Vizion.axis_angle_to_quat (0, 0, 1, rad(90), Quaternion)</code>
    /// </example>
    /// <param name="axisX">旋轉軸 x。</param>
    /// <param name="axisY">旋轉軸 y。</param>
    /// <param name="axisZ">旋轉軸 z。</param>
    /// <param name="angle">旋轉角，弳度。</param>
    /// <returns>四元數 x、y、z、w。</returns>
    public static double[] AxisAngleToQuat(double axisX, double axisY, double axisZ, double angle)
    {
        if (NativeCore.TryAxisAngleToQuat(axisX, axisY, axisZ, angle, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw new ArgumentException("旋轉軸長度是 0");
        return AxisAngleToQuatManaged(axisX, axisY, axisZ, angle);
    }

    /// <summary>合成兩個四元數。</summary>
    /// <remarks>
    /// 四元數合成。原理：兩邊都先歸一化，再做 Hamilton 乘積，左邊乘右邊。點會先經過右邊的旋轉，再經過左邊的旋轉，和 pose_compose 一樣。結果再歸一化，並把接近整數的分量收成整數。兩邊都必須剛好 4 個數。任一長度小於 1e-12 時失敗。
    /// 用途：把兩段旋轉收成一段。用法：給後套用的四元數與先套用的四元數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_compose (QuaternionLeft, QuaternionRight, QuaternionComposed)</code>
    /// </example>
    /// <param name="quaternionLeft">後套用的四元數。</param>
    /// <param name="quaternionRight">先套用的四元數。</param>
    /// <returns>合成後的單位四元數。</returns>
    public static double[] QuatCompose(double[] quaternionLeft, double[] quaternionRight)
    {
        double[] left = QuatFour(quaternionLeft);
        double[] right = QuatFour(quaternionRight);
        if (NativeCore.TryQuatCompose(left, right, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw QuatError(bad);
        return QuatComposeManaged(left, right);
    }

    /// <summary>四元數共軛。</summary>
    /// <remarks>
    /// 共軛。原理：向量部分 x、y、z 變號，w 不變，然後再歸一化。所以非單位四元數的共軛也會變成單位四元數。單位四元數的共軛就是反旋轉。q 與 -q 共軛後仍代表同一個旋轉的反向。長度小於 1e-12 時失敗。Quaternion 必須剛好 4 個數。
    /// 用途：取得反向旋轉。用法：給四元數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_conjugate (Quaternion, Conjugate)</code>
    /// </example>
    /// <param name="quaternion">四元數，4 個數。</param>
    /// <returns>共軛後的單位四元數。</returns>
    public static double[] QuatConjugate(double[] quaternion)
    {
        double[] quat = QuatFour(quaternion);
        if (NativeCore.TryQuatConjugate(quat, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw QuatError(bad);
        return QuatConjugateManaged(quat);
    }

    /// <summary>把四元數歸一化。</summary>
    /// <remarks>
    /// 歸一化。原理：四個分量除以長度，長度變成 1。長度小於 1e-12 時失敗，訊息是「四元數長度是 0」。接近整數的分量會收成整數。NaN 的長度比較是假，結果跟著是非有限數。無限大的分量會讓其他分量變成 0 或 NaN。Quaternion 必須剛好 4 個數。
    /// 用途：把任意長度的四元數收成單位旋轉。用法：給四元數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_normalize (Quaternion, Normalized)</code>
    /// </example>
    /// <param name="quaternion">四元數，4 個數。</param>
    /// <returns>單位四元數。</returns>
    public static double[] QuatNormalize(double[] quaternion)
    {
        double[] quat = QuatFour(quaternion);
        if (NativeCore.TryQuatNormalize(quat, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw QuatError(bad);
        return QuatNormalizeManaged(quat);
    }

    /// <summary>四元數取反。</summary>
    /// <remarks>
    /// 反四元數。原理：先檢查長度平方是否小於 1e-12，是則失敗。否則用共軛除以長度平方，再歸一化。單位四元數的反元素就是共軛。非單位四元數也會先除以長度平方，最後仍收成單位四元數。Quaternion 必須剛好 4 個數。
    /// 用途：取得能把旋轉抵消掉的四元數。用法：給四元數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_invert (Quaternion, Inverse)</code>
    /// </example>
    /// <param name="quaternion">四元數，4 個數。</param>
    /// <returns>反四元數，已歸一化。</returns>
    public static double[] QuatInvert(double[] quaternion)
    {
        double[] quat = QuatFour(quaternion);
        if (NativeCore.TryQuatInvert(quat, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw QuatError(bad);
        return QuatInvertManaged(quat);
    }

    /// <summary>四元數轉成三維矩陣。</summary>
    /// <remarks>
    /// 四元數轉矩陣。原理：先歸一化，再依單位四元數公式排出 3×3 旋轉。輸出 12 個數，三列、每列四個，平移是 0。q 與 -q 得到同一個矩陣。長度小於 1e-12 時失敗。Quaternion 必須剛好 4 個數。
    /// 用途：把四元數交給後續的三維點變換。用法：給四元數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_to_hom_mat3d (Quaternion, HomMat3D)</code>
    /// </example>
    /// <param name="quaternion">四元數，4 個數。</param>
    /// <returns>12 個數的旋轉矩陣。</returns>
    public static double[] QuatToHomMat3d(double[] quaternion)
    {
        double[] quat = QuatFour(quaternion);
        if (NativeCore.TryQuatToHomMat3d(quat, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw QuatError(bad);
        return QuatToHomMat3dManaged(quat);
    }

    /// <summary>姿態的旋轉轉成四元數。</summary>
    /// <remarks>
    /// 姿態轉四元數。原理：先依型別碼把姿態還原成點變換矩陣，只取左上 3×3 旋轉。平移不放進四元數。型別碼 0 與 1 用原來的旋轉；型別碼 2 會先轉置旋轉，所以得到反向的四元數。旋轉用 Shepperd 分支收成四元數再歸一化。Pose 必須剛好 7 個數。型別碼不是 0、1 或 2 時失敗。
    /// 用途：從姿態取出旋轉四元數。用法：給姿態。
    /// </remarks>
    /// <example>
    /// <code>Vizion.pose_to_quat (Pose, Quaternion)</code>
    /// </example>
    /// <param name="pose">姿態，7 個數。平移會被忽略。</param>
    /// <returns>旋轉四元數。</returns>
    public static double[] PoseToQuat(double[] pose)
    {
        double[] nums = PoseSeven(pose);
        if (NativeCore.TryPoseToQuat(nums, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw bad == 2 ? new ArgumentException("Pose 型別只接受 0、1 或 2") : QuatError(bad);
        return PoseToQuatManaged(nums);
    }

    /// <summary>四元數轉成姿態。</summary>
    /// <remarks>
    /// 四元數轉姿態。原理：先把四元數收成旋轉矩陣，再用 gba 拆出 Rx、Ry、Rz。平移是 0，型別碼是 0。q 與 -q 得到同一個姿態。萬向節鎖時 |cos(Ry)| 不大於 1e-8，Rx 記成 0，Rz 改由矩陣其他元素決定。長度小於 1e-12 時失敗。Quaternion 必須剛好 4 個數。
    /// 用途：把四元數寫回姿態，方便和 pose 運算串接。用法：給四元數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_to_pose (Quaternion, Pose)</code>
    /// </example>
    /// <param name="quaternion">四元數，4 個數。</param>
    /// <returns>七個數的姿態。</returns>
    public static double[] QuatToPose(double[] quaternion)
    {
        double[] quat = QuatFour(quaternion);
        if (NativeCore.TryQuatToPose(quat, out double[] native, out int bad))
            return native;
        if (bad != 0)
            throw QuatError(bad);
        return QuatToPoseManaged(quat);
    }

    /// <summary>用四元數旋轉點。</summary>
    /// <remarks>
    /// 四元數轉點。原理：先把四元數收成只含旋轉的三維矩陣，再呼叫 affine_trans_point_3d。這是 x、y、z，不是影像的列和行。Px、Py、Pz 可以是一個數或一串數，長度規則和三維點轉換相同。結果應與同一旋轉矩陣的點變換一致。長度小於 1e-12 時失敗。
    /// 用途：看一個點或一批點經過四元數旋轉後落在哪裡。用法：給四元數與 x、y、z。
    /// </remarks>
    /// <example>
    /// <code>Vizion.quat_rotate_point (Quaternion, 1, 0, 0, Qx, Qy, Qz)</code>
    /// </example>
    /// <param name="quaternion">四元數，4 個數。</param>
    /// <param name="px">x，可以是一個數或一串數。</param>
    /// <param name="py">y，可以是一個數或一串數。</param>
    /// <param name="pz">z，可以是一個數或一串數。</param>
    /// <returns>旋轉後的 x、y、z。</returns>
    public static AffinePoint3d QuatRotatePoint(double[] quaternion, double[] px, double[] py, double[] pz)
    {
        double[] matrix = QuatToHomMat3d(quaternion);
        return AffineTransPoint3d(matrix, px, py, pz);
    }

    static double[] QuatFour(double[] quaternion)
    {
        if (quaternion == null)
            throw new ArgumentNullException(nameof(quaternion));
        if (quaternion.Length != 4)
            throw new ArgumentException("Quaternion 需要 4 個數：x、y、z、w");
        return quaternion;
    }

    static ArgumentException QuatError(int bad)
    {
        if (bad == 3)
            return new ArgumentException("旋轉軸長度是 0");
        return new ArgumentException("四元數長度是 0");
    }
}
