namespace Vizion;

public static partial class Operators
{
    /// <summary>用矩陣轉換點。用在影像時 Px 是列、Py 是行。</summary>
    /// <remarks>
    /// 點轉換。原理：和 affine_trans_pixel 同一套矩陣，新 x = 第一列點乘 (Px, Py, 1)，新 y = 第二列點乘 (Px, Py, 1)。用在影像時 Px 填列、Py 填行。兩個陣列長度不同時只轉換較短的一邊。空陣列回傳空陣列。座標是 NaN 或無限大時，結果跟著是非有限數。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：看一個點或一批點經過仿射後落在哪裡。用法：給矩陣、Px 與 Py。
    /// </remarks>
    /// <example>
    /// <code>Vizion.affine_trans_point_2d (HomMat2D, 10, 20, Qx, Qy)</code>
    /// </example>
    /// <param name="homMat2d">矩陣，6 個數或 9 個數。</param>
    /// <param name="px">x。用在影像時填列，可以是一個數或一串數。</param>
    /// <param name="py">y。用在影像時填行，可以是一個數或一串數。</param>
    /// <returns>轉換後的 x 與 y。</returns>
    public static AffinePixel AffineTransPoint2d(double[] homMat2d, double[] px, double[] py)
        => AffineTransPixel(homMat2d, px, py);

    /// <summary>用仿射矩陣轉換影像。</summary>
    /// <remarks>
    /// 仿射取樣。原理：矩陣把來源像素往前推，每個輸出像素用反矩陣回到來源再內插。nearest_neighbor 與 constant 取最近的像素，剛好在中間時取偶數。bilinear 用周圍四點。bicubic 用 16 點 Keys 三次內插，係數 a = -0.5，圖外的點權重是 0。bilinear 與 nearest 的反矩陣先收成單精度，和這個環境的 8 位元路徑相同。AdaptImageSize 為 true 或 1 時，用四個角算出新畫布，原點跟著平移。false 保持原圖大小。影像外補 0。有定義域時，定義域用最近鄰一起轉，定義域外的像素清成 0。bicubic 遇到矩陣把影像壓成一條線時失敗。取樣點隨像素改變，原生實作走純量。
    /// 用途：依矩陣平移、旋轉、縮放或剪切影像。用法：給影像、矩陣、內插與是否加大畫布。
    /// </remarks>
    /// <example>
    /// <code>Vizion.affine_trans_image (Image, ImageAffineTrans, HomMat2D, 'bilinear', 'false')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="homMat2d">仿射矩陣。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <param name="adaptImageSize">true 或 1 會把畫布加大到裝得下。</param>
    /// <returns>轉換後的影像。</returns>
    public static ImageBuffer AffineTransImage(ImageBuffer image, double[] homMat2d, string interpolation, string adaptImageSize)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        double[] matrix = HomMatLoose(homMat2d);
        int interp = GeomInterpolation(interpolation);
        int adapt = AdaptFlag(adaptImageSize);
        if (!NativeCore.TryAffineTransImage(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, adapt, out byte[] pixels, out int width, out int height, out bool flat))
        {
            if (flat)
                throw new ArgumentException("這個仿射把影像壓成一條線，沒辦法取樣");
            WarpAffineManaged(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, adapt, out pixels, out width, out height);
        }
        return FinishWarp(image, pixels, width, height, matrix, null, adapt, zeroOutside: true);
    }

    /// <summary>把環形區域展開成長方形。</summary>
    /// <remarks>
    /// 極座標展開。原理：輸出的寬是角度取樣，高是半徑取樣。角度與半徑用 endpoint 為假的等分，先在雙精度算再收成單精度。角度 0 朝右，正角度在畫面上順時針，因為列向下。來源行 = 中心行 + 半徑 × cos(角度)，來源列 = 中心列 + 半徑 × sin(角度)。nearest_neighbor 與 constant 取最近像素，bilinear 用四點，bicubic 用 OpenCV 的 Keys 係數 a = -0.75。影像外補 0。寬或高小於 1 時失敗。有定義域時，定義域用最近鄰重取樣；展開後的像素不因定義域被清掉。
    /// 用途：把圓環或扇形拉成方便量測的長條。用法：給影像、中心、角度範圍、半徑範圍、輸出寬高與內插。
    /// </remarks>
    /// <example>
    /// <code>Vizion.polar_trans_image_ext (Image, PolarTransImage, 60, 60, 0, rad(360), 10, 28, 64, 16, 'bilinear')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row">極座標中心列。</param>
    /// <param name="column">極座標中心行。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleEnd">結束角，弳度。</param>
    /// <param name="radiusStart">內半徑。</param>
    /// <param name="radiusEnd">外半徑。</param>
    /// <param name="width">角度方向的取樣數，變成寬度。</param>
    /// <param name="height">半徑方向的取樣數，變成高度。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <returns>展開後的影像。</returns>
    public static ImageBuffer PolarTransImageExt(
        ImageBuffer image, double row, double column, double angleStart, double angleEnd,
        double radiusStart, double radiusEnd, int width, int height, string interpolation)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        if (!double.IsFinite(row) || !double.IsFinite(column) || !double.IsFinite(angleStart) || !double.IsFinite(angleEnd) || !double.IsFinite(radiusStart) || !double.IsFinite(radiusEnd))
            throw new ArgumentException("極座標參數不是有限數");
        int interp = GeomInterpolation(interpolation);
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryPolarTransImageExt(image.Pixels, image.Width, image.Height, image.Channels, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, interp, pixels))
            PolarManaged(image.Pixels, image.Width, image.Height, image.Channels, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, interp, pixels);
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] warped = new byte[width * height];
            if (!NativeCore.TryPolarTransImageExt(mask, image.Width, image.Height, 1, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, 0, warped))
                PolarManaged(mask, image.Width, image.Height, 1, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, 0, warped);
            for (int i = 0; i < warped.Length; i++)
                warped[i] = warped[i] > 0 ? (byte)255 : (byte)0;
            domain = GeomRegion(width, height, warped);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

    /// <summary>用點對點估計投影矩陣。</summary>
    /// <remarks>
    /// 投影擬合。原理：至少四個點。權重絕對值小於 1e-12 時失敗。座標先除以權重，再換成行、列的單精度點。剛好四點用直接解；解不開時改用正規化的最小奇異向量。五到十二點枚舉所有四點子集，挑中位殘差最小的一組。超過十二點時，用與參考實作相同的固定種子抽 80 組。中位殘差大於 0.4 時，門檻是它的 2.5 倍，否則門檻是 1。留下的點少於四個時，改留殘差最小的四點，再重擬合。輸出 9 個數，列優先，x 是列、y 是行。五個以上的點若全部共線會失敗。剛好四個共線點時，參考實作仍可能給出最後一列接近 0 的矩陣，之後轉換像素會因權重是 0 而失敗。
    /// 用途：由對應點求出透視矩陣。用法：給來源與目標的 x、y 與權重。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_vector_to_proj_hom_mat2d ([0,0,20,20], [0,30,30,0], [1,1,1,1], [7,7,27,27], [5,35,35,5], [1,1,1,1], HomMat2D)</code>
    /// </example>
    /// <param name="px">來源的 x，影像上是列。</param>
    /// <param name="py">來源的 y，影像上是行。</param>
    /// <param name="pw">來源權重，一般填 1。</param>
    /// <param name="qx">目標的 x。</param>
    /// <param name="qy">目標的 y。</param>
    /// <param name="qw">目標權重，一般填 1。</param>
    /// <returns>3×3 投影矩陣的 9 個數。</returns>
    public static double[] HomVectorToProjHomMat2d(double[] px, double[] py, double[] pw, double[] qx, double[] qy, double[] qw)
    {
        CheckProjPoints(px, py, pw, qx, qy, qw);
        if (NativeCore.TryHomVectorToProjHomMat2d(px, py, pw, qx, qy, qw, out double[] native, out bool failed))
            return native;
        if (failed)
            throw new ArgumentException("這些點估計不出投影矩陣");
        return FitProjectiveManaged(px, py, pw, qx, qy, qw);
    }

    /// <summary>用投影矩陣轉換像素。</summary>
    /// <remarks>
    /// 投影點轉換。原理：6 個數補成仿射，最後一列是 0、0、1。9 個數是完整投影。先算權重，權重絕對值小於 1e-12 時失敗，訊息是「投影後的權重是 0」。其餘情況把齊次座標除以權重。Row 與 Col 長度不同時只轉換較短的一邊。空陣列回傳空陣列。
    /// 用途：看像素經過投影後落在哪裡。用法：給矩陣、列與行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.projective_trans_pixel (HomMat2D, 10, 12, RowTrans, ColTrans)</code>
    /// </example>
    /// <param name="homMat2d">投影矩陣，6 個數或 9 個數。</param>
    /// <param name="rows">列，可以是一個數或一串數。</param>
    /// <param name="cols">行，可以是一個數或一串數。</param>
    /// <returns>轉換後的列與行。</returns>
    public static AffinePixel ProjectiveTransPixel(double[] homMat2d, double[] rows, double[] cols)
    {
        double[] matrix = ProjFrom(homMat2d);
        if (rows == null)
            throw new ArgumentNullException(nameof(rows));
        if (cols == null)
            throw new ArgumentNullException(nameof(cols));
        if (NativeCore.TryProjectiveTransPixel(matrix, rows, cols, out double[] nativeRows, out double[] nativeCols, out bool zeroWeight))
            return new AffinePixel(nativeRows, nativeCols);
        if (zeroWeight)
            throw new ArgumentException("投影後的權重是 0");
        int count = Math.Min(rows.Length, cols.Length);
        var outRows = new double[count];
        var outCols = new double[count];
        for (int i = 0; i < count; i++)
        {
            if (!ApplyProj(matrix, rows[i], cols[i], out outRows[i], out outCols[i]))
                throw new ArgumentException("投影後的權重是 0");
            outRows[i] = TidyHom(outRows[i]);
            outCols[i] = TidyHom(outCols[i]);
        }
        return new AffinePixel(outRows, outCols);
    }

    /// <summary>用投影矩陣轉換影像。</summary>
    /// <remarks>
    /// 投影取樣。原理：和 projective_trans_pixel 同一套矩陣。每個輸出像素用反矩陣回到來源。權重接近 0 的輸出像素補 0。nearest_neighbor 與 constant 取最近像素，bilinear 用四點，bicubic 用 OpenCV 的 Keys 係數 a = -0.75。AdaptImageSize 為 true 或 1 時，四個角都要能投影，再平移畫布讓角落進新圖。矩陣不能反轉，或加大畫布時角點權重是 0，都會失敗。影像外補 0。有定義域時，定義域用最近鄰一起轉，定義域外的像素清成 0。
    /// 用途：依透視矩陣校正或重投影影像。用法：給影像、矩陣、內插與是否加大畫布。
    /// </remarks>
    /// <example>
    /// <code>Vizion.projective_trans_image (Image, TransImage, HomMat2D, 'nearest_neighbor', 'false')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="homMat2d">投影矩陣。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <param name="adaptImageSize">true 或 1 會把畫布加大到裝得下。</param>
    /// <returns>轉換後的影像。</returns>
    public static ImageBuffer ProjectiveTransImage(ImageBuffer image, double[] homMat2d, string interpolation, string adaptImageSize)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        double[] matrix = ProjFrom(homMat2d);
        int interp = GeomInterpolation(interpolation);
        int adapt = AdaptFlag(adaptImageSize);
        if (!NativeCore.TryProjectiveTransImage(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, adapt, out byte[] pixels, out int width, out int height, out bool bad))
        {
            if (bad)
                throw new ArgumentException("這個投影矩陣不能用來轉換影像");
            WarpProjManaged(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, adapt, out pixels, out width, out height);
        }
        return FinishWarp(image, pixels, width, height, null, matrix, adapt, zeroOutside: true);
    }

    /// <summary>用點對點估計仿射矩陣。</summary>
    /// <remarks>
    /// 仿射擬合。原理：至少三個點。用最小平方解六個係數。點數超過三個時，殘差大於門檻的點會被丟掉再擬合，最多三次。門檻在中位殘差大於 0.4 時是中位數的 2.5 倍，否則是 1。剛好三個點時不丟點。點共線時法方程秩不足，改求最小範數解，結果可能不穩定。來源和目標點數要相同，而且不能是空的。
    /// 用途：由對應點求出平移、旋轉、縮放與剪切。用法：給來源與目標的 x、y。
    /// </remarks>
    /// <example>
    /// <code>Vizion.vector_to_hom_mat2d ([0, 0, 10], [0, 10, 0], [5, 5, 15], [3, 13, 3], HomMat2D)</code>
    /// </example>
    /// <param name="px">來源 x，影像上是列。</param>
    /// <param name="py">來源 y，影像上是行。</param>
    /// <param name="qx">目標 x。</param>
    /// <param name="qy">目標 y。</param>
    /// <returns>仿射矩陣的 6 個數。</returns>
    public static double[] VectorToHomMat2d(double[] px, double[] py, double[] qx, double[] qy)
        => FitAffineLike(px, py, qx, qy, 3, "仿射至少要三個點", NativeCore.TryVectorToHomMat2d, FitAffineManaged);

    /// <summary>用點對點估計相似變換。</summary>
    /// <remarks>
    /// 相似擬合。原理：至少兩個點。只估計旋轉、等比縮放與平移，矩陣形如 [[c, -s], [s, c]]，不含剪切，也不含鏡射。點數超過兩個時，丟掉殘差明顯偏大的點再擬合。來源點全部重合時仍給出最小範數解。
    /// 用途：由對應點求出帶縮放的旋轉。用法：給來源與目標的 x、y。
    /// </remarks>
    /// <example>
    /// <code>Vizion.vector_to_similarity ([0, 0], [0, 10], [0, 0], [0, 20], HomMat2D)</code>
    /// </example>
    /// <param name="px">來源 x，影像上是列。</param>
    /// <param name="py">來源 y，影像上是行。</param>
    /// <param name="qx">目標 x。</param>
    /// <param name="qy">目標 y。</param>
    /// <returns>相似變換的 6 個數。</returns>
    public static double[] VectorToSimilarity(double[] px, double[] py, double[] qx, double[] qy)
        => FitAffineLike(px, py, qx, qy, 2, "相似變換至少要兩個點", NativeCore.TryVectorToSimilarity, FitSimilarityManaged);

    /// <summary>用點對點估計剛體變換。</summary>
    /// <remarks>
    /// 剛體擬合。原理：至少兩個點。先把兩組點各自減去重心，對協方差做奇異值分解，得到旋轉。若行列式為負，翻轉最後一個右奇異向量，強制旋轉的行列式為正，所以剛體不會保留鏡射。縮放固定為 1。點數超過兩個時，丟掉殘差明顯偏大的點再擬合。來源點全部重合時，旋轉退回單位矩陣，平移是兩邊重心的差。
    /// 用途：由對應點求出平移與旋轉。用法：給來源與目標的 x、y。
    /// </remarks>
    /// <example>
    /// <code>Vizion.vector_to_rigid ([0, 0, 10], [0, 10, 0], [0, -10, 0], [0, 0, 10], HomMat2D)</code>
    /// </example>
    /// <param name="px">來源 x，影像上是列。</param>
    /// <param name="py">來源 y，影像上是行。</param>
    /// <param name="qx">目標 x。</param>
    /// <param name="qy">目標 y。</param>
    /// <returns>剛體變換的 6 個數。</returns>
    public static double[] VectorToRigid(double[] px, double[] py, double[] qx, double[] qy)
        => FitAffineLike(px, py, qx, qy, 2, "剛體變換至少要兩個點", NativeCore.TryVectorToRigid, FitRigidManaged);

    /// <summary>對過兩點的軸做鏡射。</summary>
    /// <remarks>
    /// 軸鏡射。原理：兩點決定軸。角度是 atan2(行差, 列差)。先把點移到第一點，轉到軸與列軸重合，把行座標變號，再轉回去並移回第一點。這個鏡射乘在原本矩陣之後。結果的線性部分行列式為負。兩點距離小於 1e-9 時失敗。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：在既有仿射之後再對一條軸翻轉。用法：給矩陣與軸上兩點。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_reflect (HomMat2D, 0, 0, 10, 0, HomMat2DReflect)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣。</param>
    /// <param name="px">鏡射軸上一點的 x，影像上是列。</param>
    /// <param name="py">鏡射軸上一點的 y，影像上是行。</param>
    /// <param name="qx">鏡射軸另一點的 x。</param>
    /// <param name="qy">鏡射軸另一點的 y。</param>
    /// <returns>加上鏡射後的 6 個數。</returns>
    public static double[] HomMat2dReflect(double[] homMat2d, double px, double py, double qx, double qy)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (Math.Sqrt((qx - px) * (qx - px) + (qy - py) * (qy - py)) < 1e-9)
            throw new ArgumentException("鏡射軸的兩個點不能重合");
        if (NativeCore.TryHomMat2dReflect(matrix, px, py, qx, qy, out double[] native, out bool coincident))
            return native;
        if (coincident)
            throw new ArgumentException("鏡射軸的兩個點不能重合");
        return ReflectManaged(matrix, px, py, qx, qy);
    }

    delegate bool FitCall(double[] px, double[] py, double[] qx, double[] qy, out double[] matrix);
    delegate double[] FitManagedCall(double[] px, double[] py, double[] qx, double[] qy);

    static double[] FitAffineLike(double[] px, double[] py, double[] qx, double[] qy, int minimum, string tooFew, FitCall nativeFit, FitManagedCall managedFit)
    {
        CheckPairs(px, py, qx, qy);
        if (px.Length < minimum)
            throw new ArgumentException(tooFew);
        if (nativeFit(px, py, qx, qy, out double[] native))
            return native;
        return managedFit(px, py, qx, qy);
    }

    static void CheckPairs(double[] px, double[] py, double[] qx, double[] qy)
    {
        if (px == null || py == null || qx == null || qy == null)
            throw new ArgumentNullException(px == null ? nameof(px) : py == null ? nameof(py) : qx == null ? nameof(qx) : nameof(qy));
        if (px.Length == 0 || px.Length != py.Length || px.Length != qx.Length || px.Length != qy.Length)
            throw new ArgumentException("來源和目標的點數要相同，而且不能是空的");
    }

    static void CheckProjPoints(double[] px, double[] py, double[] pw, double[] qx, double[] qy, double[] qw)
    {
        if (px == null || py == null || pw == null || qx == null || qy == null || qw == null)
            throw new ArgumentException("來源和目標的點數要相同");
        if (px.Length == 0 || px.Length != py.Length || px.Length != pw.Length)
            throw new ArgumentException("來源的 x、y、權重長度要相同");
        if (qx.Length == 0 || qx.Length != qy.Length || qx.Length != qw.Length)
            throw new ArgumentException("目標的 x、y、權重長度要相同");
        if (px.Length != qx.Length)
            throw new ArgumentException("來源和目標的點數要相同");
        if (px.Length < 4)
            throw new ArgumentException("至少要四個點");
        for (int i = 0; i < pw.Length; i++)
        {
            if (Math.Abs(pw[i]) < 1e-12)
                throw new ArgumentException("來源的權重不能是 0");
            if (Math.Abs(qw[i]) < 1e-12)
                throw new ArgumentException("目標的權重不能是 0");
        }
    }

    static int AdaptFlag(string adaptImageSize)
    {
        string text = MetroToken(adaptImageSize);
        return text == "true" || text == "1" ? 1 : 0;
    }

    static double[] ProjFrom(double[] homMat2d)
    {
        if (homMat2d == null)
            throw new ArgumentNullException(nameof(homMat2d));
        if (homMat2d.Length == 6)
            return new[] { homMat2d[0], homMat2d[1], homMat2d[2], homMat2d[3], homMat2d[4], homMat2d[5], 0.0, 0.0, 1.0 };
        if (homMat2d.Length != 9)
            throw new ArgumentException("投影矩陣要 9 個數。6 個數會補成仿射");
        return (double[])homMat2d.Clone();
    }

    static bool ApplyProj(double[] hom, double row, double col, out double outRow, out double outCol)
    {
        double weight = hom[6] * row + hom[7] * col + hom[8];
        outRow = 0;
        outCol = 0;
        if (Math.Abs(weight) < 1e-12)
            return false;
        outRow = (hom[0] * row + hom[1] * col + hom[2]) / weight;
        outCol = (hom[3] * row + hom[4] * col + hom[5]) / weight;
        return true;
    }

    static ImageBuffer FinishWarp(ImageBuffer image, byte[] pixels, int width, int height, double[]? affine, double[]? projective, int adapt, bool zeroOutside)
    {
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] warped;
            int maskWidth, maskHeight;
            if (affine != null)
            {
                if (!NativeCore.TryAffineTransImage(mask, image.Width, image.Height, 1, affine, 0, adapt, out warped, out maskWidth, out maskHeight, out _))
                    WarpAffineManaged(mask, image.Width, image.Height, 1, affine, 0, adapt, out warped, out maskWidth, out maskHeight);
            }
            else
            {
                if (!NativeCore.TryProjectiveTransImage(mask, image.Width, image.Height, 1, projective!, 0, adapt, out warped, out maskWidth, out maskHeight, out bool bad))
                {
                    if (bad)
                        throw new ArgumentException("這個投影矩陣不能用來轉換影像");
                    WarpProjManaged(mask, image.Width, image.Height, 1, projective!, 0, adapt, out warped, out maskWidth, out maskHeight);
                }
            }
            if (maskWidth != width || maskHeight != height)
                throw new InvalidOperationException("定義域轉換後的尺寸和影像不同");
            for (int i = 0; i < warped.Length; i++)
                warped[i] = warped[i] > 0 ? (byte)255 : (byte)0;
            if (zeroOutside)
            {
                for (int i = 0; i < warped.Length; i++)
                {
                    if (warped[i] != 0)
                        continue;
                    int offset = i * image.Channels;
                    for (int channel = 0; channel < image.Channels; channel++)
                        pixels[offset + channel] = 0;
                }
            }
            domain = GeomRegion(width, height, warped);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }
}
