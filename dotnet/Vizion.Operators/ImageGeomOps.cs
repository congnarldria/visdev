namespace Vizion;

/// <summary>仿射轉換後的列與行。</summary>
/// <param name="Rows">轉換後的列。</param>
/// <param name="Columns">轉換後的行。</param>
public readonly record struct AffinePixel(double[] Rows, double[] Columns);

public static partial class Operators
{
    /// <summary>影像鏡像。Mode 是 row、column 或 diagonal。</summary>
    /// <remarks>
    /// 影像鏡像。原理：row 上下對調，column 左右對調，diagonal 轉置。轉置後寬高交換。定義域用同一種鏡像一起轉。像素是 8 位元，灰階與多通道都支援。
    /// 用途：把影像左右、上下或沿對角線翻過來。用法：給影像與 Mode。
    /// </remarks>
    /// <example>
    /// <code>Vizion.mirror_image (Image, ImageMirror, 'column')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="mode">row、column 或 diagonal。</param>
    /// <returns>鏡像後的影像。</returns>
    public static ImageBuffer MirrorImage(ImageBuffer image, string mode)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int kind = MetroToken(mode) switch
        {
            "row" => 0,
            "column" => 1,
            "diagonal" => 2,
            _ => throw new ArgumentException("Mode 只能是 row、column 或 diagonal"),
        };
        int width = kind == 2 ? image.Height : image.Width;
        int height = kind == 2 ? image.Width : image.Height;
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryMirrorImage(image, kind, pixels))
            MirrorManaged(image.Pixels, image.Width, image.Height, image.Channels, kind, pixels);
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] flipped = new byte[width * height];
            if (!NativeCore.TryMirrorMask(mask, image.Width, image.Height, kind, flipped))
                MirrorManaged(mask, image.Width, image.Height, 1, kind, flipped);
            domain = GeomRegion(width, height, flipped);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

    /// <summary>繞影像中心旋轉。正角度在畫面上逆時針。</summary>
    /// <remarks>
    /// 影像旋轉。原理：繞寬高各一半的中心旋轉，畫布大小不變。轉出去的部分切掉，空出來的地方補 0。Interpolation 可以是 nearest_neighbor、bilinear、bicubic 或 constant。constant 用最近鄰。bicubic 用 16 點 Keys 三次內插，圖外的點權重是 0。有定義域時，定義域用最近鄰一起轉，定義域外的像素清成 0。
    /// 用途：把影像轉一個角度。用法：給影像、角度與內插。
    /// </remarks>
    /// <example>
    /// <code>Vizion.rotate_image (Image, ImageRotate, rad(15), 'bilinear')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="phi">角度，弳度。正值逆時針。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <returns>旋轉後的影像。</returns>
    public static ImageBuffer RotateImage(ImageBuffer image, double phi, string interpolation)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!double.IsFinite(phi))
            throw new ArgumentException("Phi 不是有限數");
        int interp = GeomInterpolation(interpolation);
        byte[] pixels = new byte[image.Pixels.Length];
        if (!NativeCore.TryRotateImage(image, phi, interp, pixels))
            RotateManaged(image.Pixels, image.Width, image.Height, image.Channels, phi, interp, pixels);
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] warped = new byte[mask.Length];
            if (!NativeCore.TryRotateMask(mask, image.Width, image.Height, phi, warped))
                RotateManaged(mask, image.Width, image.Height, 1, phi, 0, warped);
            for (int i = 0; i < warped.Length; i++)
                warped[i] = warped[i] > 0 ? (byte)255 : (byte)0;
            for (int i = 0; i < warped.Length; i++)
            {
                if (warped[i] != 0)
                    continue;
                int offset = i * image.Channels;
                for (int channel = 0; channel < image.Channels; channel++)
                    pixels[offset + channel] = 0;
            }
            domain = GeomRegion(image.Width, image.Height, warped);
        }
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels, domain);
    }

    /// <summary>依倍率縮放影像。ScaleWidth 乘行數，ScaleHeight 乘列數。</summary>
    /// <remarks>
    /// 倍率縮放。原理：新寬是原來的行數乘 ScaleWidth，新高是列數乘 ScaleHeight，四捨五入後至少是 1。倍率必須大於 0。Interpolation 可以是 nearest_neighbor、bilinear、bicubic 或 constant。constant 用最近鄰。bicubic 用 16 點 Keys 三次內插。有定義域時，定義域用最近鄰縮放。
    /// 用途：把影像放大或縮小。用法：給影像、兩個倍率與內插。
    /// </remarks>
    /// <example>
    /// <code>Vizion.zoom_image_factor (Image, ImageZoomed, 0.5, 0.5, 'bilinear')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="scaleWidth">寬度倍率，乘在行數上。</param>
    /// <param name="scaleHeight">高度倍率，乘在列數上。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <returns>縮放後的影像。</returns>
    public static ImageBuffer ZoomImageFactor(ImageBuffer image, double scaleWidth, double scaleHeight, string interpolation)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (!(scaleWidth > 0) || !(scaleHeight > 0) || !double.IsFinite(scaleWidth) || !double.IsFinite(scaleHeight))
            throw new ArgumentException("縮放倍率必須大於 0");
        int width = Math.Max(1, (int)Math.Round(image.Width * scaleWidth, MidpointRounding.ToEven));
        int height = Math.Max(1, (int)Math.Round(image.Height * scaleHeight, MidpointRounding.ToEven));
        return ZoomImageSize(image, width, height, interpolation);
    }

    /// <summary>把影像縮到指定寬高。寬高至少是 1。</summary>
    /// <remarks>
    /// 尺寸縮放。原理：輸出寬高用像素，至少是 1。Interpolation 可以是 nearest_neighbor、bilinear、bicubic 或 constant。constant 用最近鄰。最近鄰與雙線性對齊這個環境的 8 位元縮放。bicubic 用 16 點 Keys 三次內插，半個像素不是兩點的平均。有定義域時，定義域用最近鄰縮放。
    /// 用途：把影像改成指定大小。用法：給影像、寬、高與內插。
    /// </remarks>
    /// <example>
    /// <code>Vizion.zoom_image_size (Image, ImageZoom, 320, 240, 'bilinear')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="width">新的寬度。</param>
    /// <param name="height">新的高度。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <returns>縮放後的影像。</returns>
    public static ImageBuffer ZoomImageSize(ImageBuffer image, int width, int height, string interpolation)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        int interp = GeomInterpolation(interpolation);
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryZoomImage(image, width, height, interp, pixels))
            ZoomManaged(image.Pixels, image.Width, image.Height, image.Channels, width, height, interp, pixels);
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] zoomed = new byte[width * height];
            if (!NativeCore.TryZoomMask(mask, image.Width, image.Height, width, height, zoomed))
                ZoomManaged(mask, image.Width, image.Height, 1, width, height, 0, zoomed);
            for (int i = 0; i < zoomed.Length; i++)
                zoomed[i] = zoomed[i] > 0 ? (byte)255 : (byte)0;
            domain = GeomRegion(width, height, zoomed);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

    /// <summary>建立單位仿射矩陣，6 個數。</summary>
    /// <remarks>
    /// 單位矩陣。原理：回傳 1、0、0、0、1、0。用在影像時，前三個數作用在列，後三個數作用在行。x 是列，y 是行。
    /// 用途：當作後續平移或旋轉的起點。用法：不用輸入。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_identity (HomMat2D)</code>
    /// </example>
    /// <returns>單位矩陣的 6 個數。</returns>
    public static double[] HomMat2dIdentity()
    {
        if (NativeCore.TryHomMat2dIdentity(out double[] native))
            return native;
        return new[] { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0 };
    }

    /// <summary>在固定座標系加上平移。Tx 加在列，Ty 加在行。</summary>
    /// <remarks>
    /// 全域平移。原理：先做原來的矩陣，再平移，所以只把 Tx 加到第 3 個數、Ty 加到第 6 個數。HomMat2D 要 6 個數，依序是第一列三個、第二列三個。9 個數時忽略最後一列。矩陣或平移含有非有限數會失敗。接近整數的結果會收成整數。
    /// 用途：把既有仿射再往列、行方向移動。用法：給矩陣與 Tx、Ty。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_translate (HomMat2D, 20, 0, HomMat2DTranslate)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="tx">沿 x 平移。影像上是列。</param>
    /// <param name="ty">沿 y 平移。影像上是行。</param>
    /// <returns>平移後的 6 個數。</returns>
    public static double[] HomMat2dTranslate(double[] homMat2d, double tx, double ty)
    {
        double[] matrix = HomMatFrom(homMat2d);
        if (!double.IsFinite(tx) || !double.IsFinite(ty))
            throw new ArgumentException("Tx 與 Ty 必須是有限數");
        if (NativeCore.TryHomMat2dTranslate(matrix, tx, ty, out double[] native))
            return native;
        matrix[2] += tx;
        matrix[5] += ty;
        for (int i = 0; i < 6; i++)
            matrix[i] = TidyHom(matrix[i]);
        return matrix;
    }

    /// <summary>在矩陣自己的座標系加上平移。</summary>
    /// <remarks>
    /// 局部平移。原理：先平移，再做原來的矩陣，也就是原來的矩陣右乘平移矩陣。影像上 x 是列、y 是行。HomMat2D 要 6 個數，9 個數時忽略最後一列。接近整數的結果會收成整數。
    /// 用途：沿著目前矩陣自己的軸移動。用法：給矩陣與 Tx、Ty。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_translate_local (HomMat2D, 20, 0, HomMat2DTranslate)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="tx">沿局部 x 平移。影像上是列。</param>
    /// <param name="ty">沿局部 y 平移。影像上是行。</param>
    /// <returns>平移後的 6 個數。</returns>
    public static double[] HomMat2dTranslateLocal(double[] homMat2d, double tx, double ty)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (NativeCore.TryHomMat2dTranslateLocal(matrix, tx, ty, out double[] native))
            return native;
        return HomMul(matrix, new[] { 1.0, 0.0, tx, 0.0, 1.0, ty });
    }

    /// <summary>繞一個點旋轉。正角度逆時針。</summary>
    /// <remarks>
    /// 全域旋轉。原理：先做原來的矩陣，再繞固定點 (Px, Py) 旋轉。旋轉矩陣是 [[cos, -sin], [sin, cos]]。用在影像時點的座標是 (列, 行)。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：把既有仿射再轉一個角度。用法：給矩陣、弳度與中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_rotate (HomMat2D, rad(90), 0, 0, HomMat2DRotate)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="phi">角度，弳度。</param>
    /// <param name="px">旋轉中心 x。影像上是列。</param>
    /// <param name="py">旋轉中心 y。影像上是行。</param>
    /// <returns>旋轉後的 6 個數。</returns>
    public static double[] HomMat2dRotate(double[] homMat2d, double phi, double px, double py)
        => HomRotate(homMat2d, phi, px, py, false);

    /// <summary>在局部座標系繞點旋轉。</summary>
    /// <remarks>
    /// 局部旋轉。原理：先繞局部的點旋轉，再做原來的矩陣。正角度逆時針。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：在目前矩陣自己的座標裡旋轉。用法：給矩陣、弳度與中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_rotate_local (HomMat2D, rad(90), 0, 0, HomMat2DRotate)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="phi">角度，弳度。</param>
    /// <param name="px">旋轉中心 x。</param>
    /// <param name="py">旋轉中心 y。</param>
    /// <returns>旋轉後的 6 個數。</returns>
    public static double[] HomMat2dRotateLocal(double[] homMat2d, double phi, double px, double py)
        => HomRotate(homMat2d, phi, px, py, true);

    /// <summary>繞一個點縮放。倍率 0 會失敗。</summary>
    /// <remarks>
    /// 全域縮放。原理：先做原來的矩陣，再繞固定點縮放。用在影像時 Sx 放大列方向、Sy 放大行方向。負倍率會翻轉。任一倍率是 0 會失敗。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：把既有仿射再放大或縮小。用法：給矩陣、兩個倍率與中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_scale (HomMat2D, 2, 2, 0, 0, HomMat2DScale)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="sx">x 倍率。影像上是列。</param>
    /// <param name="sy">y 倍率。影像上是行。</param>
    /// <param name="px">縮放中心 x。</param>
    /// <param name="py">縮放中心 y。</param>
    /// <returns>縮放後的 6 個數。</returns>
    public static double[] HomMat2dScale(double[] homMat2d, double sx, double sy, double px, double py)
        => HomScale(homMat2d, sx, sy, px, py, false);

    /// <summary>在局部座標系繞點縮放。倍率 0 會失敗。</summary>
    /// <remarks>
    /// 局部縮放。原理：先做局部縮放，再做原來的矩陣。任一倍率是 0 會失敗。負倍率會翻轉。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：在目前矩陣自己的座標裡縮放。用法：給矩陣、兩個倍率與中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_scale_local (HomMat2D, 2, 2, 0, 0, HomMat2DScale)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="sx">x 倍率。</param>
    /// <param name="sy">y 倍率。</param>
    /// <param name="px">縮放中心 x。</param>
    /// <param name="py">縮放中心 y。</param>
    /// <returns>縮放後的 6 個數。</returns>
    public static double[] HomMat2dScaleLocal(double[] homMat2d, double sx, double sy, double px, double py)
        => HomScale(homMat2d, sx, sy, px, py, true);

    /// <summary>繞一個點做剪切。</summary>
    /// <remarks>
    /// 全域剪切。原理：Axis 為 x 時，行加上 tan(Theta) 乘上相對列；Axis 為 y 時反過來。先做原來的矩陣，再剪切。Axis 只能是 x 或 y，大小寫不拘。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：把既有仿射再斜切。用法：給矩陣、弳度、軸與中心。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_slant (HomMat2D, rad(10), 'x', 0, 0, HomMat2DSlant)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <param name="theta">傾斜角，弳度。</param>
    /// <param name="axis">x 或 y。</param>
    /// <param name="px">中心 x。</param>
    /// <param name="py">中心 y。</param>
    /// <returns>傾斜後的 6 個數。</returns>
    public static double[] HomMat2dSlant(double[] homMat2d, double theta, string axis, double px, double py)
    {
        double[] matrix = HomMatLoose(homMat2d);
        string direction = MetroToken(axis);
        int code = direction switch
        {
            "x" => 0,
            "y" => 1,
            _ => throw new ArgumentException("Axis 只能是 x 或 y"),
        };
        if (NativeCore.TryHomMat2dSlant(matrix, theta, code, px, py, out double[] native))
            return native;
        double shear = Math.Tan(theta);
        double[] linear = code == 0
            ? new[] { 1.0, 0.0, 0.0, shear, 1.0, 0.0 }
            : new[] { 1.0, shear, 0.0, 0.0, 1.0, 0.0 };
        return HomAround(matrix, linear, px, py, false);
    }

    /// <summary>兩個矩陣相乘。先做右邊，再做左邊。</summary>
    /// <remarks>
    /// 合成。原理：點的新座標是 Left × Right × 點。兩個矩陣都可以是 6 個數或 9 個數，9 個數時忽略最後一列。
    /// 用途：把兩個仿射接成一個。用法：給後套用的矩陣與先套用的矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_compose (HomMat2DLeft, HomMat2DRight, HomMat2DCompose)</code>
    /// </example>
    /// <param name="homMat2dLeft">後套用的矩陣。</param>
    /// <param name="homMat2dRight">先套用的矩陣。</param>
    /// <returns>合成後的 6 個數。</returns>
    public static double[] HomMat2dCompose(double[] homMat2dLeft, double[] homMat2dRight)
    {
        double[] left = HomMatLoose(homMat2dLeft);
        double[] right = HomMatLoose(homMat2dRight);
        if (NativeCore.TryHomMat2dCompose(left, right, out double[] native))
            return native;
        return HomMul(left, right);
    }

    /// <summary>仿射矩陣取反。行列式太接近 0 時會失敗。</summary>
    /// <remarks>
    /// 反矩陣。原理：反矩陣再套用一次就回到原點。3×3 行列式是有限數且絕對值小於 1e-12 時失敗，訊息是「這個矩陣不能反轉」。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：把點從轉換後的座標拉回原來的座標。用法：給矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_invert (HomMat2D, HomMat2DInvert)</code>
    /// </example>
    /// <param name="homMat2d">原本的矩陣，6 個數或 9 個數。</param>
    /// <returns>反矩陣的 6 個數。</returns>
    public static double[] HomMat2dInvert(double[] homMat2d)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (NativeCore.TryHomMat2dInvert(matrix, out double[] native, out bool singular))
            return native;
        if (singular)
            throw new ArgumentException("這個矩陣不能反轉");
        return HomInvert(matrix);
    }

    /// <summary>仿射矩陣左上 2×2 的行列式。</summary>
    /// <remarks>
    /// 行列式。原理：看線性部分的面積倍率。負值表示有翻轉。平移不影響結果。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：判斷仿射有沒有翻轉，以及面積放大多少。用法：給矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_determinant (HomMat2D, Determinant)</code>
    /// </example>
    /// <param name="homMat2d">矩陣，6 個數或 9 個數。</param>
    /// <returns>左上 2×2 的行列式。</returns>
    public static double HomMat2dDeterminant(double[] homMat2d)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (NativeCore.TryHomMat2dDeterminant(matrix, out double native))
            return native;
        return TidyHom(matrix[0] * matrix[4] - matrix[1] * matrix[3]);
    }

    /// <summary>用矩陣轉換影像座標。列是 x、行是 y。</summary>
    /// <remarks>
    /// 點轉換。原理：新列 = 第一列三個數點乘 (列, 行, 1)，新行 = 第二列三個數點乘 (列, 行, 1)。Row 與 Col 可以是一串點。兩個長度不同時，只轉換較短的那一邊，和參考實作的逐對取點相同。空陣列回傳空陣列。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：看一個點或一批點經過仿射後落在哪裡。用法：給矩陣、列與行。
    /// </remarks>
    /// <example>
    /// <code>Vizion.affine_trans_pixel (HomMat2D, 10, 20, RowTrans, ColTrans)</code>
    /// </example>
    /// <param name="homMat2d">矩陣，6 個數或 9 個數。</param>
    /// <param name="rows">列，可以是一個數或一串數。</param>
    /// <param name="cols">行，可以是一個數或一串數。</param>
    /// <returns>轉換後的列與行。</returns>
    public static AffinePixel AffineTransPixel(double[] homMat2d, double[] rows, double[] cols)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (rows == null)
            throw new ArgumentNullException(nameof(rows));
        if (cols == null)
            throw new ArgumentNullException(nameof(cols));
        if (NativeCore.TryAffineTransPixel(matrix, rows, cols, out double[] nativeRows, out double[] nativeCols))
            return new AffinePixel(nativeRows, nativeCols);
        int count = Math.Min(rows.Length, cols.Length);
        var outRows = new double[count];
        var outCols = new double[count];
        for (int i = 0; i < count; i++)
        {
            outRows[i] = TidyHom(matrix[0] * rows[i] + matrix[1] * cols[i] + matrix[2]);
            outCols[i] = TidyHom(matrix[3] * rows[i] + matrix[4] * cols[i] + matrix[5]);
        }
        return new AffinePixel(outRows, outCols);
    }

    static double[] HomRotate(double[] homMat2d, double phi, double px, double py, bool local)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (NativeCore.TryHomMat2dRotate(matrix, phi, px, py, local, out double[] native))
            return native;
        double cosine = Math.Cos(phi);
        double sine = Math.Sin(phi);
        return HomAround(matrix, new[] { cosine, -sine, 0.0, sine, cosine, 0.0 }, px, py, local);
    }

    static double[] HomScale(double[] homMat2d, double sx, double sy, double px, double py, bool local)
    {
        if (sx == 0 || sy == 0)
            throw new ArgumentException("縮放倍率不能是 0");
        double[] matrix = HomMatLoose(homMat2d);
        if (NativeCore.TryHomMat2dScale(matrix, sx, sy, px, py, local, out double[] native))
            return native;
        return HomAround(matrix, new[] { sx, 0.0, 0.0, 0.0, sy, 0.0 }, px, py, local);
    }

    static double[] HomMatLoose(double[] homMat2d)
    {
        if (homMat2d == null)
            throw new ArgumentNullException(nameof(homMat2d));
        double[] nums = homMat2d;
        if (nums.Length == 9)
            nums = nums.Take(6).ToArray();
        if (nums.Length != 6)
            throw new ArgumentException("HomMat2D 需要 6 個數，依序是第一列三個、第二列三個。9 個數時忽略最後一列");
        return (double[])nums.Clone();
    }

    static double[] HomAround(double[] matrix, double[] linear, double px, double py, bool local)
    {
        double[] toOrigin = { 1.0, 0.0, -px, 0.0, 1.0, -py };
        double[] back = { 1.0, 0.0, px, 0.0, 1.0, py };
        double[] piece = HomMul(back, HomMul(linear, toOrigin));
        return local ? HomMul(matrix, piece) : HomMul(piece, matrix);
    }

    static double[] HomMul(double[] left, double[] right)
    {
        double[] a = Hom9(left);
        double[] b = Hom9(right);
        var sum = new double[9];
        for (int row = 0; row < 3; row++)
        {
            for (int col = 0; col < 3; col++)
            {
                double acc = 0.0;
                for (int k = 0; k < 3; k++)
                    acc += a[row * 3 + k] * b[k * 3 + col];
                sum[row * 3 + col] = acc;
            }
        }
        return new[] { TidyHom(sum[0]), TidyHom(sum[1]), TidyHom(sum[2]), TidyHom(sum[3]), TidyHom(sum[4]), TidyHom(sum[5]) };
    }

    static double[] Hom9(double[] matrix)
        => new[] { matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5], 0.0, 0.0, 1.0 };

    static double[] HomInvert(double[] matrix)
    {
        double[] m = Hom9(matrix);
        double det = m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]);
        if (double.IsFinite(det) && Math.Abs(det) < 1e-12)
            throw new ArgumentException("這個矩陣不能反轉");
        double[] inverse =
        {
            (m[4] * m[8] - m[5] * m[7]) / det,
            (m[2] * m[7] - m[1] * m[8]) / det,
            (m[1] * m[5] - m[2] * m[4]) / det,
            (m[5] * m[6] - m[3] * m[8]) / det,
            (m[0] * m[8] - m[2] * m[6]) / det,
            (m[2] * m[3] - m[0] * m[5]) / det,
        };
        for (int i = 0; i < 6; i++)
            inverse[i] = TidyHom(inverse[i]);
        return inverse;
    }

    static double[] HomMatFrom(double[] homMat2d)
    {
        if (homMat2d == null)
            throw new ArgumentNullException(nameof(homMat2d));
        double[] nums = homMat2d;
        if (nums.Length == 9)
            nums = nums.Take(6).ToArray();
        if (nums.Length != 6)
            throw new ArgumentException("HomMat2D 需要 6 個數，依序是第一列三個、第二列三個。9 個數時忽略最後一列");
        var copy = new double[6];
        for (int i = 0; i < 6; i++)
        {
            if (!double.IsFinite(nums[i]))
                throw new ArgumentException("HomMat2D 含有非有限數");
            copy[i] = nums[i];
        }
        return copy;
    }

    static double TidyHom(double value)
    {
        if (double.IsFinite(value) && Math.Abs(value - Math.Round(value, MidpointRounding.ToEven)) < 1e-8)
            return Math.Round(value, MidpointRounding.ToEven);
        return value;
    }

    static int GeomInterpolation(string interpolation)
    {
        return MetroToken(interpolation) switch
        {
            "nearest_neighbor" or "constant" => 0,
            "bilinear" => 1,
            "bicubic" => 2,
            _ => throw new ArgumentException("Interpolation 只能是 nearest_neighbor、bilinear、bicubic 或 constant"),
        };
    }

    static byte[] GeomMask(ImageBuffer image)
    {
        var mask = new byte[image.Width * image.Height];
        Region domain = image.Domain!;
        for (int index = 0; index < domain.Rows.Length; index++)
        {
            int offset = domain.Rows[index] * image.Width + domain.Columns[index];
            for (int step = 0; step < domain.Lengths[index]; step++)
                mask[offset + step] = 255;
        }
        return mask;
    }

    static Region GeomRegion(int width, int height, byte[] mask)
    {
        var rows = new List<int>();
        var columns = new List<int>();
        var lengths = new List<int>();
        for (int row = 0; row < height; row++)
        {
            int column = 0;
            while (column < width)
            {
                while (column < width && mask[row * width + column] == 0)
                    column++;
                int start = column;
                while (column < width && mask[row * width + column] != 0)
                    column++;
                if (column > start)
                {
                    rows.Add(row);
                    columns.Add(start);
                    lengths.Add(column - start);
                }
            }
        }
        return new Region(width, height, rows.ToArray(), columns.ToArray(), lengths.ToArray());
    }

    static void MirrorManaged(byte[] src, int width, int height, int channels, int mode, byte[] dst)
    {
        if (mode == 2)
        {
            for (int row = 0; row < height; row++)
            {
                for (int column = 0; column < width; column++)
                {
                    int from = (row * width + column) * channels;
                    int to = (column * height + row) * channels;
                    for (int channel = 0; channel < channels; channel++)
                        dst[to + channel] = src[from + channel];
                }
            }
            return;
        }
        for (int row = 0; row < height; row++)
        {
            int sourceRow = mode == 0 ? height - 1 - row : row;
            for (int column = 0; column < width; column++)
            {
                int sourceColumn = mode == 1 ? width - 1 - column : column;
                int from = (sourceRow * width + sourceColumn) * channels;
                int to = (row * width + column) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = src[from + channel];
            }
        }
    }

    static void RotateManaged(byte[] src, int width, int height, int channels, double phi, int interp, byte[] dst)
    {
        double degrees = phi * 180.0 / Math.PI;
        double angle = degrees * Math.PI / 180.0;
        double alpha = Math.Cos(angle);
        double beta = Math.Sin(angle);
        double cx = width / 2.0;
        double cy = height / 2.0;
        double[] matrix =
        {
            alpha, beta, (1.0 - alpha) * cx - beta * cy,
            -beta, alpha, beta * cx + (1.0 - alpha) * cy,
        };
        if (interp == 2)
        {
            WarpCubicManaged(src, width, height, channels, matrix, dst);
            return;
        }
        float[] inverse = InvertAffine(matrix);
        if (interp == 0)
            WarpNearestManaged(src, width, height, channels, inverse, dst);
        else
            WarpLinearManaged(src, width, height, channels, inverse, dst);
    }

    static float[] InvertAffine(double[] matrix)
    {
        double det = matrix[0] * matrix[4] - matrix[1] * matrix[3];
        double scale = det != 0.0 ? 1.0 / det : 0.0;
        double a11 = matrix[4] * scale;
        double a12 = -matrix[1] * scale;
        double a21 = -matrix[3] * scale;
        double a22 = matrix[0] * scale;
        return new[]
        {
            (float)a11, (float)a12, (float)(-a11 * matrix[2] - a12 * matrix[5]),
            (float)a21, (float)a22, (float)(-a21 * matrix[2] - a22 * matrix[5]),
        };
    }

    static void WarpNearestManaged(byte[] src, int width, int height, int channels, float[] inverse, byte[] dst)
    {
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float sx = column * inverse[0] + row * inverse[1] + inverse[2];
                float sy = column * inverse[3] + row * inverse[4] + inverse[5];
                int ix = (int)Math.Round(sx, MidpointRounding.ToEven);
                int iy = (int)Math.Round(sy, MidpointRounding.ToEven);
                int to = (row * width + column) * channels;
                if (ix < 0 || iy < 0 || ix >= width || iy >= height)
                {
                    for (int channel = 0; channel < channels; channel++)
                        dst[to + channel] = 0;
                }
                else
                {
                    int from = (iy * width + ix) * channels;
                    for (int channel = 0; channel < channels; channel++)
                        dst[to + channel] = src[from + channel];
                }
            }
        }
    }

    static void WarpLinearManaged(byte[] src, int width, int height, int channels, float[] inverse, byte[] dst)
    {
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float sx = column * inverse[0] + row * inverse[1] + inverse[2];
                float sy = column * inverse[3] + row * inverse[4] + inverse[5];
                int x0 = (int)MathF.Floor(sx);
                int y0 = (int)MathF.Floor(sy);
                float ax = sx - x0;
                float ay = sy - y0;
                int to = (row * width + column) * channels;
                for (int channel = 0; channel < channels; channel++)
                {
                    float acc = 0;
                    for (int dy = 0; dy <= 1; dy++)
                    {
                        float wy = dy == 1 ? ay : 1f - ay;
                        for (int dx = 0; dx <= 1; dx++)
                        {
                            float wx = dx == 1 ? ax : 1f - ax;
                            int yy = y0 + dy;
                            int xx = x0 + dx;
                            if (yy >= 0 && xx >= 0 && yy < height && xx < width)
                                acc += wy * wx * src[(yy * width + xx) * channels + channel];
                        }
                    }
                    dst[to + channel] = SatByte(acc);
                }
            }
        }
    }

    static void WarpCubicManaged(byte[] src, int width, int height, int channels, double[] matrix, byte[] dst)
    {
        double det = matrix[0] * matrix[4] - matrix[1] * matrix[3];
        if (Math.Abs(det) < 1e-12)
        {
            Array.Clear(dst);
            return;
        }
        double i00 = matrix[4] / det;
        double i01 = -matrix[1] / det;
        double i10 = -matrix[3] / det;
        double i11 = matrix[0] / det;
        var sampled = new double[channels];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                double deltaCol = column - matrix[2];
                double deltaRow = row - matrix[5];
                double srcCol = i00 * deltaCol + i01 * deltaRow;
                double srcRow = i10 * deltaCol + i11 * deltaRow;
                SampleKeys(src, width, height, channels, srcRow, srcCol, true, sampled);
                int to = (row * width + column) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = ClipByte(Math.Round(sampled[channel], MidpointRounding.ToEven));
            }
        }
    }

    static void ZoomManaged(byte[] src, int srcWidth, int srcHeight, int channels, int dstWidth, int dstHeight, int interp, byte[] dst)
    {
        if (interp == 0)
            ZoomNearestManaged(src, srcWidth, srcHeight, channels, dstWidth, dstHeight, dst);
        else if (interp == 1)
            ZoomLinearManaged(src, srcWidth, srcHeight, channels, dstWidth, dstHeight, dst);
        else
            ZoomCubicManaged(src, srcWidth, srcHeight, channels, dstWidth, dstHeight, dst);
    }

    static void ZoomNearestManaged(byte[] src, int srcWidth, int srcHeight, int channels, int dstWidth, int dstHeight, byte[] dst)
    {
        double ifx = 1.0 / ((double)dstWidth / srcWidth);
        double ify = 1.0 / ((double)dstHeight / srcHeight);
        for (int row = 0; row < dstHeight; row++)
        {
            int sy = (int)Math.Floor(row * ify);
            if (sy > srcHeight - 1)
                sy = srcHeight - 1;
            for (int column = 0; column < dstWidth; column++)
            {
                int sx = (int)Math.Floor(column * ifx);
                if (sx > srcWidth - 1)
                    sx = srcWidth - 1;
                int from = (sy * srcWidth + sx) * channels;
                int to = (row * dstWidth + column) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = src[from + channel];
            }
        }
    }

    static void ZoomLinearManaged(byte[] src, int srcWidth, int srcHeight, int channels, int dstWidth, int dstHeight, byte[] dst)
    {
        double scaleX = (double)srcWidth / dstWidth;
        double scaleY = (double)srcHeight / dstHeight;
        if (Math.Abs(scaleX - 2.0) < 2.3e-16 && Math.Abs(scaleY - 2.0) < 2.3e-16 && dstWidth * 2 == srcWidth && dstHeight * 2 == srcHeight)
        {
            for (int row = 0; row < dstHeight; row++)
            {
                for (int column = 0; column < dstWidth; column++)
                {
                    for (int channel = 0; channel < channels; channel++)
                    {
                        int sum = src[((row * 2) * srcWidth + column * 2) * channels + channel]
                            + src[((row * 2) * srcWidth + column * 2 + 1) * channels + channel]
                            + src[((row * 2 + 1) * srcWidth + column * 2) * channels + channel]
                            + src[((row * 2 + 1) * srcWidth + column * 2 + 1) * channels + channel];
                        dst[(row * dstWidth + column) * channels + channel] = SatByte(sum * 0.25f);
                    }
                }
            }
            return;
        }
        int width = dstWidth * channels;
        var xofs = new int[width];
        var ialpha = new short[width * 2];
        int xmax = dstWidth;
        for (int dx = 0; dx < dstWidth; dx++)
        {
            float fx = (float)((dx + 0.5) * scaleX - 0.5);
            int sx = (int)MathF.Floor(fx);
            fx -= sx;
            if (sx < 0)
            {
                fx = 0;
                sx = 0;
            }
            if (sx + 1 >= srcWidth)
            {
                if (dx < xmax)
                    xmax = dx;
                if (sx >= srcWidth - 1)
                {
                    fx = 0;
                    sx = srcWidth - 1;
                }
            }
            for (int channel = 0; channel < channels; channel++)
            {
                int slot = dx * channels + channel;
                xofs[slot] = sx * channels + channel;
                ialpha[slot * 2] = SatShort((1f - fx) * 2048f);
                ialpha[slot * 2 + 1] = SatShort(fx * 2048f);
            }
        }
        var row0 = new int[width];
        var row1 = new int[width];
        for (int dy = 0; dy < dstHeight; dy++)
        {
            float fy = (float)((dy + 0.5) * scaleY - 0.5);
            int sy = (int)MathF.Floor(fy);
            fy -= sy;
            short b0 = SatShort((1f - fy) * 2048f);
            short b1 = SatShort(fy * 2048f);
            int sy1 = sy + 1;
            if (sy < 0) sy = 0;
            if (sy > srcHeight - 1) sy = srcHeight - 1;
            if (sy1 < 0) sy1 = 0;
            if (sy1 > srcHeight - 1) sy1 = srcHeight - 1;
            for (int index = 0; index < width; index++)
            {
                int sx = xofs[index];
                int line0 = sy * srcWidth * channels;
                int line1 = sy1 * srcWidth * channels;
                if (index < xmax * channels)
                {
                    int sx1 = sx + channels;
                    if (sx1 >= srcWidth * channels)
                        sx1 = sx;
                    row0[index] = src[line0 + sx] * ialpha[index * 2] + src[line0 + sx1] * ialpha[index * 2 + 1];
                    row1[index] = src[line1 + sx] * ialpha[index * 2] + src[line1 + sx1] * ialpha[index * 2 + 1];
                }
                else
                {
                    row0[index] = src[line0 + sx] * 2048;
                    row1[index] = src[line1 + sx] * 2048;
                }
            }
            for (int index = 0; index < width; index++)
            {
                int value = ((b0 * (row0[index] >> 4)) >> 16) + ((b1 * (row1[index] >> 4)) >> 16);
                dst[dy * width + index] = (byte)((value + 2) >> 2);
            }
        }
    }

    static void ZoomCubicManaged(byte[] src, int srcWidth, int srcHeight, int channels, int dstWidth, int dstHeight, byte[] dst)
    {
        var sampled = new double[channels];
        for (int row = 0; row < dstHeight; row++)
        {
            double srcRow = (row + 0.5) * srcHeight / dstHeight - 0.5;
            for (int column = 0; column < dstWidth; column++)
            {
                double srcCol = (column + 0.5) * srcWidth / dstWidth - 0.5;
                SampleKeys(src, srcWidth, srcHeight, channels, srcRow, srcCol, false, sampled);
                int to = (row * dstWidth + column) * channels;
                for (int channel = 0; channel < channels; channel++)
                    dst[to + channel] = ClipByte(Math.Round(sampled[channel], MidpointRounding.ToEven));
            }
        }
    }

    static void SampleKeys(byte[] src, int width, int height, int channels, double row, double col, bool constantBorder, double[] sampled)
    {
        Array.Clear(sampled);
        int row0 = (int)Math.Floor(row);
        int col0 = (int)Math.Floor(col);
        for (int rowOffset = -1; rowOffset <= 2; rowOffset++)
        {
            double rowWeight = CubicWeight(rowOffset - (row - row0));
            int rawRow = row0 + rowOffset;
            int rowIndex = rawRow < 0 ? 0 : (rawRow >= height ? height - 1 : rawRow);
            for (int colOffset = -1; colOffset <= 2; colOffset++)
            {
                double colWeight = CubicWeight(colOffset - (col - col0));
                int rawCol = col0 + colOffset;
                int colIndex = rawCol < 0 ? 0 : (rawCol >= width ? width - 1 : rawCol);
                double weight = rowWeight * colWeight;
                if (constantBorder && (rawRow < 0 || rawRow >= height || rawCol < 0 || rawCol >= width))
                    weight = 0;
                int pixel = (rowIndex * width + colIndex) * channels;
                for (int channel = 0; channel < channels; channel++)
                    sampled[channel] += src[pixel + channel] * weight;
            }
        }
    }

    static double CubicWeight(double offset)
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

    static short SatShort(float value)
    {
        int rounded = value >= 0 ? (int)Math.Floor(value + 0.5f) : (int)Math.Ceiling(value - 0.5f);
        if (rounded < short.MinValue)
            return short.MinValue;
        if (rounded > short.MaxValue)
            return short.MaxValue;
        return (short)rounded;
    }

    static byte SatByte(float value)
    {
        int rounded = value >= 0 ? (int)Math.Floor(value + 0.5f) : (int)Math.Ceiling(value - 0.5f);
        if (rounded < 0)
            return 0;
        if (rounded > 255)
            return 255;
        return (byte)rounded;
    }

    static byte ClipByte(double value)
    {
        if (value < 0)
            return 0;
        if (value > 255)
            return 255;
        return (byte)value;
    }
}
