namespace Vizion;

public static partial class Operators
{
    /// <summary>把仿射矩陣拆成縮放、旋轉、剪切與平移。</summary>
    /// <remarks>
    /// 仿射分解。原理：Sy 是第二行向量的長度。Phi 由這個向量決定，範圍是 atan2 的 (-π, π]。Sx 是第一行投影到旋轉後 x 軸的長度，有翻轉時可以是負的。Theta 是 atan，範圍在 (-π/2, π/2)。Tx、Ty 就是矩陣的平移。重建順序是先縮放、再沿 x 剪切、再旋轉、最後平移。x 是列、y 是行。Sy 或 Sx 的絕對值小於 1e-12 時失敗。HomMat2D 要 6 個數，9 個數時忽略最後一列。
    /// 用途：從矩陣讀出倍率、角度與平移。用法：給仿射矩陣。
    /// </remarks>
    /// <example>
    /// <code>Vizion.hom_mat2d_to_affine_par (HomMat2D, Sx, Sy, Phi, Theta, Tx, Ty)</code>
    /// </example>
    /// <param name="homMat2d">仿射矩陣。</param>
    /// <returns>Sx、Sy、Phi、Theta、Tx、Ty。</returns>
    public static double[] HomMat2dToAffinePar(double[] homMat2d)
    {
        double[] matrix = HomMatLoose(homMat2d);
        if (NativeCore.TryHomMat2dToAffinePar(matrix, out double[] native, out bool degenerate))
            return native;
        if (degenerate)
            throw AffineParError(matrix);
        return AffineParManaged(matrix);
    }

    /// <summary>把極座標影像還原成直角座標。</summary>
    /// <remarks>
    /// 極座標還原。原理：每個輸出像素先算相對中心的半徑與角度。角度 0 朝右，正角度在畫面上順時針。角度落在起始角外側時，依角度範圍的正負加減 2π。極座標行 = (角度 − 起始角) / 角度範圍 × 極座標寬，列 = (半徑 − 起始半徑) / 半徑範圍 × 極座標高，先在雙精度算再收成單精度。nearest_neighbor 與 constant 取最近像素，bilinear 用四點，bicubic 用 OpenCV 的 Keys 係數 a = -0.75。影像外補 0。寬或高小於 1，或角度、半徑範圍接近 0 時失敗。有定義域時，定義域用最近鄰重取樣；還原後的像素不因定義域被清掉。
    /// 用途：把展開後的圓環或扇形放回原來的位置。用法：給極座標影像、中心、角度範圍、半徑範圍、輸出寬高與內插。
    /// </remarks>
    /// <example>
    /// <code>Vizion.polar_trans_image_inv (PolarImage, XYTransImage, 30, 40, 0, rad(360), 0, 20, 80, 60, 'nearest_neighbor')</code>
    /// </example>
    /// <param name="image">極座標影像。</param>
    /// <param name="row">極座標中心列。</param>
    /// <param name="column">極座標中心行。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleEnd">結束角，弳度。</param>
    /// <param name="radiusStart">內半徑。</param>
    /// <param name="radiusEnd">外半徑。</param>
    /// <param name="width">還原後的寬度。</param>
    /// <param name="height">還原後的高度。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <returns>還原後的影像。</returns>
    public static ImageBuffer PolarTransImageInv(
        ImageBuffer image, double row, double column, double angleStart, double angleEnd,
        double radiusStart, double radiusEnd, int width, int height, string interpolation)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        if (Math.Abs(angleEnd - angleStart) < 1e-12 || Math.Abs(radiusEnd - radiusStart) < 1e-12)
            throw new ArgumentException("角度或半徑的範圍不能是 0");
        int interp = GeomInterpolation(interpolation);
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryPolarTransImageInv(image.Pixels, image.Width, image.Height, image.Channels, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, interp, pixels, out bool flat))
        {
            if (flat)
                throw new ArgumentException("角度或半徑的範圍不能是 0");
            PolarInvManaged(image.Pixels, image.Width, image.Height, image.Channels, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, interp, pixels);
        }
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] warped = new byte[width * height];
            if (!NativeCore.TryPolarTransImageInv(mask, image.Width, image.Height, 1, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, 0, warped, out _))
                PolarInvManaged(mask, image.Width, image.Height, 1, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, 0, warped);
            for (int i = 0; i < warped.Length; i++)
                warped[i] = warped[i] > 0 ? (byte)255 : (byte)0;
            domain = GeomRegion(width, height, warped);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

    /// <summary>循環平移影像。</summary>
    /// <remarks>
    /// 循環平移。原理：列與行位移先依銀行家捨入收成整數，剛好在 .5 時取偶數。正的列往下，正的行往右。超出邊界的像素從對面捲回來。定義域一起移。位移 0 時影像不變。這條路徑只搬整數像素，灰階用 SSE2 或 AVX2 搬列，多通道走純量。
    /// 用途：把影像在畫布上捲動。用法：給影像、列位移與行位移。
    /// </remarks>
    /// <example>
    /// <code>Vizion.shift_image (Image, ImageShifted, 5, 2)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="row">列位移，正值往下。會先收成整數。</param>
    /// <param name="column">行位移，正值往右。會先收成整數。</param>
    /// <returns>循環平移後的影像。</returns>
    public static ImageBuffer ShiftImage(ImageBuffer image, double row, double column)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int drow = (int)Math.Round(row, MidpointRounding.ToEven);
        int dcol = (int)Math.Round(column, MidpointRounding.ToEven);
        byte[] pixels = new byte[image.Pixels.Length];
        if (!NativeCore.TryShiftImage(image.Pixels, image.Width, image.Height, image.Channels, drow, dcol, pixels))
            ShiftManaged(image.Pixels, image.Width, image.Height, image.Channels, drow, dcol, pixels);
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] moved = new byte[mask.Length];
            if (!NativeCore.TryShiftImage(mask, image.Width, image.Height, 1, drow, dcol, moved))
                ShiftManaged(mask, image.Width, image.Height, 1, drow, dcol, moved);
            domain = GeomRegion(image.Width, image.Height, moved);
        }
        return ImageBuffer.Wrap(image.Width, image.Height, image.Channels, pixels, domain);
    }

    /// <summary>幫影像補邊。</summary>
    /// <remarks>
    /// 補邊。原理：四邊列數與行數先收成整數，不能是負的。constant 用同一個灰階，灰階先銀行家捨入再夾到 0 到 255，彩色每個通道都填這個值。mirror 以邊緣為鏡面，不重複邊緣那一點，任一側補邊不能大於或等於該方向的影像長度。cyclic 從對面捲過來。補完的定義域是整張新影像。灰階 constant 填值與內部搬移可走 SSE2 或 AVX2；mirror 與 cyclic 的來源索引不連續，固定走純量。
    /// 用途：在濾波或比對前加大畫布。用法：給影像、四邊寬度、灰階與模式。
    /// </remarks>
    /// <example>
    /// <code>Vizion.pad_image (Image, ImagePadded, 1, 0, 0, 0, 0, 'constant')</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="top">上方列數。</param>
    /// <param name="left">左方行數。</param>
    /// <param name="bottom">下方列數。</param>
    /// <param name="right">右方行數。</param>
    /// <param name="gray">constant 時的灰階。</param>
    /// <param name="mode">constant、mirror 或 cyclic。</param>
    /// <returns>補邊後的影像。</returns>
    public static ImageBuffer PadImage(ImageBuffer image, double top, double left, double bottom, double right, double gray, string mode)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        int above = WholePixel(top);
        int before = WholePixel(left);
        int below = WholePixel(bottom);
        int after = WholePixel(right);
        if (above < 0 || before < 0 || below < 0 || after < 0)
            throw new ArgumentException("補邊不能是負的");
        int kind = PadMode(mode);
        if (kind == 1 && (above >= image.Height || below >= image.Height || before >= image.Width || after >= image.Width))
            throw new ArgumentException("鏡射補邊不能比影像本身還長");
        int fill = PadGray(gray);
        if (!NativeCore.TryPadImage(image.Pixels, image.Width, image.Height, image.Channels, above, before, below, after, fill, kind, out byte[] pixels, out int width, out int height, out bool tooLong))
        {
            if (tooLong)
                throw new ArgumentException("鏡射補邊不能比影像本身還長");
            PadManaged(image.Pixels, image.Width, image.Height, image.Channels, above, before, below, after, fill, kind, out pixels, out width, out height);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, null);
    }

    /// <summary>用仿射矩陣把影像轉到指定大小。</summary>
    /// <remarks>
    /// 指定尺寸的仿射取樣。原理：和 affine_trans_image 同一套矩陣，x 是列、y 是行。輸出寬高由參數決定，轉出去的部分切掉，不足的地方補 0。nearest_neighbor 與 constant 取最近像素，bilinear 用四點，bicubic 用 Keys 係數 a = -0.5。寬或高小於 1 時失敗。bicubic 遇到矩陣把影像壓成一條線時失敗。有定義域時，定義域用最近鄰一起轉，定義域外的像素清成 0。取樣點隨像素改變，原生實作走純量。
    /// 用途：依矩陣把影像放到固定大小的畫布上。用法：給影像、矩陣、內插與輸出寬高。
    /// </remarks>
    /// <example>
    /// <code>Vizion.affine_trans_image_size (Image, ImageAffineTrans, HomMat2D, 'nearest_neighbor', 4, 4)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="homMat2d">仿射矩陣。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <param name="width">輸出寬度。</param>
    /// <param name="height">輸出高度。</param>
    /// <returns>轉換後的影像。</returns>
    public static ImageBuffer AffineTransImageSize(ImageBuffer image, double[] homMat2d, string interpolation, int width, int height)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        double[] matrix = HomMatLoose(homMat2d);
        int interp = GeomInterpolation(interpolation);
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryAffineTransImageSize(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, width, height, pixels, out bool flat))
        {
            if (flat)
                throw new ArgumentException("這個仿射把影像壓成一條線，沒辦法取樣");
            WarpAffineSizeManaged(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, width, height, pixels);
        }
        Region? domain = null;
        if (image.Domain != null)
        {
            byte[] mask = GeomMask(image);
            byte[] warped = new byte[width * height];
            if (!NativeCore.TryAffineTransImageSize(mask, image.Width, image.Height, 1, matrix, 0, width, height, warped, out _))
                WarpAffineSizeManaged(mask, image.Width, image.Height, 1, matrix, 0, width, height, warped);
            for (int i = 0; i < warped.Length; i++)
            {
                warped[i] = warped[i] > 0 ? (byte)255 : (byte)0;
                if (warped[i] != 0)
                    continue;
                int offset = i * image.Channels;
                for (int channel = 0; channel < image.Channels; channel++)
                    pixels[offset + channel] = 0;
            }
            domain = GeomRegion(width, height, warped);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, domain);
    }

    /// <summary>把一張圖的矩形貼進指定位置。</summary>
    /// <remarks>
    /// 依偏移貼圖。原理：來源矩形含上下左右邊界。先做一張指定寬高的黑圖，再把矩形貼到 OffsetRow、OffsetCol。偏移可以是負的，這時從矩形內部開始貼。超出大圖的部分切掉。沒貼到的地方是 0。來源矩形座標不正確或超出影像時失敗。寬或高小於 1 時失敗。貼完不保留定義域。灰階填黑與矩形搬移可走 SSE2 或 AVX2，多通道走純量。
    /// 用途：把小圖放到大圖的指定位置。用法：給影像、目標位置、來源矩形與大圖寬高。
    /// </remarks>
    /// <example>
    /// <code>Vizion.tile_images_offset (Image, TiledImage, 1, 2, 0, 0, 1, 1, 4, 4)</code>
    /// </example>
    /// <param name="image">要貼上的影像。</param>
    /// <param name="offsetRow">貼到大圖的列。</param>
    /// <param name="offsetCol">貼到大圖的行。</param>
    /// <param name="row1">來源上。</param>
    /// <param name="column1">來源左。</param>
    /// <param name="row2">來源下。</param>
    /// <param name="column2">來源右。</param>
    /// <param name="width">大圖寬度。</param>
    /// <param name="height">大圖高度。</param>
    /// <returns>拼好的大圖。</returns>
    public static ImageBuffer TileImagesOffset(
        ImageBuffer image, int offsetRow, int offsetCol, int row1, int column1, int row2, int column2, int width, int height)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        if (row2 < row1 || column2 < column1)
            throw new ArgumentException("來源矩形座標不正確");
        if (row1 < 0 || column1 < 0 || row2 >= image.Height || column2 >= image.Width)
            throw new ArgumentException("來源矩形超出影像");
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryTileImagesOffset(image.Pixels, image.Width, image.Height, image.Channels, offsetRow, offsetCol, row1, column1, row2, column2, width, height, pixels, out bool bad))
        {
            if (bad)
                throw new ArgumentException("來源矩形超出影像");
            TileManaged(image.Pixels, image.Width, image.Height, image.Channels, offsetRow, offsetCol, row1, column1, row2, column2, width, height, pixels);
        }
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, null);
    }

    /// <summary>用投影矩陣把影像轉到指定大小。</summary>
    /// <remarks>
    /// 指定尺寸的投影取樣。原理：和 projective_trans_pixel 同一套矩陣。6 個數補成仿射。輸出寬高由參數決定，轉出去的部分切掉，不足的地方補 0。每個輸出像素用反矩陣回到來源。權重接近 0 的像素補 0。矩陣不能反轉時整張補 0。nearest_neighbor 與 constant 取最近像素，bilinear 用四點，bicubic 用 OpenCV 的 Keys 係數 a = -0.75。寬或高小於 1 時失敗。這條路徑不保留定義域。取樣點隨像素改變，原生實作走純量。
    /// 用途：依透視矩陣把影像放到固定大小的畫布上。用法：給影像、矩陣、內插與輸出寬高。
    /// </remarks>
    /// <example>
    /// <code>Vizion.projective_trans_image_size (Image, TransImage, HomMat2D, 'nearest_neighbor', 4, 4)</code>
    /// </example>
    /// <param name="image">輸入影像。</param>
    /// <param name="homMat2d">投影矩陣。</param>
    /// <param name="interpolation">nearest_neighbor、bilinear、bicubic 或 constant。</param>
    /// <param name="width">輸出寬度。</param>
    /// <param name="height">輸出高度。</param>
    /// <returns>轉換後的影像。</returns>
    public static ImageBuffer ProjectiveTransImageSize(ImageBuffer image, double[] homMat2d, string interpolation, int width, int height)
    {
        if (image == null)
            throw new ArgumentNullException(nameof(image));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        double[] matrix = ProjFrom(homMat2d);
        int interp = GeomInterpolation(interpolation);
        byte[] pixels = new byte[width * height * image.Channels];
        if (!NativeCore.TryProjectiveTransImageSize(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, width, height, pixels))
            WarpProjSizeManaged(image.Pixels, image.Width, image.Height, image.Channels, matrix, interp, width, height, pixels);
        return ImageBuffer.Wrap(width, height, image.Channels, pixels, null);
    }

    /// <summary>用兩個點和兩個角度建立剛性變換。</summary>
    /// <remarks>
    /// 點角剛體。原理：旋轉角是 Angle2 減 Angle1，單位是弳度。矩陣是 [[cos, −sin], [sin, cos]]，正角度在 x 向右、y 向下的座標裡逆時針。平移讓起點經過旋轉後落到終點。座標和 HomMat2D 一樣，x 是列、y 是行。角度或座標是 NaN 時，結果跟著是非有限數。
    /// 用途：已知兩處位置與方向時建立剛體。用法：給起點、起點角、終點與終點角。
    /// </remarks>
    /// <example>
    /// <code>Vizion.vector_angle_to_rigid (10, 0, 0, 0, 10, rad(90), HomMat2D)</code>
    /// </example>
    /// <param name="row1">起點列。</param>
    /// <param name="column1">起點行。</param>
    /// <param name="angle1">起點方向，弳度。</param>
    /// <param name="row2">終點列。</param>
    /// <param name="column2">終點行。</param>
    /// <param name="angle2">終點方向，弳度。</param>
    /// <returns>剛性變換的 6 個數。</returns>
    public static double[] VectorAngleToRigid(double row1, double column1, double angle1, double row2, double column2, double angle2)
    {
        if (NativeCore.TryVectorAngleToRigid(row1, column1, angle1, row2, column2, angle2, out double[] native))
            return native;
        return VectorAngleManaged(row1, column1, angle1, row2, column2, angle2);
    }

    /// <summary>建立姿態。</summary>
    /// <remarks>
    /// 姿態建立。原理：旋轉順序是 Rx×Ry×Rz，角度單位是弳度。這版只做 gba。Rp+T 直接使用給定平移。R(p-T) 先把平移改成旋轉之後的等效平移。coordinate_system 存的是點變換的反變換，角度也跟著重拆。存下來的型別碼一律是 0，也就是 Rp+T、point。輸出 7 個數：Tx、Ty、Tz、Rx、Ry、Rz、型別。OrderOfTransform 只能是 Rp+T 或 R(p-T)，ViewOfTransform 只能是 point 或 coordinate_system。萬向節鎖時 Ry 接近 ±π/2，Rx 記成 0，Rz 改由矩陣的其他元素決定。
    /// 用途：把平移與旋轉收成後續三維運算使用的姿態。用法：給平移、旋轉與三種順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.create_pose (0, 0, 0, 0, 0, rad(90), 'Rp+T', 'gba', 'point', Pose)</code>
    /// </example>
    /// <param name="tx">平移 x。</param>
    /// <param name="ty">平移 y。</param>
    /// <param name="tz">平移 z。</param>
    /// <param name="rx">繞 x 的角度，弳度。</param>
    /// <param name="ry">繞 y 的角度，弳度。</param>
    /// <param name="rz">繞 z 的角度，弳度。</param>
    /// <param name="orderOfTransform">Rp+T 或 R(p-T)。</param>
    /// <param name="orderOfRotation">這版只做 gba。</param>
    /// <param name="viewOfTransform">point 或 coordinate_system。</param>
    /// <returns>七個數的姿態。</returns>
    public static double[] CreatePose(
        double tx, double ty, double tz, double rx, double ry, double rz,
        string orderOfTransform, string orderOfRotation, string viewOfTransform)
    {
        PoseCodes(orderOfTransform, orderOfRotation, viewOfTransform, out int order, out int rotation, out int view);
        if (NativeCore.TryCreatePose(tx, ty, tz, rx, ry, rz, order, rotation, view, out double[] native))
            return native;
        return CreatePoseManaged(tx, ty, tz, rx, ry, rz, order, view);
    }

    /// <summary>轉換姿態的表示法。</summary>
    /// <remarks>
    /// 姿態換型。原理：輸入必須是型別碼 0。先依 gba 重建旋轉。轉成 coordinate_system 時改存反變換，型別碼是 2。轉成 R(p-T) 時把平移改回旋轉前的量，型別碼是 1。Rp+T 加 point 仍是 0。這版只做 gba，角度單位是弳度。Pose 必須剛好 7 個數。萬向節鎖時用與建立姿態相同的拆角規則。
    /// 用途：在點變換與座標系變換、兩種平移寫法之間轉換。用法：給姿態與目標順序。
    /// </remarks>
    /// <example>
    /// <code>Vizion.convert_pose_type (Pose, 'Rp+T', 'gba', 'point', PoseOut)</code>
    /// </example>
    /// <param name="pose">原本的姿態，必須是型別碼 0。</param>
    /// <param name="orderOfTransform">要轉成的平移順序。</param>
    /// <param name="orderOfRotation">這版只做 gba。</param>
    /// <param name="viewOfTransform">point 或 coordinate_system。</param>
    /// <returns>轉換後的姿態。</returns>
    public static double[] ConvertPoseType(double[] pose, string orderOfTransform, string orderOfRotation, string viewOfTransform)
    {
        if (pose == null)
            throw new ArgumentNullException(nameof(pose));
        if (pose.Length != 7)
            throw new ArgumentException("Pose 需要 7 個數：Tx、Ty、Tz、Rx、Ry、Rz、型別");
        if ((int)Math.Round(pose[6], MidpointRounding.ToEven) != 0)
            throw new ArgumentException("輸入的 Pose 必須是型別碼 0。請先用 create_pose 正規化。");
        PoseCodes(orderOfTransform, orderOfRotation, viewOfTransform, out int order, out int rotation, out int view);
        if (NativeCore.TryConvertPoseType(pose, order, rotation, view, out double[] native, out bool bad))
            return native;
        if (bad)
            throw new ArgumentException("輸入的 Pose 必須是型別碼 0。請先用 create_pose 正規化。");
        return ConvertPoseManaged(pose, order, view);
    }

    static ArgumentException AffineParError(double[] matrix)
    {
        double scaleY = Math.Sqrt(matrix[1] * matrix[1] + matrix[4] * matrix[4]);
        if (scaleY < 1e-12)
            return new ArgumentException("這個矩陣的 y 倍率是 0，不能拆開");
        return new ArgumentException("這個矩陣的 x 倍率是 0，不能拆開");
    }

    static int WholePixel(double value) => (int)Math.Round(value, MidpointRounding.ToEven);

    static int PadGray(double gray)
    {
        int fill = (int)Math.Round(gray, MidpointRounding.ToEven);
        if (fill < 0)
            return 0;
        if (fill > 255)
            return 255;
        return fill;
    }

    static int PadMode(string mode)
    {
        return MetroToken(mode) switch
        {
            "constant" => 0,
            "mirror" => 1,
            "cyclic" => 2,
            _ => throw new ArgumentException("Mode 只能是 constant、mirror 或 cyclic"),
        };
    }

    static void PoseCodes(string orderOfTransform, string orderOfRotation, string viewOfTransform, out int order, out int rotation, out int view)
    {
        string kind = PoseToken(orderOfTransform);
        string axes = PoseToken(orderOfRotation);
        string which = PoseToken(viewOfTransform);
        if (kind != "Rp+T" && kind != "R(p-T)")
            throw new ArgumentException("OrderOfTransform 只能是 Rp+T 或 R(p-T)");
        if (!string.Equals(axes, "gba", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("OrderOfRotation 這版只做 gba");
        if (which != "point" && which != "coordinate_system")
            throw new ArgumentException("ViewOfTransform 只能是 point 或 coordinate_system");
        order = kind == "R(p-T)" ? 1 : 0;
        rotation = 0;
        view = which == "coordinate_system" ? 1 : 0;
    }

    static string PoseToken(string value) => (value ?? "").Trim().Trim('\'').Trim('"');
}
