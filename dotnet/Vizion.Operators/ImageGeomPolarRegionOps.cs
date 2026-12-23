namespace Vizion;

public static partial class Operators
{
    /// <summary>把區域展開成極座標。</summary>
    /// <remarks>
    /// 區域極座標展開。原理：取樣方式和 polar_trans_image_ext 相同。寬是角度方向的取樣數，高是半徑方向的取樣數。角度與半徑用 endpoint=False 的單精度等分，最後一個取樣不到結束值。角度 0 朝右，正角度順時針。每個輸出像素回到直角座標後取最近鄰，畫布外當成背景。每個物件各自展開，展開後沒有前景的物件會丟掉。空區域得到空的物件集合，輸出尺寸仍是 Width 與 Height。寬高至少要 1。中心、角度或半徑不是有限數時，取樣落到畫布外，結果通常是空區域。這條路徑逐像素取樣，固定走純量。
    /// 用途：把環形或扇形區域拉成以角度為寬、半徑為高的長條。用法：給區域、中心、角度範圍、半徑範圍與輸出寬高。
    /// </remarks>
    /// <example>
    /// <code>Vizion.polar_trans_region (Region, RegionPolar, 30, 40, 0, rad(360), 0, 20, 40, 20)</code>
    /// </example>
    /// <param name="regions">輸入區域，每個物件各自展開。</param>
    /// <param name="row">極座標中心列。</param>
    /// <param name="column">極座標中心行。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleEnd">結束角，弳度。</param>
    /// <param name="radiusStart">內半徑。</param>
    /// <param name="radiusEnd">外半徑。</param>
    /// <param name="width">角度方向的取樣數，變成寬度。</param>
    /// <param name="height">半徑方向的取樣數，變成高度。</param>
    /// <returns>展開後仍有像素的物件。</returns>
    public static Region[] PolarTransRegion(
        IReadOnlyList<Region> regions, double row, double column,
        double angleStart, double angleEnd, double radiusStart, double radiusEnd,
        int width, int height)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            byte[] mask = RegionToBin(region, 255, 0).Pixels;
            var warped = new byte[width * height];
            if (!NativeCore.TryPolarTransRegion(mask, region.Width, region.Height, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, warped))
                PolarRegionManaged(mask, region.Width, region.Height, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, warped);
            Region moved = GeomRegionFromMask(width, height, warped);
            if (moved.Rows.Length > 0)
                objects.Add(moved);
        }
        return objects.ToArray();
    }

    /// <summary>把單一區域展開成極座標。</summary>
    /// <remarks>
    /// 區域極座標展開。原理：和多物件版本相同，只處理一個區域。
    /// 用途：把一塊區域拉成極座標長條。用法：給區域與極座標參數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.polar_trans_region (Region, RegionPolar, 30, 40, 0, rad(360), 0, 20, 40, 20)</code>
    /// </example>
    /// <param name="region">輸入區域。</param>
    /// <param name="row">極座標中心列。</param>
    /// <param name="column">極座標中心行。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleEnd">結束角，弳度。</param>
    /// <param name="radiusStart">內半徑。</param>
    /// <param name="radiusEnd">外半徑。</param>
    /// <param name="width">輸出寬度。</param>
    /// <param name="height">輸出高度。</param>
    /// <returns>展開後仍有像素的物件。</returns>
    public static Region[] PolarTransRegion(
        Region region, double row, double column,
        double angleStart, double angleEnd, double radiusStart, double radiusEnd,
        int width, int height) =>
        PolarTransRegion(new[] { region }, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height);

    /// <summary>把極座標區域還原。</summary>
    /// <remarks>
    /// 區域極座標還原。原理：和 polar_trans_region 相反，取樣方式和 polar_trans_image_inv 的最近鄰相同。輸出尺寸是 Width 與 Height。角度 0 朝右，正角度順時針。正的角度範圍會把小於起始角的反正切加上一整圈，負的角度範圍則減去一整圈。每個物件各自還原，還原後沒有前景的物件會丟掉。角度或半徑的範圍絕對值小於 1e-12 時失敗。寬高至少要 1。來回轉換會因最近鄰而有取樣誤差，不會剛好回到原來的像素。
    /// 用途：把極座標長條上的區域放回直角座標。用法：給極座標區域、中心、角度範圍、半徑範圍與還原後的寬高。
    /// </remarks>
    /// <example>
    /// <code>Vizion.polar_trans_region_inv (RegionPolar, RegionXY, 30, 40, 0, rad(360), 0, 20, 80, 60)</code>
    /// </example>
    /// <param name="regions">極座標區域，每個物件各自還原。</param>
    /// <param name="row">極座標中心列。</param>
    /// <param name="column">極座標中心行。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleEnd">結束角，弳度。</param>
    /// <param name="radiusStart">內半徑。</param>
    /// <param name="radiusEnd">外半徑。</param>
    /// <param name="width">還原後的寬度。</param>
    /// <param name="height">還原後的高度。</param>
    /// <returns>還原後仍有像素的物件。</returns>
    public static Region[] PolarTransRegionInv(
        IReadOnlyList<Region> regions, double row, double column,
        double angleStart, double angleEnd, double radiusStart, double radiusEnd,
        int width, int height)
    {
        if (regions == null)
            throw new ArgumentNullException(nameof(regions));
        if (width < 1 || height < 1)
            throw new ArgumentException("寬高至少要 1");
        if (Math.Abs(angleEnd - angleStart) < 1e-12 || Math.Abs(radiusEnd - radiusStart) < 1e-12)
            throw new ArgumentException("角度或半徑的範圍不能是 0");
        var objects = new List<Region>();
        foreach (Region region in regions)
        {
            if (region == null)
                throw new ArgumentNullException(nameof(regions));
            byte[] mask = RegionToBin(region, 255, 0).Pixels;
            var warped = new byte[width * height];
            if (!NativeCore.TryPolarTransRegionInv(mask, region.Width, region.Height, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, warped, out bool flat))
            {
                if (flat)
                    throw new ArgumentException("角度或半徑的範圍不能是 0");
                PolarRegionInvManaged(mask, region.Width, region.Height, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, warped);
            }
            Region moved = GeomRegionFromMask(width, height, warped);
            if (moved.Rows.Length > 0)
                objects.Add(moved);
        }
        return objects.ToArray();
    }

    /// <summary>把單一極座標區域還原。</summary>
    /// <remarks>
    /// 區域極座標還原。原理：和多物件版本相同，只處理一個區域。
    /// 用途：把一塊極座標區域放回直角座標。用法：給極座標區域與還原參數。
    /// </remarks>
    /// <example>
    /// <code>Vizion.polar_trans_region_inv (RegionPolar, RegionXY, 30, 40, 0, rad(360), 0, 20, 80, 60)</code>
    /// </example>
    /// <param name="region">極座標區域。</param>
    /// <param name="row">極座標中心列。</param>
    /// <param name="column">極座標中心行。</param>
    /// <param name="angleStart">起始角，弳度。</param>
    /// <param name="angleEnd">結束角，弳度。</param>
    /// <param name="radiusStart">內半徑。</param>
    /// <param name="radiusEnd">外半徑。</param>
    /// <param name="width">還原後的寬度。</param>
    /// <param name="height">還原後的高度。</param>
    /// <returns>還原後仍有像素的物件。</returns>
    public static Region[] PolarTransRegionInv(
        Region region, double row, double column,
        double angleStart, double angleEnd, double radiusStart, double radiusEnd,
        int width, int height) =>
        PolarTransRegionInv(new[] { region }, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height);

    static void PolarRegionManaged(
        byte[] src, int srcW, int srcH, double row, double column,
        double angleStart, double angleEnd, double radiusStart, double radiusEnd,
        int width, int height, byte[] dst)
    {
        for (int outRow = 0; outRow < height; outRow++)
        {
            float radius = LinspaceOpen(radiusStart, radiusEnd, height, outRow);
            for (int outCol = 0; outCol < width; outCol++)
            {
                float angle = LinspaceOpen(angleStart, angleEnd, width, outCol);
                float mapX = (float)(column + radius * MathF.Cos(angle));
                float mapY = (float)(row + radius * MathF.Sin(angle));
                dst[outRow * width + outCol] = SampleNearestMask(src, srcW, srcH, mapX, mapY);
            }
        }
    }

    static void PolarRegionInvManaged(
        byte[] src, int srcW, int srcH, double row, double column,
        double angleStart, double angleEnd, double radiusStart, double radiusEnd,
        int width, int height, byte[] dst)
    {
        double span = angleEnd - angleStart;
        double radial = radiusEnd - radiusStart;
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
                dst[outRow * width + outCol] = SampleNearestMask(src, srcW, srcH, mapX, mapY);
            }
        }
    }

    static byte SampleNearestMask(byte[] src, int width, int height, double col, double row)
    {
        if (!double.IsFinite(col) || !double.IsFinite(row))
            return 0;
        int ix = (int)Math.Round(col, MidpointRounding.ToEven);
        int iy = (int)Math.Round(row, MidpointRounding.ToEven);
        if (ix < 0 || iy < 0 || ix >= width || iy >= height)
            return 0;
        return src[iy * width + ix] != 0 ? (byte)255 : (byte)0;
    }
}
