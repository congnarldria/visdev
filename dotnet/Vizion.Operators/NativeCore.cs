using System.Reflection;
using System.Runtime.InteropServices;

namespace Vizion;

public static class NativeCore
{
    public static bool UseNative { get; set; } = true;
    public static bool IsLoaded { get; private set; }
    public static int CpuFlags { get; private set; }
    public static string LoadDetail { get; private set; } = "";

    static IntPtr Handle;

    static NativeCore()
    {
        try
        {
            string? path = FindLibrary();
            if (path == null)
            {
                LoadDetail = "找不到 vizion_core";
                return;
            }
#if NETFRAMEWORK
            Handle = LoadLibraryW(path);
            if (Handle == IntPtr.Zero)
            {
                LoadDetail = "LoadLibrary 失敗 " + path;
                return;
            }
#else
            Handle = NativeLibrary.Load(path);
            NativeLibrary.SetDllImportResolver(typeof(NativeCore).Assembly, Resolve);
#endif
            IsLoaded = true;
            CpuFlags = vizion_cpu_flags();
            LoadDetail = path;
        }
        catch (Exception ex)
        {
            IsLoaded = false;
            LoadDetail = ex.Message;
        }
    }

    public static bool TryThreshold(byte[] gray, int width, int height, int minGray, int maxGray, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_threshold_runs(gray, width, height, minGray, maxGray, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_threshold_runs(gray, width, height, minGray, maxGray, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    static string? FindLibrary()
    {
        string arch = Environment.Is64BitProcess ? "x64" : "x86";
        string[] names = { "vizion_core.dll", "libvizion_core.so" };
        string? dir = AppContext.BaseDirectory;
        for (int hop = 0; hop < 8 && !string.IsNullOrEmpty(dir); hop++)
        {
            foreach (string name in names)
            {
                string direct = Path.Combine(dir, arch, name);
                if (File.Exists(direct))
                    return direct;
                string bin = Path.Combine(dir, "bin", arch, name);
                if (File.Exists(bin))
                    return bin;
                string native = Path.Combine(dir, "native", "vizion_core", "bin", arch, name);
                if (File.Exists(native))
                    return native;
                string nested = Path.Combine(dir, "dotnet", "native", "vizion_core", "bin", arch, name);
                if (File.Exists(nested))
                    return nested;
            }
            dir = Path.GetDirectoryName(dir);
        }
        return null;
    }

#if NETFRAMEWORK
    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibraryW(string path);
#else
    static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName == "vizion_core")
            return Handle;
        return IntPtr.Zero;
    }
#endif

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_cpu_flags();

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_threshold_runs(
        byte[] gray, int width, int height, int minGray, int maxGray,
        int[]? rows, int[]? columns, int[]? lengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_connection8(
        int[] rows, int[] columns, int[] lengths, int count, int height,
        int[] outRows, int[] outColumns, int[] outLengths, int[] outOffsets, int[] outCounts);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_area_center(
        int[] rows, int[] columns, int[] lengths, int count,
        out int area, out double row, out double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_bounds(
        int[] rows, int[] columns, int[] lengths, int count,
        out int row1, out int column1, out int row2, out int column2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_combine(
        int[] leftRows, int[] leftColumns, int[] leftLengths, int leftCount,
        int[] rightRows, int[] rightColumns, int[] rightLengths, int rightCount,
        int width, int height, int mode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_complement(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_rect(
        int row1, int column1, int row2, int column2, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_circle(
        int row, int column, int radius, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_paint_region_runs(
        byte[] pixels, int width, int height, int channels,
        int[] rows, int[] columns, int[] lengths, int count,
        int gray, int kind);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_crop_image(
        byte[] source, int sourceWidth, int sourceHeight, int channels,
        int top, int left, int width, int height, byte[] destination);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_to_bin(
        byte[] destination, int width, int height,
        int[] rows, int[] columns, int[] lengths, int count,
        int foreground, int background);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_transform(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, int foreground, byte[] destination);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_move(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int drow, int dcol,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_mirror(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int mode,
        out int outWidth, out int outHeight,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_zoom(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double scaleWidth, double scaleHeight,
        out int outWidth, out int outHeight,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_affine(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height,
        double m00, double m01, double m02, double m10, double m11, double m12,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_clip(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int row1, int column1, int row2, int column2,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_fill_polygon(
        double[] rows, double[] columns, int count,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_rect2(
        double row, double column, double phi, double length1, double length2,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_ellipse(
        double row, double column, double phi, double radius1, double radius2,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_enumerate_points(
        int[] rows, int[] columns, int[] lengths, int count,
        int[]? outRows, int[]? outColumns, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_from_points(
        int[] rows, int[] columns, int count,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_shape_trans(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int mode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_inner_circle(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, out int outRow, out int outColumn, out double outRadius);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_line(
        int beginRow, int beginCol, int endRow, int endCol,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_test_points(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int[] queryRows, int[] queryCols, int queryCount, int[] flags);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_transpose(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double originRow, double originCol,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_grid_lines(
        int rowSteps, int columnSteps, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_contour(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int[]? outRows, int[]? outColumns, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_projective(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double[] hom, int homCount,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_junctions(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height,
        int[]? endRows, int[]? endColumns, int[]? endLengths, int endCapacity, out int endWritten,
        int[]? jointRows, int[]? jointColumns, int[]? jointLengths, int jointCapacity, out int jointWritten);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_inner_rectangle1(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, out int row1, out int column1, out int row2, out int column2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_hamming(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, out int distance, out double similarity);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_partition_dynamic(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double distance, double percent,
        int[]? outRows, int[]? outColumns, int[]? outLengths,
        int[]? outOffsets, int[]? outCounts,
        int runCapacity, int pieceCapacity,
        out int written, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_symm_difference(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_near(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, double maxDistance, out int near);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_eliminate_runs(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int elimShorter,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_holes(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_polygon(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double tolerance,
        int[]? outRows, int[]? outColumns, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_circle_sector(
        double row, double column, double radius, double startAngle, double endAngle,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_ellipse_sector(
        double row, double column, double phi, double radius1, double radius2, double startAngle, double endAngle,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_subset(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, out int subset);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_equal(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, out int equal);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_paint_label(
        byte[] labels, int width, int height,
        int[] rows, int[] columns, int[] lengths, int count, int label);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_label_to_region(
        byte[] gray, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths,
        int[]? outOffsets, int[]? outCounts,
        int runCapacity, int objectCapacity,
        out int written, out int objects);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_box(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, out int row1, out int column1, out int row2, out int column2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_spatial_hit(
        int row1, int column1, int row2, int column2,
        int refRow1, int refColumn1, int refRow2, int refColumn2,
        int direction, out int hit);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_thickness_image(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_thickness_peak(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, out int row, out int column, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_thickness_neck(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, out int row, out int column, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_thickness_mean(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, out double mean);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_neck_ratio(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, out double ratio);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_thickness_sum(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, int metric, out double sum);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_band_thickness(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double low, double high, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_overlap(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, out int inter, out int only, out int unionArea, out int area1);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_xor(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_objects(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_objects_far(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_nearest_object_point(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric,
        out int row1, out int column1, out int row2, out int column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_farthest_object_point(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric,
        out int row1, out int column1, out int row2, out int column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_centroid_offset(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, out double row, out double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_centroid_distance(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_facing_region(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_angle(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, out double angle);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_select_side(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int side, out int keep);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gap_region(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gap_area(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric, out double area);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gap_width(
        int[] rows1, int[] columns1, int[] lengths1, int count1,
        int[] rows2, int[] columns2, int[] lengths2, int count2,
        int width, int height, int metric, out double gapWidth);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_partition_owner(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int metric,
        int[]? domainRows, int[]? domainColumns, int[]? domainLengths, int domainCount,
        int[] owner);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_tie_region(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_border(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height,
        int[] top, int[] bottom, int[] left, int[] right, int[] distance,
        int[] pointRows, int[] pointColumns, int[] sides);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_neighbors(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int metric, double maxDistance,
        double[] distances, int[] indexes, int[] pointRows, int[] pointColumns, int[] neighborCounts);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_contact(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, double maxDistance, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? pieceOffsets, int[]? pieceCounts, int pieceCap, out int pieceCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_union_touching(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, double maxDistance, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? pieceOffsets, int[]? pieceCounts, int pieceCap, out int pieceCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_shape_scores(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int[] patRows, int[] patColumns, int[] patLengths, int patRunCount,
        int[] patOffsets, int[] patCounts, int patterns,
        int width, int height, int patWidth, int patHeight, int method,
        double[] scores);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_hu_moments(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, double[] hu);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_align_pose(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int[] patRows, int[] patColumns, int[] patLengths, int patRunCount,
        int[] patOffsets, int[] patCounts, int patterns,
        int width, int height, double[] drow, double[] dcol, double[] dphi);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_align_apply(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int[] patRows, int[] patColumns, int[] patLengths, int patRunCount,
        int[] patOffsets, int[] patCounts, int patterns,
        int width, int height, int mode,
        double[] overlap, double[] mismatch, double[] cover,
        int[]? placedRows, int[]? placedColumns, int[]? placedLengths, int placedCapacity, out int placedWritten,
        int[]? placedOffsets, int[]? placedCounts, int placedCap, out int placedPieces,
        int[]? missRows, int[]? missColumns, int[]? missLengths, int missCapacity, out int missWritten,
        int[]? missOffsets, int[]? missCounts, int missCap, out int missPieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_grid_view(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, double gap,
        int[] rowIndex, int[] colIndex, int[] sortOrder,
        out int clusterCount, out int maxCol,
        out double rowPitch, out double colPitch, out double origin,
        double[] objectRow, double[] objectCol, double[] clusterRow);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_missing_cell(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, double gap,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int missCap, out int missCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_grid_label(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, double gap, byte[] label);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_stripe_facts(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height,
        int[] rowRuns, int[] colRuns, int[] longestRows, int[] longestCols,
        int[] rowGaps, int[] colGaps);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_stripe_keep(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int direction,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_symmetry_facts(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int axis,
        double[] score, double[] miss, double[] centerRow, double[] centerCol);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_symmetry_piece(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int axis, int mode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_end_facts(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height,
        double[] topRow, double[] topCol, double[] bottomRow, double[] bottomCol,
        double[] leftRow, double[] leftCol, double[] rightRow, double[] rightCol);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_end_edge(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int side,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_hole_facts(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int[] holeCount, double[] ratio);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_hole_piece(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int mode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_window_facts(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int row1, int column1, int row2, int column2, int metric,
        int[] inside, int[] outside, double[] ratio, int[] depth);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_window_overflow(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int row1, int column1, int row2, int column2,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_test_points_union(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int[] queryRows, int[] queryCols, int queryCount, int[] flags);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_fill_poly_cv(
        double[] rows, double[] columns, int count,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_fill_poly_xld(
        double[] rows, double[] columns, int pointCount,
        int[] offsets, int[] counts, int contours,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_remove_noise(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height, int mode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_hline(
        double phi, double distance, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_nesting(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] offsets, int[] counts, int objects,
        int width, int height,
        int[] holders, int[] inside, int[] depth);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_defects(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, double minDepth, int metric,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? offsets, int[]? counts, int defectCap, out int defectCount,
        double[]? depths, int[]? pointRows, int[]? pointColumns);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_from_runs(
        int[] rows, int[] begins, int[] ends, int count,
        int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_rect(byte[] source, byte[] destination, int width, int height, int maskHeight, int maskWidth, int dilate);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_ellipse(byte[] source, byte[] destination, int width, int height, int radius, int dilate);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_hat(byte[] source, byte[] destination, int width, int height, int channels, byte[] kernel, int kernelHeight, int kernelWidth, int bothat);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_spot(byte[] source, byte[] destination, int width, int height, int size, int black);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_skeleton(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_spot_volume(byte[] hat, int width, int height, int[] rows, int[] columns, int[] lengths, int count, byte[]? domain, out double volume);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_reconstruct(byte[] source, byte[] destination, int width, int height, int size, int closing);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_spot_mean(byte[] hat, int width, int height, int[] rows, int[] columns, int[] lengths, int count, byte[]? domain, out double mean);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_spot_extreme(byte[] hat, int width, int height, int[] rows, int[] columns, int[] lengths, int count, byte[]? domain, out int row, out int column, out double heightOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_spot_band(
        byte[] hat, int width, int height, int[] rows, int[] columns, int[] lengths, int count, byte[]? domain,
        double low, double high, int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_opening_gain(
        byte[] opened, byte[] restored, int width, int height, byte[]? domain,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_closing_gain(
        byte[] closed, byte[] restored, int width, int height, byte[]? domain,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gain_volume(
        byte[] left, byte[] right, int width, int height,
        int[] rows, int[] columns, int[] lengths, int count, byte[]? domain, out double volume);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_kernel(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        byte[] kernel, int kernelHeight, int kernelWidth, int mode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_skeleton(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_split_skeleton(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_expand(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] objectOffsets, int[] objectCounts, int objectN,
        int[] forbidRows, int[] forbidColumns, int[] forbidLengths, int forbidCount,
        int width, int height, int iterations, int regionMode,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? objectRunCounts);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fill_up_shape(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int feature, double minValue, double maxValue,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_prune(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[] objectOffsets, int[] objectCounts, int objectN,
        int width, int height, int iterations,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? objectRunCounts);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_hitmiss(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        sbyte[] kernel, int kernelHeight, int kernelWidth,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_objects_copy(
        int[] rows, int[] columns, int[] lengths,
        int[] objectOffsets, int[] objectCounts, int objectN,
        int start, int number,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outCounts, out int outN);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_objects_remove(
        int[] rows, int[] columns, int[] lengths,
        int[] objectOffsets, int[] objectCounts, int objectN,
        int[] drop, int dropN,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outCounts, out int outN);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_objects_splice(
        int[] rows, int[] columns, int[] lengths,
        int[] objectOffsets, int[] objectCounts, int objectN,
        int start, int removeN,
        int[] addRows, int[] addColumns, int[] addLengths,
        int[] addOffsets, int[] addCounts, int addN,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outCounts, out int outN);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_rect(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int kernelWidth, int kernelHeight, int dilate,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    public static bool TryMean(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_mean(source, destination, width, height, maskWidth, maskHeight) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGauss(byte[] source, byte[] destination, int width, int height, int size)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_gauss(source, destination, width, height, size) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryShapePose(
        float[] modelX, float[] modelY, float[] modelGx, float[] modelGy,
        float[] gx, float[] gy, float[] magnitude, int width, int height, int scale,
        ShapeHit hit, double minContrast, out ShapeHit posed)
    {
        posed = hit;
        if (!IsLoaded || !UseNative || modelX.Length == 0)
            return false;
        try
        {
            int code = vizion_shape_pose(modelX, modelY, modelGx, modelGy, modelX.Length, gx, gy, magnitude, width, height, scale, hit.Row, hit.Column, hit.Angle, hit.Score, minContrast, out double row, out double column, out double angle, out double score);
            if (code != 0)
                return false;
            posed = new ShapeHit(row, column, angle, score);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryShapeScore(
        float[] gx, float[] gy, float[] mag, int width, int height, double column, double row,
        float[] mx, float[] my, float[] mgx, float[] mgy, double minContrast, out double score)
    {
        score = 0;
        if (!IsLoaded || !UseNative || mx.Length == 0)
            return false;
        try
        {
            score = vizion_shape_score(gx, gy, mag, width, height, column, row, mx, my, mgx, mgy, mx.Length, minContrast);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryNcc(
        float[] gray, int width, int height, float[] x, float[] y, float[] value,
        double column, double row, bool absolute, out double score)
    {
        score = 0;
        if (!IsLoaded || !UseNative || x.Length == 0)
            return false;
        try
        {
            score = vizion_ncc_correlate(gray, width, height, x, y, value, x.Length, column, row, absolute ? 1 : 0);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRotateNearest(byte[] source, byte[] destination, int width, int height, double cosine, double sine)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || source.Length < width * height || destination.Length < width * height)
            return false;
        try
        {
            return vizion_rotate_nearest(source, destination, width, height, cosine, sine) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryFitLine(double[] cols, double[] rows, out double rowBegin, out double colBegin, out double rowEnd, out double colEnd)
    {
        rowBegin = 0;
        colBegin = 0;
        rowEnd = 0;
        colEnd = 0;
        if (!IsLoaded || !UseNative || cols.Length < 2)
            return false;
        try
        {
            return vizion_fit_line(cols, rows, cols.Length, out rowBegin, out colBegin, out rowEnd, out colEnd) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryFitCircle(double[] cols, double[] rows, out double row, out double col, out double radius)
    {
        row = 0;
        col = 0;
        radius = 0;
        if (!IsLoaded || !UseNative || cols.Length < 3)
            return false;
        try
        {
            int code = vizion_fit_circle(cols, rows, cols.Length, out row, out col, out radius);
            if (code == -2)
                throw new InvalidOperationException("這些點擬合不出圓");
            return code == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryEdgeChains(
        byte[] center, float[] magnitude, int width, int height, double low, double high,
        float[] shift, float[] normalX, float[] normalY, out EdgePoint[][] chains)
    {
        chains = Array.Empty<EdgePoint[]>();
        if (!IsLoaded || !UseNative || width < 1 || height < 1)
            return false;
        try
        {
            int code = vizion_edge_chains(center, magnitude, low, high, width, height, shift, normalX, normalY, null, null, null, null, 0, 0, out int pointCount, out int chainCount);
            if (code != 0)
                return false;
            if (chainCount == 0)
                return true;
            var rows = new double[pointCount];
            var columns = new double[pointCount];
            var offsets = new int[chainCount];
            var counts = new int[chainCount];
            code = vizion_edge_chains(center, magnitude, low, high, width, height, shift, normalX, normalY, rows, columns, offsets, counts, pointCount, chainCount, out int writtenPoints, out int writtenChains);
            if (code != 0 || writtenChains != chainCount || writtenPoints != pointCount)
                return false;
            chains = new EdgePoint[chainCount][];
            for (int chain = 0; chain < chainCount; chain++)
            {
                var line = new EdgePoint[counts[chain]];
                for (int point = 0; point < counts[chain]; point++)
                {
                    int index = offsets[chain] + point;
                    line[point] = new EdgePoint(rows[index], columns[index]);
                }
                chains[chain] = line;
            }
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryIntensity(byte[] gray, int width, int[] rows, int[] columns, int[] lengths, out double mean, out double deviation)
    {
        mean = 0;
        deviation = 0;
        if (!IsLoaded || !UseNative || width < 1)
            return false;
        try
        {
            return vizion_intensity(gray, width, rows, columns, lengths, rows.Length, out mean, out deviation) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryBgrGray(byte[] bgr, int count, byte[] gray)
    {
        if (!IsLoaded || !UseNative || count < 1 || bgr.Length < count * 3 || gray.Length < count)
            return false;
        try
        {
            return vizion_bgr_gray(bgr, count, gray) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGrayArith(byte[] left, byte[]? right, byte[] destination, int count, int op, double mult, double add)
    {
        if (!IsLoaded || !UseNative || count < 1 || left.Length < count || destination.Length < count)
            return false;
        if (op != 0 && op != 1 && (right == null || right.Length < count))
            return false;
        try
        {
            return vizion_gray_arith(left, right, destination, count, op, mult, add) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryEqualize(byte[] source, byte[] destination, int count)
    {
        if (!IsLoaded || !UseNative || count < 1 || source.Length < count || destination.Length < count)
            return false;
        try
        {
            return vizion_equalize(source, destination, count) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryEqualizeBgr(byte[] source, byte[] destination, int count)
    {
        if (!IsLoaded || !UseNative || count < 1 || source.Length < count * 3 || destination.Length < count * 3)
            return false;
        try
        {
            return vizion_equalize_bgr(source, destination, count) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryScaleMax(byte[] source, byte[] destination, int count, byte[]? domain)
    {
        if (!IsLoaded || !UseNative || count < 1 || source.Length < count || destination.Length < count)
            return false;
        if (domain != null && domain.Length < count)
            return false;
        try
        {
            return vizion_scale_max(source, destination, count, domain) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TrySplitBgr(byte[] bgr, byte[] blue, byte[] green, byte[] red, int count)
    {
        if (!IsLoaded || !UseNative || count < 1 || bgr.Length < count * 3)
            return false;
        if (blue.Length < count || green.Length < count || red.Length < count)
            return false;
        try
        {
            return vizion_split_bgr(bgr, blue, green, red, count) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryMergeBgr(byte[] blue, byte[] green, byte[] red, byte[] bgr, int count)
    {
        if (!IsLoaded || !UseNative || count < 1 || bgr.Length < count * 3)
            return false;
        if (blue.Length < count || green.Length < count || red.Length < count)
            return false;
        try
        {
            return vizion_merge_bgr(blue, green, red, bgr, count) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryAppendChannel(byte[] basis, int baseChannels, byte[] extra, byte[] destination, int width, int height)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || (baseChannels != 1 && baseChannels != 3))
            return false;
        int plane = width * height;
        if (basis.Length < plane * baseChannels || extra.Length < plane || destination.Length < plane * (baseChannels + 1))
            return false;
        return Call(() => vizion_append_channel(basis, baseChannels, extra, destination, width, height));
    }

    public static bool TryTransToRgb(byte[] first, byte[] second, byte[] third, byte[] red, byte[] green, byte[] blue, int count, int space)
    {
        if (!IsLoaded || !UseNative || count < 1 || space < 0 || space > 2)
            return false;
        if (first.Length < count || second.Length < count || third.Length < count || red.Length < count || green.Length < count || blue.Length < count)
            return false;
        return Call(() => vizion_trans_to_rgb(first, second, third, red, green, blue, count, space));
    }

    public static bool TryCfaToRgb(byte[] source, byte[] destination, int width, int height, int kind)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || kind < 0 || kind > 3)
            return false;
        if (source.Length < width * height || destination.Length < width * height * 3)
            return false;
        return Call(() => vizion_cfa_to_rgb(source, destination, width, height, kind));
    }

    public static bool TryTelea(byte[] source, byte[] mask, byte[] destination, int width, int height, int channels, int radius)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || (channels != 1 && channels != 3))
            return false;
        int need = width * height * channels;
        if (source.Length < need || destination.Length < need || mask.Length < width * height)
            return false;
        return Call(() => vizion_telea_inpaint(source, mask, destination, width, height, channels, radius));
    }

    public static bool TryAddNoiseWhite(byte[] source, byte[] destination, int width, int height, int channels, double amp, int kind, long seed)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || channels < 1 || channels > 4)
            return false;
        int need = width * height * channels;
        if (source.Length < need || destination.Length < need)
            return false;
        return Call(() => vizion_add_noise_white(source, destination, width, height, channels, amp, kind, seed));
    }

    public static bool TryAddNoiseSaltPepper(byte[] source, byte[] destination, int width, int height, int channels, double percent, long seed)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || channels < 1 || channels > 4)
            return false;
        int need = width * height * channels;
        if (source.Length < need || destination.Length < need)
            return false;
        return Call(() => vizion_add_noise_salt_pepper(source, destination, width, height, channels, percent, seed));
    }

    public static bool TryOpticalFlowMg(byte[] first, byte[] second, byte[] rowFlow, byte[] colFlow, int width, int height, double scale)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || !double.IsFinite(scale) || scale <= 0)
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (first.Length < need || second.Length < need || rowFlow.Length < need || colFlow.Length < need)
            return false;
        return Call(() => vizion_optical_flow_mg(first, second, rowFlow, colFlow, width, height, scale));
    }

    public static bool TryOpencvConnection(byte[] mask, int width, int height, int connectivity, double distance, out Region[] objects)
    {
        objects = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || mask == null || width < 1 || height < 1)
            return false;
        if (width > int.MaxValue / height || mask.Length < width * height)
            return false;
        try
        {
            if (vizion_opencv_connection(mask, width, height, connectivity, distance, null, null, null, null, null, 0, 0, out int objectCount, out int runCount) != 0)
                return false;
            if (objectCount == 0)
                return true;
            var rows = new int[runCount];
            var columns = new int[runCount];
            var lengths = new int[runCount];
            var offsets = new int[objectCount];
            var counts = new int[objectCount];
            if (vizion_opencv_connection(mask, width, height, connectivity, distance, rows, columns, lengths, offsets, counts, objectCount, runCount, out objectCount, out runCount) != 0)
                return false;
            objects = new Region[objectCount];
            for (int index = 0; index < objectCount; index++)
            {
                int runTotal = counts[index];
                int at = offsets[index];
                var objectRows = new int[runTotal];
                var objectColumns = new int[runTotal];
                var objectLengths = new int[runTotal];
                Array.Copy(rows, at, objectRows, 0, runTotal);
                Array.Copy(columns, at, objectColumns, 0, runTotal);
                Array.Copy(lengths, at, objectLengths, 0, runTotal);
                objects[index] = new Region(width, height, objectRows, objectColumns, objectLengths);
            }
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryWatershedMarkers(byte[] gray, byte[]? domain, int width, int height, int[] markers, out int count)
    {
        count = 0;
        if (!IsLoaded || !UseNative || gray == null || markers == null || width < 1 || height < 1)
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (gray.Length < need || markers.Length < need || (domain != null && domain.Length < need))
            return false;
        try
        {
            return vizion_watershed_markers(gray, domain, width, height, markers, out count) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryWatershedsThreshold(byte[] gray, byte[]? domain, int width, int height, double threshold, int[] markers)
    {
        if (!IsLoaded || !UseNative || gray == null || markers == null || width < 1 || height < 1 || threshold < 0)
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (gray.Length < need || markers.Length < need || (domain != null && domain.Length < need))
            return false;
        try
        {
            return vizion_watersheds_threshold(gray, domain, width, height, threshold, markers) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryFftImage(byte[] gray, double[] real, double[] imag, int width, int height)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1)
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (gray.Length < need || real.Length < need || imag.Length < need)
            return false;
        return Call(() => vizion_fft_image(gray, real, imag, width, height));
    }

    public static bool TryFftImageInv(double[] real, double[] imag, byte[] gray, int width, int height)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1)
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (real.Length < need || imag.Length < need || gray.Length < need)
            return false;
        return Call(() => vizion_fft_image_inv(real, imag, gray, width, height));
    }

    public static bool TryPhaseCorrelation(byte[] first, byte[] second, int width, int height, out double row, out double column, out double score)
    {
        row = 0;
        column = 0;
        score = 0;
        if (!IsLoaded || !UseNative || width < 1 || height < 1)
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (first.Length < need || second.Length < need)
            return false;
        double foundRow = 0;
        double foundColumn = 0;
        double foundScore = 0;
        bool ok = Call(() => vizion_phase_correlation(first, second, width, height, out foundRow, out foundColumn, out foundScore));
        row = foundRow;
        column = foundColumn;
        score = foundScore;
        return ok;
    }

    public static bool TryLocateTemplate(
        byte[] image, int width, int height, byte[] templ, int templWidth, int templHeight,
        out int row, out int column, out double score)
    {
        row = 0;
        column = 0;
        score = 0;
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || templWidth < 1 || templHeight < 1)
            return false;
        if (templHeight > height || templWidth > width)
            return false;
        if (image.Length < width * height || templ.Length < templWidth * templHeight)
            return false;
        int foundRow = 0;
        int foundColumn = 0;
        double foundScore = 0;
        bool ok = Call(() => vizion_locate_template(image, width, height, templ, templWidth, templHeight, out foundRow, out foundColumn, out foundScore));
        row = foundRow;
        column = foundColumn;
        score = foundScore;
        return ok;
    }

    public static bool TryTranslateCubic(byte[] source, byte[] destination, int width, int height, int channels, double rowShift, double colShift)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || channels < 1 || channels > 4)
            return false;
        if (!double.IsFinite(rowShift) || !double.IsFinite(colShift))
            return false;
        if (width > int.MaxValue / height || width * height > int.MaxValue / channels)
            return false;
        int need = width * height * channels;
        if (source.Length < need || destination.Length < need)
            return false;
        return Call(() => vizion_translate_cubic(source, destination, width, height, channels, rowShift, colShift));
    }

    public static bool TryTranslateNearest(byte[] source, byte[] destination, int width, int height, double rowShift, double colShift)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1)
            return false;
        if (!double.IsFinite(rowShift) || !double.IsFinite(colShift))
            return false;
        if (width > int.MaxValue / height)
            return false;
        int need = width * height;
        if (source.Length < need || destination.Length < need)
            return false;
        return Call(() => vizion_translate_nearest(source, destination, width, height, rowShift, colShift));
    }

    public static bool TryIsotropicDiffusion(byte[] source, byte[] destination, int width, int height, int channels, double sigma, int iterations)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || channels < 1 || channels > 4)
            return false;
        int need = width * height * channels;
        if (source.Length < need || destination.Length < need)
            return false;
        return Call(() => vizion_isotropic_diffusion(source, destination, width, height, channels, sigma, iterations));
    }

    public static bool TryBilateral(byte[] source, byte[] destination, int width, int height, int channels, double sigmaSpatial, double sigmaRange)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || (channels != 1 && channels != 3))
            return false;
        int need = width * height * channels;
        if (source.Length < need || destination.Length < need)
            return false;
        return Call(() => vizion_bilateral(source, destination, width, height, channels, sigmaSpatial, sigmaRange));
    }

    public static bool TryRgbConvert(byte[] red, byte[] green, byte[] blue, byte[] first, byte[] second, byte[] third, int count, int space)
    {
        if (!IsLoaded || !UseNative || count < 1 || space < 0 || space > 2)
            return false;
        if (red.Length < count || green.Length < count || blue.Length < count)
            return false;
        if (first.Length < count || second.Length < count || third.Length < count)
            return false;
        try
        {
            return vizion_rgb_convert(red, green, blue, first, second, third, count, space) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryIlluminate(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight, double factor, byte[]? domain)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || maskWidth < 1 || maskHeight < 1)
            return false;
        int count = width * height;
        if (source.Length < count || destination.Length < count)
            return false;
        if (domain != null && domain.Length < count)
            return false;
        try
        {
            return vizion_illuminate(source, destination, width, height, maskWidth, maskHeight, factor, domain) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGraySqrt(byte[] source, byte[] destination, int count) =>
        Ready(source, destination, count) && Call(() => vizion_gray_sqrt(source, destination, count));

    public static bool TryGrayPow(byte[] source, byte[] destination, int count, double exponent) =>
        Ready(source, destination, count) && exponent > 0 && Call(() => vizion_gray_pow(source, destination, count, exponent));

    public static bool TryGrayLog(byte[] source, byte[] destination, int count, bool natural) =>
        Ready(source, destination, count) && Call(() => vizion_gray_log(source, destination, count, natural ? 1 : 0));

    public static bool TryGrayExp(byte[] source, byte[] destination, int count, bool natural) =>
        Ready(source, destination, count) && Call(() => vizion_gray_exp(source, destination, count, natural ? 1 : 0));

    public static bool TryGrayAbs(byte[] source, byte[] destination, int count) =>
        Ready(source, destination, count) && Call(() => vizion_gray_abs(source, destination, count));

    public static bool TryGrayGamma(byte[] source, byte[] destination, int count, double gamma, double offset, double threshold, double maxGray, bool encode) =>
        Ready(source, destination, count) && Call(() => vizion_gray_gamma(source, destination, count, gamma, offset, threshold, maxGray, encode ? 1 : 0));

    public static bool TryGrayRange(byte[] source, byte[] destination, int count, double low, double high) =>
        Ready(source, destination, count) && Call(() => vizion_gray_range(source, destination, count, low, high));

    public static bool TryGrayBitConst(byte[] source, byte[] destination, int count, int op, int amount) =>
        Ready(source, destination, count) && Call(() => vizion_gray_bitconst(source, destination, count, op, amount));

    public static bool TryHighpass(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight) =>
        Ready(source, destination, width * height) && maskWidth >= 1 && maskHeight >= 1
        && Call(() => vizion_highpass(source, destination, width, height, maskWidth, maskHeight));

    public static bool TryDeviation(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight) =>
        Ready(source, destination, width * height) && maskWidth >= 1 && maskHeight >= 1
        && Call(() => vizion_deviation(source, destination, width, height, maskWidth, maskHeight));

    public static bool TryGraySpan(byte[] source, byte[] destination, int width, int height, int maskHeight, int maskWidth) =>
        Ready(source, destination, width * height) && maskWidth >= 1 && maskHeight >= 1
        && Call(() => vizion_gray_span(source, destination, width, height, maskHeight, maskWidth));

    public static bool TryFill(byte[] destination, int count, int value) =>
        IsLoaded && UseNative && count >= 1 && destination.Length >= count && value >= 0 && value <= 255
        && Call(() => vizion_fill(destination, count, value));

    public static bool TryLut(byte[] source, byte[] destination, int count, byte[] table) =>
        Ready(source, destination, count) && table.Length >= 256 && Call(() => vizion_lut(source, destination, count, table));

    public static bool TryRgb3Gray(byte[] red, byte[] green, byte[] blue, byte[] gray, int count) =>
        IsLoaded && UseNative && count >= 1 && red.Length >= count && green.Length >= count && blue.Length >= count && gray.Length >= count
        && Call(() => vizion_rgb3_gray(red, green, blue, gray, count));

    public static bool TryPaint(byte[] baseImage, byte[] source, byte[] destination, int width, int height, int baseChannels, int sourceChannels, byte[]? mask) =>
        IsLoaded && UseNative && width >= 1 && height >= 1
        && Call(() => vizion_paint(baseImage, source, destination, width, height, baseChannels, sourceChannels, mask));

    public static bool TryRank(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight, int rank, int border) =>
        Ready(source, destination, width * height)
        && Call(() => vizion_rank(source, destination, width, height, maskWidth, maskHeight, rank, border));

    public static bool TryPrewitt(byte[] source, byte[] destination, int width, int height) =>
        Ready(source, destination, width * height) && Call(() => vizion_prewitt(source, destination, width, height));

    public static bool TryRoberts(byte[] source, byte[] destination, int width, int height, bool sumAbs) =>
        Ready(source, destination, width * height) && Call(() => vizion_roberts(source, destination, width, height, sumAbs ? 1 : 0));

    public static bool TryKirsch(byte[] source, byte[] destination, int width, int height) =>
        Ready(source, destination, width * height) && Call(() => vizion_kirsch(source, destination, width, height));

    public static bool TryFrei(byte[] source, byte[] destination, int width, int height) =>
        Ready(source, destination, width * height) && Call(() => vizion_frei(source, destination, width, height));

    public static bool TryRobinsonAmp(byte[] source, byte[] destination, int width, int height) =>
        Ready(source, destination, width * height) && Call(() => vizion_robinson_amp(source, destination, width, height));

    public static bool TryRobinsonDir(byte[] source, byte[] destination, int width, int height) =>
        Ready(source, destination, width * height) && Call(() => vizion_robinson_dir(source, destination, width, height));

    public static bool TryAtan2Gray(byte[] vertical, byte[] horizontal, byte[] destination, int count) =>
        IsLoaded && UseNative && count >= 1 && vertical.Length >= count && horizontal.Length >= count && destination.Length >= count
        && Call(() => vizion_atan2_gray(vertical, horizontal, destination, count));

    public static bool TryMidrange(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight) =>
        Ready(source, destination, width * height) && Call(() => vizion_midrange(source, destination, width, height, maskWidth, maskHeight));

    public static bool TryWave(byte[] source, byte[] destination, int count, int op) =>
        Ready(source, destination, count) && Call(() => vizion_wave(source, destination, count, op));

    public static bool TryGrayRamp(byte[] destination, int width, int height, double alpha, double beta, double gamma, double row, double column) =>
        IsLoaded && UseNative && width >= 1 && height >= 1 && destination.Length >= width * height
        && Call(() => vizion_gray_ramp(destination, width, height, alpha, beta, gamma, row, column));

    public static bool TryTile(byte[] left, int leftWidth, int leftHeight, byte[] right, int rightWidth, int rightHeight, byte[] destination, int channels, bool vertical) =>
        IsLoaded && UseNative && channels is 1 or 3
        && Call(() => vizion_tile(left, leftWidth, leftHeight, right, rightWidth, rightHeight, destination, channels, vertical ? 1 : 0));

    public static bool TryConvol(byte[] source, byte[] destination, int width, int height, float[] kernel, int kernelHeight, int kernelWidth, int border) =>
        Ready(source, destination, width * height) && kernel.Length >= kernelHeight * kernelWidth
        && Call(() => vizion_convol(source, destination, width, height, kernel, kernelHeight, kernelWidth, border));

    public static bool TryBandpass(byte[] source, byte[] destination, int width, int height, int inner, int outer) =>
        Ready(source, destination, width * height) && Call(() => vizion_bandpass(source, destination, width, height, inner, outer));

    public static bool TryMakeBorder(byte[] source, byte[] destination, int width, int height, int channels, int border, int fill) =>
        IsLoaded && UseNative && width >= 1 && height >= 1
        && Call(() => vizion_make_border(source, destination, width, height, channels, border, fill));

    public static bool TryPyramid(byte[] source, byte[] destination, int width, int height, int channels, int mode) =>
        IsLoaded && UseNative && Call(() => vizion_pyramid(source, destination, width, height, channels, mode));

    public static bool TryEntropy(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight) =>
        Ready(source, destination, width * height) && Call(() => vizion_entropy(source, destination, width, height, maskWidth, maskHeight));

    public static bool TryRankDisk(byte[] source, byte[] destination, int width, int height, int radius, int rank) =>
        Ready(source, destination, width * height) && Call(() => vizion_rank_disk(source, destination, width, height, radius, rank));

    public static bool TryGrayInside(byte[] source, byte[] destination, int width, int height) =>
        Ready(source, destination, width * height) && Call(() => vizion_gray_inside(source, destination, width, height));

    public static bool TryEqualizeRect(byte[] source, byte[] destination, int width, int height, int channels, int top, int left, int bottom, int right) =>
        IsLoaded && UseNative && Call(() => vizion_equalize_rect(source, destination, width, height, channels, top, left, bottom, right));

    public static bool TryRegionMean(byte[] gray, byte[] destination, int width, int[] rows, int[] columns, int[] lengths) =>
        IsLoaded && UseNative && width >= 1 && gray.Length >= width && destination.Length >= gray.Length
        && Call(() => vizion_region_mean(gray, destination, width, rows, columns, lengths, rows.Length));

    public static bool TrySurface(byte[] destination, int width, int height, double alpha, double beta, double gamma, double row, double column) =>
        IsLoaded && UseNative && width >= 1 && height >= 1 && destination.Length >= width * height
        && Call(() => vizion_surface(destination, width, height, alpha, beta, gamma, row, column));

    public static bool TryGrayKernel(byte[] source, byte[] destination, int width, int height, int channels, byte[] kernel, int kernelHeight, int kernelWidth, int mode) =>
        IsLoaded && UseNative && channels is 1 or 3 && kernel.Length >= kernelHeight * kernelWidth
        && Call(() => vizion_gray_kernel(source, destination, width, height, channels, kernel, kernelHeight, kernelWidth, mode));

    public static bool TryMeanKernel(byte[] source, byte[] destination, int width, int height, int channels, byte[] kernel, int kernelHeight, int kernelWidth) =>
        IsLoaded && UseNative && channels is 1 or 3 && kernel.Length >= kernelHeight * kernelWidth
        && Call(() => vizion_mean_kernel(source, destination, width, height, channels, kernel, kernelHeight, kernelWidth));

    public static bool TrySelectGray(byte[] source, byte[] index, byte[] destination, int width, int height, int channels) =>
        IsLoaded && UseNative && channels is 1 or 3 && destination.Length >= width * height
        && Call(() => vizion_select_gray(source, index, destination, width, height, channels));

    public static bool TryShapeKernel(byte[] kernel, int height, int width, int shape) =>
        IsLoaded && UseNative && kernel.Length >= height * width
        && Call(() => vizion_shape_kernel(kernel, height, width, shape));

    public static bool TryDerivGauss(byte[] source, byte[] destination, int width, int height, double sigma, int component) =>
        Ready(source, destination, width * height) && Call(() => vizion_deriv_gauss(source, destination, width, height, sigma, component));

    public static bool TryTextureLaws(byte[] source, byte[] destination, int width, int height, int size, int vertical, int horizontal, int shift) =>
        Ready(source, destination, width * height) && Call(() => vizion_texture_laws(source, destination, width, height, size, vertical, horizontal, shift));

    public static bool TryPolar(byte[] source, byte[] destination, int width, int height, int channels, double row, double column, int outWidth, int outHeight) =>
        IsLoaded && UseNative && channels is 1 or 3
        && Call(() => vizion_polar(source, destination, width, height, channels, row, column, outWidth, outHeight));

    public static bool TryEnhanceMap(byte[] before, byte[] after, byte[] destination) =>
        Ready(before, destination, before.Length) && after.Length >= before.Length
        && Call(() => vizion_enhance_map(before, after, destination, before.Length));

    public static bool TryEnhanceChange(byte[] before, byte[] after, out double mean, out double maximum)
    {
        mean = 0;
        maximum = 0;
        if (!Ready(before, after, before.Length))
            return false;
        double localMean = 0;
        double localMaximum = 0;
        if (!Call(() => vizion_enhance_change(before, after, before.Length, out localMean, out localMaximum)))
            return false;
        mean = localMean;
        maximum = localMaximum;
        return true;
    }

    public static bool TryEnhanceHot(byte[] before, byte[] after, byte[] mask, double limit) =>
        Ready(before, mask, before.Length) && after.Length >= before.Length
        && Call(() => vizion_enhance_hot(before, after, mask, before.Length, limit));

    public static bool TryDiffMask(byte[] image, byte[] golden, byte[]? domain, byte[] mask, double minimum) =>
        Ready(image, mask, image.Length) && golden.Length >= image.Length
        && Call(() => vizion_diff_mask(image, golden, domain, mask, image.Length, minimum));

    public static bool TryDiffAmount(byte[] image, byte[] golden, byte[]? domain, out double mean, out double maximum)
    {
        mean = 0;
        maximum = 0;
        if (!Ready(image, golden, image.Length))
            return false;
        double localMean = 0;
        double localMaximum = 0;
        if (!Call(() => vizion_diff_amount(image, golden, domain, image.Length, out localMean, out localMaximum)))
            return false;
        mean = localMean;
        maximum = localMaximum;
        return true;
    }

    public static bool TryEdgeResidual(byte[] source, byte[] destination, int width, int height, double sigma, double threshold) =>
        Ready(source, destination, width * height) && Call(() => vizion_edge_residual(source, destination, width, height, sigma, threshold));

    public static bool TryEdgeEnhance(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double factor, double threshold, double limit, byte[]? domain) =>
        IsLoaded && UseNative && channels is 1 or 3
        && Call(() => vizion_edge_enhance(source, destination, width, height, channels, sigma, factor, threshold, limit, domain));

    public static bool TryEdgeBand(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigmaFine, double sigmaCoarse, double factor, double threshold, byte[]? domain) =>
        IsLoaded && UseNative && channels is 1 or 3
        && Call(() => vizion_edge_band(source, destination, width, height, channels, sigmaFine, sigmaCoarse, factor, threshold, domain));

    public static bool TryEdgeMasked(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double factor, double level, byte[]? domain) =>
        IsLoaded && UseNative && channels is 1 or 3
        && Call(() => vizion_edge_masked(source, destination, width, height, channels, sigma, factor, level, domain));

    public static bool TryEdgePreserve(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double level, byte[]? domain) =>
        IsLoaded && UseNative && channels is 1 or 3
        && Call(() => vizion_edge_preserve(source, destination, width, height, channels, sigma, level, domain));

    public static bool TryAnisotropic(
        byte[] source, byte[] destination, int width, int height, int channels,
        int mode, double contrast, double theta, int iterations) =>
        IsLoaded && UseNative && channels is 1 or 3 && destination.Length >= width * height
        && Call(() => vizion_anisotropic(source, destination, width, height, channels, mode, contrast, theta, iterations));

    public static bool TryShock(
        byte[] source, byte[] destination, int width, int height, int channels,
        double theta, int iterations, int mode, double sigma) =>
        IsLoaded && UseNative && channels is 1 or 3 && destination.Length >= width * height
        && Call(() => vizion_shock(source, destination, width, height, channels, theta, iterations, mode, sigma));

    public static bool TryGuided(byte[] source, byte[] destination, int width, int height, int channels, int radius, double eps) =>
        IsLoaded && UseNative && channels is 1 or 3 && destination.Length >= width * height * channels
        && Call(() => vizion_guided(source, destination, width, height, channels, radius, eps));

    public static bool TryFrangi(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double sigmaMax, int dark) =>
        IsLoaded && UseNative && channels is 1 or 3 && destination.Length >= width * height
        && Call(() => vizion_frangi(source, destination, width, height, channels, sigma, sigmaMax, dark));

    public static bool TryClahe(byte[] source, byte[] destination, int width, int height, int channels, double clip, int tiles) =>
        IsLoaded && UseNative && channels is 1 or 3 && destination.Length >= width * height * channels
        && Call(() => vizion_clahe(source, destination, width, height, channels, clip, tiles));

    public static bool TryCircular(
        byte[] image, byte[] kernel, byte[] destination, int width, int height, int kernelWidth, int kernelHeight, int correlation) =>
        IsLoaded && UseNative && destination.Length >= width * height
        && Call(() => vizion_circular(image, kernel, destination, width, height, kernelWidth, kernelHeight, correlation));

    public static bool TryComplexFill(double[] real, double[] imag, double re, double im) =>
        IsLoaded && UseNative && real.Length > 0 && imag.Length >= real.Length
        && Call(() => vizion_complex_fill(real, imag, real.Length, re, im));

    public static bool TryComplexScale(double[] real, double[] imag, double[] dstReal, double[] dstImag, double factor) =>
        IsLoaded && UseNative && dstReal.Length >= real.Length && dstImag.Length >= real.Length
        && Call(() => vizion_complex_scale(real, imag, dstReal, dstImag, real.Length, factor));

    public static bool TryComplexConj(double[] real, double[] imag, double[] dstReal, double[] dstImag) =>
        IsLoaded && UseNative && dstReal.Length >= real.Length && dstImag.Length >= real.Length
        && Call(() => vizion_complex_conj(real, imag, dstReal, dstImag, real.Length));

    public static bool TryComplexAdd(double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag) =>
        ComplexPair(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag)
        && Call(() => vizion_complex_add(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag, leftReal.Length));

    public static bool TryComplexSub(double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag) =>
        ComplexPair(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag)
        && Call(() => vizion_complex_sub(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag, leftReal.Length));

    public static bool TryComplexMul(double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag) =>
        ComplexPair(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag)
        && Call(() => vizion_complex_mul(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag, leftReal.Length));

    public static bool TryComplexDiv(double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag) =>
        ComplexPair(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag)
        && Call(() => vizion_complex_div(leftReal, leftImag, rightReal, rightImag, dstReal, dstImag, leftReal.Length));

    public static bool TryComplexShift(double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, int center) =>
        IsLoaded && UseNative && real.Length >= width * height && dstReal.Length >= width * height
        && Call(() => vizion_complex_shift(real, imag, dstReal, dstImag, width, height, center));

    public static bool TryComplexMask(double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, int mode) =>
        IsLoaded && UseNative && real.Length >= width * height && dstReal.Length >= width * height
        && Call(() => vizion_complex_mask(real, imag, dstReal, dstImag, width, height, mode));

    public static bool TryComplexTranslate(
        double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, double row, double column) =>
        IsLoaded && UseNative && real.Length >= width * height && dstReal.Length >= width * height
        && Call(() => vizion_complex_translate(real, imag, dstReal, dstImag, width, height, row, column));

    public static bool TryComplexNormalize(double[] real, double[] imag, double[] dstReal, double[] dstImag) =>
        IsLoaded && UseNative && real.Length > 0 && dstReal.Length >= real.Length
        && Call(() => vizion_complex_normalize(real, imag, dstReal, dstImag, real.Length));

    public static bool TryComplexFreq(
        double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, double radius, int high) =>
        IsLoaded && UseNative && real.Length >= width * height && dstReal.Length >= width * height
        && Call(() => vizion_complex_freq(real, imag, dstReal, dstImag, width, height, radius, high));

    public static bool TryComplexFreqEnergy(double[] real, double[] imag, int width, int height, double radius, out double energy)
    {
        double local = 0;
        if (!IsLoaded || !UseNative || real.Length < width * height
            || !Call(() => vizion_complex_freq_energy(real, imag, width, height, radius, out local)))
        {
            energy = 0;
            return false;
        }
        energy = local;
        return true;
    }

    public static bool TryComplexView(double[] real, double[] imag, byte[] destination, int mode) =>
        IsLoaded && UseNative && destination.Length >= real.Length
        && Call(() => vizion_complex_view(real, imag, destination, real.Length, mode));

    public static bool TryLocalPeak(byte[] gray, byte[] mask, int width, int height, double level, bool minima) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_local_peak(gray, mask, width, height, level, minima ? 1 : 0));

    public static bool TryCheckDiff(byte[] image, byte[] pattern, byte[] mask, double limit, int mode) =>
        IsLoaded && UseNative && mask.Length >= image.Length && pattern.Length >= image.Length
        && Call(() => vizion_check_diff(image, pattern, mask, image.Length, limit, mode));

    public static bool TryZeroCross(byte[] gray, byte[] mask, int width, int height) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_zero_cross(gray, mask, width, height));

    public static bool TryFastThreshold(byte[] gray, byte[] mask, int width, int height, int low, int high, int minimum) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_fast_threshold(gray, mask, width, height, low, high, minimum));

    public static bool TryDynThreshold(byte[] image, byte[] smooth, byte[]? domain, byte[] mask, double offset, int mode) =>
        IsLoaded && UseNative && mask.Length >= image.Length && smooth.Length >= image.Length
        && Call(() => vizion_dyn_threshold(image, smooth, domain, mask, image.Length, offset, mode));

    public static bool TryLocalThreshold(byte[] gray, byte[] mask, int width, int height, int side, double offset, int light) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_local_threshold(gray, mask, width, height, side, offset, light));

    public static bool TryPlateau(byte[] gray, byte[]? domain, byte[] mask, int width, int height, int side) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_plateau(gray, domain, mask, width, height, side));

    public static bool TryOpenCvThreshold(byte[] gray, byte[]? domain, byte[] mask, int level, int inverse) =>
        IsLoaded && UseNative && mask.Length >= gray.Length
        && Call(() => vizion_opencv_threshold(gray, domain, mask, gray.Length, level, inverse));

    public static bool TryBinThreshold(byte[] gray, byte[] mask) =>
        IsLoaded && UseNative && mask.Length >= gray.Length
        && Call(() => vizion_bin_threshold(gray, mask, gray.Length));

    public static bool TryHysteresis(byte[] gray, byte[]? domain, byte[] mask, int width, int height, double low, double high, double length) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_hysteresis_threshold(gray, domain, mask, width, height, low, high, length));

    public static bool TryVarThreshold(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height,
        int maskWidth, int maskHeight, double scale, double absolute, int mode) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_var_threshold(gray, domain, mask, width, height, maskWidth, maskHeight, scale, absolute, mode));

    public static bool TrySauvola(byte[] gray, byte[]? domain, byte[] mask, int width, int height, int side, double factor) =>
        IsLoaded && UseNative && gray.Length >= width * height && mask.Length >= width * height
        && Call(() => vizion_sauvola(gray, domain, mask, width, height, side, factor));

    public static bool TryDualLabels(
        byte[] gray, byte[]? domain, int[] labels, int width, int height,
        double limit, double strong, int minimum, out int count)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || labels.Length < width * height
            || !Call(() => vizion_dual_labels(gray, domain, labels, width, height, limit, strong, minimum, out local)))
        {
            count = 0;
            return false;
        }
        count = local;
        return true;
    }

    public static bool TryRegionGrow(
        byte[] gray, byte[]? domain, int[] labels, int width, int height,
        int[] rows, int[] columns, double tolerance, int minimum, out int count)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || labels.Length < width * height || rows.Length < 1
            || !Call(() => vizion_region_grow(gray, domain, labels, width, height, rows, columns, rows.Length, tolerance, minimum, out local)))
        {
            count = 0;
            return false;
        }
        count = local;
        return true;
    }

    public static bool TryRegionGrowMean(
        byte[] gray, byte[]? domain, int[] labels, int width, int height,
        int[] rows, int[] columns, double tolerance, int minimum, out int count)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || labels.Length < width * height || rows.Length < 1
            || !Call(() => vizion_region_grow_mean(gray, domain, labels, width, height, rows, columns, rows.Length, tolerance, minimum, out local)))
        {
            count = 0;
            return false;
        }
        count = local;
        return true;
    }

    public static bool TryRegionGrowN(
        byte[] pixels, int[] labels, int width, int height, int channels,
        double low, double high, int minimum, out int count)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || labels.Length < width * height
            || !Call(() => vizion_region_grow_n(pixels, labels, width, height, channels, low, high, minimum, out local)))
        {
            count = 0;
            return false;
        }
        count = local;
        return true;
    }

    public static bool TryHistoToThresh(double[] counts, double sigma, int[] lows, int[] highs, out int segments)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || counts.Length < 3 || lows.Length < counts.Length || highs.Length < counts.Length
            || !Call(() => vizion_histo_to_thresh(counts, counts.Length, sigma, lows, highs, out local)))
        {
            segments = 0;
            return false;
        }
        segments = local;
        return true;
    }

    public static bool TryAutoThreshold(byte[] gray, byte[]? domain, int[] labels, double sigma, out int segments)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || labels.Length < gray.Length
            || !Call(() => vizion_auto_threshold(gray, domain, labels, gray.Length, sigma, out local)))
        {
            segments = 0;
            return false;
        }
        segments = local;
        return true;
    }

    public static bool TryCharThreshold(
        byte[] gray, byte[] histo, byte[]? domain, byte[] mask, double sigma, double percent, out int limit)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || mask.Length < gray.Length || histo.Length < gray.Length
            || !Call(() => vizion_char_threshold(gray, histo, domain, mask, gray.Length, sigma, percent, out local)))
        {
            limit = 0;
            return false;
        }
        limit = local;
        return true;
    }

    public static bool TryBinaryThreshold(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height, int method, int dark, out int used)
    {
        int local = 0;
        if (!IsLoaded || !UseNative || mask.Length < width * height
            || !Call(() => vizion_binary_threshold(gray, domain, mask, width, height, method, dark, out local)))
        {
            used = 0;
            return false;
        }
        used = local;
        return true;
    }

    public static bool TryDotsImage(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height, int diameter, int kind, double shift) =>
        IsLoaded && UseNative && mask.Length >= width * height
        && Call(() => vizion_dots_image(gray, domain, mask, width, height, diameter, kind, shift));

    public static bool TryComplexEnergy(double[] real, double[] imag, out double energy)
    {
        double local = 0;
        if (!IsLoaded || !UseNative || real.Length < 1 || imag.Length < real.Length
            || !Call(() => vizion_complex_energy(real, imag, real.Length, out local)))
        {
            energy = 0;
            return false;
        }
        energy = local;
        return true;
    }

    static bool ComplexPair(double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag) =>
        IsLoaded && UseNative && leftReal.Length > 0
        && leftImag.Length >= leftReal.Length && rightReal.Length >= leftReal.Length && rightImag.Length >= leftReal.Length
        && dstReal.Length >= leftReal.Length && dstImag.Length >= leftReal.Length;

    public static bool TrySurfaceQuad(
        byte[] destination, int width, int height,
        double alpha, double beta, double gamma, double delta, double epsilon, double zeta,
        double row, double column) =>
        IsLoaded && UseNative && width >= 1 && height >= 1 && destination.Length >= width * height
        && Call(() => vizion_surface_quad(destination, width, height, alpha, beta, gamma, delta, epsilon, zeta, row, column));

    public static bool TryBinomial(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight) =>
        Ready(source, destination, width * height) && Call(() => vizion_binomial(source, destination, width, height, maskWidth, maskHeight));

    public static bool TryLaplace(byte[] source, byte[] destination, int width, int height, int ksize, bool eight, bool absolute) =>
        Ready(source, destination, width * height)
        && Call(() => vizion_laplace(source, destination, width, height, ksize, eight ? 1 : 0, absolute ? 1 : 0));

    public static bool TryGrayBits(byte[] left, byte[]? right, byte[] destination, int count, int op)
    {
        if (!Ready(left, destination, count) || op < 0 || op > 3)
            return false;
        if (op != 3 && (right == null || right.Length < count))
            return false;
        return Call(() => vizion_gray_bits(left, right, destination, count, op));
    }

    static bool Ready(byte[] source, byte[] destination, int count) =>
        IsLoaded && UseNative && count >= 1 && source.Length >= count && destination.Length >= count;

    static bool Call(Func<int> invoke)
    {
        try
        {
            return invoke() == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryMedian(byte[] source, byte[] destination, int width, int height, int ksize)
    {
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || ksize < 1 || (ksize & 1) == 0)
            return false;
        if (source.Length < width * height || destination.Length < width * height)
            return false;
        try
        {
            return vizion_median_image(source, destination, width, height, ksize) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryPyrDown(byte[] source, int width, int height, byte[] destination)
    {
        int destWidth = (width + 1) / 2;
        int destHeight = (height + 1) / 2;
        if (!IsLoaded || !UseNative || width < 1 || height < 1 || source.Length < width * height || destination.Length < destWidth * destHeight)
            return false;
        try
        {
            return vizion_pyrdown(source, width, height, destination) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TrySobel(byte[] gray, int width, int height, float[] gx, float[] gy, float[] magnitude)
    {
        if (!IsLoaded || !UseNative || gray.Length < width * height)
            return false;
        try
        {
            return vizion_sobel(gray, width, height, gx, gy, magnitude) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TrySubpix(
        float[] gray, int width, int height, float[] smooth, float[] deriv,
        float[] dx, float[] dy, float[] magnitude, float[] normalX, float[] normalY,
        float[] shift, byte[] center)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_subpix(gray, width, height, smooth, smooth.Length, deriv, deriv.Length, dx, dy, magnitude, normalX, normalY, shift, center) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRemap(byte[] source, int width, int height, double[] mapX, double[] mapY, byte[] destination)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_remap(source, width, height, mapX, mapY, destination) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryMeasureRow(byte[] row, out double left, out double right, out bool found)
    {
        left = 0;
        right = 0;
        found = false;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_measure_row(row, row.Length, out left, out right);
            if (code < 0)
                return false;
            found = code == 0;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryMeasureScan(
        byte[] gray, int width, int height, double column1, double row1, double column2, double row2,
        double sigma, double threshold, int transition, out MeasureEdge[] edges)
    {
        edges = Array.Empty<MeasureEdge>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_measure_scan(gray, width, height, column1, row1, column2, row2, sigma, threshold, transition, null, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new double[count];
            var columns = new double[count];
            var amps = new double[count];
            var dists = new double[count];
            code = vizion_measure_scan(gray, width, height, column1, row1, column2, row2, sigma, threshold, transition, rows, columns, amps, dists, count, out int written);
            if (code != 0 || written != count)
                return false;
            edges = new MeasureEdge[count];
            for (int i = 0; i < count; i++)
                edges[i] = new MeasureEdge(rows[i], columns[i], amps[i], dists[i]);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fit_line(
        double[] cols, double[] rows, int count,
        out double rowBegin, out double colBegin, out double rowEnd, out double colEnd);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fit_circle(
        double[] cols, double[] rows, int count, out double row, out double col, out double radius);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_chains(
        byte[] center, float[] magnitude, double low, double high, int width, int height,
        float[] shift, float[] normalX, float[] normalY,
        double[]? rows, double[]? columns, int[]? offsets, int[]? counts,
        int pointCapacity, int chainCapacity, out int pointCount, out int chainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_rotate_nearest(byte[] source, byte[] destination, int width, int height, double cosine, double sine);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intensity(
        byte[] gray, int width, int[] rows, int[] columns, int[] lengths, int runs, out double mean, out double deviation);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_bgr_gray(byte[] bgr, int count, byte[] gray);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_arith(byte[] left, byte[]? right, byte[] destination, int count, int op, double mult, double add);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_median_image(byte[] source, byte[] destination, int width, int height, int ksize);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_equalize(byte[] source, byte[] destination, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_equalize_bgr(byte[] source, byte[] destination, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_scale_max(byte[] source, byte[] destination, int count, byte[]? domain);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_split_bgr(byte[] bgr, byte[] blue, byte[] green, byte[] red, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_merge_bgr(byte[] blue, byte[] green, byte[] red, byte[] bgr, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_rgb_convert(
        byte[] red, byte[] green, byte[] blue, byte[] first, byte[] second, byte[] third, int count, int space);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_append_channel(byte[] basis, int baseChannels, byte[] extra, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_trans_to_rgb(byte[] first, byte[] second, byte[] third, byte[] red, byte[] green, byte[] blue, int count, int space);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_cfa_to_rgb(byte[] source, byte[] destination, int width, int height, int kind);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_telea_inpaint(byte[] source, byte[] mask, byte[] destination, int width, int height, int channels, int radius);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_bilateral(byte[] source, byte[] destination, int width, int height, int channels, double sigmaSpatial, double sigmaRange);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_add_noise_white(byte[] source, byte[] destination, int width, int height, int channels, double amp, int kind, long seed);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_add_noise_salt_pepper(byte[] source, byte[] destination, int width, int height, int channels, double percent, long seed);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_isotropic_diffusion(byte[] source, byte[] destination, int width, int height, int channels, double sigma, int iterations);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_optical_flow_mg(byte[] first, byte[] second, byte[] rowFlow, byte[] colFlow, int width, int height, double scale);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_opencv_connection(
        byte[] mask, int width, int height, int connectivity, double distance,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int[]? outOffsets, int[]? outCounts,
        int objectCapacity, int runCapacity, out int objects, out int runs);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_watershed_markers(byte[] gray, byte[]? domain, int width, int height, int[] markers, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_watersheds_threshold(byte[] gray, byte[]? domain, int width, int height, double threshold, int[] markers);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fft_image(byte[] gray, double[] real, double[] imag, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fft_image_inv(double[] real, double[] imag, byte[] gray, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_phase_correlation(byte[] first, byte[] second, int width, int height, out double row, out double column, out double score);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_locate_template(
        byte[] image, int width, int height, byte[] templ, int templWidth, int templHeight,
        out int row, out int column, out double score);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_translate_cubic(byte[] source, byte[] destination, int width, int height, int channels, double rowShift, double colShift);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_translate_nearest(byte[] source, byte[] destination, int width, int height, double rowShift, double colShift);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_illuminate(
        byte[] source, byte[] destination, int width, int height,
        int maskWidth, int maskHeight, double factor, byte[]? domain);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_sqrt(byte[] source, byte[] destination, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_pow(byte[] source, byte[] destination, int count, double exponent);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_log(byte[] source, byte[] destination, int count, int natural);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_exp(byte[] source, byte[] destination, int count, int natural);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_abs(byte[] source, byte[] destination, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_gamma(
        byte[] source, byte[] destination, int count,
        double gamma, double offset, double threshold, double maxGray, int encode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_range(byte[] source, byte[] destination, int count, double low, double high);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_bits(byte[] left, byte[]? right, byte[] destination, int count, int op);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_bitconst(byte[] source, byte[] destination, int count, int op, int amount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_highpass(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_deviation(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_span(byte[] source, byte[] destination, int width, int height, int maskHeight, int maskWidth);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_laplace(byte[] source, byte[] destination, int width, int height, int ksize, int eight, int absolute);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fill(byte[] destination, int count, int value);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_lut(byte[] source, byte[] destination, int count, byte[] table);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_rgb3_gray(byte[] red, byte[] green, byte[] blue, byte[] gray, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_paint(
        byte[] baseImage, byte[] source, byte[] destination,
        int width, int height, int baseChannels, int sourceChannels, byte[]? mask);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_rank(
        byte[] source, byte[] destination, int width, int height,
        int maskWidth, int maskHeight, int rank, int border);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_prewitt(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_roberts(byte[] source, byte[] destination, int width, int height, int sumAbs);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_binomial(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_kirsch(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_frei(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_robinson_amp(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_robinson_dir(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_atan2_gray(byte[] vertical, byte[] horizontal, byte[] destination, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_midrange(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_wave(byte[] source, byte[] destination, int count, int op);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_ramp(byte[] destination, int width, int height, double alpha, double beta, double gamma, double row, double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_tile(
        byte[] left, int leftWidth, int leftHeight, byte[] right, int rightWidth, int rightHeight,
        byte[] destination, int channels, int vertical);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_convol(
        byte[] source, byte[] destination, int width, int height,
        float[] kernel, int kernelHeight, int kernelWidth, int border);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_bandpass(byte[] source, byte[] destination, int width, int height, int inner, int outer);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_make_border(byte[] source, byte[] destination, int width, int height, int channels, int border, int fill);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pyramid(byte[] source, byte[] destination, int width, int height, int channels, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_entropy(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_rank_disk(byte[] source, byte[] destination, int width, int height, int radius, int rank);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_inside(byte[] source, byte[] destination, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_equalize_rect(
        byte[] source, byte[] destination, int width, int height, int channels,
        int top, int left, int bottom, int right);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_mean(
        byte[] gray, byte[] destination, int width, int[] rows, int[] columns, int[] lengths, int runs);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_surface(
        byte[] destination, int width, int height, double alpha, double beta, double gamma, double row, double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_surface_quad(
        byte[] destination, int width, int height,
        double alpha, double beta, double gamma, double delta, double epsilon, double zeta,
        double row, double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_kernel(
        byte[] source, byte[] destination, int width, int height, int channels,
        byte[] kernel, int kernelHeight, int kernelWidth, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_mean_kernel(
        byte[] source, byte[] destination, int width, int height, int channels,
        byte[] kernel, int kernelHeight, int kernelWidth);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_select_gray(byte[] source, byte[] index, byte[] destination, int width, int height, int channels);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_shape_kernel(byte[] kernel, int height, int width, int shape);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_deriv_gauss(byte[] source, byte[] destination, int width, int height, double sigma, int component);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_texture_laws(
        byte[] source, byte[] destination, int width, int height, int size, int vertical, int horizontal, int shift);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_polar(
        byte[] source, byte[] destination, int width, int height, int channels,
        double row, double column, int outWidth, int outHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_enhance_map(byte[] before, byte[] after, byte[] destination, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_enhance_change(byte[] before, byte[] after, int count, out double mean, out double maximum);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_enhance_hot(byte[] before, byte[] after, byte[] mask, int count, double limit);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_diff_mask(byte[] image, byte[] golden, byte[]? domain, byte[] mask, int count, double minimum);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_diff_amount(byte[] image, byte[] golden, byte[]? domain, int count, out double mean, out double maximum);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_residual(byte[] source, byte[] destination, int width, int height, double sigma, double threshold);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_enhance(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double factor, double threshold, double limit, byte[]? domain);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_band(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigmaFine, double sigmaCoarse, double factor, double threshold, byte[]? domain);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_masked(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double factor, double level, byte[]? domain);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_preserve(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double level, byte[]? domain);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_anisotropic(
        byte[] source, byte[] destination, int width, int height, int channels,
        int mode, double contrast, double theta, int iterations);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_shock(
        byte[] source, byte[] destination, int width, int height, int channels,
        double theta, int iterations, int mode, double sigma);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_guided(
        byte[] source, byte[] destination, int width, int height, int channels, int radius, double eps);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_frangi(
        byte[] source, byte[] destination, int width, int height, int channels,
        double sigma, double sigmaMax, int dark);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_clahe(
        byte[] source, byte[] destination, int width, int height, int channels, double clip, int tiles);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_circular(
        byte[] image, byte[] kernel, byte[] destination,
        int width, int height, int kernelWidth, int kernelHeight, int correlation);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_fill(double[] real, double[] imag, int count, double re, double im);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_scale(double[] real, double[] imag, double[] dstReal, double[] dstImag, int count, double factor);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_conj(double[] real, double[] imag, double[] dstReal, double[] dstImag, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_add(
        double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_sub(
        double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_mul(
        double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_div(
        double[] leftReal, double[] leftImag, double[] rightReal, double[] rightImag, double[] dstReal, double[] dstImag, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_shift(
        double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, int center);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_mask(
        double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_energy(double[] real, double[] imag, int count, out double energy);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_translate(
        double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, double row, double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_normalize(double[] real, double[] imag, double[] dstReal, double[] dstImag, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_freq(
        double[] real, double[] imag, double[] dstReal, double[] dstImag, int width, int height, double radius, int high);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_freq_energy(
        double[] real, double[] imag, int width, int height, double radius, out double energy);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_complex_view(double[] real, double[] imag, byte[] destination, int count, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_local_peak(byte[] gray, byte[] mask, int width, int height, double level, int minima);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_check_diff(byte[] image, byte[] pattern, byte[] mask, int count, double limit, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_zero_cross(byte[] gray, byte[] mask, int width, int height);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fast_threshold(byte[] gray, byte[] mask, int width, int height, int low, int high, int minimum);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_dyn_threshold(
        byte[] image, byte[] smooth, byte[]? domain, byte[] mask, int count, double offset, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_local_threshold(byte[] gray, byte[] mask, int width, int height, int side, double offset, int light);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_plateau(byte[] gray, byte[]? domain, byte[] mask, int width, int height, int side);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_opencv_threshold(byte[] gray, byte[]? domain, byte[] mask, int count, int level, int inverse);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_bin_threshold(byte[] gray, byte[] mask, int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hysteresis_threshold(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height, double low, double high, double length);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_var_threshold(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height,
        int maskWidth, int maskHeight, double scale, double absolute, int mode);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_sauvola(byte[] gray, byte[]? domain, byte[] mask, int width, int height, int side, double factor);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_dual_labels(
        byte[] gray, byte[]? domain, int[] labels, int width, int height,
        double limit, double strong, int minimum, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_grow(
        byte[] gray, byte[]? domain, int[] labels, int width, int height,
        int[] rows, int[] columns, int seeds, double tolerance, int minimum, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_grow_mean(
        byte[] gray, byte[]? domain, int[] labels, int width, int height,
        int[] rows, int[] columns, int seeds, double tolerance, int minimum, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_grow_n(
        byte[] pixels, int[] labels, int width, int height, int channels,
        double low, double high, int minimum, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_histo_to_thresh(
        double[] counts, int bins, double sigma, int[] lows, int[] highs, out int segments);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_auto_threshold(
        byte[] gray, byte[]? domain, int[] labels, int count, double sigma, out int segments);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_char_threshold(
        byte[] gray, byte[] histo, byte[]? domain, byte[] mask,
        int count, double sigma, double percent, out int limit);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_binary_threshold(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height, int method, int dark, out int used);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_dots_image(
        byte[] gray, byte[]? domain, byte[] mask, int width, int height, int diameter, int kind, double shift);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pyrdown(byte[] source, int width, int height, byte[] destination);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_sobel(byte[] gray, int width, int height, float[] gx, float[] gy, float[] magnitude);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_subpix(
        float[] gray, int width, int height, float[] smooth, int smoothLength, float[] deriv, int derivLength,
        float[] dx, float[] dy, float[] magnitude, float[] normalX, float[] normalY, float[] shift, byte[] center);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_remap(byte[] source, int width, int height, double[] mapX, double[] mapY, byte[] destination);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_row(byte[] row, int width, out double left, out double right);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_scan(
        byte[] gray, int width, int height, double column1, double row1, double column2, double row2,
        double sigma, double threshold, int transition,
        double[]? rows, double[]? columns, double[]? amplitudes, double[]? distances,
        int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_shape_pose(
        float[] modelX, float[] modelY, float[] modelGx, float[] modelGy, int modelCount,
        float[] gx, float[] gy, float[] magnitude, int width, int height, int scale,
        double row, double column, double angle, double score, double minContrast,
        out double outRow, out double outColumn, out double outAngle, out double outScore);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern double vizion_shape_score(
        float[] gx, float[] gy, float[] mag, int width, int height, double column, double row,
        float[] mx, float[] my, float[] mgx, float[] mgy, int count, double minContrast);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern double vizion_ncc_correlate(
        float[] gray, int width, int height, float[] x, float[] y, float[] value,
        int count, double column, double row, int absolute);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_mean(byte[] source, byte[] destination, int width, int height, int maskWidth, int maskHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauss(byte[] source, byte[] destination, int width, int height, int size);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_disk(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height, double radius, int dilate,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_rank(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int maskWidth, int maskHeight, int rank,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_boundary(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height, int outer,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    public static bool TryConnection(Region region, out Region[] objects)
    {
        objects = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        int count = region.Rows.Length;
        if (count == 0)
            return true;
        try
        {
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            var offsets = new int[count];
            var counts = new int[count];
            int found = vizion_connection8(region.Rows, region.Columns, region.Lengths, count, region.Height, rows, columns, lengths, offsets, counts);
            if (found < 0)
                return false;
            objects = new Region[found];
            for (int index = 0; index < found; index++)
            {
                int runCount = counts[index];
                int at = offsets[index];
                var objectRows = new int[runCount];
                var objectColumns = new int[runCount];
                var objectLengths = new int[runCount];
                Array.Copy(rows, at, objectRows, 0, runCount);
                Array.Copy(columns, at, objectColumns, 0, runCount);
                Array.Copy(lengths, at, objectLengths, 0, runCount);
                objects[index] = new Region(region.Width, region.Height, objectRows, objectColumns, objectLengths);
            }
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryAreaCenter(Region region, out int area, out double row, out double column)
    {
        area = 0;
        row = 0;
        column = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_area_center(region.Rows, region.Columns, region.Lengths, region.Rows.Length, out area, out row, out column) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGrayRect(byte[] source, int width, int height, int maskHeight, int maskWidth, bool dilate, byte[] destination)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_gray_rect(source, destination, width, height, maskHeight, maskWidth, dilate ? 1 : 0) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGrayHat(byte[] source, byte[] destination, int width, int height, int channels, byte[] kernel, int kernelHeight, int kernelWidth, bool bothat) =>
        IsLoaded && UseNative && channels is 1 or 3 && kernel.Length >= kernelHeight * kernelWidth
        && Call(() => vizion_gray_hat(source, destination, width, height, channels, kernel, kernelHeight, kernelWidth, bothat ? 1 : 0));

    public static bool TryGraySpot(byte[] source, byte[] destination, int width, int height, int size, bool black) =>
        IsLoaded && UseNative && Call(() => vizion_gray_spot(source, destination, width, height, size, black ? 1 : 0));

    public static bool TryGraySkeleton(byte[] source, byte[] destination, int width, int height) =>
        IsLoaded && UseNative && Call(() => vizion_gray_skeleton(source, destination, width, height));

    public static bool TrySpotVolume(byte[] hat, int width, int height, Region region, byte[]? domain, out double volume)
    {
        volume = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_spot_volume(hat, width, height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, domain, out volume) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGrayReconstruct(byte[] source, byte[] destination, int width, int height, int size, bool closing) =>
        IsLoaded && UseNative && Call(() => vizion_gray_reconstruct(source, destination, width, height, size, closing ? 1 : 0));

    public static bool TrySpotMean(byte[] hat, int width, int height, Region region, byte[]? domain, out double mean)
    {
        mean = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_spot_mean(hat, width, height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, domain, out mean) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TrySpotExtreme(byte[] hat, int width, int height, Region region, byte[]? domain, out int row, out int column, out double peak)
    {
        row = 0;
        column = 0;
        peak = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_spot_extreme(hat, width, height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, domain, out row, out column, out peak) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TrySpotBand(byte[] hat, int width, int height, Region region, byte[]? domain, double low, double high, out Region band)
    {
        band = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_spot_band(hat, width, height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, domain, low, high, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_spot_band(hat, width, height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, domain, low, high, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            band = new Region(width, height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryOpeningGain(byte[] opened, byte[] restored, int width, int height, byte[]? domain, out Region gain)
    {
        gain = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_opening_gain(opened, restored, width, height, domain, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_opening_gain(opened, restored, width, height, domain, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            gain = new Region(width, height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryClosingGain(byte[] closed, byte[] restored, int width, int height, byte[]? domain, out Region gain)
    {
        gain = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_closing_gain(closed, restored, width, height, domain, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_closing_gain(closed, restored, width, height, domain, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            gain = new Region(width, height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGainVolume(byte[] left, byte[] right, int width, int height, Region region, byte[]? domain, out double volume)
    {
        volume = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_gain_volume(left, right, width, height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, domain, out volume) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionKernel(Region region, byte[] kernel, int kernelHeight, int kernelWidth, int mode, out Region output)
    {
        output = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int count = region.Rows.Length;
            int code = vizion_region_kernel(region.Rows, region.Columns, region.Lengths, count, region.Width, region.Height, kernel, kernelHeight, kernelWidth, mode, null, null, null, 0, out int needed);
            if (code != 0)
                return false;
            if (needed == 0)
                return true;
            var rows = new int[needed];
            var columns = new int[needed];
            var lengths = new int[needed];
            code = vizion_region_kernel(region.Rows, region.Columns, region.Lengths, count, region.Width, region.Height, kernel, kernelHeight, kernelWidth, mode, rows, columns, lengths, needed, out int written);
            if (code != 0 || written != needed)
                return false;
            output = new Region(region.Width, region.Height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionSkeleton(Region region, out Region skeleton) =>
        TryRegionRunMorph(region, out skeleton, split: false);

    public static bool TryRegionSplitSkeleton(Region region, out Region arms) =>
        TryRegionRunMorph(region, out arms, split: true);

    static bool TryRegionRunMorph(Region region, out Region output, bool split)
    {
        output = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int count = region.Rows.Length;
            int code = split
                ? vizion_region_split_skeleton(region.Rows, region.Columns, region.Lengths, count, region.Width, region.Height, null, null, null, 0, out int needed)
                : vizion_region_skeleton(region.Rows, region.Columns, region.Lengths, count, region.Width, region.Height, null, null, null, 0, out needed);
            if (code != 0)
                return false;
            if (needed == 0)
                return true;
            var rows = new int[needed];
            var columns = new int[needed];
            var lengths = new int[needed];
            code = split
                ? vizion_region_split_skeleton(region.Rows, region.Columns, region.Lengths, count, region.Width, region.Height, rows, columns, lengths, needed, out int written)
                : vizion_region_skeleton(region.Rows, region.Columns, region.Lengths, count, region.Width, region.Height, rows, columns, lengths, needed, out written);
            if (code != 0 || written != needed)
                return false;
            output = new Region(region.Width, region.Height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionExpand(
        int[] rows, int[] columns, int[] lengths,
        int[] objectOffsets, int[] objectCounts,
        Region forbidden, int width, int height, int iterations, bool regionMode,
        out Region[] objects)
    {
        objects = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        int objectN = objectCounts.Length;
        if (objectN < 1 || objectN > 256)
            return false;
        try
        {
            int code = vizion_region_expand(
                rows, columns, lengths, rows.Length, objectOffsets, objectCounts, objectN,
                forbidden.Rows, forbidden.Columns, forbidden.Lengths, forbidden.Rows.Length,
                width, height, iterations, regionMode ? 1 : 0,
                null, null, null, 0, out int total, null);
            if (code != 0)
                return false;
            var runCounts = new int[objectN];
            if (total == 0)
            {
                objects = new Region[objectN];
                for (int i = 0; i < objectN; i++)
                    objects[i] = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                return true;
            }
            var outRows = new int[total];
            var outColumns = new int[total];
            var outLengths = new int[total];
            code = vizion_region_expand(
                rows, columns, lengths, rows.Length, objectOffsets, objectCounts, objectN,
                forbidden.Rows, forbidden.Columns, forbidden.Lengths, forbidden.Rows.Length,
                width, height, iterations, regionMode ? 1 : 0,
                outRows, outColumns, outLengths, total, out total, runCounts);
            if (code != 0)
                return false;
            var list = new Region[objectN];
            int cursor = 0;
            for (int i = 0; i < objectN; i++)
            {
                int count = runCounts[i];
                if (count <= 0)
                {
                    list[i] = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                    continue;
                }
                var partRows = new int[count];
                var partColumns = new int[count];
                var partLengths = new int[count];
                Array.Copy(outRows, cursor, partRows, 0, count);
                Array.Copy(outColumns, cursor, partColumns, 0, count);
                Array.Copy(outLengths, cursor, partLengths, 0, count);
                cursor += count;
                list[i] = new Region(width, height, partRows, partColumns, partLengths);
            }
            objects = list;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryFillUpShape(Region region, int feature, double minValue, double maxValue, out Region filled)
    {
        filled = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_fill_up_shape(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, feature, minValue, maxValue, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_fill_up_shape(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, feature, minValue, maxValue, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            filled = new Region(region.Width, region.Height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionPrune(
        int[] rows, int[] columns, int[] lengths, int[] objectOffsets, int[] objectCounts,
        int width, int height, int iterations, out Region[] objects)
    {
        objects = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        int objectN = objectCounts.Length;
        try
        {
            int code = vizion_region_prune(rows, columns, lengths, rows.Length, objectOffsets, objectCounts, objectN, width, height, iterations, null, null, null, 0, out int total, null);
            if (code != 0)
                return false;
            var runCounts = new int[objectN];
            if (total == 0)
            {
                objects = Array.Empty<Region>();
                return true;
            }
            var outRows = new int[total];
            var outColumns = new int[total];
            var outLengths = new int[total];
            code = vizion_region_prune(rows, columns, lengths, rows.Length, objectOffsets, objectCounts, objectN, width, height, iterations, outRows, outColumns, outLengths, total, out total, runCounts);
            if (code != 0)
                return false;
            objects = SplitPacked(outRows, outColumns, outLengths, runCounts, width, height);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionHitMiss(Region region, sbyte[] kernel, int kernelHeight, int kernelWidth, out Region found)
    {
        found = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_hitmiss(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, kernel, kernelHeight, kernelWidth, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_region_hitmiss(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, kernel, kernelHeight, kernelWidth, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            found = new Region(region.Width, region.Height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryObjectsCopy(int[] rows, int[] columns, int[] lengths, int[] offsets, int[] counts, int start, int number, int width, int height, out Region[] objects)
    {
        return TryObjects(width, height, out objects, delegate (int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written, int[]? outCounts, out int outN)
        {
            return vizion_objects_copy(rows, columns, lengths, offsets, counts, counts.Length, start, number, outRows, outColumns, outLengths, capacity, out written, outCounts, out outN);
        });
    }

    public static bool TryObjectsRemove(int[] rows, int[] columns, int[] lengths, int[] offsets, int[] counts, int[] drop, int width, int height, out Region[] objects)
    {
        return TryObjects(width, height, out objects, delegate (int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written, int[]? outCounts, out int outN)
        {
            return vizion_objects_remove(rows, columns, lengths, offsets, counts, counts.Length, drop, drop.Length, outRows, outColumns, outLengths, capacity, out written, outCounts, out outN);
        });
    }

    public static bool TryObjectsSplice(
        int[] rows, int[] columns, int[] lengths, int[] offsets, int[] counts,
        int start, int removeN,
        int[] addRows, int[] addColumns, int[] addLengths, int[] addOffsets, int[] addCounts,
        int width, int height, out Region[] objects)
    {
        return TryObjects(width, height, out objects, delegate (int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written, int[]? outCounts, out int outN)
        {
            return vizion_objects_splice(rows, columns, lengths, offsets, counts, counts.Length, start, removeN, addRows, addColumns, addLengths, addOffsets, addCounts, addCounts.Length, outRows, outColumns, outLengths, capacity, out written, outCounts, out outN);
        });
    }

    delegate int ObjectCall(int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written, int[]? outCounts, out int outN);

    static bool TryObjects(int width, int height, out Region[] objects, ObjectCall native)
    {
        objects = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = native(null, null, null, 0, out int total, null, out int outN);
            if (code != 0)
                return false;
            var runCounts = new int[Math.Max(outN, 0)];
            if (total == 0)
            {
                objects = new Region[outN];
                for (int i = 0; i < outN; i++)
                    objects[i] = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                return true;
            }
            var outRows = new int[total];
            var outColumns = new int[total];
            var outLengths = new int[total];
            code = native(outRows, outColumns, outLengths, total, out total, runCounts, out outN);
            if (code != 0)
                return false;
            objects = SplitPacked(outRows, outColumns, outLengths, runCounts, width, height);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    static Region[] SplitPacked(int[] rows, int[] columns, int[] lengths, int[] runCounts, int width, int height)
    {
        var list = new Region[runCounts.Length];
        int cursor = 0;
        for (int i = 0; i < runCounts.Length; i++)
        {
            int count = runCounts[i];
            if (count <= 0)
            {
                list[i] = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                continue;
            }
            var partRows = new int[count];
            var partColumns = new int[count];
            var partLengths = new int[count];
            Array.Copy(rows, cursor, partRows, 0, count);
            Array.Copy(columns, cursor, partColumns, 0, count);
            Array.Copy(lengths, cursor, partLengths, 0, count);
            cursor += count;
            list[i] = new Region(width, height, partRows, partColumns, partLengths);
        }
        return list;
    }

    public static bool TryGrayEllipse(byte[] source, int width, int height, int radius, bool dilate, byte[] destination)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_gray_ellipse(source, destination, width, height, radius, dilate ? 1 : 0) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionRect(int[] rows, int[] columns, int[] lengths, int width, int height, int kernelWidth, int kernelHeight, bool dilate, out Region region)
    {
        return TryRegion(true, rows, columns, lengths, width, height, kernelWidth, kernelHeight, 0, dilate, out region);
    }

    public static bool TryRegionDisk(int[] rows, int[] columns, int[] lengths, int width, int height, double radius, bool dilate, out Region region)
    {
        return TryRegion(false, rows, columns, lengths, width, height, 0, 0, radius, dilate, out region);
    }

    public static bool TryRegionRank(int[] rows, int[] columns, int[] lengths, int width, int height, int maskWidth, int maskHeight, int rank, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_rank(rows, columns, lengths, rows.Length, width, height, maskWidth, maskHeight, rank, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_rank(rows, columns, lengths, rows.Length, width, height, maskWidth, maskHeight, rank, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionBoundary(int[] rows, int[] columns, int[] lengths, int width, int height, bool outer, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_boundary(rows, columns, lengths, rows.Length, width, height, outer ? 1 : 0, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_boundary(rows, columns, lengths, rows.Length, width, height, outer ? 1 : 0, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    static bool TryRegion(bool rectangle, int[] rows, int[] columns, int[] lengths, int width, int height, int kernelWidth, int kernelHeight, double radius, bool dilate, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int count;
            int code = rectangle
                ? vizion_region_rect(rows, columns, lengths, rows.Length, width, height, kernelWidth, kernelHeight, dilate ? 1 : 0, null, null, null, 0, out count)
                : vizion_region_disk(rows, columns, lengths, rows.Length, width, height, radius, dilate ? 1 : 0, null, null, null, 0, out count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            int written;
            code = rectangle
                ? vizion_region_rect(rows, columns, lengths, rows.Length, width, height, kernelWidth, kernelHeight, dilate ? 1 : 0, outRows, outColumns, outLengths, count, out written)
                : vizion_region_disk(rows, columns, lengths, rows.Length, width, height, radius, dilate ? 1 : 0, outRows, outColumns, outLengths, count, out written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryBounds(Region region, out int row1, out int column1, out int row2, out int column2)
    {
        row1 = 0;
        column1 = 0;
        row2 = 0;
        column2 = 0;
        if (!IsLoaded || !UseNative || region.Rows.Length == 0)
            return false;
        try
        {
            return vizion_bounds(region.Rows, region.Columns, region.Lengths, region.Rows.Length, out row1, out column1, out row2, out column2) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionCombine(Region left, Region right, int mode, out Region region)
    {
        region = new Region(left.Width, left.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_combine(left.Rows, left.Columns, left.Lengths, left.Rows.Length, right.Rows, right.Columns, right.Lengths, right.Rows.Length, left.Width, left.Height, mode, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_combine(left.Rows, left.Columns, left.Lengths, left.Rows.Length, right.Rows, right.Columns, right.Lengths, right.Rows.Length, left.Width, left.Height, mode, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(left.Width, left.Height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionComplement(Region source, out Region region)
    {
        region = new Region(source.Width, source.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_complement(source.Rows, source.Columns, source.Lengths, source.Rows.Length, source.Width, source.Height, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return source.Rows.Length == 0;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_complement(source.Rows, source.Columns, source.Lengths, source.Rows.Length, source.Width, source.Height, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(source.Width, source.Height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionGenRect(int row1, int column1, int row2, int column2, int width, int height, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_gen_rect(row1, column1, row2, column2, width, height, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_gen_rect(row1, column1, row2, column2, width, height, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionGenCircle(int row, int column, int radius, int width, int height, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_gen_circle(row, column, radius, width, height, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_gen_circle(row, column, radius, width, height, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryPaintRegionRuns(byte[] pixels, int width, int height, int channels, Region region, int gray, bool margin)
    {
        if (!IsLoaded || !UseNative || region.Rows.Length == 0)
            return false;
        try
        {
            return vizion_paint_region_runs(pixels, width, height, channels, region.Rows, region.Columns, region.Lengths, region.Rows.Length, gray, margin ? 1 : 0) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryCropImage(byte[] source, int sourceWidth, int sourceHeight, int channels, int top, int left, int width, int height, byte[] destination)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_crop_image(source, sourceWidth, sourceHeight, channels, top, left, width, height, destination) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionToBin(Region region, byte[] destination, int foreground, int background)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_to_bin(destination, region.Width, region.Height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, foreground, background) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryDistanceTransform(Region region, int metric, bool foreground, byte[] destination)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_distance_transform(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, foreground ? 1 : 0, destination) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionMove(Region region, int drow, int dcol, out Region moved)
    {
        moved = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_move(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, drow, dcol, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_move(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, drow, dcol, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            moved = new Region(region.Width, region.Height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionMirror(Region region, int mode, out Region mirrored)
    {
        mirrored = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_mirror(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, mode, out int width, out int height, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
            {
                mirrored = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                return true;
            }
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_mirror(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, mode, out width, out height, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            mirrored = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionZoom(Region region, double scaleWidth, double scaleHeight, out Region zoomed)
    {
        zoomed = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_zoom(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, scaleWidth, scaleHeight, out int width, out int height, null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
            {
                zoomed = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                return true;
            }
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = vizion_region_zoom(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, scaleWidth, scaleHeight, out width, out height, outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            zoomed = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    delegate int RegionRunsQuery(int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    static bool TryRegionRuns(RegionRunsQuery query, int width, int height, out Region region)
    {
        region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = query(null, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            var outRows = new int[count];
            var outColumns = new int[count];
            var outLengths = new int[count];
            code = query(outRows, outColumns, outLengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionAffine(Region region, double m00, double m01, double m02, double m10, double m11, double m12, out Region transformed)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_affine(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
            m00, m01, m02, m10, m11, m12, r, c, l, cap, out written), region.Width, region.Height, out transformed);

    public static bool TryRegionClip(Region region, int row1, int column1, int row2, int column2, out Region clipped)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_clip(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, row1, column1, row2, column2, r, c, l, cap, out written), region.Width, region.Height, out clipped);

    public static bool TryRegionFillPolygon(double[] rows, double[] columns, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_fill_polygon(rows, columns, rows.Length, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionGenRect2(double row, double column, double phi, double length1, double length2, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_rect2(row, column, phi, length1, length2, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionGenEllipse(double row, double column, double phi, double radius1, double radius2, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_ellipse(row, column, phi, radius1, radius2, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionEnumeratePoints(Region region, out int[] rows, out int[] columns)
    {
        rows = Array.Empty<int>();
        columns = Array.Empty<int>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_enumerate_points(region.Rows, region.Columns, region.Lengths, region.Rows.Length, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            rows = new int[count];
            columns = new int[count];
            code = vizion_region_enumerate_points(region.Rows, region.Columns, region.Lengths, region.Rows.Length, rows, columns, count, out int written);
            if (code != 0 || written != count)
                return false;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionFromPoints(int[] rows, int[] columns, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_from_points(rows, columns, rows.Length, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionShapeTrans(Region region, int mode, out Region shaped)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_shape_trans(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, mode, r, c, l, cap, out written), region.Width, region.Height, out shaped);

    public static bool TryRegionInnerCircle(Region region, out int row, out int column, out double radius)
    {
        row = 0;
        column = 0;
        radius = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_inner_circle(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, out row, out column, out radius) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionGenLine(int beginRow, int beginCol, int endRow, int endCol, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_line(beginRow, beginCol, endRow, endCol, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionTestPoints(Region region, int[] queryRows, int[] queryCols, out int[] flags)
    {
        flags = Array.Empty<int>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            flags = new int[queryRows.Length];
            return vizion_region_test_points(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, queryRows, queryCols, queryRows.Length, flags) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionTranspose(Region region, double originRow, double originCol, out Region transposed)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_transpose(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, originRow, originCol, r, c, l, cap, out written), region.Width, region.Height, out transposed);

    public static bool TryRegionGenGridLines(int rowSteps, int columnSteps, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_grid_lines(rowSteps, columnSteps, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionFromRuns(int[] rows, int[] begins, int[] ends, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_from_runs(rows, begins, ends, rows.Length, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionContour(Region region, out int[] rows, out int[] columns)
    {
        rows = Array.Empty<int>();
        columns = Array.Empty<int>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_contour(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            rows = new int[count];
            columns = new int[count];
            code = vizion_region_contour(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, rows, columns, count, out int written);
            return code == 0 && written == count;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionProjective(Region region, double[] hom, out Region warped)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_projective(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, hom, hom.Length, r, c, l, cap, out written), region.Width, region.Height, out warped);

    public static bool TryRegionJunctions(Region region, out Region ends, out Region joints)
    {
        ends = new Region(region.Width, region.Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        joints = ends;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_junctions(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                null, null, null, 0, out int endCount, null, null, null, 0, out int jointCount);
            if (code != 0)
                return false;
            int[] endRows = endCount == 0 ? Array.Empty<int>() : new int[endCount];
            int[] endCols = endCount == 0 ? Array.Empty<int>() : new int[endCount];
            int[] endLens = endCount == 0 ? Array.Empty<int>() : new int[endCount];
            int[] jointRows = jointCount == 0 ? Array.Empty<int>() : new int[jointCount];
            int[] jointCols = jointCount == 0 ? Array.Empty<int>() : new int[jointCount];
            int[] jointLens = jointCount == 0 ? Array.Empty<int>() : new int[jointCount];
            code = vizion_region_junctions(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                endCount == 0 ? null : endRows, endCount == 0 ? null : endCols, endCount == 0 ? null : endLens, endCount, out int endWritten,
                jointCount == 0 ? null : jointRows, jointCount == 0 ? null : jointCols, jointCount == 0 ? null : jointLens, jointCount, out int jointWritten);
            if (code != 0 || endWritten != endCount || jointWritten != jointCount)
                return false;
            ends = new Region(region.Width, region.Height, endRows, endCols, endLens);
            joints = new Region(region.Width, region.Height, jointRows, jointCols, jointLens);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionInnerRectangle1(Region region, out int row1, out int column1, out int row2, out int column2)
    {
        row1 = column1 = row2 = column2 = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_inner_rectangle1(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, out row1, out column1, out row2, out column2) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionHamming(Region left, Region right, out int distance, out double similarity)
    {
        distance = 0;
        similarity = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_hamming(left.Rows, left.Columns, left.Lengths, left.Rows.Length,
                right.Rows, right.Columns, right.Lengths, right.Rows.Length,
                left.Width, left.Height, out distance, out similarity) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionPartitionDynamic(Region region, double distance, double percent, out Region[] pieces)
    {
        pieces = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_partition_dynamic(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length,
                region.Width, region.Height, distance, percent,
                null, null, null, null, null, 0, 0, out int runCount, out int pieceCount);
            if (code != 0)
                return false;
            if (pieceCount == 0)
                return true;
            var rows = new int[runCount];
            var columns = new int[runCount];
            var lengths = new int[runCount];
            var offsets = new int[pieceCount];
            var counts = new int[pieceCount];
            code = vizion_region_partition_dynamic(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length,
                region.Width, region.Height, distance, percent,
                rows, columns, lengths, offsets, counts, runCount, pieceCount, out int written, out int found);
            if (code != 0 || written != runCount || found != pieceCount)
                return false;
            pieces = new Region[pieceCount];
            for (int index = 0; index < pieceCount; index++)
            {
                int runCountOne = counts[index];
                int at = offsets[index];
                var objectRows = new int[runCountOne];
                var objectColumns = new int[runCountOne];
                var objectLengths = new int[runCountOne];
                Array.Copy(rows, at, objectRows, 0, runCountOne);
                Array.Copy(columns, at, objectColumns, 0, runCountOne);
                Array.Copy(lengths, at, objectLengths, 0, runCountOne);
                pieces[index] = new Region(region.Width, region.Height, objectRows, objectColumns, objectLengths);
            }
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionSymmDifference(Region left, Region right, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_symm_difference(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, r, c, l, cap, out written), left.Width, left.Height, out region);

    public static bool TryRegionNear(Region left, Region right, double maxDistance, out bool near)
    {
        near = false;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_region_near(left.Rows, left.Columns, left.Lengths, left.Rows.Length,
                    right.Rows, right.Columns, right.Lengths, right.Rows.Length,
                    left.Width, left.Height, maxDistance, out int flag) != 0)
                return false;
            near = flag != 0;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionEliminateRuns(Region region, int elimShorter, out Region clipped)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_eliminate_runs(
            region.Rows, region.Columns, region.Lengths, region.Rows.Length,
            region.Width, region.Height, elimShorter, r, c, l, cap, out written), region.Width, region.Height, out clipped);

    public static bool TryRegionHoles(Region region, out Region holes)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_holes(
            region.Rows, region.Columns, region.Lengths, region.Rows.Length,
            region.Width, region.Height, r, c, l, cap, out written), region.Width, region.Height, out holes);

    public static bool TryRegionPolygon(Region region, double tolerance, out int[] rows, out int[] columns)
    {
        rows = Array.Empty<int>();
        columns = Array.Empty<int>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_polygon(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, tolerance, null, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            rows = new int[count];
            columns = new int[count];
            code = vizion_region_polygon(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, tolerance, rows, columns, count, out int written);
            return code == 0 && written == count;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionGenCircleSector(double row, double column, double radius, double startAngle, double endAngle, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_circle_sector(row, column, radius, startAngle, endAngle, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionGenEllipseSector(double row, double column, double phi, double radius1, double radius2, double startAngle, double endAngle, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_ellipse_sector(row, column, phi, radius1, radius2, startAngle, endAngle, width, height, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionSubset(Region left, Region right, out bool subset)
    {
        subset = false;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_region_subset(left.Rows, left.Columns, left.Lengths, left.Rows.Length, right.Rows, right.Columns, right.Lengths, right.Rows.Length, left.Width, left.Height, out int flag) != 0)
                return false;
            subset = flag != 0;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionEqual(Region left, Region right, out bool equal)
    {
        equal = false;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_region_equal(left.Rows, left.Columns, left.Lengths, left.Rows.Length, right.Rows, right.Columns, right.Lengths, right.Rows.Length, left.Width, left.Height, out int flag) != 0)
                return false;
            equal = flag != 0;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionPaintLabel(byte[] labels, Region region, int label)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_paint_label(labels, region.Width, region.Height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, label) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryLabelToRegion(byte[] gray, int width, int height, out Region[] objects)
    {
        objects = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_label_to_region(gray, width, height, null, null, null, null, null, 0, 0, out int runCount, out int objectCount);
            if (code != 0)
                return false;
            if (objectCount == 0)
                return true;
            var rows = new int[runCount];
            var columns = new int[runCount];
            var lengths = new int[runCount];
            var offsets = new int[objectCount];
            var counts = new int[objectCount];
            code = vizion_label_to_region(gray, width, height, rows, columns, lengths, offsets, counts, runCount, objectCount, out int written, out int found);
            if (code != 0 || written != runCount || found != objectCount)
                return false;
            objects = new Region[objectCount];
            for (int index = 0; index < objectCount; index++)
            {
                int runCountOne = counts[index];
                int at = offsets[index];
                var objectRows = new int[runCountOne];
                var objectColumns = new int[runCountOne];
                var objectLengths = new int[runCountOne];
                Array.Copy(rows, at, objectRows, 0, runCountOne);
                Array.Copy(columns, at, objectColumns, 0, runCountOne);
                Array.Copy(lengths, at, objectLengths, 0, runCountOne);
                objects[index] = new Region(width, height, objectRows, objectColumns, objectLengths);
            }
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionBox(Region region, out int row1, out int column1, out int row2, out int column2)
    {
        row1 = column1 = row2 = column2 = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_box(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, out row1, out column1, out row2, out column2) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TrySpatialHit(int row1, int column1, int row2, int column2, int refRow1, int refColumn1, int refRow2, int refColumn2, int direction, out bool hit)
    {
        hit = false;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_spatial_hit(row1, column1, row2, column2, refRow1, refColumn1, refRow2, refColumn2, direction, out int flag) != 0)
                return false;
            hit = flag != 0;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryThicknessImage(Region region, int metric, byte[] destination)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_thickness_image(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, destination) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryThicknessPeak(Region region, int metric, out int row, out int column, out double distance)
    {
        row = 0;
        column = 0;
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_thickness_peak(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, out row, out column, out distance) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryThicknessNeck(Region region, int metric, out int row, out int column, out double distance)
    {
        row = 0;
        column = 0;
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_thickness_neck(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, out row, out column, out distance) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryThicknessMean(Region region, int metric, out double mean)
    {
        mean = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_thickness_mean(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, out mean) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryNeckRatio(Region region, int metric, out double ratio)
    {
        ratio = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_neck_ratio(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, out ratio) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryThicknessSum(Region region, int metric, out double sum)
    {
        sum = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_thickness_sum(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, metric, out sum) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryBandThickness(Region region, double low, double high, int metric, out Region band)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_band_thickness(
            region.Rows, region.Columns, region.Lengths, region.Rows.Length,
            region.Width, region.Height, low, high, metric, r, c, l, cap, out written), region.Width, region.Height, out band);

    public static bool TryRegionOverlap(Region left, Region right, out int inter, out int only, out int unionArea, out int area)
    {
        inter = only = unionArea = area = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_region_overlap(
                left.Rows, left.Columns, left.Lengths, left.Rows.Length,
                right.Rows, right.Columns, right.Lengths, right.Rows.Length,
                left.Width, left.Height, out inter, out only, out unionArea, out area) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionXor(Region left, Region right, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_xor(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, r, c, l, cap, out written), left.Width, left.Height, out region);

    static bool TryDistanceCall(Func<int> call)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return call() == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryDistanceObjects(Region left, Region right, int metric, out double distance)
    {
        distance = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_distance_objects(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out value));
        distance = value;
        return ok;
    }

    public static bool TryDistanceObjectsFar(Region left, Region right, int metric, out double distance)
    {
        distance = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_distance_objects_far(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out value));
        distance = value;
        return ok;
    }

    public static bool TryNearestObjectPoint(Region left, Region right, int metric, out int row1, out int column1, out int row2, out int column2, out double distance)
    {
        row1 = column1 = row2 = column2 = 0;
        distance = 0;
        int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_nearest_object_point(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out r1, out c1, out r2, out c2, out value));
        row1 = r1;
        column1 = c1;
        row2 = r2;
        column2 = c2;
        distance = value;
        return ok;
    }

    public static bool TryFarthestObjectPoint(Region left, Region right, int metric, out int row1, out int column1, out int row2, out int column2, out double distance)
    {
        row1 = column1 = row2 = column2 = 0;
        distance = 0;
        int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_farthest_object_point(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out r1, out c1, out r2, out c2, out value));
        row1 = r1;
        column1 = c1;
        row2 = r2;
        column2 = c2;
        distance = value;
        return ok;
    }

    public static bool TryCentroidOffset(Region left, Region right, out double row, out double column)
    {
        row = column = 0;
        double r = 0, c = 0;
        bool ok = TryDistanceCall(() => vizion_centroid_offset(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, out r, out c));
        row = r;
        column = c;
        return ok;
    }

    public static bool TryCentroidDistance(Region left, Region right, int metric, out double distance)
    {
        distance = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_centroid_distance(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out value));
        distance = value;
        return ok;
    }

    public static bool TryFacingRegion(Region left, Region right, int metric, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_facing_region(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, r, c, l, cap, out written), left.Width, left.Height, out region);

    public static bool TryRegionAngle(Region left, Region right, out double angle)
    {
        angle = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_region_angle(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, out value));
        angle = value;
        return ok;
    }

    public static bool TrySelectSide(Region left, Region right, int side, out int keep)
    {
        keep = 0;
        int value = 0;
        bool ok = TryDistanceCall(() => vizion_select_side(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, side, out value));
        keep = value;
        return ok;
    }

    public static bool TryGapRegion(Region left, Region right, int metric, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_gap_region(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, r, c, l, cap, out written), left.Width, left.Height, out region);

    public static bool TryGapArea(Region left, Region right, int metric, out double area)
    {
        area = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_gap_area(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out value));
        area = value;
        return ok;
    }

    public static bool TryGapWidth(Region left, Region right, int metric, out double width)
    {
        width = 0;
        double value = 0;
        bool ok = TryDistanceCall(() => vizion_gap_width(
            left.Rows, left.Columns, left.Lengths, left.Rows.Length,
            right.Rows, right.Columns, right.Lengths, right.Rows.Length,
            left.Width, left.Height, metric, out value));
        width = value;
        return ok;
    }

    public static bool TryPartitionOwner(IReadOnlyList<Region> regions, Region? domain, int metric, out int[] owner)
    {
        owner = Array.Empty<int>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        int[]? domainRows = null;
        int[]? domainColumns = null;
        int[]? domainLengths = null;
        int domainCount = -1;
        if (domain != null)
        {
            domainRows = domain.Rows;
            domainColumns = domain.Columns;
            domainLengths = domain.Lengths;
            domainCount = domain.Rows.Length;
        }
        var map = new int[regions[0].Width * regions[0].Height];
        bool ok = TryDistanceCall(() => vizion_partition_owner(
            rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
            regions[0].Width, regions[0].Height, metric,
            domainRows, domainColumns, domainLengths, domainCount, map));
        if (ok)
            owner = map;
        return ok;
    }

    public static bool TryTieRegion(IReadOnlyList<Region> regions, int metric, out Region region)
    {
        region = new Region(regions[0].Width, regions[0].Height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (regions == null || regions.Count == 0)
            return false;
        Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
        return TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_tie_region(
            rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
            regions[0].Width, regions[0].Height, metric, r, c, l, cap, out written), regions[0].Width, regions[0].Height, out region);
    }

    public static bool TryRegionDefects(Region region, double minDepth, int metric, out Region[] defects, out double[] depths, out int[] pointRows, out int[] pointColumns)
    {
        defects = Array.Empty<Region>();
        depths = Array.Empty<double>();
        pointRows = Array.Empty<int>();
        pointColumns = Array.Empty<int>();
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            int code = vizion_region_defects(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length,
                region.Width, region.Height, minDepth, metric,
                null, null, null, 0, out int written,
                null, null, 0, out int defectCount,
                null, null, null);
            if (code != 0 || defectCount < 0 || written < 0)
                return false;
            if (defectCount == 0)
                return written == 0;
            var rows = new int[Math.Max(written, 1)];
            var columns = new int[Math.Max(written, 1)];
            var lengths = new int[Math.Max(written, 1)];
            var offsets = new int[defectCount];
            var counts = new int[defectCount];
            var depthValues = new double[defectCount];
            var rowsOut = new int[defectCount];
            var colsOut = new int[defectCount];
            code = vizion_region_defects(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length,
                region.Width, region.Height, minDepth, metric,
                rows, columns, lengths, written, out int filled,
                offsets, counts, defectCount, out int filledDefects,
                depthValues, rowsOut, colsOut);
            if (code != 0 || filled != written || filledDefects != defectCount)
                return false;
            var pieces = new Region[defectCount];
            for (int i = 0; i < defectCount; i++)
            {
                int offset = offsets[i];
                int count = counts[i];
                if (offset < 0 || count < 0 || offset > written - count)
                    return false;
                var pieceRows = new int[count];
                var pieceCols = new int[count];
                var pieceLens = new int[count];
                Array.Copy(rows, offset, pieceRows, 0, count);
                Array.Copy(columns, offset, pieceCols, 0, count);
                Array.Copy(lengths, offset, pieceLens, 0, count);
                pieces[i] = new Region(region.Width, region.Height, pieceRows, pieceCols, pieceLens);
            }
            defects = pieces;
            depths = depthValues;
            pointRows = rowsOut;
            pointColumns = colsOut;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionNesting(IReadOnlyList<Region> regions, out int[] holders, out int[] inside, out int[] depth)
    {
        holders = Array.Empty<int>();
        inside = Array.Empty<int>();
        depth = Array.Empty<int>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            var holderValues = new int[regions.Count];
            var insideValues = new int[regions.Count];
            var depthValues = new int[regions.Count];
            int code = vizion_region_nesting(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, holderValues, insideValues, depthValues);
            if (code != 0)
                return false;
            holders = holderValues;
            inside = insideValues;
            depth = depthValues;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionBorder(IReadOnlyList<Region> regions, out int[] top, out int[] bottom, out int[] left, out int[] right, out int[] distance, out int[] pointRows, out int[] pointColumns, out int[] sides)
    {
        top = Array.Empty<int>();
        bottom = Array.Empty<int>();
        left = Array.Empty<int>();
        right = Array.Empty<int>();
        distance = Array.Empty<int>();
        pointRows = Array.Empty<int>();
        pointColumns = Array.Empty<int>();
        sides = Array.Empty<int>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            var topValues = new int[regions.Count];
            var bottomValues = new int[regions.Count];
            var leftValues = new int[regions.Count];
            var rightValues = new int[regions.Count];
            var distanceValues = new int[regions.Count];
            var rowValues = new int[regions.Count];
            var columnValues = new int[regions.Count];
            var sideValues = new int[regions.Count];
            int code = vizion_region_border(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height,
                topValues, bottomValues, leftValues, rightValues, distanceValues,
                rowValues, columnValues, sideValues);
            if (code != 0)
                return false;
            top = topValues;
            bottom = bottomValues;
            left = leftValues;
            right = rightValues;
            distance = distanceValues;
            pointRows = rowValues;
            pointColumns = columnValues;
            sides = sideValues;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionNeighbors(IReadOnlyList<Region> regions, int metric, double maxDistance, out double[] distances, out int[] indexes, out int[] pointRows, out int[] pointColumns, out int[] counts)
    {
        distances = Array.Empty<double>();
        indexes = Array.Empty<int>();
        pointRows = Array.Empty<int>();
        pointColumns = Array.Empty<int>();
        counts = Array.Empty<int>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count < 2)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] objectCounts);
            var distanceValues = new double[regions.Count];
            var indexValues = new int[regions.Count];
            var rowValues = new int[regions.Count];
            var columnValues = new int[regions.Count];
            var countValues = new int[regions.Count];
            int code = vizion_region_neighbors(
                rows, columns, lengths, rows.Length, offsets, objectCounts, regions.Count,
                regions[0].Width, regions[0].Height, metric, maxDistance,
                distanceValues, indexValues, rowValues, columnValues, countValues);
            if (code != 0)
                return false;
            distances = distanceValues;
            indexes = indexValues;
            pointRows = rowValues;
            pointColumns = columnValues;
            counts = countValues;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    static bool TryRegionNeighborPieces(
        IReadOnlyList<Region> regions, double maxDistance, int metric, bool union,
        out Region[] pieces)
    {
        pieces = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count < 2)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int written;
            int pieceCount;
            int code = union
                ? vizion_region_union_touching(
                    rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                    regions[0].Width, regions[0].Height, maxDistance, metric,
                    null, null, null, 0, out written,
                    null, null, 0, out pieceCount)
                : vizion_region_contact(
                    rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                    regions[0].Width, regions[0].Height, maxDistance, metric,
                    null, null, null, 0, out written,
                    null, null, 0, out pieceCount);
            if (code != 0 || pieceCount < 0 || written < 0)
                return false;
            if (pieceCount == 0)
                return written == 0;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var pieceOffsets = new int[pieceCount];
            var pieceCounts = new int[pieceCount];
            int filled;
            int filledPieces;
            code = union
                ? vizion_region_union_touching(
                    rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                    regions[0].Width, regions[0].Height, maxDistance, metric,
                    outRows, outColumns, outLengths, written, out filled,
                    pieceOffsets, pieceCounts, pieceCount, out filledPieces)
                : vizion_region_contact(
                    rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                    regions[0].Width, regions[0].Height, maxDistance, metric,
                    outRows, outColumns, outLengths, written, out filled,
                    pieceOffsets, pieceCounts, pieceCount, out filledPieces);
            if (code != 0 || filled != written || filledPieces != pieceCount)
                return false;
            var kept = new Region[pieceCount];
            for (int i = 0; i < pieceCount; i++)
            {
                int offset = pieceOffsets[i];
                int count = pieceCounts[i];
                if (offset < 0 || count < 0 || offset > written - count)
                    return false;
                var pieceRows = new int[count];
                var pieceCols = new int[count];
                var pieceLens = new int[count];
                Array.Copy(outRows, offset, pieceRows, 0, count);
                Array.Copy(outColumns, offset, pieceCols, 0, count);
                Array.Copy(outLengths, offset, pieceLens, 0, count);
                kept[i] = new Region(regions[0].Width, regions[0].Height, pieceRows, pieceCols, pieceLens);
            }
            pieces = kept;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionContact(IReadOnlyList<Region> regions, double maxDistance, int metric, out Region[] pieces)
    {
        return TryRegionNeighborPieces(regions, maxDistance, metric, false, out pieces);
    }

    public static bool TryRegionUnionTouching(IReadOnlyList<Region> regions, double maxDistance, int metric, out Region[] pieces)
    {
        return TryRegionNeighborPieces(regions, maxDistance, metric, true, out pieces);
    }

    public static bool TryRegionShapeScores(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, int method, out double[] scores)
    {
        scores = Array.Empty<double>();
        if (!IsLoaded || !UseNative || regions == null || pattern == null || regions.Count == 0 || pattern.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            Operators.PackObjects(pattern, out int[] patRows, out int[] patColumns, out int[] patLengths, out int[] patOffsets, out int[] patCounts);
            var values = new double[regions.Count];
            int code = vizion_region_shape_scores(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                patRows, patColumns, patLengths, patRows.Length, patOffsets, patCounts, pattern.Count,
                regions[0].Width, regions[0].Height, pattern[0].Width, pattern[0].Height, method,
                values);
            if (code != 0)
                return false;
            scores = values;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    static Region[] AlignPieces(int width, int height, int[] rows, int[] columns, int[] lengths, int[] offsets, int[] counts, int written, int pieces)
    {
        var kept = new Region[pieces];
        for (int i = 0; i < pieces; i++)
        {
            int offset = offsets[i];
            int count = counts[i];
            if (offset < 0 || count < 0 || offset > written - count)
                throw new InvalidOperationException("對齊行程超出範圍");
            var pieceRows = new int[count];
            var pieceCols = new int[count];
            var pieceLens = new int[count];
            Array.Copy(rows, offset, pieceRows, 0, count);
            Array.Copy(columns, offset, pieceCols, 0, count);
            Array.Copy(lengths, offset, pieceLens, 0, count);
            kept[i] = new Region(width, height, pieceRows, pieceCols, pieceLens);
        }
        return kept;
    }

    public static bool TryRegionAlignPose(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, out double[] drow, out double[] dcol, out double[] dphi)
    {
        drow = Array.Empty<double>();
        dcol = Array.Empty<double>();
        dphi = Array.Empty<double>();
        if (!IsLoaded || !UseNative || regions == null || pattern == null || regions.Count == 0 || pattern.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            Operators.PackObjects(pattern, out int[] patRows, out int[] patColumns, out int[] patLengths, out int[] patOffsets, out int[] patCounts);
            var rowValues = new double[regions.Count];
            var colValues = new double[regions.Count];
            var phiValues = new double[regions.Count];
            int code = vizion_region_align_pose(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                patRows, patColumns, patLengths, patRows.Length, patOffsets, patCounts, pattern.Count,
                regions[0].Width, regions[0].Height, rowValues, colValues, phiValues);
            if (code != 0)
                return false;
            drow = rowValues;
            dcol = colValues;
            dphi = phiValues;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionAlignApply(IReadOnlyList<Region> regions, IReadOnlyList<Region> pattern, int mode,
        out double[] overlap, out double[] mismatch, out double[] cover, out Region[] placed, out Region[] missed)
    {
        overlap = Array.Empty<double>();
        mismatch = Array.Empty<double>();
        cover = Array.Empty<double>();
        placed = Array.Empty<Region>();
        missed = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || pattern == null || regions.Count == 0 || pattern.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            Operators.PackObjects(pattern, out int[] patRows, out int[] patColumns, out int[] patLengths, out int[] patOffsets, out int[] patCounts);
            var overlapValues = new double[regions.Count];
            var mismatchValues = new double[regions.Count];
            var coverValues = new double[regions.Count];
            int code = vizion_region_align_apply(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                patRows, patColumns, patLengths, patRows.Length, patOffsets, patCounts, pattern.Count,
                regions[0].Width, regions[0].Height, mode,
                overlapValues, mismatchValues, coverValues,
                null, null, null, 0, out int placedWritten,
                null, null, 0, out int placedPieces,
                null, null, null, 0, out int missWritten,
                null, null, 0, out int missPieces);
            if (code != 0 || placedPieces < 0 || missPieces < 0 || placedWritten < 0 || missWritten < 0)
                return false;
            var placedRows = new int[Math.Max(placedWritten, 1)];
            var placedColumns = new int[Math.Max(placedWritten, 1)];
            var placedLengths = new int[Math.Max(placedWritten, 1)];
            var placedOffsets = new int[Math.Max(placedPieces, 1)];
            var placedCounts = new int[Math.Max(placedPieces, 1)];
            var missRows = new int[Math.Max(missWritten, 1)];
            var missColumns = new int[Math.Max(missWritten, 1)];
            var missLengths = new int[Math.Max(missWritten, 1)];
            var missOffsets = new int[Math.Max(missPieces, 1)];
            var missCounts = new int[Math.Max(missPieces, 1)];
            int filledPlaced;
            int filledPlacedPieces;
            int filledMiss;
            int filledMissPieces;
            code = vizion_region_align_apply(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                patRows, patColumns, patLengths, patRows.Length, patOffsets, patCounts, pattern.Count,
                regions[0].Width, regions[0].Height, mode,
                overlapValues, mismatchValues, coverValues,
                placedRows, placedColumns, placedLengths, placedWritten, out filledPlaced,
                placedOffsets, placedCounts, placedPieces, out filledPlacedPieces,
                missRows, missColumns, missLengths, missWritten, out filledMiss,
                missOffsets, missCounts, missPieces, out filledMissPieces);
            if (code != 0 || filledPlaced != placedWritten || filledPlacedPieces != placedPieces || filledMiss != missWritten || filledMissPieces != missPieces)
                return false;
            overlap = overlapValues;
            mismatch = mismatchValues;
            cover = coverValues;
            placed = placedPieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, placedRows, placedColumns, placedLengths, placedOffsets, placedCounts, placedWritten, placedPieces);
            missed = missPieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, missRows, missColumns, missLengths, missOffsets, missCounts, missWritten, missPieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    public static bool TryRegionHuMoments(IReadOnlyList<Region> regions, out double[] hu)
    {
        hu = Array.Empty<double>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            var values = new double[regions.Count * 7];
            int code = vizion_region_hu_moments(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, values);
            if (code != 0)
                return false;
            hu = values;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionGridView(IReadOnlyList<Region> regions, double gap, out Operators.GridView view)
    {
        view = new Operators.GridView();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int objects = regions.Count;
            var rowIndex = new int[objects];
            var colIndex = new int[objects];
            var sortOrder = new int[objects];
            var objectRow = new double[objects];
            var objectCol = new double[objects];
            var clusterRow = new double[objects];
            int code = vizion_region_grid_view(
                rows, columns, lengths, rows.Length, offsets, counts, objects,
                regions[0].Width, regions[0].Height, gap,
                rowIndex, colIndex, sortOrder, out int clusters, out int maxCol,
                out double rowPitch, out double colPitch, out double origin,
                objectRow, objectCol, clusterRow);
            if (code != 0 || clusters < 1 || clusters > objects)
                return false;
            var trimmed = new double[clusters];
            Array.Copy(clusterRow, trimmed, clusters);
            view.Rows = objectRow;
            view.Cols = objectCol;
            view.RowIndex = rowIndex;
            view.ColIndex = colIndex;
            view.SortOrder = sortOrder;
            view.ClusterRow = trimmed;
            view.Clusters = clusters;
            view.MaxCol = maxCol;
            view.RowPitch = rowPitch;
            view.Pitch = colPitch;
            view.Origin = origin;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionMissingCell(IReadOnlyList<Region> regions, double gap, out Region[] missing)
    {
        missing = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_missing_cell(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, gap,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_missing_cell(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, gap,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            missing = pieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    public static bool TryRegionGridLabel(IReadOnlyList<Region> regions, double gap, out byte[] label)
    {
        label = Array.Empty<byte>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int width = regions[0].Width;
            int height = regions[0].Height;
            if (width < 1 || height < 1 || width > int.MaxValue / height)
                return false;
            var pixels = new byte[width * height];
            int code = vizion_region_grid_label(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                width, height, gap, pixels);
            if (code != 0)
                return false;
            label = pixels;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionStripeFacts(IReadOnlyList<Region> regions, out Operators.StripeFacts facts)
    {
        facts = new Operators.StripeFacts();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int objects = regions.Count;
            var rowRuns = new int[objects];
            var colRuns = new int[objects];
            var longestRows = new int[objects];
            var longestCols = new int[objects];
            var rowGaps = new int[objects];
            var colGaps = new int[objects];
            int code = vizion_region_stripe_facts(
                rows, columns, lengths, rows.Length, offsets, counts, objects,
                regions[0].Width, regions[0].Height,
                rowRuns, colRuns, longestRows, longestCols, rowGaps, colGaps);
            if (code != 0)
                return false;
            facts.RowRuns = rowRuns;
            facts.ColRuns = colRuns;
            facts.LongestRows = longestRows;
            facts.LongestCols = longestCols;
            facts.RowGaps = rowGaps;
            facts.ColGaps = colGaps;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionStripeKeep(IReadOnlyList<Region> regions, int direction, out Region[] stripes)
    {
        stripes = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_stripe_keep(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, direction,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_stripe_keep(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, direction,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            stripes = pieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    internal static bool TryRegionSymmetryFacts(IReadOnlyList<Region> regions, int axis, out Operators.SymmetryFacts facts)
    {
        facts = new Operators.SymmetryFacts();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int objects = regions.Count;
            var score = new double[objects];
            var miss = new double[objects];
            var centerRow = new double[objects];
            var centerCol = new double[objects];
            int code = vizion_region_symmetry_facts(
                rows, columns, lengths, rows.Length, offsets, counts, objects,
                regions[0].Width, regions[0].Height, axis,
                score, miss, centerRow, centerCol);
            if (code != 0)
                return false;
            facts.Score = score;
            facts.Miss = miss;
            facts.Row = centerRow;
            facts.Column = centerCol;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionSymmetryPiece(IReadOnlyList<Region> regions, int axis, int mode, out Region[] pieces)
    {
        pieces = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_symmetry_piece(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, axis, mode,
                null, null, null, 0, out int written, null, null, 0, out int pieceCount);
            if (code != 0 || written < 0 || pieceCount < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieceCount, 1)];
            var outCounts = new int[Math.Max(pieceCount, 1)];
            code = vizion_region_symmetry_piece(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, axis, mode,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieceCount, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieceCount)
                return false;
            pieces = pieceCount == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieceCount);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    internal static bool TryRegionEndFacts(IReadOnlyList<Region> regions, out Operators.EndFacts facts)
    {
        facts = new Operators.EndFacts();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int objects = regions.Count;
            var topRow = new double[objects];
            var topCol = new double[objects];
            var bottomRow = new double[objects];
            var bottomCol = new double[objects];
            var leftRow = new double[objects];
            var leftCol = new double[objects];
            var rightRow = new double[objects];
            var rightCol = new double[objects];
            int code = vizion_region_end_facts(
                rows, columns, lengths, rows.Length, offsets, counts, objects,
                regions[0].Width, regions[0].Height,
                topRow, topCol, bottomRow, bottomCol, leftRow, leftCol, rightRow, rightCol);
            if (code != 0)
                return false;
            facts.TopRow = topRow;
            facts.TopColumn = topCol;
            facts.BottomRow = bottomRow;
            facts.BottomColumn = bottomCol;
            facts.LeftRow = leftRow;
            facts.LeftColumn = leftCol;
            facts.RightRow = rightRow;
            facts.RightColumn = rightCol;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionEndEdge(IReadOnlyList<Region> regions, int side, out Region[] edges)
    {
        edges = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_end_edge(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, side,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_end_edge(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, side,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            edges = pieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    internal static bool TryRegionHoleFacts(IReadOnlyList<Region> regions, out Operators.HoleFacts facts)
    {
        facts = new Operators.HoleFacts();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int objects = regions.Count;
            var holeCount = new int[objects];
            var ratio = new double[objects];
            int code = vizion_region_hole_facts(
                rows, columns, lengths, rows.Length, offsets, counts, objects,
                regions[0].Width, regions[0].Height, holeCount, ratio);
            if (code != 0)
                return false;
            facts.Count = holeCount;
            facts.Ratio = ratio;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionHolePiece(IReadOnlyList<Region> regions, int mode, out Region[] piecesOut)
    {
        piecesOut = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_hole_piece(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, mode,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_hole_piece(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, mode,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            piecesOut = pieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    internal static bool TryRegionWindowFacts(IReadOnlyList<Region> regions, int row1, int column1, int row2, int column2, int metric, out Operators.WindowFacts facts)
    {
        facts = new Operators.WindowFacts();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int objects = regions.Count;
            var inside = new int[objects];
            var outside = new int[objects];
            var ratio = new double[objects];
            var depth = new int[objects];
            int code = vizion_region_window_facts(
                rows, columns, lengths, rows.Length, offsets, counts, objects,
                regions[0].Width, regions[0].Height, row1, column1, row2, column2, metric,
                inside, outside, ratio, depth);
            if (code != 0)
                return false;
            facts.Inside = inside;
            facts.Outside = outside;
            facts.Ratio = ratio;
            facts.Depth = depth;
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionWindowOverflow(IReadOnlyList<Region> regions, int row1, int column1, int row2, int column2, out Region[] overflow)
    {
        overflow = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_window_overflow(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, row1, column1, row2, column2,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_window_overflow(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, row1, column1, row2, column2,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            overflow = pieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    internal static bool TryRegionTestPointsUnion(IReadOnlyList<Region> regions, int[] queryRows, int[] queryCols, out int[] flags)
    {
        flags = Array.Empty<int>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0 || queryRows == null || queryCols == null)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            flags = new int[queryRows.Length];
            return vizion_region_test_points_union(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, queryRows, queryCols, queryRows.Length, flags) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionFillPolyCv(double[] rows, double[] columns, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_fill_poly_cv(rows, columns, rows.Length, width, height, r, c, l, cap, out written), width, height, out region);

    internal static bool TryRegionFillPolyXld(EdgePoint[][] contours, int width, int height, out Region[] piecesOut)
    {
        piecesOut = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || contours == null || contours.Length == 0)
            return false;
        try
        {
            int pointCount = 0;
            var offsets = new int[contours.Length];
            var counts = new int[contours.Length];
            for (int i = 0; i < contours.Length; i++)
            {
                if (contours[i] == null)
                    return false;
                offsets[i] = pointCount;
                counts[i] = contours[i].Length;
                pointCount += counts[i];
            }
            var rows = new double[Math.Max(pointCount, 1)];
            var columns = new double[Math.Max(pointCount, 1)];
            int cursor = 0;
            for (int i = 0; i < contours.Length; i++)
            {
                for (int p = 0; p < contours[i].Length; p++)
                {
                    rows[cursor] = contours[i][p].Row;
                    columns[cursor] = contours[i][p].Column;
                    cursor++;
                }
            }
            int code = vizion_region_fill_poly_xld(
                rows, columns, pointCount, offsets, counts, contours.Length, width, height,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_fill_poly_xld(
                rows, columns, pointCount, offsets, counts, contours.Length, width, height,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            piecesOut = pieces == 0 ? Array.Empty<Region>() : AlignPieces(width, height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    internal static bool TryRegionRemoveNoise(IReadOnlyList<Region> regions, int mode, out Region[] piecesOut)
    {
        piecesOut = Array.Empty<Region>();
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int code = vizion_region_remove_noise(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, mode,
                null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || written < 0 || pieces < 0)
                return false;
            var outRows = new int[Math.Max(written, 1)];
            var outColumns = new int[Math.Max(written, 1)];
            var outLengths = new int[Math.Max(written, 1)];
            var outOffsets = new int[Math.Max(pieces, 1)];
            var outCounts = new int[Math.Max(pieces, 1)];
            code = vizion_region_remove_noise(
                rows, columns, lengths, rows.Length, offsets, counts, regions.Count,
                regions[0].Width, regions[0].Height, mode,
                outRows, outColumns, outLengths, written, out int filled, outOffsets, outCounts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            piecesOut = pieces == 0 ? Array.Empty<Region>() : AlignPieces(regions[0].Width, regions[0].Height, outRows, outColumns, outLengths, outOffsets, outCounts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    public static bool TryRegionGenHline(double phi, double distance, int width, int height, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_hline(phi, distance, width, height, r, c, l, cap, out written), width, height, out region);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_random(
        int width, int height, double percent,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_thickness(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height, out int thickness);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_histo(
        double[] values, int count, double row, double column, double scale,
        out int outWidth, out int outHeight,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gen_random_rects(
        int wide, int tall, int count,
        out int outWidth, out int outHeight,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written,
        int[]? outOffsets, int[]? outCounts, int pieceCap, out int pieces);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_hamming_change(
        int[] rows, int[] columns, int[] lengths, int runCount,
        int[]? offsets, int[]? counts, int objects,
        int width, int height, int distance,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_chain(
        int[] rows, int[] columns, int[] lengths, int count,
        int width, int height,
        out int startRow, out int startColumn, int[]? chain, int capacity, out int written);

    public static bool TryRegionGenRandom(int width, int height, double percent, out Region region)
        => TryRegionRuns((int[]? r, int[]? c, int[]? l, int cap, out int written) => vizion_region_gen_random(width, height, percent, r, c, l, cap, out written), width, height, out region);

    public static bool TryRegionThickness(Region region, out int thickness)
    {
        thickness = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            return vizion_region_thickness(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, out thickness) == 0;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionGenHisto(double[] values, double row, double column, double scale, out Region region)
    {
        region = new Region(1, 1, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative || values == null)
            return false;
        try
        {
            int code = vizion_region_gen_histo(values, values.Length, row, column, scale, out int width, out int height, null, null, null, 0, out int count);
            if (code != 0 || width < 1 || height < 1)
                return false;
            if (count == 0)
            {
                region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                return true;
            }
            var rows = new int[count];
            var columns = new int[count];
            var lengths = new int[count];
            code = vizion_region_gen_histo(values, values.Length, row, column, scale, out width, out height, rows, columns, lengths, count, out int written);
            if (code != 0 || written != count)
                return false;
            region = new Region(width, height, rows, columns, lengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionGenRandomRects(int wide, int tall, int count, out Region[] piecesOut)
    {
        piecesOut = Array.Empty<Region>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_region_gen_random_rects(wide, tall, count, out int width, out int height, null, null, null, 0, out int written, null, null, 0, out int pieces);
            if (code != 0 || pieces < 1 || written < 0)
                return false;
            var rows = new int[Math.Max(written, 1)];
            var columns = new int[Math.Max(written, 1)];
            var lengths = new int[Math.Max(written, 1)];
            var offsets = new int[pieces];
            var counts = new int[pieces];
            code = vizion_region_gen_random_rects(wide, tall, count, out width, out height, rows, columns, lengths, written, out int filled, offsets, counts, pieces, out int filledPieces);
            if (code != 0 || filled != written || filledPieces != pieces)
                return false;
            piecesOut = AlignPieces(width, height, rows, columns, lengths, offsets, counts, written, pieces);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    internal static bool TryRegionHammingChange(IReadOnlyList<Region> regions, int distance, out Region region)
    {
        region = new Region(1, 1, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
        if (!IsLoaded || !UseNative || regions == null || regions.Count == 0)
            return false;
        try
        {
            Operators.PackObjects(regions, out int[] rows, out int[] columns, out int[] lengths, out int[] offsets, out int[] counts);
            int width = regions[0].Width;
            int height = regions[0].Height;
            int code = vizion_region_hamming_change(rows, columns, lengths, rows.Length, offsets, counts, regions.Count, width, height, distance, null, null, null, 0, out int written);
            if (code != 0)
                return false;
            if (written == 0)
            {
                region = new Region(width, height, Array.Empty<int>(), Array.Empty<int>(), Array.Empty<int>());
                return true;
            }
            var outRows = new int[written];
            var outColumns = new int[written];
            var outLengths = new int[written];
            code = vizion_region_hamming_change(rows, columns, lengths, rows.Length, offsets, counts, regions.Count, width, height, distance, outRows, outColumns, outLengths, written, out int filled);
            if (code != 0 || filled != written)
                return false;
            region = new Region(width, height, outRows, outColumns, outLengths);
            return true;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryRegionChain(Region region, out int row, out int column, out int[] chain)
    {
        row = 0;
        column = 0;
        chain = Array.Empty<int>();
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            int code = vizion_region_chain(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, out row, out column, null, 0, out int count);
            if (code != 0)
                return false;
            if (count == 0)
                return true;
            chain = new int[count];
            code = vizion_region_chain(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, out row, out column, chain, count, out int written);
            return code == 0 && written == count;
        }
        catch (DllNotFoundException)
        {
            IsLoaded = false;
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    public static bool TryGaugePoint(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double sigma, double threshold, int transition, int select, out GaugeHit[] hits)
    {
        hits = Array.Empty<GaugeHit>();
        if (!IsLoaded || !UseNative || gray == null || width < 1 || height < 1)
            return false;
        try
        {
            if (vizion_gauge_point(gray, domain, width, height, row1, column1, row2, column2, sigma, threshold, transition, select, null, null, null, null, 0, out int count) != 0 || count < 1)
                return false;
            var rows = new double[count];
            var columns = new double[count];
            var amps = new double[count];
            var dists = new double[count];
            if (vizion_gauge_point(gray, domain, width, height, row1, column1, row2, column2, sigma, threshold, transition, select, rows, columns, amps, dists, count, out int written) != 0 || written != count)
                return false;
            hits = new GaugeHit[count];
            for (int i = 0; i < count; i++)
                hits[i] = new GaugeHit(rows[i], columns[i], amps[i], dists[i]);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGaugeLine(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double tolerance, double sigma, double threshold, int transition, int select, out GaugeLineResult result)
    {
        result = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_gauge_line(gray, domain, width, height, row1, column1, row2, column2, tolerance, sigma, threshold, transition, select, out double outRow1, out double outColumn1, out double outRow2, out double outColumn2, out double angle, out int used) != 0)
                return false;
            result = new GaugeLineResult(outRow1, outColumn1, outRow2, outColumn2, angle, used, new[] { new EdgePoint(outRow1, outColumn1), new EdgePoint(outRow2, outColumn2) });
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGaugeCircle(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double tolerance, double sigma, double threshold, int transition, int select, out GaugeCircleResult result)
    {
        result = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_gauge_circle(gray, domain, width, height, row, column, radius, tolerance, sigma, threshold, transition, select, out double outRow, out double outColumn, out double outRadius, out int used) != 0)
                return false;
            result = new GaugeCircleResult(outRow, outColumn, outRadius, used, GaugeArcPoints(outRow, outColumn, outRadius, 0, Math.Tau, 96));
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGaugeRectangle(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double length1, double length2, double tolerance, double sigma, double threshold, int transition, int select, out GaugeRectResult result)
    {
        result = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            var corners = new double[8];
            if (vizion_gauge_rectangle(gray, domain, width, height, row, column, phi, length1, length2, tolerance, sigma, threshold, transition, select, out double outRow, out double outColumn, out double outPhi, out double outLength1, out double outLength2, out int used, corners) != 0)
                return false;
            var contour = new EdgePoint[5];
            for (int i = 0; i < 4; i++)
                contour[i] = new EdgePoint(corners[i * 2 + 1], corners[i * 2]);
            contour[4] = contour[0];
            result = new GaugeRectResult(outRow, outColumn, outPhi, outLength1, outLength2, used, contour);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGaugeWedge(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius1, double radius2, double angleStart, double angleExtent, double tolerance, double sigma, double threshold, int transition, int select, out GaugeWedgeResult result)
    {
        result = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_gauge_wedge(gray, domain, width, height, row, column, radius1, radius2, angleStart, angleExtent, tolerance, sigma, threshold, transition, select, out double outRow, out double outColumn, out double outRadius1, out double outRadius2, out double outStart, out double outExtent, out int used) != 0)
                return false;
            var contour = GaugeArcPoints(outRow, outColumn, outRadius2, outStart, outExtent, 48).ToList();
            EdgePoint[] inner = GaugeArcPoints(outRow, outColumn, outRadius1, outStart, outExtent, 32);
            Array.Reverse(inner);
            contour.AddRange(inner);
            contour.Add(contour[0]);
            result = new GaugeWedgeResult(outRow, outColumn, outRadius1, outRadius2, outStart, outExtent, used, contour.ToArray());
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGaugePolygon(byte[] gray, byte[]? domain, int width, int height, double[] rows, double[] columns, double tolerance, double sigma, double threshold, int transition, int select, bool closed, out GaugePolygonResult result)
    {
        result = default;
        if (!IsLoaded || !UseNative || rows == null || columns == null)
            return false;
        try
        {
            if (vizion_gauge_polygon(gray, domain, width, height, rows, columns, rows.Length, tolerance, sigma, threshold, transition, select, closed ? 1 : 0, null, null, 0, out int count, out int used) != 0 || count < 1)
                return false;
            var outRows = new double[count];
            var outColumns = new double[count];
            if (vizion_gauge_polygon(gray, domain, width, height, rows, columns, rows.Length, tolerance, sigma, threshold, transition, select, closed ? 1 : 0, outRows, outColumns, count, out int written, out used) != 0 || written != count)
                return false;
            var contour = new List<EdgePoint>();
            for (int i = 0; i < count; i++)
                contour.Add(new EdgePoint(outRows[i], outColumns[i]));
            bool drawClosed = closed || (rows.Length >= 2 && Math.Abs(rows[0] - rows[^1]) < 1e-3 && Math.Abs(columns[0] - columns[^1]) < 1e-3);
            if (drawClosed)
                contour.Add(contour[0]);
            result = new GaugePolygonResult(outRows, outColumns, used, contour.ToArray());
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistancePp(double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_distance_pp(row1, column1, row2, column2, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistancePl(double row, double column, double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_distance_pl(row, column, row1, column1, row2, column2, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistancePs(double row, double column, double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_distance_ps(row, column, row1, column1, row2, column2, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceLr(Region region, double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try { return vizion_distance_lr(region.Rows, region.Columns, region.Lengths, region.Rows.Length, row1, column1, row2, column2, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceSr(Region region, double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try { return vizion_distance_sr(region.Rows, region.Columns, region.Lengths, region.Rows.Length, row1, column1, row2, column2, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceLc(EdgePoint[] contour, double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative || contour == null || contour.Length < 2)
            return false;
        try
        {
            var rows = new double[contour.Length];
            var columns = new double[contour.Length];
            for (int i = 0; i < contour.Length; i++)
            {
                rows[i] = contour[i].Row;
                columns[i] = contour[i].Column;
            }
            return vizion_distance_lc(rows, columns, contour.Length, row1, column1, row2, column2, out distance) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceSc(EdgePoint[] contour, double row1, double column1, double row2, double column2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative || contour == null || contour.Length < 2)
            return false;
        try
        {
            var rows = new double[contour.Length];
            var columns = new double[contour.Length];
            for (int i = 0; i < contour.Length; i++)
            {
                rows[i] = contour[i].Row;
                columns[i] = contour[i].Column;
            }
            return vizion_distance_sc(rows, columns, contour.Length, row1, column1, row2, column2, out distance) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceSs(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_distance_ss(row1, column1, row2, column2, row3, column3, row4, column4, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryProjectionPl(double row, double column, double row1, double column1, double row2, double column2, out double rowProj, out double columnProj)
    {
        rowProj = 0;
        columnProj = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_projection_pl(row, column, row1, column1, row2, column2, out rowProj, out columnProj) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistancePc(double row, double column, double centerRow, double centerCol, double radius, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_distance_pc(row, column, centerRow, centerCol, radius, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAngleLl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double angle)
    {
        angle = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_angle_ll(row1, column1, row2, column2, row3, column3, row4, column4, out angle) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionLl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double row, out double column)
    {
        row = 0;
        column = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_intersection_ll(row1, column1, row2, column2, row3, column3, row4, column4, out row, out column) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAngleLx(double row1, double column1, double row2, double column2, out double angle)
    {
        angle = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_angle_lx(row1, column1, row2, column2, out angle) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryLineOrientation(double row1, double column1, double row2, double column2, out double phi)
    {
        phi = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_line_orientation(row1, column1, row2, column2, out phi) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryLinePosition(double row1, double column1, double row2, double column2, out LinePositionResult result)
    {
        result = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_line_position(row1, column1, row2, column2, out double row, out double column, out double length, out double phi) != 0)
                return false;
            result = new LinePositionResult(row, column, length, phi);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionSegments(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out IntersectionHit hit)
    {
        hit = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_intersection_segments(row1, column1, row2, column2, row3, column3, row4, column4, out double row, out double column, out int overlapping) != 0)
                return false;
            hit = new IntersectionHit(row, column, overlapping);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionLines(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out IntersectionHit hit)
    {
        hit = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_intersection_lines(row1, column1, row2, column2, row3, column3, row4, column4, out double row, out double column, out int overlapping) != 0)
                return false;
            hit = new IntersectionHit(row, column, overlapping);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionSegmentLine(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out IntersectionHit hit)
    {
        hit = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_intersection_segment_line(row1, column1, row2, column2, row3, column3, row4, column4, out double row, out double column, out int overlapping) != 0)
                return false;
            hit = new IntersectionHit(row, column, overlapping);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionLineCircle(double row1, double column1, double row2, double column2, double row, double column, double radius, out IntersectionPoints hits)
    {
        hits = new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            var rows = new double[2];
            var columns = new double[2];
            int code = vizion_intersection_line_circle(row1, column1, row2, column2, row, column, radius, rows, columns, 2, out int written);
            if (code != 0 || written < 0 || written > 2)
                return false;
            hits = SliceHits(rows, columns, written);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceSl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try { return vizion_distance_sl(row1, column1, row2, column2, row3, column3, row4, column4, out distance) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionCircles(double row1, double column1, double radius1, double row2, double column2, double radius2, out IntersectionPoints hits)
    {
        hits = new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            var rows = new double[2];
            var columns = new double[2];
            int code = vizion_intersection_circles(row1, column1, radius1, row2, column2, radius2, rows, columns, 2, out int written);
            if (code != 0 || written < 0 || written > 2)
                return false;
            hits = SliceHits(rows, columns, written);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionSegmentCircle(double row1, double column1, double row2, double column2, double row, double column, double radius, out IntersectionPoints hits)
    {
        hits = new IntersectionPoints(Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            var rows = new double[2];
            var columns = new double[2];
            int code = vizion_intersection_segment_circle(row1, column1, row2, column2, row, column, radius, rows, columns, 2, out int written);
            if (code != 0 || written < 0 || written > 2)
                return false;
            hits = SliceHits(rows, columns, written);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMeasurePos(byte[] gray, byte[]? domain, int width, int height, MeasureRectangle2 handle, int interpolation, double sigma, double threshold, int transition, int select, out MeasurePosResult result)
    {
        result = new MeasurePosResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || gray == null || handle == null || width < 2 || height < 2)
            return false;
        try
        {
            int probe = vizion_measure_pos(gray, domain, width, height, handle.Row, handle.Column, handle.Phi, handle.Length1, handle.Length2, interpolation, sigma, threshold, transition, select, null, null, null, null, 0, out int count);
            if (probe == -1 || count < 0)
                return false;
            if (count == 0)
                return probe == 0;
            if (probe != -2 && probe != 0)
                return false;
            var rows = new double[count];
            var columns = new double[count];
            var amplitudes = new double[count];
            var distances = new double[count];
            if (vizion_measure_pos(gray, domain, width, height, handle.Row, handle.Column, handle.Phi, handle.Length1, handle.Length2, interpolation, sigma, threshold, transition, select, rows, columns, amplitudes, distances, count, out int written) != 0 || written != count)
                return false;
            result = new MeasurePosResult(rows, columns, amplitudes, distances);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    static IntersectionPoints SliceHits(double[] rows, double[] columns, int written)
    {
        var keptRows = new double[written];
        var keptColumns = new double[written];
        Array.Copy(rows, keptRows, written);
        Array.Copy(columns, keptColumns, written);
        return new IntersectionPoints(keptRows, keptColumns);
    }

    static EdgePoint[] GaugeArcPoints(double row, double column, double radius, double start, double extent, int count)
    {
        count = Math.Max(8, count);
        var points = new EdgePoint[count + 1];
        for (int index = 0; index <= count; index++)
        {
            double angle = start + extent * index / count;
            points[index] = new EdgePoint(row + radius * Math.Sin(angle), column + radius * Math.Cos(angle));
        }
        return points;
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauge_point(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double sigma, double threshold, int transition, int select, double[]? rows, double[]? columns, double[]? amplitudes, double[]? distances, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauge_line(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double tolerance, double sigma, double threshold, int transition, int select, out double outRow1, out double outColumn1, out double outRow2, out double outColumn2, out double angle, out int used);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauge_circle(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double tolerance, double sigma, double threshold, int transition, int select, out double outRow, out double outColumn, out double outRadius, out int used);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauge_rectangle(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double length1, double length2, double tolerance, double sigma, double threshold, int transition, int select, out double outRow, out double outColumn, out double outPhi, out double outLength1, out double outLength2, out int used, double[] corners);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauge_wedge(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius1, double radius2, double angleStart, double angleExtent, double tolerance, double sigma, double threshold, int transition, int select, out double outRow, out double outColumn, out double outRadius1, out double outRadius2, out double outStart, out double outExtent, out int used);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gauge_polygon(byte[] gray, byte[]? domain, int width, int height, double[] rows, double[] columns, int count, double tolerance, double sigma, double threshold, int transition, int select, int closed, double[]? outRows, double[]? outColumns, int capacity, out int outCount, out int used);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_pp(double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_pl(double row, double column, double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_ps(double row, double column, double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_lr(int[] rows, int[] columns, int[] lengths, int runCount, double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_sr(int[] rows, int[] columns, int[] lengths, int runCount, double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_lc(double[] rows, double[] columns, int count, double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_sc(double[] rows, double[] columns, int count, double row1, double column1, double row2, double column2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_ss(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_projection_pl(double row, double column, double row1, double column1, double row2, double column2, out double rowProj, out double columnProj);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_pc(double row, double column, double centerRow, double centerCol, double radius, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_angle_ll(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double angle);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_ll(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double row, out double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_angle_lx(double row1, double column1, double row2, double column2, out double angle);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_line_orientation(double row1, double column1, double row2, double column2, out double phi);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_line_position(double row1, double column1, double row2, double column2, out double rowCenter, out double columnCenter, out double length, out double phi);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_segments(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double row, out double column, out int overlapping);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_lines(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double row, out double column, out int overlapping);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_segment_line(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double row, out double column, out int overlapping);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_line_circle(double row1, double column1, double row2, double column2, double centerRow, double centerCol, double radius, double[] rows, double[] columns, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_sl(double row1, double column1, double row2, double column2, double row3, double column3, double row4, double column4, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_circles(double row1, double column1, double radius1, double row2, double column2, double radius2, double[] rows, double[] columns, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_segment_circle(double row1, double column1, double row2, double column2, double centerRow, double centerCol, double radius, double[] rows, double[] columns, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_pos(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double length1, double length2, int interpolation, double sigma, double threshold, int transition, int select, double[]? outRows, double[]? outColumns, double[]? outAmps, double[]? outDists, int capacity, out int written);

    public static bool TryMeasurePairs(byte[] gray, byte[]? domain, int width, int height, MeasureRectangle2 handle, int interpolation, double sigma, double threshold, int transition, int select, out MeasurePairsResult result)
    {
        result = new MeasurePairsResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || gray == null || handle == null || width < 2 || height < 2)
            return false;
        try
        {
            int probe = vizion_measure_pairs(gray, domain, width, height, handle.Row, handle.Column, handle.Phi, handle.Length1, handle.Length2, interpolation, sigma, threshold, transition, select, null, null, null, null, null, null, null, null, 0, out int count);
            if (probe == -1 || count < 0)
                return false;
            if (count == 0)
                return probe == 0;
            if (probe != -2 && probe != 0)
                return false;
            var row1 = new double[count];
            var col1 = new double[count];
            var amp1 = new double[count];
            var row2 = new double[count];
            var col2 = new double[count];
            var amp2 = new double[count];
            var intra = new double[count];
            var inter = new double[count];
            if (vizion_measure_pairs(gray, domain, width, height, handle.Row, handle.Column, handle.Phi, handle.Length1, handle.Length2, interpolation, sigma, threshold, transition, select, row1, col1, amp1, row2, col2, amp2, intra, inter, count, out int written) != 0 || written != count)
                return false;
            result = new MeasurePairsResult(row1, col1, amp1, row2, col2, amp2, intra, inter);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMetrologyLine(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double length1, double length2, double sigma, double threshold, out double outRow1, out double outColumn1, out double outRow2, out double outColumn2)
    {
        outRow1 = outColumn1 = outRow2 = outColumn2 = 0;
        if (!IsLoaded || !UseNative || gray == null)
            return false;
        try
        {
            return vizion_metrology_line(gray, domain, width, height, row1, column1, row2, column2, length1, length2, sigma, threshold, out outRow1, out outColumn1, out outRow2, out outColumn2) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMetrologyCircle(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double length1, double length2, double sigma, double threshold, out double outRow, out double outColumn, out double outRadius)
    {
        outRow = outColumn = outRadius = 0;
        if (!IsLoaded || !UseNative || gray == null)
            return false;
        try
        {
            return vizion_metrology_circle(gray, domain, width, height, row, column, radius, length1, length2, sigma, threshold, out outRow, out outColumn, out outRadius) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMetrologyEllipse(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double radius1, double radius2, double length1, double length2, double sigma, double threshold, out double outRow, out double outColumn, out double outPhi, out double outRadius1, out double outRadius2)
    {
        outRow = outColumn = outPhi = outRadius1 = outRadius2 = 0;
        if (!IsLoaded || !UseNative || gray == null)
            return false;
        try
        {
            return vizion_metrology_ellipse(gray, domain, width, height, row, column, phi, radius1, radius2, length1, length2, sigma, threshold, out outRow, out outColumn, out outPhi, out outRadius1, out outRadius2) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMetrologyContourLine(double row1, double column1, double row2, double column2, double resolution, out EdgePoint[] contour)
    {
        contour = Array.Empty<EdgePoint>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int probe = vizion_metrology_contour_line(row1, column1, row2, column2, resolution, null, null, 0, out int count);
            if (probe == -1 || count <= 0 || (probe != -2 && probe != 0))
                return false;
            var rows = new double[count];
            var cols = new double[count];
            if (vizion_metrology_contour_line(row1, column1, row2, column2, resolution, rows, cols, count, out int written) != 0 || written != count)
                return false;
            contour = PackContour(rows, cols, count);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMetrologyContourCircle(double row, double column, double radius, double resolution, out EdgePoint[] contour)
    {
        contour = Array.Empty<EdgePoint>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int probe = vizion_metrology_contour_circle(row, column, radius, resolution, null, null, 0, out int count);
            if (probe == -1 || count <= 0 || (probe != -2 && probe != 0))
                return false;
            var rows = new double[count];
            var cols = new double[count];
            if (vizion_metrology_contour_circle(row, column, radius, resolution, rows, cols, count, out int written) != 0 || written != count)
                return false;
            contour = PackContour(rows, cols, count);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMetrologyContourEllipse(double row, double column, double phi, double radius1, double radius2, double resolution, out EdgePoint[] contour)
    {
        contour = Array.Empty<EdgePoint>();
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int probe = vizion_metrology_contour_ellipse(row, column, phi, radius1, radius2, resolution, null, null, 0, out int count);
            if (probe == -1 || count <= 0 || (probe != -2 && probe != 0))
                return false;
            var rows = new double[count];
            var cols = new double[count];
            if (vizion_metrology_contour_ellipse(row, column, phi, radius1, radius2, resolution, rows, cols, count, out int written) != 0 || written != count)
                return false;
            contour = PackContour(rows, cols, count);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    static EdgePoint[] PackContour(double[] rows, double[] cols, int count)
    {
        var contour = new EdgePoint[count];
        for (int i = 0; i < count; i++)
            contour[i] = new EdgePoint(rows[i], cols[i]);
        return contour;
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_pairs(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double length1, double length2, int interpolation, double sigma, double threshold, int transition, int select, double[]? outRow1, double[]? outCol1, double[]? outAmp1, double[]? outRow2, double[]? outCol2, double[]? outAmp2, double[]? outIntra, double[]? outInter, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_metrology_line(byte[] gray, byte[]? domain, int width, int height, double row1, double column1, double row2, double column2, double length1, double length2, double sigma, double threshold, out double outRow1, out double outColumn1, out double outRow2, out double outColumn2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_metrology_circle(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double length1, double length2, double sigma, double threshold, out double outRow, out double outColumn, out double outRadius);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_metrology_ellipse(byte[] gray, byte[]? domain, int width, int height, double row, double column, double phi, double radius1, double radius2, double length1, double length2, double sigma, double threshold, out double outRow, out double outColumn, out double outPhi, out double outRadius1, out double outRadius2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_metrology_contour_line(double row1, double column1, double row2, double column2, double resolution, double[]? outRows, double[]? outCols, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_metrology_contour_circle(double row, double column, double radius, double resolution, double[]? outRows, double[]? outCols, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_metrology_contour_ellipse(double row, double column, double phi, double radius1, double radius2, double resolution, double[]? outRows, double[]? outCols, int capacity, out int written);

    public static bool TryMeasureProfile(byte[] gray, byte[]? domain, int width, int height, int kind, double row, double column, double phi, double length1, double length2, double extent, int interpolation, out double[] profile)
    {
        profile = Array.Empty<double>();
        if (!IsLoaded || !UseNative || gray == null || width < 2 || height < 2)
            return false;
        try
        {
            int probe = vizion_measure_profile(gray, domain, width, height, kind, row, column, phi, length1, length2, extent, interpolation, null, 0, out int count);
            if (probe != -2 || count < 1)
                return false;
            profile = new double[count];
            if (vizion_measure_profile(gray, domain, width, height, kind, row, column, phi, length1, length2, extent, interpolation, profile, count, out int written) != 0 || written != count)
                return false;
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMeasureThresh(byte[] gray, byte[]? domain, int width, int height, int kind, double row, double column, double phi, double length1, double length2, double extent, int interpolation, double sigma, double threshold, int select, out MeasureThreshResult result)
    {
        result = new MeasureThreshResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || gray == null || width < 2 || height < 2)
            return false;
        try
        {
            int probe = vizion_measure_thresh(gray, domain, width, height, kind, row, column, phi, length1, length2, extent, interpolation, sigma, threshold, select, null, null, null, 0, out int count);
            if (probe == -1 || count < 0)
                return false;
            if (count == 0)
                return probe == 0 || probe == -2;
            if (probe != -2)
                return false;
            var rows = new double[count];
            var cols = new double[count];
            var dists = new double[count];
            if (vizion_measure_thresh(gray, domain, width, height, kind, row, column, phi, length1, length2, extent, interpolation, sigma, threshold, select, rows, cols, dists, count, out int written) != 0 || written != count)
                return false;
            result = new MeasureThreshResult(rows, cols, dists);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMeasurePosArc(byte[] gray, byte[]? domain, int width, int height, MeasureArc handle, int interpolation, double sigma, double threshold, int transition, int select, out MeasurePosResult result)
    {
        result = new MeasurePosResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || gray == null || handle == null || width < 2 || height < 2)
            return false;
        try
        {
            int probe = vizion_measure_pos_arc(gray, domain, width, height, handle.Row, handle.Column, handle.Radius, handle.AngleStart, handle.AngleExtent, handle.Annulus, interpolation, sigma, threshold, transition, select, null, null, null, null, 0, out int count);
            if (probe == -1 || count < 0)
                return false;
            if (count == 0)
                return probe == 0 || probe == -2;
            if (probe != -2)
                return false;
            var rows = new double[count];
            var columns = new double[count];
            var amplitudes = new double[count];
            var distances = new double[count];
            if (vizion_measure_pos_arc(gray, domain, width, height, handle.Row, handle.Column, handle.Radius, handle.AngleStart, handle.AngleExtent, handle.Annulus, interpolation, sigma, threshold, transition, select, rows, columns, amplitudes, distances, count, out int written) != 0 || written != count)
                return false;
            result = new MeasurePosResult(rows, columns, amplitudes, distances);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMeasurePairsArc(byte[] gray, byte[]? domain, int width, int height, MeasureArc handle, int interpolation, double sigma, double threshold, int transition, int select, out MeasurePairsResult result)
    {
        result = new MeasurePairsResult(Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || gray == null || handle == null || width < 2 || height < 2)
            return false;
        try
        {
            int probe = vizion_measure_pairs_arc(gray, domain, width, height, handle.Row, handle.Column, handle.Radius, handle.AngleStart, handle.AngleExtent, handle.Annulus, interpolation, sigma, threshold, transition, select, null, null, null, null, null, null, null, null, 0, out int count);
            if (probe == -1 || count < 0)
                return false;
            if (count == 0)
                return probe == 0 || probe == -2;
            if (probe != -2)
                return false;
            var row1 = new double[count];
            var col1 = new double[count];
            var amp1 = new double[count];
            var row2 = new double[count];
            var col2 = new double[count];
            var amp2 = new double[count];
            var intra = new double[count];
            var inter = new double[count];
            if (vizion_measure_pairs_arc(gray, domain, width, height, handle.Row, handle.Column, handle.Radius, handle.AngleStart, handle.AngleExtent, handle.Annulus, interpolation, sigma, threshold, transition, select, row1, col1, amp1, row2, col2, amp2, intra, inter, count, out int written) != 0 || written != count)
                return false;
            result = new MeasurePairsResult(row1, col1, amp1, row2, col2, amp2, intra, inter);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctValues(double[] x, double[] y, double[] query, int border, out double[] values)
    {
        values = Array.Empty<double>();
        if (!IsLoaded || !UseNative || x == null || y == null || query == null)
            return false;
        try
        {
            values = new double[query.Length];
            int code = vizion_funct_values(x, y, x.Length, query, query.Length, border, values);
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctSample(double[] x, double[] y, double xMin, double xMax, double xStep, int border, out double[] values)
    {
        values = Array.Empty<double>();
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try
        {
            int probe = vizion_funct_sample(x, y, x.Length, xMin, xMax, xStep, border, null, 0, out int count);
            if (probe != -2 || count < 1)
                return false;
            values = new double[count];
            return vizion_funct_sample(x, y, x.Length, xMin, xMax, xStep, border, values, count, out int written) == 0 && written == count;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctZeros(double[] x, double[] y, out double[] zeros)
    {
        zeros = Array.Empty<double>();
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try
        {
            int probe = vizion_funct_zeros(x, y, x.Length, null, 0, out int count);
            if (count == 0)
                return probe == 0 || probe == -2;
            if (probe != -2 || count < 0)
                return false;
            zeros = new double[count];
            return vizion_funct_zeros(x, y, x.Length, zeros, count, out int written) == 0 && written == count;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_profile(byte[] gray, byte[]? domain, int width, int height, int kind, double row, double column, double phi, double length1, double length2, double extent, int interpolation, double[]? profile, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_thresh(byte[] gray, byte[]? domain, int width, int height, int kind, double row, double column, double phi, double length1, double length2, double extent, int interpolation, double sigma, double threshold, int select, double[]? outRows, double[]? outCols, double[]? outDists, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_pos_arc(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double angleStart, double angleExtent, double annulus, int interpolation, double sigma, double threshold, int transition, int select, double[]? outRows, double[]? outColumns, double[]? outAmps, double[]? outDists, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_measure_pairs_arc(byte[] gray, byte[]? domain, int width, int height, double row, double column, double radius, double angleStart, double angleExtent, double annulus, int interpolation, double sigma, double threshold, int transition, int select, double[]? outRow1, double[]? outCol1, double[]? outAmp1, double[]? outRow2, double[]? outCol2, double[]? outAmp2, double[]? outIntra, double[]? outInter, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_values(double[] x, double[] y, int n, double[] query, int qn, int border, double[] output);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_sample(double[] x, double[] y, int n, double xMin, double xMax, double xStep, int border, double[]? output, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_zeros(double[] x, double[] y, int n, double[]? output, int capacity, out int written);

    public static bool TryFunctIntegrate(double[] x, double[] y, double xMin, double xMax, out double integral)
    {
        integral = 0;
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try { return vizion_funct_integrate(x, y, x.Length, xMin, xMax, out integral) == 0; }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctDerivative(double[] x, double[] y, int second, out double[] slope)
    {
        slope = Array.Empty<double>();
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try
        {
            slope = new double[x.Length];
            return vizion_funct_derivative(x, y, x.Length, second, slope) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctInvert(double[] x, double[] y, out double[] outX, out double[] outY)
    {
        outX = Array.Empty<double>();
        outY = Array.Empty<double>();
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try
        {
            outX = new double[x.Length];
            outY = new double[y.Length];
            return vizion_funct_invert(x, y, x.Length, outX, outY) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctExtrema(double[] x, double[] y, out FunctExtrema extrema)
    {
        extrema = new FunctExtrema(Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try
        {
            int probe = vizion_funct_extrema(x, y, x.Length, null, null, 0, out int minN, out int maxN);
            if (probe != 0 && probe != -2)
                return false;
            var minX = new double[Math.Max(minN, 0)];
            var maxX = new double[Math.Max(maxN, 0)];
            if (vizion_funct_extrema(x, y, x.Length, minN == 0 ? null : minX, maxN == 0 ? null : maxX, Math.Max(minN, maxN), out int wroteMin, out int wroteMax) != 0)
                return false;
            if (wroteMin != minN || wroteMax != maxN)
                return false;
            extrema = new FunctExtrema(minX, maxX);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctAbs(double[] x, double[] y, out Funct1D result)
    {
        result = null!;
        if (!IsLoaded || !UseNative || x == null || y == null)
            return false;
        try
        {
            int probe = vizion_funct_abs(x, y, x.Length, null, null, 0, out int count);
            if (probe != -2 || count < 2)
                return false;
            var outX = new double[count];
            var outY = new double[count];
            if (vizion_funct_abs(x, y, x.Length, outX, outY, count, out int written) != 0 || written != count)
                return false;
            result = new Funct1D(outX, outY);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFunctCompose(double[] outerX, double[] outerY, double[] innerX, double[] innerY, int border, out double[] values)
    {
        values = Array.Empty<double>();
        if (!IsLoaded || !UseNative || outerX == null || outerY == null || innerX == null || innerY == null)
            return false;
        try
        {
            values = new double[innerY.Length];
            return vizion_funct_compose(outerX, outerY, outerX.Length, innerX, innerY, innerY.Length, border, values) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistancePr(Region region, int[] rows, int[] columns, out DistancePrResult result)
    {
        result = new DistancePrResult(Array.Empty<double>(), Array.Empty<double>());
        if (!IsLoaded || !UseNative || region == null || rows == null || columns == null)
            return false;
        try
        {
            var mins = new double[rows.Length];
            var maxs = new double[rows.Length];
            if (vizion_distance_pr(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, rows, columns, rows.Length, mins, maxs) != 0)
                return false;
            result = new DistancePrResult(mins, maxs);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistanceRr(Region region1, Region region2, out DistanceRrResult result)
    {
        result = new DistanceRrResult(0, 0);
        if (!IsLoaded || !UseNative || region1 == null || region2 == null)
            return false;
        try
        {
            if (vizion_distance_rr(region1.Rows, region1.Columns, region1.Lengths, region1.Rows.Length, region2.Rows, region2.Columns, region2.Lengths, region2.Rows.Length, region1.Width, region1.Height, out double min, out double max) != 0)
                return false;
            result = new DistanceRrResult(min, max);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryIntersectionLineContour(EdgePoint[] contour, double row1, double column1, double row2, double column2, out double[] rows, out double[] columns)
    {
        rows = Array.Empty<double>();
        columns = Array.Empty<double>();
        if (!IsLoaded || !UseNative || contour == null)
            return false;
        try
        {
            var srcRows = new double[contour.Length];
            var srcCols = new double[contour.Length];
            for (int i = 0; i < contour.Length; i++)
            {
                srcRows[i] = contour[i].Row;
                srcCols[i] = contour[i].Column;
            }
            int probe = vizion_intersection_line_contour(srcRows, srcCols, contour.Length, row1, column1, row2, column2, null, null, 0, out int count);
            if (count == 0)
                return probe == 0 || probe == -2;
            if (probe != -2 || count < 0)
                return false;
            rows = new double[count];
            columns = new double[count];
            return vizion_intersection_line_contour(srcRows, srcCols, contour.Length, row1, column1, row2, column2, rows, columns, count, out int written) == 0 && written == count;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_integrate(double[] x, double[] y, int n, double xMin, double xMax, out double integral);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_derivative(double[] x, double[] y, int n, int second, double[] outY);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_invert(double[] x, double[] y, int n, double[] outX, double[] outY);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_extrema(double[] x, double[] y, int n, double[]? minX, double[]? maxX, int capacity, out int minN, out int maxN);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_abs(double[] x, double[] y, int n, double[]? outX, double[]? outY, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_funct_compose(double[] outerX, double[] outerY, int outerN, double[] innerX, double[] innerY, int innerN, int border, double[] outY);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_pr(int[] rows, int[] columns, int[] lengths, int runCount, int width, int height, int[] queryRows, int[] queryCols, int queryN, double[] distanceMin, double[] distanceMax);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_rr(int[] rows1, int[] columns1, int[] lengths1, int runCount1, int[] rows2, int[] columns2, int[] lengths2, int runCount2, int width, int height, out double distanceMin, out double distanceMax);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_line_contour(double[] rows, double[] cols, int count, double row1, double column1, double row2, double column2, double[]? outRows, double[]? outCols, int capacity, out int written);

    public static bool TryIntersectionSegmentContour(EdgePoint[] contour, double row1, double column1, double row2, double column2, out double[] rows, out double[] columns)
    {
        return TryContourHits(contour, delegate(double[] srcRows, double[] srcCols, double[]? outRows, double[]? outCols, int capacity, out int written)
        {
            return vizion_intersection_segment_contour(srcRows, srcCols, contour.Length, row1, column1, row2, column2, outRows, outCols, capacity, out written);
        }, out rows, out columns);
    }

    public static bool TryIntersectionCircleContour(EdgePoint[] contour, double row, double column, double radius, out double[] rows, out double[] columns)
    {
        return TryContourHits(contour, delegate(double[] srcRows, double[] srcCols, double[]? outRows, double[]? outCols, int capacity, out int written)
        {
            return vizion_intersection_circle_contour(srcRows, srcCols, contour.Length, row, column, radius, outRows, outCols, capacity, out written);
        }, out rows, out columns);
    }

    public static bool TryDistEllipseContour(EdgePoint[] contour, double row, double column, double phi, double radius1, double radius2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative || contour == null || contour.Length == 0)
            return false;
        try
        {
            SplitContour(contour, out double[] srcRows, out double[] srcCols);
            return vizion_dist_ellipse_contour(srcRows, srcCols, contour.Length, row, column, phi, radius1, radius2, out distance) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDistRectangle2Contour(EdgePoint[] contour, double row, double column, double phi, double length1, double length2, out double distance)
    {
        distance = 0;
        if (!IsLoaded || !UseNative || contour == null || contour.Length == 0)
            return false;
        try
        {
            SplitContour(contour, out double[] srcRows, out double[] srcCols);
            return vizion_dist_rectangle2_contour(srcRows, srcCols, contour.Length, row, column, phi, length1, length2, out distance) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMirrorImage(ImageBuffer image, int mode, byte[] destination)
    {
        if (!IsLoaded || !UseNative || image == null || destination == null)
            return false;
        try
        {
            return vizion_mirror_image(image.Pixels, image.Width, image.Height, image.Channels, mode, destination) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMirrorMask(byte[] mask, int width, int height, int mode, byte[] destination)
    {
        if (!IsLoaded || !UseNative || mask == null || destination == null)
            return false;
        try
        {
            return vizion_mirror_image(mask, width, height, 1, mode, destination) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryRotateImage(ImageBuffer image, double phi, int interp, byte[] destination)
    {
        if (!IsLoaded || !UseNative || image == null || destination == null)
            return false;
        try
        {
            return vizion_rotate_image(image.Pixels, image.Width, image.Height, image.Channels, phi, interp, destination) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryRotateMask(byte[] mask, int width, int height, double phi, byte[] destination)
    {
        if (!IsLoaded || !UseNative || mask == null || destination == null)
            return false;
        try
        {
            return vizion_rotate_image(mask, width, height, 1, phi, 0, destination) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryZoomImage(ImageBuffer image, int width, int height, int interp, byte[] destination)
    {
        if (!IsLoaded || !UseNative || image == null || destination == null)
            return false;
        try
        {
            return vizion_zoom_image(image.Pixels, image.Width, image.Height, image.Channels, width, height, interp, destination) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryZoomMask(byte[] mask, int srcWidth, int srcHeight, int width, int height, byte[] destination)
    {
        if (!IsLoaded || !UseNative || mask == null || destination == null)
            return false;
        try
        {
            return vizion_zoom_image(mask, srcWidth, srcHeight, 1, width, height, 0, destination) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dIdentity(out double[] matrix)
    {
        matrix = new double[6];
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_hom_mat2d_identity(matrix) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dTranslate(double[] matrix, double tx, double ty, out double[] translated)
    {
        translated = new double[6];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat2d_translate(matrix, matrix.Length, tx, ty, translated) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dTranslateLocal(double[] matrix, double tx, double ty, out double[] translated)
    {
        translated = new double[6];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat2d_translate_local(matrix, matrix.Length, tx, ty, translated) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dRotate(double[] matrix, double phi, double px, double py, bool local, out double[] rotated)
    {
        rotated = new double[6];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat2d_rotate(matrix, matrix.Length, phi, px, py, local ? 1 : 0, rotated) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dScale(double[] matrix, double sx, double sy, double px, double py, bool local, out double[] scaled)
    {
        scaled = new double[6];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat2d_scale(matrix, matrix.Length, sx, sy, px, py, local ? 1 : 0, scaled) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dSlant(double[] matrix, double theta, int axis, double px, double py, out double[] slanted)
    {
        slanted = new double[6];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat2d_slant(matrix, matrix.Length, theta, axis, px, py, slanted) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dCompose(double[] left, double[] right, out double[] composed)
    {
        composed = new double[6];
        if (!IsLoaded || !UseNative || left == null || right == null)
            return false;
        try
        {
            return vizion_hom_mat2d_compose(left, left.Length, right, right.Length, composed) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dInvert(double[] matrix, out double[] inverted, out bool singular)
    {
        inverted = new double[6];
        singular = false;
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            int code = vizion_hom_mat2d_invert(matrix, matrix.Length, inverted);
            if (code == -2)
            {
                singular = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dDeterminant(double[] matrix, out double determinant)
    {
        determinant = 0;
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat2d_determinant(matrix, matrix.Length, out determinant) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAffineTransPixel(double[] matrix, double[] rows, double[] cols, out double[] outRows, out double[] outCols)
    {
        outRows = Array.Empty<double>();
        outCols = Array.Empty<double>();
        if (!IsLoaded || !UseNative || matrix == null || rows == null || cols == null)
            return false;
        try
        {
            int count = Math.Min(rows.Length, cols.Length);
            outRows = new double[count];
            outCols = new double[count];
            return vizion_affine_trans_pixel(matrix, matrix.Length, rows, rows.Length, cols, cols.Length, outRows, outCols) == count;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    delegate int ContourHitCall(double[] rows, double[] cols, double[]? outRows, double[]? outCols, int capacity, out int written);

    static bool TryContourHits(EdgePoint[] contour, ContourHitCall call, out double[] rows, out double[] columns)
    {
        rows = Array.Empty<double>();
        columns = Array.Empty<double>();
        if (!IsLoaded || !UseNative || contour == null)
            return false;
        try
        {
            SplitContour(contour, out double[] srcRows, out double[] srcCols);
            int probe = call(srcRows, srcCols, null, null, 0, out int count);
            if (count == 0)
                return probe == 0 || probe == -2;
            if (probe != -2 || count < 0)
                return false;
            rows = new double[count];
            columns = new double[count];
            return call(srcRows, srcCols, rows, columns, count, out int written) == 0 && written == count;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    static void SplitContour(EdgePoint[] contour, out double[] rows, out double[] columns)
    {
        rows = new double[contour.Length];
        columns = new double[contour.Length];
        for (int i = 0; i < contour.Length; i++)
        {
            rows[i] = contour[i].Row;
            columns[i] = contour[i].Column;
        }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_segment_contour(double[] rows, double[] cols, int count, double row1, double column1, double row2, double column2, double[]? outRows, double[]? outCols, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_intersection_circle_contour(double[] rows, double[] cols, int count, double centerRow, double centerCol, double radius, double[]? outRows, double[]? outCols, int capacity, out int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_dist_ellipse_contour(double[] rows, double[] cols, int count, double centerRow, double centerCol, double phi, double radius1, double radius2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_dist_rectangle2_contour(double[] rows, double[] cols, int count, double centerRow, double centerCol, double phi, double length1, double length2, out double distance);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_mirror_image(byte[] src, int width, int height, int channels, int mode, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_rotate_image(byte[] src, int width, int height, int channels, double phi, int interp, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_zoom_image(byte[] src, int srcWidth, int srcHeight, int channels, int dstWidth, int dstHeight, int interp, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_identity(double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_translate(double[] matrix, int count, double tx, double ty, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_translate_local(double[] matrix, int count, double tx, double ty, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_rotate(double[] matrix, int count, double phi, double px, double py, int local, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_scale(double[] matrix, int count, double sx, double sy, double px, double py, int local, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_slant(double[] matrix, int count, double theta, int axis, double px, double py, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_compose(double[] left, int leftCount, double[] right, int rightCount, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_invert(double[] matrix, int count, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_determinant(double[] matrix, int count, out double determinant);

    public static bool TryProjectiveTransPixel(double[] matrix, double[] rows, double[] cols, out double[] outRows, out double[] outCols, out bool zeroWeight)
    {
        outRows = Array.Empty<double>();
        outCols = Array.Empty<double>();
        zeroWeight = false;
        if (!IsLoaded || !UseNative || matrix == null || rows == null || cols == null)
            return false;
        try
        {
            int count = Math.Min(rows.Length, cols.Length);
            outRows = new double[count];
            outCols = new double[count];
            int code = vizion_projective_trans_pixel(matrix, matrix.Length, rows, rows.Length, cols, cols.Length, outRows, outCols);
            if (code == -2)
            {
                zeroWeight = true;
                return false;
            }
            return code == count;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat2dReflect(double[] matrix, double px, double py, double qx, double qy, out double[] reflected, out bool coincident)
    {
        reflected = new double[6];
        coincident = false;
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            int code = vizion_hom_mat2d_reflect(matrix, matrix.Length, px, py, qx, qy, reflected);
            if (code == -2)
            {
                coincident = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAffineTransImage(byte[] src, int width, int height, int channels, double[] matrix, int interp, int adapt, out byte[] pixels, out int outWidth, out int outHeight, out bool flat)
    {
        pixels = Array.Empty<byte>();
        outWidth = 0;
        outHeight = 0;
        flat = false;
        if (!IsLoaded || !UseNative || src == null || matrix == null)
            return false;
        try
        {
            int code = vizion_affine_trans_image(src, width, height, channels, matrix, matrix.Length, interp, adapt, null, 0, out outWidth, out outHeight);
            if (code == -2)
            {
                flat = true;
                return false;
            }
            if (code != 0 || outWidth < 1 || outHeight < 1)
                return false;
            pixels = new byte[outWidth * outHeight * channels];
            code = vizion_affine_trans_image(src, width, height, channels, matrix, matrix.Length, interp, adapt, pixels, pixels.Length, out outWidth, out outHeight);
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryProjectiveTransImage(byte[] src, int width, int height, int channels, double[] matrix, int interp, int adapt, out byte[] pixels, out int outWidth, out int outHeight, out bool bad)
    {
        pixels = Array.Empty<byte>();
        outWidth = 0;
        outHeight = 0;
        bad = false;
        if (!IsLoaded || !UseNative || src == null || matrix == null)
            return false;
        try
        {
            int code = vizion_projective_trans_image(src, width, height, channels, matrix, matrix.Length, interp, adapt, null, 0, out outWidth, out outHeight);
            if (code == -2)
            {
                bad = true;
                return false;
            }
            if (code != 0 || outWidth < 1 || outHeight < 1)
                return false;
            pixels = new byte[outWidth * outHeight * channels];
            code = vizion_projective_trans_image(src, width, height, channels, matrix, matrix.Length, interp, adapt, pixels, pixels.Length, out outWidth, out outHeight);
            if (code == -2)
            {
                bad = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPolarTransImageExt(byte[] src, int srcWidth, int srcHeight, int channels, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, int interp, byte[] dst)
    {
        if (!IsLoaded || !UseNative || src == null || dst == null)
            return false;
        try
        {
            return vizion_polar_trans_image_ext(src, srcWidth, srcHeight, channels, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, interp, dst) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryVectorToHomMat2d(double[] px, double[] py, double[] qx, double[] qy, out double[] matrix)
        => TryVectorFit(vizion_vector_to_hom_mat2d, px, py, qx, qy, out matrix);

    public static bool TryVectorToSimilarity(double[] px, double[] py, double[] qx, double[] qy, out double[] matrix)
        => TryVectorFit(vizion_vector_to_similarity, px, py, qx, qy, out matrix);

    public static bool TryVectorToRigid(double[] px, double[] py, double[] qx, double[] qy, out double[] matrix)
        => TryVectorFit(vizion_vector_to_rigid, px, py, qx, qy, out matrix);

    delegate int VectorFitCall(double[] px, double[] py, double[] qx, double[] qy, int count, double[] out6);

    static bool TryVectorFit(VectorFitCall call, double[] px, double[] py, double[] qx, double[] qy, out double[] matrix)
    {
        matrix = new double[6];
        if (!IsLoaded || !UseNative || px == null || py == null || qx == null || qy == null)
            return false;
        try
        {
            return call(px, py, qx, qy, px.Length, matrix) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomVectorToProjHomMat2d(double[] px, double[] py, double[] pw, double[] qx, double[] qy, double[] qw, out double[] matrix, out bool failed)
    {
        matrix = new double[9];
        failed = false;
        if (!IsLoaded || !UseNative || px == null || py == null || pw == null || qx == null || qy == null || qw == null)
            return false;
        try
        {
            int code = vizion_hom_vector_to_proj_hom_mat2d(px, py, pw, qx, qy, qw, px.Length, matrix);
            if (code == -2)
            {
                failed = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_affine_trans_pixel(double[] matrix, int count, double[] rows, int rowCount, double[] cols, int colCount, double[] outRows, double[] outCols);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_projective_trans_pixel(double[] matrix, int count, double[] rows, int rowCount, double[] cols, int colCount, double[] outRows, double[] outCols);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_reflect(double[] matrix, int count, double px, double py, double qx, double qy, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_affine_trans_image(byte[] src, int width, int height, int channels, double[] matrix, int count, int interp, int adapt, byte[]? dst, int dstCapacity, out int outWidth, out int outHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_projective_trans_image(byte[] src, int width, int height, int channels, double[] matrix, int count, int interp, int adapt, byte[]? dst, int dstCapacity, out int outWidth, out int outHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_polar_trans_image_ext(byte[] src, int srcWidth, int srcHeight, int channels, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, int interp, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_vector_to_hom_mat2d(double[] px, double[] py, double[] qx, double[] qy, int count, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_vector_to_similarity(double[] px, double[] py, double[] qx, double[] qy, int count, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_vector_to_rigid(double[] px, double[] py, double[] qx, double[] qy, int count, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_vector_to_proj_hom_mat2d(double[] px, double[] py, double[] pw, double[] qx, double[] qy, double[] qw, int count, double[] out9);

    public static bool TryHomMat2dToAffinePar(double[] matrix, out double[] values, out bool degenerate)
    {
        values = new double[6];
        degenerate = false;
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            int code = vizion_hom_mat2d_to_affine_par(matrix, matrix.Length, out values[0], out values[1], out values[2], out values[3], out values[4], out values[5]);
            if (code == -2)
            {
                degenerate = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPolarTransImageInv(byte[] src, int srcWidth, int srcHeight, int channels, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, int interp, byte[] dst, out bool flat)
    {
        flat = false;
        if (!IsLoaded || !UseNative || src == null || dst == null)
            return false;
        try
        {
            int code = vizion_polar_trans_image_inv(src, srcWidth, srcHeight, channels, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, interp, dst);
            if (code == -2)
            {
                flat = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryShiftImage(byte[] src, int width, int height, int channels, int drow, int dcol, byte[] dst)
    {
        if (!IsLoaded || !UseNative || src == null || dst == null)
            return false;
        try
        {
            return vizion_shift_image(src, width, height, channels, drow, dcol, dst) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPadImage(byte[] src, int srcWidth, int srcHeight, int channels, int top, int left, int bottom, int right, int gray, int mode, out byte[] pixels, out int width, out int height, out bool tooLong)
    {
        pixels = Array.Empty<byte>();
        width = 0;
        height = 0;
        tooLong = false;
        if (!IsLoaded || !UseNative || src == null)
            return false;
        try
        {
            int code = vizion_pad_image(src, srcWidth, srcHeight, channels, top, left, bottom, right, gray, mode, null, 0, out width, out height);
            if (code == -2)
            {
                tooLong = true;
                return false;
            }
            if (code != 0 || width < 1 || height < 1)
                return false;
            pixels = new byte[width * height * channels];
            code = vizion_pad_image(src, srcWidth, srcHeight, channels, top, left, bottom, right, gray, mode, pixels, pixels.Length, out width, out height);
            if (code == -2)
            {
                tooLong = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAffineTransImageSize(byte[] src, int srcWidth, int srcHeight, int channels, double[] matrix, int interp, int width, int height, byte[] dst, out bool flat)
    {
        flat = false;
        if (!IsLoaded || !UseNative || src == null || matrix == null || dst == null)
            return false;
        try
        {
            int code = vizion_affine_trans_image_size(src, srcWidth, srcHeight, channels, matrix, matrix.Length, interp, width, height, dst);
            if (code == -2)
            {
                flat = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryTileImagesOffset(byte[] src, int srcWidth, int srcHeight, int channels, int offsetRow, int offsetCol, int row1, int column1, int row2, int column2, int width, int height, byte[] dst, out bool bad)
    {
        bad = false;
        if (!IsLoaded || !UseNative || src == null || dst == null)
            return false;
        try
        {
            int code = vizion_tile_images_offset(src, srcWidth, srcHeight, channels, offsetRow, offsetCol, row1, column1, row2, column2, width, height, dst);
            if (code == -2)
            {
                bad = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryProjectiveTransImageSize(byte[] src, int srcWidth, int srcHeight, int channels, double[] matrix, int interp, int width, int height, byte[] dst)
    {
        if (!IsLoaded || !UseNative || src == null || matrix == null || dst == null)
            return false;
        try
        {
            return vizion_projective_trans_image_size(src, srcWidth, srcHeight, channels, matrix, matrix.Length, interp, width, height, dst) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryVectorAngleToRigid(double row1, double column1, double angle1, double row2, double column2, double angle2, out double[] matrix)
    {
        matrix = new double[6];
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_vector_angle_to_rigid(row1, column1, angle1, row2, column2, angle2, matrix) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryCreatePose(double tx, double ty, double tz, double rx, double ry, double rz, int order, int rotation, int view, out double[] pose)
    {
        pose = new double[7];
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_create_pose(tx, ty, tz, rx, ry, rz, order, rotation, view, pose) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryConvertPoseType(double[] pose, int order, int rotation, int view, out double[] converted, out bool bad)
    {
        converted = new double[7];
        bad = false;
        if (!IsLoaded || !UseNative || pose == null)
            return false;
        try
        {
            int code = vizion_convert_pose_type(pose, pose.Length, order, rotation, view, converted);
            if (code == -2)
            {
                bad = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat2d_to_affine_par(double[] matrix, int count, out double sx, out double sy, out double phi, out double theta, out double tx, out double ty);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_polar_trans_image_inv(byte[] src, int srcWidth, int srcHeight, int channels, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, int interp, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_shift_image(byte[] src, int width, int height, int channels, int drow, int dcol, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pad_image(byte[] src, int srcWidth, int srcHeight, int channels, int top, int left, int bottom, int right, int gray, int mode, byte[]? dst, int dstCapacity, out int outWidth, out int outHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_affine_trans_image_size(byte[] src, int srcWidth, int srcHeight, int channels, double[] matrix, int count, int interp, int width, int height, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_tile_images_offset(byte[] src, int srcWidth, int srcHeight, int channels, int offsetRow, int offsetCol, int row1, int column1, int row2, int column2, int width, int height, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_projective_trans_image_size(byte[] src, int srcWidth, int srcHeight, int channels, double[] matrix, int count, int interp, int width, int height, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_vector_angle_to_rigid(double row1, double column1, double angle1, double row2, double column2, double angle2, double[] out6);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_create_pose(double tx, double ty, double tz, double rx, double ry, double rz, int order, int rotation, int view, double[] out7);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_convert_pose_type(double[] pose, int count, int order, int rotation, int view, double[] out7);

    public static bool TryPoseToHomMat3d(double[] pose, out double[] matrix, out int bad)
    {
        matrix = new double[12];
        bad = 0;
        if (!IsLoaded || !UseNative || pose == null)
            return false;
        try
        {
            int code = vizion_pose_to_hom_mat3d(pose, pose.Length, matrix);
            if (code == -2 || code == -1)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat3dToPose(double[] matrix, out double[] pose, out bool rigid)
    {
        pose = new double[7];
        rigid = false;
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            int code = vizion_hom_mat3d_to_pose(matrix, matrix.Length, pose);
            if (code == -2)
            {
                rigid = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPoseInvert(double[] pose, out double[] inverted, out int bad)
    {
        inverted = new double[7];
        bad = 0;
        if (!IsLoaded || !UseNative || pose == null)
            return false;
        try
        {
            int code = vizion_pose_invert(pose, pose.Length, inverted);
            if (code == -2 || code == -1)
            {
                bad = 2;
                return false;
            }
            if (code == -3)
            {
                bad = 3;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPoseCompose(double[] left, double[] right, out double[] composed, out int bad)
    {
        composed = new double[7];
        bad = 0;
        if (!IsLoaded || !UseNative || left == null || right == null)
            return false;
        try
        {
            int code = vizion_pose_compose(left, left.Length, right, right.Length, composed);
            if (code == -2 || code == -1)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat3dIdentity(out double[] matrix)
    {
        matrix = new double[12];
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_hom_mat3d_identity(matrix) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat3dTranslate(double[] matrix, double tx, double ty, double tz, out double[] moved)
    {
        moved = new double[12];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat3d_translate(matrix, matrix.Length, tx, ty, tz, moved) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat3dRotate(double[] matrix, double phi, int axis, double px, double py, double pz, out double[] spun)
    {
        spun = new double[12];
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            return vizion_hom_mat3d_rotate(matrix, matrix.Length, phi, axis, px, py, pz, spun) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat3dCompose(double[] left, double[] right, out double[] composed)
    {
        composed = new double[12];
        if (!IsLoaded || !UseNative || left == null || right == null)
            return false;
        try
        {
            return vizion_hom_mat3d_compose(left, left.Length, right, right.Length, composed) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryHomMat3dInvert(double[] matrix, out double[] inverted, out bool singular)
    {
        inverted = new double[12];
        singular = false;
        if (!IsLoaded || !UseNative || matrix == null)
            return false;
        try
        {
            int code = vizion_hom_mat3d_invert(matrix, matrix.Length, inverted);
            if (code == -2)
            {
                singular = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAffineTransPoint3d(double[] matrix, double[] px, double[] py, double[] pz, out double[] qx, out double[] qy, out double[] qz)
    {
        qx = new double[px.Length];
        qy = new double[px.Length];
        qz = new double[px.Length];
        if (!IsLoaded || !UseNative || matrix == null || px == null || py == null || pz == null)
            return false;
        try
        {
            return vizion_affine_trans_point_3d(matrix, matrix.Length, px, py, pz, px.Length, qx, qy, qz) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pose_to_hom_mat3d(double[] pose, int count, double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat3d_to_pose(double[] matrix, int count, double[] out7);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pose_invert(double[] pose, int count, double[] out7);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pose_compose(double[] left, int leftCount, double[] right, int rightCount, double[] out7);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat3d_identity(double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat3d_translate(double[] matrix, int count, double tx, double ty, double tz, double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat3d_rotate(double[] matrix, int count, double phi, int axis, double px, double py, double pz, double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat3d_compose(double[] left, int leftCount, double[] right, int rightCount, double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_hom_mat3d_invert(double[] matrix, int count, double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_affine_trans_point_3d(double[] matrix, int count, double[] px, double[] py, double[] pz, int pointCount, double[] qx, double[] qy, double[] qz);

    public static bool TryAxisAngleToQuat(double axisX, double axisY, double axisZ, double angle, out double[] quat, out int bad)
    {
        quat = new double[4];
        bad = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int code = vizion_axis_angle_to_quat(axisX, axisY, axisZ, angle, quat);
            if (code == -2)
            {
                bad = 3;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryQuatCompose(double[] left, double[] right, out double[] composed, out int bad)
        => TryQuatPair(vizion_quat_compose, left, right, out composed, out bad);

    public static bool TryQuatConjugate(double[] quat, out double[] conjugated, out int bad)
        => TryQuatUnary(vizion_quat_conjugate, quat, out conjugated, out bad);

    public static bool TryQuatNormalize(double[] quat, out double[] normalized, out int bad)
        => TryQuatUnary(vizion_quat_normalize, quat, out normalized, out bad);

    public static bool TryQuatInvert(double[] quat, out double[] inverted, out int bad)
        => TryQuatUnary(vizion_quat_invert, quat, out inverted, out bad);

    public static bool TryQuatToHomMat3d(double[] quat, out double[] matrix, out int bad)
    {
        matrix = new double[12];
        bad = 0;
        if (!IsLoaded || !UseNative || quat == null)
            return false;
        try
        {
            int code = vizion_quat_to_hom_mat3d(quat, quat.Length, matrix);
            if (code == -2)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPoseToQuat(double[] pose, out double[] quat, out int bad)
    {
        quat = new double[4];
        bad = 0;
        if (!IsLoaded || !UseNative || pose == null)
            return false;
        try
        {
            int code = vizion_pose_to_quat(pose, pose.Length, quat);
            if (code == -2 || code == -1)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryQuatToPose(double[] quat, out double[] pose, out int bad)
    {
        pose = new double[7];
        bad = 0;
        if (!IsLoaded || !UseNative || quat == null)
            return false;
        try
        {
            int code = vizion_quat_to_pose(quat, quat.Length, pose);
            if (code == -2)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPolarTransRegion(byte[] src, int srcWidth, int srcHeight, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, byte[] dst)
    {
        if (!IsLoaded || !UseNative || src == null || dst == null)
            return false;
        try
        {
            return vizion_polar_trans_region(src, srcWidth, srcHeight, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, dst) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPolarTransRegionInv(byte[] src, int srcWidth, int srcHeight, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, byte[] dst, out bool flat)
    {
        flat = false;
        if (!IsLoaded || !UseNative || src == null || dst == null)
            return false;
        try
        {
            int code = vizion_polar_trans_region_inv(src, srcWidth, srcHeight, row, column, angleStart, angleEnd, radiusStart, radiusEnd, width, height, dst);
            if (code == -2)
            {
                flat = true;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    delegate int QuatUnaryCall(double[] quat, int count, double[] out4);
    delegate int QuatPairCall(double[] left, int leftCount, double[] right, int rightCount, double[] out4);

    static bool TryQuatUnary(QuatUnaryCall call, double[] quat, out double[] result, out int bad)
    {
        result = new double[4];
        bad = 0;
        if (!IsLoaded || !UseNative || quat == null)
            return false;
        try
        {
            int code = call(quat, quat.Length, result);
            if (code == -2)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    static bool TryQuatPair(QuatPairCall call, double[] left, double[] right, out double[] result, out int bad)
    {
        result = new double[4];
        bad = 0;
        if (!IsLoaded || !UseNative || left == null || right == null)
            return false;
        try
        {
            int code = call(left, left.Length, right, right.Length, result);
            if (code == -2)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_axis_angle_to_quat(double axisX, double axisY, double axisZ, double angle, double[] out4);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_quat_compose(double[] left, int leftCount, double[] right, int rightCount, double[] out4);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_quat_conjugate(double[] quat, int count, double[] out4);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_quat_normalize(double[] quat, int count, double[] out4);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_quat_invert(double[] quat, int count, double[] out4);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_quat_to_hom_mat3d(double[] quat, int count, double[] out12);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_pose_to_quat(double[] pose, int count, double[] out4);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_quat_to_pose(double[] quat, int count, double[] out7);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_polar_trans_region(byte[] src, int srcWidth, int srcHeight, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, byte[] dst);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_polar_trans_region_inv(byte[] src, int srcWidth, int srcHeight, double row, double column, double angleStart, double angleEnd, double radiusStart, double radiusEnd, int width, int height, byte[] dst);

    public static bool TrySmallestRectangle2(Region region, out OrientedRectangle rectangle, out bool found)
    {
        rectangle = default;
        found = false;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            int hit = 0;
            double row = 0, column = 0, phi = 0, length1 = 0, length2 = 0;
            if (vizion_smallest_rectangle2(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref row, ref column, ref phi, ref length1, ref length2, ref hit) != 0)
                return false;
            found = hit != 0;
            rectangle = new OrientedRectangle(row, column, phi, length1, length2);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TrySmallestCircle(Region region, out EnclosingCircle circle, out bool found)
    {
        circle = default;
        found = false;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            int hit = 0;
            double row = 0, column = 0, radius = 0;
            if (vizion_smallest_circle(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref row, ref column, ref radius, ref hit) != 0)
                return false;
            found = hit != 0;
            circle = new EnclosingCircle(row, column, radius);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryRegionFeatures(Region region, out double[] values)
    {
        values = new double[33];
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            return vizion_region_features(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, values) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGrayFeatures(byte[] gray, Region region, int feature, out double value)
    {
        value = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return false;
        try
        {
            return vizion_gray_features(gray, region.Width, region.Height, region.Rows, region.Columns, region.Lengths, region.Rows.Length, feature, ref value) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGetImageSize(int width, int height, out int outWidth, out int outHeight)
    {
        outWidth = 0;
        outHeight = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int w = 0, h = 0;
            if (vizion_get_image_size(width, height, ref w, ref h) != 0)
                return false;
            outWidth = w;
            outHeight = h;
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGetGrayval(ImageBuffer image, double[] rows, double[] columns, out int[] values, out int bad)
    {
        values = Array.Empty<int>();
        bad = 0;
        if (!IsLoaded || !UseNative || image == null || rows == null || columns == null)
            return false;
        if (image.Channels != 1 && image.Channels != 3)
            return false;
        try
        {
            int written = 0;
            int need = image.Channels == 1 ? rows.Length : rows.Length * 3;
            var buffer = new int[Math.Max(1, need)];
            int code = vizion_get_grayval(image.Pixels, image.Width, image.Height, image.Channels, rows, columns, rows.Length, buffer, buffer.Length, ref written);
            if (code == -2)
            {
                bad = 2;
                return false;
            }
            if (code != 0)
                return false;
            values = new int[written];
            Array.Copy(buffer, values, written);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryMinMaxGray(byte[] gray, byte[] mask, byte[]? domain, int width, int height, double percent, out double minimum, out double maximum, out double range, out int bad)
    {
        minimum = maximum = range = 0;
        bad = 0;
        if (!IsLoaded || !UseNative || gray == null || mask == null)
            return false;
        try
        {
            double min = 0, max = 0, span = 0;
            int code = vizion_min_max_gray(gray, mask, domain, width, height, percent, ref min, ref max, ref span);
            if (code == -2)
            {
                bad = 2;
                return false;
            }
            if (code != 0)
                return false;
            minimum = min;
            maximum = max;
            range = span;
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGrayHisto(byte[] gray, byte[] mask, byte[]? domain, int width, int height, out int[] absolute, out double[] relative)
    {
        absolute = new int[256];
        relative = new double[256];
        if (!IsLoaded || !UseNative || gray == null || mask == null)
            return false;
        try
        {
            return vizion_gray_histo(gray, mask, domain, width, height, absolute, relative) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGrayProjections(byte[] gray, byte[] mask, byte[]? domain, int width, int height, out double[] hor, out double[] vert)
    {
        hor = new double[height];
        vert = new double[width];
        if (!IsLoaded || !UseNative || gray == null || mask == null)
            return false;
        try
        {
            return vizion_gray_projections(gray, mask, domain, width, height, hor, vert) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPointsHarris(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, double alpha, bool subpixel, out double[] rows, out double[] columns)
    {
        rows = Array.Empty<double>();
        columns = Array.Empty<double>();
        if (!IsLoaded || !UseNative || gray == null)
            return false;
        try
        {
            int written = 0;
            if (vizion_points_harris(gray, domain, width, height, sigma, threshold, alpha, subpixel ? 1 : 0, null, null, 0, ref written) != 0)
                return false;
            rows = new double[Math.Max(1, written)];
            columns = new double[Math.Max(1, written)];
            if (vizion_points_harris(gray, domain, width, height, sigma, threshold, alpha, subpixel ? 1 : 0, rows, columns, rows.Length, ref written) != 0)
                return false;
            if (written != rows.Length)
            {
                Array.Resize(ref rows, written);
                Array.Resize(ref columns, written);
            }
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_smallest_rectangle2(int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double row, ref double column, ref double phi, ref double length1, ref double length2, ref int found);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_smallest_circle(int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double row, ref double column, ref double radius, ref int found);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_features(int[] rows, int[] columns, int[] lengths, int count, int width, int height, double[] out33);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_features(byte[] gray, int width, int height, int[] rows, int[] columns, int[] lengths, int count, int feature, ref double value);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_get_image_size(int width, int height, ref int outWidth, ref int outHeight);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_get_grayval(byte[] pixels, int width, int height, int channels, double[] rows, double[] columns, int count, int[] values, int capacity, ref int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_min_max_gray(byte[] gray, byte[] mask, byte[]? domain, int width, int height, double percent, ref double minimum, ref double maximum, ref double range);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_histo(byte[] gray, byte[] mask, byte[]? domain, int width, int height, int[] absolute, double[] relative);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_projections(byte[] gray, byte[] mask, byte[]? domain, int width, int height, double[] hor, double[] vert);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_points_harris(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, double alpha, int subpixel, double[]? rows, double[]? columns, int capacity, ref int written);

    public static bool TryPointsFoerstner(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, out double[] rows, out double[] columns) =>
        TryPointCall((double[]? r, double[]? c, int cap, ref int written) => vizion_points_foerstner(gray, domain, width, height, sigma, threshold, r, c, cap, ref written), gray, out rows, out columns);

    public static bool TryPointsLepetit(byte[] gray, byte[]? domain, int width, int height, int minGray, bool nonmax, out double[] rows, out double[] columns) =>
        TryPointCall((double[]? r, double[]? c, int cap, ref int written) => vizion_points_lepetit(gray, domain, width, height, minGray, nonmax ? 1 : 0, r, c, cap, ref written), gray, out rows, out columns);

    public static bool TryLocalExtremaSubPix(byte[] gray, byte[]? domain, int width, int height, int filter, double sigma, double limit, bool maxima, out double[] rows, out double[] columns) =>
        TryPointCall((double[]? r, double[]? c, int cap, ref int written) => vizion_local_extrema_sub_pix(gray, domain, width, height, filter, sigma, limit, maxima ? 1 : 0, r, c, cap, ref written), gray, out rows, out columns);

    public static bool TrySaddlePointsSubPix(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, out double[] rows, out double[] columns) =>
        TryPointCall((double[]? r, double[]? c, int cap, ref int written) => vizion_saddle_points_sub_pix(gray, domain, width, height, sigma, threshold, r, c, cap, ref written), gray, out rows, out columns);

    delegate int PointNative(double[]? rows, double[]? columns, int capacity, ref int written);

    static bool TryPointCall(PointNative call, byte[] gray, out double[] rows, out double[] columns)
    {
        rows = Array.Empty<double>();
        columns = Array.Empty<double>();
        if (!IsLoaded || !UseNative || gray == null)
            return false;
        try
        {
            int written = 0;
            if (call(null, null, 0, ref written) != 0)
                return false;
            rows = new double[Math.Max(1, written)];
            columns = new double[Math.Max(1, written)];
            if (call(rows, columns, rows.Length, ref written) != 0)
                return false;
            if (written != rows.Length)
            {
                Array.Resize(ref rows, written);
                Array.Resize(ref columns, written);
            }
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryCoocFeatureImage(byte[] gray, byte[] mask, int width, int height, int bins, int drow, int dcol, out double energy, out double correlation, out double homogeneity, out double contrast)
    {
        energy = correlation = homogeneity = contrast = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_cooc_feature_image(gray, mask, width, height, bins, drow, dcol, ref energy, ref correlation, ref homogeneity, ref contrast) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryEntropyGray(byte[] gray, byte[] mask, bool natural, out double entropy)
    {
        entropy = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_entropy_gray(gray, mask, gray.Length, natural ? 1 : 0, ref entropy) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGrayPlane(byte[] gray, byte[] mask, int width, int height, out double mrow, out double mcol, out double alpha, out double beta, out double mean, out double deviation)
    {
        mrow = mcol = alpha = beta = mean = deviation = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_gray_plane(gray, mask, width, height, ref mrow, ref mcol, ref alpha, ref beta, ref mean, ref deviation) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAreaCenterGray(byte[] gray, byte[] mask, int width, int height, out double area, out double row, out double column)
    {
        area = row = column = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_area_center_gray(gray, mask, width, height, ref area, ref row, ref column) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_points_foerstner(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, double[]? rows, double[]? columns, int capacity, ref int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_points_lepetit(byte[] gray, byte[]? domain, int width, int height, int minGray, int nonmax, double[]? rows, double[]? columns, int capacity, ref int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_local_extrema_sub_pix(byte[] gray, byte[]? domain, int width, int height, int filter, double sigma, double limit, int maxima, double[]? rows, double[]? columns, int capacity, ref int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_saddle_points_sub_pix(byte[] gray, byte[]? domain, int width, int height, double sigma, double threshold, double[]? rows, double[]? columns, int capacity, ref int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_cooc_feature_image(byte[] gray, byte[] mask, int width, int height, int bins, int drow, int dcol, ref double energy, ref double correlation, ref double homogeneity, ref double contrast);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_entropy_gray(byte[] gray, byte[] mask, int pixels, int natural, ref double entropy);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_plane(byte[] gray, byte[] mask, int width, int height, ref double mrow, ref double mcol, ref double alpha, ref double beta, ref double mean, ref double deviation);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_area_center_gray(byte[] gray, byte[] mask, int width, int height, ref double area, ref double row, ref double column);

    public static bool TryHisto2Dim(byte[] gray1, byte[] gray2, byte[]? domain1, byte[]? domain2, int width, int height, byte[] histo)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_histo_2dim(gray1, gray2, domain1, domain2, width, height, histo) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryCornerResponse(byte[] gray, int width, int height, int block, double weight, double scale, byte[] mapped)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_corner_response(gray, width, height, block, weight, scale, mapped) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGetGrayvalInterpolated(byte[] pixels, int width, int height, int channels, double[] rows, double[] columns, int mode, double[] values, out int bad)
    {
        bad = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int written = 0;
            int code = vizion_get_grayval_interpolated(pixels, width, height, channels, rows, columns, rows.Length, mode, values, values.Length, ref written);
            if (code == 2)
            {
                bad = 2;
                return false;
            }
            return code == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGrayHistoRange(byte[] gray, byte[] mask, double low, double high, int bins, int[] counts)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_gray_histo_range(gray, mask, gray.Length, low, high, bins, counts) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryGrayHistoAbs(byte[] gray, byte[] mask, int step, int[] counts)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            int bins = 0;
            return vizion_gray_histo_abs(gray, mask, gray.Length, step, counts, ref bins) == 0 && bins == counts.Length;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryEllipticAxisGray(byte[] gray, byte[] mask, int width, int height, out double ra, out double rb, out double phi)
    {
        ra = rb = phi = 0;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_elliptic_axis_gray(gray, mask, width, height, ref ra, ref rb, ref phi) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryDiameterRegion(Region region, out double row1, out double column1, out double row2, out double column2, out double diameter)
    {
        row1 = column1 = row2 = column2 = diameter = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            return vizion_diameter_region(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref row1, ref column1, ref row2, ref column2, ref diameter) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_histo_2dim(byte[] gray1, byte[] gray2, byte[]? domain1, byte[]? domain2, int width, int height, byte[] histo);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_corner_response(byte[] gray, int width, int height, int block, double weight, double scale, byte[] mapped);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_get_grayval_interpolated(byte[] pixels, int width, int height, int channels, double[] rows, double[] columns, int count, int mode, double[] values, int capacity, ref int written);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_histo_range(byte[] gray, byte[] mask, int pixels, double low, double high, int bins, int[] counts);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_histo_abs(byte[] gray, byte[] mask, int pixels, int step, int[] counts, ref int bins);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_elliptic_axis_gray(byte[] gray, byte[] mask, int width, int height, ref double ra, ref double rb, ref double phi);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_diameter_region(int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double row1, ref double column1, ref double row2, ref double column2, ref double diameter);

    public static bool TryMomentsRegion2nd(Region region, out double m11, out double m20, out double m02)
    {
        m11 = m20 = m02 = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            return vizion_moments_region_2nd(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref m11, ref m20, ref m02) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_moments_region_2nd(int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double m11, ref double m20, ref double m02);

    public static bool TryMomentsRegion3rd(Region region, out double m21, out double m12, out double m03, out double m30)
    {
        m21 = m12 = m03 = m30 = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            return vizion_moments_region_3rd(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref m21, ref m12, ref m03, ref m30) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAreaHoles(Region region, out double area)
    {
        area = 0;
        if (!IsLoaded || !UseNative || region == null)
            return false;
        try
        {
            return vizion_area_holes(region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref area) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFeatureOrder(double[] values, bool down, int[] indexes)
    {
        if (!IsLoaded || !UseNative || values == null || indexes == null)
            return false;
        try
        {
            return vizion_feature_order(values, values.Length, down ? 1 : 0, indexes) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryFeaturePercentile(double[] values, double percent, out double cutoff)
    {
        cutoff = 0;
        if (!IsLoaded || !UseNative || values == null)
            return false;
        try
        {
            return vizion_feature_percentile(values, values.Length, percent, ref cutoff) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_moments_region_3rd(int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double m21, ref double m12, ref double m03, ref double m30);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_area_holes(int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double area);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_feature_order(double[] values, int count, int order, int[] indexes);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_feature_percentile(double[] values, int count, double percent, ref double cutoff);

    public static int GrayFactsNative(
        byte[] gray, Region region,
        out double drow, out double dcol, out double distance, out double balance, out double phi,
        out int side, out double grow, out double gcol)
    {
        drow = dcol = distance = balance = phi = grow = gcol = 0;
        side = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_gray_facts(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref drow, ref dcol, ref distance, ref balance, ref phi, ref side, ref grow, ref gcol);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int GrayHalfNative(
        byte[] gray, Region region, bool dark,
        int[] outRows, int[] outColumns, int[] outLengths, out int outCount)
    {
        outCount = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null || outRows == null || outColumns == null || outLengths == null)
            return -99;
        try
        {
            return vizion_gray_half(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, dark ? 1 : 0,
                outRows, outColumns, outLengths, outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int EdgeContrastNative(byte[] gray, Region region, out double contrast)
    {
        contrast = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_edge_contrast(gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref contrast);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int EdgeMeansNative(byte[] gray, Region region, out double innerMean, out double outerMean)
    {
        innerMean = 0;
        outerMean = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_edge_means(gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, ref innerMean, ref outerMean);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int EdgeRingNative(
        byte[] gray, Region region, bool outer,
        int[] outRows, int[] outColumns, int[] outLengths, out int outCount)
    {
        outCount = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null || outRows == null || outColumns == null || outLengths == null)
            return -99;
        try
        {
            return vizion_edge_ring(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, outer ? 1 : 0,
                outRows, outColumns, outLengths, outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int EdgeSpotNative(
        byte[] gray, Region region,
        out double signedDiff, out double floor, out double row, out double column, out int side)
    {
        signedDiff = floor = row = column = 0;
        side = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_edge_spot(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref signedDiff, ref floor, ref row, ref column, ref side);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int EdgeWeakNative(
        byte[] gray, Region region, double limit,
        out double weakCount, out double floor,
        int[]? outRows, int[]? outColumns, int[]? outLengths, out int outCount)
    {
        weakCount = 0;
        floor = 0;
        outCount = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_edge_weak(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, limit,
                ref weakCount, ref floor, outRows, outColumns, outLengths, outRows == null ? 0 : outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int BandCountNative(byte[] gray, Region region, double low, double high, out double count, out double area)
    {
        count = 0;
        area = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_band_count(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, low, high,
                ref count, ref area);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int BandRegionNative(
        byte[] gray, Region region, double low, double high,
        int[] outRows, int[] outColumns, int[] outLengths, out int outCount)
    {
        outCount = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null || outRows == null || outColumns == null || outLengths == null)
            return -99;
        try
        {
            return vizion_band_region(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, low, high,
                outRows, outColumns, outLengths, outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int GrayExtremeNative(byte[] gray, Region region, bool bright, out double row, out double column, out double value)
    {
        row = column = value = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_gray_extreme(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height, bright ? 1 : 0,
                ref row, ref column, ref value);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_facts(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double drow, ref double dcol, ref double distance, ref double balance, ref double phi,
        ref int side, ref double grow, ref double gcol);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_half(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, int dark,
        int[] outRows, int[] outColumns, int[] outLengths, int capacity, ref int outCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_contrast(byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double contrast);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_means(byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, ref double innerMean, ref double outerMean);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_ring(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, int which,
        int[] outRows, int[] outColumns, int[] outLengths, int capacity, ref int outCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_spot(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double signedDiff, ref double floor, ref double row, ref double column, ref int side);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_weak(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, double limit,
        ref double weakCount, ref double floor,
        int[]? outRows, int[]? outColumns, int[]? outLengths, int capacity, ref int outCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_band_count(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, double low, double high,
        ref double bandCount, ref double area);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_band_region(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, double low, double high,
        int[] outRows, int[] outColumns, int[] outLengths, int capacity, ref int outCount);

    public static int GraySpanNative(byte[] gray, Region region, out double low, out double high)
    {
        low = 0;
        high = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_region_gray_span(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref low, ref high);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int PeakRegionNative(
        byte[] gray, Region region, int[] outRows, int[] outColumns, int[] outLengths, out int outCount)
    {
        outCount = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null || outRows == null || outColumns == null || outLengths == null)
            return -99;
        try
        {
            return vizion_peak_region(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                outRows, outColumns, outLengths, outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int GrayModesNative(
        byte[] gray, Region region,
        out double mode, out double count, out double second, out double secondCount, out double area)
    {
        mode = count = second = secondCount = area = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null)
            return -99;
        try
        {
            return vizion_gray_modes(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref mode, ref count, ref second, ref secondCount, ref area);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int ModeRegionNative(
        byte[] gray, Region region, int[] outRows, int[] outColumns, int[] outLengths, out int outCount)
    {
        outCount = 0;
        if (!IsLoaded || !UseNative || gray == null || region == null || outRows == null || outColumns == null || outLengths == null)
            return -99;
        try
        {
            return vizion_mode_region(
                gray, region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                outRows, outColumns, outLengths, outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_extreme(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height, int bright,
        ref double row, ref double column, ref double value);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_region_gray_span(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double low, ref double high);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_peak_region(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int[] outRows, int[] outColumns, int[] outLengths, int capacity, ref int outCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gray_modes(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double mode, ref double modeCount, ref double second, ref double secondCount, ref double area);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_mode_region(
        byte[] gray, int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int[] outRows, int[] outColumns, int[] outLengths, int capacity, ref int outCount);

    public static int AxisFactsNative(
        Region region,
        out double phi, out double major, out double minor,
        out int row1, out int column1, out int row2, out int column2)
    {
        phi = major = minor = 0;
        row1 = column1 = row2 = column2 = 0;
        if (!IsLoaded || !UseNative || region == null)
            return -99;
        try
        {
            return vizion_axis_facts(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref phi, ref major, ref minor, ref row1, ref column1, ref row2, ref column2);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int AxisRegionNative(
        Region region, int[] outRows, int[] outColumns, int[] outLengths, out int outCount)
    {
        outCount = 0;
        if (!IsLoaded || !UseNative || region == null || outRows == null || outColumns == null || outLengths == null)
            return -99;
        try
        {
            return vizion_axis_region(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                outRows, outColumns, outLengths, outRows.Length, ref outCount);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int MomentsCentralNative(Region region, out double mu20, out double mu02, out double mu11)
    {
        mu20 = mu02 = mu11 = 0;
        if (!IsLoaded || !UseNative || region == null)
            return -99;
        try
        {
            return vizion_moments_region_central(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref mu20, ref mu02, ref mu11);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int MomentsInvarNative(Region region, out double i1, out double i2)
    {
        i1 = i2 = 0;
        if (!IsLoaded || !UseNative || region == null)
            return -99;
        try
        {
            return vizion_moments_region_2nd_invar(
                region.Rows, region.Columns, region.Lengths, region.Rows.Length, region.Width, region.Height,
                ref i1, ref i2);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_axis_facts(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double phi, ref double major, ref double minor,
        ref int row1, ref int column1, ref int row2, ref int column2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_axis_region(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        int[] outRows, int[] outColumns, int[] outLengths, int capacity, ref int outCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_moments_region_central(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double mu20, ref double mu02, ref double mu11);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_moments_region_2nd_invar(
        int[] rows, int[] columns, int[] lengths, int count, int width, int height,
        ref double i1, ref double i2);

    public static bool TrySobelAmp(byte[] gray, int width, int height, int size, bool sumSqrt, byte[] output)
    {
        if (!IsLoaded || !UseNative || gray == null || output == null)
            return false;
        try
        {
            return vizion_sobel_amp(gray, width, height, size, sumSqrt ? 1 : 0, output) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static EdgePoint[][]? TryContourRegionXld(byte[] mask, int width, int height, int mode)
    {
        if (!IsLoaded || !UseNative || mask == null)
            return null;
        try
        {
            int code = vizion_contour_region_xld(mask, width, height, mode, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            if (chains == 0)
                return Array.Empty<EdgePoint[]>();
            var cols = new double[points];
            var rows = new double[points];
            var lengths = new int[chains];
            code = vizion_contour_region_xld(mask, width, height, mode, cols, rows, lengths, points, chains, out int writtenPoints, out int writtenChains);
            if (code != 0 || writtenPoints != points || writtenChains != chains)
                return null;
            return UnpackContours(cols, rows, lengths);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static int FitEllipseXldNative(double[] cols, double[] rows, out double row, out double col, out double phi, out double radius1, out double radius2)
    {
        row = col = phi = radius1 = radius2 = 0;
        if (!IsLoaded || !UseNative || cols == null || rows == null)
            return -99;
        try
        {
            return vizion_fit_ellipse_xld(cols, rows, cols.Length, ref row, ref col, ref phi, ref radius1, ref radius2);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int FitRectangle2XldNative(double[] cols, double[] rows, out double row, out double col, out double phi, out double length1, out double length2)
    {
        row = col = phi = length1 = length2 = 0;
        if (!IsLoaded || !UseNative || cols == null || rows == null)
            return -99;
        try
        {
            return vizion_fit_rectangle2_xld(cols, rows, cols.Length, ref row, ref col, ref phi, ref length1, ref length2);
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static EdgePoint[][]? TryUnionContoursXld(double[] cols, double[] rows, int[] lengths, double maxDist, double maxAngle, bool collinear)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return null;
        try
        {
            int code = vizion_union_contours_xld(cols, rows, lengths, lengths.Length, maxDist, maxAngle, collinear ? 1 : 0, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            if (chains == 0)
                return Array.Empty<EdgePoint[]>();
            var outCols = new double[points];
            var outRows = new double[points];
            var outLengths = new int[chains];
            code = vizion_union_contours_xld(cols, rows, lengths, lengths.Length, maxDist, maxAngle, collinear ? 1 : 0, outCols, outRows, outLengths, points, chains, out int writtenPoints, out int writtenChains);
            if (code != 0 || writtenPoints != points || writtenChains != chains)
                return null;
            return UnpackContours(outCols, outRows, outLengths);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    static EdgePoint[][] UnpackContours(double[] cols, double[] rows, int[] lengths)
    {
        var contours = new EdgePoint[lengths.Length][];
        int at = 0;
        for (int chain = 0; chain < lengths.Length; chain++)
        {
            var points = new EdgePoint[lengths[chain]];
            for (int i = 0; i < points.Length; i++)
                points[i] = new EdgePoint(rows[at + i], cols[at + i]);
            contours[chain] = points;
            at += lengths[chain];
        }
        return contours;
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_sobel_amp(byte[] gray, int width, int height, int size, int sumSqrt, byte[] output);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_contour_region_xld(
        byte[] mask, int width, int height, int mode,
        double[]? cols, double[]? rows, int[]? chainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int chainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fit_ellipse_xld(
        double[] cols, double[] rows, int count,
        ref double row, ref double col, ref double phi, ref double radius1, ref double radius2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_fit_rectangle2_xld(
        double[] cols, double[] rows, int count,
        ref double row, ref double col, ref double phi, ref double length1, ref double length2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_union_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        double maxDist, double maxAngle, int collinear,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    delegate int ContourChainCall(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    static EdgePoint[][]? TryContourChain(double[] cols, double[] rows, int[] lengths, ContourChainCall call)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return null;
        try
        {
            int code = call(cols, rows, lengths, lengths.Length, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            if (chains == 0)
                return Array.Empty<EdgePoint[]>();
            var outCols = new double[Math.Max(points, 1)];
            var outRows = new double[Math.Max(points, 1)];
            var outLengths = new int[chains];
            code = call(cols, rows, lengths, lengths.Length, outCols, outRows, outLengths, points, chains, out int writtenPoints, out int writtenChains);
            if (code != 0 || writtenPoints != points || writtenChains != chains)
                return null;
            return UnpackContours(outCols, outRows, outLengths);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[][]? TrySegmentContoursXld(double[] cols, double[] rows, int[] lengths, int mode, double maxDist) =>
        TryContourChain(cols, rows, lengths, (double[] c, double[] r, int[] l, int n, double[]? oc, double[]? orow, int[]? ol, int pc, int cc, out int points, out int chains) =>
            vizion_segment_contours_xld(c, r, l, n, mode, maxDist, oc, orow, ol, pc, cc, out points, out chains));

    public static EdgePoint[][]? TrySmoothContoursXld(double[] cols, double[] rows, int[] lengths, int numPoints) =>
        TryContourChain(cols, rows, lengths, (double[] c, double[] r, int[] l, int n, double[]? oc, double[]? orow, int[]? ol, int pc, int cc, out int points, out int chains) =>
            vizion_smooth_contours_xld(c, r, l, n, numPoints, oc, orow, ol, pc, cc, out points, out chains));

    public static EdgePoint[][]? TryCloseContoursXld(double[] cols, double[] rows, int[] lengths) =>
        TryContourChain(cols, rows, lengths, (double[] c, double[] r, int[] l, int n, double[]? oc, double[]? orow, int[]? ol, int pc, int cc, out int points, out int chains) =>
            vizion_close_contours_xld(c, r, l, n, oc, orow, ol, pc, cc, out points, out chains));

    public static EdgePoint[][]? TrySortContoursXld(double[] cols, double[] rows, int[] lengths, bool character, bool ascending, bool byColumn) =>
        TryContourChain(cols, rows, lengths, (double[] c, double[] r, int[] l, int n, double[]? oc, double[]? orow, int[]? ol, int pc, int cc, out int points, out int chains) =>
            vizion_sort_contours_xld(c, r, l, n, character ? 1 : 0, ascending ? 1 : 0, byColumn ? 1 : 0, oc, orow, ol, pc, cc, out points, out chains));

    public static EdgePoint[][]? TrySelectContoursXld(double[] cols, double[] rows, int[] lengths, string feature, double minValue, double maxValue) =>
        TryContourChain(cols, rows, lengths, (double[] c, double[] r, int[] l, int n, double[]? oc, double[]? orow, int[]? ol, int pc, int cc, out int points, out int chains) =>
            vizion_select_contours_xld(c, r, l, n, feature, minValue, maxValue, oc, orow, ol, pc, cc, out points, out chains));

    public static EdgePoint[][]? TryGenCrossContourXld(double[] rows, double[] cols, double size, double angle)
    {
        if (!IsLoaded || !UseNative || rows == null || cols == null)
            return null;
        try
        {
            int code = vizion_gen_cross_contour_xld(rows, cols, rows.Length, size, angle, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            if (chains == 0)
                return Array.Empty<EdgePoint[]>();
            var outCols = new double[points];
            var outRows = new double[points];
            var outLengths = new int[chains];
            code = vizion_gen_cross_contour_xld(rows, cols, rows.Length, size, angle, outCols, outRows, outLengths, points, chains, out int writtenPoints, out int writtenChains);
            if (code != 0 || writtenPoints != points || writtenChains != chains)
                return null;
            return UnpackContours(outCols, outRows, outLengths);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static bool TryLengthXld(double[] cols, double[] rows, int[] lengths, double[] output)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null || output == null)
            return false;
        try
        {
            return vizion_length_xld(cols, rows, lengths, lengths.Length, output) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryAreaCenterXld(double[] cols, double[] rows, int[] lengths, double[] areas, double[] outRows, double[] outCols)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null || areas == null || outRows == null || outCols == null)
            return false;
        try
        {
            return vizion_area_center_xld(cols, rows, lengths, lengths.Length, areas, outRows, outCols) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TrySobelDir(byte[] gray, int width, int height, int size, bool sumSqrt, byte[] amp, byte[] dir)
    {
        if (!IsLoaded || !UseNative || gray == null || amp == null || dir == null)
            return false;
        try
        {
            return vizion_sobel_dir(gray, width, height, size, sumSqrt ? 1 : 0, amp, dir) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static Region[]? TryGenRegionContourXld(double[] cols, double[] rows, int[] lengths, int mode)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return null;
        try
        {
            int code = vizion_gen_region_contour_xld(cols, rows, lengths, lengths.Length, mode, out int width, out int height, null, null, 0, out int kept);
            if (code != 0 || width < 1 || height < 1)
                return null;
            if (kept == 0)
                return Array.Empty<Region>();
            var masks = new byte[width * height * kept];
            var ids = new int[kept];
            code = vizion_gen_region_contour_xld(cols, rows, lengths, lengths.Length, mode, out width, out height, masks, ids, kept, out int written);
            if (code != 0 || written != kept)
                return null;
            var regions = new Region[kept];
            for (int i = 0; i < kept; i++)
            {
                var mask = new byte[width * height];
                Array.Copy(masks, i * width * height, mask, 0, mask.Length);
                regions[i] = Operators.RegionFromMaskPublic(width, height, mask);
            }
            return regions;
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_segment_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount, int mode, double maxDist,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_select_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string feature, double minValue, double maxValue,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_smooth_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount, int numPoints,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_close_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_sort_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        int character, int ascending, int byColumn,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_region_contour_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount, int mode,
        out int width, out int height, byte[]? masks, int[]? kept, int maskCapacity, out int keptCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_length_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, double[] lengths);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_area_center_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        double[] areas, double[] outRows, double[] outCols);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_cross_contour_xld(
        double[] rows, double[] cols, int count, double size, double angle,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int outChainCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_sobel_dir(byte[] gray, int width, int height, int size, int sumSqrt, byte[] amp, byte[] dir);

    public static bool TryEdgesImage(byte[] gray, byte[]? domain, int width, int height, int filter, double alpha, int nms, double low, double high, byte[] amp, byte[] dir)
    {
        if (!IsLoaded || !UseNative || gray == null || amp == null || dir == null)
            return false;
        try
        {
            return vizion_edges_image(gray, domain, width, height, filter, alpha, nms, low, high, amp, dir) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryCloseEdges(byte[] edges, byte[] gray, byte[]? domain, int width, int height, double minAmplitude, byte[] output)
    {
        if (!IsLoaded || !UseNative || edges == null || gray == null || output == null)
            return false;
        try
        {
            return vizion_close_edges(edges, gray, domain, width, height, minAmplitude, output) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static EdgePoint[]? TryGetRegionConvex(byte[] mask, int width, int height)
    {
        if (!IsLoaded || !UseNative || mask == null)
            return null;
        try
        {
            int code = vizion_get_region_convex(mask, width, height, null, null, 0, out int count);
            if (code != 0)
                return null;
            if (count == 0)
                return Array.Empty<EdgePoint>();
            var cols = new double[count];
            var rows = new double[count];
            code = vizion_get_region_convex(mask, width, height, cols, rows, count, out int written);
            if (code != 0 || written != count)
                return null;
            var points = new EdgePoint[count];
            for (int i = 0; i < count; i++)
                points[i] = new EdgePoint(rows[i], cols[i]);
            return points;
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[][]? TryClipContoursXld(double[] cols, double[] rows, int[] lengths, double row1, double col1, double row2, double col2)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return null;
        try
        {
            int code = vizion_clip_contours_xld(cols, rows, lengths, lengths.Length, row1, col1, row2, col2, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            return ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_clip_contours_xld(cols, rows, lengths, lengths.Length, row1, col1, row2, col2, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[][]? TryGenPolygonsXld(double[] cols, double[] rows, int[] lengths, double alpha)
    {
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return null;
        try
        {
            int code = vizion_gen_polygons_xld(cols, rows, lengths, lengths.Length, alpha, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            return ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_gen_polygons_xld(cols, rows, lengths, lengths.Length, alpha, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[][]? TryAffineTransContourXld(double[] matrix, double[] cols, double[] rows, int[] lengths)
    {
        if (!IsLoaded || !UseNative || matrix == null || cols == null || rows == null || lengths == null)
            return null;
        try
        {
            int code = vizion_affine_trans_contour_xld(matrix, matrix.Length, cols, rows, lengths, lengths.Length, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return null;
            return ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_affine_trans_contour_xld(matrix, matrix.Length, cols, rows, lengths, lengths.Length, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[]? TryGenCircleContourXld(double row, double col, double radius, double start, double end, int order, double resolution)
    {
        if (!IsLoaded || !UseNative)
            return null;
        try
        {
            int code = vizion_gen_circle_contour_xld(row, col, radius, start, end, order, resolution, null, null, 0, out int count);
            if (code != 0 || count < 1)
                return null;
            var cols = new double[count];
            var rows = new double[count];
            code = vizion_gen_circle_contour_xld(row, col, radius, start, end, order, resolution, cols, rows, count, out int written);
            if (code != 0 || written != count)
                return null;
            var points = new EdgePoint[count];
            for (int i = 0; i < count; i++)
                points[i] = new EdgePoint(rows[i], cols[i]);
            return points;
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[]? TryGenEllipseContourXld(double row, double col, double phi, double radius1, double radius2, double start, double end, int order, double resolution)
    {
        if (!IsLoaded || !UseNative)
            return null;
        try
        {
            int code = vizion_gen_ellipse_contour_xld(row, col, phi, radius1, radius2, start, end, order, resolution, null, null, 0, out int count);
            if (code != 0 || count < 1)
                return null;
            var cols = new double[count];
            var rows = new double[count];
            code = vizion_gen_ellipse_contour_xld(row, col, phi, radius1, radius2, start, end, order, resolution, cols, rows, count, out int written);
            if (code != 0 || written != count)
                return null;
            var points = new EdgePoint[count];
            for (int i = 0; i < count; i++)
                points[i] = new EdgePoint(rows[i], cols[i]);
            return points;
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static EdgePoint[]? TryGenRectangle2ContourXld(double row, double col, double phi, double length1, double length2)
    {
        if (!IsLoaded || !UseNative)
            return null;
        try
        {
            var cols = new double[5];
            var rows = new double[5];
            int code = vizion_gen_rectangle2_contour_xld(row, col, phi, length1, length2, cols, rows, 5, out int count);
            if (code != 0 || count != 5)
                return null;
            var points = new EdgePoint[5];
            for (int i = 0; i < 5; i++)
                points[i] = new EdgePoint(rows[i], cols[i]);
            return points;
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static int TryGenParallelContourXld(double[] cols, double[] rows, int[] lengths, int mode, double distance, out EdgePoint[][]? contours)
    {
        contours = null;
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return -99;
        try
        {
            int code = vizion_gen_parallel_contour_xld(cols, rows, lengths, lengths.Length, mode, distance, null, null, null, 0, 0, out int points, out int chains);
            if (code == -2)
                return -2;
            if (code != 0)
                return -99;
            contours = ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_gen_parallel_contour_xld(cols, rows, lengths, lengths.Length, mode, distance, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
            return contours == null ? -99 : 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    static EdgePoint[][]? ReadMoreContours(int points, int chains, Func<double[], double[], int[], bool> fill)
    {
        if (chains == 0)
            return Array.Empty<EdgePoint[]>();
        var outCols = new double[Math.Max(points, 1)];
        var outRows = new double[Math.Max(points, 1)];
        var outLens = new int[chains];
        if (!fill(outCols, outRows, outLens))
            return null;
        return UnpackContours(outCols, outRows, outLens);
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edges_image(byte[] gray, byte[]? domain, int width, int height, int filter, double alpha, int nms, double low, double high, byte[] amp, byte[] dir);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_close_edges(byte[] edges, byte[] gray, byte[]? domain, int width, int height, double minAmplitude, byte[] output);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_get_region_convex(byte[] mask, int width, int height, double[]? cols, double[]? rows, int capacity, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_clip_contours_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount,
        double row1, double col1, double row2, double col2,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_polygons_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount, double alpha,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_affine_trans_contour_xld(
        double[] matrix, int matrixCount, double[] cols, double[] rows, int[] chainLen, int chainCount,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_circle_contour_xld(
        double row, double col, double radius, double start, double end, int order, double resolution,
        double[]? outCols, double[]? outRows, int capacity, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_ellipse_contour_xld(
        double row, double col, double phi, double radius1, double radius2, double start, double end, int order, double resolution,
        double[]? outCols, double[]? outRows, int capacity, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_rectangle2_contour_xld(
        double row, double col, double phi, double length1, double length2,
        double[] outCols, double[] outRows, int capacity, out int count);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_parallel_contour_xld(
        double[] cols, double[] rows, int[] chainLen, int chainCount, int mode, double distance,
        double[]? outCols, double[]? outRows, int[]? outChainLen,
        int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    public static bool TrySmallestRectangle1Xld(double[] cols, double[] rows, int[] lengths, out ContourBox[]? boxes)
    {
        boxes = null;
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return false;
        try
        {
            var row1 = new double[lengths.Length];
            var col1 = new double[lengths.Length];
            var row2 = new double[lengths.Length];
            var col2 = new double[lengths.Length];
            if (vizion_smallest_rectangle1_xld(cols, rows, lengths, lengths.Length, row1, col1, row2, col2) != 0)
                return false;
            boxes = new ContourBox[lengths.Length];
            for (int i = 0; i < lengths.Length; i++)
                boxes[i] = new ContourBox(row1[i], col1[i], row2[i], col2[i]);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TrySmallestCircleXld(double[] cols, double[] rows, int[] lengths, out EnclosingCircle[]? circles)
    {
        circles = null;
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return false;
        try
        {
            var outRows = new double[lengths.Length];
            var outCols = new double[lengths.Length];
            var radii = new double[lengths.Length];
            if (vizion_smallest_circle_xld(cols, rows, lengths, lengths.Length, outRows, outCols, radii) != 0)
                return false;
            circles = new EnclosingCircle[lengths.Length];
            for (int i = 0; i < lengths.Length; i++)
                circles[i] = new EnclosingCircle(outRows[i], outCols[i], radii[i]);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static EdgePoint[][]? TryGenArrowContourXld(double row1, double col1, double row2, double col2, double headLength, double headWidth)
    {
        if (!IsLoaded || !UseNative)
            return null;
        try
        {
            var cols = new double[6];
            var rows = new double[6];
            var lengths = new int[3];
            if (vizion_gen_arrow_contour_xld(row1, col1, row2, col2, headLength, headWidth, cols, rows, lengths, 6, 3, out int points, out int chains) != 0 || points != 6 || chains != 3)
                return null;
            return UnpackContours(cols, rows, lengths);
        }
        catch (DllNotFoundException) { IsLoaded = false; return null; }
        catch (EntryPointNotFoundException) { return null; }
    }

    public static bool TryDistanceCc(double[] cols1, double[] rows1, int[] len1, double[] cols2, double[] rows2, int[] len2, int mode, out ContourDistance distance)
    {
        distance = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_distance_cc(cols1, rows1, len1, len1.Length, cols2, rows2, len2, len2.Length, mode, out double min, out double max) != 0)
                return false;
            distance = new ContourDistance(min, max);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryPaintXld(byte[] image, int width, int height, int channels, double[] cols, double[] rows, int[] lengths, byte[] color)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_paint_xld(image, width, height, channels, cols, rows, lengths, lengths.Length, color, color.Length) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static int TryProjectiveTransContourXld(double[] matrix, double[] cols, double[] rows, int[] lengths, out EdgePoint[][]? contours)
    {
        contours = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            int code = vizion_projective_trans_contour_xld(matrix, matrix.Length, cols, rows, lengths, lengths.Length, null, null, null, 0, 0, out int points, out int chains);
            if (code == -2 || code == -3)
                return code;
            if (code != 0)
                return -99;
            contours = ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_projective_trans_contour_xld(matrix, matrix.Length, cols, rows, lengths, lengths.Length, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
            return contours == null ? -99 : 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int TryGenContoursSkeletonXld(byte[] mask, int width, int height, out EdgePoint[][]? contours)
    {
        contours = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            int code = vizion_gen_contours_skeleton_xld(mask, width, height, null, null, null, 0, 0, out int points, out int chains);
            if (code == -2)
                return -2;
            if (code != 0)
                return -99;
            contours = ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_gen_contours_skeleton_xld(mask, width, height, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
            return contours == null ? -99 : 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int TryLinesGauss(byte[] gray, byte[]? domain, int width, int height, double sigma, double low, double high, int kind, out EdgePoint[][]? contours)
    {
        contours = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            int code = vizion_lines_gauss(gray, domain, width, height, sigma, low, high, kind, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return -99;
            contours = ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_lines_gauss(gray, domain, width, height, sigma, low, high, kind, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
            return contours == null ? -99 : 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static bool TryRidgeResponse(byte[] gray, byte[]? domain, int width, int height, double sigma, int kind, byte[] output)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_ridge_response(gray, domain, width, height, sigma, kind, output) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryRidgeRegion(byte[] gray, byte[]? domain, int width, int height, double sigma, double minimum, int kind, out Region[]? regions)
    {
        regions = null;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            var labels = new int[width * height];
            if (vizion_ridge_region(gray, domain, width, height, sigma, minimum, kind, labels, out int count) != 0)
                return false;
            regions = new Region[count];
            for (int label = 1; label <= count; label++)
            {
                var mask = new byte[labels.Length];
                for (int i = 0; i < labels.Length; i++)
                    mask[i] = labels[i] == label ? (byte)255 : (byte)0;
                regions[label - 1] = Operators.RegionFromMaskPublic(width, height, mask);
            }
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_smallest_rectangle1_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, double[] row1, double[] col1, double[] row2, double[] col2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_smallest_circle_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, double[] outRows, double[] outCols, double[] radii);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_arrow_contour_xld(double row1, double col1, double row2, double col2, double headLength, double headWidth, double[] outCols, double[] outRows, int[] outChainLen, int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_distance_cc(double[] cols1, double[] rows1, int[] len1, int count1, double[] cols2, double[] rows2, int[] len2, int count2, int mode, out double distanceMin, out double distanceMax);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_paint_xld(byte[] image, int width, int height, int channels, double[] cols, double[] rows, int[] chainLen, int chainCount, byte[] color, int colorCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_projective_trans_contour_xld(double[] matrix, int matrixCount, double[] cols, double[] rows, int[] chainLen, int chainCount, double[]? outCols, double[]? outRows, int[]? outChainLen, int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_contours_skeleton_xld(byte[] mask, int width, int height, double[]? outCols, double[]? outRows, int[]? outChainLen, int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_lines_gauss(byte[] gray, byte[]? domain, int width, int height, double sigma, double low, double high, int kind, double[]? outCols, double[]? outRows, int[]? outChainLen, int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_ridge_response(byte[] gray, byte[]? domain, int width, int height, double sigma, int kind, byte[] output);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_ridge_region(byte[] gray, byte[]? domain, int width, int height, double sigma, double minimum, int kind, int[] labels, out int objectCount);

    public static bool TryRidgeStats(byte[] gray, byte[]? domain, int width, int height, double sigma, double minimum, int kind, out ContourLineFacts facts)
    {
        facts = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_ridge_stats(gray, domain, width, height, sigma, minimum, kind, out double count, out double length, out double phi, out double row, out double column) != 0)
                return false;
            facts = new ContourLineFacts(count, length, phi, row, column);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static int TryEdgesZernike(byte[] gray, int width, int height, int size, double minAmp, out ZernikeEdges edges)
    {
        edges = default;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            int code = vizion_edges_zernike(gray, width, height, size, minAmp, null, null, null, 0, 0, out int points, out int chains);
            if (code != 0)
                return -99;
            var cols = new double[Math.Max(points, 1)];
            var rows = new double[Math.Max(points, 1)];
            var lengths = new int[Math.Max(chains, 1)];
            if (vizion_edges_zernike(gray, width, height, size, minAmp, cols, rows, lengths, points, chains, out int writtenPoints, out int writtenChains) != 0
                || writtenPoints != points || writtenChains != chains)
                return -99;
            EdgePoint[][] contours;
            if (chains == 0)
                contours = Array.Empty<EdgePoint[]>();
            else
            {
                var used = new int[chains];
                Array.Copy(lengths, used, chains);
                contours = UnpackContours(cols, rows, used);
            }
            var outRows = new double[points];
            var outCols = new double[points];
            int at = 0;
            foreach (EdgePoint[] contour in contours)
            {
                foreach (EdgePoint point in contour)
                {
                    outRows[at] = point.Row;
                    outCols[at] = point.Column;
                    at++;
                }
            }
            edges = new ZernikeEdges(contours, outRows, outCols);
            return 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static bool TryEdgeResponse(byte[] gray, byte[]? domain, int width, int height, double alpha, byte[] output)
    {
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            return vizion_edge_response(gray, domain, width, height, alpha, output) == 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryEdgeRegion(byte[] gray, byte[]? domain, int width, int height, double alpha, double minimum, out Region[]? regions)
    {
        regions = null;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            var labels = new int[width * height];
            if (vizion_edge_region(gray, domain, width, height, alpha, minimum, labels, out int count) != 0)
                return false;
            regions = new Region[count];
            for (int label = 1; label <= count; label++)
            {
                var mask = new byte[labels.Length];
                for (int i = 0; i < labels.Length; i++)
                    mask[i] = labels[i] == label ? (byte)255 : (byte)0;
                regions[label - 1] = Operators.RegionFromMaskPublic(width, height, mask);
            }
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TryEdgeStats(byte[] gray, byte[]? domain, int width, int height, double alpha, double minimum, out ContourLineFacts facts)
    {
        facts = default;
        if (!IsLoaded || !UseNative)
            return false;
        try
        {
            if (vizion_edge_stats(gray, domain, width, height, alpha, minimum, out double count, out double length, out double phi, out double row, out double column) != 0)
                return false;
            facts = new ContourLineFacts(count, length, phi, row, column);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static bool TrySmallestRectangle2Xld(double[] cols, double[] rows, int[] lengths, out ContourRectangle2[]? boxes)
    {
        boxes = null;
        if (!IsLoaded || !UseNative || cols == null || rows == null || lengths == null)
            return false;
        try
        {
            var outRows = new double[lengths.Length];
            var outCols = new double[lengths.Length];
            var phis = new double[lengths.Length];
            var length1 = new double[lengths.Length];
            var length2 = new double[lengths.Length];
            if (vizion_smallest_rectangle2_xld(cols, rows, lengths, lengths.Length, outRows, outCols, phis, length1, length2) != 0)
                return false;
            boxes = new ContourRectangle2[lengths.Length];
            for (int i = 0; i < lengths.Length; i++)
                boxes[i] = new ContourRectangle2(outRows[i], outCols[i], phis[i], length1[i], length2[i]);
            return true;
        }
        catch (DllNotFoundException) { IsLoaded = false; return false; }
        catch (EntryPointNotFoundException) { return false; }
    }

    public static int TryRegressContoursXld(double[] cols, double[] rows, int[] lengths, int mode, int iterations, out EdgePoint[][]? contours)
    {
        contours = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            int code = vizion_regress_contours_xld(cols, rows, lengths, lengths.Length, mode, iterations, null, null, null, 0, 0, out int points, out int chains);
            if (code == -2)
                return -2;
            if (code != 0)
                return -99;
            contours = ReadMoreContours(points, chains, (outCols, outRows, outLens) =>
                vizion_regress_contours_xld(cols, rows, lengths, lengths.Length, mode, iterations, outCols, outRows, outLens, points, chains, out int writtenPoints, out int writtenChains) == 0
                && writtenPoints == points && writtenChains == chains);
            return contours == null ? -99 : 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int TryOrientationXld(double[] cols, double[] rows, int[] lengths, out double[]? phis)
    {
        phis = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            phis = new double[lengths.Length];
            int code = vizion_orientation_xld(cols, rows, lengths, lengths.Length, phis);
            return code;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int TryEllipticAxisXld(double[] cols, double[] rows, int[] lengths, out ContourEllipseAxis[]? axes)
    {
        axes = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            var ra = new double[lengths.Length];
            var rb = new double[lengths.Length];
            var phis = new double[lengths.Length];
            int code = vizion_elliptic_axis_xld(cols, rows, lengths, lengths.Length, ra, rb, phis);
            if (code != 0)
                return code;
            axes = new ContourEllipseAxis[lengths.Length];
            for (int i = 0; i < lengths.Length; i++)
                axes[i] = new ContourEllipseAxis(ra[i], rb[i], phis[i]);
            return 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    public static int TryGenContourPolygonRoundedXld(double[] rows, double[] cols, double radius, double sampling, out EdgePoint[]? contour)
    {
        contour = null;
        if (!IsLoaded || !UseNative)
            return -99;
        try
        {
            if (vizion_gen_contour_polygon_rounded_xld(rows, cols, rows.Length, radius, sampling, null, null, 0, out int count) != 0)
                return -99;
            var outCols = new double[Math.Max(count, 1)];
            var outRows = new double[Math.Max(count, 1)];
            if (vizion_gen_contour_polygon_rounded_xld(rows, cols, rows.Length, radius, sampling, outCols, outRows, count, out int written) != 0 || written != count)
                return -99;
            contour = new EdgePoint[count];
            for (int i = 0; i < count; i++)
                contour[i] = new EdgePoint(outRows[i], outCols[i]);
            return 0;
        }
        catch (DllNotFoundException) { IsLoaded = false; return -99; }
        catch (EntryPointNotFoundException) { return -99; }
    }

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_ridge_stats(byte[] gray, byte[]? domain, int width, int height, double sigma, double minimum, int kind, out double count, out double length, out double phi, out double row, out double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edges_zernike(byte[] gray, int width, int height, int size, double minAmp, double[]? outCols, double[]? outRows, int[]? outChainLen, int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_response(byte[] gray, byte[]? domain, int width, int height, double alpha, byte[] output);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_region(byte[] gray, byte[]? domain, int width, int height, double alpha, double minimum, int[] labels, out int objectCount);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_edge_stats(byte[] gray, byte[]? domain, int width, int height, double alpha, double minimum, out double count, out double length, out double phi, out double row, out double column);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_smallest_rectangle2_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, double[] outRows, double[] outCols, double[] phis, double[] length1, double[] length2);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_regress_contours_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, int mode, int iterations, double[]? outCols, double[]? outRows, int[]? outChainLen, int pointCapacity, int chainCapacity, out int pointCount, out int chainCountOut);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_orientation_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, double[] phis);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_elliptic_axis_xld(double[] cols, double[] rows, int[] chainLen, int chainCount, double[] ra, double[] rb, double[] phis);

    [DllImport("vizion_core", CallingConvention = CallingConvention.Cdecl)]
    static extern int vizion_gen_contour_polygon_rounded_xld(double[] rows, double[] cols, int count, double radius, double sampling, double[]? outCols, double[]? outRows, int capacity, out int outCount);
}
